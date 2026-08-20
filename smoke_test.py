from __future__ import annotations

import logging
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from loss import UCODCrossLoss
from model import UCODSegmentationNet
from train import (
    CrossImagePrototypeQueue,
    QualityThresholdTracker,
    build_pseudo_labels,
    create_optimizer,
    create_scheduler,
    parse_args,
    train_one_epoch,
)


class DummyBackbone(nn.Module):
    def __init__(self, embed_dim: int = 384, heads: int = 6) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.heads = heads

    def forward(self, x: torch.Tensor):
        batch, _, height, width = x.shape
        feat_h, feat_w = height // 8, width // 8
        base = torch.randn(batch, self.embed_dim, feat_h, feat_w, device=x.device)
        layers = [base + 0.05 * torch.randn_like(base) for _ in range(4)]
        attention = torch.rand(batch, self.heads, feat_h, feat_w, device=x.device)
        return layers, attention

    def train(self, mode: bool = True):
        super().train(False)
        return self


class TinyDataset(Dataset):
    def __init__(self, count: int = 2, height: int = 64, width: int = 80) -> None:
        self.images = torch.randn(count, 3, height, width)
        self.masks = torch.zeros(count, 1, height, width)
        yy = torch.linspace(0.0, 1.0, height).view(1, 1, height, 1)
        xx = torch.linspace(0.0, 1.0, width).view(1, 1, 1, width)
        depth = (0.6 * yy + 0.4 * xx).expand(count, 1, height, width).contiguous()
        # Add a real discontinuity so the relation loss sees both same-surface and edge pairs.
        depth[..., width // 2 :] = (depth[..., width // 2 :] + 0.25).clamp(0.0, 1.0)
        self.depths = torch.cat([depth, torch.ones_like(depth)], dim=1)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int):
        return self.images[index], self.masks[index], self.depths[index], torch.zeros(1)


def make_args():
    original_argv = sys.argv
    try:
        sys.argv = [original_argv[0]]
        args = parse_args()
    finally:
        sys.argv = original_argv
    args.epochs = 12
    args.amp = False
    args.log_interval = 1
    args.num_workers = 0
    args.graph_walk_scales = "1,2"
    args.graph_walk_topk = 4
    args.graph_walk_iters = 2
    args.graph_walk_chunk = 128
    args.native_refine_size = 64
    args.structure_size = 32
    args.teacher_flip_view = False
    args.flip_tta = False
    args.native_resolution_eval = False
    args.depth_ablation_interval = 0
    return args


def make_depth(batch: int, height: int, width: int, device: torch.device) -> torch.Tensor:
    yy = torch.linspace(0.0, 1.0, height, device=device).view(1, 1, height, 1)
    xx = torch.linspace(0.0, 1.0, width, device=device).view(1, 1, 1, width)
    value = (0.6 * yy + 0.4 * xx).expand(batch, 1, height, width).clone()
    value[..., width // 2 :] = (value[..., width // 2 :] + 0.25).clamp(0.0, 1.0)
    return torch.cat([value, torch.ones_like(value)], dim=1)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
    torch.manual_seed(7)
    device = torch.device("cpu")
    args = make_args()

    student = UCODSegmentationNet(backbone=DummyBackbone(), decoder_dim=48).to(device)
    teacher = UCODSegmentationNet(backbone=student.backbone, decoder_dim=48).to(device)
    teacher.load_state_dict(student.state_dict())
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)

    images = torch.randn(2, 3, 64, 80, device=device)
    depths = make_depth(2, 64, 80, device)
    output = student(images, depths)
    assert output["mask"].shape == (2, 1, 64, 80)
    assert output["depth_normal"].shape == (2, 3, 64, 80)
    assert output["depth_corrected_prior"].shape == (2, 1, 8, 10)
    assert output["geometry_mixer_gate"].shape == (2,)
    assert "plugin_total_delta" not in output

    tracker = QualityThresholdTracker()
    memory = CrossImagePrototypeQueue(queue_size=16, min_ready=4)
    with torch.no_grad():
        teacher_output = teacher(images, depths)
        targets = build_pseudo_labels(
            teacher_output,
            images,
            (64, 80),
            epoch=1,
            args=args,
            quality_tracker=tracker,
            prototype_memory=memory,
            depths=depths,
        )
    assert float(targets["teacher_ramp"]) == 0.0
    assert float(targets["inserted_prototypes"]) == 0.0
    assert 0.0 <= float(targets["view_stability"].mean()) <= 1.0

    criterion = UCODCrossLoss(
        depth_reconstruction_weight=args.depth_reconstruction_weight,
        depth_smooth_weight=args.depth_smooth_weight,
        depth_boundary_weight=args.depth_boundary_weight,
        depth_relation_weight=args.depth_relation_weight,
        depth_correction_weight=args.depth_correction_weight,
    )
    losses = criterion(
        output,
        targets["pseudo"],
        targets["confidence"],
        targets["quality_grades"],
        targets["image_quality_score"],
        targets["pixel_quality_target"],
        targets["teacher_probability"],
        targets["teacher_certainty"],
        images,
        depths=depths,
        advanced_weight=0.0,
    )
    losses["total"].backward()
    assert torch.isfinite(losses["total"])
    assert torch.isfinite(losses["depth_relation"])
    geometry_grad = sum(
        float(parameter.grad.detach().abs().sum())
        for name, parameter in student.named_parameters()
        if name.startswith(("depth_geometry.", "geometry_mixer.", "depth_correction."))
        and parameter.grad is not None
    )
    assert geometry_grad > 0.0, geometry_grad

    train_student = UCODSegmentationNet(backbone=DummyBackbone(), decoder_dim=48)
    train_teacher = UCODSegmentationNet(backbone=train_student.backbone, decoder_dim=48)
    train_teacher.load_state_dict(train_student.state_dict())
    for parameter in train_teacher.parameters():
        parameter.requires_grad_(False)
    optimizer = create_optimizer(train_student, args.lr, args.weight_decay)
    scheduler = create_scheduler(optimizer, total_steps=1, warmup_steps=0)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    loader = DataLoader(TinyDataset(), batch_size=2, shuffle=False)
    metrics, step = train_one_epoch(
        loader,
        train_student,
        train_teacher,
        criterion,
        optimizer,
        scheduler,
        epoch=6,
        args=args,
        scaler=scaler,
        device=device,
        global_step=0,
        quality_tracker=QualityThresholdTracker(),
        prototype_memory=CrossImagePrototypeQueue(queue_size=16, min_ready=4),
    )
    assert step == 1
    assert metrics["inserted_prototypes"] == 0.0
    assert 0.0 <= metrics["teacher_gate"] <= 1.0
    assert metrics["geometry_mixer_gate"] >= 0.0
    print("pseudo_area:", float(targets["pseudo_area"].mean()))
    print("geometry_grad:", geometry_grad)
    print("teacher_gate:", metrics["teacher_gate"])
    print("depth_gate:", metrics["depth_gate"])
    print("geometry_mixer_gate:", metrics["geometry_mixer_gate"])
    print("smoke test passed")


if __name__ == "__main__":
    main()
