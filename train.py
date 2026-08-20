"""
Training entry point for geometry-controlled RGB-D UCOD.

Implemented components:
- frozen multi-layer DINO semantic bootstrap and delayed EMA teacher evolution;
- explicit depth/normal/edge-controlled local affinity and multi-scale random walks;
- reliability-aware native RGB-D boundary propagation;
- DINO-only cross-image prototype memory with within-image geometry gating;
- trainable depth correction prior and quality-specific distillation.

No training GT, bounding boxes, points, text prompts or external mask generator are used.
"""
from __future__ import annotations

import argparse
import logging
import math
import os
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

from dataset import CODDataset
from loss import UCODCrossLoss
from model import UCODSegmentationNet
from tools import AverageMeter, clip_gradient, seed_everything, seed_worker


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def sigmoid_rampup(current: float, length: float) -> float:
    if length <= 0:
        return 1.0
    current = max(0.0, min(current, length))
    phase = 1.0 - current / length
    return math.exp(-5.0 * phase * phase)


def linear_ramp(epoch: int, start_epoch: int, ramp_epochs: int) -> float:
    """Explicit staged progress; unlike sigmoid ramp it is exactly zero before start."""
    if epoch < start_epoch:
        return 0.0
    if ramp_epochs <= 0:
        return 1.0
    return min(max((epoch - start_epoch + 1) / float(ramp_epochs), 0.0), 1.0)




class QualityThresholdTracker:
    """EMA-smoothed quantile thresholds for online low/normal/high grading."""

    def __init__(
        self,
        low_quantile: float = 0.20,
        high_quantile: float = 0.70,
        momentum: float = 0.90,
        min_gap: float = 0.08,
    ) -> None:
        if not 0.0 < low_quantile < high_quantile < 1.0:
            raise ValueError("Quality quantiles must satisfy 0 < low < high < 1.")
        self.low_quantile = low_quantile
        self.high_quantile = high_quantile
        self.momentum = momentum
        self.min_gap = min_gap
        self.low_threshold: Optional[float] = None
        self.high_threshold: Optional[float] = None

    @torch.no_grad()
    def update_and_classify(
        self, scores: torch.Tensor
    ) -> Tuple[torch.Tensor, float, float]:
        values = scores.detach().float().flatten()
        batch_low = float(torch.quantile(values, self.low_quantile))
        batch_high = float(torch.quantile(values, self.high_quantile))

        if self.low_threshold is None or self.high_threshold is None:
            low, high = batch_low, batch_high
        else:
            low = self.momentum * self.low_threshold + (1.0 - self.momentum) * batch_low
            high = self.momentum * self.high_threshold + (1.0 - self.momentum) * batch_high

        if high - low < self.min_gap:
            center = 0.5 * (low + high)
            low = center - 0.5 * self.min_gap
            high = center + 0.5 * self.min_gap
        self.low_threshold = float(max(0.0, min(low, 1.0)))
        self.high_threshold = float(max(0.0, min(high, 1.0)))

        grades = torch.ones_like(values, dtype=torch.long)
        grades[values < self.low_threshold] = 0
        grades[values >= self.high_threshold] = 2
        # Very small batches and the EMA gap can occasionally leave a grade empty.
        # Preserve at least one relative low/high example so every branch and the
        # image-quality classifier continue receiving supervision.
        if values.numel() >= 3:
            if not torch.any(grades == 0):
                grades[values.argmin()] = 0
            if not torch.any(grades == 2):
                grades[values.argmax()] = 2
        return grades.view_as(scores), self.low_threshold, self.high_threshold

    def state_dict(self) -> Dict[str, Optional[float]]:
        return {
            "low_threshold": self.low_threshold,
            "high_threshold": self.high_threshold,
        }

    def load_state_dict(self, state: Mapping[str, Optional[float]]) -> None:
        self.low_threshold = state.get("low_threshold")
        self.high_threshold = state.get("high_threshold")


class CrossImagePrototypeQueue:
    """Non-parametric foreground/background retrieval memory.

    High-quality images contribute DINO-space prototypes.  Later images retrieve
    their nearest foreground and environment prototypes, bringing dataset-level
    context into an otherwise single-image pseudo-label pipeline.
    """

    def __init__(
        self,
        queue_size: int = 128,
        retrieval_topk: int = 8,
        temperature: float = 0.12,
        min_ready: int = 12,
    ) -> None:
        self.queue_size = max(int(queue_size), 1)
        self.retrieval_topk = max(int(retrieval_topk), 1)
        self.temperature = max(float(temperature), 1e-4)
        self.min_ready = max(int(min_ready), 1)
        self.fg_queue: Optional[torch.Tensor] = None
        self.bg_queue: Optional[torch.Tensor] = None
        self.pointer = 0
        self.filled = 0

    def _ensure(self, dim: int, device: torch.device) -> None:
        if self.fg_queue is not None and self.fg_queue.shape[1] == dim:
            if self.fg_queue.device != device:
                self.fg_queue = self.fg_queue.to(device)
                self.bg_queue = self.bg_queue.to(device) if self.bg_queue is not None else None
            return
        self.fg_queue = torch.zeros(self.queue_size, dim, device=device)
        self.bg_queue = torch.zeros(self.queue_size, dim, device=device)
        self.pointer = 0
        self.filled = 0

    @torch.no_grad()
    def refine(
        self,
        pseudo: torch.Tensor,
        features: torch.Tensor,
        strength: float,
        blend: float,
        geometry_reliability: Optional[torch.Tensor] = None,
        geometry_edge: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self._ensure(features.size(1), features.device)
        zero = torch.zeros_like(pseudo)
        if (
            self.fg_queue is None
            or self.bg_queue is None
            or self.filled < self.min_ready
            or strength <= 0.0
            or blend <= 0.0
        ):
            return pseudo, zero, zero

        feat = F.normalize(features.float(), dim=1)
        pixels = feat.flatten(2).transpose(1, 2)
        fg_bank = self.fg_queue[: self.filled]
        bg_bank = self.bg_queue[: self.filled]
        k = min(self.retrieval_topk, self.filled)
        fg_score = torch.matmul(pixels, fg_bank.t()).topk(k, dim=-1).values.mean(dim=-1)
        bg_score = torch.matmul(pixels, bg_bank.t()).topk(k, dim=-1).values.mean(dim=-1)
        retrieval_probability = torch.sigmoid(
            (fg_score - bg_score) / self.temperature
        ).view_as(pseudo)
        retrieval_certainty = (2.0 * torch.abs(retrieval_probability - 0.5)).clamp(0.0, 1.0)
        agreement = (1.0 - torch.abs(retrieval_probability - pseudo)).clamp(0.0, 1.0)
        gate = float(strength) * float(blend) * retrieval_certainty * (0.5 + 0.5 * agreement)
        # The memory itself is semantic-only. Geometry is allowed to gate the
        # *within-image* influence of retrieval, never to define cross-image
        # prototype similarity. Strong depth edges suppress semantic spreading.
        if isinstance(geometry_reliability, torch.Tensor):
            rel = geometry_reliability.float()
            if rel.shape[-2:] != pseudo.shape[-2:]:
                rel = F.interpolate(rel, size=pseudo.shape[-2:], mode="bilinear", align_corners=False)
            gate = gate * (0.55 + 0.45 * rel.clamp(0.0, 1.0))
        if isinstance(geometry_edge, torch.Tensor):
            edge = geometry_edge.float()
            if edge.shape[-2:] != pseudo.shape[-2:]:
                edge = F.interpolate(edge, size=pseudo.shape[-2:], mode="bilinear", align_corners=False)
            gate = gate * torch.exp(-2.0 * edge.clamp_min(0.0))
        refined = (1.0 - gate) * pseudo + gate * retrieval_probability
        return refined.clamp(0.0, 1.0), retrieval_probability, retrieval_certainty

    @torch.no_grad()
    def update(
        self,
        features: torch.Tensor,
        pseudo: torch.Tensor,
        confidence: torch.Tensor,
        grades: torch.Tensor,
        eligibility: Optional[torch.Tensor] = None,
        max_insertions: int = 2,
    ) -> int:
        self._ensure(features.size(1), features.device)
        assert self.fg_queue is not None and self.bg_queue is not None
        target = F.interpolate(
            pseudo.detach(), size=features.shape[-2:], mode="bilinear", align_corners=False
        ).clamp(0.0, 1.0)
        conf = F.interpolate(
            confidence.detach(), size=features.shape[-2:], mode="bilinear", align_corners=False
        ).clamp(0.0, 1.0)
        feat = F.normalize(features.float(), dim=1)
        grades = grades.view(-1)
        if eligibility is None:
            eligibility = torch.ones_like(grades, dtype=torch.bool)
        eligibility = eligibility.detach().bool().view(-1)
        inserted = 0

        candidate_indices = torch.nonzero((grades >= 2) & eligibility, as_tuple=False).flatten()
        if candidate_indices.numel() > 0:
            sample_confidence = conf.mean(dim=(1, 2, 3))
            order = torch.argsort(sample_confidence[candidate_indices], descending=True)
            candidate_indices = candidate_indices[order]
        for index_tensor in candidate_indices[: max(int(max_insertions), 0)]:
            index = int(index_tensor)
            fg_weight = conf[index : index + 1] * (target[index : index + 1] >= 0.65)
            bg_weight = conf[index : index + 1] * (target[index : index + 1] <= 0.35)
            if fg_weight.sum() < 2.0 or bg_weight.sum() < 2.0:
                continue
            fg_proto = (feat[index : index + 1] * fg_weight).sum(dim=(2, 3)) / (
                fg_weight.sum(dim=(2, 3)) + 1e-6
            )
            bg_proto = (feat[index : index + 1] * bg_weight).sum(dim=(2, 3)) / (
                bg_weight.sum(dim=(2, 3)) + 1e-6
            )
            self.fg_queue[self.pointer] = F.normalize(fg_proto, dim=1)[0]
            self.bg_queue[self.pointer] = F.normalize(bg_proto, dim=1)[0]
            self.pointer = (self.pointer + 1) % self.queue_size
            self.filled = min(self.filled + 1, self.queue_size)
            inserted += 1
        return inserted

    def state_dict(self) -> Dict[str, object]:
        return {
            "fg_queue": None if self.fg_queue is None else self.fg_queue.detach().cpu(),
            "bg_queue": None if self.bg_queue is None else self.bg_queue.detach().cpu(),
            "pointer": self.pointer,
            "filled": self.filled,
            "queue_size": self.queue_size,
            "retrieval_topk": self.retrieval_topk,
            "temperature": self.temperature,
            "min_ready": self.min_ready,
        }

    def load_state_dict(self, state: Mapping[str, object], device: torch.device) -> None:
        fg = state.get("fg_queue")
        bg = state.get("bg_queue")
        if isinstance(fg, torch.Tensor) and isinstance(bg, torch.Tensor):
            self.fg_queue = fg.to(device)
            self.bg_queue = bg.to(device)
            self.queue_size = int(fg.size(0))
        self.pointer = int(state.get("pointer", 0))
        self.filled = int(state.get("filled", 0))




def _denormalize_images(normalized_images: torch.Tensor) -> torch.Tensor:
    mean = IMAGENET_MEAN.to(
        device=normalized_images.device, dtype=normalized_images.dtype
    )
    std = IMAGENET_STD.to(
        device=normalized_images.device, dtype=normalized_images.dtype
    )
    return (normalized_images * std + mean).clamp(0.0, 1.0)


@torch.no_grad()
def build_multilayer_graph_features(
    teacher_outputs: Mapping[str, torch.Tensor | List[torch.Tensor]],
    fallback: torch.Tensor,
    depths: Optional[torch.Tensor] = None,
    depth_weight: float = 0.0,
) -> torch.Tensor:
    """Build a strictly semantic DINO graph feature space.

    Depth is intentionally *not* concatenated here.  Cross-image prototype
    memory and semantic KNN remain invariant to per-image depth normalization;
    geometry controls graph edges explicitly in the functions below.
    ``depths``/``depth_weight`` are retained only for checkpoint/script API
    compatibility.
    """
    del depths, depth_weight
    value = teacher_outputs.get("dino_layer_features")
    layers: List[torch.Tensor] = []
    if isinstance(value, list):
        layers = [item.float() for item in value if isinstance(item, torch.Tensor)]
    if not layers:
        layers = [fallback.float()]
    target_size = layers[-1].shape[-2:]
    normalized: List[torch.Tensor] = []
    for layer in layers:
        if layer.shape[-2:] != target_size:
            layer = F.interpolate(layer, size=target_size, mode="bilinear", align_corners=False)
        normalized.append(F.normalize(layer, dim=1))
    return F.normalize(torch.stack(normalized, dim=0).mean(dim=0), dim=1)


@torch.no_grad()
def build_depth_geometry_maps(
    depths: Optional[torch.Tensor],
    size: Tuple[int, int],
) -> Optional[Dict[str, torch.Tensor]]:
    """Parameter-free local geometry used only within the current image."""
    if depths is None:
        return None
    depth = depths[:, :1].float()
    if depths.size(1) >= 2:
        valid = (depths[:, 1:2] > 0.5).float()
    else:
        valid = torch.isfinite(depth).float()
    depth = torch.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 1.0) * valid
    if depth.shape[-2:] != size:
        weighted = F.interpolate(depth * valid, size=size, mode="bilinear", align_corners=False)
        mass = F.interpolate(valid, size=size, mode="bilinear", align_corners=False)
        depth = weighted / mass.clamp_min(1e-6)
        valid = (mass >= 0.50).float()
        depth = depth * valid

    dx = F.pad(depth[..., 1:] - depth[..., :-1], (0, 1, 0, 0))
    dy = F.pad(depth[..., 1:, :] - depth[..., :-1, :], (0, 0, 0, 1))
    valid_x = F.pad(valid[..., 1:] * valid[..., :-1], (0, 1, 0, 0))
    valid_y = F.pad(valid[..., 1:, :] * valid[..., :-1, :], (0, 0, 0, 1))
    dx = dx * valid_x
    dy = dy * valid_y
    gradient = torch.sqrt(dx.square() + dy.square() + 1e-8)
    normal = F.normalize(
        torch.cat([-2.0 * dx, -2.0 * dy, torch.ones_like(depth)], dim=1), dim=1
    ) * valid
    lap = (
        -4.0 * depth
        + F.pad(depth[..., 1:], (0, 1, 0, 0))
        + F.pad(depth[..., :-1], (1, 0, 0, 0))
        + F.pad(depth[..., 1:, :], (0, 0, 0, 1))
        + F.pad(depth[..., :-1, :], (0, 0, 1, 0))
    ).abs() * valid
    support = F.avg_pool2d(valid, 5, stride=1, padding=2).clamp(0.0, 1.0)
    reliability = valid * support * (0.55 + 0.45 * torch.exp(-6.0 * lap))
    return {
        "depth": depth,
        "valid": valid,
        "gradient": gradient,
        "normal": normal,
        "reliability": reliability.clamp(0.0, 1.0),
    }


@torch.no_grad()
def geometry_local_affinity_refine(
    seed: torch.Tensor,
    features: torch.Tensor,
    depths: Optional[torch.Tensor] = None,
    semantic_temperature: float = 0.07,
    depth_temperature: float = 0.10,
    normal_temperature: float = 0.25,
    edge_temperature: float = 0.12,
    depth_weight: float = 1.25,
    normal_weight: float = 0.55,
    edge_weight: float = 0.90,
    iterations: int = 2,
    residual: float = 0.35,
) -> torch.Tensor:
    """3x3 propagation where depth directly controls edge permeability."""
    if seed.shape[-2:] != features.shape[-2:]:
        seed = F.interpolate(seed.float(), size=features.shape[-2:], mode="bilinear", align_corners=False)
    feat = F.normalize(features.float(), dim=1)
    batch, channels, height, width = feat.shape
    neigh_feat = F.unfold(feat, kernel_size=3, padding=1).view(batch, channels, 9, height, width)
    similarity = (neigh_feat * feat.unsqueeze(2)).sum(dim=1)
    logits = similarity / max(float(semantic_temperature), 1e-4)

    geometry = build_depth_geometry_maps(depths, (height, width))
    if geometry is not None:
        depth = geometry["depth"]
        normal = geometry["normal"]
        reliability = geometry["reliability"]
        gradient = geometry["gradient"]
        neigh_depth = F.unfold(depth, 3, padding=1).view(batch, 1, 9, height, width)
        neigh_rel = F.unfold(reliability, 3, padding=1).view(batch, 1, 9, height, width)
        neigh_grad = F.unfold(gradient, 3, padding=1).view(batch, 1, 9, height, width)
        neigh_normal = F.unfold(normal, 3, padding=1).view(batch, 3, 9, height, width)
        pair_rel = (reliability.unsqueeze(2) * neigh_rel).squeeze(1)
        depth_distance = (neigh_depth - depth.unsqueeze(2)).abs().squeeze(1)
        normal_distance = (1.0 - (neigh_normal * normal.unsqueeze(2)).sum(dim=1)).clamp(0.0, 2.0)
        edge_barrier = torch.maximum(neigh_grad, gradient.unsqueeze(2)).squeeze(1)
        geometry_penalty = pair_rel * (
            float(depth_weight) * depth_distance / max(float(depth_temperature), 1e-4)
            + float(normal_weight) * normal_distance / max(float(normal_temperature), 1e-4)
            + float(edge_weight) * edge_barrier / max(float(edge_temperature), 1e-4)
        )
        logits = logits - geometry_penalty

    spatial = torch.tensor(
        [-2.0, -1.0, -2.0, -1.0, 0.0, -1.0, -2.0, -1.0, -2.0],
        device=feat.device, dtype=feat.dtype,
    ).view(1, 9, 1, 1)
    weights = F.softmax(logits + spatial, dim=1)
    original = seed.float().clamp(0.0, 1.0)
    refined = original
    for _ in range(max(int(iterations), 0)):
        neigh_seed = F.unfold(refined, 3, padding=1).view(batch, 1, 9, height, width)
        propagated = (weights.unsqueeze(1) * neigh_seed).sum(dim=2)
        refined = float(residual) * original + (1.0 - float(residual)) * propagated
    return refined.to(seed.dtype).clamp(0.0, 1.0)


@torch.no_grad()
def robust_probability_fusion(
    candidates: Sequence[torch.Tensor],
    source_weights: Optional[Sequence[float] | torch.Tensor] = None,
    outlier_temperature: float = 0.18,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Robustly fuse probability maps and return a consensus confidence map.

    A median centre prevents one over-confident candidate from dominating.  The
    final weight combines source reliability, decisiveness and distance to the
    cross-candidate median.  This is especially important in the first epochs,
    when teacher logits can be confidently wrong despite being random.
    """
    if not candidates:
        raise ValueError("At least one probability candidate is required.")
    reference_size = candidates[0].shape[-2:]
    aligned = [
        item.float().clamp(0.0, 1.0)
        if item.shape[-2:] == reference_size
        else F.interpolate(
            item.float(), size=reference_size, mode="bilinear", align_corners=False
        ).clamp(0.0, 1.0)
        for item in candidates
    ]
    stack = torch.stack(aligned, dim=1)
    count = stack.size(1)
    if source_weights is None:
        base_weight = stack.new_ones((1, count, 1, 1, 1))
    elif isinstance(source_weights, torch.Tensor):
        weights_tensor = source_weights.to(device=stack.device, dtype=stack.dtype)
        if weights_tensor.numel() != count:
            raise ValueError("source_weights must match the candidate count.")
        base_weight = weights_tensor.view(1, count, 1, 1, 1)
    else:
        if len(source_weights) != count:
            raise ValueError("source_weights must match the candidate count.")
        base_weight = stack.new_tensor(source_weights).view(1, count, 1, 1, 1)

    active = base_weight.view(-1) > 1e-6
    active_stack = stack[:, active] if torch.any(active) else stack
    if active_stack.size(1) == 2:
        centre = active_stack.mean(dim=1, keepdim=True)
    else:
        centre = active_stack.median(dim=1, keepdim=True).values
    deviation = torch.abs(stack - centre)
    inlier = torch.exp(
        -deviation / max(float(outlier_temperature), 1e-4)
    )
    decisiveness = 0.10 + 0.90 * (2.0 * torch.abs(stack - 0.5))
    weight = base_weight * inlier * decisiveness
    normalizer = weight.sum(dim=1).clamp_min(1e-6)
    fused = (weight * stack).sum(dim=1) / normalizer
    disagreement = (weight * torch.abs(stack - fused.unsqueeze(1))).sum(dim=1) / normalizer
    consensus = (1.0 - 2.0 * disagreement).clamp(0.0, 1.0)
    fused_certainty = (2.0 * torch.abs(fused - 0.5)).clamp(0.0, 1.0)
    confidence = fused_certainty * (0.35 + 0.65 * consensus)
    return fused.clamp(0.0, 1.0), confidence.clamp(0.0, 1.0)


def _parse_graph_scales(value: str | Sequence[int]) -> Tuple[int, ...]:
    if isinstance(value, str):
        items = [item.strip() for item in value.split(",") if item.strip()]
        scales = tuple(max(int(item), 1) for item in items)
    else:
        scales = tuple(max(int(item), 1) for item in value)
    return scales or (1, 2, 4)


@torch.no_grad()
def dual_seed_multiscale_graph_refine(
    seed: torch.Tensor,
    features: torch.Tensor,
    normalized_images: torch.Tensor,
    depths: Optional[torch.Tensor] = None,
    scales: str | Sequence[int] = (1, 2, 4),
    topk: int = 12,
    iterations: int = 6,
    restart: float = 0.35,
    foreground_quantile: float = 0.82,
    background_quantile: float = 0.18,
    semantic_temperature: float = 0.10,
    color_temperature: float = 0.08,
    color_weight: float = 0.45,
    spatial_weight: float = 0.12,
    spatial_sigma: float = 0.35,
    depth_weight: float = 1.25,
    depth_temperature: float = 0.10,
    normal_weight: float = 0.55,
    normal_temperature: float = 0.25,
    edge_weight: float = 0.85,
    edge_temperature: float = 0.12,
    geometry_rank_weight: float = 0.35,
    chunk_size: int = 384,
    fusion_temperature: float = 0.18,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dual-seed diffusion whose KNN ranking and edge weights obey geometry."""
    if seed.shape[-2:] != features.shape[-2:]:
        seed = F.interpolate(seed.float(), size=features.shape[-2:], mode="bilinear", align_corners=False)
    rgb_full = F.interpolate(
        _denormalize_images(normalized_images).float(),
        size=features.shape[-2:], mode="bilinear", align_corners=False,
    )
    batch, _, base_h, base_w = features.shape
    scale_probabilities: List[torch.Tensor] = []
    scale_confidences: List[torch.Tensor] = []

    for scale in _parse_graph_scales(scales):
        gh = max(4, int(round(base_h / scale)))
        gw = max(4, int(round(base_w / scale)))
        feat = F.normalize(F.adaptive_avg_pool2d(features.float(), (gh, gw)), dim=1)
        feat = feat.flatten(2).transpose(1, 2)
        low_seed = F.adaptive_avg_pool2d(seed.float(), (gh, gw)).flatten(2).squeeze(1)
        rgb = F.adaptive_avg_pool2d(rgb_full, (gh, gw)).flatten(2).transpose(1, 2)
        geometry = build_depth_geometry_maps(depths, (gh, gw))
        depth_flat = normal_flat = rel_flat = grad_flat = None
        if geometry is not None:
            depth_flat = geometry["depth"].flatten(2).squeeze(1)
            normal_flat = geometry["normal"].flatten(2).transpose(1, 2)
            rel_flat = geometry["reliability"].flatten(2).squeeze(1)
            grad_flat = geometry["gradient"].flatten(2).squeeze(1)

        yy, xx = torch.meshgrid(
            torch.linspace(0.0, 1.0, gh, device=features.device),
            torch.linspace(0.0, 1.0, gw, device=features.device), indexing="ij",
        )
        coords = torch.stack([yy, xx], dim=-1).reshape(-1, 2)
        node_count = gh * gw
        if node_count <= 1:
            continue
        k = min(max(int(topk), 1), node_count - 1)
        key_t = feat.transpose(1, 2)
        all_indices: List[torch.Tensor] = []
        all_weights: List[torch.Tensor] = []
        step = max(int(chunk_size), 1)
        batch_index = torch.arange(batch, device=features.device)[:, None, None]
        for start_idx in range(0, node_count, step):
            end_idx = min(start_idx + step, node_count)
            similarity = torch.bmm(feat[:, start_idx:end_idx], key_t)
            local_rows = torch.arange(end_idx - start_idx, device=features.device)
            global_rows = torch.arange(start_idx, end_idx, device=features.device)
            similarity[:, local_rows, global_rows] = -2.0
            ranking = similarity
            if depth_flat is not None and rel_flat is not None:
                query_depth = depth_flat[:, start_idx:end_idx, None]
                depth_distance_all = (query_depth - depth_flat[:, None, :]).abs()
                pair_rel_all = rel_flat[:, start_idx:end_idx, None] * rel_flat[:, None, :]
                ranking = ranking - float(geometry_rank_weight) * float(depth_weight) * pair_rel_all * depth_distance_all / max(float(depth_temperature), 1e-4)
            _, top_index = ranking.topk(k=k, dim=-1)
            semantic_value = similarity.gather(2, top_index)
            neighbour_rgb = rgb[batch_index, top_index]
            colour_distance = (neighbour_rgb - rgb[:, start_idx:end_idx, None, :]).square().mean(dim=-1)
            neighbour_coords = coords[top_index]
            spatial_distance = (neighbour_coords - coords[start_idx:end_idx, None, :]).square().sum(dim=-1)
            logits = (
                semantic_value / max(float(semantic_temperature), 1e-4)
                - float(color_weight) * colour_distance / max(float(color_temperature), 1e-4)
                - float(spatial_weight) * spatial_distance / max(float(spatial_sigma), 1e-4) ** 2
            )
            if depth_flat is not None and normal_flat is not None and rel_flat is not None and grad_flat is not None:
                qd = depth_flat[:, start_idx:end_idx, None]
                nd = depth_flat[batch_index, top_index]
                qrel = rel_flat[:, start_idx:end_idx, None]
                nrel = rel_flat[batch_index, top_index]
                pair_rel = qrel * nrel
                depth_distance = (qd - nd).abs()
                qnormal = normal_flat[:, start_idx:end_idx, None, :]
                nnormal = normal_flat[batch_index, top_index]
                normal_distance = (1.0 - (qnormal * nnormal).sum(dim=-1)).clamp(0.0, 2.0)
                qgrad = grad_flat[:, start_idx:end_idx, None]
                ngrad = grad_flat[batch_index, top_index]
                edge_barrier = torch.maximum(qgrad, ngrad)
                logits = logits - pair_rel * (
                    float(depth_weight) * depth_distance / max(float(depth_temperature), 1e-4)
                    + float(normal_weight) * normal_distance / max(float(normal_temperature), 1e-4)
                    + float(edge_weight) * edge_barrier / max(float(edge_temperature), 1e-4)
                )
            all_indices.append(top_index)
            all_weights.append(F.softmax(logits, dim=-1))
        neighbour_index = torch.cat(all_indices, dim=1)
        neighbour_weight = torch.cat(all_weights, dim=1)

        fg_q = min(max(float(foreground_quantile), 0.51), 0.99)
        bg_q = min(max(float(background_quantile), 0.01), fg_q - 0.05)
        fg_threshold = torch.quantile(low_seed, fg_q, dim=1, keepdim=True)
        bg_threshold = torch.quantile(low_seed, bg_q, dim=1, keepdim=True)
        seed_certainty = (2.0 * torch.abs(low_seed - 0.5)).clamp(0.0, 1.0)
        fg_anchor = (low_seed >= fg_threshold).to(low_seed.dtype) * (0.50 + 0.50 * seed_certainty)
        bg_anchor = (low_seed <= bg_threshold).to(low_seed.dtype) * (0.50 + 0.50 * seed_certainty)
        foreground = fg_anchor + 0.03 * low_seed
        background = bg_anchor + 0.03 * (1.0 - low_seed)
        gather_batch = torch.arange(batch, device=features.device)[:, None, None]
        restart_value = min(max(float(restart), 0.0), 1.0)
        for _ in range(max(int(iterations), 0)):
            neighbour_fg = foreground[gather_batch, neighbour_index]
            neighbour_bg = background[gather_batch, neighbour_index]
            propagated_fg = (neighbour_weight * neighbour_fg).sum(dim=-1)
            propagated_bg = (neighbour_weight * neighbour_bg).sum(dim=-1)
            foreground = restart_value * fg_anchor + (1.0 - restart_value) * propagated_fg
            background = restart_value * bg_anchor + (1.0 - restart_value) * propagated_bg
            foreground = torch.maximum(foreground, fg_anchor)
            background = torch.maximum(background, bg_anchor)

        denominator = foreground + background
        probability_flat = foreground / denominator.clamp_min(1e-6)
        probability_flat = torch.where(denominator > 0.05, probability_flat, low_seed)
        confidence_flat = (torch.abs(foreground - background) / denominator.clamp_min(1e-6)).clamp(0.0, 1.0)
        probability = probability_flat.view(batch, 1, gh, gw)
        confidence = confidence_flat.view(batch, 1, gh, gw)
        scale_probabilities.append(F.interpolate(probability, size=(base_h, base_w), mode="bilinear", align_corners=False))
        scale_confidences.append(F.interpolate(confidence, size=(base_h, base_w), mode="bilinear", align_corners=False))

    if not scale_probabilities:
        return seed.clamp(0.0, 1.0), seed.new_zeros(seed.shape)
    fused, fusion_confidence = robust_probability_fusion(
        [seed, *scale_probabilities],
        source_weights=[0.45, *([1.0] * len(scale_probabilities))],
        outlier_temperature=fusion_temperature,
    )
    propagated_confidence = torch.stack(scale_confidences, dim=0).mean(dim=0)
    confidence = fusion_confidence * (0.50 + 0.50 * propagated_confidence)
    return fused.clamp(0.0, 1.0), confidence.clamp(0.0, 1.0)


@torch.no_grad()
def native_guided_refine(
    seed: torch.Tensor,
    normalized_images: torch.Tensor,
    depths: Optional[torch.Tensor] = None,
    depth_weight: float = 1.20,
    iterations: int = 2,
    residual: float = 0.55,
    temperature: float = 0.08,
    max_side: int = 176,
    depth_temperature: float = 0.08,
    normal_weight: float = 0.45,
    normal_temperature: float = 0.25,
    edge_weight: float = 0.90,
    edge_temperature: float = 0.10,
) -> torch.Tensor:
    """Native RGB propagation with a separate geometry barrier.

    Geometry is no longer diluted by averaging it together with five RGB cue
    channels.  RGB similarity and depth/normal discontinuities contribute as
    independent terms to the propagation logits.
    """
    height, width = seed.shape[-2:]
    scale = min(1.0, float(max_side) / max(height, width))
    guide_size = (max(8, int(round(height * scale))), max(8, int(round(width * scale))))
    low_seed = F.interpolate(seed.float(), size=guide_size, mode="bilinear", align_corners=False)

    mean = IMAGENET_MEAN.to(device=normalized_images.device, dtype=normalized_images.dtype)
    std = IMAGENET_STD.to(device=normalized_images.device, dtype=normalized_images.dtype)
    rgb = (normalized_images * std + mean).clamp(0.0, 1.0)
    rgb = F.interpolate(rgb.float(), size=guide_size, mode="bilinear", align_corners=False)
    gray = 0.2989 * rgb[:, 0:1] + 0.5870 * rgb[:, 1:2] + 0.1140 * rgb[:, 2:3]
    dog = torch.abs(F.avg_pool2d(gray, 3, 1, 1) - F.avg_pool2d(gray, 9, 1, 4))
    local_mean = F.avg_pool2d(gray, 7, 1, 3)
    local_second = F.avg_pool2d(gray.square(), 7, 1, 3)
    local_dev = torch.sqrt((local_second - local_mean.square()).clamp_min(0.0) + 1e-8)
    rgb_guide = torch.cat([rgb, dog, local_dev], dim=1)

    batch, channels, gh, gw = rgb_guide.shape
    neighbours = F.unfold(rgb_guide, 3, padding=1).view(batch, channels, 9, gh, gw)
    rgb_distance = (neighbours - rgb_guide.unsqueeze(2)).square().mean(dim=1)
    logits = -rgb_distance / max(float(temperature), 1e-4)

    geometry = build_depth_geometry_maps(depths, guide_size)
    if geometry is not None and depth_weight > 0.0:
        depth = geometry["depth"]
        normal = geometry["normal"]
        reliability = geometry["reliability"]
        gradient = geometry["gradient"]
        neigh_depth = F.unfold(depth, 3, padding=1).view(batch, 1, 9, gh, gw)
        neigh_rel = F.unfold(reliability, 3, padding=1).view(batch, 1, 9, gh, gw)
        neigh_normal = F.unfold(normal, 3, padding=1).view(batch, 3, 9, gh, gw)
        neigh_grad = F.unfold(gradient, 3, padding=1).view(batch, 1, 9, gh, gw)
        pair_rel = (reliability.unsqueeze(2) * neigh_rel).squeeze(1)
        dd = (neigh_depth - depth.unsqueeze(2)).abs().squeeze(1)
        nd = (1.0 - (neigh_normal * normal.unsqueeze(2)).sum(dim=1)).clamp(0.0, 2.0)
        eb = torch.maximum(neigh_grad, gradient.unsqueeze(2)).squeeze(1)
        logits = logits - pair_rel * (
            float(depth_weight) * dd / max(float(depth_temperature), 1e-4)
            + float(normal_weight) * nd / max(float(normal_temperature), 1e-4)
            + float(edge_weight) * eb / max(float(edge_temperature), 1e-4)
        )

    spatial = torch.tensor(
        [-2.0, -1.0, -2.0, -1.0, 0.0, -1.0, -2.0, -1.0, -2.0],
        device=rgb_guide.device, dtype=rgb_guide.dtype,
    ).view(1, 9, 1, 1)
    weights = F.softmax(logits + spatial, dim=1)
    original = low_seed
    refined = low_seed
    for _ in range(max(int(iterations), 0)):
        neighbour_seed = F.unfold(refined, 3, padding=1).view(batch, 1, 9, gh, gw)
        propagated = (weights.unsqueeze(1) * neighbour_seed).sum(dim=2)
        refined = float(residual) * original + (1.0 - float(residual)) * propagated
    return F.interpolate(refined, size=(height, width), mode="bilinear", align_corners=False).clamp(0.0, 1.0)


@torch.no_grad()
def update_ema_variables(
    student: torch.nn.Module,
    teacher: torch.nn.Module,
    decay: float,
    global_step: int,
) -> None:
    """EMA updates trainable branches only; the frozen DINO object is shared."""
    adaptive_decay = min(decay, 1.0 - 1.0 / float(global_step + 1))
    student_params = dict(student.named_parameters())
    for name, teacher_param in teacher.named_parameters():
        if name.startswith("backbone."):
            continue
        student_param = student_params[name]
        teacher_param.mul_(adaptive_decay).add_(
            student_param, alpha=1.0 - adaptive_decay
        )

    student_buffers = dict(student.named_buffers())
    for name, teacher_buffer in teacher.named_buffers():
        if name.startswith("backbone.") or name not in student_buffers:
            continue
        teacher_buffer.copy_(student_buffers[name])


def sharpen_probability(probability: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature <= 0:
        raise ValueError("Pseudo-label temperature must be positive.")
    probability = probability.clamp(1e-4, 1.0 - 1e-4)
    positive = probability.pow(1.0 / temperature)
    negative = (1.0 - probability).pow(1.0 / temperature)
    return positive / (positive + negative + 1e-6)


@torch.no_grad()
def _global_ssim(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Global SSIM for mask-quality comparison, returned per sample."""
    dims = (1, 2, 3)
    mu_a = a.mean(dim=dims)
    mu_b = b.mean(dim=dims)
    centered_a = a - mu_a[:, None, None, None]
    centered_b = b - mu_b[:, None, None, None]
    var_a = centered_a.square().mean(dim=dims)
    var_b = centered_b.square().mean(dim=dims)
    covariance = (centered_a * centered_b).mean(dim=dims)
    c1, c2 = 0.01**2, 0.03**2
    numerator = (2.0 * mu_a * mu_b + c1) * (2.0 * covariance + c2)
    denominator = (mu_a.square() + mu_b.square() + c1) * (
        var_a + var_b + c2
    )
    return (numerator / (denominator + 1e-6)).clamp(0.0, 1.0)


@torch.no_grad()
def _pairwise_candidate_similarity(candidates: torch.Tensor) -> torch.Tensor:
    """Average 0.5*(soft-IoU + SSIM) across candidate pairs."""
    _, count, _, _, _ = candidates.shape
    pair_scores: List[torch.Tensor] = []
    for first in range(count):
        for second in range(first + 1, count):
            a, b = candidates[:, first], candidates[:, second]
            intersection = (a * b).sum(dim=(1, 2, 3))
            union = (a + b - a * b).sum(dim=(1, 2, 3))
            iou = (intersection + 1.0) / (union + 1.0)
            pair_scores.append(0.5 * (iou + _global_ssim(a, b)))
    if not pair_scores:
        return candidates.new_ones((candidates.size(0),))
    return torch.stack(pair_scores, dim=0).mean(dim=0)


def _component_statistics(binary: np.ndarray) -> Tuple[int, float]:
    """8-connected component count and largest-component foreground ratio."""
    height, width = binary.shape
    visited = np.zeros_like(binary, dtype=np.bool_)
    sizes: List[int] = []
    neighbors = (
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    )
    for row in range(height):
        for col in range(width):
            if not binary[row, col] or visited[row, col]:
                continue
            stack = [(row, col)]
            visited[row, col] = True
            size = 0
            while stack:
                current_row, current_col = stack.pop()
                size += 1
                for delta_row, delta_col in neighbors:
                    next_row = current_row + delta_row
                    next_col = current_col + delta_col
                    if (
                        0 <= next_row < height
                        and 0 <= next_col < width
                        and binary[next_row, next_col]
                        and not visited[next_row, next_col]
                    ):
                        visited[next_row, next_col] = True
                        stack.append((next_row, next_col))
            sizes.append(size)

    foreground = int(binary.sum())
    if foreground == 0 or not sizes:
        return 0, 0.0
    return len(sizes), float(max(sizes) / foreground)


@torch.no_grad()
def _structural_quality(
    pseudo: torch.Tensor,
    args: argparse.Namespace,
) -> Dict[str, torch.Tensor]:
    """GPU-light GME-style area, fragmentation and edge-truncation checks."""
    small = F.interpolate(
        pseudo.float(),
        size=(args.structure_size, args.structure_size),
        mode="bilinear",
        align_corners=False,
    )
    binary_cpu = (small[:, 0] >= 0.5).to("cpu").numpy()

    area_scores: List[float] = []
    fragmentation_scores: List[float] = []
    border_scores: List[float] = []
    component_counts: List[float] = []
    largest_ratios: List[float] = []
    border_sides_values: List[float] = []

    for binary in binary_cpu:
        area = float(binary.mean())
        if area < args.min_pseudo_area:
            area_score = area / max(args.min_pseudo_area, 1e-6)
        elif area > args.max_pseudo_area:
            area_score = (1.0 - area) / max(1.0 - args.max_pseudo_area, 1e-6)
        else:
            area_score = 1.0
        area_score = float(np.clip(area_score, 0.0, 1.0))

        component_count, largest_ratio = _component_statistics(binary)
        fragmentation_score = largest_ratio * math.exp(
            -args.fragment_penalty * max(component_count - 1, 0)
        )

        foreground = max(int(binary.sum()), 1)
        top = bool(binary[0, :].any())
        bottom = bool(binary[-1, :].any())
        left = bool(binary[:, 0].any())
        right = bool(binary[:, -1].any())
        border_sides = int(top) + int(bottom) + int(left) + int(right)
        border_pixels = int(binary[0, :].sum() + binary[-1, :].sum())
        if binary.shape[0] > 2:
            border_pixels += int(binary[1:-1, 0].sum() + binary[1:-1, -1].sum())
        border_ratio = border_pixels / foreground
        border_score = math.exp(
            -args.border_side_penalty * max(border_sides - 1, 0)
            -args.border_pixel_penalty * border_ratio
        )

        area_scores.append(area_score)
        fragmentation_scores.append(float(np.clip(fragmentation_score, 0.0, 1.0)))
        border_scores.append(float(np.clip(border_score, 0.0, 1.0)))
        component_counts.append(float(component_count))
        largest_ratios.append(float(largest_ratio))
        border_sides_values.append(float(border_sides))

    device = pseudo.device
    return {
        "area_score": torch.tensor(area_scores, device=device),
        "fragmentation_score": torch.tensor(fragmentation_scores, device=device),
        "border_score": torch.tensor(border_scores, device=device),
        "component_count": torch.tensor(component_counts, device=device),
        "largest_component_ratio": torch.tensor(largest_ratios, device=device),
        "border_sides": torch.tensor(border_sides_values, device=device),
    }


@torch.no_grad()
def build_pseudo_labels(
    teacher_outputs: Mapping[str, torch.Tensor | List[torch.Tensor]],
    images: torch.Tensor,
    target_size: Tuple[int, int],
    epoch: int,
    args: argparse.Namespace,
    quality_tracker: QualityThresholdTracker,
    prototype_memory: CrossImagePrototypeQueue,
    teacher_flip_outputs: Optional[Mapping[str, torch.Tensor | List[torch.Tensor]]] = None,
    depths: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor | float]:
    """Geometry bootstrap -> teacher-dominant evolution -> semantic memory.

    The early target is decoder-independent and uses frozen DINO attention plus
    geometry-controlled local/random-walk propagation.  Once the EMA teacher is
    reliable it becomes the dominant source instead of staying locked in a 1:1
    vote with the fixed bootstrap.  Cross-image memory remains DINO-only.
    """
    raw_mask = teacher_outputs["mask"]
    raw_prior = teacher_outputs["attn_prior"]
    raw_dino_feat = teacher_outputs["dino_deep_feat"]
    assert isinstance(raw_mask, torch.Tensor)
    assert isinstance(raw_prior, torch.Tensor)
    assert isinstance(raw_dino_feat, torch.Tensor)

    teacher_probability = F.interpolate(
        torch.sigmoid(raw_mask).float(), size=target_size, mode="bilinear", align_corners=False
    )
    prior = F.interpolate(
        raw_prior.float(), size=target_size, mode="bilinear", align_corners=False
    ).clamp(0.0, 1.0)

    aux_values = teacher_outputs.get("aux_masks", [])
    aux_probabilities: List[torch.Tensor] = []
    if isinstance(aux_values, list):
        for aux_logit in aux_values:
            if isinstance(aux_logit, torch.Tensor):
                aux_probabilities.append(
                    F.interpolate(
                        torch.sigmoid(aux_logit).float(),
                        size=target_size,
                        mode="bilinear",
                        align_corners=False,
                    )
                )
    aux_ensemble = (
        torch.stack(aux_probabilities, dim=0).mean(dim=0)
        if aux_probabilities else teacher_probability
    )

    flip_probability: Optional[torch.Tensor] = None
    if teacher_flip_outputs is not None:
        flip_mask = teacher_flip_outputs.get("mask")
        if isinstance(flip_mask, torch.Tensor):
            flip_probability = F.interpolate(
                torch.sigmoid(flip_mask).float(),
                size=target_size,
                mode="bilinear",
                align_corners=False,
            )
    teacher_candidates: List[torch.Tensor] = [teacher_probability, aux_ensemble]
    teacher_weights: List[float] = [1.0, 0.45]
    if flip_probability is not None:
        teacher_candidates.append(flip_probability)
        teacher_weights.append(1.0)
    teacher_family, teacher_family_confidence = robust_probability_fusion(
        teacher_candidates,
        source_weights=teacher_weights,
        outlier_temperature=args.dynamic_fusion_temperature,
    )
    view_stability = (
        torch.ones_like(teacher_probability)
        if flip_probability is None
        else (1.0 - torch.abs(teacher_probability - flip_probability)).clamp(0.0, 1.0)
    )

    graph_features = build_multilayer_graph_features(
        teacher_outputs, raw_dino_feat.float()
    )
    token_size = graph_features.shape[-2:]
    prior_low = F.interpolate(prior, size=token_size, mode="bilinear", align_corners=False)

    # Stable DINO multi-head seed.
    attention_candidate = prior_low
    attention_confidence = torch.zeros_like(prior_low)
    raw_attention_heads = teacher_outputs.get("attention_heads")
    if isinstance(raw_attention_heads, torch.Tensor):
        heads = raw_attention_heads.float()
        if heads.shape[-2:] != token_size:
            heads = F.interpolate(heads, size=token_size, mode="bilinear", align_corners=False)
        head_min = heads.amin(dim=(2, 3), keepdim=True)
        head_max = heads.amax(dim=(2, 3), keepdim=True)
        heads = (heads - head_min) / (head_max - head_min + 1e-6)
        head_distribution = heads / (heads.sum(dim=(2, 3), keepdim=True) + 1e-6)
        entropy = -(head_distribution * torch.log(head_distribution + 1e-6)).sum(dim=(2, 3))
        entropy = entropy / max(math.log(heads.shape[-2] * heads.shape[-1]), 1e-6)
        agreement = 1.0 - torch.abs(heads - prior_low).mean(dim=(2, 3))
        coverage = (heads >= heads.mean(dim=(2, 3), keepdim=True)).float().mean(dim=(2, 3))
        coverage_score = torch.exp(-torch.abs(coverage - 0.30) / 0.30)
        head_score = (
            0.70 * agreement + 0.15 * coverage_score
            - args.local_attention_entropy_weight * entropy
        )
        selected_count = min(max(args.local_attention_heads, 1), heads.size(1))
        selected_index = head_score.topk(selected_count, dim=1).indices
        selected = torch.gather(
            heads,
            dim=1,
            index=selected_index[..., None, None].expand(-1, -1, heads.size(2), heads.size(3)),
        )
        threshold = selected.mean(dim=(2, 3), keepdim=True) + (
            args.local_attention_alpha
            * selected.std(dim=(2, 3), keepdim=True, unbiased=False)
        )
        voted = torch.sigmoid(
            (selected - threshold) / max(args.local_attention_temperature, 1e-4)
        ).mean(dim=1, keepdim=True)
        attention_candidate, attention_confidence = robust_probability_fusion(
            [prior_low, voted],
            source_weights=[1.0, args.local_attention_blend],
            outlier_temperature=args.graph_fusion_temperature,
        )

    # Geometry controls *edges*, not the cross-image semantic feature space.
    local_candidate = geometry_local_affinity_refine(
        attention_candidate,
        graph_features,
        depths=depths,
        semantic_temperature=args.affinity_temp,
        depth_temperature=args.depth_affinity_temp,
        normal_temperature=args.depth_normal_temp,
        edge_temperature=args.depth_edge_temp,
        depth_weight=args.depth_affinity_weight,
        normal_weight=args.depth_normal_weight,
        edge_weight=args.depth_edge_weight,
        iterations=args.affinity_iters,
        residual=args.affinity_residual,
    )
    walk_seed, _ = robust_probability_fusion(
        [attention_candidate, local_candidate],
        source_weights=[0.80, 1.00],
        outlier_temperature=args.graph_fusion_temperature,
    )
    walk_candidate, walk_confidence = dual_seed_multiscale_graph_refine(
        walk_seed,
        graph_features,
        images,
        depths=depths,
        scales=args.graph_walk_scales,
        topk=args.graph_walk_topk,
        iterations=args.graph_walk_iters,
        restart=args.graph_walk_restart,
        foreground_quantile=args.graph_fg_quantile,
        background_quantile=args.graph_bg_quantile,
        semantic_temperature=args.graph_walk_semantic_temp,
        color_temperature=args.graph_walk_color_temp,
        color_weight=args.graph_walk_color_weight,
        spatial_weight=args.graph_walk_spatial_weight,
        spatial_sigma=args.graph_walk_spatial_sigma,
        depth_weight=args.depth_walk_weight,
        depth_temperature=args.depth_affinity_temp,
        normal_weight=args.depth_normal_weight,
        normal_temperature=args.depth_normal_temp,
        edge_weight=args.depth_edge_weight,
        edge_temperature=args.depth_edge_temp,
        geometry_rank_weight=args.depth_rank_weight,
        chunk_size=args.graph_walk_chunk,
        fusion_temperature=args.graph_fusion_temperature,
    )
    bootstrap_low, bootstrap_graph_confidence = robust_probability_fusion(
        [prior_low, attention_candidate, local_candidate, walk_candidate],
        source_weights=[0.45, 0.80, 1.00, 1.35],
        outlier_temperature=args.graph_fusion_temperature,
    )
    bootstrap_graph_confidence = bootstrap_graph_confidence * (
        0.45 + 0.20 * attention_confidence + 0.35 * walk_confidence
    ).clamp(0.0, 1.0)

    bootstrap = F.interpolate(bootstrap_low, size=target_size, mode="bilinear", align_corners=False)
    graph_confidence_full = F.interpolate(
        bootstrap_graph_confidence, size=target_size, mode="bilinear", align_corners=False
    )
    local_full = F.interpolate(local_candidate, size=target_size, mode="bilinear", align_corners=False)
    walk_full = F.interpolate(walk_candidate, size=target_size, mode="bilinear", align_corners=False)
    walk_confidence_full = F.interpolate(
        walk_confidence, size=target_size, mode="bilinear", align_corners=False
    )

    if args.native_refine_weight > 0.0 and epoch >= args.native_refine_start_epoch:
        native_refined = native_guided_refine(
            bootstrap,
            images,
            depths=depths,
            depth_weight=args.depth_native_weight,
            iterations=args.native_refine_iters,
            residual=args.native_refine_residual,
            temperature=args.native_refine_temp,
            max_side=args.native_refine_size,
            depth_temperature=args.depth_native_temp,
            normal_weight=args.depth_normal_weight,
            normal_temperature=args.depth_normal_temp,
            edge_weight=args.depth_edge_weight,
            edge_temperature=args.depth_edge_temp,
        )
        native_certainty = (2.0 * torch.abs(native_refined - 0.5)).clamp(0.0, 1.0)
        native_agreement = (1.0 - torch.abs(native_refined - bootstrap)).clamp(0.0, 1.0)
        native_gate = (
            args.native_refine_weight * native_certainty * (0.35 + 0.65 * native_agreement)
        ).clamp(0.0, 1.0)
        bootstrap = (1.0 - native_gate) * bootstrap + native_gate * native_refined
        graph_confidence_full = graph_confidence_full * (0.70 + 0.30 * native_agreement)

    # Learned depth correction is allowed to change polarity only in reliable,
    # uncertain areas; it is not a free-standing foreground predictor.
    depth_prior_progress = linear_ramp(
        epoch, args.depth_prior_start_epoch, args.depth_prior_ramp_epochs
    )
    depth_prior_full = prior
    depth_prior_gate = torch.zeros_like(bootstrap)
    raw_depth_prior = teacher_outputs.get("depth_corrected_prior")
    raw_depth_reliability = teacher_outputs.get("depth_prior_reliability")
    raw_depth_residual = teacher_outputs.get("depth_prior_residual")
    if (
        depth_prior_progress > 0.0
        and isinstance(raw_depth_prior, torch.Tensor)
        and isinstance(raw_depth_reliability, torch.Tensor)
        and isinstance(raw_depth_residual, torch.Tensor)
    ):
        depth_prior_full = F.interpolate(
            raw_depth_prior.float(), size=target_size, mode="bilinear", align_corners=False
        ).clamp(0.0, 1.0)
        depth_rel = F.interpolate(
            raw_depth_reliability.float(), size=target_size, mode="bilinear", align_corners=False
        ).clamp(0.0, 1.0)
        correction_strength = F.interpolate(
            raw_depth_residual.float().abs(), size=target_size, mode="bilinear", align_corners=False
        ).clamp(0.0, 1.0)
        bootstrap_uncertainty = (1.0 - 2.0 * torch.abs(bootstrap - 0.5)).clamp(0.0, 1.0)
        depth_prior_gate = (
            args.depth_prior_weight
            * depth_prior_progress
            * depth_rel
            * (3.0 * correction_strength).clamp(0.0, 1.0)
            * (0.30 + 0.70 * bootstrap_uncertainty)
        ).clamp(0.0, args.depth_prior_max_gate)
        depth_prior_agreement = (1.0 - torch.abs(depth_prior_full - bootstrap)).clamp(0.0, 1.0)
        bootstrap = (1.0 - depth_prior_gate) * bootstrap + depth_prior_gate * depth_prior_full
        graph_confidence_full = graph_confidence_full * (0.85 + 0.15 * depth_prior_agreement)

    bootstrap = sharpen_probability(bootstrap.clamp(0.0, 1.0), args.bootstrap_temperature)
    bootstrap_certainty = (2.0 * torch.abs(bootstrap - 0.5)).clamp(0.0, 1.0)
    teacher_certainty = (2.0 * torch.abs(teacher_family - 0.5)).clamp(0.0, 1.0)

    if epoch <= args.bootstrap_only_epochs:
        teacher_ramp = 0.0
    else:
        teacher_ramp = sigmoid_rampup(
            epoch - args.bootstrap_only_epochs, args.teacher_rampup_epochs
        )

    # Late teacher dominance: the fixed graph remains a fallback, not a 50% cap.
    if teacher_ramp <= 0.0:
        teacher_gate = torch.zeros_like(bootstrap)
        dynamic_pseudo = bootstrap
        dynamic_confidence = graph_confidence_full
    else:
        teacher_reliability = teacher_certainty * (0.70 + 0.30 * view_stability)
        graph_reliability = graph_confidence_full * (0.50 + 0.50 * bootstrap_certainty)
        relative_teacher = teacher_reliability / (
            teacher_reliability + graph_reliability + 1e-6
        )
        full_teacher_gate = (
            args.teacher_min_gate
            + (args.teacher_max_gate - args.teacher_min_gate) * relative_teacher
        )
        # Disagreement lowers trust mildly but never prevents a mature teacher
        # from correcting a systematically wrong fixed graph proposal.
        agreement = (1.0 - torch.abs(teacher_family - bootstrap)).clamp(0.0, 1.0)
        full_teacher_gate = full_teacher_gate * (0.85 + 0.15 * agreement)
        teacher_gate = (teacher_ramp * full_teacher_gate).clamp(0.0, args.teacher_max_gate)
        dynamic_pseudo = (
            (1.0 - teacher_gate) * bootstrap + teacher_gate * teacher_family
        ).clamp(0.0, 1.0)
        dynamic_confidence = (
            (1.0 - teacher_gate) * graph_confidence_full
            + teacher_gate * teacher_family_confidence
        ).clamp(0.0, 1.0)

    # Semantic-only dataset memory; geometry only gates its influence per image.
    memory_ramp = linear_ramp(
        epoch, args.prototype_refine_start_epoch, args.prototype_rampup_epochs
    )
    pseudo_low = F.interpolate(dynamic_pseudo, size=token_size, mode="bilinear", align_corners=False)
    token_geometry = build_depth_geometry_maps(depths, token_size)
    geometry_reliability = None if token_geometry is None else token_geometry["reliability"]
    geometry_edge = None if token_geometry is None else token_geometry["gradient"]
    pseudo_low, retrieval_probability, retrieval_certainty = prototype_memory.refine(
        pseudo_low,
        graph_features,
        strength=memory_ramp,
        blend=args.prototype_blend,
        geometry_reliability=geometry_reliability,
        geometry_edge=geometry_edge,
    )
    pseudo = F.interpolate(pseudo_low, size=target_size, mode="bilinear", align_corners=False)
    pseudo = sharpen_probability(pseudo.clamp(0.0, 1.0), args.pseudo_temperature)

    # Candidate agreement drives quality grading.  No weak spectral/plugin vote.
    quality_candidates_list: List[torch.Tensor] = [bootstrap, local_full, walk_full, pseudo]
    quality_weights_list: List[float] = [1.0, 0.85, 1.10, 1.0]
    if depth_prior_progress > 0.0 and float(depth_prior_gate.mean()) > 1e-6:
        quality_candidates_list.append(depth_prior_full)
        quality_weights_list.append(0.45 * args.depth_prior_weight * depth_prior_progress)
    if teacher_ramp > 0.0:
        quality_candidates_list.append(teacher_family)
        quality_weights_list.append(0.50 + 0.75 * teacher_ramp)
    candidates = torch.stack(quality_candidates_list, dim=1).clamp(0.0, 1.0)
    candidate_weights = candidates.new_tensor(quality_weights_list).view(1, -1, 1, 1, 1)
    candidate_weight_sum = candidate_weights.sum(dim=1).clamp_min(1e-6)
    candidate_mean = (candidates * candidate_weights).sum(dim=1) / candidate_weight_sum
    candidate_variance = (
        candidate_weights * (candidates - candidate_mean.unsqueeze(1)).square()
    ).sum(dim=1) / candidate_weight_sum
    entropy = -(
        candidate_mean.clamp_min(1e-6) * torch.log(candidate_mean.clamp_min(1e-6))
        + (1.0 - candidate_mean).clamp_min(1e-6)
        * torch.log((1.0 - candidate_mean).clamp_min(1e-6))
    ) / math.log(2.0)
    entropy_confidence = (1.0 - entropy).clamp(0.0, 1.0)
    variance_confidence = torch.exp(-args.quality_variance_gamma * candidate_variance).clamp(0.0, 1.0)
    pseudo_agreement = (
        1.0 - torch.abs(candidates - pseudo.unsqueeze(1)).mean(dim=1)
    ).clamp(0.0, 1.0)

    retrieval_probability_full = F.interpolate(
        retrieval_probability, size=target_size, mode="bilinear", align_corners=False
    )
    retrieval_certainty_full = F.interpolate(
        retrieval_certainty, size=target_size, mode="bilinear", align_corners=False
    )
    retrieval_agreement = (1.0 - torch.abs(retrieval_probability_full - pseudo)).clamp(0.0, 1.0)
    retrieval_active = float(prototype_memory.filled >= prototype_memory.min_ready)
    retrieval_agreement = retrieval_agreement * retrieval_active

    teacher_reliability_for_quality = teacher_ramp * teacher_certainty * (
        0.70 + 0.30 * view_stability
    )
    heuristic_pixel_quality = (
        0.34 * graph_confidence_full
        + 0.20 * walk_confidence_full
        + 0.18 * entropy_confidence * variance_confidence
        + 0.16 * dynamic_confidence
        + 0.06 * pseudo_agreement
        + 0.06 * teacher_reliability_for_quality
    ).clamp(0.0, 1.0)
    heuristic_pixel_quality = (
        (1.0 - 0.10 * retrieval_active) * heuristic_pixel_quality
        + 0.10 * retrieval_active * retrieval_certainty_full * retrieval_agreement
    ).clamp(0.0, 1.0)

    pseudo_area = pseudo.mean(dim=(2, 3), keepdim=True)
    invalid = (pseudo_area < args.min_pseudo_area) | (pseudo_area > args.max_pseudo_area)
    pseudo = torch.where(invalid, dynamic_pseudo, pseudo)
    heuristic_pixel_quality = torch.where(
        invalid,
        0.55 * dynamic_confidence * (2.0 * torch.abs(dynamic_pseudo - 0.5)).clamp(0.0, 1.0),
        heuristic_pixel_quality,
    )

    similarity_candidates = F.interpolate(
        candidates.flatten(0, 1),
        size=(args.structure_size, args.structure_size),
        mode="bilinear",
        align_corners=False,
    ).view(
        candidates.size(0), candidates.size(1), 1,
        args.structure_size, args.structure_size,
    )
    similarity_score = _pairwise_candidate_similarity(similarity_candidates)
    structure = _structural_quality(pseudo, args)
    pixel_score = heuristic_pixel_quality.mean(dim=(1, 2, 3)).clamp_min(1e-4)
    graph_image_score = graph_confidence_full.mean(dim=(1, 2, 3)).clamp_min(1e-4)
    heuristic_image_score = (
        similarity_score.clamp_min(1e-4).pow(0.35)
        * pixel_score.pow(0.20)
        * graph_image_score.pow(0.15)
        * structure["area_score"].clamp_min(1e-4).pow(0.08)
        * structure["fragmentation_score"].clamp_min(1e-4).pow(0.14)
        * structure["border_score"].clamp_min(1e-4).pow(0.08)
    ).clamp(0.0, 1.0)
    heuristic_image_score = torch.where(
        invalid.flatten(1).any(dim=1), 0.50 * heuristic_image_score, heuristic_image_score
    )

    grades, low_threshold, high_threshold = quality_tracker.update_and_classify(
        heuristic_image_score
    )
    quality_head_ramp = sigmoid_rampup(
        max(epoch - args.quality_head_start_epoch, 0), args.quality_head_rampup_epochs
    )
    learned_blend = args.quality_head_blend * quality_head_ramp
    confidence = heuristic_pixel_quality
    pixel_quality_logits = teacher_outputs.get("pixel_quality_logits")
    if isinstance(pixel_quality_logits, torch.Tensor):
        learned_pixel_quality = torch.sigmoid(
            F.interpolate(
                pixel_quality_logits.float(), size=target_size, mode="bilinear", align_corners=False
            )
        )
        confidence = (
            (1.0 - learned_blend) * heuristic_pixel_quality
            + learned_blend * learned_pixel_quality
        )

    image_quality_score = heuristic_image_score
    image_quality_logits = teacher_outputs.get("image_quality_logits")
    if isinstance(image_quality_logits, torch.Tensor):
        grade_probability = F.softmax(image_quality_logits.float(), dim=1)
        grade_values = torch.tensor(
            [0.15, 0.55, 0.90], device=grade_probability.device, dtype=grade_probability.dtype
        )
        learned_image_score = grade_probability @ grade_values
        image_quality_score = (
            (1.0 - learned_blend) * heuristic_image_score
            + learned_blend * learned_image_score
        )

    inserted_prototypes = 0
    pseudo_area_score = pseudo.mean(dim=(1, 2, 3))
    view_stability_score = view_stability.mean(dim=(1, 2, 3)).clamp(0.0, 1.0)
    if epoch >= args.prototype_update_start_epoch and teacher_ramp >= args.prototype_min_teacher_ramp:
        graph_threshold = torch.quantile(graph_image_score.detach(), args.prototype_graph_quantile)
        eligible = (
            (grades == 2)
            & (heuristic_image_score >= args.prototype_absolute_quality)
            & (graph_image_score >= graph_threshold)
            & (view_stability_score >= args.prototype_min_view_stability)
            & (pseudo_area_score >= args.prototype_min_area)
            & (pseudo_area_score <= args.prototype_max_area)
        )
        inserted_prototypes = prototype_memory.update(
            graph_features,
            pseudo,
            confidence,
            grades,
            eligibility=eligible,
            max_insertions=args.prototype_max_insertions,
        )

    result: Dict[str, torch.Tensor | float] = {
        "pseudo": pseudo.detach(),
        "confidence": confidence.clamp(0.0, 1.0).detach(),
        "pixel_quality_target": heuristic_pixel_quality.clamp(0.0, 1.0).detach(),
        "quality_grades": grades.detach(),
        "image_quality_score": image_quality_score.clamp(0.0, 1.0).detach(),
        "heuristic_image_score": heuristic_image_score.detach(),
        "teacher_probability": dynamic_pseudo.detach(),
        "teacher_certainty": dynamic_confidence.detach(),
        "similarity_score": similarity_score.detach(),
        "candidate_variance": candidate_variance.mean(dim=(1, 2, 3)).detach(),
        "retrieval_agreement": retrieval_agreement.mean(dim=(1, 2, 3)).detach(),
        "graph_confidence": graph_confidence_full.mean(dim=(1, 2, 3)).detach(),
        "walk_confidence": walk_confidence.mean(dim=(1, 2, 3)).detach(),
        "view_stability": view_stability.mean(dim=(1, 2, 3)).clamp(0.0, 1.0).detach(),
        "pseudo_area": pseudo.mean(dim=(1, 2, 3)).detach(),
        "pseudo_binary_area": (pseudo >= 0.5).float().mean(dim=(1, 2, 3)).detach(),
        "prior_binary_area": (prior >= 0.5).float().mean(dim=(1, 2, 3)).detach(),
        "depth_prior_progress": float(depth_prior_progress),
        "depth_prior_gate": depth_prior_gate.mean(dim=(1, 2, 3)).detach(),
        "teacher_ramp": float(teacher_ramp),
        "teacher_gate": teacher_gate.mean(dim=(1, 2, 3)).detach(),
        "inserted_prototypes": float(inserted_prototypes),
        "prototype_fill": float(prototype_memory.filled / prototype_memory.queue_size),
        "low_threshold": low_threshold,
        "high_threshold": high_threshold,
    }
    result.update({name: value.detach() for name, value in structure.items()})
    return result


def strong_augment_normalized(
    images: torch.Tensor,
    noise_std: float,
    brightness: float,
    contrast: float,
    saturation: float,
    blur_probability: float,
) -> torch.Tensor:
    """Photometric-only augmentation; pseudo labels remain spatially aligned."""
    device = images.device
    dtype = images.dtype
    mean = IMAGENET_MEAN.to(device=device, dtype=dtype)
    std = IMAGENET_STD.to(device=device, dtype=dtype)
    x = (images * std + mean).clamp(0.0, 1.0)
    batch = x.size(0)

    if brightness > 0:
        factor = 1.0 + (
            2.0 * torch.rand(batch, 1, 1, 1, device=device) - 1.0
        ) * brightness
        x = x * factor
    if contrast > 0:
        factor = 1.0 + (
            2.0 * torch.rand(batch, 1, 1, 1, device=device) - 1.0
        ) * contrast
        image_mean = x.mean(dim=(2, 3), keepdim=True)
        x = (x - image_mean) * factor + image_mean
    if saturation > 0:
        factor = 1.0 + (
            2.0 * torch.rand(batch, 1, 1, 1, device=device) - 1.0
        ) * saturation
        gray = x.mean(dim=1, keepdim=True)
        x = (x - gray) * factor + gray
    if noise_std > 0:
        x = x + noise_std * torch.randn_like(x)
    if blur_probability > 0 and torch.rand((), device=device) < blur_probability:
        x = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)

    x = x.clamp(0.0, 1.0)
    return (x - mean) / std


def get_advanced_weight(
    epoch: int,
    start_epoch: int,
    rampup_length: int,
) -> float:
    if epoch < start_epoch:
        return 0.0
    return sigmoid_rampup(epoch - start_epoch, rampup_length)


def create_optimizer(
    model: torch.nn.Module,
    lr: float,
    weight_decay: float,
) -> optim.Optimizer:
    encoder_params: List[torch.nn.Parameter] = []
    geometry_params: List[torch.nn.Parameter] = []
    main_params: List[torch.nn.Parameter] = []
    no_decay: List[torch.nn.Parameter] = []
    no_decay_geometry: List[torch.nn.Parameter] = []
    geometry_prefixes = ("depth_geometry.", "geometry_mixer.", "depth_correction.")
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad or name.startswith("backbone."):
            continue
        is_geometry = name.startswith(geometry_prefixes)
        if parameter.ndim == 1 or name.endswith(".bias") or "slots_" in name:
            (no_decay_geometry if is_geometry else no_decay).append(parameter)
        elif is_geometry:
            geometry_params.append(parameter)
        elif name.startswith(("encoder.", "slot_attention.")):
            encoder_params.append(parameter)
        else:
            main_params.append(parameter)
    groups = [
        {"params": main_params, "lr": lr, "weight_decay": weight_decay},
        {"params": encoder_params, "lr": lr * 0.5, "weight_decay": weight_decay},
        {"params": geometry_params, "lr": lr * 1.25, "weight_decay": weight_decay},
        {"params": no_decay, "lr": lr, "weight_decay": 0.0},
        {"params": no_decay_geometry, "lr": lr * 1.25, "weight_decay": 0.0},
    ]
    return optim.AdamW(
        [group for group in groups if group["params"]], betas=(0.9, 0.999)
    )


def create_scheduler(
    optimizer: optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return max(step + 1, 1) / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_one_epoch(
    train_loader: DataLoader,
    student: torch.nn.Module,
    teacher: torch.nn.Module,
    criterion: UCODCrossLoss,
    optimizer: optim.Optimizer,
    scheduler,
    epoch: int,
    args: argparse.Namespace,
    scaler,
    device: torch.device,
    global_step: int,
    quality_tracker: QualityThresholdTracker,
    prototype_memory: CrossImagePrototypeQueue,
) -> Tuple[Dict[str, float], int]:
    student.train()
    teacher.eval()
    loss_names = (
        "total", "graded", "seg", "aux", "edge", "smooth", "consistency",
        "high_reg", "contrast", "slot", "trust", "pixel_quality", "image_quality",
        "depth_reconstruction", "depth_smooth", "depth_boundary",
        "depth_relation", "depth_correction",
    )
    stat_names = (
        "confidence", "quality_score", "similarity", "components",
        "largest_component", "border_sides", "retrieval_agreement",
        "graph_confidence", "walk_confidence", "view_stability",
        "pseudo_area", "pseudo_binary_area", "prior_binary_area",
        "output_mean", "output_binary_area", "inserted_prototypes",
        "teacher_ramp", "teacher_gate", "prototype_fill",
        "depth_fusion", "depth_gate", "geometry_mixer_gate",
        "geometry_mixer_entropy", "depth_prior_progress", "depth_prior_gate",
        "low_ratio", "normal_ratio", "high_ratio",
    )
    meters = {name: AverageMeter() for name in (*loss_names, *stat_names)}
    advanced_weight = get_advanced_weight(
        epoch, args.advanced_start_epoch, args.advanced_rampup
    )
    amp_enabled = args.amp and device.type == "cuda"

    for iteration, batch_data in enumerate(train_loader):
        if len(batch_data) == 4:
            images, _, depths, _ = batch_data
            depths = depths.to(device, non_blocking=True)
        else:
            images, _, _ = batch_data
            depths = None
        images = images.to(device, non_blocking=True)
        batch, _, height, width = images.shape
        optimizer.zero_grad(set_to_none=True)

        with torch.no_grad():
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                teacher_outputs = teacher(images, depths)
                teacher_flip_outputs = None
                if args.teacher_flip_view and epoch >= args.teacher_flip_start_epoch:
                    flip_depths = (
                        torch.flip(depths, dims=[3]) if isinstance(depths, torch.Tensor) else None
                    )
                    raw_flip_outputs = teacher(torch.flip(images, dims=[3]), flip_depths)
                    raw_flip_mask = raw_flip_outputs.get("mask")
                    raw_flip_aux = raw_flip_outputs.get("aux_masks", [])
                    if isinstance(raw_flip_mask, torch.Tensor):
                        teacher_flip_outputs = {
                            "mask": torch.flip(raw_flip_mask, dims=[3]),
                            "aux_masks": [
                                torch.flip(value, dims=[3])
                                for value in raw_flip_aux
                                if isinstance(value, torch.Tensor)
                            ] if isinstance(raw_flip_aux, list) else [],
                        }
            targets = build_pseudo_labels(
                teacher_outputs,
                images,
                (height, width),
                epoch,
                args,
                quality_tracker,
                prototype_memory,
                teacher_flip_outputs=teacher_flip_outputs,
                depths=depths,
            )

        # Only photometric/noise perturbations are used.  Geometry remains intact;
        # no artificial CutMix depth discontinuity is introduced.
        strong_images = strong_augment_normalized(
            images,
            noise_std=args.strong_noise_std,
            brightness=args.strong_brightness,
            contrast=args.strong_contrast,
            saturation=args.strong_saturation,
            blur_probability=args.strong_blur_probability,
        )
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            student_outputs = student(strong_images, depths)
            losses = criterion(
                student_outputs,
                targets["pseudo"],
                targets["confidence"],
                targets["quality_grades"],
                targets["image_quality_score"],
                targets["pixel_quality_target"],
                targets["teacher_probability"],
                targets["teacher_certainty"],
                strong_images,
                depths=depths,
                advanced_weight=advanced_weight,
            )

        scaler.scale(losses["total"]).backward()
        scaler.unscale_(optimizer)
        grad_norm = clip_gradient(optimizer, args.clip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        global_step += 1
        update_ema_variables(student, teacher, args.ema_decay, global_step)

        for name in loss_names:
            meters[name].update(float(losses[name].detach()), batch)
        grades = targets["quality_grades"]
        assert isinstance(grades, torch.Tensor)
        stat_values = {
            "confidence": targets["confidence"].mean(),
            "quality_score": targets["heuristic_image_score"].mean(),
            "similarity": targets["similarity_score"].mean(),
            "components": targets["component_count"].mean(),
            "largest_component": targets["largest_component_ratio"].mean(),
            "border_sides": targets["border_sides"].mean(),
            "retrieval_agreement": targets["retrieval_agreement"].mean(),
            "graph_confidence": targets["graph_confidence"].mean(),
            "walk_confidence": targets["walk_confidence"].mean(),
            "view_stability": targets["view_stability"].mean(),
            "pseudo_area": targets["pseudo_area"].mean(),
            "pseudo_binary_area": targets["pseudo_binary_area"].mean(),
            "prior_binary_area": targets["prior_binary_area"].mean(),
            "output_mean": torch.sigmoid(student_outputs["mask"]).mean(),
            "output_binary_area": (torch.sigmoid(student_outputs["mask"]) >= 0.5).float().mean(),
            "inserted_prototypes": torch.tensor(float(targets["inserted_prototypes"]), device=device),
            "teacher_ramp": torch.tensor(float(targets["teacher_ramp"]), device=device),
            "teacher_gate": targets["teacher_gate"].mean(),
            "prototype_fill": torch.tensor(float(targets["prototype_fill"]), device=device),
            "depth_fusion": student_outputs.get(
                "depth_fusion_energy", student_outputs["mask"].new_zeros((batch,))
            ).mean(),
            "depth_gate": student_outputs.get(
                "depth_gate_mean", student_outputs["mask"].new_zeros((batch,))
            ).mean(),
            "geometry_mixer_gate": student_outputs.get(
                "geometry_mixer_gate", student_outputs["mask"].new_zeros((batch,))
            ).mean(),
            "geometry_mixer_entropy": student_outputs.get(
                "geometry_mixer_entropy", student_outputs["mask"].new_zeros((batch,))
            ).mean(),
            "depth_prior_progress": torch.tensor(
                float(targets["depth_prior_progress"]), device=device
            ),
            "depth_prior_gate": targets["depth_prior_gate"].mean(),
            "low_ratio": (grades == 0).float().mean(),
            "normal_ratio": (grades == 1).float().mean(),
            "high_ratio": (grades == 2).float().mean(),
        }
        for name, value in stat_values.items():
            assert isinstance(value, torch.Tensor)
            meters[name].update(float(value.detach()), batch)

        if iteration % args.log_interval == 0 or iteration == len(train_loader) - 1:
            lr = optimizer.param_groups[0]["lr"]
            logging.info(
                "Epoch [%d/%d] Iter [%d/%d] "
                "loss=%.4f seg=%.4f cons=%.4f drel=%.4f dbnd=%.4f "
                "Q=%.3f SIM=%.3f G=%.3f W=%.3f VS=%.3f TR=%.3f TG=%.3f "
                "PA=%.3f PB=%.3f PRA=%.3f OM=%.3f OA=%.3f "
                "RET=%.3f MEM=%.2f INS=%.0f DF=%.4f DG=%.3f GM=%.3f GE=%.3f DPR=%.3f "
                "grades=%.2f/%.2f/%.2f thr=%.3f/%.3f adv=%.3f grad=%.3f lr=%.2e",
                epoch, args.epochs, iteration, len(train_loader),
                meters["total"].val, meters["seg"].val, meters["consistency"].val,
                meters["depth_relation"].val, meters["depth_boundary"].val,
                meters["quality_score"].val, meters["similarity"].val,
                meters["graph_confidence"].val, meters["walk_confidence"].val,
                meters["view_stability"].val, meters["teacher_ramp"].val,
                meters["teacher_gate"].val, meters["pseudo_area"].val,
                meters["pseudo_binary_area"].val, meters["prior_binary_area"].val,
                meters["output_mean"].val, meters["output_binary_area"].val,
                meters["retrieval_agreement"].val, meters["prototype_fill"].val,
                meters["inserted_prototypes"].val, meters["depth_fusion"].val,
                meters["depth_gate"].val, meters["geometry_mixer_gate"].val,
                meters["geometry_mixer_entropy"].val, meters["depth_prior_gate"].val,
                meters["low_ratio"].val, meters["normal_ratio"].val,
                meters["high_ratio"].val, float(targets["low_threshold"]),
                float(targets["high_threshold"]), advanced_weight, grad_norm, lr,
            )

    return {name: meter.avg for name, meter in meters.items()}, global_step


@torch.no_grad()
def evaluate_model(
    loader: DataLoader,
    model: torch.nn.Module,
    device: torch.device,
    args: argparse.Namespace,
    use_depth: bool = True,
) -> Dict[str, float]:
    model.eval()
    metric_names = ("mae", "dice", "iou", "fbeta")
    meters = {name: AverageMeter() for name in metric_names}
    beta2 = 0.3
    amp_enabled = args.amp and device.type == "cuda"

    def update_metrics(probability: torch.Tensor, target: torch.Tensor) -> None:
        prediction = (probability >= 0.5).float()
        tp = (prediction * target).sum(dim=(1, 2, 3))
        fp = (prediction * (1.0 - target)).sum(dim=(1, 2, 3))
        fn = ((1.0 - prediction) * target).sum(dim=(1, 2, 3))
        precision = (tp + 1.0) / (tp + fp + 1.0)
        recall = (tp + 1.0) / (tp + fn + 1.0)
        values = {
            "mae": torch.abs(probability - target).mean(dim=(1, 2, 3)),
            "dice": (2.0 * tp + 1.0) / (2.0 * tp + fp + fn + 1.0),
            "iou": (tp + 1.0) / (tp + fp + fn + 1.0),
            "fbeta": (1.0 + beta2) * precision * recall
            / (beta2 * precision + recall + 1e-6),
        }
        for name, metric in values.items():
            for scalar in metric:
                meters[name].update(float(scalar), 1)

    dataset = loader.dataset
    for batch_data in loader:
        if len(batch_data) == 4:
            images, masks, depths, metadata = batch_data
            depths = depths.to(device, non_blocking=True)
        else:
            images, masks, metadata = batch_data
            depths = None
        images = images.to(device, non_blocking=True)
        model_depths = depths
        if not use_depth and isinstance(depths, torch.Tensor):
            model_depths = torch.zeros_like(depths)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            outputs = model(images, model_depths)
            probability = torch.sigmoid(outputs["mask"]).float()
            if args.flip_tta:
                flipped_depths = (
                    torch.flip(model_depths, dims=[3])
                    if isinstance(model_depths, torch.Tensor) else None
                )
                flipped_outputs = model(torch.flip(images, dims=[3]), flipped_depths)
                flipped_probability = torch.sigmoid(flipped_outputs["mask"]).float()
                probability = 0.5 * (
                    probability + torch.flip(flipped_probability, dims=[3])
                )
        probability = probability.clamp(0.0, 1.0)

        native_names = metadata if isinstance(metadata, (list, tuple)) else None
        if args.native_resolution_eval and native_names is not None and all(
            isinstance(name, str) for name in native_names
        ):
            if not hasattr(dataset, "_find_gt_path"):
                raise RuntimeError("Native-resolution evaluation requires CODDataset metadata.")
            for index, image_name in enumerate(native_names):
                gt_path = dataset._find_gt_path(Path(image_name).stem)
                if gt_path is None:
                    raise FileNotFoundError(f"GT not found for evaluation image: {image_name}")
                gt_image = ImageOps.exif_transpose(Image.open(gt_path)).convert("L")
                gt_array = np.asarray(gt_image, dtype=np.float32) / 255.0
                target = torch.from_numpy((gt_array >= 0.5).astype(np.float32))[None, None].to(device)
                resized = F.interpolate(
                    probability[index:index + 1],
                    size=target.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
                update_metrics(resized, target)
        else:
            masks = masks.to(device, non_blocking=True)
            update_metrics(probability, masks)
    return {name: meter.avg for name, meter in meters.items()}


def _trainable_state_dict(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    return {
        name: value
        for name, value in model.state_dict().items()
        if not name.startswith("backbone.")
    }


def save_checkpoint(
    path: Path,
    student: torch.nn.Module,
    teacher: torch.nn.Module,
    optimizer: optim.Optimizer,
    scheduler,
    scaler,
    quality_tracker: QualityThresholdTracker,
    prototype_memory: CrossImagePrototypeQueue,
    epoch: int,
    global_step: int,
    best_mae: float,
    args: argparse.Namespace,
) -> None:
    checkpoint = {
        "version": "UCOD-GeometryV3",
        "student_state_dict": _trainable_state_dict(student),
        "teacher_trainable_state_dict": _trainable_state_dict(teacher),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "quality_tracker": quality_tracker.state_dict(),
        "prototype_memory": prototype_memory.state_dict(),
        "epoch": epoch,
        "global_step": global_step,
        "best_mae": best_mae,
        "args": vars(args),
    }
    torch.save(checkpoint, path)


def _load_model_flexible(
    model: torch.nn.Module,
    state: Mapping[str, torch.Tensor],
    label: str,
) -> None:
    model_state = model.state_dict()
    compatible: Dict[str, torch.Tensor] = {}
    skipped_shapes: List[str] = []
    unexpected: List[str] = []
    for name, value in state.items():
        if name not in model_state:
            unexpected.append(name)
        elif model_state[name].shape != value.shape:
            skipped_shapes.append(
                f"{name}: checkpoint={tuple(value.shape)} model={tuple(model_state[name].shape)}"
            )
        else:
            compatible[name] = value
    incompatible = model.load_state_dict(compatible, strict=False)
    if skipped_shapes:
        logging.warning("%s skipped shape-mismatched keys: %s", label, skipped_shapes)
    if incompatible.missing_keys:
        logging.warning("%s missing keys: %s", label, incompatible.missing_keys)
    if unexpected or incompatible.unexpected_keys:
        logging.warning(
            "%s unexpected keys: %s",
            label,
            unexpected + list(incompatible.unexpected_keys),
        )


def load_checkpoint(
    path: str,
    student: torch.nn.Module,
    teacher: torch.nn.Module,
    optimizer: optim.Optimizer,
    scheduler,
    scaler,
    quality_tracker: QualityThresholdTracker,
    prototype_memory: CrossImagePrototypeQueue,
    device: torch.device,
) -> Tuple[int, int, float]:
    checkpoint = torch.load(path, map_location="cpu")
    _load_model_flexible(student, checkpoint["student_state_dict"], "student")

    teacher_state = teacher.state_dict()
    teacher_state.update(checkpoint.get("teacher_trainable_state_dict", {}))
    _load_model_flexible(teacher, teacher_state, "teacher")

    try:
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
    except (KeyError, ValueError) as error:
        logging.warning(
            "Optimizer/scheduler state was not restored after architecture change: %s",
            error,
        )
    try:
        scaler_state = checkpoint.get("scaler")
        if scaler_state:
            scaler.load_state_dict(scaler_state)
    except (KeyError, ValueError) as error:
        logging.warning("GradScaler state was not restored: %s", error)

    tracker_state = checkpoint.get("quality_tracker")
    if tracker_state:
        quality_tracker.load_state_dict(tracker_state)
    memory_state = checkpoint.get("prototype_memory")
    if isinstance(memory_state, Mapping):
        prototype_memory.load_state_dict(memory_state, device)
    return (
        int(checkpoint.get("epoch", 0)) + 1,
        int(checkpoint.get("global_step", 0)),
        float(checkpoint.get("best_mae", 1.0)),
    )


def build_loader(
    dataset: CODDataset,
    batch_size: int,
    shuffle: bool,
    workers: int,
    drop_last: bool,
) -> DataLoader:
    kwargs = dict(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        drop_last=drop_last,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_worker,
    )
    if workers > 0:
        kwargs.update(persistent_workers=True, prefetch_factor=2)
    return DataLoader(**kwargs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--trainsize", type=int, default=352)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=6)
    parser.add_argument("--train_path", type=str, default="/home/zhangqing/LZM/data/TrainDataset")
    parser.add_argument("--val_path", type=str, default="/home/zhangqing/LZM/data/CAMO")
    parser.add_argument("--save_path", type=str, default="./snapshots/UCOD_GeometryV3")
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--log_interval", type=int, default=20)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--dino_repo", type=str, default="/home/zhangqing/LZM/NewNet/dino")
    parser.add_argument("--dino_model", type=str, default="dino_vits8")
    parser.add_argument("--dino_source", choices=("local", "github"), default="local")
    parser.add_argument("--patch_size", type=int, default=8)
    parser.add_argument("--decoder_dim", type=int, default=96)
    parser.add_argument("--num_slots", type=int, default=4)

    # RGB-D geometry.  Depth controls local relations rather than being concatenated
    # into the DINO cross-image semantic space.
    parser.add_argument("--depth_folder", type=str, default="Depth")
    parser.add_argument("--require_depth", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--depth_zero_is_invalid", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--depth_affinity_weight", type=float, default=1.35)
    parser.add_argument("--depth_walk_weight", type=float, default=1.35)
    parser.add_argument("--depth_native_weight", type=float, default=1.25)
    parser.add_argument("--depth_affinity_temp", type=float, default=0.10)
    parser.add_argument("--depth_native_temp", type=float, default=0.08)
    parser.add_argument("--depth_normal_weight", type=float, default=0.60)
    parser.add_argument("--depth_normal_temp", type=float, default=0.25)
    parser.add_argument("--depth_edge_weight", type=float, default=1.00)
    parser.add_argument("--depth_edge_temp", type=float, default=0.12)
    parser.add_argument("--depth_rank_weight", type=float, default=0.40)

    # Trainable correction is delayed until the geometry encoder has received
    # several epochs of direct relation/reconstruction supervision.
    parser.add_argument("--depth_prior_start_epoch", type=int, default=4)
    parser.add_argument("--depth_prior_ramp_epochs", type=int, default=6)
    parser.add_argument("--depth_prior_weight", type=float, default=0.65)
    parser.add_argument("--depth_prior_max_gate", type=float, default=0.45)
    parser.add_argument("--depth_reconstruction_weight", type=float, default=0.06)
    parser.add_argument("--depth_smooth_weight", type=float, default=0.04)
    parser.add_argument("--depth_boundary_weight", type=float, default=0.08)
    parser.add_argument("--depth_relation_weight", type=float, default=0.08)
    parser.add_argument("--depth_correction_weight", type=float, default=0.02)

    # Teacher evolution.  At full ramp the teacher is deliberately dominant;
    # bootstrap remains a fallback instead of retaining 50% fixed weight.
    parser.add_argument("--ema_decay", type=float, default=0.996)
    parser.add_argument("--bootstrap_only_epochs", type=int, default=4)
    parser.add_argument("--teacher_rampup_epochs", type=int, default=8)
    parser.add_argument("--teacher_min_gate", type=float, default=0.55)
    parser.add_argument("--teacher_max_gate", type=float, default=0.90)
    parser.add_argument("--teacher_flip_view", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--teacher_flip_start_epoch", type=int, default=6)

    parser.add_argument("--bootstrap_temperature", type=float, default=0.82)
    parser.add_argument("--pseudo_temperature", type=float, default=0.75)
    parser.add_argument("--min_pseudo_area", type=float, default=0.01)
    parser.add_argument("--max_pseudo_area", type=float, default=0.85)
    parser.add_argument("--affinity_temp", type=float, default=0.07)
    parser.add_argument("--affinity_iters", type=int, default=2)
    parser.add_argument("--affinity_residual", type=float, default=0.35)
    parser.add_argument("--graph_fusion_temperature", type=float, default=0.18)
    parser.add_argument("--dynamic_fusion_temperature", type=float, default=0.20)

    # Foreground/background dual-seed geometry-aware random walk.
    parser.add_argument("--graph_walk_scales", type=str, default="1,2,4")
    parser.add_argument("--graph_walk_topk", type=int, default=12)
    parser.add_argument("--graph_walk_iters", type=int, default=6)
    parser.add_argument("--graph_walk_restart", type=float, default=0.35)
    parser.add_argument("--graph_fg_quantile", type=float, default=0.82)
    parser.add_argument("--graph_bg_quantile", type=float, default=0.18)
    parser.add_argument("--graph_walk_semantic_temp", type=float, default=0.10)
    parser.add_argument("--graph_walk_color_temp", type=float, default=0.08)
    parser.add_argument("--graph_walk_color_weight", type=float, default=0.40)
    parser.add_argument("--graph_walk_spatial_weight", type=float, default=0.10)
    parser.add_argument("--graph_walk_spatial_sigma", type=float, default=0.35)
    parser.add_argument("--graph_walk_chunk", type=int, default=384)

    # Frozen DINO multi-head bootstrap.
    parser.add_argument("--local_attention_heads", type=int, default=3)
    parser.add_argument("--local_attention_entropy_weight", type=float, default=0.35)
    parser.add_argument("--local_attention_alpha", type=float, default=0.75)
    parser.add_argument("--local_attention_temperature", type=float, default=0.10)
    parser.add_argument("--local_attention_blend", type=float, default=0.85)

    # Native RGB-D boundary propagation.
    parser.add_argument("--native_refine_start_epoch", type=int, default=1)
    parser.add_argument("--native_refine_weight", type=float, default=0.25)
    parser.add_argument("--native_refine_iters", type=int, default=2)
    parser.add_argument("--native_refine_residual", type=float, default=0.58)
    parser.add_argument("--native_refine_temp", type=float, default=0.08)
    parser.add_argument("--native_refine_size", type=int, default=176)

    # Semantic-only cross-image memory.  Geometry gates retrieval locally.
    parser.add_argument("--prototype_queue_size", type=int, default=128)
    parser.add_argument("--prototype_topk", type=int, default=8)
    parser.add_argument("--prototype_temperature", type=float, default=0.12)
    parser.add_argument("--prototype_min_ready", type=int, default=12)
    parser.add_argument("--prototype_rampup_epochs", type=int, default=6)
    parser.add_argument("--prototype_blend", type=float, default=0.20)
    parser.add_argument("--prototype_update_start_epoch", type=int, default=8)
    parser.add_argument("--prototype_refine_start_epoch", type=int, default=9)
    parser.add_argument("--prototype_min_teacher_ramp", type=float, default=0.50)
    parser.add_argument("--prototype_absolute_quality", type=float, default=0.52)
    parser.add_argument("--prototype_graph_quantile", type=float, default=0.60)
    parser.add_argument("--prototype_min_view_stability", type=float, default=0.85)
    parser.add_argument("--prototype_min_area", type=float, default=0.03)
    parser.add_argument("--prototype_max_area", type=float, default=0.65)
    parser.add_argument("--prototype_max_insertions", type=int, default=2)

    # Reliability grading and structure checks.
    parser.add_argument("--quality_variance_gamma", type=float, default=4.0)
    parser.add_argument("--quality_head_start_epoch", type=int, default=5)
    parser.add_argument("--quality_head_rampup_epochs", type=int, default=10)
    parser.add_argument("--quality_head_blend", type=float, default=0.25)
    parser.add_argument("--quality_low_quantile", type=float, default=0.20)
    parser.add_argument("--quality_high_quantile", type=float, default=0.70)
    parser.add_argument("--quality_threshold_momentum", type=float, default=0.90)
    parser.add_argument("--quality_threshold_min_gap", type=float, default=0.08)
    parser.add_argument("--structure_size", type=int, default=64)
    parser.add_argument("--fragment_penalty", type=float, default=0.20)
    parser.add_argument("--border_side_penalty", type=float, default=0.12)
    parser.add_argument("--border_pixel_penalty", type=float, default=0.80)

    parser.add_argument("--advanced_start_epoch", type=int, default=8)
    parser.add_argument("--advanced_rampup", type=int, default=10)
    parser.add_argument("--warmup_epochs", type=float, default=2.0)
    parser.add_argument("--strong_noise_std", type=float, default=0.025)
    parser.add_argument("--strong_brightness", type=float, default=0.30)
    parser.add_argument("--strong_contrast", type=float, default=0.30)
    parser.add_argument("--strong_saturation", type=float, default=0.20)
    parser.add_argument("--strong_blur_probability", type=float, default=0.20)

    parser.add_argument("--flip_tta", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--native_resolution_eval", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--depth_ablation_interval", type=int, default=5,
        help="Evaluate the student with depth disabled every N epochs; 0 disables it.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    save_dir = Path(args.save_path)
    save_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(message)s",
        handlers=[
            logging.FileHandler(save_dir / "train.log", mode="a", encoding="utf-8"),
            logging.StreamHandler(),
        ],
        force=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    student = UCODSegmentationNet(
        dino_repo=args.dino_repo,
        dino_model=args.dino_model,
        dino_source=args.dino_source,
        patch_size=args.patch_size,
        decoder_dim=args.decoder_dim,
        num_slots=args.num_slots,
    )
    teacher = UCODSegmentationNet(
        backbone=student.backbone,
        patch_size=args.patch_size,
        decoder_dim=args.decoder_dim,
        num_slots=args.num_slots,
    )
    teacher.load_state_dict(student.state_dict())
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    student.to(device)
    teacher.to(device)

    criterion = UCODCrossLoss(
        depth_reconstruction_weight=args.depth_reconstruction_weight,
        depth_smooth_weight=args.depth_smooth_weight,
        depth_boundary_weight=args.depth_boundary_weight,
        depth_relation_weight=args.depth_relation_weight,
        depth_correction_weight=args.depth_correction_weight,
    ).to(device)
    optimizer = create_optimizer(student, args.lr, args.weight_decay)

    train_dataset = CODDataset(
        args.train_path,
        mode="train",
        image_size=args.trainsize,
        return_depth=True,
        depth_folder=args.depth_folder,
        require_depth=args.require_depth,
        depth_zero_is_invalid=args.depth_zero_is_invalid,
    )
    val_dataset = CODDataset(
        args.val_path,
        mode="test",
        image_size=args.trainsize,
        return_name=args.native_resolution_eval,
        return_depth=True,
        depth_folder=args.depth_folder,
        require_depth=args.require_depth,
        depth_zero_is_invalid=args.depth_zero_is_invalid,
    )
    train_loader = build_loader(
        train_dataset, args.batch_size, True, args.num_workers, True
    )
    val_loader = build_loader(
        val_dataset, args.batch_size, False, args.num_workers, False
    )

    total_steps = args.epochs * len(train_loader)
    warmup_steps = int(args.warmup_epochs * len(train_loader))
    scheduler = create_scheduler(optimizer, total_steps, warmup_steps)
    scaler = torch.amp.GradScaler(
        "cuda", enabled=args.amp and device.type == "cuda"
    )
    quality_tracker = QualityThresholdTracker(
        low_quantile=args.quality_low_quantile,
        high_quantile=args.quality_high_quantile,
        momentum=args.quality_threshold_momentum,
        min_gap=args.quality_threshold_min_gap,
    )
    prototype_memory = CrossImagePrototypeQueue(
        queue_size=args.prototype_queue_size,
        retrieval_topk=args.prototype_topk,
        temperature=args.prototype_temperature,
        min_ready=args.prototype_min_ready,
    )

    start_epoch, global_step, best_mae = 1, 0, 1.0
    if args.resume:
        start_epoch, global_step, best_mae = load_checkpoint(
            args.resume,
            student,
            teacher,
            optimizer,
            scheduler,
            scaler,
            quality_tracker,
            prototype_memory,
            device,
        )
        logging.info("Resumed from %s at epoch %d", args.resume, start_epoch)

    logging.info(
        "Start UCOD-GeometryV3 | device=%s train=%d val=%d size=%d batch=%d",
        device,
        len(train_dataset),
        len(val_dataset),
        args.trainsize,
        args.batch_size,
    )

    for epoch in range(start_epoch, args.epochs + 1):
        train_metrics, global_step = train_one_epoch(
            train_loader,
            student,
            teacher,
            criterion,
            optimizer,
            scheduler,
            epoch,
            args,
            scaler,
            device,
            global_step,
            quality_tracker,
            prototype_memory,
        )
        student_metrics = evaluate_model(val_loader, student, device, args, use_depth=True)
        teacher_metrics = evaluate_model(val_loader, teacher, device, args, use_depth=True)
        depthless_metrics = None
        if args.depth_ablation_interval > 0 and epoch % args.depth_ablation_interval == 0:
            depthless_metrics = evaluate_model(
                val_loader, student, device, args, use_depth=False
            )

        depth_text = ""
        if depthless_metrics is not None:
            depth_gain = depthless_metrics["mae"] - student_metrics["mae"]
            depth_text = (
                f" | no-depth MAE={depthless_metrics['mae']:.4f} "
                f"depth_gain={depth_gain:+.4f}"
            )
        logging.info(
            "Epoch %d done | train=%.4f Q=%.3f grades=%.2f/%.2f/%.2f | "
            "student MAE=%.4f Dice=%.4f IoU=%.4f Fbeta=%.4f | "
            "teacher MAE=%.4f Dice=%.4f IoU=%.4f Fbeta=%.4f%s",
            epoch, train_metrics["total"], train_metrics["quality_score"],
            train_metrics["low_ratio"], train_metrics["normal_ratio"],
            train_metrics["high_ratio"], student_metrics["mae"],
            student_metrics["dice"], student_metrics["iou"],
            student_metrics["fbeta"], teacher_metrics["mae"],
            teacher_metrics["dice"], teacher_metrics["iou"],
            teacher_metrics["fbeta"], depth_text,
        )

        save_checkpoint(
            save_dir / "latest.pth",
            student,
            teacher,
            optimizer,
            scheduler,
            scaler,
            quality_tracker,
            prototype_memory,
            epoch,
            global_step,
            best_mae,
            args,
        )
        if student_metrics["mae"] < best_mae:
            best_mae = student_metrics["mae"]
            save_checkpoint(
                save_dir / "UCOD_geometry_v3_best.pth",
                student,
                teacher,
                optimizer,
                scheduler,
                scaler,
                quality_tracker,
                prototype_memory,
                epoch,
                global_step,
                best_mae,
                args,
            )
            logging.info("New best student MAE %.4f saved.", best_mae)


if __name__ == "__main__":
    main()
