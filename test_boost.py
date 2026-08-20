from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import CODDataset
from model import UCODSegmentationNet


DEFAULT_DATASETS = ["CAMO", "COD10K", "CHAMELEON", "NC4K"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate segmentation maps with UCOD-GeometryV3."
    )

    # Keep the main arguments close to the original test.py style.
    parser.add_argument(
        "--testsize",
        type=int,
        default=None,
        help="testing size; default: checkpoint trainsize, otherwise 352",
    )
    parser.add_argument(
        "--pth_path",
        type=str,
        default="./snapshots/UCOD_GeometryV3/UCOD_geometry_v3_best.pth",
        help="path to trained checkpoint",
    )
    parser.add_argument(
        "--test_dataset_path",
        type=str,
        default="../data",
        help="root containing CAMO/COD10K/CHAMELEON/NC4K",
    )
    parser.add_argument(
        "--save_root",
        type=str,
        default="./results",
        help="root directory for predicted maps",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=DEFAULT_DATASETS,
        help="dataset folder names to test",
    )
    parser.add_argument("--gpu_id", type=str, default="0")

    # DINO / model settings. If omitted, prefer values stored in the checkpoint.
    parser.add_argument("--dino_repo", type=str, default=None)
    parser.add_argument("--dino_model", type=str, default=None)
    parser.add_argument(
        "--dino_source", choices=("local", "github"), default=None
    )
    parser.add_argument("--patch_size", type=int, default=None)
    parser.add_argument("--decoder_dim", type=int, default=None)
    parser.add_argument("--num_slots", type=int, default=None)

    # RGB-D data settings.
    parser.add_argument("--depth_folder", type=str, default="Depth")
    parser.add_argument(
        "--require_depth",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="require a matching depth map for every RGB image",
    )
    parser.add_argument(
        "--depth_zero_is_invalid",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    # Inference settings.
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument(
        "--amp", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--flip_tta", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--tta_scales",
        nargs="+",
        type=int,
        default=None,
        help=(
            "absolute inference sizes used for multi-scale TTA; "
            "default: only testsize. Example: --tta_scales 320 352 384"
        ),
    )
    parser.add_argument(
        "--tta_fusion",
        choices=("prob", "logit"),
        default="prob",
        help=(
            "fuse TTA branches by averaging sigmoid probabilities (prob) or "
            "averaging logits before sigmoid (logit)"
        ),
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help=(
            "temperature calibration applied after TTA fusion; <1 sharpens, "
            ">1 softens. Tune on a validation split."
        ),
    )
    parser.add_argument(
        "--power_gamma",
        type=float,
        default=1.0,
        help=(
            "power calibration p <- p^gamma after temperature; "
            "1.0 disables it. Tune on validation data."
        ),
    )
    parser.add_argument(
        "--minmax",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "apply per-image min-max stretching before saving; disabled by default "
            "to preserve sigmoid probabilities"
        ),
    )
    parser.add_argument(
        "--gaussian_sigma",
        type=float,
        default=0.0,
        help=(
            "Gaussian smoothing sigma on the native-resolution probability map "
            "before thresholding; 0 disables it. Try 0.5-1.0 first."
        ),
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.65,
        help="fixed binary threshold; used when --threshold_mode=fixed",
    )
    parser.add_argument(
        "--threshold_mode",
        choices=("fixed", "adaptive_mean", "otsu"),
        default="fixed",
        help=(
            "threshold strategy: fixed uses --threshold; adaptive_mean uses "
            "min(2*mean(pred), 1); otsu chooses a per-image histogram threshold"
        ),
    )
    parser.add_argument(
        "--morph_op",
        choices=("none", "open", "close", "open_close", "close_open"),
        default="none",
        help=(
            "optional morphology after binarization. open removes tiny foreground "
            "speckles; close fills tiny holes."
        ),
    )
    parser.add_argument(
        "--morph_kernel",
        type=int,
        default=5,
        help="odd morphology kernel size; used only when --morph_op is not none",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default="",
        help="optional suffix for the result folder so ablations do not overwrite each other",
    )
    return parser.parse_args()


def _checkpoint_state(checkpoint: Any) -> Mapping[str, torch.Tensor]:
    """Extract a model state dict from common checkpoint layouts."""
    if isinstance(checkpoint, Mapping):
        for key in ("student_state_dict", "model_state_dict", "state_dict"):
            value = checkpoint.get(key)
            if isinstance(value, Mapping):
                return value
        if checkpoint and all(isinstance(v, torch.Tensor) for v in checkpoint.values()):
            return checkpoint
    raise RuntimeError(
        "Unsupported checkpoint format: expected student_state_dict/state_dict/model_state_dict."
    )


def load_checkpoint_file(path: str) -> Any:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Model path not found: {path}")
    return torch.load(path, map_location="cpu")


def load_state(model: torch.nn.Module, checkpoint: Any) -> None:
    """Load trainable UCOD weights while allowing the frozen DINO backbone to reload."""
    state = _checkpoint_state(checkpoint)
    state = {str(k).replace("module.", "", 1): v for k, v in state.items()}

    model_state = model.state_dict()
    compatible = {
        name: value
        for name, value in state.items()
        if name in model_state and model_state[name].shape == value.shape
    }
    skipped = [
        name
        for name, value in state.items()
        if name not in model_state or model_state[name].shape != value.shape
    ]

    incompatible = model.load_state_dict(compatible, strict=False)
    missing_trainable = [
        name for name in incompatible.missing_keys if not name.startswith("backbone.")
    ]

    print(f"Loaded {len(compatible)}/{len(state)} checkpoint tensors.")
    if skipped:
        print("[Warning] Skipped incompatible keys:")
        for name in skipped:
            print(f"  - {name}")
    if missing_trainable:
        print("[Warning] Missing non-backbone keys:")
        for name in missing_trainable:
            print(f"  - {name}")
    if incompatible.unexpected_keys:
        print("[Warning] Unexpected keys:", incompatible.unexpected_keys)


def checkpoint_arg(checkpoint: Any, name: str, fallback: Any) -> Any:
    if isinstance(checkpoint, Mapping):
        saved_args = checkpoint.get("args", {})
        if isinstance(saved_args, Mapping) and saved_args.get(name) is not None:
            return saved_args[name]
    return fallback


def resolve_model_config(args: argparse.Namespace, checkpoint: Any) -> dict[str, Any]:
    return {
        "dino_repo": args.dino_repo
        or checkpoint_arg(checkpoint, "dino_repo", "/home/zhangqing/LZM/NewNet/dino"),
        "dino_model": args.dino_model
        or checkpoint_arg(checkpoint, "dino_model", "dino_vits8"),
        "dino_source": args.dino_source
        or checkpoint_arg(checkpoint, "dino_source", "local"),
        "patch_size": args.patch_size
        if args.patch_size is not None
        else int(checkpoint_arg(checkpoint, "patch_size", 8)),
        "decoder_dim": args.decoder_dim
        if args.decoder_dim is not None
        else int(checkpoint_arg(checkpoint, "decoder_dim", 96)),
        "num_slots": args.num_slots
        if args.num_slots is not None
        else int(checkpoint_arg(checkpoint, "num_slots", 4)),
    }


def get_testsize(args: argparse.Namespace, checkpoint: Any) -> int:
    size = (
        args.testsize
        if args.testsize is not None
        else int(checkpoint_arg(checkpoint, "trainsize", 352))
    )
    if size % 8 != 0:
        raise ValueError(f"testsize must be divisible by 8, got {size}")
    return size


def experiment_name(pth_path: str) -> str:
    p = Path(pth_path)
    if p.parent.name:
        return p.parent.name
    return p.stem


def _resize_input(x: torch.Tensor, size: int) -> torch.Tensor:
    """Resize an RGB/depth tensor to a square TTA size."""
    if x.shape[-2:] == (size, size):
        return x
    return F.interpolate(
        x,
        size=(size, size),
        mode="bilinear",
        align_corners=False,
    )


def infer_with_tta(
    model: torch.nn.Module,
    images: torch.Tensor,
    depths: torch.Tensor,
    scales: list[int],
    flip_tta: bool,
    fusion: str,
) -> torch.Tensor:
    """Run multi-scale/flip TTA and return a fused probability map."""
    branches: list[torch.Tensor] = []
    fusion_size: tuple[int, int] | None = None

    for size in scales:
        scaled_images = _resize_input(images, size)
        scaled_depths = _resize_input(depths, size)

        logits = model(scaled_images, scaled_depths)["mask"].float()
        if fusion_size is None:
            # Preserve the native output resolution of the first TTA branch.
            # With default settings this is exactly the original test.py behavior.
            fusion_size = logits.shape[-2:]
        elif logits.shape[-2:] != fusion_size:
            logits = F.interpolate(
                logits,
                size=fusion_size,
                mode="bilinear",
                align_corners=False,
            )
        branches.append(torch.sigmoid(logits) if fusion == "prob" else logits)

        if flip_tta:
            flipped_logits = model(
                torch.flip(scaled_images, dims=[3]),
                torch.flip(scaled_depths, dims=[3]),
            )["mask"].float()
            flipped_logits = torch.flip(flipped_logits, dims=[3])
            if flipped_logits.shape[-2:] != fusion_size:
                flipped_logits = F.interpolate(
                    flipped_logits,
                    size=fusion_size,
                    mode="bilinear",
                    align_corners=False,
                )
            branches.append(
                torch.sigmoid(flipped_logits) if fusion == "prob" else flipped_logits
            )

    fused = torch.stack(branches, dim=0).mean(dim=0)
    if fusion == "logit":
        fused = torch.sigmoid(fused)
    return fused.clamp(0.0, 1.0)


def calibrate_probability(
    probability: torch.Tensor,
    temperature: float,
    power_gamma: float,
) -> torch.Tensor:
    """Apply label-free global calibration parameters chosen on validation data."""
    p = probability.float().clamp(1e-6, 1.0 - 1e-6)
    if temperature != 1.0:
        logits = torch.logit(p) / temperature
        p = torch.sigmoid(logits)
    if power_gamma != 1.0:
        p = p.pow(power_gamma)
    return p.clamp(0.0, 1.0)


def choose_threshold(
    prediction: torch.Tensor,
    mode: str,
    fixed_threshold: float,
) -> float:
    """Choose a label-free per-image threshold for the final binary map."""
    if mode == "fixed":
        return float(fixed_threshold)

    if mode == "adaptive_mean":
        return float(torch.clamp(2.0 * prediction.mean(), max=1.0).item())

    if mode == "otsu":
        values = prediction.detach().float().clamp(0.0, 1.0)
        hist = torch.histc(values, bins=256, min=0.0, max=1.0)
        if hist.sum() <= 0 or torch.count_nonzero(hist) <= 1:
            return float(fixed_threshold)

        prob = hist / hist.sum()
        centers = torch.linspace(0.0, 1.0, 256, device=values.device)
        omega = torch.cumsum(prob, dim=0)
        mu = torch.cumsum(prob * centers, dim=0)
        mu_total = mu[-1]
        denom = omega * (1.0 - omega)
        between = (mu_total * omega - mu).pow(2) / denom.clamp_min(1e-12)
        between[denom <= 1e-12] = -1.0
        index = int(torch.argmax(between).item())
        return float(centers[index].item())

    raise ValueError(f"Unsupported threshold mode: {mode}")


def gaussian_blur_2d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Gaussian blur for a single HxW map without requiring OpenCV/SciPy."""
    if sigma <= 0.0:
        return x

    radius = max(1, int(np.ceil(3.0 * sigma)))
    coords = torch.arange(
        -radius, radius + 1, device=x.device, dtype=torch.float32
    )
    kernel_1d = torch.exp(-(coords**2) / (2.0 * sigma**2))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel_2d = torch.outer(kernel_1d, kernel_1d)
    kernel_2d = kernel_2d[None, None]

    padded = F.pad(
        x[None, None].float(),
        (radius, radius, radius, radius),
        mode="reflect",
    )
    return F.conv2d(padded, kernel_2d)[0, 0]


def _dilate(binary: torch.Tensor, kernel_size: int) -> torch.Tensor:
    pad = kernel_size // 2
    return F.max_pool2d(
        binary[None, None], kernel_size, stride=1, padding=pad
    )[0, 0]


def _erode(binary: torch.Tensor, kernel_size: int) -> torch.Tensor:
    pad = kernel_size // 2
    return -F.max_pool2d(
        (-binary)[None, None], kernel_size, stride=1, padding=pad
    )[0, 0]


def morphology(
    binary: torch.Tensor,
    op: str,
    kernel_size: int,
) -> torch.Tensor:
    """Apply small binary morphology to suppress speckles or fill tiny holes."""
    if op == "none":
        return binary

    def opening(x: torch.Tensor) -> torch.Tensor:
        return _dilate(_erode(x, kernel_size), kernel_size)

    def closing(x: torch.Tensor) -> torch.Tensor:
        return _erode(_dilate(x, kernel_size), kernel_size)

    if op == "open":
        return opening(binary)
    if op == "close":
        return closing(binary)
    if op == "open_close":
        return closing(opening(binary))
    if op == "close_open":
        return opening(closing(binary))
    raise ValueError(f"Unsupported morphology op: {op}")


def save_probability_map(
    probability: torch.Tensor,
    image_path: Path,
    save_path: Path,
    minmax: bool,
    gaussian_sigma: float,
    threshold: float,
    threshold_mode: str,
    morph_op: str,
    morph_kernel: int,
) -> None:
    """Resize prediction to native resolution, binarize it, and save a 0/255 PNG."""
    with Image.open(image_path) as img:
        img = ImageOps.exif_transpose(img)
        original_width, original_height = img.size

    prediction = F.interpolate(
        probability[None, None],
        size=(original_height, original_width),
        mode="bilinear",
        align_corners=False,
    )[0, 0].float()

    prediction = prediction.clamp(0.0, 1.0)
    if minmax:
        lo = prediction.amin()
        hi = prediction.amax()
        prediction = (prediction - lo) / (hi - lo + 1e-8)

    # Light pre-threshold denoising can stabilize a binary-MAE evaluation.
    prediction = gaussian_blur_2d(prediction, gaussian_sigma)

    # Final binary segmentation map: foreground=1, background=0.
    used_threshold = choose_threshold(prediction, threshold_mode, threshold)
    binary = (prediction >= used_threshold).float()
    binary = morphology(binary, morph_op, morph_kernel)
    binary = (binary >= 0.5).to(torch.uint8) * 255

    array = binary.cpu().numpy()
    Image.fromarray(array, mode="L").save(save_path)


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.threshold <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {args.threshold}")
    if args.temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {args.temperature}")
    if args.power_gamma <= 0.0:
        raise ValueError(f"power_gamma must be > 0, got {args.power_gamma}")
    if args.gaussian_sigma < 0.0:
        raise ValueError(f"gaussian_sigma must be >= 0, got {args.gaussian_sigma}")
    if args.morph_kernel < 1 or args.morph_kernel % 2 == 0:
        raise ValueError(
            f"morph_kernel must be a positive odd integer, got {args.morph_kernel}"
        )
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id

    checkpoint = load_checkpoint_file(args.pth_path)
    testsize = get_testsize(args, checkpoint)
    model_config = resolve_model_config(args, checkpoint)

    tta_scales = args.tta_scales or [testsize]
    divisor = int(model_config["patch_size"])
    for size in tta_scales:
        if size <= 0 or size % divisor != 0:
            raise ValueError(
                f"every TTA scale must be positive and divisible by patch_size={divisor}; "
                f"got {size}"
            )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = bool(args.amp and device.type == "cuda")

    print(f"Loading model from {args.pth_path} ...")
    print(f"Device: {device}")
    print(f"Test size: {testsize}")
    print(
        "Model config: "
        f"dino_model={model_config['dino_model']}, "
        f"patch_size={model_config['patch_size']}, "
        f"decoder_dim={model_config['decoder_dim']}, "
        f"num_slots={model_config['num_slots']}"
    )
    print(
        "Inference boost: "
        f"scales={tta_scales}, flip={args.flip_tta}, fusion={args.tta_fusion}, "
        f"temperature={args.temperature}, gamma={args.power_gamma}, "
        f"minmax={args.minmax}, gaussian_sigma={args.gaussian_sigma}, "
        f"threshold={args.threshold_mode}:{args.threshold}, "
        f"morph={args.morph_op}/{args.morph_kernel}"
    )

    model = UCODSegmentationNet(**model_config).to(device)
    load_state(model, checkpoint)
    model.eval()
    print("Model loaded successfully.")

    exp_name = experiment_name(args.pth_path)
    if args.tag:
        exp_name = f"{exp_name}_{args.tag}"

    for data_name in args.datasets:
        data_path = Path(args.test_dataset_path) / data_name
        image_root = data_path / "Imgs"
        gt_root = data_path / "GT"
        depth_root = data_path / args.depth_folder

        if not image_root.is_dir():
            print(f"[Skip] Dataset {data_name}: missing {image_root}")
            continue
        if not gt_root.is_dir():
            print(f"[Skip] Dataset {data_name}: missing {gt_root}")
            continue
        if args.require_depth and not depth_root.is_dir():
            print(f"[Skip] Dataset {data_name}: missing {depth_root}")
            continue

        save_path = Path(args.save_root) / exp_name / data_name
        save_path.mkdir(parents=True, exist_ok=True)

        print(f"[Processing] {data_name} ...")
        print(f"  data: {data_path}")
        print(f"  maps: {save_path}")

        dataset = CODDataset(
            str(data_path),
            mode="test",
            image_size=testsize,
            return_name=True,
            return_depth=True,
            depth_folder=args.depth_folder,
            require_depth=args.require_depth,
            depth_zero_is_invalid=args.depth_zero_is_invalid,
        )
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )

        processed = 0
        with torch.inference_mode():
            for images, _, depths, names in loader:
                images = images.to(device, non_blocking=True)
                depths = depths.to(device, non_blocking=True)

                with torch.amp.autocast(
                    device_type=device.type,
                    enabled=amp_enabled,
                ):
                    probability = infer_with_tta(
                        model=model,
                        images=images,
                        depths=depths,
                        scales=tta_scales,
                        flip_tta=args.flip_tta,
                        fusion=args.tta_fusion,
                    )

                # Calibration is applied after all TTA branches are fused.
                probability = calibrate_probability(
                    probability,
                    temperature=args.temperature,
                    power_gamma=args.power_gamma,
                )

                for index, name in enumerate(names):
                    output_name = f"{Path(name).stem}.png"
                    save_probability_map(
                        probability[index, 0],
                        image_root / name,
                        save_path / output_name,
                        minmax=args.minmax,
                        gaussian_sigma=args.gaussian_sigma,
                        threshold=args.threshold,
                        threshold_mode=args.threshold_mode,
                        morph_op=args.morph_op,
                        morph_kernel=args.morph_kernel,
                    )
                    processed += 1

        print(
            f"> {data_name} - Done! {processed} maps saved to {save_path}"
        )


if __name__ == "__main__":
    main()