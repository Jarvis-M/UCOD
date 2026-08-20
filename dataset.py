"""RGB-D dataset loader for unsupervised camouflaged object detection.

Depth is transformed with validity-aware resampling so invalid zeros never bleed
into valid geometry.  Each sample returns normalized RGB, GT (evaluation only in
training code), and a two-channel depth tensor: [robust relative depth, validity].
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision.transforms import ColorJitter
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode


class CODDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        mode: str = "train",
        image_size: int = 352,
        weak_color_jitter: float = 0.10,
        return_name: bool = False,
        return_depth: bool = False,
        depth_folder: str = "Depth",
        require_depth: bool = False,
        depth_zero_is_invalid: bool = True,
    ) -> None:
        if mode not in {"train", "val", "test"}:
            raise ValueError(f"Unsupported mode: {mode}")
        if image_size % 8:
            raise ValueError("image_size must be divisible by 8 for DINO-ViT/8.")
        self.mode = mode
        self.image_size = image_size
        self.weak_color_jitter = weak_color_jitter
        self.return_name = return_name
        self.return_depth = return_depth
        self.require_depth = require_depth
        self.depth_zero_is_invalid = depth_zero_is_invalid
        root = Path(root_dir)
        self.image_root = root / "Imgs"
        self.gt_root = root / "GT"
        self.depth_root = root / depth_folder
        if not self.image_root.is_dir():
            raise FileNotFoundError(f"Image folder not found: {self.image_root}")
        if return_depth and require_depth and not self.depth_root.is_dir():
            raise FileNotFoundError(f"Depth folder not found: {self.depth_root}")

        suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
        self.image_list = sorted(
            p for p in self.image_root.iterdir() if p.suffix.lower() in suffixes
        )
        if not self.image_list:
            raise RuntimeError(f"No images found in: {self.image_root}")
        self.color_jitter = ColorJitter(
            brightness=weak_color_jitter,
            contrast=weak_color_jitter,
            saturation=weak_color_jitter,
            hue=min(0.05, weak_color_jitter / 2.0),
        )
        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]

    @staticmethod
    def _find_by_stem(root: Path, stem: str, extensions: Tuple[str, ...]) -> Optional[Path]:
        for ext in extensions:
            candidate = root / f"{stem}{ext}"
            if candidate.exists():
                return candidate
        return None

    def _find_gt_path(self, stem: str) -> Optional[Path]:
        return self._find_by_stem(self.gt_root, stem, (".png", ".jpg", ".jpeg", ".bmp"))

    def _find_depth_path(self, stem: str) -> Optional[Path]:
        return self._find_by_stem(
            self.depth_root, stem,
            (".png", ".tif", ".tiff", ".bmp", ".jpg", ".jpeg", ".npy"),
        )

    def _load_triplet(
        self, image_path: Path
    ) -> Tuple[Image.Image, Image.Image, torch.Tensor, torch.Tensor]:
        image = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
        gt_path = self._find_gt_path(image_path.stem)
        if gt_path is None:
            if self.mode != "train":
                raise FileNotFoundError(
                    f"GT not found for validation/test image: {image_path.name}; "
                    f"expected it under {self.gt_root}"
                )
            gt = Image.new("L", image.size, color=0)
        else:
            gt = ImageOps.exif_transpose(Image.open(gt_path)).convert("L")

        depth_path = self._find_depth_path(image_path.stem) if self.depth_root.is_dir() else None
        if depth_path is None:
            if self.return_depth and self.require_depth:
                raise FileNotFoundError(
                    f"Depth not found for {image_path.name}; expected matching stem under {self.depth_root}"
                )
            depth = torch.zeros(1, image.height, image.width, dtype=torch.float32)
            return image, gt, depth, torch.zeros_like(depth)

        if depth_path.suffix.lower() == ".npy":
            array = np.asarray(np.load(depth_path), dtype=np.float32)
        else:
            array = np.asarray(ImageOps.exif_transpose(Image.open(depth_path)), dtype=np.float32)
        if array.ndim == 3:
            array = array[..., 0]
        depth = torch.from_numpy(np.ascontiguousarray(array))[None].float()
        valid = torch.isfinite(depth)
        if self.depth_zero_is_invalid:
            valid = valid & (depth > 0)
        depth = torch.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
        valid = valid.float()
        if depth.shape[-2:] != (image.height, image.width):
            depth, valid = self._masked_resize(depth, valid, (image.height, image.width))
        return image, gt, depth, valid

    @staticmethod
    def _masked_resize(
        depth: torch.Tensor,
        valid: torch.Tensor,
        size: Tuple[int, int] | list[int],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Resize depth by normalized convolution instead of mixing invalid zeros."""
        size = (int(size[0]), int(size[1]))
        weighted = F.interpolate(
            (depth * valid).unsqueeze(0), size=size, mode="bilinear", align_corners=False
        )[0]
        mass = F.interpolate(
            valid.unsqueeze(0), size=size, mode="bilinear", align_corners=False
        )[0]
        resized = weighted / mass.clamp_min(1e-6)
        out_valid = (mass >= 0.50).to(depth.dtype)
        return resized * out_valid, out_valid

    @staticmethod
    def _masked_rotate(
        depth: torch.Tensor,
        valid: torch.Tensor,
        angle: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        weighted = TF.rotate(
            depth * valid, angle, interpolation=InterpolationMode.BILINEAR, fill=0.0
        )
        mass = TF.rotate(
            valid, angle, interpolation=InterpolationMode.BILINEAR, fill=0.0
        )
        rotated = weighted / mass.clamp_min(1e-6)
        out_valid = (mass >= 0.50).to(depth.dtype)
        return rotated * out_valid, out_valid

    def _train_transform(
        self,
        image: Image.Image,
        gt: Image.Image,
        depth: torch.Tensor,
        valid: torch.Tensor,
    ) -> Tuple[Image.Image, Image.Image, torch.Tensor, torch.Tensor]:
        # Keep the complete image content and directly resize every modality to the
        # network input resolution.  RGB uses bilinear interpolation, GT uses nearest
        # interpolation, and depth uses validity-aware normalized interpolation.
        size = [self.image_size, self.image_size]
        image = TF.resize(
            image, size, InterpolationMode.BILINEAR, antialias=True
        )
        gt = TF.resize(gt, size, InterpolationMode.NEAREST)
        depth, valid = self._masked_resize(depth, valid, size)

        if random.random() < 0.5:
            image, gt = TF.hflip(image), TF.hflip(gt)
            depth, valid = TF.hflip(depth), TF.hflip(valid)
        if random.random() < 0.15:
            angle = random.uniform(-8.0, 8.0)
            image = TF.rotate(image, angle, interpolation=InterpolationMode.BILINEAR, fill=0)
            gt = TF.rotate(gt, angle, interpolation=InterpolationMode.NEAREST, fill=0)
            depth, valid = self._masked_rotate(depth, valid, angle)
        if random.random() < 0.5 and self.weak_color_jitter > 0:
            image = self.color_jitter(image)
        return image, gt, depth, valid

    def _eval_transform(
        self,
        image: Image.Image,
        gt: Image.Image,
        depth: torch.Tensor,
        valid: torch.Tensor,
    ) -> Tuple[Image.Image, Image.Image, torch.Tensor, torch.Tensor]:
        size = [self.image_size, self.image_size]
        image = TF.resize(image, size, InterpolationMode.BILINEAR, antialias=True)
        gt = TF.resize(gt, size, InterpolationMode.NEAREST)
        depth, valid = self._masked_resize(depth, valid, size)
        return image, gt, depth, valid

    @staticmethod
    def _normalize_depth(depth: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        valid_bool = (valid > 0.5) & torch.isfinite(depth)
        values = depth[valid_bool]
        if values.numel() < 16:
            return torch.zeros_like(depth)
        lo = torch.quantile(values.float(), 0.02)
        hi = torch.quantile(values.float(), 0.98)
        if not torch.isfinite(lo) or not torch.isfinite(hi) or float(hi - lo) < 1e-6:
            lo, hi = values.min(), values.max()
        scale = (hi - lo).clamp_min(1e-6)
        normalized = ((depth - lo) / scale).clamp(0.0, 1.0)
        return torch.where(valid_bool, normalized, torch.zeros_like(normalized))

    def __getitem__(self, index: int):
        image_path = self.image_list[index]
        image, gt, depth, valid = self._load_triplet(image_path)
        if self.mode == "train":
            image, gt, depth, valid = self._train_transform(image, gt, depth, valid)
        else:
            image, gt, depth, valid = self._eval_transform(image, gt, depth, valid)

        image_tensor = TF.normalize(TF.to_tensor(image), self.mean, self.std)
        gt_tensor = (TF.to_tensor(gt) >= 0.5).float()
        depth = self._normalize_depth(depth.float(), valid.float())
        depth_tensor = torch.cat([depth, (valid > 0.5).float()], dim=0)
        metadata = image_path.name if self.return_name else torch.zeros(1)
        if self.return_depth:
            return image_tensor, gt_tensor, depth_tensor, metadata
        return image_tensor, gt_tensor, metadata

    def __len__(self) -> int:
        return len(self.image_list)
