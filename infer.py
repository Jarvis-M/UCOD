"""Save native-resolution predictions from a UCOD-GeometryV3 checkpoint."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import CODDataset
from model import UCODSegmentationNet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dino_repo", required=True)
    parser.add_argument("--dino_model", default="dino_vits8")
    parser.add_argument("--dino_source", choices=("local", "github"), default="local")
    parser.add_argument("--image_size", type=int, default=352)
    parser.add_argument("--patch_size", type=int, default=8)
    parser.add_argument("--decoder_dim", type=int, default=96)
    parser.add_argument("--num_slots", type=int, default=4)
    parser.add_argument("--depth_folder", default="Depth")
    parser.add_argument(
        "--require_depth", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--depth_zero_is_invalid", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--flip_tta", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def load_state(model: torch.nn.Module, checkpoint_path: str) -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state = checkpoint.get("student_state_dict", checkpoint)
    model_state = model.state_dict()
    compatible = {
        name: value
        for name, value in state.items()
        if name in model_state and model_state[name].shape == value.shape
    }
    incompatible = model.load_state_dict(compatible, strict=False)
    missing = [name for name in incompatible.missing_keys if not name.startswith("backbone.")]
    if missing:
        print("Missing trainable keys:", missing)
    if incompatible.unexpected_keys:
        print("Unexpected keys:", incompatible.unexpected_keys)


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UCODSegmentationNet(
        dino_repo=args.dino_repo,
        dino_model=args.dino_model,
        dino_source=args.dino_source,
        patch_size=args.patch_size,
        decoder_dim=args.decoder_dim,
        num_slots=args.num_slots,
    ).to(device)
    load_state(model, args.checkpoint)
    model.eval()

    dataset = CODDataset(
        args.data_path,
        mode="test",
        image_size=args.image_size,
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
    output_root = Path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)
    image_root = Path(args.data_path) / "Imgs"
    amp_enabled = args.amp and device.type == "cuda"

    with torch.no_grad():
        for images, _, depths, names in loader:
            images = images.to(device, non_blocking=True)
            depths = depths.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                outputs = model(images, depths)
                probability = torch.sigmoid(outputs["mask"]).float()
                if args.flip_tta:
                    flipped_outputs = model(
                        torch.flip(images, dims=[3]), torch.flip(depths, dims=[3])
                    )
                    flipped_probability = torch.sigmoid(flipped_outputs["mask"]).float()
                    probability = 0.5 * (
                        probability + torch.flip(flipped_probability, dims=[3])
                    )

            for index, name in enumerate(names):
                image = ImageOps.exif_transpose(Image.open(image_root / name))
                original_width, original_height = image.size
                resized = F.interpolate(
                    probability[index : index + 1],
                    size=(original_height, original_width),
                    mode="bilinear",
                    align_corners=False,
                )[0, 0]
                array = (
                    resized.clamp(0.0, 1.0).cpu().numpy() * 255.0
                ).round().astype(np.uint8)
                Image.fromarray(array, mode="L").save(
                    output_root / f"{Path(name).stem}.png"
                )


if __name__ == "__main__":
    main()
