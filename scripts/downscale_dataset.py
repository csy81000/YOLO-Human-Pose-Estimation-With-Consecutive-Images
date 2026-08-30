"""Downscale images and copy their normalized YOLO pose labels."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scale", type=int, choices=(8, 12, 16), required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    images = sorted(
        path for path in args.images.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES
    )
    for image_path in images:
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"Skipping unreadable image: {image_path}")
            continue
        height, width = image.shape[:2]
        resized = cv2.resize(
            image,
            (max(width // args.scale, 1), max(height // args.scale, 1)),
            interpolation=cv2.INTER_AREA,
        )
        relative = image_path.relative_to(args.images)
        output_image = args.output / "images" / relative
        output_image.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_image), resized)

        source_label = (args.labels / relative).with_suffix(".txt")
        output_label = (args.output / "labels" / relative).with_suffix(".txt")
        output_label.parent.mkdir(parents=True, exist_ok=True)
        if source_label.exists():
            shutil.copy2(source_label, output_label)
        else:
            output_label.write_text("", encoding="utf-8")
    print(f"Created {len(images)} samples at 1/{args.scale} resolution")


if __name__ == "__main__":
    main()

