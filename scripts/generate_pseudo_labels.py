"""Generate normalized YOLO pose labels from high-resolution images."""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--confidence", type=float, default=0.25)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = YOLO(str(args.model))
    images = sorted(
        path for path in args.images.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES
    )
    empty: list[str] = []
    for image in images:
        result = model.predict(str(image), conf=args.confidence, verbose=False)[0]
        relative = image.relative_to(args.images).with_suffix(".txt")
        output = args.labels / relative
        output.parent.mkdir(parents=True, exist_ok=True)
        lines: list[str] = []
        if result.boxes is not None and result.keypoints is not None:
            boxes = result.boxes.xywhn.cpu().numpy()
            keypoints = result.keypoints.data.cpu().numpy()
            height, width = result.orig_shape
            for box, person in zip(boxes, keypoints):
                values: list[float | int] = [0, *box.tolist()]
                for x, y, visibility in person:
                    values.extend(
                        (float(x / width), float(y / height), 2 if visibility > 0 else 0)
                    )
                lines.append(" ".join(map(str, values)))
        output.write_text("\n".join(lines), encoding="utf-8")
        if not lines:
            empty.append(str(image))
    args.labels.mkdir(parents=True, exist_ok=True)
    (args.labels / "empty.txt").write_text("\n".join(empty), encoding="utf-8")
    print(f"Processed {len(images)} images; no-pose images: {len(empty)}")


if __name__ == "__main__":
    main()
