"""Extract the reference frame from every video while preserving directories."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2


VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--time-seconds", type=float, default=4.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    failures: list[str] = []
    videos = sorted(
        path for path in args.input_dir.rglob("*") if path.suffix.lower() in VIDEO_SUFFIXES
    )
    for video in videos:
        cap = cv2.VideoCapture(str(video))
        cap.set(cv2.CAP_PROP_POS_MSEC, args.time_seconds * 1000)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            failures.append(str(video))
            continue
        relative = video.relative_to(args.input_dir).with_suffix(".jpg")
        output = args.output_dir / relative
        output.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output), frame):
            failures.append(str(video))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "failed.txt").write_text("\n".join(failures), encoding="utf-8")
    print(f"Processed {len(videos)} videos; failures: {len(failures)}")


if __name__ == "__main__":
    main()

