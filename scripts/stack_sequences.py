"""Create H×W×(3N) arrays from a JSONL sequence manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from consecutive_pose.temporal import stack_rgb_frames


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = [
        json.loads(line)
        for line in args.manifest.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    for record in records:
        frames = []
        for value in record["frames"]:
            path = Path(value)
            path = path if path.is_absolute() else args.manifest.parent / path
            frame = cv2.imread(str(path))
            if frame is None:
                raise FileNotFoundError(f"Could not read frame: {path}")
            frames.append(frame)
        stacked = stack_rgb_frames(frames)
        output = args.output_dir / f"{record['sample_id']}.npz"
        np.savez_compressed(output, frames=stacked, label=record["label"])
    print(f"Created {len(records)} stacked sequence file(s)")


if __name__ == "__main__":
    main()
