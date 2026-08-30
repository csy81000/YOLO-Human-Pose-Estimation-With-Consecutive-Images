"""Temporal input utilities independent of a particular Ultralytics version."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def stack_rgb_frames(frames: Sequence[np.ndarray]) -> np.ndarray:
    """Concatenate same-size BGR/RGB frames along the channel dimension.

    For ``N`` frames shaped ``H×W×3``, the result is ``H×W×(3N)``. The
    function deliberately does not resize frames because silent resizing can
    invalidate pose labels.
    """

    if not frames:
        raise ValueError("At least one frame is required")
    shape = frames[0].shape
    if len(shape) != 3 or shape[2] != 3:
        raise ValueError(f"Expected H×W×3 frames, got {shape}")
    if any(frame.shape != shape for frame in frames):
        raise ValueError("All frames must have the same shape")
    return np.concatenate(frames, axis=2)


def expand_first_conv(module, frame_count: int):
    """Expand the first ``torch.nn.Conv2d`` from 3 to ``3*frame_count`` channels.

    Pretrained RGB weights are repeated and divided by ``frame_count`` so the
    activation scale is initially comparable to the single-frame model. This
    utility mutates ``module`` and returns it. Dataloader integration remains
    the responsibility of the paper-specific Ultralytics patch.
    """

    import torch

    if frame_count < 1:
        raise ValueError("frame_count must be positive")
    for name, child in module.named_children():
        if isinstance(child, torch.nn.Conv2d):
            if child.in_channels != 3:
                raise ValueError(
                    f"First convolution has {child.in_channels} input channels, expected 3"
                )
            replacement = torch.nn.Conv2d(
                in_channels=3 * frame_count,
                out_channels=child.out_channels,
                kernel_size=child.kernel_size,
                stride=child.stride,
                padding=child.padding,
                dilation=child.dilation,
                groups=child.groups,
                bias=child.bias is not None,
                padding_mode=child.padding_mode,
            ).to(device=child.weight.device, dtype=child.weight.dtype)
            with torch.no_grad():
                replacement.weight.copy_(child.weight.repeat(1, frame_count, 1, 1) / frame_count)
                if child.bias is not None:
                    replacement.bias.copy_(child.bias)
            setattr(module, name, replacement)
            return module
        try:
            return expand_first_conv(child, frame_count)
        except LookupError:
            continue
    raise LookupError("No Conv2d layer was found")

