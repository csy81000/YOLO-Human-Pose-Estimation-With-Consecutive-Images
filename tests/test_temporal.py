import numpy as np

from consecutive_pose.temporal import stack_rgb_frames


def test_stack_rgb_frames_uses_channel_dimension() -> None:
    first = np.zeros((4, 5, 3), dtype=np.uint8)
    second = np.ones((4, 5, 3), dtype=np.uint8)
    stacked = stack_rgb_frames([first, second])
    assert stacked.shape == (4, 5, 6)
    assert np.all(stacked[:, :, :3] == 0)
    assert np.all(stacked[:, :, 3:] == 1)
