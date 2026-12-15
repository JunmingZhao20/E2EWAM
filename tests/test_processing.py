"""Observation layouts and the closed-loop action convention."""

from pathlib import Path

import numpy as np
import pytest
import torch

from e2ewam import libero_command, libero_state
from e2ewam.processing import Processor, prepare_images

STATS = Path(__file__).parents[1] / "stats"


@pytest.mark.parametrize("task,views", [("libero", 2), ("robotwin", 3)])
def test_layout_and_padding(task, views):
    images = torch.ones(2, views, 240, 320, 3)
    images[:, 1] = 0
    pixels, mask, view_masks = prepare_images(images, task)
    assert pixels.shape == (2, 3, 384, 384)
    assert mask.shape == (2, 24, 24)
    assert view_masks.shape == (2, views, 24, 24)
    assert (view_masks.sum(1) <= mask).all()
    primary = view_masks[:, 0]
    assert not pixels[..., 0].count_nonzero()
    if task == "libero":
        assert mask[0].sum() == 288 and primary[0].sum() == 144
        assert view_masks[0, 1].sum() == 144
        assert pixels[0, :, 90, 190].max() < 0 and pixels[0, :, 250, 190].min() > 0
    else:
        assert pixels[0, :, 300, 120].max() < 0 and pixels[0, :, 300, 250].min() > 0
        assert primary[0, 6, 11] and not primary[0, 19, 11]
        assert view_masks[0, 1, 19, 8] and view_masks[0, 2, 19, 15]


def test_libero_round_trip_and_controller():
    processor = Processor("libero", STATS / "libero")
    raw = {
        "robot0_eef_pos": [0.0, 0.1, 0.3],
        "robot0_eef_quat": [0.5] * 4,
        "robot0_gripper_qpos": [0.04],
    }
    state = torch.from_numpy(libero_state(raw))[None]
    targets = state[:, None].repeat(1, 16, 1)
    targets[..., 0] += 0.025
    targets[:, 1, 3:7] = torch.tensor([1, 0, 0, 0])
    targets[:, 1, -1] = 0
    encoded = processor.encode(state, targets)
    assert not encoded[..., ~processor.active].count_nonzero()
    decoded = processor.decode(encoded, state)
    torch.testing.assert_close(decoded, targets)
    current = state[0].numpy()
    np.testing.assert_allclose(
        libero_command(decoded[0, 0], current), [0.5, 0, 0, 0, 0, 0, -1], atol=1e-5
    )
    assert libero_command(decoded[0, 1], current)[6] == 1
    assert abs(libero_command(decoded[0, 0], decoded[0, 0])[0]) < 1e-6


def test_robotwin_joint_and_eef_supervision():
    processor = Processor("robotwin", STATS / "robotwin")
    state = torch.rand(2, 14)
    targets = torch.rand(2, 16, 14)
    eef = torch.zeros(2, 17, 2, 7)
    eef[..., -1] = 1
    encoded = processor.encode(state, targets, eef)
    assert not encoded[..., ~processor.active].count_nonzero()
    assert encoded[..., :18].count_nonzero()
    torch.testing.assert_close(processor.decode(encoded, state), targets)
