"""RGB preprocessing, robot state normalization, and action decoding."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F


def _rotation(q: Tensor) -> Tensor:
    """Convert xyzw quaternions to rotation matrices."""
    norm = torch.linalg.vector_norm(q, dim=-1, keepdim=True)
    if (norm == 0).any():
        raise ValueError("A pose must have a nonzero quaternion.")
    x, y, z, w = (q / norm).unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ),
        dim=-1,
    ).unflatten(-1, (3, 3))


def _quaternion(matrix: Tensor) -> Tensor:
    """Recover xyzw from the largest quaternion component for stability near pi."""
    (a, b, c), (d, e, f), (g, h, i) = [row.unbind(-1) for row in matrix.unbind(-2)]
    diagonal = (
        torch.stack(
            (
                1 + a + e + i,
                1 + a - e - i,
                1 - a + e - i,
                1 - a - e + i,
            ),
            dim=-1,
        )
        .clamp_min(0)
        .sqrt()
    )
    w, x, y, z = diagonal.square().unbind(-1)
    candidates = torch.stack(
        (
            w,
            h - f,
            c - g,
            d - b,
            h - f,
            x,
            b + d,
            c + g,
            c - g,
            b + d,
            y,
            f + h,
            d - b,
            c + g,
            f + h,
            z,
        ),
        dim=-1,
    ).unflatten(-1, (4, 4))
    candidates = candidates / (2 * diagonal[..., None].clamp_min(0.1))
    index = diagonal.argmax(-1, keepdim=True)[..., None].expand_as(candidates[..., :1, :])
    selected = candidates.gather(-2, index).squeeze(-2)
    return F.normalize(selected, dim=-1).roll(-1, dims=-1)


def libero_state(observation: dict) -> np.ndarray:
    """Extract xyz, xyzw, and gripper openness from a raw LIBERO observation."""
    openness = np.clip(np.asarray(observation["robot0_gripper_qpos"]).flat[0] / 0.04, 0, 1)
    return np.concatenate(
        (observation["robot0_eef_pos"], observation["robot0_eef_quat"], [openness])
    ).astype(np.float32)


def libero_command(goal, current_state) -> np.ndarray:
    """Convert one decoded goal to an OSC_POSE command using the latest observation."""
    goal, current = np.asarray(goal, np.float64), np.asarray(current_state, np.float64)
    if goal.shape != (8,) or current.shape != (8,):
        raise ValueError("Expected one goal and one current state, each with shape (8,).")
    # The controller applies the world-frame rotation on the left.
    target, anchor = goal[3:7], current[3:7]
    if np.linalg.norm(target) == 0 or np.linalg.norm(anchor) == 0:
        raise ValueError("A pose must have a nonzero quaternion.")
    target = target / np.linalg.norm(target)
    anchor = anchor / np.linalg.norm(anchor)
    xyz = anchor[3] * target[:3] - target[3] * anchor[:3] + np.cross(anchor[:3], target[:3])
    w = target @ anchor
    if w < 0:
        xyz, w = -xyz, -w
    norm = np.linalg.norm(xyz)
    rotation = xyz * (2 * np.arctan2(norm, w) / norm) if norm else xyz
    translation = (goal[:3] - current[:3]) / 0.05
    grip = -1 if goal[7] > 0.5 else 1
    return np.clip(np.r_[translation, rotation / 0.5, grip], -1, 1).astype(np.float32)


def prepare_images(images: Tensor, task: str) -> tuple[Tensor, Tensor, Tensor]:
    """Tile oriented RGB views in [0,1]. The pretrain image API takes raw uint8."""
    if task == "pretrain":
        images = images.reshape(-1, 1, *images.shape[-3:]).float() / 255
    b, num_views, h, w, _ = images.shape
    views = images.permute(0, 1, 4, 2, 3).contiguous()
    canvas = images.new_zeros((b, 3, 384, 384))
    # Labelling the pixels separately avoids treating black input as padding.
    regions = torch.zeros(384, 384, device=images.device, dtype=torch.uint8)

    def place(i, y, x, height, width):
        canvas[:, :, y : y + height, x : x + width] = F.interpolate(
            views[:, i], (height, width), mode="bilinear", align_corners=False
        )
        regions[y : y + height, x : x + width] = i + 1

    aspect = w / h
    if task == "robotwin":
        width = round((64000 * aspect) ** 0.5)
        height = round(width / aspect)
        half = round(width / 2)
        wrist = round(half / aspect)
        top = (384 - height - wrist) // 2
        place(0, top, (384 - width) // 2, height, width)
        place(1, top + height, 192 - half, wrist, half)
        place(2, top + height, 192, wrist, half)
    elif task == "libero":
        place(1, 0, 96, 192, 192)
        place(0, 192, 96, 192, 192)
    else:
        height = max(1, min(304, round(384 / aspect)))
        width = max(1, min(384, round(304 * aspect)))
        place(0, (384 - height) // 2, (384 - width) // 2, height, width)

    mean = canvas.new_tensor([0.485, 0.456, 0.406])[:, None, None]
    std = canvas.new_tensor([0.229, 0.224, 0.225])[:, None, None]
    pixels = (canvas - mean) / std * (regions != 0)
    tiles = regions.view(24, 16, 24, 16)
    valid = (tiles != 0).all(dim=(1, 3))
    # Mixed tiles can be valid without belonging to a single camera.
    view_masks = torch.stack([(tiles == i + 1).all(dim=(1, 3)) for i in range(num_views)])
    return pixels, valid.expand(b, -1, -1), view_masks.expand(b, -1, -1, -1)


def _relative_pose(origin, target):
    """Encode translation and the first two rotation rows in the anchor frame."""
    frame = _rotation(origin[..., 3:7]).transpose(-2, -1)
    delta = (frame @ (target[..., :3] - origin[..., :3]).unsqueeze(-1)).squeeze(-1)
    rotation = frame @ _rotation(target[..., 3:7])
    return torch.cat((delta, rotation[..., :2, :].flatten(-2)), -1)


def _normalize(values, stats):
    result = values.clone()
    i, g = stats["zscore_indices"], stats["gripper_indices"]
    result[..., i] = (values[..., i] - values.new_tensor(stats["mean"])) / values.new_tensor(
        stats["std"]
    )
    result[..., g] = 2 * values[..., g] - 1
    return result


class Processor:
    """Fixed task geometry shared by policy inference and supervised training."""

    def __init__(self, task, stats_dir):
        root = Path(stats_dir)
        self.task = task
        self.actions = json.loads((root / "action_stats.json").read_text())
        self.states = json.loads((root / "state_stats.json").read_text())
        self.fps = {"libero": 20.0, "robotwin": 15.0}[task]
        self.domain = self.actions["domain_id"]
        self.active = torch.zeros(48, dtype=torch.bool)
        self.active[self.actions["active_indices"]] = True

    def conditions(self, state):
        batch = len(state)
        if self.task == "libero":
            rows = _rotation(state[:, 3:7])[:, :2].flatten(1)
            pose = torch.cat((state[:, :3], rows, state[:, 7:]), dim=-1)
        else:
            pose = state
        return {
            "proprio": _normalize(pose, self.states),
            "action_mask": self.active.to(state.device).expand(batch, -1),
            "domain_ids": torch.full((batch,), self.domain, device=state.device, dtype=torch.long),
            "fps": state.new_full((batch,), self.fps),
        }

    def encode(self, state, goals, eef=None):
        """Encode absolute targets. Bimanual EEF sequences include the anchor at t=0."""
        x = goals.new_zeros((*goals.shape[:2], 48))
        if self.task == "libero":
            x[..., 9:18] = _relative_pose(state[:, None], goals)
            x[..., 33] = goals[..., 7]
        else:
            x[..., :18] = _relative_pose(eef[:, :1], eef[:, 1:]).flatten(-2)
            x[..., 18:24] = goals[..., :6] - state[:, None, :6]
            x[..., 25:31] = goals[..., 7:13] - state[:, None, 7:13]
            x[..., 32:34] = goals[..., [6, 13]]
        return _normalize(x, self.actions)

    def decode(self, actions, state):
        """Return absolute EEF poses (LIBERO) or joint targets (RoboTwin)."""
        anchor = state[:, None]
        x = actions.float().clone()
        i, g = self.actions["zscore_indices"], self.actions["gripper_indices"]
        x[..., i] = x[..., i] * x.new_tensor(self.actions["std"]) + x.new_tensor(self.actions["mean"])
        x[..., g] = (x[..., g] + 1) / 2
        if self.task == "robotwin":
            left = anchor[..., :6] + x[..., 18:24]
            right = anchor[..., 7:13] + x[..., 25:31]
            return torch.cat((left, x[..., 32:33], right, x[..., 33:34]), dim=-1)

        rotation = _rotation(anchor[..., 3:7])
        xyz = anchor[..., :3] + (rotation @ x[..., 9:12, None]).squeeze(-1)
        first = F.normalize(x[..., 12:15], dim=-1)
        raw = x[..., 15:18]
        second = F.normalize(raw - (first * raw).sum(-1, keepdim=True) * first, dim=-1)
        relative = torch.stack((first, second, torch.linalg.cross(first, second)), dim=-2)
        return torch.cat((xyz, _quaternion(rotation @ relative), x[..., 33:34]), dim=-1)

    def metadata(self):
        """Geometry and representations needed to use the exported policy."""
        shared = {
            "task": self.task,
            "color_space": "RGB",
            "image_size": 384,
            "patch_size": 16,
            "resampling": "bilinear",
            "image_mean": [0.485, 0.456, 0.406],
            "image_std": [0.229, 0.224, 0.225],
            "action_dim": 48,
            "chunk_size": 16,
            "history_length": 1,
            "fps": self.fps,
            "domain_id": self.domain,
            "video_endpoints": [0, 4, 8, 12, 16],
            "action_endpoints": list(range(1, 17)),
            "gripper_normalization": "2 * openness - 1",
        }
        if self.task == "libero":
            return dict(
                shared,
                state_dim=10,
                state_layout="right_eef_xyz_rot6_gripper_v1",
                camera_order=["agentview_image", "robot0_eye_in_hand_image"],
                layout="wrist_over_agent",
                vertical_flip=True,
                input_state_dim=8,
                output="absolute_xyz_xyzw_openness",
            )
        return dict(
            shared,
            state_dim=14,
            state_layout="robotwin_bimanual_joint6_gripper_v1",
            camera_order=["head_camera", "left_camera", "right_camera"],
            layout="head_over_wrists",
            head_area=64000,
            input_state_dim=14,
            output="absolute_joint_positions",
        )
