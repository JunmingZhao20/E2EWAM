"""Index RoboTwin 2.0 Clean demonstrations without duplicating the HDF5 files."""

import io
import json
import os

import h5py
import numpy as np
from PIL import Image

from .phase import motion_phase

CAMERAS = ("head_camera", "left_camera", "right_camera")


def retained_rows(joints, *, remove_idle, idle_threshold, min_idle_steps):
    """Drop long interior idle runs, keeping their final waypoint."""
    if type(remove_idle) is not bool:
        raise ValueError("remove_idle must be a boolean.")
    if not remove_idle:
        return np.arange(len(joints))
    if type(min_idle_steps) is not int or min_idle_steps < 1:
        raise ValueError("min_idle_steps must be a positive integer.")
    if type(idle_threshold) not in (int, float) or not 0 < idle_threshold < np.inf:
        raise ValueError("idle_threshold must be a positive finite number.")
    velocity = np.diff(joints.astype(np.float64), axis=0)
    idle = np.linalg.norm(velocity, axis=1) < idle_threshold
    edges = np.flatnonzero(np.diff(np.pad(idle, 1)))
    keep = np.ones(len(joints), dtype=bool)
    for first, after in edges.reshape(-1, 2):
        if 0 < first and after < len(idle) and after - first >= min_idle_steps:
            keep[first:after] = False
    return np.flatnonzero(keep)


def _end_effectors(demo, rows):
    poses = np.stack([demo[f"endpose/{arm}_endpose"][rows] for arm in ("left", "right")], axis=1)
    # Change the native scalar-first quaternions to the policy's xyzw order.
    return poses[..., [0, 1, 2, 4, 5, 6, 3]]


def demonstrations(raw, out, preprocessing):
    for task in sorted((raw / "dataset/Clean").iterdir()):
        if not task.is_dir():
            continue
        for index in range(50):
            path = task / "data" / f"episode{index}.hdf5"
            prompts = task / "instructions" / f"episode{index}.json"
            record = {
                "task": task.name,
                "path": os.path.relpath(path, out),
                "instructions": json.loads(prompts.read_text())["seen"],
            }
            with h5py.File(path, "r") as demo:
                joints = demo["joint_action/vector"][:]
                poses = _end_effectors(demo, slice(None))
            phase = np.maximum(
                motion_phase(poses[:, 0], joints[:, 6]), motion_phase(poses[:, 1], joints[:, 13])
            )
            yield record, retained_rows(joints, **preprocessing), phase


def read_clip(directory, record, rows):
    with h5py.File(directory / record["path"], "r") as demo:
        joints = demo["joint_action/vector"][rows].astype(np.float32)
        eef = _end_effectors(demo, rows).astype(np.float32)
        views = []
        for name in CAMERAS:
            jpeg = demo[f"observation/{name}/rgb"][rows[::4]]
            # The recorder passed RGB to a BGR JPEG writer. Undo its channel swap.
            frames = [np.asarray(Image.open(io.BytesIO(frame)).convert("RGB")) for frame in jpeg]
            views.append(np.stack(frames)[..., ::-1])
    return {"images": np.stack(views, axis=1), "state": joints[0], "goals": joints[1:], "eef": eef}
