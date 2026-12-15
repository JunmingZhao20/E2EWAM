"""Detect motion transitions before applying temporal subsampling."""

import torch

from ..processing import _rotation


def _unit(x):
    length = x.norm(dim=-1, keepdim=True)
    return torch.where(length > 1e-8, x / length, 0)


def _prefix(values):
    return torch.cat((torch.zeros_like(values[:1]), values.cumsum(0)))


def _rotation_steps(quaternions):
    """SO(3) log of each orientation relative to the previous frame."""
    orientation = _rotation(quaternions)
    delta = orientation[:-1].mT @ orientation[1:]
    angle = ((delta.diagonal(dim1=1, dim2=2).sum(1) - 1) / 2).clamp(-1, 1).acos()
    sine = angle.sin()
    skew = (delta - delta.mT) * 0.5
    axis = skew[:, [2, 0, 1], [1, 2, 0]]
    return axis * torch.where(sine > 1e-8, angle / sine, 1)[:, None]


def motion_phase(pose, gripper):
    """Return the Gaussian proximity to the nearest change of motion.

    Each segment scores translation and rotation cosines, plus 0.002
    for each gripper movement matching the direction of the segment.
    The optimal partition pays 16 for every internal boundary.
    """
    pose = torch.as_tensor(pose, dtype=torch.float64)
    grip = torch.as_tensor(gripper, dtype=torch.float64).diff()
    motion = torch.stack((pose[:, :3].diff(dim=0), _rotation_steps(pose[:, 3:7])), dim=1)
    path, headings = _prefix(motion), _prefix(_unit(motion))
    sign = _prefix(grip)
    histogram = _prefix(torch.eye(3, dtype=torch.float64)[grip.sign().long() + 1])
    n = len(pose)
    value = pose.new_zeros(n)
    parent = [0]
    for stop in range(1, n):
        axis = _unit(path[stop] - path[:stop])
        gains = (axis * (headings[stop] - headings[:stop])).sum(-1).sum(-1)
        direction = (sign[stop] - sign[:stop]).sign().long() + 1
        matches = (histogram[stop] - histogram[:stop]).gather(1, direction[:, None])
        scores = value[:stop] + (gains + 0.002 * matches[:, 0])
        scores[1:] -= 16
        value[stop], best = scores.max(0)
        parent.append(best.item())

    phase = pose.new_zeros(n)
    cut = parent[-1]
    while cut:
        distance = (torch.arange(n, dtype=torch.float64) - cut) / 3
        phase = torch.maximum(phase, torch.exp(-0.5 * distance.square()))
        cut = parent[cut]
    return phase.float().numpy()
