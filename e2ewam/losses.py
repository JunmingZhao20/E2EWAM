"""Flow matching objectives for vision and action."""

import math

import torch


def visual_flow(clean, valid, time_shift):
    """Sample noisy visual targets and their flow times."""
    u = torch.randn(len(clean), device=clean.device).sigmoid()
    shifted = time_shift * u / (1 + (time_shift - 1) * u)
    timestep = (1000 * shifted).to(clean.dtype)
    noise = torch.randn_like(clean)
    sigma = (timestep / 1000).view(-1, 1, 1, 1, 1)
    noisy = (1 - sigma) * clean + sigma * noise
    return noisy.masked_fill(~valid[..., None], 0), timestep


def action_flow(actions, active, valid, time_beta, min_time):
    """Sample noisy actions, flow times and target velocities."""
    alpha, beta = actions.new_tensor(time_beta, dtype=torch.float32).unbind()
    u = torch.distributions.Beta(alpha, beta).sample((len(actions),))
    timestep = ((min_time + (1 - min_time) * u) * 1000).to(actions.dtype)
    sigma = (timestep / 1000)[:, None, None]
    clean = actions.masked_fill(~valid, 0)
    noise = torch.randn_like(actions).masked_fill(~active[:, None], 0)
    return (1 - sigma) * clean + sigma * noise, timestep, noise - clean


def temporal_ac_ratio(target, valid):
    """Compute each patch's fraction of energy in temporal variations."""
    reference = target.float().masked_fill(~valid[..., None], 0)
    counts = valid.sum(1).clamp_min(1)
    energy = reference.square().sum((1, 4))
    delta = (reference - reference[:, :1]).masked_fill(~valid[..., None], 0)
    centered = delta - (delta.sum(1) / counts[..., None])[:, None]
    ac = centered.masked_fill(~valid[..., None], 0).square().sum((1, 4))
    return ac / energy.clamp_min(1e-12)


@torch.no_grad()
def supervised_patches(
    target, valid, view_masks, *, ac_ratio_threshold, mask_ratio_upper_bound, non_wrist_only
):
    """Select spatial patches for the visual objective."""
    future = valid[:, 1:].all(dim=1)
    if mask_ratio_upper_bound == 0:
        return future

    views = view_masks[:, :1] if non_wrist_only else view_masks
    candidates = views & future[:, None]
    ratio = temporal_ac_ratio(target, valid)[:, None]
    static = candidates & (ratio <= ac_ratio_threshold)
    if mask_ratio_upper_bound is not None:
        counts = candidates.flatten(2).sum(-1, keepdim=True)
        limit = (counts.double() * mask_ratio_upper_bound).floor()
        scores = ratio.expand_as(candidates).masked_fill(~static, torch.inf).flatten(2)
        order = scores.argsort(dim=-1, stable=True)
        rank = order.argsort(dim=-1)
        static &= (rank < limit).view_as(static)
    return future & ~static.any(dim=1)


def visual_loss(velocity, noisy, timestep, target, patches, dct_weights):
    """Measure reconstruction error in the temporal frequency domain."""
    sigma = (timestep.float() / 1000).view(-1, 1, 1, 1, 1)
    error = noisy.float() - sigma * velocity.float() - target.float()
    error = error.masked_fill(~patches[:, None, :, :, None], 0)
    frames = error.size(1)
    index = torch.arange(frames, device=error.device, dtype=torch.float32)
    dct = torch.cos((math.pi / frames) * index[:, None] * (index + 0.5)) * math.sqrt(2 / frames)
    dct[0] /= math.sqrt(2)
    modes = torch.einsum("kt,bthwc->bkhwc", dct, error)
    weights = error.new_tensor(dct_weights).view(frames)
    weighted = modes.square() * (weights / weights.mean())[None, :, None, None, None]
    count = patches.sum((1, 2)) * frames * error.size(-1)
    return (weighted.flatten(1).sum(1) / count.clamp_min(1)).mean()


def action_loss(velocity, target, valid):
    """Measure velocity error over valid actions."""
    error = (velocity - target).square().masked_fill(~valid, 0)
    count = valid.flatten(1).sum(1)
    per_example = error.flatten(1).sum(1) / count.clamp_min(1)
    return per_example.sum() / (count > 0).sum().clamp_min(1)
