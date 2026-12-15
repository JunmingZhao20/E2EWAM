"""Action-conditioned prediction of future visual features."""

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .attention import BodyLinear, FlowTransformer, rotary_grid


class TransitionEmbedding(nn.Module):
    def __init__(self, width, action_dim, domains):
        super().__init__()
        self.register_buffer("mode_id", torch.tensor(1))
        self.encoder = nn.Sequential(
            BodyLinear(4 * action_dim, width, domains), nn.SiLU(), nn.Linear(width, 6 * width)
        )

    def forward(self, actions, valid, domain_ids):
        # The four visual transitions cover only steps 1 through 16.
        grouped = actions[:, :16].masked_fill(~valid[:, :16], 0).reshape(len(actions), 4, -1)
        hidden = self.encoder[0](grouped, domain_ids)
        mod = self.encoder[2](self.encoder[1](hidden))
        covered = valid[:, :16].reshape(len(actions), 4, -1).any(-1)
        return mod.masked_fill(~covered[..., None], 0)


class LatentReadout(nn.Module):
    def __init__(self, width, output_dim, eps):
        super().__init__()
        self.modulation = nn.Parameter(torch.zeros(1, 1, 2, width))
        self.norm = nn.LayerNorm(width, eps=eps, elementwise_affine=False)
        self.proj = nn.Linear(width, output_dim)

    def forward(self, x, time):
        params = time[:, :, None] + self.modulation.to(time.dtype)
        shift, scale = params.unbind(dim=2)
        return self.proj(self.norm(x) * (1 + scale) + shift)


class LatentPredictor(FlowTransformer):
    """Produce current-frame attention keys and values with optional future targets."""

    def __init__(self, config):
        spec = config["predictor"]
        super().__init__(spec, config["text"]["hidden_dim"])
        self.units = spec["time_units_per_second"]
        channels = config["vision"]["hidden_dim"]
        self.patch_embedding = nn.Conv3d(channels, self.width, 1)
        self.action_conditioner = TransitionEmbedding(
            self.width, config["action_dim"], config["action_head"]["domains"]
        )
        self.head = LatentReadout(self.width, channels, spec["eps"])

    def forward(
        self,
        grids,
        patch_mask,
        text,
        text_mask,
        fps,
        *,
        timestep=None,
        actions=None,
        action_valid=None,
        domain_ids=None,
    ):
        batch, frames, height, width, channels = grids.shape
        area = height * width
        valid = patch_mask.flatten(1)
        x = self.patch_embedding(grids.movedim(-1, 1).contiguous())
        x = x.movedim(1, -1).flatten(1, 3).masked_fill(~valid[..., None], 0)

        # Each query sees every valid patch from its own frame and earlier frames.
        frame = torch.arange(frames, device=x.device).repeat_interleave(area)
        allowed = (frame[:, None] >= frame[None, :]) & valid[:, None, None, :]
        phase = rotary_grid(fps, self.units, frames, height, width)

        # Project one row per patch, including the clean, zero-time observation.
        times = x.new_zeros(batch, frames * area)
        if frames > 1:
            times[:, area:] = timestep[:, None]
        time, mod, context, lang_mask = self.condition(times, text.to(x.dtype), text_mask)
        if frames > 1:
            condition = self.action_conditioner(actions.to(x.dtype), action_valid, domain_ids)
            condition = torch.cat([torch.zeros_like(condition[:, :1]), condition], dim=1)
            mod = (mod.unflatten(1, (frames, area)) + condition[:, :, None]).flatten(1, 2)
        mod = mod.unflatten(-1, (6, self.width))

        history = []
        visible = patch_mask[:, 0].flatten(1)[:, None, :, None]
        for block in self.blocks:
            args = (x, mod, phase, allowed, context, lang_mask)
            if self.training and torch.is_grad_enabled():
                x, kv = checkpoint(block, *args, use_reentrant=False)
            else:
                x, kv = block(*args)
            history.append(tuple(t[:, :, :area].masked_fill(~visible, 0) for t in kv))

        if frames == 1:
            return None, history
        velocity = self.head(x, time)[:, area:].reshape(batch, frames - 1, height, width, channels)
        return velocity.masked_fill(~patch_mask[:, 1:, ..., None], 0), history
