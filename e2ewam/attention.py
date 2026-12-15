"""Attention, physical-time coordinates and conditioning for both flow models."""

import torch
from torch import nn
from torch.nn import functional as F


class BodyLinear(nn.Module):
    """Select one affine map per example. Rows follow the checkpoint's body order."""

    def __init__(self, inputs, outputs, domains):
        super().__init__()
        self.weight = nn.Embedding(domains, outputs * inputs)
        self.bias = nn.Embedding(domains, outputs)

    def forward(self, x, domain_ids):
        matrices = self.weight(domain_ids).unflatten(-1, (-1, x.size(-1)))
        return x.bmm(matrices.mT) + self.bias(domain_ids)[:, None]

    @torch.no_grad()
    def copy_domain(self, source, target):
        for table in (self.weight, self.bias):
            table.weight[target].copy_(table.weight[source])


class RMSNorm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        rms = (x.float().square().mean(-1, keepdim=True) + self.eps).rsqrt()
        return self.weight * (x * rms).to(x.dtype)


def time_embedding(t):
    """Continuous flow timesteps use 128 cosine and 128 sine channels."""
    powers = torch.arange(128, device=t.device, dtype=torch.float64) / -128
    angles = t.double()[..., None] * 10000.0**powers
    return torch.cat([angles.cos(), angles.sin()], -1).to(t.dtype)


def _phase(coord, pairs):
    powers = torch.arange(pairs, device=coord.device, dtype=torch.float64) / pairs
    return coord[..., None].double() * (1 / 10000.0**powers)


def rotary_grid(fps, units_per_second, frames, height, width):
    """Rotation per patch at offsets 0, 4, 8, ... in the control stream."""

    def axis(size):
        return torch.arange(size, device=fps.device)

    time = (axis(frames) * 4 / fps[:, None].double() * units_per_second).float()
    temporal = _phase(time, 12).repeat_interleave(height * width, dim=1)
    rows, cols = torch.meshgrid(axis(height), axis(width), indexing="ij")
    spatial = torch.cat([_phase(rows, 10), _phase(cols, 10)], -1)
    spatial = spatial.flatten(0, 1).repeat(frames, 1).expand(len(fps), -1, -1)
    angles = torch.cat([temporal, spatial], -1)
    return torch.polar(torch.ones_like(angles), angles)[:, None]


def rotary_actions(fps, units_per_second, length):
    """Action positions start one control step after the observation."""
    steps = torch.arange(1, length + 1, device=fps.device)
    time = (steps / fps[:, None].double() * units_per_second).float()
    angles = F.pad(_phase(time, 12), (0, 20))
    return torch.polar(torch.ones_like(angles), angles)[:, None]


def heads(x):
    return x.unflatten(-1, (-1, 64)).transpose(1, 2)


def rotate(x, phase):
    paired = torch.view_as_complex(heads(x).float().unflatten(-1, (32, 2)))
    return torch.view_as_real(paired * phase).flatten(-2).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, width, inner, eps):
        super().__init__()
        self.q = nn.Linear(width, inner)
        self.k = nn.Linear(width, inner)
        self.v = nn.Linear(width, inner)
        self.o = nn.Linear(inner, width)
        self.norm_q = RMSNorm(inner, eps)
        self.norm_k = RMSNorm(inner, eps)

    def forward(self, queries, source, allowed, phase=None, history=None):
        q = self.norm_q(self.q(queries))
        k = self.norm_k(self.k(source))
        v = heads(self.v(source))
        if phase is None:
            q, k = heads(q), heads(k)
        else:
            q, k = rotate(q, phase), rotate(k, phase)
        if history is not None:
            k = torch.cat([history[0], k], dim=2)
            v = torch.cat([history[1], v], dim=2)
        context = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        return self.o(context.transpose(1, 2).flatten(2)), (k, v)


class FlowBlock(nn.Module):
    """Modulate each visual token separately or share one vector across an action chunk."""

    def __init__(self, width, inner, ffn, eps):
        super().__init__()
        self.modulation = nn.Parameter(torch.zeros(1, 1, 6, width))
        self.norm1 = nn.LayerNorm(width, eps=eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(width, eps=eps, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(width, eps=eps)
        self.self_attn = Attention(width, inner, eps)
        self.cross_attn = Attention(width, inner, eps)
        self.ffn = nn.Sequential(
            nn.Linear(width, ffn), nn.GELU(approximate="tanh"), nn.Linear(ffn, width)
        )

    def forward(self, x, mod, phase, allowed, language, language_mask, history=None):
        params = mod + self.modulation.to(mod.dtype)
        bias, scale, gate, bias_ff, scale_ff, gate_ff = params.unbind(dim=2)
        tokens = self.norm1(x) * (1 + scale) + bias
        result, kv = self.self_attn(tokens, tokens, allowed, phase, history)
        x = x + gate * result
        text, _ = self.cross_attn(self.norm3(x), language, language_mask)
        x = x + text
        x = x + gate_ff * self.ffn(self.norm2(x) * (1 + scale_ff) + bias_ff)
        return x, kv


class FlowTransformer(nn.Module):
    """The predictor and action expert each own one stack and its embeddings."""

    def __init__(self, config, text_dim):
        super().__init__()
        self.width = width = config["hidden_dim"]
        self.inner = config["attn_head_dim"] * config["num_heads"]
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, width), nn.GELU(approximate="tanh"), nn.Linear(width, width)
        )
        self.time_embedding = nn.Sequential(nn.Linear(256, width), nn.SiLU(), nn.Linear(width, width))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))
        self.blocks = nn.ModuleList(
            FlowBlock(width, self.inner, config["ffn_dim"], config["eps"])
            for _ in range(config["num_layers"])
        )

    def condition(self, timestep, text, text_mask):
        t = self.time_embedding(time_embedding(timestep.flatten())).view(*timestep.shape, self.width)
        return t, self.time_projection(t), self.text_embedding(text), text_mask[:, None, None].bool()
