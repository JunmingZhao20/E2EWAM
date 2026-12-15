"""Framewise ViT-g/16 image features and intermediate residual streams.

The image backbone follows V-JEPA 2.1. See NOTICE for the MIT license.
Copyright (c) Meta Platforms, Inc. and affiliates.
"""

from collections import OrderedDict
from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def _angles(height, width, device, dtype):
    """Rescale patch coordinates to the original 16 by 16 rotary lattice."""
    row = torch.arange(height, device=device).float() * 15 / (height - 1)
    col = torch.arange(width, device=device).float() * 15 / (width - 1)
    coords = torch.stack(torch.meshgrid(row, col, indexing="ij"), dim=2)
    bands = torch.arange(10, device=device, dtype=dtype) / 10
    # CUDA autocast rounds the einsum inputs before multiplication.
    phase = torch.einsum("...,f->...f", coords, 1.0 / (10000**bands)).reshape(height * width, 20, 1)
    return phase.cos(), phase.sin()


def _rotate(q, cos, sin):
    # Temporal coordinate zero. The final four channels have no positional term.
    xy = q[..., 20:60].unflatten(-1, (20, 2))
    orthogonal = torch.stack([-xy[..., 1], xy[..., 0]], dim=-1)
    spatial = (xy * cos + orthogonal * sin).flatten(-2)
    return torch.cat([q[..., :20], spatial, q[..., 60:]], dim=-1).to(q.dtype)


class ImageAttention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(width, width * 3)
        self.proj = nn.Linear(width, width)

    def forward(self, x, valid, cos, sin):
        batch, length, width = x.shape
        qkv = self.qkv(x).reshape(batch, length, 3, self.heads, width // self.heads)
        q, k, v = qkv.transpose(1, 3).unbind(2)
        out = F.scaled_dot_product_attention(
            _rotate(q, cos, sin), _rotate(k, cos, sin), v, attn_mask=valid[:, None, None]
        )
        return self.proj(out.transpose(1, 2).flatten(2))


class ImageBlock(nn.Module):
    def __init__(self, width, heads, ffn):
        super().__init__()
        self.norm1 = nn.LayerNorm(width, eps=1e-6)
        self.attn = ImageAttention(width, heads)
        self.norm2 = nn.LayerNorm(width, eps=1e-6)
        self.mlp = nn.Sequential(
            OrderedDict(
                [
                    ("fc1", nn.Linear(width, ffn)),
                    ("act", nn.GELU()),
                    ("fc2", nn.Linear(ffn, width)),
                ]
            )
        )

    def forward(self, x, valid, cos, sin):
        x = x + self.attn(self.norm1(x), valid, cos, sin)
        x = x + self.mlp(self.norm2(x))
        return x.masked_fill(~valid[..., None], 0)


class VisionEncoder(nn.Module):
    """Encode a batch of normalized RGB frames into [B, H, W, D] patch grids."""

    def __init__(self, config):
        super().__init__()
        width, patch = config["hidden_dim"], config["patch_size"]
        self.levels = config["feature_layers"]
        self.backbone = net = nn.Module()

        # Keep both stems in the weight format. Only the image stem is trainable.
        for frames, name in [(1, "patch_embed_img"), (2, "patch_embed")]:
            kernel = (frames, patch, patch)
            stem = nn.Sequential(OrderedDict(proj=nn.Conv3d(3, width, kernel, stride=kernel)))
            setattr(net, name, stem.requires_grad_(frames == 1))
        net.img_mod_embed = nn.Parameter(torch.zeros(1, 1, width))
        net.video_mod_embed = nn.Parameter(torch.zeros(1, 1, width), requires_grad=False)
        net.blocks = nn.ModuleList(
            ImageBlock(width, config["num_heads"], config["ffn_dim"])
            for _ in range(config["num_layers"])
        )
        net.norms_block = nn.ModuleList(
            nn.LayerNorm(width, eps=1e-6).requires_grad_(depth == config["num_layers"])
            for depth in self.levels
        )

    def forward(self, pixels, patch_mask, *, capture=True):
        net = self.backbone
        batch, height, width = patch_mask.shape
        x = net.patch_embed_img(pixels.unsqueeze(2)).flatten(2).transpose(1, 2)
        valid = patch_mask.flatten(1)
        features = []
        # Match the backbone's local CUDA autocast, including rotary frequencies.
        block_autocast = (
            torch.autocast("cuda", dtype=x.dtype)
            if x.is_cuda and x.dtype in (torch.float16, torch.bfloat16)
            else nullcontext()
        )
        with block_autocast:
            cos, sin = _angles(height, width, x.device, x.dtype)
            x = x + net.img_mod_embed
            for index, block in enumerate(net.blocks, 1):
                if self.training and torch.is_grad_enabled():
                    x = checkpoint(block, x, valid, cos, sin, use_reentrant=False)
                else:
                    x = block(x, valid, cos, sin)
                if capture and index in self.levels:
                    features.append(x.reshape(batch, height, width, -1))
        x = net.norms_block[-1](x).masked_fill(~valid[..., None], 0)
        return x.reshape(batch, height, width, -1), features
