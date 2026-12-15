"""Frozen UMT5-XXL encoder. Only the encoder shards are needed."""

import html
import json
import math
from pathlib import Path

import ftfy
import torch
from tokenizers import Tokenizer
from torch.nn import functional as F


def _norm(x, weight):
    scale = (x.float().square().mean(-1, keepdim=True) + 1e-6).rsqrt()
    return (x * scale).to(weight.dtype) * weight


def _buckets(size, device):
    """Bidirectional T5 relative positions, with eight exact distances per side."""
    position = torch.arange(size, device=device)
    delta = position[None, :] - position[:, None]
    d = delta.abs()
    coarse = 8 + (8 * torch.log(d.clamp_min(8) / 8) / math.log(16)).long()
    return torch.where(d < 8, d, coarse.clamp_max(15)) + 16 * (delta > 0)


class TextEncoder:
    """Read normalized features at block 16 or 24 of google/umt5-xxl."""

    def __init__(self, text_dir, layer, device):
        path = Path(text_dir)
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.enable_padding(length=128, pad_id=0, pad_token="<pad>")
        self.tokenizer.enable_truncation(max_length=128)

        # The official checkpoint shares its first three shards with the decoder.
        index = json.loads((path / "pytorch_model.bin.index.json").read_text())["weight_map"]
        keys = ["shared.weight", "encoder.final_layer_norm.weight"]
        keys.extend(k for k in index if k.startswith("encoder.block.") and int(k.split(".")[2]) < layer)
        params = {}
        for shard in sorted({index[k] for k in keys}):
            tensors = torch.load(path / shard, map_location="cpu", weights_only=True, mmap=True)
            for k in keys:
                if index[k] == shard:
                    params[k] = tensors[k].to(device=device, dtype=torch.bfloat16)

        self.embedding = params["shared.weight"]
        self.final_norm = params["encoder.final_layer_norm.weight"]
        self.blocks = []
        for i in range(layer):
            prefix = f"encoder.block.{i}.layer."
            self.blocks.append({k[len(prefix) :]: v for k, v in params.items() if k.startswith(prefix)})
        self.buckets = _buckets(128, device)

    @torch.no_grad()
    def __call__(self, instructions):
        prompts = [
            " ".join(html.unescape(html.unescape(ftfy.fix_text(s))).split()) for s in instructions
        ]
        tokens = self.tokenizer.encode_batch(prompts)
        device = self.embedding.device
        ids = torch.tensor([t.ids for t in tokens], device=device)
        valid = torch.tensor([t.attention_mask for t in tokens], dtype=torch.bool, device=device)
        x = F.embedding(ids, self.embedding)
        for block in self.blocks:
            h = _norm(x, block["0.layer_norm.weight"])
            q, k, v = (
                F.linear(h, block[f"0.SelfAttention.{key}.weight"])
                .unflatten(-1, (64, 64))
                .transpose(1, 2)
                for key in "qkv"
            )
            # T5 logits have no head-width scaling. Add a separate bias per layer.
            bias = F.embedding(self.buckets, block["0.SelfAttention.relative_attention_bias.weight"])
            scores = q @ k.transpose(-2, -1) + bias.permute(2, 0, 1)
            scores.masked_fill_(~valid[:, None, None, :], -torch.inf)
            weights = scores.float().softmax(-1).to(x.dtype)
            attended = (weights @ v).transpose(1, 2).flatten(2)
            x = x + F.linear(attended, block["0.SelfAttention.o.weight"])

            h = _norm(x, block["1.layer_norm.weight"])
            gate = F.linear(h, block["1.DenseReluDense.wi_0.weight"])
            linear = F.linear(h, block["1.DenseReluDense.wi_1.weight"])
            # Preserve the intermediate rounding of the tanh GELU in BF16.
            gate = (
                0.5 * gate * (1 + torch.tanh(math.sqrt(2 / math.pi) * (gate + 0.044715 * gate.pow(3))))
            )
            x = x + F.linear(linear * gate, block["1.DenseReluDense.wo.weight"])
        return _norm(x, self.final_norm).masked_fill(~valid[..., None], 0), valid
