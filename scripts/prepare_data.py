"""Prepare demonstrations and encode each distinct instruction once."""

import argparse
import json
import struct
from hashlib import sha256
from pathlib import Path

import torch
import yaml

from e2ewam.data.clips import prepare_clips, rebuild_order
from e2ewam.data.sampling import validate_sampling


@torch.inference_mode()
def encode_instructions(encoder, prompts, out, config, assets):
    """Stream only unpadded BF16 tokens into one memory-mappable safetensors matrix."""
    offsets = [0]
    # Reserve a fixed-size JSON header so the full cache never needs to fit in RAM.
    with (out / "text.safetensors").open("wb") as file:
        file.write(struct.pack("<Q", 256))
        file.seek(264)
        for start in range(0, len(prompts), 16):
            context, mask = encoder(prompts[start : start + 16])
            for length in mask.sum(dim=1).tolist():
                offsets.append(offsets[-1] + length)
            matrix = context[mask].bfloat16().cpu().contiguous()
            file.write(memoryview(matrix.view(torch.uint8).numpy()))
        header = {
            "context": {
                "dtype": "BF16",
                "shape": [offsets[-1], matrix.size(-1)],
                "data_offsets": [0, file.tell() - 264],
            }
        }
        file.seek(8)
        file.write(json.dumps(header).encode().ljust(256))
    index = {
        "task": config["task"],
        "layer": config["text_layer"],
        "normalization": "final_rmsnorm",
        "assets": assets,
        "prompts": prompts,
        "offsets": offsets,
    }
    (out / "instructions.json").write_text(json.dumps(index, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--text", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--order-only",
        action="store_true",
        help="Rebuild the sample order in an existing prepared directory, reusing media and text.",
    )
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    validate_sampling(config)
    if args.order_only:
        rebuild_order(args.out, config)
        return
    if args.raw is None or args.text is None:
        parser.error("--raw and --text are required for full preparation.")

    from e2ewam.text import TextEncoder

    if config["task"] == "libero":
        from e2ewam.data.libero import demonstrations

        episodes = demonstrations(args.raw, args.out)
    elif config["task"] == "robotwin":
        from e2ewam.data.robotwin import demonstrations

        episodes = demonstrations(args.raw, args.out, config["preprocessing"])
    else:
        raise ValueError("Expected task libero or robotwin.")
    args.out.mkdir(parents=True, exist_ok=True)
    prompts = prepare_clips(episodes, args.out, config)
    print(f"Encoding {len(prompts)} unique instructions.")
    encoder = TextEncoder(args.text, config["text_layer"], args.device)
    assets = {
        "model": "google/umt5-xxl",
        "weight_index_sha256": sha256(
            (args.text / "pytorch_model.bin.index.json").read_bytes()
        ).hexdigest(),
        "tokenizer_sha256": sha256((args.text / "tokenizer.json").read_bytes()).hexdigest(),
    }
    encode_instructions(encoder, prompts, args.out, config, assets)


if __name__ == "__main__":
    main()
