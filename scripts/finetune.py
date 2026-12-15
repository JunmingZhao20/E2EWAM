"""Fine-tune one E2EWAM policy with torchrun and export its inference files."""

import argparse
import json
import math
import os
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist
import yaml
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor
from torch.utils.data import DataLoader

from e2ewam import E2EWAM
from e2ewam.checkpoint import export_policy, initialize, restore_training, save_training
from e2ewam.data.clips import ClipDataset
from e2ewam.data.sampling import batch_sampler, rank_batches
from e2ewam.data.transforms import augment, resolve_augmentation
from e2ewam.processing import Processor, prepare_images


def schedule(step, config):
    """Linear warmup, stable learning rate, then cosine decay."""
    if step < config["warmup_steps"]:
        return step / config["warmup_steps"]
    start = config["steps"] - config["decay_steps"]
    if step <= start:
        return 1.0
    progress = (step - start) / config["decay_steps"]
    floor = config["min_lr"] / config["learning_rate"]
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))


def optimizer_for(model, config):
    decay, no_decay = [], []
    layer_norms = {
        id(p)
        for layer in model.modules()
        if isinstance(layer, torch.nn.LayerNorm)
        for p in layer.parameters()
    }
    for name, p in model.named_parameters():
        if p.requires_grad:
            group = no_decay if "bias" in name or id(p) in layer_norms else decay
            group.append(p)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0}],
        lr=config["learning_rate"],
        betas=(0.9, 0.95),
        eps=1e-8,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda i: schedule(i, config))
    return optimizer, scheduler


def compile_blocks(model):
    """Compile in place before FSDP so checkpoint keys stay unchanged."""
    for block in (*model.predictor.blocks, *model.action_head.blocks):
        block.compile(mode="default", fullgraph=True)


def shard_model(model, world_size, local_world_size):
    """Shard within each node, replicating over nodes with the same local size."""
    policy = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16, output_dtype=torch.bfloat16
    )
    nodes, remainder = divmod(world_size, local_world_size)
    if remainder or nodes == 0:
        raise ValueError("Use the same number of workers on each node.")
    if nodes == 1 or local_world_size == 1:
        mesh = init_device_mesh("cuda", (world_size,), mesh_dim_names=("shard",))
    else:
        mesh = init_device_mesh("cuda", (nodes, local_world_size), mesh_dim_names=("replicate", "shard"))
    for layers in (
        model.vision_encoder.backbone.blocks,
        model.target_encoder.backbone.blocks,
        model.predictor.blocks,
        model.action_head.blocks,
    ):
        for layer in layers:
            fully_shard(layer, mesh=mesh, mp_policy=policy)
    fully_shard(model, mesh=mesh, mp_policy=policy)


def training_inputs(batch, processor, config, step):
    state, goals = batch["state"], batch["goals"]
    conditions = processor.conditions(state)
    actions = processor.encode(state, goals, batch.get("eef"))
    rgb = augment(batch["images"], config.get("augmentation", processor.task))
    b, t = rgb.shape[:2]
    pixels, valid, view_masks = prepare_images(rgb.flatten(0, 1), processor.task)
    scale = torch.ones_like(batch["phase"])
    if step < config["phase_end_step"]:
        # The original model receives BF16 phase values before computing the scale in FP32.
        scale = scale - config["phase_strength"] * batch["phase"].bfloat16().float()
    return dict(
        pixels=pixels.unflatten(0, (b, t)),
        patch_mask=valid.unflatten(0, (b, t)),
        view_masks=view_masks.unflatten(0, (b, t))[:, 0],
        loss_config=config["loss"],
        actions=actions,
        action_valid=conditions["action_mask"][:, None].expand_as(actions),
        state_scale=scale,
        state_noise_std=config["state_noise"],
        text=batch["context"],
        text_mask=batch["text_mask"],
        **conditions,
    )


def step_weights(width, world, groups):
    # Both tasks supervise all clips. FSDP averages across ranks, so give
    # each local mean a weight proportional to its real sample count.
    return [len(group) * world / width for group in groups]


def training_window(config, start, stop_after, save_at):
    """Bound this invocation without changing the sample plan or LR schedule."""
    stop = config["steps"] if stop_after is None else stop_after
    if stop_after is not None and not start < stop <= config["steps"]:
        raise ValueError("--stop-after must exceed the completed step and fit the recipe.")
    if any(not start < step <= stop for step in save_at):
        raise ValueError("--save-at steps must fall within the requested training window.")
    interval = config["save_every"]
    first = (start // interval + 1) * interval
    return stop, {stop, *save_at, *range(first, stop + 1, interval)}


def train(args):
    config = yaml.safe_load(args.config.read_text())
    config["augmentation"] = resolve_augmentation(config)
    config["compile_blocks"] = args.compile_blocks
    config["precision"] = "fsdp2_bf16"
    start = 0
    if args.resume:
        progress = json.loads((args.resume / "progress.json").read_text())
        if progress["recipe"].get("precision") != config["precision"]:
            raise ValueError("Cannot resume with a different training precision. Start a new run.")
        start = progress["step"]
    stop, save_steps = training_window(config, start, args.stop_after, args.save_at)

    # torchrun supplies the local device index after CUDA_VISIBLE_DEVICES remapping.
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    if world == 1:
        # A private store lets direct Python launches use the same FSDP2 precision policy.
        dist.init_process_group("nccl", store=dist.HashStore(), rank=0, world_size=1, device_id=device)
    else:
        dist.init_process_group("nccl", device_id=device)

    width = config["global_batch_size"]
    micro_batch = args.micro_batch_size
    if micro_batch is None:
        micro_batch = 1 if world == 1 else 16
    torch.manual_seed(config["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    processor = Processor(config["task"], config["stats_dir"])
    dataset = ClipDataset(args.data, config)
    if dataset.order.shape != (config["steps"], config["global_batch_size"]):
        raise ValueError("The prepared sample order does not match this recipe.")
    groups = rank_batches(config, rank, world, micro_batch)
    weights = step_weights(width, world, groups)
    config["order_sha256"] = dataset.order_sha256
    config["sampling_sha256"] = dataset.sampling_sha256
    config.update(world_size=world, local_world_size=local_world, micro_batch_size=micro_batch)

    if args.resume:
        saved = progress["recipe"]
        saved["augmentation"] = resolve_augmentation(saved)
        if saved["compile_blocks"] != args.compile_blocks:
            raise ValueError("Resume with the same compile setting. Use --no-compile for eager runs.")
        if saved != config:
            raise ValueError("Resume with the same recipe, sample order and batch geometry.")
        with torch.device("meta"):
            model = E2EWAM(progress["config"])
        model.to_empty(device=device)
    else:
        model = initialize(args.pretrained, config).to(device)
    if args.compile_blocks:
        compile_blocks(model)
    shard_model(model, world, local_world)
    optimizer, scheduler = optimizer_for(model, config)
    # Both reference runs seed model noise identically on each rank.
    torch.manual_seed(config["seed"])
    if args.resume:
        restore_training(args.resume, model, optimizer, scheduler, progress)

    if rank == 0:
        args.out.mkdir(exist_ok=True, parents=True)
        (args.out / "config.yaml").write_text(yaml.safe_dump(config))
    # Empty groups occur when a final round has fewer samples than ranks.
    # All ranks must still run the model. Slot zero carries zero loss weight.
    sampler = batch_sampler(dataset.order[:stop], groups, start)
    batches = iter(
        DataLoader(
            dataset,
            batch_sampler=(indices or [0] for indices in sampler),
            num_workers=args.workers,
            pin_memory=True,
            generator=torch.Generator().manual_seed(config["seed"] + rank),
        )
    )
    model.train()
    last_step, last_time = start, perf_counter()
    for step in range(start, stop):
        optimizer.zero_grad(set_to_none=True)
        metrics = torch.zeros(3, device=device)
        for part, weight in enumerate(weights):
            if world > 1:
                model.set_requires_gradient_sync(part == len(weights) - 1)
            batch = {k: v.to(device, non_blocking=True) for k, v in next(batches).items()}
            inputs = training_inputs(batch, processor, config, step)
            losses = model(**inputs)
            (losses["loss"] * weight).backward()
            metrics += weight * torch.stack(
                [losses[k].detach() for k in ("loss", "visual_loss", "action_loss")]
            )
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
        lr = optimizer.param_groups[0]["lr"]
        optimizer.step()
        scheduler.step()
        model.update_ema(config["ema"])

        completed = step + 1
        if completed == 1 or completed % 50 == 0 or completed == args.stop_after:
            if world > 1:
                dist.all_reduce(metrics)
            if isinstance(norm, DTensor):
                norm = norm.full_tensor()
            if args.stop_after is not None:
                peak = torch.tensor(torch.cuda.max_memory_allocated(device), device=device)
                if world > 1:
                    dist.all_reduce(peak, op=dist.ReduceOp.MAX)
            if rank == 0:
                loss, visual, action = (metrics / world).tolist()
                record = {
                    "step": completed,
                    "lr": lr,
                    "loss": loss,
                    "visual_loss": visual,
                    "action_loss": action,
                    "grad_norm": norm.item(),
                }
                if args.stop_after is not None:
                    now = perf_counter()
                    record["samples_per_second"] = (completed - last_step) * width / (now - last_time)
                    record["peak_allocated_gib"] = peak.item() / 2**30
                    last_step, last_time = completed, now
                row = json.dumps(record)
                print(row, flush=True)
                with (args.out / "metrics.jsonl").open("a") as f:
                    print(row, file=f)
        if completed in save_steps:
            folder = args.out / "checkpoints" / f"step-{completed}"
            save_training(folder, model, optimizer, scheduler, completed, config)

    export_policy(args.out / "policy", model, processor, config["stats_dir"])
    if world > 1:
        dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pretrained", type=Path)
    source.add_argument("--resume", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--stop-after", type=int,
        help="Save and export after this absolute update, keeping the full recipe schedule.",
    )
    parser.add_argument(
        "--save-at", type=int, nargs="+", default=(),
        help="Additional absolute updates at which to save training checkpoints.",
    )
    parser.add_argument(
        "--no-compile",
        dest="compile_blocks",
        action="store_false",
        help="Disable torch.compile for the predictor and action head blocks.",
    )
    parser.add_argument(
        "--micro-batch-size",
        type=int,
        help="Maximum samples per GPU per forward pass (default 1 on one GPU, 16 otherwise).",
    )
    train(parser.parse_args())
