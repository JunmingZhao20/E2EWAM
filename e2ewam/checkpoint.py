"""Strict model loading, training continuation and standalone policy export."""

import json
import shutil
from copy import deepcopy
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file

from .model import E2EWAM


def _write(path, values):
    path.write_text(json.dumps(values, indent=2) + "\n")


def load_model(folder, device="cpu"):
    folder = Path(folder)
    config = json.loads((folder / "config.json").read_text())
    with torch.device("meta"):
        model = E2EWAM(config)
    model.load_state_dict(load_file(folder / "model.safetensors"), strict=True, assign=True)
    return model.eval().to(device)


def initialize(folder, recipe):
    """Start a new 16-step policy from the complete online and EMA weights."""
    model = load_model(folder)
    config = model.config
    if config["variant"] != "pretrain":
        raise ValueError("Fine-tuning requires the pretraining checkpoint.")
    task = recipe["task"]
    cls, dim = {"libero": ("LIBEROPolicy", 10), "robotwin": ("RoboTwinPolicy", 14)}[task]
    config.update(variant=task, architectures=[cls], chunk_size=16, state_dim=dim)
    config["text"]["readout_layer"] = recipe["text_layer"]
    model.action_head.add_state(dim)
    if task == "robotwin":
        for layer in (
            model.action_head.action_encoder,
            model.action_head.head.proj,
            model.predictor.action_conditioner.encoder[0],
        ):
            layer.copy_domain(4, 5)
    return model.train()


def save_training(folder, model, optimizer, scheduler, step, recipe):
    """All ranks participate. The sampler resumes at the next global update."""
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict

    rank = dist.get_rank() if dist.is_initialized() else 0
    weights, optim = get_state_dict(model, optimizer)
    dcp.save({"model": weights, "optimizer": optim}, checkpoint_id=folder / "state")
    rng = {"cpu": torch.get_rng_state()}
    if next(model.parameters()).is_cuda:
        rng["cuda"] = torch.cuda.get_rng_state()
    torch.save(rng, folder / f"rng-{rank}.pt")
    if dist.is_initialized():
        dist.barrier()
    if rank == 0:
        _write(
            folder / "progress.json",
            {
                "step": step,
                "scheduler": scheduler.state_dict(),
                "config": model.config,
                "recipe": recipe,
            },
        )


def restore_training(folder, model, optimizer, scheduler, progress):
    """Restore an already constructed training model. Never reinitialize body slots."""
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

    rank = dist.get_rank() if dist.is_initialized() else 0
    weights, optim = get_state_dict(model, optimizer)
    state = {"model": weights, "optimizer": optim}
    dcp.load(state, checkpoint_id=folder / "state")
    set_state_dict(
        model, optimizer, model_state_dict=state["model"], optim_state_dict=state["optimizer"]
    )
    scheduler.load_state_dict(progress["scheduler"])
    rng = torch.load(folder / f"rng-{rank}.pt", map_location="cpu", weights_only=True)
    torch.set_rng_state(rng["cpu"])
    if "cuda" in rng:
        torch.cuda.set_rng_state(rng["cuda"])


def export_policy(folder, model, processor, stats_dir):
    """Gather full tensors on rank zero and save a portable inference directory."""
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_model_state_dict,
    )

    options = StateDictOptions(full_state_dict=True, cpu_offload=True)
    state = get_model_state_dict(model, options=options)
    if dist.is_initialized() and dist.get_rank() != 0:
        return
    folder.mkdir(parents=True, exist_ok=True)
    weights = {k: v.contiguous() for k, v in state.items() if not k.startswith("target_encoder.")}
    save_file(weights, folder / "model.safetensors")
    config = deepcopy(model.config)
    config["vision"]["target_encoder"] = False
    _write(folder / "config.json", config)
    _write(folder / "preprocessor_config.json", processor.metadata())
    _write(
        folder / "inference_config.json",
        {
            "denoise_steps": 20,
            "seed": 3072,
            "execution_horizon": 16,
            "action_space": "eef" if processor.task == "libero" else "joint",
        },
    )
    for name in ("action_stats.json", "state_stats.json"):
        shutil.copyfile(Path(stats_dir) / name, folder / name)
