"""Shared evaluation arguments, run metadata and episode records."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import platform
import shutil
import subprocess
import sys
from contextlib import contextmanager
from multiprocessing.connection import wait
from pathlib import Path


def evaluation_parser(description):
    parser = argparse.ArgumentParser(description=description)
    for flag in ("root", "policy", "text", "out", "policy-python"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--gpus", default="0", help="Comma-separated visible device indices, e.g. 0,2,3")
    return parser


def select_devices(spec):
    """Respect any existing visibility mask, including GPU UUIDs."""
    indices = [int(x) for x in spec.split(",")]
    if len(set(indices)) != len(indices) or min(indices) < 0:
        raise ValueError("--gpus requires distinct nonnegative indices.")
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        return [str(i) for i in indices]
    visible = [x.strip() for x in os.environ["CUDA_VISIBLE_DEVICES"].split(",") if x.strip()]
    if max(indices) >= len(visible) or "-1" in visible:
        raise ValueError("--gpus selects a device outside CUDA_VISIBLE_DEVICES.")
    return [visible[i] for i in indices]


def _worker(evaluate, args, rank):
    args.rank = rank
    device = args.devices[rank]
    os.environ["CUDA_VISIBLE_DEVICES"] = device
    if device.isdigit():
        os.environ["MUJOCO_EGL_DEVICE_ID"] = device
    evaluate(args)


def dispatch(args, evaluate, task_count):
    """One simulator and policy process pair per GPU, one score for the full plan."""
    args.devices = select_devices(args.gpus)[:task_count]
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "run.json").exists() or (args.out / "episodes.jsonl").exists():
        raise FileExistsError(f"Choose a new evaluation directory: {args.out}")
    if len(args.devices) == 1:
        return _worker(evaluate, args, 0)

    parts = args.out / "parts"
    parts.mkdir()
    ctx = mp.get_context("spawn")
    pending = {}
    try:
        for rank in range(len(args.devices)):
            proc = ctx.Process(target=_worker, args=(evaluate, args, rank))
            proc.start()
            pending[proc.sentinel] = proc
        while pending:
            for handle in wait(pending):
                proc = pending.pop(handle)
                proc.join()
                if proc.exitcode:
                    raise RuntimeError(f"Evaluation process {proc.pid} exited with code {proc.exitcode}")
    finally:
        for proc in pending.values():
            proc.terminate()
            proc.join()
        # Preserve partial records for diagnosis. Only a successful run is scoreable.
        with (args.out / "episodes.jsonl").open("xb") as merged:
            for part in sorted(parts.glob("*.jsonl")):
                with part.open("rb") as source:
                    shutil.copyfileobj(source, merged)
    path = args.out / "run.json"
    run = json.loads(path.read_text())
    run["workers_finished"] = True
    path.write_text(json.dumps(run, indent=2) + "\n")


def task_shard(tasks, args):
    """Keep all trials for a task together to preserve the upstream seed sequence."""
    return list(tasks)[args.rank :: len(args.devices)]


def missing_instruction(instruction, task):
    return not isinstance(instruction, str) or instruction.strip() in ("", task)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def revision(root):
    return subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()


@contextmanager
def start_run(args, benchmark, mode, expected, policy, **protocol):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    multi = len(args.devices) > 1
    records = out / "parts" / f"{args.rank:04}.jsonl" if multi else out / "episodes.jsonl"
    if args.rank != 0:
        with records.open("x") as stream:
            yield stream
        return
    with (out / "expected.jsonl").open("x") as stream:
        for item in expected:
            print(json.dumps(item), file=stream)
    files = (
        "model.safetensors",
        "config.json",
        "preprocessor_config.json",
        "inference_config.json",
        "action_stats.json",
        "state_stats.json",
    )
    run = {
        "benchmark": benchmark,
        "devices": args.devices,
        "workers_finished": not multi,
        "mode": mode,
        "protocol": protocol,
        "expected": len(expected),
        "code": revision(Path(__file__).resolve().parents[1]),
        "simulator": revision(args.root),
        "simulator_python": platform.python_version(),
        "policy": policy.info,
        "sha256": {name: sha256(args.policy / name) for name in files},
    }
    (out / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    with records.open("x") as stream:
        try:
            yield stream
        finally:
            error = sys.exc_info()[1]
            if error is not None:
                run["error"] = f"{type(error).__name__}: {error}"
                (out / "run.json").write_text(json.dumps(run, indent=2) + "\n")


def record(stream, episode, **result):
    print(json.dumps(dict(episode, **result), allow_nan=False), file=stream, flush=True)
