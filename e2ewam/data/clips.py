"""Temporal windows and training samples indexed by absolute draw position."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from safetensors.torch import load_file

from .sampling import sample_order, validate_sampling


def _digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _index_inputs(directory, config):
    return {
        "task": config["task"],
        "preprocessing": config.get("preprocessing"),
        "episodes_sha256": _digest(directory / "episodes.jsonl"),
        "rows_sha256": _digest(directory / "rows.npy"),
    }


def _order_settings(config):
    return {key: config[key] for key in ("seed", "steps", "global_batch_size", "sampling")}


def _read_index(directory, config):
    path = directory / "sampling.json"
    if not path.exists():
        raise ValueError("Missing sampling.json. Run full data preparation in a fresh directory.")
    plan = json.loads(path.read_text())
    if plan["inputs"] != _index_inputs(directory, config):
        raise ValueError("Task, preprocessing or episode index changed. Run full data preparation.")
    records = [json.loads(line) for line in (directory / "episodes.jsonl").read_text().splitlines()]
    return records, plan


def _write_order(directory, records, config, *, rebuild_windows):
    if rebuild_windows:
        stride = config["sampling"]["anchor_stride"]
        starts = []
        offset = 0
        for index, record in enumerate(records):
            length = record["retained_rows"]
            starts.extend((index, offset + start) for start in range(0, length - 16, stride))
            offset += length
        windows = np.array(starts, dtype=np.int32)
    else:
        windows = np.load(directory / "windows.npy")
    order = sample_order(records, windows, config)
    # Finish generating the entire plan before replacing any memory-mapped file.
    with TemporaryDirectory(dir=directory) as temp:
        stage = Path(temp)
        if rebuild_windows:
            np.save(stage / "windows.npy", windows)
        np.save(stage / "order.npy", order)
        plan = {
            "inputs": _index_inputs(directory, config),
            "settings": _order_settings(config),
            "windows_sha256": _digest((stage if rebuild_windows else directory) / "windows.npy"),
            "order_sha256": _digest(stage / "order.npy"),
        }
        (stage / "sampling.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
        if rebuild_windows:
            (stage / "windows.npy").replace(directory / "windows.npy")
        (stage / "order.npy").replace(directory / "order.npy")
        (stage / "sampling.json").replace(directory / "sampling.json")
    retained = sum(record["retained_rows"] for record in records)
    print(
        f"{len(records)} demonstrations, {retained} retained rows, "
        f"{len(windows)} windows, {order.size} draws"
    )


def rebuild_order(directory, config):
    """Reuse the prepared rows, media and text, even when the window stride changes."""
    records, plan = _read_index(directory, config)
    changed = plan["settings"]["sampling"]["anchor_stride"] != config["sampling"]["anchor_stride"]
    if not changed and plan["windows_sha256"] != _digest(directory / "windows.npy"):
        raise ValueError("The window index does not match sampling.json.")
    _write_order(directory, records, config, rebuild_windows=changed)


def prepare_clips(demonstrations, out, config):
    """Store contiguous row and phase arrays with a separate offset per episode."""
    records, rows, phase = [], [], []
    text_ids = {}
    phase_offset = 0
    for record, selected, signal in demonstrations:
        record["instructions"] = [
            text_ids.setdefault(text, len(text_ids)) for text in record["instructions"]
        ]
        record["phase_offset"] = phase_offset
        record["retained_rows"] = len(selected)
        records.append(record)
        rows.append(selected)
        phase.append(signal)
        phase_offset += len(signal)
    with (out / "episodes.jsonl").open("w") as f:
        for episode in records:
            print(json.dumps(episode, ensure_ascii=False), file=f)
    np.save(out / "rows.npy", np.concatenate(rows).astype(np.int32))
    np.save(out / "phase.npy", np.concatenate(phase))
    _write_order(out, records, config, rebuild_windows=True)
    return list(text_ids)


@lru_cache(maxsize=32)
def _seen_choices(seed, epoch, rank, step, batch_size):
    rng = np.random.default_rng([seed, epoch, rank, step])
    return rng.integers(100, size=batch_size)


class ClipDataset(torch.utils.data.Dataset):
    """Read five RGB frames and 16 control targets from a single episode."""

    def __init__(self, data_dir, config):
        self.directory = Path(data_dir)
        validate_sampling(config)
        self.records, plan = _read_index(self.directory, config)
        if plan["settings"] != _order_settings(config):
            raise ValueError("Sampling settings changed. Run prepare_data.py with --order-only.")
        self.order_sha256 = _digest(self.directory / "order.npy")
        windows_sha256 = _digest(self.directory / "windows.npy")
        if plan["order_sha256"] != self.order_sha256 or plan["windows_sha256"] != windows_sha256:
            raise ValueError("Prepared windows or order do not match sampling.json.")
        self.sampling_sha256 = _digest(self.directory / "sampling.json")
        self.order = np.load(self.directory / "order.npy", mmap_mode="r")
        self.windows = np.load(self.directory / "windows.npy")
        self.phase = np.load(self.directory / "phase.npy")
        self.rows = np.load(self.directory / "rows.npy")
        self.seed = config["seed"]
        self.block_clips = config["sampling"]["block_clips"]
        self.robotwin = config["task"] == "robotwin"
        if self.robotwin:
            from .robotwin import read_clip
        else:
            from .libero import read_clip
        self.read_clip = read_clip
        data = json.loads((self.directory / "instructions.json").read_text())
        if (data["task"], data["layer"]) != (config["task"], config["text_layer"]):
            raise ValueError("These instructions were prepared for a different task or text layer.")
        self.offsets = data["offsets"]
        self.context = load_file(self.directory / "text.safetensors")["context"]

    def __len__(self):
        return self.order.size

    def __getitem__(self, index):
        step, slot = divmod(index, self.order.shape[1])
        episode, start = self.windows[self.order[step, slot]]
        record = self.records[episode]
        rows = self.rows[start : start + 17]
        sample = self.read_clip(self.directory, record, rows)
        sample["phase"] = self.phase[record["phase_offset"] + rows[0]]
        prompt = 0
        if self.robotwin:
            epoch, within = divmod(step, len(self.windows) // self.order.shape[1])
            rank, local = divmod(slot, self.block_clips)
            prompt = _seen_choices(self.seed, epoch, rank, within, self.block_clips)[local]
        row = record["instructions"][prompt]
        lo, hi = self.offsets[row : row + 2]
        sample["context"] = torch.nn.functional.pad(self.context[lo:hi], (0, 0, 0, 128 - (hi - lo)))
        sample["text_mask"] = torch.arange(128) < hi - lo
        return sample
