"""Check time alignment, prepared files and sample order on small examples."""

import io
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from e2ewam.data import libero, robotwin
from e2ewam.data.clips import ClipDataset, prepare_clips, rebuild_order
from e2ewam.data.phase import motion_phase
from e2ewam.data.sampling import batch_sampler, rank_batches, sample_order
from scripts import prepare_data
from scripts.prepare_data import encode_instructions


def recipe(task):
    return yaml.safe_load((Path(__file__).parents[1] / "configs" / f"{task}.yaml").read_text())


def test_libero_commands_are_paired_with_the_same_row(tmp_path, monkeypatch):
    state = np.zeros((25, 8), dtype=np.float32)
    state[:, 0] = np.arange(25)
    state[:, 6] = 0.04
    command = np.zeros((25, 7), dtype=np.float32)
    command[:, 0] = 0.5
    command[:, 5] = 1
    command[:, 6] = 1
    table = libero.controls(state, command)
    np.save(tmp_path / "episode.npy", table)
    monkeypatch.setattr(libero, "_decode", lambda path, indices: indices)
    sample = libero.read_clip(
        tmp_path, {"controls": "episode.npy", "start": 2, "media": ["a", "b"]}, np.arange(8, 25)
    )
    np.testing.assert_array_equal(sample["images"][:, 0], [10, 14, 18, 22, 26])
    np.testing.assert_allclose(sample["state"], [8, 0, 0, 0, 0, 0, 1, 1])
    np.testing.assert_allclose(sample["goals"][:, 0], np.arange(8, 24) + 0.025)
    np.testing.assert_allclose(sample["goals"][0, 5:], [np.sin(0.25), np.cos(0.25), 0])


def test_only_interior_idle_runs_are_removed():
    joint = np.zeros((22, 14))
    joint[:, 1] = np.repeat([0, 1, 2, 3], [6, 6, 4, 6])
    options = recipe("robotwin")["preprocessing"]
    np.testing.assert_array_equal(robotwin.retained_rows(joint, **options), np.r_[0:6, 11:22])
    for change in ({"remove_idle": False}, {"min_idle_steps": 6}):
        np.testing.assert_array_equal(
            robotwin.retained_rows(joint, **(options | change)), np.arange(22)
        )
    joint[6:12, 2] = np.arange(6) * 0.002
    np.testing.assert_array_equal(robotwin.retained_rows(joint, **options), np.arange(22))
    options["idle_threshold"] = 0.003
    np.testing.assert_array_equal(robotwin.retained_rows(joint, **options), np.r_[0:6, 11:22])


def test_rlds_two_episodes_in_one_shard(tmp_path):
    from tfrecord.writer import TFRecordWriter

    for folder in ("media", "controls"):
        (tmp_path / folder).mkdir()
    path = tmp_path / "demo.tfrecord"
    writer = TFRecordWriter(str(path))
    for i in (0, 1):
        pixels = np.zeros((256, 256, 3), dtype=np.uint8)
        pixels[:, :128, i] = 255
        buf = io.BytesIO()
        Image.fromarray(pixels).save(buf, format="JPEG")
        writer.write(
            {
                "steps/language_instruction": ([b"move"] * 20, "byte"),
                "steps/observation/image": ([buf.getvalue()] * 20, "byte"),
                "steps/observation/wrist_image": ([buf.getvalue()] * 20, "byte"),
                "steps/observation/state": (np.zeros(20 * 8), "float"),
                "steps/action": (np.zeros(20 * 7), "float"),
            }
        )
    writer.close()
    first, second = libero._convert_shard(path, tmp_path, 0)
    assert first[0]["start"] == 0 and second[0]["start"] == 20
    example = libero.read_clip(tmp_path, second[0], np.arange(17))
    assert example["images"].shape == (5, 2, 128, 128, 3)
    assert example["images"][:, :, 10, 100, 1].min() > 240
    assert example["images"][:, :, 10, 20].max() < 10


def test_direction_change_peaks_on_the_turn():
    pose = np.zeros((61, 7))
    pose[:, 0] = np.abs(np.arange(-30, 31))
    pose[:, 6] = 1
    phase = motion_phase(pose, np.ones(61))
    assert phase.argmax() == 30
    np.testing.assert_allclose(phase[[27, 30, 33]], [np.exp(-0.5), 1, np.exp(-0.5)])


def test_goal_slots_and_full_passes():
    # Goal tasks contain 10 windows apiece, four other tasks contain 100 each.
    names = [*libero.GOAL_TASKS, "a", "b", "c", "d"]
    sizes = np.array([10] * 10 + [100] * 4)
    records = [{"task": name} for name in names]
    windows = np.array([(i, start) for i, n in enumerate(sizes) for start in range(n)])
    config = dict(recipe("libero"), steps=20)
    order = sample_order(records, windows, config)
    assert np.array_equal(order, sample_order(records, windows, config))
    labels = windows[order, 0]
    for step in labels:
        assert set(step[step < 10]) == set(range(10))
        for rank in step.reshape(8, 16):
            goal = rank[rank < 10]
            assert len(goal) == len(set(goal))
    assert (labels < 10).sum() == order.size * 100 // 500
    for i, n in enumerate(sizes):
        first = order[labels == i][:n]
        assert len(set(first)) == n


@pytest.mark.parametrize("covered", [["a", "b"], ["a", "b", "c", "d"]])
def test_custom_coverage_preserves_window_shares(covered):
    config = dict(recipe("robotwin"), steps=8, global_batch_size=8)
    config["sampling"].update(block_clips=2, coverage=covered)
    records = [{"task": name} for name in "abcd"]
    sizes = [8, 12, 20, 24]
    windows = np.column_stack((np.repeat(np.arange(4), sizes), np.arange(sum(sizes))))
    order = sample_order(records, windows, config)
    labels = windows[order, 0]
    for step in labels:
        assert set(covered) <= {records[i]["task"] for i in step}
    np.testing.assert_array_equal(np.sort(order.ravel()), np.arange(len(windows)))


def test_one_packet_can_fill_a_short_plan():
    config = dict(recipe("libero"), steps=1, global_batch_size=8)
    config["sampling"].update(coverage=None, block_clips=4, task_packet_clips=8)
    records = [{"task": name} for name in "abcd"]
    windows = np.column_stack((np.repeat(np.arange(4), 8), np.arange(32)))
    order = sample_order(records, windows, config)
    assert len(np.unique(windows[order, 0])) == 1
    assert len(np.unique(order)) == 8


@pytest.mark.parametrize(
    "key,value",
    [
        ("task_packet_clips", 1),
        ("segment_clips", 8),
        ("block_clips", 4),
        ("step_stripes", 1),
    ],
)
def test_sampling_options_change_order_deterministically(key, value):
    config = dict(recipe("robotwin"), steps=8, global_batch_size=16)
    records = [{"task": "a"}, {"task": "b"}]
    windows = np.column_stack((np.repeat([0, 1], 64), np.arange(128)))
    original = sample_order(records, windows, config)
    config["sampling"][key] = value
    changed = sample_order(records, windows, config)
    assert not np.array_equal(original, changed)
    np.testing.assert_array_equal(changed, sample_order(records, windows, config))
    np.testing.assert_array_equal(np.sort(changed.ravel()), np.arange(len(windows)))


@pytest.mark.parametrize(
    "options",
    [
        {"coverage": ["rare"]},
        {"coverage": ["missing"]},
        {"coverage": ["a", "a"]},
        {"coverage": []},
        {"coverage": "libero_goal"},
        {"task_packet_clips": 0},
        {"segment_clips": 0},
        {"block_clips": 3},
        {"step_stripes": 0},
    ],
)
def test_invalid_sampling_options(options):
    config = dict(recipe("robotwin"), steps=2, global_batch_size=8)
    config["sampling"].update(options)
    records = [{"task": "rare"}, {"task": "a"}]
    windows = np.column_stack((np.repeat([0, 1], [1, 15]), np.arange(16)))
    with pytest.raises(ValueError):
        sample_order(records, windows, config)


def test_resume_and_physical_rank_layout():
    config = recipe("robotwin")
    order = np.zeros((4, 256))
    groups = rank_batches(config, 1, 16, 16)
    rank = list(batch_sampler(order, groups))
    assert rank[0] == list(range(8, 16)) + list(range(136, 144))
    assert list(batch_sampler(order, groups, start_step=2)) == rank[2:]
    pieces = list(batch_sampler(order, rank_batches(config, 1, 16, 8)))
    assert pieces[0] + pieces[1] == rank[0]
    # The reference pairing belongs to RoboTwin, independent of global batch size.
    libero_config = dict(recipe("libero"), global_batch_size=256)
    np.testing.assert_array_equal(rank_batches(libero_config, 1, 16, 16)[0], np.arange(16, 32))
    config["global_batch_size"] = 24
    np.testing.assert_array_equal(rank_batches(config, 0, 1, 24)[0], np.r_[0:8, 16:24, 8:16])


def test_robotwin_preparation_and_loading(tmp_path):
    config = dict(recipe("robotwin"), global_batch_size=8, steps=2)
    config["sampling"]["block_clips"] = 4
    n = 97
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), "red").save(buf, format="JPEG")
    with h5py.File(tmp_path / "episode.hdf5", "w") as f:
        for camera in robotwin.CAMERAS:
            f[f"observation/{camera}/rgb"] = np.array([buf.getvalue()] * n)
        f["joint_action/vector"] = np.broadcast_to(np.arange(n)[:, None], (n, 14))
        for arm in ("left", "right"):
            f[f"endpose/{arm}_endpose"] = np.tile([0, 0, 0, 1, 0, 0, 0], (n, 1))
    instructions = [f"place {i}" for i in range(100)]
    record = {"task": "task", "path": "episode.hdf5", "instructions": instructions}
    rows = np.r_[0:8, 16:n]
    prompts = prepare_clips([(record, rows, np.arange(n, dtype=np.float32))], tmp_path, config)

    def encode(text):
        ids = [instructions.index(t) for t in text]
        return torch.tensor(ids)[:, None, None].expand(-1, 128, 8), torch.arange(128)[None].expand(
            len(ids), -1
        ) < 3

    encode_instructions(encode, prompts, tmp_path, config, {"model": "synthetic"})
    dataset = ClipDataset(tmp_path, config)
    assert dataset.windows[:, 1].tolist() == list(range(0, len(rows) - 16, 8))
    for i in range(len(dataset)):
        item = dataset[i]
        start = dataset.windows[dataset.order.flat[i], 1]
        assert item["phase"] == item["state"][0] == rows[start]
        assert item["images"].shape == (5, 3, 16, 16, 3)
        assert item["images"][0, 0, 0, 0, 2] > 250
        np.testing.assert_allclose(item["goals"][:, 0], rows[start + 1 : start + 17])
        np.testing.assert_array_equal(item["eef"][0, 0, 3:], [0, 0, 0, 1])
        epoch, rank = divmod(i // 4, 2)
        prompt = np.random.default_rng([config["seed"], epoch, rank, 0]).integers(100, size=4)[
            i % 4
        ]
        assert item["context"].float().sum() == 24 * prompt
        assert item["text_mask"].sum() == 3


def test_order_only_reuses_prepared_rows_and_text(tmp_path, monkeypatch):
    config = dict(recipe("robotwin"), global_batch_size=8, steps=4)
    episodes = [
        ({"task": task, "instructions": [task] * 100}, np.arange(n), np.zeros(n))
        for task, n in [("a", 80), ("b", 57)]
    ]
    prompts = prepare_clips(episodes, tmp_path, config)

    def encode(texts):
        return torch.ones(len(texts), 1, 2), torch.ones(len(texts), 1, dtype=torch.bool)

    encode_instructions(encode, prompts, tmp_path, config, {})
    cached = ["episodes.jsonl", "rows.npy", "phase.npy", "instructions.json", "text.safetensors"]
    original = {name: (tmp_path / name).read_bytes() for name in cached}
    before = ClipDataset(tmp_path, config)
    rebuild_order(tmp_path, yaml.safe_load(yaml.safe_dump(config)))
    assert ClipDataset(tmp_path, config).sampling_sha256 == before.sampling_sha256
    config["sampling"].update(coverage=["b"], block_clips=4)
    with pytest.raises(ValueError, match="--order-only"):
        ClipDataset(tmp_path, config)

    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(
        sys,
        "argv",
        ["prepare_data.py", "--config", str(path), "--out", str(tmp_path), "--order-only"],
    )
    prepare_data.main()
    after = ClipDataset(tmp_path, config)
    assert after.order.shape == before.order.shape
    assert after.order_sha256 != before.order_sha256
    np.testing.assert_array_equal(after.windows, before.windows)
    assert (after.windows[after.order, 0] == 1).any(axis=1).all()

    config["sampling"]["anchor_stride"] = 4
    rebuild_order(tmp_path, config)
    changed = ClipDataset(tmp_path, config)
    np.testing.assert_array_equal(changed.windows[:, 1], np.r_[0:64:4, 80:121:4])
    assert all((tmp_path / name).read_bytes() == data for name, data in original.items())
    config["preprocessing"]["remove_idle"] = False
    with pytest.raises(ValueError, match="preparation"):
        rebuild_order(tmp_path, config)
    with pytest.raises(ValueError, match="preparation"):
        ClipDataset(tmp_path, config)


def test_failed_reorder_keeps_previous_plan_and_detects_tampering(tmp_path):
    config = dict(recipe("libero"), global_batch_size=16, steps=3)
    config["sampling"]["coverage"] = None
    record = {"task": "a", "instructions": ["a"]}
    prepare_clips([(record, np.arange(160), np.zeros(160))], tmp_path, config)
    filenames = ("sampling.json", "windows.npy", "order.npy")
    previous = {name: (tmp_path / name).read_bytes() for name in filenames}
    with pytest.raises(ValueError, match="seed"):
        rebuild_order(tmp_path, dict(config, seed=-1))
    config["sampling"].update(coverage=["absent"], anchor_stride=4)
    with pytest.raises(ValueError, match="absent"):
        rebuild_order(tmp_path, config)
    assert all((tmp_path / name).read_bytes() == data for name, data in previous.items())
    config["sampling"].update(coverage=None, anchor_stride=8)
    np.save(tmp_path / "order.npy", np.zeros((3, 16), dtype=np.int32))
    with pytest.raises(ValueError, match="sampling.json"):
        ClipDataset(tmp_path, config)
