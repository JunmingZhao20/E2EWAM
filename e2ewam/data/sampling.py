"""Create one reproducible order of windows, independent of loader prefetch."""

from hashlib import sha256

import numpy as np


def _rng(seed, *labels):
    stream = "|".join(str(part) for part in (1, seed, *labels))
    return np.random.default_rng(int.from_bytes(sha256(stream.encode()).digest()[:8], "little"))


def validate_sampling(config):
    """Check the logical layout before reading any demonstrations."""
    options = config["sampling"]
    if type(config["seed"]) is not int or not 0 <= config["seed"] < 2**64:
        raise ValueError("seed must be a nonnegative 64-bit integer.")
    for key in ("steps", "global_batch_size"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer.")
    for key in (
        "anchor_stride",
        "segment_clips",
        "task_packet_clips",
        "block_clips",
        "step_stripes",
    ):
        if type(options[key]) is not int or options[key] < 1:
            raise ValueError(f"sampling.{key} must be a positive integer.")
    if config["global_batch_size"] % options["block_clips"]:
        raise ValueError("block_clips must divide global_batch_size.")
    coverage = options["coverage"]
    if coverage == "libero_goal" and config["task"] == "libero":
        return
    if coverage is not None and not (
        isinstance(coverage, list)
        and coverage
        and all(isinstance(name, str) and name for name in coverage)
        and len(set(coverage)) == len(coverage)
    ):
        raise ValueError(
            "Use null, a nonempty list of distinct task names, or libero_goal for LIBERO."
        )


def _packets(counts, tasks, size, packet_size, seed, name):
    """Shuffle same-task packets, visiting every window once per complete pass."""
    widths = counts[tasks]
    packets = (widths + packet_size - 1) // packet_size
    task = np.repeat(tasks, packets)
    lengths = np.full(len(task), packet_size)
    lengths[packets.cumsum() - 1] = (widths - 1) % packet_size + 1
    passes = []
    for cycle in range((size + widths.sum() - 1) // widths.sum()):
        order = _rng(seed, "task-packets", name, cycle).permutation(len(task))
        passes.append(np.repeat(task[order], lengths[order]))
    return np.concatenate(passes)[:size]


def _task_labels(counts, names, config):
    """Reserve covered tasks by cumulative deficit, then fill the rest with packets."""
    steps, width, seed = config["steps"], config["global_batch_size"], config["seed"]
    options = config["sampling"]
    packet_size = options["task_packet_clips"]
    coverage = options["coverage"]
    tasks = np.arange(len(names))
    if coverage is None:
        return _packets(counts, tasks, steps * width, packet_size, seed, config["task"])

    if coverage == "libero_goal":
        from .libero import GOAL_TASKS

        coverage = GOAL_TASKS
    missing = set(coverage).difference(names)
    if missing:
        raise ValueError(f"Coverage tasks without valid windows: {sorted(missing)}")
    covered = np.array([names.index(name) for name in coverage])
    local_size = options["block_clips"]
    world = width // local_size
    labels = np.full((steps, world, local_size), -1, dtype=np.int32)
    total = counts.sum()
    target = counts[covered] * width
    minimum = target // total
    if np.any(minimum < 1):
        rare = [names[i] for i in covered[minimum < 1]]
        raise ValueError(
            f"Increase global_batch_size to cover these tasks at their original shares: {rare}"
        )
    assigned = np.zeros(len(covered), dtype=int)
    # Preserve the reference random streams, including when Goal is listed explicitly.
    placement = (
        "libero-goal-placement-v1" if config["task"] == "libero" else "coverage-placement-v1"
    )
    rng = _rng(seed, placement)
    for step, batch in enumerate(labels, 1):
        extra = step * target.sum() // total - assigned.sum() - minimum.sum()
        debt = step * target - total * (assigned + minimum)
        quota = minimum.copy()
        quota[np.argsort(-debt, kind="stable")[:extra]] += 1
        assigned += quota
        ranks = rng.permutation(world)
        order = rng.permutation(len(covered))
        slots = np.repeat(covered[order], quota[order])
        k = np.arange(len(slots))
        batch[ranks[k % world], k // world] = slots
    free = labels < 0
    if free.any():
        other = np.setdiff1d(tasks, covered)
        stream = "libero-nongoal-v1" if config["task"] == "libero" else config["task"]
        labels[free] = _packets(counts, other, free.sum(), packet_size, seed, stream)
    return labels.ravel()


def sample_order(records, windows, config):
    """Map task slots to contiguous episode segments.

    Within each complete pass through a task, allocate windows in logical
    rank and worker order. Physical workers need only read the final array.
    """
    validate_sampling(config)
    steps, width, seed = config["steps"], config["global_batch_size"], config["seed"]
    if len(windows) < width:
        raise ValueError("At least one global batch of valid windows is required.")
    options = config["sampling"]
    segment = options["segment_clips"]
    pools = {}
    bounds = np.searchsorted(windows[:, 0], np.arange(len(records) + 1))
    for record, lo, hi in zip(records, bounds[:-1], bounds[1:]):
        if hi > lo:
            segments = pools.setdefault(record["task"], [])
            for first in range(lo, hi, segment):
                segments.append(np.arange(first, min(first + segment, hi), dtype=np.int32))

    counts = np.array([sum(map(len, pool)) for pool in pools.values()])
    labels = _task_labels(counts, list(pools), config)
    local_size = options["block_clips"]
    workers = options["step_stripes"]
    epoch_steps = len(windows) // width
    positions = np.argsort(labels, kind="stable")
    boundaries = np.cumsum(np.bincount(labels, minlength=len(pools)))
    result = np.empty(len(positions), dtype=np.int32)
    for task, (pool, slots) in enumerate(zip(pools.values(), np.split(positions, boundaries[:-1]))):
        count = counts[task]
        for cycle, start in enumerate(range(0, len(slots), count)):
            take = slots[start : start + count]
            rank = take % width // local_size
            stripe = (take // width % epoch_steps) % workers
            target = take[np.argsort(workers * rank + stripe, kind="stable")]
            ids = _rng(seed, "episode-segments", task, cycle).permutation(len(pool))
            result[target] = np.concatenate([pool[i] for i in ids])[: len(target)]
    return result.reshape(steps, width)


def rank_batches(config, rank, world_size, micro_batch_size):
    """Split one global update into equally many backward calls on all ranks."""
    if micro_batch_size < 1:
        raise ValueError("Microbatch size must be positive.")
    width = config["global_batch_size"]
    slots = np.arange(width)
    if config["task"] == "robotwin":
        # Pair logical ranks from opposite halves before splitting across devices.
        blocks = slots.reshape(-1, config["sampling"]["block_clips"])
        paired = np.empty_like(blocks)
        paired[::2], paired[1::2] = np.array_split(blocks, 2)
        slots = paired.ravel()
    per_round = world_size * micro_batch_size
    rounds = (width + per_round - 1) // per_round
    local = np.array_split(slots, world_size)[rank]
    return np.array_split(local, rounds)


def batch_sampler(order, groups, start_step=0):
    """Keep the original absolute draw positions even for uneven device counts."""
    steps, width = order.shape
    for step in range(start_step, steps):
        for group in groups:
            yield (step * width + group).tolist()
