"""Run the same LIBERO policy on Original or Plus."""

from __future__ import annotations

import json
import os
import random
import sys
from contextlib import closing
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from episodes import dispatch, evaluation_parser, record, start_run, task_shard
from policy_worker import PolicyWorker

LIMITS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
PLUS_COUNTS = {"libero_spatial": 2402, "libero_object": 2518, "libero_goal": 2591, "libero_10": 2519}


def load_simulator(root, config_dir):
    import yaml

    # Both distributions use the same Python package and default user directory.
    base = root / "libero" / "libero"
    paths = {
        "benchmark_root": base,
        "assets": base / "assets",
        "datasets": root / "datasets",
        "bddl_files": base / "bddl_files",
        "init_states": base / "init_files",
    }
    (config_dir / "config.yaml").write_text(yaml.safe_dump({k: str(v) for k, v in paths.items()}))
    os.environ["LIBERO_CONFIG_PATH"] = str(config_dir)
    sys.path.insert(0, str(root))
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv

    if Path(benchmark.__file__).resolve().parent != base / "benchmark":
        raise ImportError(f"Expected LIBERO from {root}, loaded {benchmark.__file__}")
    return {suite: benchmark.get_benchmark(suite)() for suite in LIMITS}, OffScreenRenderEnv


def trials(mode, suites, root, demos):
    if mode == "plus":
        catalog = root / "libero/libero/benchmark/task_classification.json"
        classes = json.loads(catalog.read_text())
    else:
        import h5py

    for suite, tasks in suites.items():
        if mode == "original":
            names = {name: i for i, name in enumerate(tasks.get_task_names())}
            files = sorted((demos / suite).glob("*_demo.hdf5"))
            if len(files) != 10:
                raise ValueError(f"Expected 10 demonstrations in {demos / suite}")
            for file in files:
                name = file.name[: -len("_demo.hdf5")]
                with h5py.File(file) as handle:
                    info = json.loads(handle["data"].attrs["problem_info"])
                for trial in range(50):
                    yield {
                        "uid": f"original/{suite}/{name}/{trial}",
                        "suite": suite,
                        "task": name,
                        "index": names[name],
                        "trial": trial,
                        "instruction": info["language_instruction"],
                    }
        else:
            if len(classes[suite]) != PLUS_COUNTS[suite]:
                raise ValueError(f"Unexpected number of Plus tasks in {suite}")
            for i, item in enumerate(classes[suite]):
                task = tasks.get_task(i)
                if item["name"] != task.name:
                    raise ValueError(f"Task order differs from classification in {suite} at {i}")
                yield {
                    "uid": f"plus/{suite}/{task.name}/0",
                    "suite": suite,
                    "task": task.name,
                    "index": i,
                    "trial": 0,
                    "instruction": task.language,
                    "category": item["category"],
                    "difficulty": item["difficulty_level"],
                }


def load_initial_states(tasks, index):
    """Allow just the NumPy array types used by the official simulator states."""
    import torch
    from numpy.core.multiarray import _reconstruct

    if os.getenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "").lower() in {"1", "y", "yes", "true"}:
        raise RuntimeError("Unset TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD before running LIBERO.")
    if not hasattr(torch.serialization, "safe_globals"):
        # Older simulator environments predate the restricted loader API.
        return tasks.get_task_init_states(index)

    # The state files name NumPy 1.x's reconstruction function, even on NumPy 2.
    name = "numpy.core.multiarray._reconstruct"
    reconstruct = (
        _reconstruct if _reconstruct.__module__ == "numpy.core.multiarray" else (_reconstruct, name)
    )
    required = {reconstruct, np.ndarray, np.dtype, type(np.dtype("float64"))}
    additions = required.difference(torch.serialization.get_safe_globals())
    with torch.serialization.safe_globals(list(additions)):
        return tasks.get_task_init_states(index)


def state(obs):
    return {
        key: obs[key].tolist() for key in ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")
    }


def rollout(env, initial, policy, instruction, limit):
    env.seed(0)
    env.reset()
    env.set_init_state(initial)
    policy.reset()
    for _ in range(10):
        obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32))

    steps = 0
    while steps < limit:
        # The policy converts raw bottom-up frames to training orientation.
        images = np.stack([obs[key] for key in ("agentview_image", "robot0_eye_in_hand_image")])
        goals = policy.predict(images, state(obs), instruction)
        for goal in goals[: limit - steps]:
            # OSC commands are relative to the latest observation, including within a chunk.
            obs, _, done, _ = env.step(policy.osc(goal, state(obs)))
            steps += 1
            if done:
                return True, steps
    return False, steps


def evaluate(args):
    with TemporaryDirectory() as cfg:
        evaluate_suite(args, Path(cfg))


def evaluate_suite(args, cfg):
    random.seed(7)
    np.random.seed(7)
    suites, make_env = load_simulator(args.root.resolve(), cfg)
    plan = list(trials(args.suite, suites, args.root, args.demos))

    def key(row):
        return row["suite"], row["index"]

    groups = {k: list(group) for k, group in groupby(plan, key=key)}
    with closing(PolicyWorker(args, "libero")) as policy, start_run(
        args, "libero", args.suite, plan, policy, seed=7, env_seed=0, settle=10, limits=LIMITS
    ) as stream:
        for suite, idx in task_shard(groups, args):
            group = groups[suite, idx]
            tasks = suites[suite]
            initial = load_initial_states(tasks, idx)
            with closing(
                make_env(
                    bddl_file_name=tasks.get_task_bddl_file_path(idx),
                    camera_heights=128,
                    camera_widths=128,
                )
            ) as env:
                for row in group:
                    success, steps = rollout(
                        env, initial[row["trial"]], policy, row["instruction"], LIMITS[suite]
                    )
                    record(stream, row, success=success, steps=steps)


def main():
    parser = evaluation_parser(__doc__)
    parser.add_argument("--suite", choices=("original", "plus"), required=True)
    parser.add_argument("--demos", type=Path, help="Original HDF5 demonstrations by suite")
    args = parser.parse_args()
    if args.suite == "original" and args.demos is None:
        parser.error("Original requires --demos for language instructions")
    dispatch(args, evaluate, 40 if args.suite == "original" else sum(PLUS_COUNTS.values()))


if __name__ == "__main__":
    main()
