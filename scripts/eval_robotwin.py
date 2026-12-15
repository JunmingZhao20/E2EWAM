"""Evaluate on all RoboTwin 2.0 tasks with the official single-policy runner."""

from __future__ import annotations

import importlib.util
import os
import shlex
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from episodes import (
    dispatch,
    evaluation_parser,
    missing_instruction,
    record,
    start_run,
    task_shard,
)
from policy_worker import PolicyWorker


def bind_renderer():
    import sapien
    import warp

    warp.config.kernel_cache_dir = os.environ["WARP_CACHE_PATH"]

    # The default Vulkan renderer can select a GPU outside CUDA_VISIBLE_DEVICES.
    default_config = sapien.SceneConfig()

    def create_scene(self, config=default_config):
        sapien.physx.set_scene_config(config)
        return sapien.Scene([sapien.physx.PhysxCpuSystem(), sapien.render.RenderSystem("cuda:0")])

    sapien.Engine.create_scene = create_scene


def load_runner(root):
    bind_renderer()
    # The final exec in the pinned upstream launcher selects the single-policy runner.
    launcher = root / "scripts/eval_policy.sh"
    entry = Path(shlex.split(launcher.read_text().strip().splitlines()[-1])[2]).name
    spec = importlib.util.spec_from_file_location("robotwin_eval", launcher.with_name(entry))
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner


def task_trials(mode, name):
    return [{"uid": f"{mode}/{name}/{i}", "task": name, "trial": i} for i in range(100)]


class PolicyClient:
    # Select the upstream case notifications. Policy inference stays on local pipes.
    _robotwin_protocol = "ws"

    def __init__(self, policy, env, trials, stream):
        self.policy = policy
        self.env = env
        self.trials = trials
        self.stream = stream

    def call(self, func_name, obs=None):
        if func_name == "prepare_case":
            self.case = obs
        elif func_name == "reset":
            # Upstream catches prepare_case exceptions. Reset runs before the rollout.
            row = self.trials[self.env.test_num]
            self.instruction = self.case["instruction"]
            if missing_instruction(self.instruction, row["task"]):
                seed = self.case["seed"]
                error = f"Missing task instruction for {row['uid']} at seed {seed}"
                record(self.stream, row, seed=seed, instruction=self.instruction, steps=0, error=error)
                raise ValueError(error)
            self.policy.reset()
        elif func_name == "update_obs":
            self.obs = obs
        elif func_name == "get_action":
            cameras = ("cam_head", "cam_left_wrist", "cam_right_wrist")
            images = np.stack([self.obs["vision"][key]["color"] for key in cameras])
            state = self.obs["state"]
            joints = np.concatenate(
                [
                    state[key]
                    for key in (
                        "left_arm_joint_state",
                        "left_ee_joint_state",
                        "right_arm_joint_state",
                        "right_ee_joint_state",
                    )
                ]
            )
            return self.policy.predict(images, joints.tolist(), self.instruction)
        elif func_name == "trial_end":
            row = self.trials[self.env.test_num]
            steps = int(self.env.take_action_cnt)
            if not obs["success"] and steps < self.env.step_lim:
                record(
                    self.stream,
                    row,
                    seed=obs["seed"],
                    instruction=self.instruction,
                    steps=steps,
                    error="Rollout interrupted before the task limit",
                )
            else:
                record(
                    self.stream,
                    row,
                    seed=obs["seed"],
                    instruction=self.instruction,
                    steps=steps,
                    success=obs["success"],
                )


def evaluate(args):
    # Sibling simulator processes must not write to the same kernel cache.
    with TemporaryDirectory(prefix="e2ewam-warp-") as cache:
        os.environ["WARP_CACHE_PATH"] = cache
        run_tasks(args)


def run_tasks(args):
    import yaml

    root = args.root.resolve()
    limits = yaml.safe_load((root / "env_cfg/task_config/_eval_step_limit.yml").read_text())
    tasks = {name: task_trials(args.mode, name) for name in limits}
    plan = [row for trials in tasks.values() for row in trials]
    with (
        closing(PolicyWorker(args, "robotwin")) as policy,
        start_run(
            args, "robotwin", args.mode, plan, policy, seed=0, limits=limits, frequency=15
        ) as stream,
    ):
        os.chdir(root)
        runner = load_runner(root)
        for name, trials in task_shard(tasks.items(), args):
            options = {
                "task_name": name,
                "task_config": f"demo_{args.mode}",
                "policy_name": "E2EWAM",
                "frequency": 15,
                "action_type": "joint",
                "expert_check": True,
            }
            config, _ = runner.load_task_args(options)
            config["eval_video_log"] = False
            split = runner.resolve_eval_instruction(options, config)
            env = runner.class_decorator(name)
            client = PolicyClient(policy, env, trials, stream)
            runner.eval_remote_policy(
                name,
                env,
                config,
                client,
                st_seed=100000,
                usr_args=options,
                test_num=len(trials),
                instruction_type=split,
            )


if __name__ == "__main__":
    parser = evaluation_parser(__doc__)
    parser.add_argument("--mode", choices=("clean", "randomized"), required=True)
    dispatch(parser.parse_args(), evaluate, 50)
