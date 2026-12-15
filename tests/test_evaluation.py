"""Exercise benchmark interfaces with synthetic observations and no simulator."""

import json
import os
import sys
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from episodes import dispatch, record, select_devices, start_run, task_shard
from eval_libero import rollout
from eval_robotwin import PolicyClient, bind_renderer, task_trials
from policy_worker import PolicyWorker
from summarize import summarize, summarize_run


def test_libero_uses_current_pose_for_every_command():
    actions, requests = [], []
    instruction = "pick up the bowl table 17"

    def step(action):
        actions.append(action)
        image = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
        obs = {
            "agentview_image": image,
            "robot0_eye_in_hand_image": image + 20,
            "robot0_eef_pos": np.full(3, len(actions)),
            "robot0_eef_quat": np.zeros(4),
            "robot0_gripper_qpos": np.zeros(2),
        }
        return obs, 0, len(actions) == 13, {}

    events = []
    env = SimpleNamespace(
        seed=events.append, reset=lambda: events.append("env"), set_init_state=events.append, step=step
    )
    policy = SimpleNamespace(
        reset=lambda: events.append("policy"),
        predict=lambda *args: requests.append(args) or np.zeros((16, 8)),
        osc=lambda goal, state: state["robot0_eef_pos"][0],
    )
    assert rollout(env, "initial", policy, instruction, 7) == (True, 3)
    assert events == [0, "env", "initial", "policy"]
    np.testing.assert_array_equal(actions[:10], [[0, 0, 0, 0, 0, 0, -1]] * 10)
    assert actions[10:] == [10, 11, 12]
    images, _, text = requests[0]
    assert text == instruction
    assert images[:, 0, 0, 0].tolist() == [0, 20]
    actions.clear()
    assert rollout(env, "initial", policy, instruction, 2) == (False, 2)


def test_policy_seed_is_per_episode():
    worker = PolicyWorker.__new__(PolicyWorker)
    worker.info = {"seed": 3072}
    calls = []
    worker._request = lambda op, *args, **kw: calls.append((op, kw.get("seed"))) or []
    for n in [2, 1]:
        worker.reset()
        for _ in range(n):
            worker.predict(None, [], "move")
    assert calls == [
        ("reset", None),
        ("predict", 3072),
        ("predict", 3073),
        ("reset", None),
        ("predict", 3072),
    ]


def test_robotwin_callbacks_use_latest_observation_and_report_interruptions():
    stream = StringIO()
    calls = []
    policy = SimpleNamespace(
        reset=lambda: calls.append("reset"),
        predict=lambda *args: calls.append(args) or np.ones((16, 14)),
    )
    env = SimpleNamespace(test_num=0, take_action_cnt=3, step_lim=9)
    trials = task_trials("clean", "test")
    client = PolicyClient(policy, env, trials, stream)
    client.call("prepare_case", {"instruction": "turn"})
    client.call("reset")
    state = {
        "left_arm_joint_state": np.arange(6),
        "left_ee_joint_state": [6],
        "right_arm_joint_state": np.arange(7, 13),
        "right_ee_joint_state": [13],
    }
    for value in [2, 5]:
        vision = {
            key: {"color": np.full((2, 2, 3), value + i, dtype=np.uint8)}
            for i, key in enumerate(("cam_head", "cam_left_wrist", "cam_right_wrist"))
        }
        client.call("update_obs", {"vision": vision, "state": state})
    assert client.call("get_action").shape == (16, 14)
    assert calls[0] == "reset"
    images, joints, text = calls[1]
    assert images[:, 0, 0, 0].tolist() == [5, 6, 7]
    assert joints == list(range(14)) and text == "turn"
    client.call("trial_end", {"success": True, "seed": 100001})
    env.test_num = 1
    client.call("trial_end", {"success": False, "seed": 100003})
    rows = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert rows[0]["uid"] == trials[0]["uid"] and rows[0]["success"]
    assert rows[0]["seed"] == 100001 and rows[0]["steps"] == 3
    assert "error" in rows[1] and "success" not in rows[1]


def test_summary_weights_each_trial_equally():
    plan = [
        {"uid": str(i), "category": "view" if i else "noise", "suite": "goal", "task": f"task{i}"}
        for i in range(4)
    ]
    summary = summarize(plan, [dict(row, success=i > 0) for i, row in enumerate(plan)])
    assert summary["complete"]
    assert summary["overall"]["percent"] == 75
    assert summary["groups"]["suite"]["goal"]["percent"] == 75
    assert summary["groups"]["category"]["view"]["percent"] == 100
    assert summary["groups"]["task"]["task0"]["successes"] == 0


def test_summary_rejects_incomplete_coverage():
    plan = [{"uid": uid} for uid in "abc"]
    rows = [{"uid": uid, "success": False} for uid in "aad"] + [{"uid": "b", "error": "failed"}]
    result = summarize(plan, rows)
    assert result["missing"] == ["c"]
    assert result["unexpected"] == ["d"]
    assert result["duplicates"] == ["a"]
    assert result["errors"] == [rows[-1]]
    assert result["overall"]["percent"] is None and not result["complete"]
    with pytest.raises(ValueError):
        summarize(plan + plan, [])


def test_run_preserves_execution_error(tmp_path, monkeypatch):
    monkeypatch.setattr("episodes.revision", lambda root: "ref")
    monkeypatch.setattr("episodes.sha256", lambda path: "digest")
    args = SimpleNamespace(root=tmp_path, policy=tmp_path, out=tmp_path, rank=0, devices=["0"])
    plan = task_trials("clean", "example")[:2]
    with (
        pytest.raises(RuntimeError, match="render"),
        start_run(args, "robotwin", "clean", plan, SimpleNamespace(info={})) as stream,
    ):
        record(stream, plan[0], instruction="move the block", steps=15, success=False)
        raise RuntimeError("render")
    summary = summarize_run(tmp_path)
    assert summary["overall"]["completed"] == 1
    assert summary["errors"] == [{"error": "RuntimeError: render"}]
    assert summary["missing"] == [plan[1]["uid"]]


@pytest.mark.parametrize("instruction", ["lift_pot", "  lift_pot ", "", "   ", None])
def test_robotwin_rejects_missing_instruction_before_inference(instruction):
    stream = StringIO()
    trials = task_trials("randomized", "lift_pot")
    client = PolicyClient(None, SimpleNamespace(test_num=2), trials, stream)
    client.call("prepare_case", {"instruction": instruction, "seed": 100004})
    with pytest.raises(ValueError, match="randomized/lift_pot/2 at seed 100004"):
        client.call("reset")
    row = json.loads(stream.getvalue())
    assert row["uid"] == trials[2]["uid"] and row["seed"] == 100004
    assert row["instruction"] == instruction and row["steps"] == 0
    assert "error" in row and "success" not in row


def test_robotwin_renderer_uses_the_process_visible_gpu(monkeypatch):
    settings = []
    engine = type("Engine", (), {})
    fake = SimpleNamespace(
        Engine=engine,
        SceneConfig=object,
        Scene=tuple,
        physx=SimpleNamespace(set_scene_config=settings.append, PhysxCpuSystem=lambda: "cpu"),
        render=SimpleNamespace(RenderSystem=lambda device: device),
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7")
    monkeypatch.setitem(sys.modules, "sapien", fake)
    monkeypatch.setenv("WARP_CACHE_PATH", "worker-cache")
    monkeypatch.setitem(sys.modules, "warp", SimpleNamespace(config=SimpleNamespace()))
    bind_renderer()
    assert engine().create_scene("task config") == ("cpu", "cuda:0")
    assert settings == ["task config"]
    assert sys.modules["warp"].config.kernel_cache_dir == "worker-cache"


def test_libero_numpy_initial_states(tmp_path):
    import pickle
    from types import SimpleNamespace

    import numpy as np
    import pytest
    import torch
    from eval_libero import load_initial_states

    path = tmp_path / "task.pruned_init"
    states = np.arange(200, dtype=np.float64).reshape(50, 4)
    torch.save(states, path)
    tasks = SimpleNamespace(get_task_init_states=lambda index: torch.load(path))
    previous = set(torch.serialization.get_safe_globals())
    np.testing.assert_array_equal(load_initial_states(tasks, 0), states)
    assert set(torch.serialization.get_safe_globals()) == previous

    torch.save(SimpleNamespace(), path)
    with pytest.raises(pickle.UnpicklingError):
        load_initial_states(tasks, 0)
    assert set(torch.serialization.get_safe_globals()) == previous


def test_libero_rejects_unrestricted_loading(monkeypatch):
    import pytest
    from eval_libero import load_initial_states

    monkeypatch.setenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    with pytest.raises(RuntimeError, match="TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"):
        load_initial_states(None, 0)


def test_reject_legacy_fallback(tmp_path):
    row = task_trials("clean", "stack_bowls")[0]
    (tmp_path / "run.json").write_text(
        json.dumps({"benchmark": "robotwin", "mode": "clean", "expected": 1})
    )
    (tmp_path / "expected.jsonl").write_text(json.dumps(row))
    (tmp_path / "episodes.jsonl").write_text(
        json.dumps({**row, "instruction": "stack_bowls", "success": True})
    )
    summary = summarize_run(tmp_path)
    assert summary["overall"]["percent"] is None
    assert summary["errors"][0]["uid"] == row["uid"]


def test_visible_devices(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert select_devices("2,5,7") == ["2", "5", "7"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,7,0")
    assert select_devices("1,0") == ["7", "3"]
    for bad in ["0,0", "-1", "0,3"]:
        with pytest.raises(ValueError):
            select_devices(bad)


def _fake_evaluation(args):
    from unittest.mock import patch

    rows = [{"task": str(i), "uid": str(i)} for i in range(11)]
    with (
        patch("episodes.revision", return_value="fixture"),
        start_run(args, "libero", "original", rows, SimpleNamespace(info={})) as stream,
    ):
        for row in task_shard(rows, args):
            record(stream, row, device=os.environ["CUDA_VISIBLE_DEVICES"], success=True)
        if args.rank == 0 and args.out.name == "interrupted":
            raise RuntimeError("synthetic worker failure")


def test_evaluation_shards_merge_once(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,8,2,6")
    for filename in [
        "model.safetensors",
        "config.json",
        "preprocessor_config.json",
        "action_stats.json",
        "state_stats.json",
        "inference_config.json",
    ]:
        (tmp_path / filename).write_bytes(b"{}")
    args = SimpleNamespace(root=tmp_path, policy=tmp_path, out=tmp_path / "eval", gpus="1,2,3")
    dispatch(args, _fake_evaluation, 11)
    records = [json.loads(line) for line in (args.out / "episodes.jsonl").read_text().splitlines()]
    assert sorted(int(r["uid"]) for r in records) == list(range(11))
    assert all(r["device"] == ["8", "2", "6"][int(r["uid"]) % 3] for r in records)
    assert summarize_run(args.out)["complete"]


def test_worker_error_invalidates_partial_results(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,2")
    for filename in [
        "model.safetensors",
        "config.json",
        "preprocessor_config.json",
        "action_stats.json",
        "state_stats.json",
        "inference_config.json",
    ]:
        (tmp_path / filename).write_bytes(b"{}")
    args = SimpleNamespace(root=tmp_path, policy=tmp_path, out=tmp_path / "interrupted", gpus="0,1")
    with pytest.raises(RuntimeError, match="exited with code"):
        dispatch(args, _fake_evaluation, 11)
    summary = summarize_run(args.out)
    assert not summary["complete"] and summary["overall"]["percent"] is None
    assert "synthetic worker failure" in summary["errors"][0]["error"]
