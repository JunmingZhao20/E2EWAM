"""Exercise initialization, mixed precision, continuation and policy export."""

import json
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import save_file
from test_model import examples, recipe, small_config
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Replicate, Shard

from e2ewam import E2EWAM, checkpoint
from e2ewam.data.sampling import rank_batches
from e2ewam.processing import Processor
from scripts import finetune
from scripts.finetune import optimizer_for, schedule, training_inputs

ROOT = Path(__file__).parents[1]


def test_learning_rate():
    config = recipe("libero")
    assert schedule(0, config) == 0
    assert schedule(1500, config) == schedule(24000, config) == 1
    assert schedule(30000, config) * config["learning_rate"] == pytest.approx(1e-6)


@pytest.mark.parametrize("task", ["libero", "robotwin"])
def test_training_window(task):
    config = recipe(task)
    assert finetune.training_window(config, 0, 500, [250, 300]) == (500, {250, 300, 500})
    assert finetune.training_window(config, 250, 300, []) == (300, {300})
    assert config["steps"] == 30000
    assert schedule(24000, config) == 1
    interval = config["save_every"]
    assert finetune.training_window(config, 0, None, []) == (
        30000, set(range(interval, 30001, interval))
    )
    assert finetune.training_window(config, interval, interval * 2 + 1, [interval * 2]) == (
        interval * 2 + 1, {interval * 2, interval * 2 + 1}
    )


@pytest.mark.parametrize(
    "start,stop,save_at",
    [(0, 0, []), (0, 30001, []), (250, 250, []), (250, 300, [250]), (0, 500, [501])],
)
def test_invalid_training_window(start, stop, save_at):
    with pytest.raises(ValueError, match="--stop-after|--save-at"):
        finetune.training_window(recipe("libero"), start, stop, save_at)


@pytest.mark.parametrize("task,dim", [("robotwin", 14), ("libero", 10)])
def test_initialization_and_export(tmp_path, task, dim):
    config = dict(small_config(), variant="pretrain")
    (tmp_path / "config.json").write_text(json.dumps(config))
    original = E2EWAM(config)
    save_file(original.state_dict(), tmp_path / "model.safetensors")
    model = checkpoint.initialize(tmp_path, recipe(task))
    head = model.action_head
    assert head.state_modulation[0].in_features == dim
    assert not head.state_modulation[-1].weight.count_nonzero()
    assert model.config["chunk_size"] == 16
    for layer in (head.action_encoder, head.head.proj, model.predictor.action_conditioner.encoder[0]):
        if task == "robotwin":
            for table in (layer.weight, layer.bias):
                torch.testing.assert_close(table.weight[4], table.weight[5])
    if task == "libero":
        torch.testing.assert_close(
            head.action_encoder.state_dict(), original.action_head.action_encoder.state_dict()
        )
    stats = ROOT / "stats" / task
    policy = tmp_path / "policy"
    checkpoint.export_policy(policy, model, Processor(task, stats), stats)
    reloaded = E2EWAM.from_pretrained(policy)
    assert not hasattr(reloaded, "target_encoder")
    torch.testing.assert_close(reloaded.action_head.state_dict(), head.state_dict())
    for f in stats.glob("*.json"):
        assert f.read_bytes() == (policy / f.name).read_bytes()


def test_compiled_blocks(tmp_path):
    # Dynamo reads CUDA RNG state even for CPU tracing. Initialize it before checkpointing.
    if torch.cuda.is_available():
        torch.cuda.init()
    model = E2EWAM(dict(small_config(), state_dim=10))
    keys = set(model.state_dict())
    compiled = []
    compile_module = torch.nn.Module.compile

    def capture(block, *, mode, fullgraph):
        assert mode == "default" and fullgraph
        compiled.append(block)
        # Check full-graph capture on CPU without building native kernels.
        compile_module(block, backend="eager", fullgraph=fullgraph)

    with patch.object(torch.nn.Module, "compile", capture):
        finetune.compile_blocks(model)
    assert compiled == [*model.predictor.blocks, *model.action_head.blocks]
    assert set(model.state_dict()) == keys
    model(**examples(), loss_config=recipe("libero")["loss"])["loss"].backward()
    for block in compiled:
        assert block.self_attn.q.weight.grad.abs().sum() > 0

    stats = ROOT / "stats/libero"
    checkpoint.export_policy(tmp_path, model, Processor("libero", stats), stats)
    policy = E2EWAM.from_pretrained(tmp_path)
    torch.testing.assert_close(policy.predictor.state_dict(), model.predictor.state_dict())
    torch.testing.assert_close(policy.action_head.state_dict(), model.action_head.state_dict())


def test_continuation(tmp_path):
    config = dict(small_config(), state_dim=10)
    settings = recipe("libero")
    model = E2EWAM(config)
    optimizer, scheduler = optimizer_for(model, settings)
    sample = examples()

    def update(net, opt, lr):
        opt.zero_grad(set_to_none=True)
        net(**sample, loss_config=settings["loss"])["loss"].backward()
        opt.step()
        lr.step()
        net.update_ema(settings["ema"])

    update(model, optimizer, scheduler)
    folder = tmp_path / "step-1"
    checkpoint.save_training(folder, model, optimizer, scheduler, 1, settings)
    update(model, optimizer, scheduler)
    progress = json.loads((folder / "progress.json").read_text())
    restored = E2EWAM(progress["config"])
    opt, lr = optimizer_for(restored, settings)
    checkpoint.restore_training(folder, restored, opt, lr, progress)
    update(restored, opt, lr)
    assert lr.get_last_lr() == scheduler.get_last_lr()
    torch.testing.assert_close(model.state_dict(), restored.state_dict(), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA and NCCL")
def test_cuda_bf16_training_step():
    device = torch.device("cuda", torch.cuda.current_device())
    dist.init_process_group("nccl", store=dist.HashStore(), rank=0, world_size=1, device_id=device)
    try:
        torch.manual_seed(7)
        spec = dict(small_config(), state_dim=10)
        # Avoid the 376080-element BF16 reduction with a partial write on NCCL 2.21.5.
        spec["action_head"]["domains"] = 8
        model = E2EWAM(spec).to(device)
        finetune.shard_model(model, 1, 1)
        config = recipe("libero")
        optimizer, scheduler = optimizer_for(model, config)
        sample = {k: v.to(device) for k, v in examples().items()}
        observed = []
        bias_grads = []

        def record(module, args, output):
            observed.append((torch.is_autocast_enabled(), output.dtype))

        def capture_bias_gradient(module, args, output):
            # On one rank, reduction must preserve even the last parameter in the group.
            output.register_hook(lambda grad: bias_grads.append(grad.sum(0).float()))

        for encoder in (model.vision_encoder, model.target_encoder):
            encoder.backbone.blocks[0].attn.qkv.register_forward_hook(record)
            encoder.backbone.norms_block[-1].register_forward_hook(record)
        model.predictor.time_embedding.register_forward_hook(record)
        model.action_head.time_embedding.register_forward_hook(record)
        state = model.action_head.state_modulation[-1]
        state.register_forward_hook(capture_bias_gradient)
        online = model.vision_encoder.backbone.patch_embed_img.proj.weight
        target = model.target_encoder.backbone.patch_embed_img.proj.weight
        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            observed.clear()
            losses = model(**sample, loss_config=config["loss"], state_noise_std=config["state_noise"])
            assert observed == [(amp, torch.bfloat16) for amp in (True, False, True, False, False, False)]
            assert all(value.dtype == torch.bfloat16 for value in losses.values())
            losses["loss"].backward()
            torch.testing.assert_close(state.bias.grad.to_local(), bias_grads[step], rtol=0, atol=0)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            before = online.to_local().clone()
            average = target.to_local().clone()
            optimizer.step()
            scheduler.step()
            model.update_ema(config["ema"])
            if step == 1:
                assert not torch.equal(before, online.to_local())
                assert not torch.equal(average, target.to_local())
        assert all(p.dtype == torch.float32 for p in model.parameters())
        assert all(
            s["exp_avg"].dtype == s["exp_avg_sq"].dtype == torch.float32
            for s in optimizer.state.values()
        )
    finally:
        dist.destroy_process_group()


def test_batch_processing():
    settings = recipe("libero")
    processor = Processor("libero", ROOT / "stats/libero")
    state = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.5]])
    batch = {
        "images": torch.zeros(1, 5, 2, 128, 128, 3, dtype=torch.uint8),
        "state": state,
        "goals": state[:, None].repeat(1, 16, 1),
        "phase": torch.ones(1),
        "context": torch.zeros(1, 128, 32),
        "text_mask": torch.ones(1, 128),
    }
    x = training_inputs(batch, processor, settings, 0)
    assert x["pixels"].shape == (1, 5, 3, 384, 384)
    assert x["view_masks"].shape == (1, 2, 24, 24)
    assert x["loss_config"] == settings["loss"]
    assert x["actions"].shape == (1, 16, 48)
    torch.testing.assert_close(x["state_scale"], torch.tensor([0.7]))
    batch["phase"] = torch.tensor([0.69341])
    scale = training_inputs(batch, processor, settings, 0)["state_scale"]
    torch.testing.assert_close(scale, 1 - 0.3 * batch["phase"].bfloat16().float())
    after = training_inputs(batch, processor, settings, 15000)
    assert after["state_scale"].item() == 1


def _check_hsdp(rank, address):
    dist.init_process_group(
        "gloo", init_method=address, rank=rank, world_size=4, timeout=timedelta(seconds=30)
    )
    try:
        model = E2EWAM(small_config())

        def cpu_mesh(device, *args, **kwargs):
            return init_device_mesh("cpu", *args, **kwargs)

        with patch.object(finetune, "init_device_mesh", cpu_mesh):
            finetune.shard_model(model, 4, 2)
        p = model.vision_encoder.backbone.blocks[0].attn.qkv.weight
        assert p.device_mesh.shape == (2, 2)
        assert p.placements == (Replicate(), Shard(0))
    finally:
        dist.destroy_process_group()


def test_hsdp_construction(tmp_path, monkeypatch):
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    mp.spawn(_check_hsdp, args=((tmp_path / "rendezvous").as_uri(),), nprocs=4)


@pytest.mark.parametrize("width", [128, 256])
@pytest.mark.parametrize(
    "world,cap",
    [(1, 1), (2, 13), (3, 1), (3, 16), (5, 11), (7, 3), (8, 16), (12, 16), (16, 16), (32, 7), (129, 1)],
)
def test_uneven_updates_preserve_loss_and_slots(width, world, cap):
    from e2ewam.losses import action_loss, visual_loss

    x = torch.linspace(-1.0, 1.0, width)
    w = torch.tensor(0.7, requires_grad=True)

    def objective(idx):
        batch = w * x[idx]
        frames = batch[:, None, None, None, None].expand(-1, 4, 1, 1, 1)
        patch = torch.ones(len(batch), 1, 1, dtype=torch.bool)
        visual = visual_loss(
            frames,
            torch.zeros_like(frames),
            torch.full_like(batch, 500.0),
            torch.zeros_like(frames),
            patch,
            config["loss"]["visual"]["dct_weights"],
        )
        actions = batch[:, None, None]
        return 1.25 * visual + action_loss(actions, torch.ones_like(actions), patch)

    config = recipe("libero" if width == 128 else "robotwin")
    slots = []
    actual = 0
    rounds = set()
    for rank in range(world):
        groups = rank_batches(config, rank, world, cap)
        rounds.add(len(groups))
        for group, weight in zip(groups, finetune.step_weights(width, world, groups), strict=True):
            assert len(group) <= cap
            slots.extend(group.tolist())
            loss = objective(group if len(group) else [0])
            actual = actual + loss * weight / world
    assert len(rounds) == 1
    assert sorted(slots) == list(range(width))
    expected = objective(list(range(width)))
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, w), torch.autograd.grad(expected, w))


def test_single_device_mixed_precision():
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        model = E2EWAM(small_config())
        mesh = init_device_mesh("cpu", (1,), mesh_dim_names=("shard",))
        with (
            patch.object(finetune, "init_device_mesh", return_value=mesh),
            patch.object(finetune, "fully_shard", wraps=finetune.fully_shard) as shard,
        ):
            finetune.shard_model(model, 1, 1)
        assert shard.call_args.args[0] is model
        for call in shard.call_args_list:
            policy = call.kwargs["mp_policy"]
            assert policy.param_dtype == policy.output_dtype == torch.bfloat16
            assert (policy.reduce_dtype or policy.param_dtype) == torch.bfloat16
            assert policy.cast_forward_inputs
        assert all(p.dtype == torch.float32 for p in model.parameters())
    finally:
        dist.destroy_process_group()
    groups = rank_batches(recipe("libero"), 0, 1, 1)
    assert finetune.step_weights(128, 1, groups) == [1 / 128] * 128
