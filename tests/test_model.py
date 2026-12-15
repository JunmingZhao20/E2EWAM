"""Exercise the full model path with narrow layers and synthetic observations."""

import json
from pathlib import Path

import pytest
import torch
import yaml
from tokenizers import Tokenizer, models

from e2ewam import E2EWAM
from e2ewam.attention import time_embedding
from e2ewam.losses import action_flow, action_loss, supervised_patches, visual_loss
from e2ewam.text import TextEncoder
from e2ewam.vision import _angles


def recipe(task):
    path = Path(__file__).parents[1] / "configs" / f"{task}.yaml"
    return yaml.safe_load(path.read_text())


def small_config():
    transformer = {"hidden_dim": 64, "ffn_dim": 128, "num_heads": 1, "attn_head_dim": 64, "eps": 1e-6}
    return {
        "vision": {
            "hidden_dim": 64,
            "patch_size": 16,
            "num_heads": 1,
            "ffn_dim": 128,
            "num_layers": 4,
            "feature_layers": [1, 2, 3, 4],
            "target_encoder": True,
        },
        "text": {"hidden_dim": 32},
        "predictor": dict(transformer, num_layers=2, time_units_per_second=1.875),
        "action_head": dict(transformer, num_layers=6, vision_layers=4, domains=7),
        "action_dim": 48,
        "state_dim": 0,
        "chunk_size": 32,
    }


def examples():
    mask = torch.ones(2, 5, 2, 2, dtype=torch.bool)
    mask[:, :, 0, 0] = False
    return {
        "pixels": torch.randn(2, 5, 3, 32, 32),
        "patch_mask": mask,
        "view_masks": mask[:, 0, None],
        "actions": torch.randn(2, 16, 48),
        "action_mask": torch.arange(48).expand(2, -1) < 10,
        "action_valid": torch.ones(2, 16, 48, dtype=torch.bool),
        "domain_ids": torch.tensor([1, 5]),
        "fps": torch.tensor([20.0, 15.0]),
        "proprio": torch.randn(2, 10),
        "state_scale": torch.tensor([1.0, 0.7]),
        "text": torch.randn(2, 3, 32),
        "text_mask": torch.tensor([[1, 1, 0], [1, 0, 0]]),
    }


def test_text_readout_layer(tmp_path):
    """A mid-layer readout still uses the encoder's final normalization weights."""
    Tokenizer(models.WordLevel({"<pad>": 0})).save(str(tmp_path / "tokenizer.json"))
    weights = {
        "shared.weight": torch.ones(1, 2),
        "encoder.final_layer_norm.weight": torch.tensor([3.0, 2.0]),
    }
    for i in range(24):
        weights[f"encoder.block.{i}.layer.0.layer_norm.weight"] = torch.full((2,), float(i))
    torch.save(weights, tmp_path / "weights.bin")
    index = {"weight_map": dict.fromkeys(weights, "weights.bin")}
    (tmp_path / "pytorch_model.bin.index.json").write_text(json.dumps(index))
    for depth in (16, 24):
        encoder = TextEncoder(tmp_path, depth, "cpu")
        assert len(encoder.blocks) == depth
        assert encoder.blocks[-1]["0.layer_norm.weight"][0] == depth - 1
        assert encoder.final_norm.tolist() == [3.0, 2.0]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_vision_rotary_autocast(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("Requires CUDA autocast")
    # Compute each axis separately as in the original image backbone.
    index = torch.arange(24 * 24, device=device)
    with torch.autocast(device, dtype=torch.bfloat16):
        omega = 1.0 / (10000 ** (torch.arange(10, device=device, dtype=torch.bfloat16) / 10))
        axes = [
            torch.einsum("i,f->if", p.float() * 15 / 23, omega) for p in (index // 24, index % 24)
        ]
        phase = torch.cat(axes, dim=1).unsqueeze(-1)
        cos, sin = _angles(24, 24, index.device, torch.bfloat16)
        torch.testing.assert_close(cos, phase.cos(), rtol=0, atol=0)
        torch.testing.assert_close(sin, phase.sin(), rtol=0, atol=0)


def test_target_normalization_and_padding():
    model = E2EWAM(small_config()).eval()
    data = examples()
    pixels, mask = data["pixels"], data["patch_mask"]
    # A nonuniform final affine transform distinguishes the two normalizations.
    norm = model.target_encoder.backbone.norms_block[-1]
    torch.nn.init.normal_(norm.bias)
    target = model._targets(pixels, mask)
    torch.testing.assert_close(target[mask].mean(-1), torch.zeros_like(target[mask][:, 0]))
    torch.testing.assert_close(target[mask].var(-1, correction=0), torch.ones_like(target[mask][:, 0]))
    assert not target[~mask].count_nonzero()


def test_action_timesteps_are_sampled_in_float32():
    actions = torch.zeros(8, 16, 48, dtype=torch.bfloat16)
    active = torch.ones(8, 48, dtype=torch.bool)
    torch.manual_seed(37)
    u = torch.distributions.Beta(1.5, 1.0).sample((8,))
    expected = ((0.001 + 0.999 * u) * 1000).bfloat16()
    torch.manual_seed(37)
    noisy, time, velocity = action_flow(actions, active, active[:, None], [1.5, 1.0], 0.001)
    assert noisy.dtype == velocity.dtype == torch.bfloat16
    torch.testing.assert_close(time, expected, rtol=0, atol=0)


def test_finetune_gradient_and_ema():
    torch.manual_seed(7)
    model = E2EWAM(small_config())
    model.action_head.add_state(10)
    state = model.action_head.state_modulation
    assert state[0].weight.count_nonzero() and not state[-1].weight.count_nonzero()
    for projection in (
        model.action_head.action_encoder,
        model.action_head.head.proj,
        model.predictor.action_conditioner.encoder[0],
    ):
        projection.copy_domain(4, 5)
        for table in (projection.weight, projection.bias):
            torch.testing.assert_close(table.weight[4], table.weight[5])
    result = model(**examples(), loss_config=recipe("libero")["loss"], state_noise_std=0.01)
    torch.testing.assert_close(result["loss"], 1.25 * result["visual_loss"] + result["action_loss"])
    # The action objective alone must reach both sources of visual context.
    for layer in (model.vision_encoder.backbone.patch_embed_img.proj, model.predictor.patch_embedding):
        (grad,) = torch.autograd.grad(result["action_loss"], layer.weight, retain_graph=True)
        assert grad.abs().sum() > 0
    result["loss"].backward()
    for branch in (model.vision_encoder, model.predictor, model.action_head, state):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in branch.parameters())
    assert all(p.grad is None for p in model.target_encoder.parameters())
    target = model.target_encoder.backbone.img_mod_embed
    current = model.vision_encoder.backbone.img_mod_embed
    torch.nn.init.ones_(current)
    model.update_ema(0.75)
    torch.testing.assert_close(target, torch.full_like(target, 0.25))


@torch.no_grad()
def test_loss_config_overrides():
    torch.manual_seed(10)
    model = E2EWAM(dict(small_config(), state_dim=10)).eval()
    sample = examples()
    config = recipe("libero")["loss"]
    config["visual"]["weight"] = 0.5
    config["action"]["weight"] = 2.0
    mask = config["visual"]["static_mask"]
    mask.update(ac_ratio_threshold=1.0, mask_ratio_upper_bound=None)
    masked = model(**sample, loss_config=config)
    assert masked["visual_loss"].item() == 0

    mask["mask_ratio_upper_bound"] = 0.0
    result = model(**sample, loss_config=config)
    assert result["visual_loss"].item() > 0
    expected = 0.5 * result["visual_loss"] + 2.0 * result["action_loss"]
    torch.testing.assert_close(result["loss"], expected)


def test_motion_phase_changes_only_state_gradients():
    torch.manual_seed(8)
    expert = E2EWAM(small_config()).action_head
    expert.add_state(10)
    expert.state_modulation[-1].reset_parameters()
    data = examples()
    state = data["proprio"].requires_grad_()
    cache = [(torch.randn(2, 1, 4, 64), torch.randn(2, 1, 4, 64)) for _ in expert.blocks]

    def evaluate(scale):
        output = expert(
            data["actions"],
            torch.tensor([20.0, 40.0]),
            data["text"],
            data["text_mask"],
            data["domain_ids"],
            data["fps"],
            state,
            cache,
            data["patch_mask"][:, 0],
            scale,
        )
        (grad,) = torch.autograd.grad(output.sum(), state)
        return output, grad

    baseline, grad = evaluate(None)
    adjusted, scaled_grad = evaluate(data["state_scale"])
    torch.testing.assert_close(adjusted, baseline)
    torch.testing.assert_close(scaled_grad, grad * data["state_scale"][:, None])


@pytest.mark.parametrize("frames", [1, 5])
@torch.no_grad()
@torch.autocast("cpu", dtype=torch.bfloat16)
def test_predictor_projects_every_patch_timestep(frames):
    predictor = E2EWAM(small_config()).eval().predictor
    data = examples()
    inputs, projections = [], []
    predictor.time_embedding.register_forward_pre_hook(lambda _, args: inputs.append(args[0]))
    predictor.time_projection.register_forward_pre_hook(lambda _, args: projections.append(args[0]))
    time = torch.tensor([320.25, 871.5])
    predictor(
        torch.randn(2, frames, 2, 2, 64),
        data["patch_mask"][:, :frames],
        data["text"],
        data["text_mask"],
        data["fps"],
        timestep=time if frames > 1 else None,
        actions=data["actions"],
        action_valid=data["action_valid"],
        domain_ids=data["domain_ids"],
    )
    expected = time.bfloat16()[:, None].repeat(1, frames * 4)
    expected[:, :4] = 0
    torch.testing.assert_close(inputs[0], time_embedding(expected.flatten()), rtol=0, atol=0)
    assert projections[0].shape == (2, frames * 4, predictor.width)


@torch.no_grad()
def test_history_cannot_see_teacher_actions_or_future_frames():
    torch.manual_seed(9)
    model = E2EWAM(small_config()).eval()
    data = examples()
    frame = data["pixels"][:, 0]
    mask = data["patch_mask"]
    current, levels = model.vision_encoder(frame, mask[:, 0])
    assert not current[:, 0, 0].count_nonzero()
    assert len(levels) == 4
    text, padding, fps = data["text"], data["text_mask"], data["fps"]
    ids, time = data["domain_ids"], torch.tensor([320.0, 870.0])
    noisy = torch.randn_like(data["actions"])
    image_kv = model.action_head.image_context(levels, fps)

    def predict(future, teacher):
        flow, history = model.predictor(
            torch.cat([current[:, None], future], dim=1),
            mask,
            text,
            padding,
            fps,
            timestep=time,
            actions=teacher,
            action_valid=data["action_valid"],
            domain_ids=ids,
        )
        velocity = model.action_head(
            noisy, time, text, padding, ids, fps, None, image_kv + history, mask[:, 0]
        )
        return flow, history, velocity

    future = torch.randn(2, 4, 2, 2, 64)
    flow, history, velocity = predict(future, data["actions"])
    other, changed, output = predict(-future, -data["actions"])
    assert not torch.allclose(flow, other)
    torch.testing.assert_close(changed, history)
    torch.testing.assert_close(output, velocity)
    _, inference = model.predictor(current[:, None], mask[:, :1], text, padding, fps)
    torch.testing.assert_close(inference, history)
    action = model.sample_actions(
        pixels=frame,
        patch_mask=mask[:, 0],
        text=text,
        text_mask=padding,
        domain_ids=ids,
        action_mask=data["action_mask"],
        fps=fps,
        proprio=None,
        noise=noisy,
    )
    assert torch.isfinite(action).all()
    assert not action[..., 10:].count_nonzero()


def test_temporal_mask_and_normalization():
    config = recipe("libero")["loss"]["visual"]
    target = torch.ones(1, 5, 2, 10, 4)
    valid = torch.ones(target.shape[:-1], dtype=torch.bool)
    external = torch.zeros(1, 2, 10, dtype=torch.bool)
    external[:, 0] = True
    target[:, 1, 0, 0] = -1
    target[:, 1, 0, 1] = 0.9
    views = torch.stack([external, ~external], dim=1)
    keep = supervised_patches(target, valid, views, **config["static_mask"])
    expected = torch.ones_like(keep)
    expected[:, 0, 2:5] = False
    torch.testing.assert_close(keep, expected)

    # A constant residual occupies only the DC band, weighted by 4 / 7.
    clean = torch.zeros_like(target[:, 1:])
    args = clean, torch.ones_like(clean), torch.tensor([500.0]), clean, keep
    value = visual_loss(*args, config["dct_weights"])
    torch.testing.assert_close(value, torch.tensor(4 / 7))
    torch.testing.assert_close(visual_loss(*args, [1, 1, 1, 1]), torch.tensor(1.0))
    valid = torch.tensor([[[True, False]], [[True, True]]])
    prediction = torch.tensor([[[1.0, 99.0]], [[2.0, 2.0]]])
    loss = action_loss(prediction, torch.zeros_like(prediction), valid)
    torch.testing.assert_close(loss, torch.tensor(2.5))


def test_static_mask_per_view_and_optional_cap():
    target = torch.ones(1, 5, 3, 4, 1)
    valid = torch.ones(target.shape[:-1], dtype=torch.bool)
    views = torch.eye(3, dtype=torch.bool)[None, :, :, None].expand(1, 3, 3, 4).clone()
    # Each row represents one camera. The last tile straddles a camera boundary.
    views[:, :, 2, -1] = False
    valid[:, 1, 1, 0] = False
    target[:, 1, 0, 1:] = -1
    mask = recipe("robotwin")["loss"]["visual"]["static_mask"]
    mask.update(non_wrist_only=False, mask_ratio_upper_bound=0.5)
    keep = supervised_patches(target, valid, views, **mask)
    expected = torch.tensor([[[0, 1, 1, 1], [0, 0, 1, 1], [0, 1, 1, 1]]], dtype=torch.bool)
    torch.testing.assert_close(keep, expected)

    mask["mask_ratio_upper_bound"] = None
    keep = supervised_patches(target, valid, views, **mask)
    expected = torch.tensor([[[0, 1, 1, 1], [0, 0, 0, 0], [0, 0, 0, 1]]], dtype=torch.bool)
    torch.testing.assert_close(keep, expected)

    mask["mask_ratio_upper_bound"] = 0.0
    torch.testing.assert_close(supervised_patches(target, valid, views, **mask), valid[:, 1:].all(1))
