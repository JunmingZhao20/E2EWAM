"""Check training presets, overrides and sharing across frames."""

import json

import pytest
import torch
import yaml

from e2ewam.data import transforms

ROBOTWIN = {op["type"]: op for op in transforms.ROBOTWIN_AUGMENTATION}


@pytest.mark.parametrize(
    "task,seed,means,next_draw",
    [
        ("libero", 15, [[0.434616, 0.578705], [0.485323, 0.445231], [0.531813, 0.588959]], 0.662776),
        (
            "robotwin",
            0,
            [
                [0.275757, 0.270992, 0.478385],
                [0.594547, 0.418510, 0.598089],
                [0.399345, 0.456097, 0.390443],
            ],
            0.049204,
        ),
    ],
)
def test_seeded_clips_share_transforms_over_time(task, seed, means, next_draw):
    # Reference per-view means and next CPU draw from the original training functions.
    # LIBERO seed 15 exercises both downsampling and blur across the batch.
    raw = torch.randint(
        256,
        (3, 1, len(means[0]), 24, 32, 3),
        dtype=torch.uint8,
        generator=torch.Generator().manual_seed(7),
    ).expand(-1, 5, -1, -1, -1, -1)
    steps = transforms.resolve_augmentation({"task": task})
    torch.manual_seed(seed)
    out = transforms.augment(raw, steps)
    assert out.shape == raw.shape
    assert out.dtype == torch.float32
    assert 0 <= out.min() <= out.max() <= 1
    torch.testing.assert_close(out[:, :1].expand_as(out), out)
    torch.testing.assert_close(out[:, 0].mean((2, 3, 4)), torch.tensor(means))
    assert torch.rand(()).item() == pytest.approx(next_draw, abs=1e-6)
    torch.manual_seed(seed)
    torch.testing.assert_close(transforms.augment(raw, task), out, rtol=0, atol=0)


@pytest.mark.parametrize("task,other", [("libero", "robotwin"), ("robotwin", "libero")])
def test_named_preset_and_saved_recipe(task, other):
    default = transforms.resolve_augmentation({"task": task})
    named = transforms.resolve_augmentation({"task": other, "augmentation": task})
    assert default == named
    recipe = {"task": other, "augmentation": named}
    for saved in (json.loads(json.dumps(recipe)), yaml.safe_load(yaml.safe_dump(recipe))):
        assert transforms.resolve_augmentation(saved) == default
    named[0]["type"] = "changed"
    assert transforms.resolve_augmentation({"task": task}) == default


def test_empty_list_only_converts_rgb():
    steps = transforms.resolve_augmentation({"task": "libero", "augmentation": []})
    raw = torch.randint(256, (2, 5, 2, 16, 24, 3), dtype=torch.uint8)
    rng = torch.get_rng_state()
    torch.testing.assert_close(transforms.augment(raw, steps), raw.float() / 255, rtol=0, atol=0)
    assert torch.equal(rng, torch.get_rng_state())


def test_custom_list_replaces_preset_in_order_on_selected_cameras():
    brighten = {
        "type": "gamma_exposure",
        "cameras": [0, 2],
        "gamma": [1, 1],
        "exposure": [1, 1],
        "gain": [0, 0, 0],
    }
    square = dict(brighten, cameras=[2], gamma=[2, 2], exposure=[0, 0])
    steps = transforms.resolve_augmentation({"task": "robotwin", "augmentation": [brighten, square]})
    raw = torch.full((2, 5, 3, 16, 24, 3), 64, dtype=torch.uint8)
    expected = raw.float() / 255
    expected[:, :, [0, 2]] *= 2
    expected[:, :, 2] = expected[:, :, 2].square()
    torch.testing.assert_close(transforms.augment(raw, steps), expected)


def test_blur_shares_sigma_across_selected_views_and_frames():
    blur = {"type": "gaussian_blur", "probability": 1, "kernel_size": 5, "sigma": [0.5, 2]}
    raw = torch.randint(256, (2, 1, 1, 16, 24, 3), dtype=torch.uint8).expand(-1, 5, 3, -1, -1, -1)
    steps = transforms.resolve_augmentation(
        {"task": "robotwin", "augmentation": [dict(blur, cameras=[0, 2])]}
    )
    out = transforms.augment(raw, steps)
    torch.testing.assert_close(out[:, :, 1], raw[:, :, 1].float() / 255)
    torch.testing.assert_close(out[:, :, 0], out[:, :, 2])
    torch.testing.assert_close(out, out[:, :1].expand_as(out))
    assert not torch.equal(out[:, :, 0], out[:, :, 1])
    with pytest.raises(ValueError, match="cameras"):
        transforms.augment(raw[:, :, :2], steps)


@pytest.mark.parametrize(
    "value",
    [
        None,
        False,
        "unknown",
        {},
        ["color_jitter"],
        [{"type": "unknown"}],
        [{"type": "color_jitter", "brightness": 0.1}],
        [dict(transforms.COLOR_JITTER, cameras=[-1])],
        [dict(transforms.COLOR_JITTER, hue=0.8)],
        [dict(ROBOTWIN["spectrum"], grid_size=1.5)],
        [{"type": "gaussian_blur", "probability": 1, "kernel_size": 4, "sigma": [0.1, 2]}],
        [dict(ROBOTWIN["random_crop"], probability=1.1)],
        [dict(ROBOTWIN["random_crop"], scale=[1, 0.9])],
    ],
)
def test_invalid_augmentation(value):
    with pytest.raises((ValueError, TypeError), match="augmentation"):
        transforms.resolve_augmentation({"task": "libero", "augmentation": value})


def test_camera_crop_never_introduces_a_black_border():
    white = torch.ones(5, 3, 128, 128)
    jittered = transforms.camera_jitter(white, 0.96, 0.02, -0.01, 5)
    torch.testing.assert_close(jittered, white)
    torch.testing.assert_close(transforms.camera_jitter(white, 1, 0, 0, 0), white)


def test_frequency_gain_is_shared_between_channels():
    torch.manual_seed(1)
    frames = torch.rand(8, 2, 1, 24, 32).expand(-1, -1, 3, -1, -1)
    out = transforms.spectrum(frames, ROBOTWIN["spectrum"])
    torch.testing.assert_close(out[:, :, 0], out[:, :, 2])
    assert not torch.equal(frames, out)


def test_augmentation_order(monkeypatch):
    events = []
    for name in ("color_jitter", "soft_shadow", "adaptive_color", "spectrum"):

        def trace(value, op, label=name):
            events.append(label)
            return value

        monkeypatch.setattr(transforms, name, trace)
    transforms.augment(torch.zeros(1, 5, 3, 24, 32, 3), "robotwin")
    assert events == ["soft_shadow", "color_jitter", "adaptive_color", "spectrum"]


def test_clipwise_shadow_and_color_statistics():
    torch.manual_seed(42)
    clips = torch.full((16, 5, 3, 9, 11), 0.5)
    shadow = transforms.soft_shadow(clips, ROBOTWIN["soft_shadow"])
    assert shadow.min() >= 0.5 * 0.65
    assert (shadow == clips).flatten(1).all(1).any() and torch.any(shadow < clips)
    torch.testing.assert_close(shadow[:, :1].expand_as(shadow), shadow)
    torch.testing.assert_close(shadow[:, :, 0], shadow[:, :, 1])
    colored = transforms.adaptive_color(clips, ROBOTWIN["adaptive_color"])
    assert colored.min() >= 0.2 and colored.max() <= 0.8
    assert not torch.equal(colored[:, :, 0], colored[:, :, 1])
    torch.testing.assert_close(colored[:, :1].expand_as(colored), colored)


def test_eval_preprocessing_is_deterministic():
    from e2ewam.processing import prepare_images

    images = torch.rand(2, 2, 128, 128, 3)
    rng = torch.get_rng_state()
    first = prepare_images(images, "libero")
    second = prepare_images(images, "libero")
    torch.testing.assert_close(first, second)
    assert torch.equal(rng, torch.get_rng_state())
