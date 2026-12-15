"""Training-only RGB transforms. A clip shares its random draws across time."""

import math
from copy import deepcopy
from itertools import groupby

import torch
from torch.nn import functional as F
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as image

COLOR_JITTER = {
    "type": "color_jitter",
    "brightness": 0.3,
    "contrast": 0.4,
    "saturation": 0.5,
    "hue": 0.08,
}
LIBERO_AUGMENTATION = [
    COLOR_JITTER,
    {"type": "camera_jitter", "cameras": [0], "scale": [0.94, 1], "translate": 0.03, "rotation": 5},
    {"type": "downsample", "cameras": [0], "probability": 0.08, "scale": [0.75, 1]},
    {"type": "gaussian_blur", "probability": 0.2, "kernel_size": 9, "sigma": [0.1, 2]},
]
ROBOTWIN_AUGMENTATION = [
    {"type": "random_crop", "cameras": [0], "probability": 0.5, "scale": [0.95, 1]},
    {"type": "soft_shadow", "probability": 0.7, "radius": [0.25, 0.6], "depth": [0.15, 0.35]},
    COLOR_JITTER,
    {
        "type": "gamma_exposure",
        "gamma": [0.7, 1.4],
        "exposure": [-0.5, 0.5],
        "gain": [0.15, 0.075, 0.15],
    },
    {
        "type": "adaptive_color",
        "probability": 0.5,
        "mean": [0.2, 0.8],
        "std": [0.05, 0.4],
        "weight": [0.4, 1],
    },
    {"type": "spectrum", "probability": 0.5, "grid_size": 8, "gain": [0.5, 1.5], "blend": [0, 0.6]},
]
PRESETS = {"libero": LIBERO_AUGMENTATION, "robotwin": ROBOTWIN_AUGMENTATION}
SPATIAL_OPERATIONS = {"camera_jitter", "downsample", "gaussian_blur", "random_crop"}


def _check_parameter(index, field, value, example):
    label = f"augmentation[{index}].{field}"
    if isinstance(example, list):
        if not isinstance(value, list) or len(value) != len(example):
            raise ValueError(f"{label} needs a list of {len(example)} numbers.")
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in value):
            raise ValueError(f"{label} must contain finite numbers.")
        if len(value) == 2 and value[0] > value[1]:
            raise ValueError(f"{label} needs an ordered range.")
        if field in {"radius", "sigma", "scale", "gamma"} and value[0] <= 0:
            raise ValueError(f"{label} must be positive.")
        if field == "scale" and value[1] > 1:
            raise ValueError(f"{label} cannot exceed 1.")
        return
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number.")
    if field in {"kernel_size", "grid_size"} and (type(value) is not int or value < 1):
        raise ValueError(f"{label} must be a positive integer.")
    if field == "kernel_size" and value % 2 == 0:
        raise ValueError(f"{label} must be odd.")
    if field == "probability" and not 0 <= value <= 1:
        raise ValueError(f"{label} must be in [0, 1].")
    if field == "hue" and not 0 <= value <= 0.5:
        raise ValueError(f"{label} must be in [0, 0.5].")


def resolve_augmentation(config):
    """Expand a task default, named preset or complete replacement into a saveable list."""
    steps = config.get("augmentation", config["task"])
    if isinstance(steps, str):
        if steps not in PRESETS:
            raise ValueError(f"Unknown augmentation preset {steps!r}. Choose libero or robotwin.")
        return deepcopy(PRESETS[steps])
    if not isinstance(steps, list):
        raise TypeError("augmentation must be a preset name, a list of operations, or [].")

    # The presets show the required fields and shapes. Custom lists inherit no values.
    examples = {op["type"]: op for preset in PRESETS.values() for op in preset}
    for index, op in enumerate(steps):
        name = op.get("type") if isinstance(op, dict) else None
        if not isinstance(name, str) or name not in examples:
            raise ValueError(f"Unknown augmentation[{index}] operation {name!r}.")
        fields = examples[name].keys() - {"type", "cameras"}
        if op.keys() - {"type", "cameras"} != fields:
            raise ValueError(
                f"augmentation[{index}] {name} expects {sorted(fields)} and optional cameras."
            )
        if "cameras" in op:
            cameras = op["cameras"]
            if (
                not isinstance(cameras, list)
                or not cameras
                or any(type(i) is not int or i < 0 for i in cameras)
                or len(set(cameras)) != len(cameras)
            ):
                raise ValueError(f"augmentation[{index}] cameras must be distinct nonnegative indices.")
        for field in sorted(fields):
            _check_parameter(index, field, op[field], examples[name][field])
    return deepcopy(steps)


def _resize(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False, antialias=True)


def camera_jitter(x, scale, dx, dy, angle):
    """Translate a crop, rotate, and remove the corners outside the source frame."""
    h, w = x.shape[-2:]
    ch, cw = round(h * scale), round(w * scale)
    top = min(h - ch, max(0, (h - ch) // 2 + round(h * dy)))
    left = min(w - cw, max(0, (w - cw) // 2 + round(w * dx)))
    x = _resize(x[..., top : top + ch, left : left + cw], (h, w))
    if angle == 0:
        return x
    x = image.rotate(x, angle, InterpolationMode.BILINEAR)
    theta = math.radians(abs(angle))
    ratio = math.cos(theta) + math.sin(theta) * max(h / w, w / h)
    inner_h, inner_w = int(h / ratio) - 2, int(w / ratio) - 2
    top, left = (h - inner_h) // 2, (w - inner_w) // 2
    return _resize(x[..., top : top + inner_h, left : left + inner_w], (h, w))


def color_jitter(x, op):
    """Independently shuffle brightness, contrast, saturation and hue per camera."""
    strength = torch.tensor([op["brightness"], op["contrast"], op["saturation"], op["hue"]])
    factors = torch.empty(len(x), 4).uniform_(-1, 1) * strength
    factors[:, :3] += 1
    luma = x.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
    out = []
    for clip, (brightness, contrast, saturation, hue) in zip(x, factors.tolist()):
        for index in torch.randperm(4).tolist():
            if index == 0:
                clip = clip * brightness
            elif index == 1:
                mean = (clip * luma).sum(1, keepdim=True).mean((-2, -1), keepdim=True)
                clip = torch.lerp(mean, clip, contrast)
            elif index == 2:
                gray = (clip * luma).sum(1, keepdim=True)
                clip = torch.lerp(gray, clip, saturation)
            else:
                clip = image.adjust_hue(clip, hue)
            clip = clip.clamp(0, 1)
        out.append(clip)
    return torch.stack(out)


def _spatial(x, op):
    """Use one set of geometry or blur parameters for all selected frames in a clip."""
    h, w = x.shape[-2:]
    if op["type"] == "gaussian_blur":
        sigma = torch.empty(()).uniform_(*op["sigma"]).item()
        return image.gaussian_blur(x, op["kernel_size"], sigma)
    if op["type"] == "camera_jitter":
        dx, dy = torch.empty(2).uniform_(-op["translate"], op["translate"]).tolist()
        angle = torch.empty(()).uniform_(-op["rotation"], op["rotation"]).item()
        scale = torch.empty(()).uniform_(*op["scale"]).item()
        return camera_jitter(x, scale, dx, dy, angle)
    scale = torch.empty(()).uniform_(*op["scale"]).item()
    ch, cw = round(h * scale), round(w * scale)
    if op["type"] == "downsample":
        small = F.interpolate(x, (ch, cw), mode="bilinear", align_corners=False)
        return F.interpolate(small, (h, w), mode="bilinear", align_corners=False)
    top, left = (torch.rand(2) * torch.tensor([h - ch, w - cw])).round().int().tolist()
    return _resize(x[..., top : top + ch, left : left + cw], (h, w))


def soft_shadow(x, op):
    h, w = x.shape[-2:]
    params = x.new_empty((5, len(x), 1, 1, 1, 1)).uniform_()
    gate, u, v, radius, depth = params.unbind()
    dx = torch.linspace(0, 1, w, device=x.device) - u
    dy = torch.linspace(0, 1, h, device=x.device).unsqueeze(-1) - v
    r0, r1 = op["radius"]
    d0, d1 = op["depth"]
    variance = (r0 + (r1 - r0) * radius).square()
    shadow = torch.exp(-(dx.square() + dy.square()) / (2 * variance))
    return x * (1 - shadow * (d0 + (d1 - d0) * depth) * (gate < op["probability"]))


def gamma_exposure(rgb, op):
    shape = (len(rgb), 1, 1, 1, 1)
    gamma = rgb.new_empty(shape).uniform_(*op["gamma"])
    exposure = rgb.new_empty(shape).uniform_(*op["exposure"])
    strength = rgb.new_tensor(op["gain"]).view(1, 1, 3, 1, 1)
    gain = 1 + rgb.new_empty((len(rgb), 1, 3, 1, 1)).uniform_(-1, 1) * strength
    rgb = rgb.clamp_min(torch.finfo(rgb.dtype).eps).pow(gamma) * exposure.exp2() * gain
    return rgb.clamp(0, 1)


def adaptive_color(x, op):
    """Blend each camera's per-channel moments with sampled target moments."""
    mask = torch.rand((len(x), 1, 1, 1, 1), device=x.device) < op["probability"]
    std, mean = torch.std_mean(x, dim=(1, 3, 4), keepdim=True)
    std = std.clamp_min(1e-5)
    target_mean = torch.empty_like(mean).uniform_(*op["mean"])
    target_std = torch.empty_like(std).uniform_(*op["std"])
    weight = x.new_empty(mask.shape).uniform_(*op["weight"])
    normalized = (x - mean) / std
    return torch.where(mask, torch.lerp(x, normalized * target_std + target_mean, weight).clamp(0, 1), x)


def spectrum(x, op):
    """Scale complex coefficients by a positive real field shared across time and RGB."""
    keep = torch.rand(len(x), device=x.device) < op["probability"]
    clips = x[keep].float()
    if not len(clips):
        return x
    size = op["grid_size"]
    fields = clips.new_empty((len(clips), 2, size, size)).uniform_(*op["gain"])
    blend = clips.new_empty((len(clips), 1, 1)).uniform_(*op["blend"])
    grid = torch.lerp(fields[:, 0], fields[:, 1], blend)
    gain = F.interpolate(grid[:, None], size=x.shape[-2:], mode="bilinear", align_corners=False)
    result = x.clone()
    result[keep] = torch.fft.ifft2(torch.fft.fft2(clips) * gain[:, None]).real.clamp(0, 1)
    return result


def _cameras(op, count):
    if "cameras" not in op:
        return slice(None)
    indices = op["cameras"]
    if max(indices) >= count:
        raise ValueError(f"{op['type']} requested cameras {indices} but the clip has {count} views.")
    if len(indices) == 1:
        return slice(indices[0], indices[0] + 1)
    return indices


def augment(images, augmentation):
    """Transform uint8 [B, T, V, H, W, 3] to float RGB in [0, 1]."""
    if isinstance(augmentation, str):
        augmentation = PRESETS[augmentation]
    clips = images.permute(0, 2, 1, 5, 3, 4).float() / 255
    per_camera = {
        "color_jitter": color_jitter,
        "soft_shadow": soft_shadow,
        "gamma_exposure": gamma_exposure,
        "adaptive_color": adaptive_color,
        "spectrum": spectrum,
    }
    # Run consecutive spatial operations clip by clip to preserve the original RNG order.
    for spatial, group in groupby(augmentation, key=lambda op: op["type"] in SPATIAL_OPERATIONS):
        if spatial:
            steps = [(op, _cameras(op, clips.size(1))) for op in group]
            for clip in clips:
                for op, cameras in steps:
                    if "probability" in op and torch.rand(()) >= op["probability"]:
                        continue
                    views = clip[cameras]
                    clip[cameras] = _spatial(views.flatten(0, 1), op).view_as(views)
        else:
            for op in group:
                transform = per_camera[op["type"]]
                cameras = _cameras(op, clips.size(1))
                views = clips[:, cameras]
                result = transform(views.flatten(0, 1), op).view_as(views)
                if "cameras" in op:
                    clips[:, cameras] = result
                else:
                    clips = result
    return clips.permute(0, 2, 1, 4, 5, 3)
