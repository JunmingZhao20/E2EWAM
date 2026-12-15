"""End-to-end world and action prediction."""

import torch
from torch import nn
from torch.nn import functional as F

from . import losses
from .action_head import ActionExpert
from .predictor import LatentPredictor
from .vision import VisionEncoder


class E2EWAM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.vision_encoder = VisionEncoder(config["vision"])
        if config["vision"]["target_encoder"]:
            self.target_encoder = VisionEncoder(config["vision"]).requires_grad_(False)
        self.predictor = LatentPredictor(config)
        self.action_head = ActionExpert(config)

    @classmethod
    def from_pretrained(cls, folder, device="cpu"):
        """Load a local model directory without fetching external assets."""
        from .checkpoint import load_model

        return load_model(folder, device=device)

    @torch.inference_mode()
    def encode_images(self, images, return_mask=False):
        """Map uint8 RGB images to [B, 24, 24, 1408] features and optional patch validity."""
        from .processing import prepare_images

        device = next(self.vision_encoder.parameters()).device
        pixels, mask, _ = prepare_images(torch.as_tensor(images, device=device), "pretrain")
        features, _ = self.vision_encoder(pixels, mask, capture=False)
        return (features, mask) if return_mask else features

    @torch.no_grad()
    def update_ema(self, momentum):
        """Apply once per optimizer update with identical online and target sharding."""
        target = self.target_encoder.parameters()
        for current, average in zip(self.vision_encoder.parameters(), target, strict=True):
            average.mul_(momentum).add_(current, alpha=1 - momentum)

    @torch.no_grad()
    def _targets(self, pixels, patch_mask):
        features, _ = self.target_encoder(pixels.flatten(0, 1), patch_mask.flatten(0, 1), capture=False)
        features = F.layer_norm(features, (features.shape[-1],), eps=1e-6)
        return features.view(*patch_mask.shape, -1).masked_fill(~patch_mask[..., None], 0)

    def forward(
        self,
        *,
        pixels,
        patch_mask,
        view_masks,
        loss_config,
        actions,
        action_mask,
        action_valid,
        domain_ids,
        fps,
        proprio,
        state_scale,
        text,
        text_mask,
        state_noise_std=0.0,
    ):
        """Fine-tune from five RGB frames, 16 action targets and one state per example."""
        visual_cfg = loss_config["visual"]
        action_cfg = loss_config["action"]
        current, levels = self.vision_encoder(pixels[:, 0], patch_mask[:, 0])
        target = self._targets(pixels, patch_mask)
        future, visual_time = losses.visual_flow(
            target[:, 1:], patch_mask[:, 1:], visual_cfg["time_shift"]
        )
        valid = action_valid & action_mask[:, None]
        velocity, history = self.predictor(
            torch.cat([current[:, None], future], dim=1),
            patch_mask,
            text,
            text_mask,
            fps,
            timestep=visual_time,
            actions=actions,
            action_valid=valid,
            domain_ids=domain_ids,
        )
        patches = losses.supervised_patches(target, patch_mask, view_masks, **visual_cfg["static_mask"])
        visual = losses.visual_loss(
            velocity, future, visual_time, target[:, 1:], patches, visual_cfg["dct_weights"]
        )

        noisy, action_time, expected = losses.action_flow(
            actions, action_mask, valid, action_cfg["time_beta"], action_cfg["min_time"]
        )
        if self.training and state_noise_std:
            state = proprio.float()
            proprio = (state + torch.randn_like(state) * state_noise_std).to(proprio.dtype)
        caches = self.action_head.image_context(levels, fps) + history
        prediction = self.action_head(
            noisy,
            action_time,
            text,
            text_mask,
            domain_ids,
            fps,
            proprio,
            caches,
            patch_mask[:, 0],
            state_scale,
        )
        action = losses.action_loss(prediction, expected, valid)
        total = visual_cfg["weight"] * visual + action_cfg["weight"] * action
        return {"loss": total, "visual_loss": visual, "action_loss": action}

    @torch.inference_mode()
    def sample_actions(
        self,
        *,
        pixels,
        patch_mask,
        text,
        text_mask,
        domain_ids,
        action_mask,
        fps,
        proprio,
        noise,
        steps=20,
    ):
        """Integrate one normalized action chunk, reusing all visual context."""
        current, levels = self.vision_encoder(pixels, patch_mask)
        _, history = self.predictor(current[:, None], patch_mask[:, None], text, text_mask, fps)
        caches = self.action_head.image_context(levels, fps) + history

        inactive = ~action_mask[:, None]
        actions = noise.to(current).masked_fill(inactive, 0)
        grid = torch.linspace(1, 0, steps + 1, device=actions.device)
        for t, delta in zip(grid[:-1] * 1000, grid.diff(), strict=True):
            velocity = self.action_head(
                actions,
                t.expand(len(actions)),
                text,
                text_mask,
                domain_ids,
                fps,
                proprio,
                caches,
                patch_mask,
            )
            actions = (actions + delta * velocity).masked_fill(inactive, 0)
        return actions
