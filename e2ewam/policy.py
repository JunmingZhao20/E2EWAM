"""Predict absolute targets for one control chunk."""

import json
from pathlib import Path

import numpy as np
import torch

from .checkpoint import load_model
from .processing import Processor, prepare_images
from .text import TextEncoder


class _Policy:
    @classmethod
    def from_pretrained(cls, folder, *, text_dir, device="cpu"):
        return cls(Path(folder), text_dir, torch.device(device))

    def __init__(self, folder, text_dir, device):
        self.device = device
        self.model = load_model(folder, device=device)
        if self.model.config["variant"] != self.task:
            raise ValueError(f"{type(self).__name__} requires a {self.task} checkpoint.")
        self.processor = Processor(self.task, folder)
        self.config = json.loads((folder / "inference_config.json").read_text())
        self.encoder = TextEncoder(text_dir, self.model.config["text"]["readout_layer"], device)
        self._prompt = None
        self.reset()

    def reset(self):
        """Begin an episode with the configured action noise seed."""
        self._step = 0

    @torch.inference_mode()
    def predict_action(self, images, state, instruction, *, seed=None):
        """Take RGB uint8 views [V,H,W,3], a raw state vector and one instruction."""
        rgb = torch.as_tensor(np.ascontiguousarray(images), device=self.device)
        if self.task == "libero":
            rgb = rgb.flip(1)
        pixels, valid, _ = prepare_images(rgb[None].float() / 255, self.task)
        state = torch.as_tensor(state, device=self.device, dtype=torch.float32)[None]
        if instruction != self._prompt:
            self._context, self._mask = self.encoder([instruction])
            self._prompt = instruction

        index = self.config["seed"] + self._step if seed is None else seed
        generator = torch.Generator(device=self.device).manual_seed(index)
        noise = torch.randn(
            1,
            self.model.config["chunk_size"],
            self.model.config["action_dim"],
            generator=generator,
            device=self.device,
        )
        conditions = self.processor.conditions(state)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            actions = self.model.sample_actions(
                pixels=pixels,
                patch_mask=valid,
                text=self._context,
                text_mask=self._mask,
                noise=noise,
                steps=self.config["denoise_steps"],
                **conditions,
            )
        self._step += 1
        return self.processor.decode(actions, state)[0].cpu().numpy()


class LIBEROPolicy(_Policy):
    """Input agent and wrist views. Return [16, 8] xyz, xyzw and gripper openness."""

    task = "libero"


class RoboTwinPolicy(_Policy):
    """Input head, left and right wrist views. Return [16, 14] joint and gripper goals."""

    task = "robotwin"
