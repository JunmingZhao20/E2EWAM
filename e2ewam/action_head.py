"""Action velocity conditioned on language, robot state and visual context."""

import torch
from torch import nn

from .attention import (
    BodyLinear,
    FlowTransformer,
    RMSNorm,
    heads,
    rotary_actions,
    rotary_grid,
    rotate,
)


class ActionReadout(nn.Module):
    def __init__(self, width, action_dim, domains, eps):
        super().__init__()
        self.norm = nn.LayerNorm(width, eps=eps, elementwise_affine=False)
        self.modulation = nn.Parameter(torch.zeros(1, 2, width))
        self.proj = BodyLinear(width, action_dim, domains)

    def forward(self, x, time, domain_ids):
        shift, scale = (time[:, None] + self.modulation.to(time.dtype)).chunk(2, dim=1)
        x = self.norm(x) * (1 + scale) + shift
        return self.proj(x, domain_ids)


class ActionExpert(FlowTransformer):
    def __init__(self, config):
        spec = config["action_head"]
        super().__init__(spec, config["text"]["hidden_dim"])
        self.units = config["predictor"]["time_units_per_second"]
        dim, domains, eps = config["action_dim"], spec["domains"], spec["eps"]
        self.action_encoder = BodyLinear(dim, self.width, domains)
        self.head = ActionReadout(self.width, dim, domains, eps)

        vision_dim = config["vision"]["hidden_dim"]
        self.foundation_input_norms = nn.ModuleList()
        self.foundation_k_projections = nn.ModuleList()
        self.foundation_v_projections = nn.ModuleList()
        self.foundation_k_norms = nn.ModuleList()
        for _ in range(spec["vision_layers"]):
            self.foundation_input_norms.append(
                nn.LayerNorm(vision_dim, eps=eps, elementwise_affine=False)
            )
            self.foundation_k_projections.append(nn.Linear(vision_dim, self.inner))
            self.foundation_v_projections.append(nn.Linear(vision_dim, self.inner))
            self.foundation_k_norms.append(RMSNorm(self.inner, eps))
        self.state_modulation = None
        if config["state_dim"]:
            self.add_state(config["state_dim"])

    def add_state(self, dim):
        """Introduce proprioception without changing the initial policy output."""
        self.state_modulation = nn.Sequential(
            nn.Linear(dim, self.width), nn.SiLU(), nn.Linear(self.width, 6 * self.width)
        ).to(self.head.modulation)
        nn.init.zeros_(self.state_modulation[-1].weight)
        nn.init.zeros_(self.state_modulation[-1].bias)

    def image_context(self, features, fps):
        """Project the four visual residual streams once per observation."""
        _, height, width, _ = features[0].shape
        phase = rotary_grid(fps, self.units, 1, height, width)
        history = []
        for index, grid in enumerate(features):
            x = self.foundation_input_norms[index](grid.flatten(1, 2))
            key = self.foundation_k_norms[index](self.foundation_k_projections[index](x))
            value = self.foundation_v_projections[index](x)
            history.append((rotate(key, phase), heads(value)))
        return history

    def forward(
        self,
        actions,
        timestep,
        text,
        text_mask,
        domain_ids,
        fps,
        proprio,
        history,
        patch_mask,
        state_scale=None,
    ):
        x = self.action_encoder(actions, domain_ids)
        time, mod, context, lang_mask = self.condition(timestep.to(x.dtype), text.to(x.dtype), text_mask)
        if self.state_modulation is not None:
            state = self.state_modulation(proprio.to(x.dtype))
            if state_scale is not None:
                # Motion phase affects only the gradient of the state branch.
                scale = state_scale.to(state.dtype).reshape(-1, 1)
                state = state * scale + state.detach() * (1 - scale)
            mod = mod + state
        mod = mod.reshape(len(actions), 1, 6, self.width)

        # Each action can attend to all actions in the chunk and all visible patches.
        phase = rotary_actions(fps, self.units, actions.size(1))
        allowed = nn.functional.pad(patch_mask.flatten(1), (0, actions.size(1)), value=True)
        for block, prefix in zip(self.blocks, history, strict=True):
            x, _ = block(x, mod, phase, allowed[:, None, None], context, lang_mask, prefix)
        return self.head(x, time, domain_ids)
