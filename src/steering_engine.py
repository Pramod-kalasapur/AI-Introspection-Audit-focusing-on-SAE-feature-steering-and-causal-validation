"""
Steering Engine — fixed
"""

import torch
from typing import Callable, Tuple
from colorama import Fore, Style
import logging

logger = logging.getLogger(__name__)


class SteeringEngine:

    def __init__(self, model, sae, target_layer: int = 6):
        self.model        = model
        self.sae          = sae
        self.target_layer = target_layer
        self.hook_point   = f"blocks.{target_layer}.hook_resid_pre"
        self._cache: dict = {}

    def get_steering_vector(self, feature_id: int) -> torch.Tensor:
        if feature_id not in self._cache:
            self._cache[feature_id] = (
                self.sae.W_dec[feature_id].detach().clone()
            )
        return self._cache[feature_id]

    def _make_hook(self, vector: torch.Tensor, strength: float) -> Callable:
        def hook_fn(activations, hook):
            vec = vector.to(activations.device, activations.dtype)
            return activations + (strength * vec)
        return hook_fn

    def steer_generation(self, prompt, feature_id, strength,
                         max_tokens=80, temperature=0.7):
        vector  = self.get_steering_vector(feature_id)
        hook_fn = self._make_hook(vector, strength)
        with self.model.hooks(fwd_hooks=[(self.hook_point, hook_fn)]):
            output = self.model.generate(
                prompt, max_new_tokens=max_tokens,
                temperature=temperature,
            )
        return output

    def baseline_generation(self, prompt, max_tokens=80,
                            temperature=0.7):
        return self.model.generate(
            prompt, max_new_tokens=max_tokens,
            temperature=temperature,
        )