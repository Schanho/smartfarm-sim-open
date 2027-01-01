"""Network of the policies in train.py: the MLP of rsl_rl whose normalised input is limited to +-LIMIT.

Load, bend, force and "detached" do not change until the first contact, so their running standard deviation is almost zero and the first touch would enter the network as 30 to 100 sigmas.
The limit sits in the normaliser, so it is also part of a policy exported with runner.export_policy_to_jit or export_policy_to_onnx."""
from __future__ import annotations

import torch
from rsl_rl.models import MLPModel
from rsl_rl.modules import EmpiricalNormalization

LIMIT = 5.0


class ClippedNormalization(EmpiricalNormalization):
    def __init__(self, shape, limit=LIMIT):
        super().__init__(shape); self.limit = limit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self._mean) / (self._std + self.eps)).clamp(-self.limit, self.limit)


class ClippedMLP(MLPModel):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        if self.obs_normalization:
            self.obs_normalizer = ClippedNormalization(self.obs_dim)
