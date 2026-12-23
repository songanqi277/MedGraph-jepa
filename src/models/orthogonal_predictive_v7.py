"""Strict orthogonal predictive factorization for V7 and V7.1.

JEPA-Anything-inspired adaptation: the existing full-modality target and
modality-dropped context define the predictive pair. Householder reflections
provide an exactly orthogonal learned analysis/synthesis map without a costly
per-step matrix pseudoinverse. This is the paper's strict-decomposition variant,
not a claim that this code reproduces its EMA-target experimental protocol.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


class OrthogonalPredictiveFactorizer(nn.Module):
    def __init__(
        self,
        dim: int,
        num_factors: int = 4,
        num_reflections: int = 16,
        predictor_hidden: int = 512,
        prediction_weight: float = 1.0,
        factor_activity_weight: float = 0.01,
        encoder_activity_weight: float = 0.01,
        factor_std_floor: float = 0.2,
        encoder_std_floor: float = 0.2,
    ):
        super().__init__()
        if dim <= 0 or num_factors < 2 or dim % num_factors:
            raise ValueError("dim must be positive and divisible by num_factors >= 2")
        if num_reflections < 1 or predictor_hidden < 1:
            raise ValueError("num_reflections and predictor_hidden must be positive")
        self.dim = dim
        self.num_factors = num_factors
        self.factor_dim = dim // num_factors
        self.prediction_weight = float(prediction_weight)
        self.factor_activity_weight = float(factor_activity_weight)
        self.encoder_activity_weight = float(encoder_activity_weight)
        self.factor_std_floor = float(factor_std_floor)
        self.encoder_std_floor = float(encoder_std_floor)

        # A product of Householder reflections is orthogonal at every update.
        self.reflection_vectors = nn.Parameter(
            torch.randn(num_reflections, dim) / math.sqrt(dim)
        )
        self.predictor_trunk = nn.Linear(dim, predictor_hidden)
        self.factor_predictors = nn.ModuleList(
            nn.Linear(predictor_hidden, self.factor_dim)
            for _ in range(num_factors)
        )

    def _reflections(self):
        return F.normalize(self.reflection_vectors.float(), dim=-1, eps=1e-8)

    def analyze(self, state: torch.Tensor) -> torch.Tensor:
        """Map [B,D] to K orthogonal coordinate blocks [B,K,D/K]."""
        if state.ndim != 2 or state.size(-1) != self.dim:
            raise ValueError(f"Expected [B,{self.dim}] state, got {tuple(state.shape)}")
        coordinates = state.float()
        for vector in self._reflections().unbind(0):
            coordinates = coordinates - 2.0 * (
                coordinates * vector
            ).sum(dim=-1, keepdim=True) * vector
        return coordinates.reshape(-1, self.num_factors, self.factor_dim)

    def synthesize(self, factors: torch.Tensor) -> torch.Tensor:
        """Invert the orthogonal map; exact for unmodified coordinates."""
        if factors.ndim != 3 or factors.shape[1:] != (
            self.num_factors, self.factor_dim
        ):
            raise ValueError("Expected [B,K,D/K] factor coordinates")
        state = factors.reshape(-1, self.dim).float()
        for vector in self._reflections().flip(0).unbind(0):
            state = state - 2.0 * (state * vector).sum(
                dim=-1, keepdim=True
            ) * vector
        return state

    def predict_factors(self, context: torch.Tensor) -> torch.Tensor:
        if context.ndim != 2 or context.size(-1) != self.dim:
            raise ValueError(f"Expected [B,{self.dim}] context")
        trunk = F.gelu(F.linear(
            context.float(),
            self.predictor_trunk.weight.float(),
            self.predictor_trunk.bias.float(),
        ))
        return torch.stack([
            F.linear(trunk, layer.weight.float(), layer.bias.float())
            for layer in self.factor_predictors
        ], dim=1)

    def predicted_state(self, context: torch.Tensor) -> torch.Tensor:
        return self.synthesize(self.predict_factors(context))

    def training_loss(
        self, context: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        if context.shape != target.shape:
            raise ValueError("Context and target embeddings must have equal shapes")
        # Stop gradient at the target state, but not at the learned basis.
        target_factors = self.analyze(target.detach())
        predicted_factors = self.predict_factors(context)
        prediction = F.mse_loss(predicted_factors, target_factors)

        # Factor activity trains the basis; encoder activity trains the context.
        factor_std = torch.sqrt(
            target_factors.var(dim=0, unbiased=False) + 1e-4
        )
        encoder_std = torch.sqrt(
            context.float().var(dim=0, unbiased=False) + 1e-4
        )
        factor_activity = F.relu(self.factor_std_floor - factor_std).mean()
        encoder_activity = F.relu(self.encoder_std_floor - encoder_std).mean()
        return (
            self.prediction_weight * prediction
            + self.factor_activity_weight * factor_activity
            + self.encoder_activity_weight * encoder_activity
        )


class OPFReadoutMixin:
    """Add OPF to an existing JEPA without editing its baseline model."""

    def setup_opf(self, config: dict | None = None) -> None:
        cfg = dict(config or {})
        self.opf_enabled = bool(cfg.pop("enabled", True))
        self.opf = OrthogonalPredictiveFactorizer(
            dim=self.hidden_size,
            **cfg,
        )

    def forward(self, *args, **kwargs):
        task = kwargs.get("task", "prognosis")
        if task not in ("align", "prognosis") or not self.opf_enabled:
            return super().forward(*args, **kwargs)

        observed = []

        def capture_and_transform(_module, _inputs, output):
            observed.append(output)
            if task == "prognosis":
                return self.opf.predicted_state(output).to(dtype=output.dtype)
            return None

        handle = self.norm_joint.register_forward_hook(capture_and_transform)
        try:
            result = super().forward(*args, **kwargs)
        finally:
            handle.remove()
        expected = 2 if task == "align" else 1
        if len(observed) != expected:
            raise RuntimeError(
                f"OPF expected {expected} fused states for {task}, got {len(observed)}"
            )
        if task == "align":
            target, context = observed
            return result + self.opf.training_loss(context, target).to(result.dtype)
        return result
