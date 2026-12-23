"""Patient-conditioned external mutation evidence shared by V6 and V6.1.

Evidence follows the mutation modality's real missingness and random dropout.
It never creates a fifth global modality or mixes mutation with RNA pathways.
"""
from __future__ import annotations

import torch
from torch import nn


class MutationEvidenceMixin:
    def init_external_evidence(self, gene_matrix: torch.Tensor, hook_module: nn.Module) -> None:
        if gene_matrix.ndim != 2 or gene_matrix.numel() == 0:
            raise ValueError("Expected a nonempty [genes, evidence_dim] matrix")
        if not torch.isfinite(gene_matrix).all() or not gene_matrix.abs().any():
            raise ValueError("External evidence is missing or invalid; refusing silent fallback")
        matrix = gene_matrix.detach().float().contiguous()
        self.register_buffer("external_gene_matrix", matrix)
        self.register_buffer("external_gene_supported", matrix.abs().sum(-1).gt(0))
        dimension = matrix.size(1)
        hidden = self.hidden_size
        self.external_delta = nn.Linear(dimension, hidden, bias=False)
        self.external_gate = nn.Linear(hidden + dimension, 1)
        nn.init.constant_(self.external_gate.bias, -2.0)
        self.head_joint_external = nn.Linear(dimension, 1, bias=False)
        nn.init.zeros_(self.head_joint_external.weight)
        self.external_enabled = True
        self._external_context = None
        self._external_drop_mask = None
        hook_module.register_forward_hook(self._external_hook)

    def _modality_dropout(self, *args, **kwargs):
        result = super()._modality_dropout(*args, **kwargs)
        mask = result[-1]
        if mask.ndim != 2 or mask.size(1) != 4:
            raise RuntimeError("Expected four-modality dropout mask")
        # Both backbones order modalities as text, WSI, mutation, RNA.
        self._external_drop_mask = mask[:, 2]
        return result

    def _retrieve_external(self, mutation_status: torch.Tensor) -> torch.Tensor:
        if mutation_status.ndim != 2 or mutation_status.size(1) != self.external_gene_matrix.size(0):
            raise ValueError(
                f"Mutation gene order/shape mismatch: got {tuple(mutation_status.shape)}, "
                f"expected second dimension {self.external_gene_matrix.size(0)}"
            )
        weights = mutation_status.gt(0).to(dtype=self.external_gene_matrix.dtype)
        weights = weights * self.external_gene_supported.to(dtype=weights.dtype)
        count = weights.sum(-1, keepdim=True)
        evidence = weights @ self.external_gene_matrix
        evidence = evidence / count.clamp_min(1)
        if not self.external_enabled:
            evidence = torch.zeros_like(evidence)
        return evidence

    def _external_hook(self, _module: nn.Module, _inputs: tuple, output: torch.Tensor) -> torch.Tensor:
        evidence = self._external_context
        if evidence is None:
            raise RuntimeError("External evidence context not set before mutation encoder")
        e = evidence.to(device=output.device, dtype=self.external_delta.weight.dtype)
        z = output.to(dtype=self.external_gate.weight.dtype)
        gate = torch.sigmoid(self.external_gate(torch.cat([z, e], dim=-1)))
        delta = self.external_delta(e) * gate
        return output + (float(getattr(self, "external_residual_scale", 0.1)) * delta).to(dtype=output.dtype)

    def _forward_with_external(
        self,
        base_forward,
        mutation_status: torch.Tensor,
        cox_loss,
        rank_loss,
        *args,
        **kwargs,
    ):
        evidence = self._retrieve_external(mutation_status)
        if self._external_context is not None:
            raise RuntimeError("Nested model forwards are unsupported")
        self._external_context = evidence
        self._external_drop_mask = None
        try:
            result = base_forward(*args, **kwargs)
        finally:
            self._external_context = None
        if kwargs.get("task", "prognosis") != "prognosis":
            self._external_drop_mask = None
            return result
        visible_evidence = evidence
        if self._external_drop_mask is not None:
            visible_evidence = evidence.masked_fill(self._external_drop_mask.unsqueeze(-1), 0)
        self._external_drop_mask = None
        score = self.head_joint_external(
            visible_evidence.to(dtype=self.head_joint_external.weight.dtype)
        ).squeeze(-1)
        if isinstance(result, tuple):
            base_loss, base_risk = result
        else:
            base_loss, base_risk = None, result
        new_risk = base_risk + float(getattr(self, "external_risk_scale", 0.1)) * score.to(dtype=base_risk.dtype)
        if base_loss is None:
            return new_risk
        time, event = kwargs["surv_time"], kwargs["surv_event"]
        new_loss = (
            base_loss
            + cox_loss(new_risk, time, event) - cox_loss(base_risk, time, event)
            + float(getattr(self, "external_rank_weight", 0.05)) * (
                rank_loss(new_risk, time, event, margin=0.5)
                - rank_loss(base_risk, time, event, margin=0.5)
            )
        )
        return new_loss, new_risk
