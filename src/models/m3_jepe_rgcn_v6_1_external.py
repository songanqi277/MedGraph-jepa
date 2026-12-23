"""V6.1: V5.1 mutation PPI, WSI/RNA local nodes and external evidence.

Mutation remains a separate modality from the RNA pathway graph.
"""
from __future__ import annotations

import torch
from src.models.external_evidence_v6 import MutationEvidenceMixin
from src.models.m3_jepe_rgcn_v5_1_local import (
    OncoJEPA as V51OncoJEPA,
    deepsurv_cox_loss,
    pairwise_ranking_loss,
)


class OncoJEPA(MutationEvidenceMixin, V51OncoJEPA):
    def __init__(self, *args, evidence_gene_matrix: torch.Tensor, **kwargs):
        super().__init__(*args, **kwargs)
        self.init_external_evidence(evidence_gene_matrix, self.mutation_encoder)

    def forward(self, *args, **kwargs):
        graph_x = kwargs.get("mutation_graph_x")
        available = kwargs.get("mutation_graph_available")
        expected_dim = self.mutation_encoder.feature_dim
        if graph_x is None or graph_x.ndim != 3 or graph_x.size(-1) != expected_dim:
            raise ValueError(
                f"V6.1 requires mutation_graph_x [B, genes, {expected_dim}]"
            )
        if available is None or available.ndim != 1 or available.size(0) != graph_x.size(0):
            raise ValueError("V6.1 requires mutation_graph_available [B]")
        # Channel 0 identifies altered genes only for external-evidence retrieval.
        # The configured graph channels remain the mutation encoder input.
        mutation_status = graph_x[..., 0] * available.to(graph_x.dtype).unsqueeze(-1)
        return self._forward_with_external(
            super().forward,
            mutation_status,
            deepsurv_cox_loss,
            pairwise_ranking_loss,
            *args,
            **kwargs,
        )


def init_m3jepa(*args, evidence_gene_matrix: torch.Tensor, **kwargs):
    return OncoJEPA(*args, evidence_gene_matrix=evidence_gene_matrix, **kwargs)
