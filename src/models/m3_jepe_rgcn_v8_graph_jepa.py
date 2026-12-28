"""Stable V8 patient-graph JEPA built on the V7.1 OPF backbone."""
from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from src.models.m3_jepe_rgcn_v7_1_opf_external import OncoJEPA as V71OncoJEPA


class PatientRelationGraphConv(nn.Module):
    """Relation-specific message passing with a conservative residual gate."""

    def __init__(
        self,
        hidden_size: int,
        num_relations: int,
        dropout: float,
        init_gain: float = 0.5,
        residual_gate_logit: float = -2.0,
    ) -> None:
        super().__init__()
        self.rel_linears = nn.ModuleList(
            [nn.Linear(hidden_size, hidden_size, bias=False) for _ in range(num_relations)]
        )
        self.self_linear = nn.Linear(hidden_size, hidden_size, bias=False)
        self.norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.gate_logit = nn.Parameter(torch.tensor(residual_gate_logit, dtype=torch.float32))
        for linear in (*self.rel_linears, self.self_linear):
            nn.init.xavier_uniform_(linear.weight, gain=init_gain)

    def forward(
        self,
        x: torch.Tensor,
        available: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
    ) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError("patient graph features must have shape [batch, nodes, hidden]")
        if available.shape != x.shape[:2]:
            raise ValueError("patient graph availability must have shape [batch, nodes]")

        available = available.to(device=x.device, dtype=torch.bool)
        batch_size, num_nodes, _ = x.shape
        out = self.self_linear(x)
        degree = x.new_zeros(batch_size, num_nodes)
        for relation_id, relation_linear in enumerate(self.rel_linears):
            relation_edges = edge_type.eq(relation_id)
            if not bool(relation_edges.any()):
                continue
            source = edge_index[0, relation_edges]
            destination = edge_index[1, relation_edges]
            source_available = available.index_select(1, source).to(dtype=x.dtype)
            messages = relation_linear(x.index_select(1, source))
            messages = messages * source_available.unsqueeze(-1)
            out = out.index_add(1, destination, messages.to(dtype=out.dtype))
            degree = degree.index_add(1, destination, source_available)

        out = out / (degree.unsqueeze(-1) + 1.0)
        gate = torch.sigmoid(self.gate_logit).to(dtype=x.dtype)
        updated = self.norm(x + gate * self.dropout(F.gelu(out)))
        return torch.where(available.unsqueeze(-1), updated, torch.zeros_like(updated))


class SevenNodePatientGraph(nn.Module):
    """One patient node and six observed or derived patient-modality nodes."""

    LEGACY_SEQUENCE_LENGTH = 15
    NUM_RELATIONS = 6

    def __init__(
        self,
        hidden_size: int,
        dropout: float,
        num_layers: int,
        learn_patient_seed: bool,
        init_gain: float = 0.5,
        residual_gate_logit: float = -2.0,
        patient_seed_std: float = 0.01,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("patient graph must contain at least one message-passing layer")
        self.learn_patient_seed = learn_patient_seed
        if learn_patient_seed:
            self.patient_seed = nn.Parameter(torch.empty(1, 1, hidden_size))
            nn.init.normal_(self.patient_seed, std=patient_seed_std)
        else:
            self.register_parameter("patient_seed", None)

        edge_index = torch.tensor(
            [[1, 2, 3, 4, 5, 6, 0, 0, 0, 0, 0, 0, 5, 2, 6, 4],
             [0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 2, 5, 4, 6]],
            dtype=torch.long,
        )
        edge_type = torch.tensor(
            [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 3, 4, 5],
            dtype=torch.long,
        )
        self.register_buffer("edge_index", edge_index)
        self.register_buffer("edge_type", edge_type)
        self.layers = nn.ModuleList(
            [
                PatientRelationGraphConv(
                    hidden_size,
                    self.NUM_RELATIONS,
                    dropout,
                    init_gain=init_gain,
                    residual_gate_logit=residual_gate_logit,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(
        self,
        sequence: torch.Tensor,
        node_available: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if sequence.ndim != 3 or sequence.size(1) != self.LEGACY_SEQUENCE_LENGTH:
            raise ValueError("V8 expects the parent compatibility sequence [batch, 15, hidden]")
        batch_size = sequence.size(0)
        if node_available is None:
            node_available = torch.ones(
                batch_size,
                self.LEGACY_SEQUENCE_LENGTH,
                device=sequence.device,
                dtype=torch.bool,
            )
        if node_available.shape != sequence.shape[:2]:
            raise ValueError("node_available must match the parent compatibility sequence")

        # V8.3 uses four modality vectors and two local graph summaries.
        # Slots 13 and 14 hold pooled patch and pathway features, respectively.
        real_nodes = sequence[:, 9:15, :]
        real_available = node_available[:, 9:15].to(device=sequence.device, dtype=torch.bool)
        if self.learn_patient_seed:
            patient = self.patient_seed.to(dtype=sequence.dtype).expand(batch_size, -1, -1)
        else:
            patient = sequence[:, 1:2, :]
        semantic_nodes = torch.cat([patient, real_nodes], dim=1)
        semantic_available = torch.cat(
            [
                torch.ones(batch_size, 1, device=sequence.device, dtype=torch.bool),
                real_available,
            ],
            dim=1,
        )
        for layer in self.layers:
            semantic_nodes = layer(
                semantic_nodes,
                semantic_available,
                self.edge_index,
                self.edge_type,
            )

        compatible = sequence.new_zeros(sequence.shape)
        compatible[:, 0:1, :] = semantic_nodes[:, 0:1, :]
        compatible[:, 1:8, :] = semantic_nodes
        compatible[:, 8:9, :] = semantic_nodes[:, 0:1, :]
        compatible[:, 9:15, :] = semantic_nodes[:, 1:, :]
        return compatible


class GraphNodePredictor(nn.Module):
    """Maps contextual graph states to masked-node target states."""

    def __init__(self, hidden_size: int, dropout: float, init_gain: float = 0.5) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, hidden_size),
        )
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight, gain=init_gain)
                nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class OncoJEPA(V71OncoJEPA):
    """V7.1 OPF with masked semantic-node prediction on the patient graph."""

    DEFAULT_TARGET_NODES = (1, 2, 3, 4, 5, 6)

    def __init__(
        self,
        *args: Any,
        evidence_gene_matrix: torch.Tensor,
        opf_config: dict | None = None,
        graph_jepa_config: dict | None = None,
        ablate_pathology: bool = False,
        ablate_transcriptome: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            *args,
            evidence_gene_matrix=evidence_gene_matrix,
            opf_config=opf_config,
            **kwargs,
        )
        self.ablate_pathology = bool(ablate_pathology)
        self.ablate_transcriptome = bool(ablate_transcriptome)
        cfg = dict(graph_jepa_config or {})
        # Keep batch size >= 2; recompute MedGemma activations in backward.
        if bool(cfg.get("text_gradient_checkpointing", False)):
            if self.text_model is None:
                raise RuntimeError("text gradient checkpointing requires a text model")
            self.text_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        self.external_residual_scale = float(cfg.get("external_residual_scale", 0.1))
        self.external_risk_scale = float(cfg.get("external_risk_scale", 0.1))
        self.external_rank_weight = float(cfg.get("external_rank_weight", 0.05))
        if "external_gate_bias" in cfg:
            nn.init.constant_(self.external_gate.bias, float(cfg["external_gate_bias"]))
        if "external_delta_gain" in cfg:
            nn.init.xavier_uniform_(self.external_delta.weight, gain=float(cfg["external_delta_gain"]))
        external_head_std = float(cfg.get("external_head_std", 0.0))
        if external_head_std > 0:
            nn.init.normal_(self.head_joint_external.weight, mean=0.0, std=external_head_std)
        graph_layers = int(cfg.get("graph_layers", 2))
        graph_dropout = float(cfg.get("graph_dropout", 0.05))
        init_gain = float(cfg.get("init_gain", 0.5))
        residual_gate_logit = float(cfg.get("residual_gate_logit", -2.0))
        patient_seed_std = float(cfg.get("patient_seed_std", 0.01))
        graph_kwargs = dict(
            init_gain=init_gain,
            residual_gate_logit=residual_gate_logit,
            patient_seed_std=patient_seed_std,
        )
        self.fusion_layer_0 = SevenNodePatientGraph(
            self.hidden_size,
            graph_dropout,
            graph_layers,
            learn_patient_seed=True,
            **graph_kwargs,
        )
        self.fusion_layer_1 = SevenNodePatientGraph(
            self.hidden_size,
            graph_dropout,
            graph_layers,
            learn_patient_seed=False,
            **graph_kwargs,
        )

        node_ids = tuple(cfg.get("target_node_ids", self.DEFAULT_TARGET_NODES))
        if not node_ids or len(set(node_ids)) != len(node_ids):
            raise ValueError("graph_jepa.target_node_ids must be non-empty and unique")
        if min(node_ids) < 1 or max(node_ids) > 6:
            raise ValueError("V8 graph-JEPA target nodes must use semantic IDs 1--6")
        self.graph_jepa_mask_ratio = float(cfg.get("mask_ratio", 0.20))
        self.graph_jepa_weight = float(cfg.get("loss_weight", 0.25))
        self.graph_jepa_ema = float(cfg.get("ema_momentum", 0.99))
        self.graph_jepa_variance_weight = float(cfg.get("variance_weight", 0.02))
        self.graph_jepa_variance_target = float(cfg.get("variance_target", 1.0))
        if not 0.0 < self.graph_jepa_mask_ratio < 1.0:
            raise ValueError("graph_jepa.mask_ratio must be in (0, 1)")
        if not 0.0 <= self.graph_jepa_ema < 1.0:
            raise ValueError("graph_jepa.ema_momentum must be in [0, 1)")

        self.register_buffer("graph_jepa_node_ids", torch.tensor(node_ids, dtype=torch.long))
        self.register_buffer(
            "graph_jepa_legacy_node_ids",
            torch.tensor([8 + node_id for node_id in node_ids], dtype=torch.long),
        )
        self.graph_mask_tokens = nn.Parameter(torch.empty(len(node_ids), self.hidden_size))
        self.graph_node_type = nn.Embedding(len(node_ids), self.hidden_size)
        self.graph_predictor = GraphNodePredictor(
            self.hidden_size,
            dropout=graph_dropout,
            init_gain=init_gain,
        )
        nn.init.normal_(self.graph_mask_tokens, mean=0.0, std=patient_seed_std)
        nn.init.normal_(self.graph_node_type.weight, mean=0.0, std=patient_seed_std)

        self.target_fusion_layer_0 = copy.deepcopy(self.fusion_layer_0)
        self.target_fusion_layer_1 = copy.deepcopy(self.fusion_layer_1)
        self._freeze_target_encoder()
        self._graph_jepa_active = False
        self._graph_jepa_mask: torch.Tensor | None = None
        self._graph_jepa_available: torch.Tensor | None = None
        self._teacher_graph_nodes: torch.Tensor | None = None
        self._student_graph_nodes: torch.Tensor | None = None
        self.last_graph_jepa_loss: torch.Tensor | None = None
        self.last_graph_jepa_masked_nodes = 0
        self._pre_hook_handle = self.fusion_layer_0.register_forward_pre_hook(
            self._student_graph_pre_hook,
            with_kwargs=True,
        )
        self._post_hook_handle = self.fusion_layer_1.register_forward_hook(
            self._student_graph_post_hook
        )

    def _freeze_target_encoder(self) -> None:
        for module in (self.target_fusion_layer_0, self.target_fusion_layer_1):
            module.eval()
            for parameter in module.parameters():
                parameter.requires_grad_(False)

    @torch.no_grad()
    def _update_target_encoder(self) -> None:
        for target, source in (
            (self.target_fusion_layer_0, self.fusion_layer_0),
            (self.target_fusion_layer_1, self.fusion_layer_1),
        ):
            for target_param, source_param in zip(target.parameters(), source.parameters()):
                target_param.lerp_(
                    source_param.detach().to(dtype=target_param.dtype),
                    1.0 - self.graph_jepa_ema,
                )
            for target_buffer, source_buffer in zip(target.buffers(), source.buffers()):
                target_buffer.copy_(source_buffer.detach())

    def train(self, mode: bool = True):
        super().train(mode)
        self.target_fusion_layer_0.eval()
        self.target_fusion_layer_1.eval()
        return self

    def _sample_mask(self, available: torch.Tensor) -> torch.Tensor:
        ids = self.graph_jepa_legacy_node_ids.to(available.device)
        eligible = available.index_select(1, ids).bool()
        sampled = torch.rand(eligible.shape, device=available.device) < self.graph_jepa_mask_ratio
        sampled &= eligible
        needs_one = eligible.any(dim=1) & ~sampled.any(dim=1)
        if needs_one.any():
            choices = torch.rand(eligible.shape, device=available.device)
            choices = choices.masked_fill(~eligible, -1.0)
            picked = choices.argmax(dim=1)
            sampled[needs_one, picked[needs_one]] = True
        full_mask = torch.zeros_like(available, dtype=torch.bool)
        full_mask[:, ids] = sampled
        return full_mask

    @staticmethod
    def _resolve_available(
        x: torch.Tensor,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> torch.Tensor:
        available = kwargs.get("node_available")
        if available is None and len(args) > 1:
            available = args[1]
        if available is None:
            available = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        if available.shape != x.shape[:2]:
            raise ValueError("R-GCN node_available shape must match [batch, nodes]")
        return available.bool()

    def _student_graph_pre_hook(
        self,
        _module: nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ):
        if not self._graph_jepa_active:
            return None
        x = args[0]
        available = self._resolve_available(x, args, kwargs)
        if x.ndim != 3 or x.size(1) != 15:
            raise ValueError("V8 Graph-JEPA expects the parent 15-node patient graph")
        self._graph_jepa_available = available
        self._graph_jepa_mask = self._sample_mask(available)
        with torch.no_grad():
            self.target_fusion_layer_0.eval()
            self.target_fusion_layer_1.eval()
            target_h = self.target_fusion_layer_0(x.detach(), available)
            self._teacher_graph_nodes = self.target_fusion_layer_1(target_h, available).detach()

        ids = self.graph_jepa_legacy_node_ids.to(x.device)
        mask = self._graph_jepa_mask.index_select(1, ids)
        tokens = self.graph_mask_tokens.to(dtype=x.dtype).unsqueeze(0).expand(x.size(0), -1, -1)
        # The teacher encodes x before this mask. The student keeps the graph
        # and receives a learned token at each selected semantic node.
        masked_x = x.clone()
        old = x.index_select(1, ids)
        masked_x[:, ids, :] = torch.where(mask.unsqueeze(-1), tokens, old)
        return (masked_x, *args[1:]), kwargs

    def _student_graph_post_hook(
        self,
        _module: nn.Module,
        _args: tuple[Any, ...],
        output: torch.Tensor,
    ) -> None:
        if self._graph_jepa_active:
            self._student_graph_nodes = output

    def _graph_jepa_loss(self, reference: torch.Tensor) -> torch.Tensor:
        if (
            self._teacher_graph_nodes is None
            or self._student_graph_nodes is None
            or self._graph_jepa_mask is None
            or self._graph_jepa_available is None
        ):
            raise RuntimeError("V8 graph-JEPA hooks did not capture both graph encoders")
        ids = self.graph_jepa_legacy_node_ids.to(reference.device)
        masked = self._graph_jepa_mask.index_select(1, ids)
        available = self._graph_jepa_available.index_select(1, ids)
        # V8.3 scores only available semantic nodes masked in the student.
        # The manuscript's shared-node loss instead matches individual nodes
        # by identity and scores those still visible in both views (Omega).
        valid = masked & available
        self.last_graph_jepa_masked_nodes = int(valid.sum().detach().cpu())
        if not valid.any():
            return reference.sum() * 0.0
        node_type = self.graph_node_type.weight.to(dtype=self._student_graph_nodes.dtype)
        student = self._student_graph_nodes.index_select(1, ids) + node_type.unsqueeze(0)
        prediction = self.graph_predictor(student)
        target = self._teacher_graph_nodes.index_select(1, ids).to(dtype=prediction.dtype)
        pred_valid = F.normalize(prediction[valid].float(), dim=-1)
        target_valid = F.normalize(target[valid].float(), dim=-1)
        predictive_loss = (pred_valid - target_valid).square().mean()
        if pred_valid.size(0) < 2:
            variance_loss = predictive_loss * 0.0
        else:
            std = torch.sqrt(pred_valid.var(dim=0, unbiased=False) + 1e-4).mean()
            variance_loss = F.relu(self.graph_jepa_variance_target - std).square()
        return predictive_loss + self.graph_jepa_variance_weight * variance_loss

    def forward(self, *args: Any, **kwargs: Any):
        task = kwargs.get("task", "prognosis")
        if self.ablate_pathology and kwargs.get("path_features") is not None:
            kwargs["path_features"] = torch.zeros_like(kwargs["path_features"])
        if self.ablate_transcriptome and kwargs.get("tran_features") is not None:
            kwargs["tran_features"] = torch.zeros_like(kwargs["tran_features"])
        if task != "align" or self.graph_jepa_weight <= 0.0:
            self._graph_jepa_active = False
            return super().forward(*args, **kwargs)
        if self.training:
            self._update_target_encoder()
        self._graph_jepa_active = True
        self._graph_jepa_mask = None
        self._teacher_graph_nodes = None
        self._student_graph_nodes = None
        try:
            parent_loss = super().forward(*args, **kwargs)
            graph_loss = self._graph_jepa_loss(parent_loss)
            self.last_graph_jepa_loss = graph_loss.detach()
            return parent_loss + self.graph_jepa_weight * graph_loss
        finally:
            self._graph_jepa_active = False


def init_m3jepa(
    *args: Any,
    evidence_gene_matrix: torch.Tensor,
    opf_config: dict | None = None,
    graph_jepa_config: dict | None = None,
    **kwargs: Any,
) -> OncoJEPA:
    return OncoJEPA(
        *args,
        evidence_gene_matrix=evidence_gene_matrix,
        opf_config=opf_config,
        graph_jepa_config=graph_jepa_config,
        **kwargs,
    )
