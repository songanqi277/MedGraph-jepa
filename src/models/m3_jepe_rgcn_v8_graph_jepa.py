"""MedGraph-JEPA with shared-node prediction across two six-graph views.

OncoJEPA uses the patient token and every retained graph row. Both views
are constructed from the same ordered tensors, so (group, original index)
identifies the same node in each view. Missing and hidden graphs have no
incident edges in the context view. The loss covers only rows visible
in both views, including the patient token.
"""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from src.models.m3_jepe_rgcn_v5_1_local import deepsurv_cox_loss, pairwise_ranking_loss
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
            [
                nn.Linear(hidden_size, hidden_size, bias=False)
                for _ in range(num_relations)
            ]
        )
        self.self_linear = nn.Linear(hidden_size, hidden_size, bias=False)
        self.norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.gate_logit = nn.Parameter(
            torch.tensor(residual_gate_logit, dtype=torch.float32)
        )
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
            raise ValueError(
                "patient graph features must have shape [batch, nodes, hidden]"
            )
        if available.shape != x.shape[:2]:
            raise ValueError(
                "patient graph availability must have shape [batch, nodes]"
            )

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
    """Legacy V8 layer retained for initialization and older imports only."""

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
            raise ValueError(
                "patient graph must contain at least one message-passing layer"
            )
        self.learn_patient_seed = learn_patient_seed
        if learn_patient_seed:
            self.patient_seed = nn.Parameter(torch.empty(1, 1, hidden_size))
            nn.init.normal_(self.patient_seed, std=patient_seed_std)
        else:
            self.register_parameter("patient_seed", None)

        edge_index = torch.tensor(
            [
                [1, 2, 3, 4, 5, 6, 0, 0, 0, 0, 0, 0, 5, 2, 6, 4],
                [0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 2, 5, 4, 6],
            ],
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
            raise ValueError(
                "V8 expects the parent compatibility sequence [batch, 15, hidden]"
            )
        batch_size = sequence.size(0)
        if node_available is None:
            node_available = torch.ones(
                batch_size,
                self.LEGACY_SEQUENCE_LENGTH,
                device=sequence.device,
                dtype=torch.bool,
            )
        if node_available.shape != sequence.shape[:2]:
            raise ValueError(
                "node_available must match the parent compatibility sequence"
            )

        # This compatibility layout is never used by OncoJEPA.forward.
        real_nodes = sequence[:, 9:15, :]
        real_available = node_available[:, 9:15].to(
            device=sequence.device, dtype=torch.bool
        )
        if self.learn_patient_seed:
            patient = self.patient_seed.to(dtype=sequence.dtype).expand(
                batch_size, -1, -1
            )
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
    """Legacy predictor retained for checkpoint compatibility only."""

    def __init__(
        self, hidden_size: int, dropout: float, init_gain: float = 0.5
    ) -> None:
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


# Patient, clinical record, slide, genes, RNA profile, patches, pathways.
# Within each group the dataset's node order and edge endpoints are unchanged.
GROUPS = ("P", "C_G", "P_G", "M_G", "R_G", "P_L", "R_L")
MOD = (0, 1, 2, 3, 1, 3)  # six input graphs -> clinical, pathology, mutation, RNA


def join(parts, valid, hidden, edges, masks, row_mask=None):
    """Block adjacency per patient. A[dst,src] aggregates incoming messages."""
    b, _, _ = parts[0].shape
    sizes = [h.shape[1] for h in parts]
    device = valid.device
    n = sum(sizes)
    ids = torch.cat(
        [
            torch.full((k,), i, device=device, dtype=torch.long)
            for i, k in enumerate(sizes)
        ]
    )
    valid = valid & ~hidden
    ok = valid[:, ids]
    if row_mask is not None:
        ok = ok & row_mask
    x = torch.cat(parts, 1)
    # Preserve the training layout. Hidden slots are zeroed and disconnected
    # before message passing, so neither their tokens nor their edges contribute.
    x = torch.where(hidden[:, ids, None], masks[ids].unsqueeze(0).to(x.dtype), x)
    x = x.masked_fill(~ok[..., None], 0)
    bounds = [sum(sizes[:i]) for i in range(7)]
    A = torch.zeros((b, n, n), device=device, dtype=torch.float32)
    batch = torch.arange(b, device=device)[:, None]
    for i, e in zip((3, 5, 6), edges):
        if e.ndim == 2:
            e = e.unsqueeze(0).expand(b, -1, -1)
        if e.shape[:2] != (b, 2):
            raise ValueError("Expected [B,2,E] edges")
        src, dst = e.long().unbind(1)
        if (e < 0).any() or (e >= sizes[i]).any():
            raise ValueError(f"Invalid edge endpoint in {GROUPS[i]}")
        A[batch, dst + bounds[i], src + bounds[i]] = 1.0
    # A hidden graph carries no patient-specific adjacency, even for WSI.
    A *= ok[:, :, None] & ok[:, None, :]
    A = A / A.sum(-1, keepdim=True).clamp_min(1)
    link = torch.zeros_like(A)
    for g, l in ((2, 5), (4, 6)):
        gi, lo = bounds[g], bounds[l]
        link[:, gi, lo : lo + sizes[l]] = 1.0 / sizes[l]
        link[:, lo : lo + sizes[l], gi] = 1.0
    link *= ok[:, :, None] & ok[:, None, :]
    if row_mask is not None:
        link = link / link.sum(-1, keepdim=True).clamp_min(1e-12)
    # Every valid node connects bidirectionally with P. Equal incoming mass
    # per visible modality, split across its available graphs then nodes.
    mod = torch.tensor(MOD, device=device)
    num = (valid[:, 1:, None] * F.one_hot(mod, 4)[None]).float().sum(1)
    share = valid[:, 1:].float() / num[:, mod].clamp_min(1)
    share = torch.cat([torch.ones_like(share[:, :1]), share], 1)
    mass = (share / x.new_tensor(sizes, dtype=torch.float32))[..., ids]
    if row_mask is not None:
        counts = torch.stack([chunk.sum(1) for chunk in ok.split(sizes, dim=1)], dim=1)
        mass = (share / counts.clamp_min(1))[:, ids] * ok
    hub = torch.zeros_like(A)
    hub[:, 0, 1:] = mass[:, 1:] / mass[:, 1:].sum(1, keepdim=True).clamp_min(1)
    hub[:, 1:, 0] = ok[:, 1:].float()
    return x, (A, link, hub), ok, ids, mass, sizes


class Stage(nn.Module):
    def __init__(self, d, drop):
        super().__init__()
        self.self_map = nn.Linear(d, d)
        self.maps = nn.ModuleList(nn.Linear(d, d, bias=False) for _ in range(3))
        self.gate = nn.Parameter(torch.zeros(3, 7, d))
        self.dropout = nn.Dropout(drop)
        self.norm = nn.LayerNorm(d)

    def forward(self, x, adj, ok, ids):
        update = self.self_map(x)
        for a, w, g in zip(adj, self.maps, self.gate):
            # Different maps for internal, global-local, and patient edges.
            update = update + w(torch.bmm(a.to(x.dtype), x)) * torch.sigmoid(g[ids])
        y = self.norm((x + self.dropout(F.gelu(update))).to(self.norm.weight.dtype))
        return y.masked_fill(~ok[..., None], 0)


GRAPH_DEFAULTS = {
    "graph_layers": 2,
    "graph_dropout": 0.1,
    "mask_ratio": 0.35,
    "ema_momentum": 0.996,
}
OPF_DEFAULTS = {
    "enabled": True,
    "scope": "six_graph",
    "num_factors": 4,
    "num_reflections": 16,
    "predictor_hidden": 512,
    "prediction_weight": 1.0,
    "encoder_activity_weight": 0.01,
    "factor_activity_weight": 0.01,
    "encoder_std_floor": 0.2,
    "factor_std_floor": 0.2,
}


def row_validity(k, parts, edges, valid):
    """Optional padding for independent graph batches. Edges must skip padded rows."""
    keys = {
        3: "mutation_graph_node_mask",
        5: "path_local_node_mask",
        6: "tran_local_node_mask",
    }
    if not any(key in k for key in keys.values()):
        return None
    masks = [torch.ones(x.shape[:2], device=x.device, dtype=torch.bool) for x in parts]
    for (i, key), e in zip(keys.items(), edges):
        if key not in k:
            continue
        mask = k[key].bool()
        if mask.shape != masks[i].shape or (valid[:, i] & ~mask.any(1)).any():
            raise ValueError(
                f"Expected {key} shaped [B,N] with a row per available graph"
            )
        if e.ndim == 2:
            e = e.unsqueeze(0).expand(mask.size(0), -1, -1)
        if (valid[:, i, None] & ~mask.gather(1, e.flatten(1).long())).any():
            raise ValueError(f"Remove edges incident to padding in {key}")
        masks[i] = mask
    return torch.cat(masks, dim=1)


class SharedNodePrediction(nn.Module):
    """Project each row onto common orthogonal factors and predict its teacher state."""

    def __init__(self, d, cfg):
        super().__init__()
        self.cfg = cfg
        self.k = cfg["num_factors"]
        if self.k < 1 or d % self.k:
            raise ValueError("num_factors must divide the feature dimension")
        self.reflection_vectors = nn.Parameter(
            torch.randn(cfg["num_reflections"], d) / d**0.5
        )
        self.predictor = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(d // self.k, cfg["predictor_hidden"]),
                    nn.GELU(),
                    nn.Linear(cfg["predictor_hidden"], d // self.k),
                )
                for _ in range(self.k)
            ]
        )

    def basis(self):
        # Q=I-U^T V via successive reflections, represented explicitly.
        x = self.reflection_vectors.float()
        q = torch.eye(x.shape[1], device=x.device)
        for v in F.normalize(x, dim=-1).unbind():
            q = q - 2 * (q @ v)[:, None] * v[None, :]
        return q

    def forward(self, h, t, mask):
        with torch.autocast(h.device.type, enabled=False):
            q = self.basis()
            z = (h.float() @ q).unflatten(-1, (self.k, -1))
            goal = (t.detach().float() @ q.detach()).reshape_as(z)
        p = torch.stack(
            [
                head(x.to(head[0].weight.dtype))
                for head, x in zip(self.predictor, z.unbind(2))
            ],
            2,
        )
        # Squared error for each patient, summed only over the shared rows.
        # Each factor occupies d/K coordinates in an orthonormal basis. Dividing
        # by K after the mean restores the ambient-d normalization per factor.
        diff = (p.float() - goal.float()).masked_fill(~mask[:, :, None, None], 0)
        count = mask.sum(1).clamp_min(1).float()
        per_patient = diff.square().mean((2, 3)).sum(1) / count
        mse = (per_patient / self.k).mean()

        def penalty(y, floor):
            val = y[mask].float()
            if val.size(0) < 2:
                return y.sum() * 0
            return F.relu(floor - (val.var(0, unbiased=False) + 1e-4).sqrt()).mean()

        c = self.cfg
        loss = (
            mse * c["prediction_weight"]
            + c["factor_activity_weight"] * penalty(p, c["factor_std_floor"])
            + c["encoder_activity_weight"] * penalty(z, c["encoder_std_floor"])
        )
        return loss


class OncoJEPA(V71OncoJEPA):
    """Two relation-specific fusion stages and shared-node supervision."""

    DEFAULT_TARGET_NODES = (1, 2, 3, 4, 5, 6)

    def setup_opf(self, config=None):
        cfg = {**OPF_DEFAULTS, **(config or {})}
        if not cfg["enabled"] or cfg["scope"] != "six_graph":
            raise ValueError(
                "Shared-node prediction requires enabled six_graph factors"
            )
        # Replace the parent pooled readout. Keep the snapshot's opf parameter names.
        self.opf_enabled = False
        self.opf = SharedNodePrediction(self.hidden_size, cfg)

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
        cfg = {**GRAPH_DEFAULTS, **(graph_jepa_config or {})}
        if ablate_pathology or ablate_transcriptome:
            raise ValueError("Use the graph availability flags for missing inputs")
        if cfg["graph_layers"] != 2 or not (
            self.use_path_local and self.use_tran_local
        ):
            raise ValueError("Expected two fusion stages and both local graph encoders")
        if (
            tuple(cfg.get("target_node_ids", self.DEFAULT_TARGET_NODES))
            != self.DEFAULT_TARGET_NODES
        ):
            raise ValueError("Expected graph groups 1 through 6 in canonical order")
        # Optionally recompute MedGemma activations in backward.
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
            nn.init.xavier_uniform_(
                self.external_delta.weight, gain=float(cfg["external_delta_gain"])
            )
        external_head_std = float(cfg.get("external_head_std", 0.0))
        if external_head_std > 0:
            nn.init.normal_(
                self.head_joint_external.weight, mean=0.0, std=external_head_std
            )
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
        # The training snapshot inherited V8 initialization before replacing
        # both fusion layers. Preserve its seed sequence and checkpoint keys.
        # No compatibility layer runs in the forward pass.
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

        node_ids = self.DEFAULT_TARGET_NODES
        self.graph_jepa_mask_ratio = float(cfg["mask_ratio"])
        self.graph_jepa_ema = float(cfg["ema_momentum"])
        if not 0.0 < self.graph_jepa_mask_ratio < 1.0:
            raise ValueError("graph_jepa.mask_ratio must be in (0, 1)")
        if not 0.0 <= self.graph_jepa_ema < 1.0:
            raise ValueError("graph_jepa.ema_momentum must be in [0, 1)")

        self.register_buffer(
            "graph_jepa_node_ids", torch.tensor(node_ids, dtype=torch.long)
        )
        self.register_buffer(
            "graph_jepa_legacy_node_ids",
            torch.tensor([8 + node_id for node_id in node_ids], dtype=torch.long),
        )
        self.graph_mask_tokens = nn.Parameter(
            torch.empty(len(node_ids), self.hidden_size)
        )
        self.graph_node_type = nn.Embedding(len(node_ids), self.hidden_size)
        self.graph_predictor = GraphNodePredictor(
            self.hidden_size,
            dropout=graph_dropout,
            init_gain=init_gain,
        )
        nn.init.normal_(self.graph_mask_tokens, mean=0.0, std=patient_seed_std)
        nn.init.normal_(self.graph_node_type.weight, mean=0.0, std=patient_seed_std)

        self.last_graph_jepa_loss = None
        self.last_graph_jepa_masked_nodes = 0
        d = self.hidden_size
        self.fusion_layer_0 = Stage(d, graph_dropout)
        self.fusion_layer_1 = Stage(d, graph_dropout)
        self.target_fusion_layer_0 = copy.deepcopy(self.fusion_layer_0)
        self.target_fusion_layer_1 = copy.deepcopy(self.fusion_layer_1)
        self._freeze_target_encoder()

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
            for target_param, source_param in zip(
                target.parameters(), source.parameters()
            ):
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

    def encode(self, k):
        p, r = k["path_features"], k["tran_features"]
        m = k["mutation_graph_x"]
        b = m.shape[0]
        t = k["text_attention_mask"]
        c_ok = t.sum(1) > 0
        p_ok = p.abs().sum(1) >= 1e-6
        r_ok = r.abs().sum(1) >= 1e-6
        m_ok = k["mutation_graph_available"].bool().view(b)
        px, rx = k["path_local_x"], k["tran_local_x"]
        pl = k["path_local_available"].bool().view(b)
        rl = k["tran_local_available"].bool().view(b)
        valid = torch.stack([torch.ones_like(c_ok), c_ok, p_ok, m_ok, r_ok, pl, rl], 1)
        # One clinical graph per record. No token nodes or token chain.
        c = self.text_mask_token.expand(b, -1)
        if c_ok.any():
            out = self.text_model(
                input_ids=k["text_input_ids"],
                attention_mask=t,
                token_type_ids=k.get("text_token_type_ids"),
                output_hidden_states=False,
                use_cache=False,
            )[0]
            end = (t.sum(1).long() - 1).clamp_min(0)
            c = self.text_proj(out[torch.arange(b, device=t.device), end])
        c = c + self.text_type_emb
        pg = self.path_proj(self._safe_bn(self.path_bn, p, ~p_ok)) + self.path_type_emb
        rg = self.tran_proj(self._safe_bn(self.tran_bn, r, ~r_ok)) + self.tran_type_emb
        edges = (
            k["mutation_graph_edge_index"],
            k["path_local_edge_index"],
            k["tran_local_edge_index"],
        )
        # Preserve each gene, patch and pathway through both fusion stages.

        def graph(enc, x, e, typ, scale):
            h = enc.input_proj(x)
            h = enc.gcn_2(enc.gcn_1(h, e), e)
            return (enc.output_norm(h.to(enc.output_norm.weight.dtype)) + typ) * scale

        pat = graph(
            self.path_local_encoder,
            px.float(),
            edges[1],
            self.path_local_type_emb,
            self.scale_path_local,
        )
        rna = graph(
            self.tran_local_encoder,
            rx,
            edges[2],
            self.tran_local_type_emb,
            self.scale_tran_local,
        )
        enc = self.mutation_encoder
        idx = torch.arange(m.shape[1], device=m.device)
        gene = (enc.input_proj(m.float()) + enc.gene_embedding(idx)) * (
            m[:, :, 0:1] > 0
        )
        if edges[0].numel() == 0:
            # Skip the empty edge min/max check, retain both node-only updates.
            for layer in (enc.gcn_1, enc.gcn_2):
                gene = layer.norm(gene + layer.dropout(F.gelu(layer.self_linear(gene))))
        else:
            gene = enc.gcn_2(enc.gcn_1(gene, edges[0]), edges[0])
        gene = enc.output_norm(gene.to(enc.output_norm.weight.dtype))
        # Fold-specific CIViC/PubMed evidence remains a gated residual on gene nodes.
        status = m[:, :, 0] * m_ok[:, None]
        if "mutation_graph_node_mask" in k:
            status = status.masked_fill(~k["mutation_graph_node_mask"].bool(), 0)
        evidence = self._retrieve_external(status)
        ev = evidence.to(self.external_gate.weight.dtype)[:, None, :].expand(
            -1, gene.shape[1], -1
        )
        gate = torch.sigmoid(self.external_gate(torch.cat([gene.to(ev.dtype), ev], -1)))
        gene = (
            gene
            + self.external_residual_scale
            * gate
            * self.external_delta(evidence.to(ev.dtype))[:, None, :]
        )
        gene = gene + self.mutation_type_emb
        parts = [
            self.global_cls_token.expand(b, -1, -1),
            (c * self.scale_text)[:, None],
            (pg * self.scale_path)[:, None],
            gene * self.scale_mutation,
            (rg * self.scale_tran)[:, None],
            pat,
            rna,
        ]
        return parts, valid, edges, evidence

    def view(self, parts, valid, edges, hidden, target=False, row_mask=None):
        tokens = F.pad(self.graph_mask_tokens, (0, 0, 1, 0))
        x, adj, ok, ids, mass, sizes = join(
            parts, valid, hidden, edges, tokens, row_mask
        )
        if target:
            x1 = self.target_fusion_layer_0(x, adj, ok, ids)
            x2 = self.target_fusion_layer_1(x1, adj, ok, ids)
        else:
            x1 = self.fusion_layer_0(x, adj, ok, ids)
            x2 = self.fusion_layer_1(x1, adj, ok, ids)
        return x2, ids, mass, sizes

    def sample_view(self, k, valid, align, avail):
        b = valid.shape[0]
        # Draw whole sources first. The second draw can select one graph instead.
        probs = torch.full((4,), float(k.get("drop_prob", 0.0)), device=valid.device)
        probs[1] = (probs[1] * 1.2).clamp_max(0.5)
        drop = (torch.rand(b, 4, device=valid.device) < probs) & avail
        if align:
            drop |= (
                torch.rand_like(probs.expand(b, -1)) < self.graph_jepa_mask_ratio
            ) & avail
            need = ~drop.any(1) & (avail.sum(1) > 1)
            pick = torch.rand_like(drop.float()).masked_fill(~avail, -1).argmax(1)
            drop[need, pick[need]] = True
        all_hidden = ((~drop & avail).sum(1) == 0) & avail.any(1)
        keep = torch.rand_like(drop.float()).masked_fill(~avail, -1).argmax(1)
        drop[all_hidden, keep[all_hidden]] = False
        hidden = F.pad(drop[:, list(MOD)], (1, 0), value=False) & valid
        if align:
            eligible = valid.clone()
            eligible[:, 0] = False
            draw = torch.rand_like(valid.float()).masked_fill(~eligible, 2.0)
            # Half the draws target one observed graph. Others drop whole sources.
            single = F.one_hot(draw.argmin(1), 7).bool() & eligible
            use_one = (torch.rand(b, 1, device=valid.device) < 0.5) | (
                ~hidden.any(1, keepdim=True)
            )
            hidden = torch.where(use_one, single, hidden) & (
                eligible.sum(1, keepdim=True) > 1
            )
            assert ((eligible & ~hidden).any(1) | ~eligible.any(1)).all()
        return hidden, drop

    def _graph_jepa_loss(self, h, teacher, visible):
        """Score only identities shared by the full and context views."""
        return self.opf(h, teacher, visible)

    def forward(self, **k):
        task = k.get("task", "prognosis")
        if task not in ("align", "cluster", "prognosis"):
            raise ValueError(f"Unknown task {task!r}")
        align = task == "align"
        with torch.set_grad_enabled(
            torch.is_grad_enabled() and (align or not self.prognosis_detach_backbone)
        ):
            parts, valid, edges, evidence = self.encode(k)
            rows = row_validity(k, parts, edges, valid)
            avail = torch.stack(
                [
                    valid[:, 1],
                    valid[:, 2] | valid[:, 5],
                    valid[:, 3],
                    valid[:, 4] | valid[:, 6],
                ],
                1,
            )
            hidden, drop = self.sample_view(k, valid, align, avail)
            if align:
                if self.training:
                    self._update_target_encoder()
                with torch.no_grad():
                    teacher = self.view(
                        parts, valid, edges, torch.zeros_like(hidden), True, rows
                    )[0]
            h, ids, _mass, sizes = self.view(parts, valid, edges, hidden, row_mask=rows)
            if align:
                student = self.norm_joint(h[:, 0].to(self.norm_joint.weight.dtype))
                with torch.no_grad():
                    goal = self.norm_joint(
                        teacher[:, 0].to(self.norm_joint.weight.dtype)
                    )
                joint = 0.95 * F.mse_loss(
                    student.float(), goal.float()
                ) + 0.05 * self.le_sigreg(student)
                # Both views keep the same (graph, within-graph row) order.
                # Student-visible rows are a subset of teacher-visible rows.
                visible = (valid & ~hidden)[:, ids]
                masked = hidden[:, ids]
                if rows is not None:
                    visible &= rows
                    masked &= rows
                self.last_graph_jepa_masked_nodes = int(masked.sum().item())
                assert not (visible & masked).any() and visible[:, 0].all()
                self.last_trace = (visible.detach(), masked.detach())
                factor = self._graph_jepa_loss(h, teacher, visible)
                self.last_crossnode_loss = factor.detach()
                self.last_graph_jepa_loss = factor.detach()
                return joint + factor
            pooled = self.norm_joint(h[:, 0].to(self.norm_joint.weight.dtype))
            if task == "cluster":
                return pooled.detach()
            # The survival head only sees summaries AFTER both fusion stages.
            groups = h.split(sizes, dim=1)

            def mean(x, i):
                if rows is None:
                    return x.mean(1)
                keep = rows.split(sizes, dim=1)[i][..., None]
                return x.masked_fill(~keep, 0).sum(1) / keep.sum(1).clamp_min(1)

            summaries = [mean(g, i) for i, g in enumerate(groups)]
            raw = [
                mean(parts[i], i).masked_fill((hidden[:, i] | ~valid[:, i])[:, None], 0)
                for i in (1, 2, 3, 4)
            ]
        eff = ~avail | drop
        risk, ortho = self.head_joint(pooled, *summaries[1:5], *raw, eff)
        risk = risk.squeeze(-1)
        risk = risk + self.path_local_risk_head(summaries[5]).squeeze(-1) * (
            valid[:, 5] & ~hidden[:, 5]
        )
        risk = risk + self.tran_local_risk_head(summaries[6]).squeeze(-1) * (
            valid[:, 6] & ~hidden[:, 6]
        )
        if evidence is not None:
            ev = evidence.masked_fill(eff[:, 2:3], 0).to(
                self.head_joint_external.weight.dtype
            )
            risk = risk + self.external_risk_scale * self.head_joint_external(
                ev
            ).squeeze(-1)
        time, event = k.get("surv_time"), k.get("surv_event")
        if time is None or event is None:
            return risk
        loss = (
            deepsurv_cox_loss(risk, time, event)
            + 0.05 * pairwise_ranking_loss(risk, time, event, margin=0.5)
            + 0.1 * ortho
        )
        return loss, risk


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
