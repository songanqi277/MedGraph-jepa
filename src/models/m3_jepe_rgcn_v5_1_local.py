# MedGraph-jepa V8.3 distribution. See NOTICE.md for changes and attribution.
# Copyright 2026 Geely AI Lab & Clinical AI Research
import os
import copy
import math
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM
from peft import get_peft_model, LoraConfig
from src.models.m3_jepe_rgcn_v4_dual_local import (
    PathLocalGraphEncoder, PathwayGraphEncoder,
    GlobalModalityRGCNFusion as _DualLocalGraphTemplate,
)
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# =========================================================================
# 🧬 损失函数群
# =========================================================================
from src.utils.survival_loss_breslow import (
    deepsurv_cox_loss as _cox_breslow,
)


def deepsurv_cox_loss(risk, time, event, eps=1e-7):
    return _cox_breslow(risk, time, event, eps=eps)

def pairwise_ranking_loss(risk: torch.Tensor, time: torch.Tensor, event: torch.Tensor, margin: float = 1.0) -> torch.Tensor:
    risk = risk.float().view(-1)
    time = time.float().view(-1)
    event = event.float().view(-1)
    time_diff = time.unsqueeze(1) - time.unsqueeze(0)
    risk_diff = risk.unsqueeze(1) - risk.unsqueeze(0)
    valid_pair_mask = (time_diff < 0) & (event.unsqueeze(1) == 1.0)
    if not valid_pair_mask.any(): return risk.sum() * 0.0
    loss_matrix = F.relu(margin - risk_diff)
    return loss_matrix[valid_pair_mask].mean()

class LeJEPASIGReg(nn.Module):
    def __init__(self, num_slices=1024, num_knots=17):
        super().__init__()
        self.num_slices = num_slices
        t = torch.linspace(-5, 5, num_knots, dtype=torch.float32)
        self.register_buffer("t", t)
        self.register_buffer("exp_f", torch.exp(-0.5 * t.square()))

    def forward(self, x):
        N, D = x.shape
        with torch.amp.autocast('cuda', enabled=False):
            x_f = x.float()
            A = torch.randn(D, self.num_slices, device=x.device, dtype=torch.float32)
            A = F.normalize(A, p=2, dim=0)
            x_t = (x_f @ A).unsqueeze(-1) * self.t.view(1, 1, -1)
            ecf_real = torch.cos(x_t).mean(dim=0)
            ecf_imag = torch.sin(x_t).mean(dim=0)
            err = ((ecf_real - self.exp_f).square() + ecf_imag.square()) * self.exp_f
            if hasattr(torch, 'trapezoid'): T_stat = torch.trapezoid(err, self.t, dim=-1) * N
            else: T_stat = torch.trapz(err, self.t, dim=-1) * N
        return T_stat.mean().to(x.dtype)

class BatchedMutationGraphConv(nn.Module):
    """
    固定 panel 的 mutation-PPI 图卷积。

    输入:
        x:          [B, N, H]
        edge_index: [B, 2, E] 或 [2, E]

    输出:
        [B, N, H]
    """

    def __init__(self, hidden_size, dropout=0.1):
        super().__init__()

        self.message_linear = nn.Linear(
            hidden_size,
            hidden_size,
            bias=False,
        )

        self.self_linear = nn.Linear(
            hidden_size,
            hidden_size,
            bias=False,
        )

        self.norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        batch_size, num_nodes, hidden_size = x.shape

        if edge_index.dim() == 2:
            edge_index = edge_index.unsqueeze(0).expand(
                batch_size,
                -1,
                -1,
            )

        if edge_index.dim() != 3:
            raise ValueError(
                "mutation edge_index 必须是 [2,E] 或 [B,2,E]，"
                f"当前为 {tuple(edge_index.shape)}"
            )

        if edge_index.size(0) != batch_size:
            raise ValueError(
                "mutation edge_index 的 batch 维度不一致："
                f"x batch={batch_size}, "
                f"edge batch={edge_index.size(0)}"
            )

        if edge_index.size(1) != 2:
            raise ValueError(
                "mutation edge_index 第二维必须为 2。"
            )

        edge_index = edge_index.long()

        source = edge_index[:, 0, :]
        target = edge_index[:, 1, :]

        if (
            source.min() < 0
            or target.min() < 0
            or source.max() >= num_nodes
            or target.max() >= num_nodes
        ):
            raise ValueError(
                "mutation edge_index 含有超出 gene panel 范围的节点。"
            )

        # 展平 B 个图，避免 Python 按图循环。
        batch_offset = (
            torch.arange(
                batch_size,
                device=x.device,
                dtype=torch.long,
            ).view(batch_size, 1)
            * num_nodes
        )

        flat_source = (source + batch_offset).reshape(-1)
        flat_target = (target + batch_offset).reshape(-1)

        flat_x = x.reshape(
            batch_size * num_nodes,
            hidden_size,
        )

        out = self.self_linear(flat_x)

        message = self.message_linear(
            flat_x[flat_source]
        ).to(dtype=out.dtype)

        out.index_add_(0, flat_target, message)

        degree = torch.ones(
            batch_size * num_nodes,
            1,
            device=x.device,
            dtype=out.dtype,
        )

        degree.index_add_(
            0,
            flat_target,
            torch.ones(
                flat_target.numel(),
                1,
                device=x.device,
                dtype=out.dtype,
            ),
        )

        out = out / degree.clamp_min(1.0)
        out = F.gelu(out)
        out = self.dropout(out)

        out = out.view(
            batch_size,
            num_nodes,
            hidden_size,
        )

        return self.norm(out + x)


class MutationPPIGraphEncoder(nn.Module):
    """
    每位患者的突变图编码器。

    每个节点是一个固定 panel 中的突变基因；
    每个节点属性为：
      [log1p mutation count, mean VAF, max VAF, effect severity]

    该模块只输出一个 pooled Mutation_Global 表征，
    不会添加新的跨模态 mutation-local 节点。
    """

    def __init__(
        self,
        num_genes,
        feature_dim,
        hidden_size,
        dropout=0.1,
    ):
        super().__init__()

        self.num_genes = num_genes
        self.feature_dim = feature_dim

        self.input_proj = nn.Linear(
            feature_dim,
            hidden_size,
        )

        # 每个 panel 位置都有独立、可学习的 gene identity embedding。
        self.gene_embedding = nn.Embedding(
            num_genes,
            hidden_size,
        )

        self.gcn_1 = BatchedMutationGraphConv(
            hidden_size,
            dropout=dropout,
        )

        self.gcn_2 = BatchedMutationGraphConv(
            hidden_size,
            dropout=dropout,
        )

        self.pool_score = nn.Linear(
            hidden_size,
            1,
            bias=False,
        )

        self.output_norm = nn.LayerNorm(hidden_size)

    def forward(
        self,
        mutation_graph_x,
        mutation_graph_edge_index,
        mutation_graph_available,
    ):
        if mutation_graph_x.dim() != 3:
            raise ValueError(
                "mutation_graph_x 应为 [B,N,4]，"
                f"当前为 {tuple(mutation_graph_x.shape)}"
            )

        batch_size, num_nodes, feature_dim = (
            mutation_graph_x.shape
        )

        if num_nodes != self.num_genes:
            raise ValueError(
                f"Mutation graph 节点数应为 {self.num_genes}，"
                f"当前为 {num_nodes}"
            )

        if feature_dim != self.feature_dim:
            raise ValueError(
                f"Mutation graph 特征维度应为 {self.feature_dim}，"
                f"当前为 {feature_dim}"
            )

        device = mutation_graph_x.device

        available = mutation_graph_available.to(
            device=device,
            dtype=torch.bool,
        ).view(batch_size)

        # 第 0 维 log1p(count) > 0 表示该 panel 基因发生突变。
        mutated_mask = (
            mutation_graph_x[:, :, 0] > 0
        )

        gene_ids = torch.arange(
            self.num_genes,
            device=device,
            dtype=torch.long,
        ).unsqueeze(0).expand(batch_size, -1)

        h = self.input_proj(
            mutation_graph_x.float()
        ) + self.gene_embedding(gene_ids)

        # 未突变基因不贡献患者特异信号。
        h = h * mutated_mask.unsqueeze(-1).to(h.dtype)

        h = self.gcn_1(
            h,
            mutation_graph_edge_index,
        )

        h = self.gcn_2(
            h,
            mutation_graph_edge_index,
        )

        # 图 attention pooling：只在发生突变的基因中分配权重。
        scores = self.pool_score(h).squeeze(-1)

        scores = scores.masked_fill(
            ~mutated_mask,
            -1e4,
        )

        attention = torch.softmax(scores, dim=1)

        # 无 panel mutation 的患者不应因 softmax 而得到伪信号。
        has_mutation = mutated_mask.any(dim=1)

        attention = torch.where(
            has_mutation.unsqueeze(1),
            attention,
            torch.zeros_like(attention),
        )

        pooled = torch.sum(
            attention.unsqueeze(-1) * h,
            dim=1,
        )

        pooled = self.output_norm(pooled)

        # graph 文件缺失才视作模态缺失；无 panel mutation 不是缺失。
        pooled = torch.where(
            available.unsqueeze(1),
            pooled,
            torch.zeros_like(pooled),
        )

        return pooled
# =========================================================================
# 🚀 预后头 (v8.0 正交解耦与动态调制网络 - Orthogonal FiLM Head)
# =========================================================================
class DeepSurvHead(nn.Module):
    def __init__(self, in_features: int, hidden_dims: list = [128, 32], dropout_rate: float = 0.35, temperature: float = 2.0, branch_drop_prob: float = 0.25):
        super().__init__()

        self.temperature = nn.Parameter(torch.ones(1) * temperature)
        self.num_heads = 4
        self.head_dim = in_features // self.num_heads

        self.q_proj = nn.Linear(in_features, in_features, bias=False)
        self.kv_proj = nn.Linear(in_features, in_features * 2, bias=False)
        self.out_proj = nn.Linear(in_features, in_features, bias=False)
        self.attn_drop = nn.Dropout(p=dropout_rate)

        self.context_norm = nn.LayerNorm(in_features)

        # 🚀 1. FiLM 调制发生器 (生成动态 Gamma 和 Beta 缩放因子)
        self.film_gen = nn.Sequential(
            nn.Linear(in_features, in_features // 2),
            nn.SELU(),
            nn.Linear(in_features // 2, in_features * 2)
        )

        # 🚀 2. 核心预测器 (维度保持在 in_features，避免维度爆炸导致 Fold 2 过拟合)
        self.main_predictor = nn.Sequential(
            nn.Linear(in_features, hidden_dims[0]),
            nn.SELU(),
            nn.AlphaDropout(p=dropout_rate),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.SELU(),
            nn.AlphaDropout(p=dropout_rate),
            nn.Linear(hidden_dims[1], 1)
        )

        self.vip_t = nn.Linear(in_features, 1)
        self.vip_p = nn.Linear(in_features, 1)
        self.vip_g = nn.Linear(in_features, 1)
        self.vip_tr = nn.Linear(in_features, 1)

        self.router_v = nn.Linear(in_features, 1)

        # 🚀 3. 可学习的 VIP 振幅边界 (解放 Fold 0)
        self.vip_scale = nn.Parameter(torch.tensor(2.0))

        # 分支随机失活概率 (极大的正则化收益)
        self.branch_drop_prob = float(branch_drop_prob)

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='linear')
                if m.bias is not None: nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

        nn.init.zeros_(self.main_predictor[-1].weight)
        nn.init.zeros_(self.vip_t.weight)
        nn.init.zeros_(self.vip_p.weight)
        nn.init.zeros_(self.vip_g.weight)
        nn.init.zeros_(self.vip_tr.weight)

        # FiLM 输出初始化为 0，起步时调制效果为恒等映射，保证绝对安全
        nn.init.zeros_(self.film_gen[-1].weight)
        nn.init.zeros_(self.film_gen[-1].bias)

        # VIP 阀门起步处于近乎关闭状态
        nn.init.zeros_(self.router_v.weight)
        nn.init.constant_(self.router_v.bias, -2.0)

    def forward(self, joint_emb, s_t, s_p, s_g, s_tr, u_t, u_p, u_g, u_tr, missing_mask):
        B, D = joint_emb.shape
        device = joint_emb.device

        # --- 1. 独立 Sigmoid 注意力提取 Context ---
        mod_feats = torch.stack([s_t, s_p, s_g, s_tr], dim=1)
        q = self.q_proj(joint_emb).view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(mod_feats).view(B, 4, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        mask = missing_mask.unsqueeze(1).unsqueeze(2)
        attn_scores = attn_scores.masked_fill(mask, float('-1e9'))

        temp = torch.clamp(self.temperature, min=0.5, max=5.0)
        valid_mask_attn = (~missing_mask).unsqueeze(1).unsqueeze(2).float()

        attn_probs = torch.sigmoid(attn_scores / temp) * valid_mask_attn
        attn_probs = self.attn_drop(attn_probs)

        context = torch.matmul(attn_probs, v).transpose(1, 2).contiguous().view(B, D)
        context = self.context_norm(context)

        # 🚀 计算正交解耦损失 (Orthogonal Penalty)
        cos_sim = F.cosine_similarity(joint_emb, context, dim=-1)
        ortho_loss = torch.abs(cos_sim).mean()

        # --- 2. 🚀 FiLM 特征级线性调制 (激活 Fold 4) ---
        film_params = self.film_gen(joint_emb)
        gamma = film_params[:, :D]
        beta = film_params[:, D:]

        # 用联合特征动态调制局部注意力特征
        modulated_context = context * (1.0 + gamma) + beta

        if self.training and self.branch_drop_prob > 0:
            drop_mask_c = (torch.rand(B, 1, device=device) > self.branch_drop_prob).float() / (1.0 - self.branch_drop_prob)
            fused_features = joint_emb + modulated_context * drop_mask_c
        else:
            fused_features = joint_emb + modulated_context

        main_risk = self.main_predictor(fused_features) # [B, 1]

        # --- 3. 🚀 动态自适应 VIP 旁路 (解放 Fold 0) ---
        valid_mask_vip = (~missing_mask).float()
        r_t = self.vip_t(u_t) * valid_mask_vip[:, 0:1]
        r_p = self.vip_p(u_p) * valid_mask_vip[:, 1:2]
        r_g = self.vip_g(u_g) * valid_mask_vip[:, 2:3]
        r_tr = self.vip_tr(u_tr) * valid_mask_vip[:, 3:4]

        raw_vip_risk = r_t + r_p + r_g + r_tr

        # 模型自主决定 VIP 边界，限制在 0.5 到 5.0 之间
        scale_limit = torch.clamp(self.vip_scale, min=0.5, max=5.0)
        bounded_vip_risk = torch.tanh(raw_vip_risk) * scale_limit

        alpha_v = torch.sigmoid(self.router_v(joint_emb))

        if self.training and self.branch_drop_prob > 0:
            drop_mask_v = (torch.rand(B, 1, device=device) > self.branch_drop_prob).float() / (1.0 - self.branch_drop_prob)
            vip_in = alpha_v * bounded_vip_risk * drop_mask_v
        else:
            vip_in = alpha_v * bounded_vip_risk

        final_risk = main_risk + vip_in

        # 返回 Ortho Loss 供主循环合并
        return final_risk, ortho_loss
class RelationGraphConv(nn.Module):
    """
    单层 R-GCN。
    输入 x: [B, N, D]
    N 是图节点数；本模型中 N = 13。
    """
    def __init__(self, hidden_size, num_relations, dropout=0.1):
        super().__init__()

        # 每一种关系各有一个消息变换矩阵 W_r
        self.rel_linears = nn.ModuleList([
            nn.Linear(hidden_size, hidden_size, bias=False)
            for _ in range(num_relations)
        ])

        # self-loop：每个节点保留自己的信息
        self.self_linear = nn.Linear(hidden_size, hidden_size, bias=False)

        self.norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_type):
        """
        x:          [B, N, D]
        edge_index: [2, E]，第 0 行是 source，第 1 行是 destination
        edge_type:  [E]，每条边的关系类型编号
        """
        batch_size, num_nodes, hidden_size = x.shape

        # self-loop 信息
        out = self.self_linear(x)

        # 统计每个目标节点收到多少条边，用于均值聚合
        degree = torch.zeros(
            num_nodes, device=x.device, dtype=x.dtype
        )

        num_relations = len(self.rel_linears)

        for relation_id in range(num_relations):
            mask = (edge_type == relation_id)

            if mask.sum().item() == 0:
                continue

            src = edge_index[0, mask]   # [E_r]
            dst = edge_index[1, mask]   # [E_r]

            # 从 source 节点取特征，并使用当前关系专属 W_r
            message = self.rel_linears[relation_id](x[:, src, :])
            # message: [B, E_r, D]

            # 将消息聚合到 destination 节点
            out.index_add_(1, dst, message)

            # 用于后面的平均聚合
            degree.index_add_(
                0,
                dst,
                torch.ones(
                    dst.numel(),
                    device=x.device,
                    dtype=x.dtype
                )
            )

        # self-loop + 邻居消息的平均
        out = out / (degree.view(1, num_nodes, 1) + 1.0)

        # 残差连接，防止图卷积过深后节点信息过度平滑
        out = x + self.dropout(F.gelu(out))
        return self.norm(out)


class _LegacyV5GlobalModalityRGCNFusion(nn.Module):
    """
    用 R-GCN 替换最终 Transformer 融合器。

    节点顺序必须与 OncoJEPA 原始 s_seq / t_seq 完全一致：

    0       : global_cls_token
    1~8     : fusion_tokens，共 8 个患者 readout nodes
    9       : clinical / text global node
    10      : pathology global node
    11      : mutation / genomic global node
    12      : RNA / transcriptome global node
    """
    def __init__(
        self,
        hidden_size,
        num_fusion_tokens=8,
        num_layers=2,
        dropout=0.1
    ):
        super().__init__()

        self.num_fusion_tokens = num_fusion_tokens
        self.num_nodes = 1 + num_fusion_tokens + 4
        self.num_relations = 10

        # 节点索引
        cls_id = 0
        readout_ids = list(range(1, 1 + num_fusion_tokens))

        text_id = 1 + num_fusion_tokens
        path_id = text_id + 1
        geno_id = text_id + 2
        tran_id = text_id + 3

        modality_ids = [text_id, path_id, geno_id, tran_id]

        src_list = []
        dst_list = []
        type_list = []

        # 关系 0~3：
        # text/path/geno/tran -> 每个患者 readout 节点
        for relation_id, modality_id in enumerate(modality_ids):
            for readout_id in readout_ids:
                src_list.append(modality_id)
                dst_list.append(readout_id)
                type_list.append(relation_id)

        # 关系 4~7：
        # 每个患者 readout 节点 -> text/path/geno/tran
        # 第二层图卷积时，模态节点可接收融合上下文
        for relation_id, modality_id in enumerate(modality_ids, start=4):
            for readout_id in readout_ids:
                src_list.append(readout_id)
                dst_list.append(modality_id)
                type_list.append(relation_id)

        # 关系 8：
        # 每个 readout 节点 -> global CLS 节点
        for readout_id in readout_ids:
            src_list.append(readout_id)
            dst_list.append(cls_id)
            type_list.append(8)

        # 关系 9：
        # global CLS 节点 -> 每个 readout 节点
        for readout_id in readout_ids:
            src_list.append(cls_id)
            dst_list.append(readout_id)
            type_list.append(9)

        # register_buffer: 会自动随着模型移动到 GPU
        self.register_buffer(
            "edge_index",
            torch.tensor([src_list, dst_list], dtype=torch.long)
        )
        self.register_buffer(
            "edge_type",
            torch.tensor(type_list, dtype=torch.long)
        )

        self.layers = nn.ModuleList([
            RelationGraphConv(
                hidden_size=hidden_size,
                num_relations=self.num_relations,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])

    def forward(self, x):
        """
        x 的形状与原 Transformer 的输入完全一致：
        [B, 13, hidden_size]
        """
        assert x.size(1) == self.num_nodes, (
            f"R-GCN expected {self.num_nodes} nodes, "
            f"but got {x.size(1)} nodes."
        )

        for layer in self.layers:
            x = layer(x, self.edge_index, self.edge_type)

        return x
class MaskedRelationGraphConv(nn.Module):
    """R-GCN whose unavailable nodes contribute neither messages nor degree."""
    def __init__(self, hidden_size, num_relations, dropout=0.1):
        super().__init__()
        self.rel_linears = nn.ModuleList([
            nn.Linear(hidden_size, hidden_size, bias=False)
            for _ in range(num_relations)
        ])
        self.self_linear = nn.Linear(hidden_size, hidden_size, bias=False)
        self.norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_type, node_available):
        batch_size, num_nodes, _ = x.shape
        out = self.self_linear(x)
        degree = torch.zeros(batch_size, num_nodes, 1, device=x.device, dtype=out.dtype)
        for relation_id, linear in enumerate(self.rel_linears):
            relation_mask = edge_type == relation_id
            if not relation_mask.any():
                continue
            src = edge_index[0, relation_mask]
            dst = edge_index[1, relation_mask]
            active = node_available[:, src] & node_available[:, dst]
            message = linear(x[:, src, :]).to(out.dtype)
            message = message * active.unsqueeze(-1).to(out.dtype)
            out.index_add_(1, dst, message)
            degree.index_add_(1, dst, active.unsqueeze(-1).to(out.dtype))
        out = out / (degree + 1.0)
        out = x + self.dropout(F.gelu(out))
        return self.norm(out)


class LocalRGCNFusion(_DualLocalGraphTemplate):
    """The V4 15-node topology with per-patient edge masking for ablations."""
    def __init__(self, hidden_size, num_fusion_tokens=8, num_layers=2, dropout=0.1):
        super().__init__(hidden_size, num_fusion_tokens, num_layers, dropout)
        self.layers = nn.ModuleList([
            MaskedRelationGraphConv(hidden_size, self.num_relations, dropout)
            for _ in range(num_layers)
        ])

    def forward(self, x, node_available=None):
        if x.size(1) != self.num_nodes:
            raise ValueError(f"Expected {self.num_nodes} nodes, got {x.size(1)}")
        if node_available is None:
            node_available = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        x = x * node_available.unsqueeze(-1).to(x.dtype)
        for layer in self.layers:
            x = layer(x, self.edge_index, self.edge_type, node_available)
            x = x * node_available.unsqueeze(-1).to(x.dtype)
        return x


class OncoJEPA(nn.Module):
    """
    V5.1–V5.3：保留 V5 的 mutation-PPI 全局节点，绝不使用旧 0/1 向量。
    节点 9–12 为 Clinical/WSI/Mutation/RNA Global；
    节点 13 为 WSI patch Local，节点 14 为 RNA pathway Local。
    消融版本仍保留 15 个槽位，但会完全屏蔽关闭节点及相关边。
    """

    def __init__(
        self,
        text_encoder_name: str,
        path_dim: int,
        mutation_feature_dim: int,
        mutation_num_genes: int,
        tran_dim: int,
        num_experts: int,
        hidden_size: int,
        k_expert: int,
        dropout_rate: float,
        use_path_local: bool = True,
        use_tran_local: bool = True,
        prognosis_head_dropout: float = 0.35,
        prognosis_branch_drop: float = 0.25,
        prognosis_detach_backbone: bool = True,
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.use_path_local = bool(use_path_local)
        self.use_tran_local = bool(use_tran_local)
        self.prognosis_detach_backbone = bool(prognosis_detach_backbone)

        self.text_model = self._load_text_model(
            text_encoder_name
        )

        text_dim = (
            self.text_model.config.text_config.hidden_size
            if hasattr(self.text_model.config, "text_config")
            else self.text_model.config.hidden_size
        )

        # V5 替代旧 GenoSNNEncoder。
        # 此处不接受 geno_raw，也不使用 18003 维 0/1 输入。
        self.mutation_encoder = MutationPPIGraphEncoder(
            num_genes=mutation_num_genes,
            feature_dim=mutation_feature_dim,
            hidden_size=hidden_size,
            dropout=dropout_rate,
        )

        self.path_bn = nn.BatchNorm1d(path_dim)
        self.tran_bn = nn.BatchNorm1d(tran_dim)

        self.text_proj = nn.Linear(
            text_dim,
            hidden_size,
        )

        self.path_proj = nn.Linear(
            path_dim,
            hidden_size,
        )

        self.tran_proj = nn.Linear(
            tran_dim,
            hidden_size,
        )

        self.text_type_emb = nn.Parameter(
            torch.empty(1, hidden_size)
        )

        self.path_type_emb = nn.Parameter(
            torch.empty(1, hidden_size)
        )

        self.mutation_type_emb = nn.Parameter(
            torch.empty(1, hidden_size)
        )

        self.tran_type_emb = nn.Parameter(
            torch.empty(1, hidden_size)
        )

        self.text_mask_token = nn.Parameter(
            torch.empty(1, hidden_size)
        )

        self.path_mask_token = nn.Parameter(
            torch.empty(1, hidden_size)
        )

        self.mutation_mask_token = nn.Parameter(
            torch.empty(1, hidden_size)
        )

        self.tran_mask_token = nn.Parameter(
            torch.empty(1, hidden_size)
        )

        self.num_fusion_tokens = 8

        self.fusion_tokens = nn.Parameter(
            torch.empty(
                1,
                self.num_fusion_tokens,
                hidden_size,
            )
        )

        self.global_cls_token = nn.Parameter(
            torch.empty(1, 1, hidden_size)
        )

        # V1 四 Global 不变；再增加两个可消融的局部节点。
        self.fusion_layer_0 = LocalRGCNFusion(
            hidden_size=hidden_size,
            num_fusion_tokens=self.num_fusion_tokens,
            num_layers=2,
            dropout=dropout_rate,
        )

        self.fusion_layer_1 = LocalRGCNFusion(
            hidden_size=hidden_size,
            num_fusion_tokens=self.num_fusion_tokens,
            num_layers=1,
            dropout=dropout_rate,
        )

        self.scale_text = nn.Parameter(torch.ones(1))
        self.scale_path = nn.Parameter(torch.ones(1))
        self.scale_mutation = nn.Parameter(torch.ones(1))
        self.scale_tran = nn.Parameter(torch.ones(1))

        self.norm_joint = nn.LayerNorm(hidden_size)

        self.le_sigreg = LeJEPASIGReg(num_slices=1024)

        self.head_joint = DeepSurvHead(
            in_features=hidden_size,
            hidden_dims=[128, 32],
            dropout_rate=prognosis_head_dropout,
            temperature=2.0,
            branch_drop_prob=prognosis_branch_drop,
        )

        self._initialize_weights()

        # RNA pathway 与突变是两条独立分支；WSI patch 也是独立节点。
        self.path_local_encoder = PathLocalGraphEncoder(
            input_dim=1536, hidden_size=hidden_size, dropout=dropout_rate
        )
        self.tran_local_encoder = PathwayGraphEncoder(
            hidden_size=hidden_size, dropout=dropout_rate
        )
        self.path_local_type_emb = nn.Parameter(torch.empty(1, hidden_size))
        self.tran_local_type_emb = nn.Parameter(torch.empty(1, hidden_size))
        nn.init.normal_(self.path_local_type_emb, std=0.02)
        nn.init.normal_(self.tran_local_type_emb, std=0.02)
        self.scale_path_local = nn.Parameter(torch.ones(1))
        self.scale_tran_local = nn.Parameter(torch.ones(1))
        self.path_local_risk_head = nn.Linear(hidden_size, 1, bias=False)
        self.tran_local_risk_head = nn.Linear(hidden_size, 1, bias=False)
        nn.init.zeros_(self.path_local_risk_head.weight)
        nn.init.zeros_(self.tran_local_risk_head.weight)
        # 消融版本中彻底冻结被关闭的编码器/节点参数。
        if not self.use_path_local:
            for param in self.path_local_encoder.parameters():
                param.requires_grad_(False)
            self.path_local_type_emb.requires_grad_(False)
            self.scale_path_local.requires_grad_(False)
            for param in self.path_local_risk_head.parameters():
                param.requires_grad_(False)
        if not self.use_tran_local:
            for param in self.tran_local_encoder.parameters():
                param.requires_grad_(False)
            self.tran_local_type_emb.requires_grad_(False)
            self.scale_tran_local.requires_grad_(False)
            for param in self.tran_local_risk_head.parameters():
                param.requires_grad_(False)

    def _safe_bn(
        self,
        bn_layer,
        x,
        missing_mask,
    ):
        out = x.clone()
        valid_mask = ~missing_mask

        if valid_mask.any():
            valid_x = x[valid_mask]

            if valid_x.size(0) == 1 and bn_layer.training:
                out[valid_mask] = F.batch_norm(
                    valid_x,
                    bn_layer.running_mean,
                    bn_layer.running_var,
                    bn_layer.weight,
                    bn_layer.bias,
                    training=False,
                    momentum=0.0,
                    eps=bn_layer.eps,
                ).to(out.dtype)
            else:
                out[valid_mask] = bn_layer(valid_x).to(
                    out.dtype
                )

        return out

    def _initialize_weights(self):
        for name, module in self.named_modules():
            if (
                isinstance(module, nn.Linear)
                and "fusion_layer" not in name
                and "text_model" not in name
                and "head_joint" not in name
            ):
                nn.init.kaiming_uniform_(
                    module.weight,
                    nonlinearity="relu",
                )

                if module.bias is not None:
                    nn.init.zeros_(module.bias)

            elif (
                isinstance(module, nn.LayerNorm)
                and "head_joint" not in name
            ):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

        embeddings = [
            self.text_type_emb,
            self.path_type_emb,
            self.mutation_type_emb,
            self.tran_type_emb,
            self.text_mask_token,
            self.path_mask_token,
            self.mutation_mask_token,
            self.tran_mask_token,
            self.fusion_tokens,
            self.global_cls_token,
        ]

        for embedding in embeddings:
            nn.init.normal_(
                embedding,
                mean=0.0,
                std=0.02,
            )

    def _load_text_model(self, text_encoder_name):
        model = AutoModelForCausalLM.from_pretrained(
            text_encoder_name,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )

        model.config.use_cache = False

        if hasattr(model, "lm_head"):
            model.lm_head = nn.Identity()

        text_layers = model.model.language_model.layers

        target_indices = list(
            range(
                len(text_layers) - 3,
                len(text_layers),
            )
        )

        regex_target_modules = (
            ".*language_model\\.layers\\."
            f"({'|'.join(map(str, target_indices))})"
            "\\.self_attn\\.(q_proj|v_proj)"
        )

        lora_config = LoraConfig(
            peft_type="feature_extraction",
            r=4,
            lora_alpha=16,
            lora_dropout=0.1,
            bias="lora_only",
            init_lora_weights="pissa",
            target_modules=regex_target_modules,
        )

        return get_peft_model(model, lora_config)

    def _modality_dropout(
        self,
        batch_size,
        text_feature,
        path_feature,
        mutation_feature,
        tran_feature,
        drop_prob,
    ):
        device = text_feature.device

        if drop_prob > 0:
            path_drop_prob = min(
                drop_prob * 1.2,
                0.5,
            )

            probs = torch.tensor(
                [
                    drop_prob,
                    path_drop_prob,
                    drop_prob,
                    drop_prob,
                ],
                device=device,
            )

            drop_mask = (
                torch.rand(
                    batch_size,
                    4,
                    device=device,
                )
                < probs.unsqueeze(0)
            )
        else:
            drop_mask = torch.zeros(
                batch_size,
                4,
                dtype=torch.bool,
                device=device,
            )

        all_dropped = drop_mask.all(dim=1)

        if all_dropped.any():
            keep_index = torch.randint(
                0,
                4,
                (all_dropped.sum(),),
                device=device,
            )

            drop_mask[all_dropped, keep_index] = False

        fused_text = torch.where(
            drop_mask[:, 0:1],
            self.text_mask_token.expand(batch_size, -1)
            + self.text_type_emb,
            text_feature,
        )

        fused_path = torch.where(
            drop_mask[:, 1:2],
            self.path_mask_token.expand(batch_size, -1)
            + self.path_type_emb,
            path_feature,
        )

        fused_mutation = torch.where(
            drop_mask[:, 2:3],
            self.mutation_mask_token.expand(batch_size, -1)
            + self.mutation_type_emb,
            mutation_feature,
        )

        fused_tran = torch.where(
            drop_mask[:, 3:4],
            self.tran_mask_token.expand(batch_size, -1)
            + self.tran_type_emb,
            tran_feature,
        )

        return (
            fused_text,
            fused_path,
            fused_mutation,
            fused_tran,
            drop_mask,
        )

    def forward(
        self,
        text_input_ids=None,
        text_attention_mask=None,
        text_token_type_ids=None,
        path_features=None,
        mutation_graph_x=None,
        mutation_graph_edge_index=None,
        mutation_graph_available=None,
        tran_features=None,
        path_local_x=None,
        path_local_edge_index=None,
        path_local_available=None,
        tran_local_x=None,
        tran_local_edge_index=None,
        tran_local_available=None,
        task="prognosis",
        surv_time=None,
        surv_event=None,
        drop_prob=0.0,
    ):
        device = next(self.parameters()).device

        # 默认保留严格 linear probing；显式关闭 detach 时允许预后微调。
        track_backbone_grad = (
            (
                task == "align"
                or (
                    task == "prognosis"
                    and not self.prognosis_detach_backbone
                )
            )
            and torch.is_grad_enabled()
        )

        with torch.set_grad_enabled(track_backbone_grad):
            batch_size = None

            for feature in [
                path_features,
                text_input_ids,
                mutation_graph_x,
                tran_features,
            ]:
                if feature is not None:
                    batch_size = feature.shape[0]
                    break

            if batch_size is None:
                batch_size = 1

            path_missing = (
                path_features.abs().sum(dim=-1) < 1e-6
                if path_features is not None
                else torch.ones(
                    batch_size,
                    dtype=torch.bool,
                    device=device,
                )
            )

            tran_missing = (
                tran_features.abs().sum(dim=-1) < 1e-6
                if tran_features is not None
                else torch.ones(
                    batch_size,
                    dtype=torch.bool,
                    device=device,
                )
            )

            text_missing = (
                text_attention_mask.sum(dim=-1) == 0
                if text_attention_mask is not None
                else torch.ones(
                    batch_size,
                    dtype=torch.bool,
                    device=device,
                )
            )

            # “无突变”是有效临床状态，不是 missing。
            # 只有图文件确实不可用时，mutation_missing 才为 True。
            if mutation_graph_available is None:
                mutation_missing = torch.ones(
                    batch_size,
                    dtype=torch.bool,
                    device=device,
                )
            else:
                mutation_missing = ~mutation_graph_available.to(
                    device=device,
                    dtype=torch.bool,
                ).view(batch_size)

            u_path = (
                self.path_mask_token.expand(batch_size, -1)
                + self.path_type_emb
            )

            if not path_missing.all():
                path_feature = self._safe_bn(
                    self.path_bn,
                    path_features,
                    path_missing,
                )

                u_path = torch.where(
                    path_missing.unsqueeze(1),
                    u_path,
                    self.path_proj(path_feature)
                    + self.path_type_emb,
                )

            u_tran = (
                self.tran_mask_token.expand(batch_size, -1)
                + self.tran_type_emb
            )

            if not tran_missing.all():
                tran_feature = self._safe_bn(
                    self.tran_bn,
                    tran_features,
                    tran_missing,
                )

                u_tran = torch.where(
                    tran_missing.unsqueeze(1),
                    u_tran,
                    self.tran_proj(tran_feature)
                    + self.tran_type_emb,
                )

            u_mutation = (
                self.mutation_mask_token.expand(batch_size, -1)
                + self.mutation_type_emb
            )

            if not mutation_missing.all():
                mutation_feature = self.mutation_encoder(
                    mutation_graph_x,
                    mutation_graph_edge_index,
                    mutation_graph_available,
                ).to(dtype=u_mutation.dtype)

                u_mutation = torch.where(
                    mutation_missing.unsqueeze(1),
                    u_mutation,
                    mutation_feature
                    + self.mutation_type_emb,
                )

            u_text = (
                self.text_mask_token.expand(batch_size, -1)
                + self.text_type_emb
            )

            if not text_missing.all():
                text_outputs = self.text_model(
                    input_ids=text_input_ids,
                    attention_mask=text_attention_mask,
                    token_type_ids=text_token_type_ids,
                    output_hidden_states=False,
                    use_cache=False,
                )

                last_hidden_state = text_outputs[0]

                sequence_lengths = (
                    text_attention_mask.sum(dim=1).long() - 1
                )

                sequence_lengths = torch.clamp(
                    sequence_lengths,
                    min=0,
                )

                text_batch_size = last_hidden_state.shape[0]

                real_text_embedding = last_hidden_state[
                    torch.arange(
                        text_batch_size,
                        device=device,
                    ),
                    sequence_lengths,
                ]

                u_text = torch.where(
                    text_missing.unsqueeze(1),
                    u_text,
                    self.text_proj(real_text_embedding)
                    + self.text_type_emb,
                )

            # 局部节点与突变 PPI 节点各自编码，绝不混用输入。
            path_local_ok = torch.zeros(batch_size, dtype=torch.bool, device=device)
            tran_local_ok = torch.zeros(batch_size, dtype=torch.bool, device=device)
            path_local_node = torch.zeros_like(u_path)
            tran_local_node = torch.zeros_like(u_tran)
            if self.use_path_local and path_local_x is not None and path_local_available is not None:
                path_local_ok = path_local_available.to(device=device, dtype=torch.bool).view(batch_size)
                if path_local_ok.any():
                    encoded_path = self.path_local_encoder(path_local_x, path_local_edge_index)
                    path_local_node = (encoded_path.to(u_path.dtype) + self.path_local_type_emb) * self.scale_path_local
                    path_local_node = path_local_node * path_local_ok.unsqueeze(-1)
            if self.use_tran_local and tran_local_x is not None and tran_local_available is not None:
                tran_local_ok = tran_local_available.to(device=device, dtype=torch.bool).view(batch_size)
                if tran_local_ok.any():
                    encoded_tran = self.tran_local_encoder(
                        tran_local_x, tran_local_edge_index, tran_local_ok
                    )
                    tran_local_node = (encoded_tran.to(u_tran.dtype) + self.tran_local_type_emb) * self.scale_tran_local
                    tran_local_node = tran_local_node * tran_local_ok.unsqueeze(-1)
            target_node_available = torch.ones(
                batch_size, 15, dtype=torch.bool, device=device
            )
            target_node_available[:, 13] = path_local_ok
            target_node_available[:, 14] = tran_local_ok

            if task == "align":
                target_sequence = torch.cat(
                    [
                        self.global_cls_token.expand(
                            batch_size,
                            -1,
                            -1,
                        ),

                        self.fusion_tokens.expand(
                            batch_size,
                            -1,
                            -1,
                        ),

                        (
                            u_text * self.scale_text
                        ).unsqueeze(1),

                        (
                            u_path * self.scale_path
                        ).unsqueeze(1),

                        (
                            u_mutation
                            * self.scale_mutation
                        ).unsqueeze(1),

                        (
                            u_tran * self.scale_tran
                        ).unsqueeze(1),
                    ],
                    dim=1,
                )

                target_sequence = torch.cat([
                    target_sequence, path_local_node.unsqueeze(1),
                    tran_local_node.unsqueeze(1)
                ], dim=1)
                target_l0 = self.fusion_layer_0(
                    target_sequence, node_available=target_node_available
                )
                target_l1 = self.fusion_layer_1(
                    target_l0, node_available=target_node_available
                )

                target_fused = target_l1[
                    :,
                    1:1 + self.num_fusion_tokens,
                    :,
                ]

                target_joint_embedding = self.norm_joint(
                    target_fused[:, 0, :]
                )

                (
                    student_text,
                    student_path,
                    student_mutation,
                    student_tran,
                    align_drop_mask,
                ) = self._modality_dropout(
                    batch_size,
                    u_text,
                    u_path,
                    u_mutation,
                    u_tran,
                    drop_prob,
                )

                student_sequence = torch.cat(
                    [
                        self.global_cls_token.expand(
                            batch_size,
                            -1,
                            -1,
                        ),

                        self.fusion_tokens.expand(
                            batch_size,
                            -1,
                            -1,
                        ),

                        (
                            student_text * self.scale_text
                        ).unsqueeze(1),

                        (
                            student_path * self.scale_path
                        ).unsqueeze(1),

                        (
                            student_mutation
                            * self.scale_mutation
                        ).unsqueeze(1),

                        (
                            student_tran * self.scale_tran
                        ).unsqueeze(1),
                    ],
                    dim=1,
                )

                student_node_available = target_node_available.clone()
                student_node_available[:, 13] &= ~align_drop_mask[:, 1]
                student_node_available[:, 14] &= ~align_drop_mask[:, 3]
                student_sequence = torch.cat([
                    student_sequence,
                    (path_local_node * (~align_drop_mask[:, 1:2])).unsqueeze(1),
                    (tran_local_node * (~align_drop_mask[:, 3:4])).unsqueeze(1),
                ], dim=1)
                student_l0 = self.fusion_layer_0(
                    student_sequence, node_available=student_node_available
                )
                student_l1 = self.fusion_layer_1(
                    student_l0, node_available=student_node_available
                )

                student_fused = student_l1[
                    :,
                    1:1 + self.num_fusion_tokens,
                    :,
                ]

                student_joint_embedding = self.norm_joint(
                    student_fused[:, 0, :]
                )

                loss_pred = F.mse_loss(
                    student_joint_embedding,
                    target_joint_embedding,
                )

                loss_sigreg = self.le_sigreg(
                    student_joint_embedding
                )

                return (
                    0.95 * loss_pred
                    + 0.05 * loss_sigreg
                )

            (
                student_text,
                student_path,
                student_mutation,
                student_tran,
                drop_mask,
            ) = self._modality_dropout(
                batch_size,
                u_text,
                u_path,
                u_mutation,
                u_tran,
                drop_prob,
            )

            student_sequence = torch.cat(
                [
                    self.global_cls_token.expand(
                        batch_size,
                        -1,
                        -1,
                    ),

                    self.fusion_tokens.expand(
                        batch_size,
                        -1,
                        -1,
                    ),

                    (
                        student_text * self.scale_text
                    ).unsqueeze(1),

                    (
                        student_path * self.scale_path
                    ).unsqueeze(1),

                    (
                        student_mutation
                        * self.scale_mutation
                    ).unsqueeze(1),

                    (
                        student_tran * self.scale_tran
                    ).unsqueeze(1),
                ],
                dim=1,
            )

            student_node_available = target_node_available.clone()
            student_node_available[:, 13] &= ~drop_mask[:, 1]
            student_node_available[:, 14] &= ~drop_mask[:, 3]
            student_sequence = torch.cat([
                student_sequence,
                (path_local_node * (~drop_mask[:, 1:2])).unsqueeze(1),
                (tran_local_node * (~drop_mask[:, 3:4])).unsqueeze(1),
            ], dim=1)
            student_l0 = self.fusion_layer_0(
                student_sequence, node_available=student_node_available
            )
            student_l1 = self.fusion_layer_1(
                student_l0, node_available=student_node_available
            )

            student_fused = student_l1[
                :,
                1:1 + self.num_fusion_tokens,
                :,
            ]

            joint_embedding = self.norm_joint(
                student_fused[:, 0, :]
            )

        if task == "prognosis":
            maybe_detach = (
                (lambda tensor: tensor.detach())
                if self.prognosis_detach_backbone
                else (lambda tensor: tensor)
            )
            joint_embedding = maybe_detach(joint_embedding)
            detached_l0 = maybe_detach(student_l0)

            index_base = 1 + self.num_fusion_tokens

            student_text = detached_l0[:, index_base]
            student_path = detached_l0[:, index_base + 1]
            student_mutation = detached_l0[:, index_base + 2]
            student_tran = detached_l0[:, index_base + 3]

            raw_text = maybe_detach(u_text)
            raw_path = maybe_detach(u_path)
            raw_mutation = maybe_detach(u_mutation)
            raw_tran = maybe_detach(u_tran)

            real_missing = torch.stack(
                [
                    text_missing,
                    path_missing,
                    mutation_missing,
                    tran_missing,
                ],
                dim=1,
            )

            effective_mask = real_missing | drop_mask

            final_risk, ortho_loss = self.head_joint(
                joint_embedding,
                student_text,
                student_path,
                student_mutation,
                student_tran,
                raw_text,
                raw_path,
                raw_mutation,
                raw_tran,
                effective_mask,
            )

            final_risk = final_risk.squeeze(-1)
            # 局部节点对风险有直接可训练的残差贡献。
            if self.use_path_local:
                path_risk = self.path_local_risk_head(maybe_detach(student_l1[:, 13, :])).squeeze(-1)
                final_risk = final_risk + path_risk * student_node_available[:, 13]
            if self.use_tran_local:
                tran_risk = self.tran_local_risk_head(maybe_detach(student_l1[:, 14, :])).squeeze(-1)
                final_risk = final_risk + tran_risk * student_node_available[:, 14]

            if surv_time is not None and surv_event is not None:
                loss_cox = deepsurv_cox_loss(
                    final_risk,
                    surv_time,
                    surv_event,
                )

                loss_rank = pairwise_ranking_loss(
                    final_risk,
                    surv_time,
                    surv_event,
                    margin=0.5,
                )

                total_loss = (
                    loss_cox
                    + 0.05 * loss_rank
                    + 0.1 * ortho_loss
                )

                return total_loss, final_risk

            return final_risk

        if task == "cluster":
            return joint_embedding.detach()

        raise ValueError(
            f"不支持的 Task 模式: {task}"
        )


def init_m3jepa(
    text_encoder_name,
    path_dim,
    mutation_feature_dim,
    mutation_num_genes,
    tran_dim,
    num_experts,
    hidden_size,
    k_expert,
    dropout_rate,
    use_path_local=True,
    use_tran_local=True,
    prognosis_head_dropout=0.35,
    prognosis_branch_drop=0.25,
    prognosis_detach_backbone=True,
):
    return OncoJEPA(
        text_encoder_name=text_encoder_name,
        path_dim=path_dim,
        mutation_feature_dim=mutation_feature_dim,
        mutation_num_genes=mutation_num_genes,
        tran_dim=tran_dim,
        num_experts=num_experts,
        hidden_size=hidden_size,
        k_expert=k_expert,
        dropout_rate=dropout_rate,
        use_path_local=use_path_local,
        use_tran_local=use_tran_local,
        prognosis_head_dropout=prognosis_head_dropout,
        prognosis_branch_drop=prognosis_branch_drop,
        prognosis_detach_backbone=prognosis_detach_backbone,
    )
