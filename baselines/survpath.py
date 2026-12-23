"""Four-input adaptation of SurvPath (Jaume et al., CVPR 2024).

Paper https://arxiv.org/abs/2304.06819
Authors' repository https://github.com/mahmoodlab/SurvPath

The shared attention projections cover pathway-to-pathway and both directions
of pathway-patch attention. They never construct patch-to-patch attention.
Here each pathway receives a precomputed scalar ssGSEA score rather than its
raw gene vector. The runner supplies nine compressed slide tokens. Global RNA,
mutation and clinical embeddings join the pathway side as three extra tokens.
We add missing-input masking, a slide-only fallback and the runner's Cox head.
These differences preclude direct replication of the published numbers.
"""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class SurvPath(nn.Module):
    """Pool two directions of shared attention into a patient-level log-risk."""

    def __init__(self, dims, *, rna_global_dim=643, chunk_size=32):
        super().__init__()
        p, r, m, c = dims
        if p % 9:
            raise ValueError("SurvPath expects nine equal-width pathology tokens")
        if not 0 < rna_global_dim < r:
            raise ValueError("RNA must contain a global embedding followed by pathway scores")
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        self.chunk_size = chunk_size
        self.rna_global_dim = rna_global_dim
        width = 64
        self.heads = 2
        self.patch = nn.Sequential(nn.Linear(p // 9, width), nn.ReLU())
        # Each pathway gets its own scalar-to-vector map and identity embedding.
        self.slopes = nn.Parameter(torch.randn(r - rna_global_dim, width) * 0.1)
        self.offsets = nn.Parameter(torch.randn_like(self.slopes) * 0.02)
        self.pathway = nn.Sequential(nn.SELU(), nn.Linear(width, width), nn.SELU())
        self.context = nn.ModuleList(
            nn.Sequential(nn.Linear(in_dim, width), nn.SELU()) for in_dim in (rna_global_dim, m, c)
        )
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.ffn = nn.Sequential(
            nn.Linear(width, 2 * width), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(2 * width, width), nn.LayerNorm(width),
        )
        self.head = nn.Sequential(
            nn.Linear(2 * width + 4, width), nn.GELU(), nn.Dropout(0.1), nn.Linear(width, 1),
        )

    def _attend(self, q, k, v, visible):
        # A safe dummy key prevents an empty softmax on slide-only rows.
        # The output for such rows is replaced by the slide embedding below.
        safe = visible.clone()
        safe[:, 0] |= ~visible.any(dim=1)
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=safe[:, None, None, :])
        return attended.transpose(1, 2).flatten(2)

    def _patient_chunk(self, p, r, m, c, mask):
        keep = mask.bool()
        p, r, m, c = [z.masked_fill(~keep[:, i:i + 1], 0)
                      for i, z in enumerate((p, r, m, c))]
        patches = self.patch(p.reshape(p.shape[0], 9, -1))
        scores = r[:, self.rna_global_dim:]
        pathways = self.pathway(scores.unsqueeze(-1) * self.slopes + self.offsets)
        flat = (r[:, :self.rna_global_dim], m, c)
        extra = torch.stack([proj(z) for proj, z in zip(self.context, flat)], dim=1)
        tabular = torch.cat((pathways, extra), dim=1)
        valid = torch.cat((keep[:, 1:2].expand_as(scores), keep[:, 1:]), dim=1)
        all_valid = torch.cat((valid, keep[:, :1].expand(-1, 9)), dim=1)

        n = tabular.shape[1]
        sequence = self.norm(torch.cat((tabular, patches), dim=1))
        qkv = self.qkv(sequence).reshape(len(p), n + 9, 3, self.heads, -1)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        # All context queries compete over both sets of keys. Slide queries
        # only see context keys, so the quadratic slide block is absent.
        context_out = self._attend(q[:, :, :n], k, v, all_valid)
        slide_out = self._attend(q[:, :, n:], k[:, :, :n], v[:, :, :n], valid)
        slide_out = torch.where(valid.any(1)[:, None, None], slide_out, patches)
        context_mean = (self.ffn(context_out) * valid.unsqueeze(-1)).sum(dim=1)
        context_mean = context_mean / valid.sum(dim=1, keepdim=True).clamp_min(1)
        slide_mean = self.ffn(slide_out).mean(dim=1) * keep[:, :1]
        fused = torch.cat((context_mean, slide_mean, keep.to(p.dtype)), dim=1)
        return self.head(fused).squeeze(-1)

    def forward(self, x, mask, *, time=None, event=None):
        # Retain one full risk vector for the runner's Cox denominator. Split
        # only patient-independent attention, recomputing it on the backward pass.
        chunks = []
        for start in range(0, len(mask), self.chunk_size):
            stop = start + self.chunk_size
            batch = [z[start:stop] for z in (*x, mask)]
            if self.training and torch.is_grad_enabled() and len(mask) > self.chunk_size:
                risk = checkpoint(self._patient_chunk, *batch, use_reentrant=False)
            else:
                risk = self._patient_chunk(*batch)
            chunks.append(risk)
        risk = torch.cat(chunks)
        return risk, risk.new_zeros(()), 0.0
