"""Four-input adaptation of PS³ for Cox survival analysis.

Raza et al., ICCV 2025, "PS3: A Multimodal Transformer Integrating Pathology
Reports with Histology Images and Biological Pathways for Cancer Survival
Prediction". Paper https://arxiv.org/abs/2509.20022
Authors' repository https://github.com/manahilr/PS3

This implementation fits a small diagonal Gaussian mixture per patient on
the runner's nine pooled image tokens. It uses precomputed fold-specific
Reactome scores with the global RNA vector and learns soft mutation groups.
Clinical TF-IDF features generate latent text slots
in place of embedded pathology report sections. The selected slots cannot
identify sentences. Mutation is a fourth input. Missing blocks are masked
during fusion and pooling. These choices change the published data pipeline.
"""

import torch
from torch import nn


class _SlideMixture(nn.Module):
    """Approximate a slide by component weights, means and variances."""

    def __init__(self, token_dim, width, count):
        super().__init__()
        latent = 32
        self.project = nn.Sequential(nn.Linear(token_dim, latent), nn.LayerNorm(latent))
        self.register_buffer("initial_means", 0.1 * torch.randn(count, latent))
        self.output = nn.Linear(1 + 2 * latent, width)

    @staticmethod
    def _moments(tokens, responsibilities):
        mass = responsibilities.sum(dim=1).unsqueeze(-1)
        weights = responsibilities.transpose(1, 2) / mass.clamp_min(1e-6)
        means = weights @ tokens
        variances = (weights @ tokens.square() - means.square()).clamp_min(0.02)
        return mass / tokens.size(1), means, variances

    def forward(self, flat):
        tokens = self.project(flat.reshape(flat.size(0), 9, -1))
        # The same initialization is used for every patient and mask. No
        # mixture parameters are estimated from other patients in the batch.
        with torch.no_grad():
            means = self.initial_means.unsqueeze(0)
            variances = torch.ones_like(means)
            priors = means.new_full((1, means.size(1), 1), 1.0 / means.size(1))
            for _ in range(4):
                diff = tokens[:, :, None, :] - means[:, None, :, :]
                distance = (diff.square() / variances[:, None]).sum(-1)
                log_prior = priors.clamp_min(1e-6).log().squeeze(-1)
                offset = log_prior - 0.5 * variances.log().sum(-1)
                assignment = (offset[:, None, :] - 0.5 * distance).softmax(-1)
                priors, means, variances = self._moments(tokens, assignment)
        # Differentiate through the final sufficient statistics with fixed
        # responsibilities, keeping the full-batch memory footprint small.
        stats = self._moments(tokens, assignment)
        return self.output(torch.cat(stats, dim=-1))


class _OmicGroups(nn.Module):
    """Feature memberships and separate self-normalizing group projections."""

    def __init__(self, dim, width, count):
        super().__init__()
        self.membership = nn.Parameter(0.1 * torch.randn(count, dim))
        self.projections = nn.ModuleList(
            nn.Sequential(
                nn.Linear(dim, width), nn.SELU(), nn.AlphaDropout(0.1),
                nn.Linear(width, width), nn.SELU(),
            )
            for _ in range(count)
        )

    def forward(self, features):
        gates = self.membership.softmax(dim=0) * len(self.projections)
        return torch.stack([net(features * gate)
                            for net, gate in zip(self.projections, gates)], dim=1)


class _PathwayPrototypes(nn.Module):
    """One score-specific affine map per local pathway, then attention pooling."""

    def __init__(self, dim, width, count):
        super().__init__()
        self.global_rna = nn.Linear(643, width)
        self.scale = nn.Parameter(0.1 * torch.randn(dim - 643, width))
        self.bias = nn.Parameter(0.1 * torch.randn(dim - 643, width))
        self.query = nn.Parameter(0.1 * torch.randn(count, width))
        self.pool = nn.MultiheadAttention(width, 4, batch_first=True)

    def forward(self, features):
        context = self.global_rna(features[:, :643]).unsqueeze(1)
        pathways = torch.selu(features[:, 643:, None] * self.scale + self.bias)
        keys = torch.cat([context, pathways], dim=1)
        queries = self.query.unsqueeze(0).expand(len(features), -1, -1) + context
        return self.pool(queries, keys, keys, need_weights=False)[0]


class _ClinicalPrototypes(nn.Module):
    """Rank latent sections by the mean attention they receive from all queries."""

    def __init__(self, dim, width, count):
        super().__init__()
        self.count = count
        self.slots = nn.Sequential(nn.Linear(dim, 2 * count * width), nn.GELU())
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.output = nn.Linear(width, width)

    def forward(self, features):
        segments = self.slots(features).reshape(features.size(0), self.count * 2, -1)
        attended, scores = self.attention(segments, segments, segments)
        top = scores.mean(dim=1).topk(self.count, dim=1).indices
        return self.output(attended.gather(1, top[..., None].expand(-1, -1, attended.size(-1))))


class PS3(nn.Module):
    """Joint prototype attention and a masked mean readout for each modality."""

    def __init__(self, dims):
        super().__init__()
        if len(dims) != 4 or dims[0] % 9:
            raise ValueError("PS3 requires P/R/M/C vectors and nine equal-width image tokens")
        count, width, tag_dim = 4, 56, 8
        # Alternate flat RNA inputs with no appended scores use soft groups.
        rna = _PathwayPrototypes if dims[1] > 643 else _OmicGroups
        self.encoders = nn.ModuleList([
            _SlideMixture(dims[0] // 9, width, count),
            rna(dims[1], width, count),
            _OmicGroups(dims[2], width, count),
            _ClinicalPrototypes(dims[3], width, count),
        ])
        self.tags = nn.Parameter(0.02 * torch.randn(4, count, tag_dim))
        hidden = width + tag_dim
        self.fusion = nn.MultiheadAttention(hidden, 4, batch_first=True)
        self.post = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(),
                                  nn.Dropout(0.1), nn.LayerNorm(hidden))
        self.risk = nn.Linear(4 * hidden, 1, bias=False)

    def forward(self, x, mask, *, time=None, event=None):
        present = mask.bool()
        blocks = [
            encoder(data.masked_fill(~present[:, i:i + 1], 0))
            for i, (encoder, data) in enumerate(zip(self.encoders, x))
        ]
        tokens = torch.stack(blocks, dim=1)
        tags = self.tags.unsqueeze(0).expand(len(mask), -1, -1, -1)
        sequence = torch.cat([tokens, tags], dim=-1).flatten(1, 2)
        valid = present.repeat_interleave(tokens.size(2), dim=1)
        # For a fully absent row, allow one dummy key. All four summaries
        # are zeroed below so this key never contributes to the risk.
        valid[:, 0] |= ~present.any(dim=1)
        fused, _ = self.fusion(sequence, sequence, sequence,
                               key_padding_mask=~valid, need_weights=False)
        pooled = self.post(fused).reshape(len(mask), 4, tokens.size(2), -1).mean(dim=2)
        pooled = pooled.masked_fill(~present.unsqueeze(-1), 0)
        risk = self.risk(pooled.flatten(1)).squeeze(-1)
        return risk, risk.new_zeros(()), 0.0
