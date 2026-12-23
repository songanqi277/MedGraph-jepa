"""Four-input Cox adaptation of Cohort-Individual Cooperative Learning (CCL).

Zhou, Zhou and Chen, IEEE TMI. Paper https://arxiv.org/abs/2404.02394
Authors' repository https://github.com/moothes/CCL-survival

This independent adapter retains two private encoders, common and synergistic
co-attention, cosine guidance, censored cohort contrast and class-token fusion.
It uses the runner's pooled slide tokens with learned soft cluster assignments,
instead of clustering raw patches and aligning centroids across iterations.
RNA and mutation form the genomic view. Clinical text is a separate fusion
token. The full inner training batch replaces the historical FIFO bank. The
runner optimizes continuous Cox risk in place of discrete interval likelihood.
"""

import torch
from torch import nn
from torch.nn import functional as F


class _JointComponent(nn.Module):
    """Two feature-wise gates from the same cross-view affinity matrix."""

    def __init__(self, width):
        super().__init__()
        self.map_view = nn.Linear(width, width)
        self.reduce = nn.Linear(width, 1)

    def forward(self, slide, genome):
        p = self.map_view(slide)
        g = self.map_view(genome)
        affinity = p.unsqueeze(-1) * g.unsqueeze(1)
        p_gate = self.reduce(affinity).squeeze(-1)
        g_gate = self.reduce(affinity.transpose(1, 2)).squeeze(-1)
        return p_gate * slide + g_gate * genome


def _knowledge_loss(parts, slide, genome, valid):
    """Keep target representations fixed in the cosine alignment terms."""
    reference = torch.stack((slide, genome), dim=1).detach()
    cosine = F.normalize(parts, dim=-1) @ F.normalize(reference, dim=-1).transpose(1, 2)
    # Rows correspond to slide-private, genome-private, shared and synergy.
    align = torch.tensor([[1, 0], [0, 1], [1, 1], [0, 0]],
                         dtype=torch.bool, device=parts.device)
    penalties = torch.where(align, 1 - cosine, cosine.abs())
    pairs = valid.unsqueeze(-1) & valid[:, None, :2]
    return (penalties * pairs).sum() / pairs.sum().clamp_min(1)


def _cohort_loss(parts, valid, time, event):
    """Contrast each component with other training patients in time quartiles."""
    time = time.reshape(-1).to(device=parts.device, dtype=torch.float32)
    event = event.reshape(-1).to(device=parts.device, dtype=torch.bool)
    cutoffs = torch.quantile(time, time.new_tensor([0.25, 0.50, 0.75]))
    group = torch.bucketize(time, cutoffs)
    same = group[:, None] == group[None, :]
    later = group[:, None] < group[None, :]
    positive = same | (~event[:, None] & later)

    # Exclude the anchor itself and unavailable components from the bank.
    vectors = F.normalize(parts.transpose(0, 1), dim=-1)
    scores = (vectors @ vectors.detach().transpose(1, 2)) / 0.2
    present = valid.T
    other = ~torch.eye(len(time), dtype=torch.bool, device=parts.device)
    eligible = present.unsqueeze(-1) & present.unsqueeze(1) & other
    matches = eligible & positive
    # Cosine logits lie in [-5, 5]. Summing exponentials is stable even for
    # singleton groups where the positive set is empty and we skip the anchor.
    weights = scores.exp()
    denominator = (weights * eligible).sum(-1)
    numerator = (weights * matches).sum(-1)
    use = matches.any(-1) & (eligible & ~positive).any(-1)
    loss = denominator.clamp_min(1e-8).log() - numerator.clamp_min(1e-8).log()
    return (loss * use).sum() / use.sum().clamp_min(1)


class CCL(nn.Module):
    """CCL with four-modality availability masks and a scalar log-risk head."""

    def __init__(self, dims):
        super().__init__()
        p, r, m, c = dims
        if p % 9:
            raise ValueError("CCL expects nine equal-width pathology tokens")
        width = 64
        self.patch = nn.Sequential(nn.Linear(p // 9, width), nn.GELU())
        self.cluster = nn.Linear(width, 6)
        self.slide = nn.Sequential(nn.Linear(6 * width, width), nn.LayerNorm(width))
        self.rna = nn.Sequential(nn.Linear(r, width), nn.SELU())
        self.mutation = nn.Sequential(nn.Linear(m, width), nn.SELU())
        self.genome = nn.Sequential(nn.Linear(2 * width + 2, width), nn.LayerNorm(width))
        self.clinical = nn.Sequential(nn.Linear(c, width), nn.LayerNorm(width))
        self.private = nn.ModuleList(
            nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
            for _ in range(2)
        )
        self.common = _JointComponent(width)
        self.synergy = _JointComponent(width)
        self.cls = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.roles = nn.Parameter(torch.randn(1, 5, width) * 0.02)
        block = nn.TransformerEncoderLayer(
            width, 4, 2 * width, dropout=0.1, activation="gelu",
            batch_first=True, norm_first=True,
        )
        self.fusion = nn.TransformerEncoder(block, 2, enable_nested_tensor=False)
        self.risk = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))

    def forward(self, x, mask, *, time=None, event=None):
        keep = mask.bool()
        p, r, m, c = [v.masked_fill(~keep[:, i:i + 1], 0) for i, v in enumerate(x)]
        patches = self.patch(p.reshape(p.shape[0], 9, -1))
        weights = self.cluster(patches).softmax(dim=-1)
        centroids = (weights.transpose(1, 2) @ patches) / weights.sum(1).unsqueeze(-1).clamp_min(1e-6)
        slide = self.slide(centroids.flatten(1))
        molecular = torch.cat((self.rna(r) * keep[:, 1:2], self.mutation(m) * keep[:, 2:3],
                               keep[:, 1:3].to(r.dtype)), dim=1)
        genome = self.genome(molecular)
        has_p = keep[:, 0]
        has_g = keep[:, 1] | keep[:, 2]
        joint = has_p & has_g
        valid = torch.stack((has_p, has_g, joint, joint), dim=1)
        parts = torch.stack((self.private[0](slide), self.private[1](genome),
                             self.common(slide, genome), self.synergy(slide, genome)), dim=1)
        tokens = torch.cat((parts, self.clinical(c).unsqueeze(1)), dim=1) + self.roles
        sequence = torch.cat((self.cls.expand(len(p), -1, -1), tokens), dim=1)
        visible = torch.cat((torch.ones_like(keep[:, :1]), valid, keep[:, 3:4]), dim=1)
        fused = self.fusion(sequence, src_key_padding_mask=~visible)
        risk = self.risk(fused[:, 0]).squeeze(-1)

        auxiliary = risk.new_zeros(())
        if self.training:
            if (time is None) != (event is None):
                raise ValueError("Supply both time and event for cohort supervision")
            auxiliary = 0.1 * _knowledge_loss(parts, slide, genome, valid)
            if time is not None:
                auxiliary = auxiliary + 0.1 * _cohort_loss(parts, valid, time, event)
        return risk, auxiliary, 0.0
