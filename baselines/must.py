"""MUST for the four-input, full-batch Cox benchmark.

Kim and Hwang, CVPR 2026, https://arxiv.org/abs/2603.26071
Authors' project https://github.com/KyleKWKim/MUST

Independent implementation of the paper's decomposition and conditional
diffusion equations. Four small attention encoders process nine pooled P
tokens and learned tokens for R, M and C. A rank-16 subspace in 64 dimensions
is shared by all four. Pairwise terms are averaged over observed modalities.

The original uses paired WSI and genomic data, a discrete survival objective,
a warm-up stage, and separate diffusion training on frozen encoders. This
adapter fits the noisy unimodal Cox heads and the decomposition concurrently
with a shared conditional denoiser. Diffusion targets and conditioning inputs
are detached. Ten DDIM steps with a fixed noise draw per modality keep masked
evaluation deterministic and independent of patient order. These changes
affect comparisons with the paper's training and sampling budget.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


def _attention(width, layers, dropout):
    block = nn.TransformerEncoderLayer(
        d_model=width, nhead=4, dim_feedforward=2 * width, dropout=dropout,
        activation="gelu", batch_first=True, norm_first=True,
    )
    return nn.TransformerEncoder(
        block, num_layers=layers, norm=nn.LayerNorm(width), enable_nested_tensor=False
    )


class _Branch(nn.Module):
    """A global summary and an independent query for modality-specific features."""

    def __init__(self, size, width, pathology):
        super().__init__()
        self.count = 9 if pathology else 3
        self.embed = nn.Linear(size // 9, width) if pathology else nn.Linear(size, 3 * width)
        self.global_cls = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.private_cls = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.encoder = _attention(width, 1, 0.1)
        self.refine = _attention(width, 1, 0.1)
        self.unimodal = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, x):
        batch = x.size(0)
        inputs = x.reshape(batch, 9, -1) if self.count == 9 else x
        tokens = self.embed(inputs).reshape(batch, self.count, -1)
        global_query = self.global_cls.expand(batch, -1, -1)
        hidden = self.encoder(torch.cat([global_query, tokens], dim=1))
        private_query = self.private_cls.expand(batch, -1, -1)
        private = self.refine(torch.cat([private_query, hidden[:, 1:]], dim=1))
        return hidden[:, 0], private[:, 0], hidden[:, 1:]


class _ConditionalDiffusion(nn.Module):
    """Predict additive Gaussian noise given time, recovered context and a class prior."""

    def __init__(self, width):
        super().__init__()
        self.denoiser = _attention(width, 2, 0.0)
        self.roles = nn.Parameter(torch.randn(1, 4, width) * 0.02)
        self.readout = nn.Linear(width, width)
        self.cond = nn.Linear(width, width)
        self.prior = nn.Linear(width, width)
        self.time = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        # A bounded cosine schedule indexed from clean data at 0 to noise at 100.
        phase = torch.linspace(0, math.pi / 2, 101)
        self.register_buffer("alpha", phase.cos().square().clamp_min(1e-4))
        self.register_buffer("freq", torch.logspace(0, -4, width // 2))
        self.register_buffer("initial_noise", torch.randn(4, width))

    def forward(self, noisy, step, shared, prior):
        angle = step[:, None] * self.freq
        embedding = self.time(torch.cat([angle.sin(), angle.cos()], dim=-1))
        tokens = torch.stack([noisy, embedding, self.cond(shared), self.prior(prior)], dim=1)
        return self.readout(self.denoiser(tokens + self.roles)[:, 0])

    def loss(self, clean, shared, prior):
        steps = torch.randint(1, self.alpha.numel(), (len(clean),), device=clean.device)
        a = self.alpha[steps, None]
        eps = torch.randn_like(clean)
        noisy = a.sqrt() * clean + (1 - a).sqrt() * eps
        return F.mse_loss(self(noisy, steps, shared, prior), eps)

    @torch.no_grad()
    def sample(self, indices, shared, prior, basis):
        z = self.initial_noise[indices]
        for step in range(100, 0, -10):
            a, previous = self.alpha[step], self.alpha[step - 10]
            eps = self(z, torch.full_like(indices, step), shared, prior)
            clean = ((z - (1 - a).sqrt() * eps) / a.sqrt()).clamp(-4, 4)
            z = previous.sqrt() * clean + (1 - previous).sqrt() * eps
        # Diffusion operates in the ambient space. Restore the private subspace.
        return z - (z @ basis) @ basis.T


def _average(values, valid):
    return (values * valid).sum() / valid.sum().clamp_min(1)


def _unimodal_loss(branches, summary, seen, time, event):
    """Concurrent version of the paper's noise-augmented warm-up."""
    losses = []
    for i, branch in enumerate(branches):
        select = seen[:, i]
        g = summary[select, i]
        if not g.numel():
            continue
        inputs = torch.cat([g, torch.randn_like(g) * 0.1], dim=-1)
        risk = branch.unimodal(inputs).squeeze(-1)
        t, e = time[select], event[select]
        allowed = t[None, :] >= t[:, None]
        scores = risk[None, :].expand_as(allowed)
        log_denom = torch.logsumexp(scores.masked_fill(~allowed, -torch.inf), dim=1)
        losses.append(((log_denom - risk) * e).sum() / e.sum().clamp_min(1))
    return torch.stack(losses).mean()


class MUST(nn.Module):
    """Bidirectional interaction, orthogonal decomposition and private latent recovery."""

    def __init__(self, dims):
        super().__init__()
        if len(dims) != 4 or dims[0] % 9:
            raise ValueError("MUST expects nine pathology tokens and R, M, C vectors")
        d = 64
        self.branches = nn.ModuleList(_Branch(size, d, i == 0) for i, size in enumerate(dims))
        self.cross = nn.MultiheadAttention(d, 4, batch_first=True)
        self.basis = nn.Parameter(torch.empty(d, 16))
        nn.init.orthogonal_(self.basis)
        self.diffusion = _ConditionalDiffusion(d)
        self.head = nn.Sequential(
            nn.LayerNorm(5 * d), nn.Linear(5 * d, d), nn.GELU(), nn.Dropout(0.1), nn.Linear(d, 1)
        )

    def forward(self, x, mask, *, time=None, event=None):
        seen = mask.bool()
        count = seen.sum(dim=1, keepdim=True)
        if (count == 0).any():
            raise ValueError("MUST needs at least one observed input per sample")
        views = [
            branch(v.masked_fill(~seen[:, i:i + 1], 0))
            for i, (branch, v) in enumerate(zip(self.branches, x))
        ]
        global_vectors = torch.stack([v[0] for v in views], dim=1)
        specific = torch.stack([v[1] for v in views], dim=1)
        priors = torch.cat([branch.private_cls for branch in self.branches], dim=1)[0]
        # QR keeps B B^T an orthogonal projector throughout optimization.
        basis = torch.linalg.qr(self.basis, mode="reduced").Q
        private = specific - (specific @ basis) @ basis.T
        recovered = (global_vectors - private) * seen.unsqueeze(-1)
        residual_sum = recovered.sum(dim=1)

        # Entry [b, i, j] is the context of query i attending to source j.
        contexts = torch.stack([
            self.cross(global_vectors, tokens, tokens, need_weights=False)[0]
            for _, _, tokens in views
        ], dim=2)
        contexts = (contexts @ basis) @ basis.T
        pairs = seen[:, :, None] & seen[:, None, :]
        pairs = pairs & ~torch.eye(4, device=mask.device, dtype=torch.bool)
        source_shared = (contexts * pairs[..., None]).sum(1) / pairs.sum(1).clamp_min(1)[..., None]
        # With a missing input, recover the common component algebraically.
        shared = torch.where(count == 4, source_shared.mean(1), residual_sum / count)

        aux = global_vectors.new_zeros(())
        if self.training:
            usable = seen & (count > 1)
            discrepancy = (global_vectors - private - source_shared).square().mean(-1)
            decomp = _average(discrepancy, usable)
            consistency = (contexts - contexts.transpose(1, 2)).square().mean(-1)
            agree = _average(consistency, pairs)
            # Intra-modal private/shared orthogonality follows from the QR projection.
            cosine = F.cosine_similarity(private[:, :, None], private[:, None, :], dim=-1)
            orthogonal = _average(cosine.abs(), pairs)
            aux = decomp + agree + 0.5 * orthogonal
            if time is not None and event is not None:
                aux = aux + _unimodal_loss(self.branches, global_vectors, seen, time, event)
            if usable.any():
                # Predict each observed target from the other observed inputs only.
                other = (residual_sum[:, None] - recovered) / (count - 1).clamp_min(1)[..., None]
                row, col = usable.nonzero(as_tuple=True)
                aux = aux + self.diffusion.loss(
                    private[row, col].detach(), other[row, col].detach(), priors[col].detach()
                )

        if (~seen).any():
            row, col = (~seen).nonzero(as_tuple=True)
            generated = self.diffusion.sample(col, shared[row], priors[col], basis)
            private = private.index_put((row, col), generated)
        joined = torch.cat([private.flatten(1), shared], dim=1)
        return self.head(joined).squeeze(-1), aux, 0.0
