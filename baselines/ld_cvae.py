"""LD-CVAE adapted to four inputs and a scalar Cox risk.

Zhou et al., CVPR 2025, https://arxiv.org/abs/2503.09496
Authors' repository https://github.com/JJ-ZHOU-Code/RobustMultiModel

This independent adaptation treats R, M and C as three reconstruction targets
in place of six genomic function groups. Exact attention processes nine pooled
pathology tokens. The original model assumes available pathology. When P is
absent here, the nonpathology posterior supplies the evidence and the pathology
branch contributes a zero vector. This extra case is outside the paper's scope.

The adapter uses a fixed KL coefficient with dimension-averaged losses and
posterior means for evaluation. The runner supplies the primary Cox objective.
"""

import torch
from torch import nn
from torch.nn import functional as F


def _transformer(width):
    block = nn.TransformerEncoderLayer(
        width, 4, dim_feedforward=2 * width, dropout=0.1, activation="gelu",
        batch_first=True, norm_first=True,
    )
    return nn.TransformerEncoder(
        block, num_layers=2, norm=nn.LayerNorm(width), enable_nested_tensor=False
    )


class _BagPosterior(nn.Module):
    """Learn one summary token per parameter of a diagonal Gaussian."""

    def __init__(self, width):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, 2, width) * 0.02)
        self.encoder = _transformer(width)
        self.mean = nn.Linear(width, width)
        self.log_var = nn.Linear(width, width)

    def forward(self, tokens, present):
        prefix = self.queries.expand(tokens.size(0), -1, -1)
        # The two learned queries remain valid even for an empty bag.
        padded = F.pad(~present, (2, 0), value=False)
        hidden = self.encoder(torch.cat([prefix, tokens], dim=1), src_key_padding_mask=padded)
        return self.mean(hidden[:, 0]), self.log_var(hidden[:, 1]).clamp(-8, 6)


class _BagPool(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encoder = _transformer(width)
        self.score = nn.Sequential(nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 1))

    def forward(self, tokens):
        contextual = self.encoder(tokens)
        weights = self.score(contextual).softmax(dim=1)
        return (weights * contextual).sum(dim=1)


def _kl(mean, log_var):
    """KL divergence from a standard normal, averaged over latent coordinates."""
    return 0.5 * (mean.square() + log_var.exp() - 1 - log_var).mean(dim=-1)


def _masked_mean(values, valid):
    return (values * valid).sum() / valid.sum().clamp_min(1)


def _vib_cox(risk, time, event):
    # Work only with patients who have an observed pathology bag.
    if risk.numel() == 0:
        return risk.sum()
    at_risk = time[None, :] >= time[:, None]
    scores = risk[None, :].expand_as(at_risk)
    normalizer = torch.logsumexp(scores.masked_fill(~at_risk, -torch.inf), dim=1)
    return ((normalizer - risk) * event).sum() / event.sum().clamp_min(1)


class LDCVAE(nn.Module):
    """Pathology VIB, Gaussian product of experts, differentiated decoders and MIL."""

    def __init__(self, dims):
        super().__init__()
        if len(dims) != 4 or dims[0] % 9:
            raise ValueError("LD-CVAE expects nine pathology tokens and R, M, C vectors")
        d = 64
        self.path = nn.Sequential(nn.Linear(dims[0] // 9, d), nn.GELU(), nn.LayerNorm(d))
        self.groups = nn.ModuleList(
            nn.Sequential(nn.Linear(size, d), nn.SELU(), nn.AlphaDropout(0.1))
            for size in dims[1:]
        )
        self.path_posterior = _BagPosterior(d)
        self.group_posterior = _BagPosterior(d)
        self.differentiate = nn.ModuleList(
            nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2 * d)) for _ in dims[1:]
        )
        self.decode = nn.ModuleList(
            nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d)) for _ in dims[1:]
        )
        self.coattend = nn.MultiheadAttention(d, 4, batch_first=True)
        self.path_pool = _BagPool(d)
        self.group_pool = _BagPool(d)
        self.vib_head = nn.Linear(d, 1)
        self.head = nn.Sequential(
            nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(0.1), nn.Linear(d, 1)
        )

    def _draw(self, mean, log_var):
        if self.training:
            return mean + (0.5 * log_var).exp() * torch.randn_like(mean)
        return mean

    def forward(self, x, mask, *, time=None, event=None):
        seen = mask.bool()
        has_p, has_g = seen[:, 0], seen[:, 1:].any(dim=1)
        if not (has_p | has_g).all():
            raise ValueError("LD-CVAE needs at least one observed input per sample")
        # Mask before embedding. Unavailable inputs are never reconstruction targets.
        visible = [v.masked_fill(~seen[:, i:i + 1], 0) for i, v in enumerate(x)]
        p = self.path(visible[0].reshape(len(mask), 9, -1))
        g = torch.stack([net(v) for net, v in zip(self.groups, visible[1:])], dim=1)
        pm, pl = self.path_posterior(p, has_p[:, None].expand(-1, 9))
        gm, gl = self.group_posterior(g, seen[:, 1:])
        zp = self._draw(pm, pl) * has_p[:, None]

        # The unit Gaussian prior contributes precision one and zero first moment.
        pp = (-pl).exp() * has_p[:, None]
        gp = (-gl).exp() * has_g[:, None]
        precision = 1 + pp + gp
        mu, lv = (pp * pm + gp * gm) / precision, -precision.log()
        joint = self._draw(mu, lv)

        decoded, group_kl = [], []
        for posterior, decoder in zip(self.differentiate, self.decode):
            m, l = posterior(joint).chunk(2, dim=-1)
            l = l.clamp(-8, 6)
            specific = self._draw(m, l)
            decoded.append(decoder(torch.cat([specific, zp], dim=-1)))
            group_kl.append(_kl(m, l))
        generated = torch.stack(decoded, dim=1)
        guided, _ = self.coattend(generated, p, p, need_weights=False)
        path_bag = self.path_pool(guided) * has_p[:, None]
        group_bag = self.group_pool(generated)
        risk = self.head(torch.cat([path_bag, group_bag], dim=-1)).squeeze(-1)

        aux = risk.new_zeros(())
        if self.training:
            error = (generated - g.detach()).square().mean(-1)
            recon = _masked_mean(error, seen[:, 1:])
            # Diagonal Gaussian Wasserstein distance compares standard deviations.
            w2 = (pm - gm).square() + ((pl * 0.5).exp() - (gl * 0.5).exp()).square()
            align = _masked_mean(w2.mean(-1), has_p & has_g)
            kl = _kl(mu, lv).mean() + torch.stack(group_kl, dim=1).sum(dim=1).mean()
            kl = kl + _masked_mean(_kl(pm, pl), has_p)
            aux = recon + 0.1 * align + 0.01 * kl
            if time is not None and event is not None:
                path_risk = self.vib_head(zp).squeeze(-1)
                aux = aux + _vib_cox(path_risk[has_p], time[has_p], event[has_p])
        return risk, aux, 0.0
