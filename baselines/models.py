"""Four-input Cox models. Each returns risk and two auxiliary losses.

Inputs are ordered as pathology, RNA, mutation and clinical features.
The mask contains one floating-point presence flag per sample and input.
See README.md for the source methods and the changes for OS prediction.
"""

import torch
from torch import nn
from torch.nn import functional as F


class Concat(nn.Module):

    def __init__(self, dims):
        super().__init__()
        self.enc = nn.ModuleList([nn.Sequential(nn.Linear(n, 64), nn.ReLU()) for n in dims])
        self.head = nn.Sequential(nn.Linear(260, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 1))

    def forward(self, x, mask):
        v = [f(t) * mask[:, i:i + 1] for i, (f, t) in enumerate(zip(self.enc, x))]
        return (self.head(torch.cat(v + [mask], dim=1)).squeeze(1), 0.0, 0.0)


class ShaSpecSurvival(nn.Module):

    def __init__(self, dims):
        super().__init__()
        self.inputs = nn.ModuleList([nn.Linear(n, 64) for n in dims])
        self.shared = nn.Sequential(nn.Linear(64, 64), nn.ReLU())
        self.specific = nn.ModuleList([nn.Sequential(nn.Linear(64, 64), nn.ReLU()) for _ in dims])
        self.proj = nn.Linear(128, 64)
        self.domain = nn.Linear(64, 4)
        self.head = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 1))

    def forward(self, x, mask):
        z = [F.relu(f(t)) for f, t in zip(self.inputs, x)]
        s = torch.stack([self.specific[i](z[i]) for i in range(4)], dim=1)
        r = torch.stack([self.shared(z[i]) for i in range(4)], dim=1)
        mask3 = mask.unsqueeze(-1)
        avg = (r * mask3).sum(1) / mask3.sum(1).clamp_min(1)
        obs = self.proj(torch.cat([r, s], dim=2)) + r
        f = obs * mask3 + avg[:, None, :] * (1 - mask3)
        labels = torch.arange(4, device=mask.device)[None, :].expand(mask.shape[0], -1)
        present = mask.bool()
        dco = F.cross_entropy(self.domain(s[present]), labels[present])
        dist = (r[:, :, None, :] - r[:, None, :, :]).abs().mean(-1)
        pairs = mask[:, :, None] * mask[:, None, :]
        dao = (dist * pairs).sum() / pairs.sum().clamp_min(1)
        return (self.head(f.flatten(1)).squeeze(1), dao, dco)


class ConcatVectorCNN(nn.Module):

    def __init__(self, dims):
        super().__init__()
        self.total_dim = sum(dims) + 4
        self.net = nn.Sequential(nn.Conv1d(1, 32, 7, padding=3), nn.GELU(), nn.BatchNorm1d(32), nn.Conv1d(32, 64, 5, stride=2, padding=2), nn.GELU(), nn.Conv1d(64, 64, 3, stride=2, padding=1), nn.GELU(), nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(64, 128), nn.GELU(), nn.Dropout(0.15), nn.Linear(128, 1))

    def forward(self, x, mask):
        flat = torch.cat([v * mask[:, i:i + 1] for i, v in enumerate(x)] + [mask], dim=1)
        return (self.net(flat.unsqueeze(1)).squeeze(1), 0.0, 0.0)


class ConcatVectorTransformer(nn.Module):

    def __init__(self, dims):
        super().__init__()
        self.total_dim = sum(dims) + 4
        self.patch = 64
        self.npatch = (self.total_dim + self.patch - 1) // self.patch
        self.proj = nn.Linear(self.patch, 64)
        self.pos = nn.Parameter(torch.zeros(1, self.npatch, 64))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model=64, nhead=4, dim_feedforward=128, dropout=0.1, activation='gelu', batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 1))

    def forward(self, x, mask):
        flat = torch.cat([v * mask[:, i:i + 1] for i, v in enumerate(x)] + [mask], dim=1)
        pad = (self.patch - flat.shape[1] % self.patch) % self.patch
        if pad:
            flat = F.pad(flat, (0, pad))
        tokens = flat.reshape(flat.shape[0], self.npatch, self.patch)
        tokens = self.encoder(self.proj(tokens) + self.pos)
        return (self.head(tokens.mean(dim=1)).squeeze(1), 0.0, 0.0)


def safe_pool(tokens, valid, gate):
    scores = gate(tokens).squeeze(-1).masked_fill(~valid, -10000.0)
    weights = torch.softmax(scores, dim=1) * valid.float()
    return (tokens * weights.unsqueeze(-1)).sum(1)


def encoder(d=64):
    layer = nn.TransformerEncoderLayer(d_model=d, nhead=4, dim_feedforward=2 * d, dropout=0.15, activation='relu', batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)


class GatedPool(nn.Module):

    def __init__(self, d):
        super().__init__()
        self.v = nn.Linear(d, d)
        self.u = nn.Linear(d, d)
        self.w = nn.Linear(d, 1)

    def forward(self, x):
        return self.w(torch.tanh(self.v(x)) * torch.sigmoid(self.u(x)))


class MCATAdapted(nn.Module):

    def __init__(self, dims):
        super().__init__()
        d = 64
        if dims[0] % 9:
            raise ValueError('Pathology vector must contain nine tokens')
        self.path = nn.Sequential(nn.Linear(dims[0] // 9, d), nn.ReLU(), nn.Dropout(0.15))
        self.omics = nn.ModuleList([nn.Sequential(nn.Linear(n, d), nn.SELU(), nn.AlphaDropout(0.15), nn.Linear(d, d), nn.SELU()) for n in dims[1:]])
        self.co = nn.MultiheadAttention(d, 4, dropout=0.15, batch_first=True)
        self.path_enc = encoder(d)
        self.omic_enc = encoder(d)
        self.pg = GatedPool(d)
        self.og = GatedPool(d)
        self.head = nn.Sequential(nn.LayerNorm(2 * d + 4), nn.Linear(2 * d + 4, d), nn.ReLU(), nn.Dropout(0.15), nn.Linear(d, 1))

    def forward(self, x, mask):
        b = mask.shape[0]
        p = self.path((x[0] * mask[:, 0:1]).reshape(b, 9, -1))
        o = torch.stack([net(x[i + 1] * mask[:, i + 1:i + 2]) for i, net in enumerate(self.omics)], dim=1)
        ov = mask[:, 1:].bool()
        safe = ov.clone()
        safe[~safe.any(1), 0] = True
        ot = self.omic_enc(o, src_key_padding_mask=~safe)
        om = safe_pool(ot, ov, self.og)
        co, _ = self.co(o, p, p, need_weights=False)
        ct = self.path_enc(co, src_key_padding_mask=~safe)
        pm = safe_pool(ct, ov, self.pg)
        fallback = self.path_enc(p)
        pv = torch.ones((b, 9), dtype=torch.bool, device=mask.device)
        pm = torch.where(ov.any(1, keepdim=True), pm, safe_pool(fallback, pv, self.pg)) * mask[:, 0:1]
        return (self.head(torch.cat([pm, om, mask], dim=1)).squeeze(1), 0.0, 0.0)


class HealNetAdapted(nn.Module):

    def __init__(self, dims):
        super().__init__()
        if dims[0] % 9:
            raise ValueError('Pathology vector must contain nine tokens')
        from healnet import HealNet
        self.core = HealNet(n_modalities=4, channel_dims=[dims[0] // 9, *dims[1:]], num_spatial_axes=[1] * 4, out_dims=1, depth=2, l_c=8, l_d=64, x_heads=4, l_heads=4, cross_dim_head=16, latent_dim_head=16, attn_dropout=0.1, ff_dropout=0.1, fourier_encode_data=False, snn=False)

    def forward(self, x, mask):
        b = mask.shape[0]
        tokens = [(x[0] * mask[:, 0:1]).reshape(b, 9, -1)] + [(x[i] * mask[:, i:i + 1]).unsqueeze(1) for i in range(1, 4)]
        h = self.core.latents.unsqueeze(0).expand(b, -1, -1)
        for layer in self.core.layers:
            sa, sf = layer[-1]
            for i in range(4):
                ca, cf = (layer[2 * i], layer[2 * i + 1])
                u = h + ca(h, context=tokens[i])
                u = u + cf(u)
                u = u + sa(u)
                u = u + sf(u)
                h = torch.where(mask[:, i, None, None].bool(), u, h)
        return (self.core.to_logits(h).squeeze(1), 0.0, 0.0)


class M3CareSurvival(nn.Module):

    def __init__(self, dims, ref, ref_mask, ref_pos):
        super().__init__()
        self.ref = [v.detach() for v in ref]
        self.ref_mask = ref_mask.detach()
        self.ref_pos = ref_pos
        self.enc = nn.ModuleList([nn.Sequential(nn.Linear(d, 64), nn.ReLU()) for d in dims])
        self.phi = nn.ModuleList([nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 32)) for _ in dims])
        self.delta = nn.Parameter(torch.zeros(4))
        self.threshold = nn.Parameter(torch.tensor(-1.4))
        self.gcn0 = nn.ModuleList([nn.Linear(64, 64, bias=False) for _ in dims])
        self.gcn1 = nn.ModuleList([nn.Linear(64, 64, bias=False) for _ in dims])
        self.gates = nn.ModuleList([nn.Linear(128, 1) for _ in dims])
        self.types = nn.Parameter(torch.randn(1, 4, 64) * 0.02)
        layer = nn.TransformerEncoderLayer(64, 4, 128, dropout=0.1, batch_first=True)
        self.attn = nn.TransformerEncoder(layer, 1)
        self.head = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 1))

    def similarities(self, q, r, qm, rm, exclude=None):
        score = 0.0
        count = 0.0
        for i in range(4):
            qh, rh = (q[i], r[i])
            qr = self.phi[i](qh)
            rr = self.phi[i](rh)
            # Estimate both bandwidths from the training bank alone.
            base = torch.cdist(rh, rh).square().mean().detach().clamp_min(1e-05)
            deep = torch.cdist(rr, rr).square().mean().detach().clamp_min(1e-05)
            d = torch.sigmoid(self.delta[i])
            k = ((1 - d) * torch.exp(-torch.cdist(qr, rr).square() / deep) + d) * torch.exp(-torch.cdist(qh, rh).square() / base)
            valid = qm[:, i:i + 1] * rm[:, i][None, :]
            score = score + k * valid
            count = count + valid
        sim = score / count.clamp_min(1)
        valid = (count > 0).float()
        if exclude is not None:
            valid = valid * (1 - exclude)
        weights = sim * torch.sigmoid(20 * (sim - torch.sigmoid(self.threshold))) * valid
        return (weights, valid)

    def normalize(self, w, valid):
        # If overlap is empty, fall back to the training-bank mean.
        fallback = valid / valid.sum(1, keepdim=True).clamp_min(1)
        fallback = torch.where(valid.sum(1, keepdim=True) > 0, fallback, torch.ones_like(valid) / valid.shape[1])
        return torch.where(w.sum(1, keepdim=True) > 1e-12, w / w.sum(1, keepdim=True).clamp_min(1e-12), fallback)

    def forward(self, x, mask):
        q = [f(t) for f, t in zip(self.enc, x)]
        r = [f(t) for f, t in zip(self.enc, self.ref)]
        rm = self.ref_mask
        eye = torch.eye(len(rm), device=rm.device)
        wr, vr = self.similarities(r, r, rm, rm, eye)
        ar = self.normalize(wr, vr)
        exclude = None
        # Full-batch training uses the same row order as the reference indices.
        if self.training:
            exclude = torch.zeros((len(mask), len(rm)), device=mask.device)
            for j, k in enumerate(self.ref_pos):
                exclude[k, j] = 1
        wq, vq = self.similarities(q, r, mask, rm, exclude)
        aq = self.normalize(wq, vq)
        fusion = []
        stability = 0.0
        for i in range(4):
            h = F.relu(ar @ self.gcn0[i](r[i] * rm[:, i:i + 1]))
            imputed = F.relu(aq @ self.gcn1[i](h))
            gate = torch.sigmoid(self.gates[i](torch.cat([q[i], imputed], 1)))
            observed = gate * q[i] + (1 - gate) * imputed
            fusion.append(torch.where(mask[:, i:i + 1].bool(), observed, imputed))
            a = F.normalize(self.phi[i](r[i]), dim=1)
            b = F.normalize(r[i], dim=1)
            stability = stability + (a @ a.T - b @ b.T).abs().mean()
        z = self.attn(torch.stack(fusion, dim=1) + self.types)
        return (self.head(z.flatten(1)).squeeze(1), stability * 0.01, 0.0)
