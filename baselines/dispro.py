"""DisPro-inspired four-modality survival model with UniPro and MultiPro.

Xu et al., CVPR 2025, "Distilled Prompt Learning for Incomplete Multimodal
Survival Prediction". Paper https://arxiv.org/abs/2503.01653
Authors' repository https://github.com/Innse/DisPro

Fit unipro_loss on the observed inner-training data, then call freeze_prompts
before training the multimodal Cox predictor. A local BioBERT directory enables
a frozen text backbone shared by both stages. Without it the adapter learns a
small Transformer and soft class tokens without pretrained language knowledge.

The original two modalities are extended to P/R/M/C. The inputs are nine
pooled image tokens, global RNA with fold-specific Reactome scores, mutation
features and latent slots from clinical TF-IDF. Class prompts represent four
follow-up intervals crossed with censoring status. Both training and inference
score tokens using predicted classes to keep outcomes out of risk prediction.
Discrete survival losses train UniPro and supervise missing slots. The shared
benchmark supplies the final Cox loss on CLS instead of a discrete-time head.
"""

import torch
from torch import nn
from torch.nn import functional as F


class _Bags(nn.Module):
    """Project each instance to a common space without using other patients."""

    def __init__(self, dims, width):
        super().__init__()
        self.image = nn.Linear(dims[0] // 9, width)
        self.pathways = max(0, dims[1] - 643)
        self.rna = nn.Linear(643 if self.pathways else dims[1],
                             width if self.pathways else 9 * width)
        if self.pathways:
            self.scale = nn.Parameter(0.1 * torch.randn(self.pathways, width))
            self.offset = nn.Parameter(0.1 * torch.randn(self.pathways, width))
        # The standard configuration flattens a 128-gene panel in row order.
        self.panel = dims[2] % 128 == 0
        if self.panel:
            self.mutation = nn.Linear(dims[2] // 128, width)
            self.gene_id = nn.Parameter(0.1 * torch.randn(128, width))
        else:
            self.mutation = nn.Linear(dims[2], 9 * width)
        self.clinical = nn.Linear(dims[3], 9 * width)
        self.norm = nn.ModuleList(nn.LayerNorm(width) for _ in range(4))
        self.width = width

    def forward(self, x, mask):
        p, r, m, c = [z.masked_fill(~mask[:, i:i + 1].bool(), 0)
                      for i, z in enumerate(x)]
        batch = len(mask)
        image = self.image(p.reshape(batch, 9, -1))
        if self.pathways:
            global_rna = self.rna(r[:, :643]).unsqueeze(1)
            local = r[:, 643:, None] * self.scale + self.offset
            rna = torch.cat([global_rna, local], dim=1)
        else:
            rna = self.rna(r).reshape(batch, 9, self.width)
        if self.panel:
            mutation = self.mutation(m.reshape(batch, 128, -1)) + self.gene_id
        else:
            mutation = self.mutation(m).reshape(batch, 9, self.width)
        clinical = self.clinical(c).reshape(batch, 9, self.width)
        return [norm(F.gelu(t)) for norm, t in zip(self.norm, (image, rna, mutation, clinical))]


class DisPro(nn.Module):
    """A frozen bank of survival prompts guides selection and missing-token supervision."""

    def __init__(self, dims, *, biobert_path=None):
        super().__init__()
        if len(dims) != 4 or dims[0] % 9:
            raise ValueError("DisPro requires P/R/M/C vectors and nine equal-width image tokens")
        width = 64
        self.bags = _Bags(dims, width)
        self.uses_bert = biobert_path is not None
        if self.uses_bert:
            from transformers import AutoModel, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(biobert_path, local_files_only=True)
            self.encoder = AutoModel.from_pretrained(biobert_path, local_files_only=True)
            self.encoder.requires_grad_(False).eval()
            hidden = self.encoder.config.hidden_size
            self.bridge = nn.Linear(width, hidden, bias=False)
            # Output order is modality, interval, then event (censored first).
            statements = [
                f"The patient's {modality} indicates {interval} follow up, {status}."
                for modality in ("histology", "RNA expression", "mutation profile", "clinical history")
                for interval in ("very short", "short", "long", "very long")
                for status in ("censored", "death observed")
            ]
            encoded = tokenizer(statements, padding=True, return_tensors="pt")
            words = self.encoder.get_input_embeddings()(encoded["input_ids"]).detach()
            self.register_buffer("words", words[:, 1:])
            self.register_buffer("word_mask", encoded["attention_mask"][:, 1:].bool())
            self.cls = nn.Parameter(words[:1, :1].clone())
        else:
            hidden = width
            self.bridge = nn.Identity()
            layer = nn.TransformerEncoderLayer(
                width, 4, 2 * width, dropout=0.1, activation="gelu", batch_first=True
            )
            self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            self.words = nn.Parameter(0.02 * torch.randn(32, 1, hidden))
            self.register_buffer("word_mask", torch.ones(32, 1, dtype=torch.bool))
            self.cls = nn.Parameter(0.02 * torch.randn(1, 1, hidden))

        self.context = nn.Parameter(0.02 * torch.randn(32, 4, hidden))
        self.register_buffer("bank", torch.zeros(4, 8, width))
        self.register_buffer("frozen", torch.tensor(False))
        self.register_buffer("cuts", torch.zeros(3))
        self.keep = 4
        self.placeholders = nn.Parameter(0.02 * torch.randn(4, self.keep, width))
        self.scorers = nn.ModuleList(
            nn.Sequential(nn.Linear(width, 32), nn.Tanh(), nn.Linear(32, 1))
            for _ in range(4)
        )
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))

    def train(self, mode=True):
        super().train(mode)
        if self.uses_bert:
            self.encoder.eval()
        return self

    def _encode(self, tokens, valid=None):
        if not self.uses_bert:
            return self.encoder(tokens, src_key_padding_mask=None if valid is None else ~valid)
        # The language model is frozen but gradients must reach soft inputs.
        def run(chunk, attention):
            hidden = self.encoder(inputs_embeds=chunk, attention_mask=attention,
                                  return_dict=True).last_hidden_state
            return F.linear(hidden, self.bridge.weight.T)

        if valid is None:
            valid = torch.ones(tokens.shape[:2], device=tokens.device, dtype=torch.bool)
        # Recompute frozen layers during backpropagation to bound the activation
        # footprint of the full training split.
        if torch.is_grad_enabled() and self.training:
            from torch.utils.checkpoint import checkpoint

            return torch.cat([checkpoint(run, chunk, attn, use_reentrant=False)
                              for chunk, attn in zip(tokens.split(32), valid.split(32))])
        return torch.cat([run(chunk, attn)
                          for chunk, attn in zip(tokens.split(32), valid.split(32))])

    def _class_vectors(self):
        tokens = torch.cat([self.cls.expand(32, -1, -1), self.context, self.words], dim=1)
        valid = F.pad(self.word_mask, (1 + self.context.size(1), 0), value=True)
        cls = self._encode(tokens, valid)[:, 0]
        return F.normalize(cls.reshape(4, 8, -1), dim=-1)

    @staticmethod
    def _top_mean(scores):
        return scores.topk(min(3, scores.size(1)), dim=1).values.mean(dim=1)

    def _nll(self, scores, time, event, include):
        # Each (censored, event) pair gives a survival/hazard logit contrast.
        classes = self._top_mean(scores).reshape(len(time), 4, 2)
        logits = classes[:, :, 1] - classes[:, :, 0]
        interval = torch.bucketize(time.contiguous(), self.cuts)
        index = torch.arange(4, device=time.device)[None]
        prior = (index < interval[:, None]).to(logits.dtype)
        current = (index == interval[:, None]).to(logits.dtype)
        death = current * event[:, None].to(logits.dtype)
        loss = ((prior + current - death) * F.softplus(logits)
                + death * F.softplus(-logits)).sum(-1)
        return (loss * include).sum() / include.sum().clamp_min(1)

    def unipro_loss(self, x, mask, time, event):
        """Fit all four UniPro arms on observed inputs of the inner training split."""
        if self.frozen:
            raise RuntimeError("UniPro has already been frozen")
        with torch.no_grad():
            observed = time[event.bool()].float()
            if not observed.numel():
                raise ValueError("UniPro needs at least one observed event")
            self.cuts.copy_(torch.quantile(observed, observed.new_tensor([0.25, 0.5, 0.75])))
        prompts = self._class_vectors()
        losses = []
        for i, bag in enumerate(self.bags(x, mask)):
            scores = 8.0 * F.linear(F.normalize(bag, dim=-1), prompts[i])
            losses.append(self._nll(scores, time, event, mask[:, i]))
        return torch.stack(losses).mean()

    @torch.no_grad()
    def freeze_prompts(self):
        """Snapshot deterministic class vectors and initialize modality placeholders."""
        if self.frozen:
            return
        training = self.training
        self.eval()
        self.bank.copy_(self._class_vectors())
        self.context.requires_grad_(False)
        if not self.uses_bert:
            self.words.requires_grad_(False)
        self.placeholders.add_(self.bank.mean(dim=1, keepdim=True))
        self.frozen.fill_(True)
        self.train(training)

    def _select(self, tokens, prompts, index):
        # Every unimodal teacher votes on every candidate instance. Predict
        # its bag's class without consulting a patient's event or follow-up.
        scores = 8.0 * F.linear(F.normalize(tokens, dim=-1), prompts.flatten(0, 1))
        scores = scores.reshape(tokens.size(0), tokens.size(1), 4, 8)
        predicted = self._top_mean(scores.sum(dim=2)).argmax(dim=-1)
        vote = scores.sigmoid().mean(dim=2)
        vote = vote.gather(-1, predicted[:, None, None].expand(-1, tokens.size(1), 1))
        relevance = vote + self.scorers[index](tokens).sigmoid()
        count = min(self.keep, tokens.size(1))
        weights, top = relevance.squeeze(-1).topk(count, dim=1)
        selected = tokens.gather(1, top.unsqueeze(-1).expand(-1, -1, tokens.size(2)))
        # Retain differentiable gates on the hard top-k choices.
        selected = selected * weights.unsqueeze(-1)
        return F.pad(selected, (0, 0, 0, self.keep - count))

    def forward(self, x, mask, *, time=None, event=None):
        prompts = self.bank if self.frozen else self._class_vectors()
        selected = torch.stack([self._select(bag, prompts, i)
                                for i, bag in enumerate(self.bags(x, mask))], dim=1)
        slots = selected.masked_fill(~mask.bool()[:, :, None, None], 0) + self.placeholders
        inputs = torch.cat([self.cls.expand(len(mask), -1, -1), self.bridge(slots.flatten(1, 2))], dim=1)
        output = self._encode(inputs)
        risk = self.head(output[:, 0]).squeeze(-1)
        auxiliary = risk.new_zeros(())
        if self.training and time is not None and event is not None:
            if not self.frozen:
                raise RuntimeError("Call unipro_loss and freeze_prompts before MultiPro training")
            imputed = F.normalize(output[:, 1:].reshape(len(mask), 4, self.keep, -1), dim=-1)
            for i in range(4):
                scores = 8.0 * F.linear(imputed[:, i], prompts[i])
                missing = ~mask[:, i].bool()
                auxiliary = auxiliary + 0.05 * self._nll(scores, time, event, missing)
        return risk, auxiliary, 0.0
