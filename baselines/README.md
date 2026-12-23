# Four-modality survival baselines

For **MUST, PS³, LD-CVAE, SurvAgent, CCL, MCAT, SurvPath and DisPro**, see
[the eight-method comparison](COMPARISON.md). Its entry point is
`python -m baselines.compare`. It supports the naturally available inputs
without requiring V8.3 weights and can also reuse the saved mask assignments.

## Original missing-modality runner

Run from the repository root after [fixed and random mask evaluation](../EVALUATION.md)
of the full model. Use the same training YAML, five saved splits and checkpoints.
The runner reads the fold audit and mask assignments from the evaluation directory.
It computes its own risks and uses the original OS times and events.

```bash
python -m baselines.run --model cnn --fold 0 --cancer STAD \
  --config configs/STAD_full.yaml --mask-dir outputs/evaluation/full/missing/STAD \
  --device cuda:0
```

Choose a fold from 0 through 4. The default device is CPU. Full-batch training
can use substantial memory. Each run writes aggregate C-indices for the 15
fixed subsets and each random mask repetition to
`outputs/baselines/<model>/<cancer>/fold_<i>.csv`. Use a new `--output-root`
for repeat experiments. Five fold files can be used with
[`modality_attribution.py`](../scripts/modality_attribution.py).
Keep source features, patient-level masks and the training reference bank private.

| Model | Implementation |
| --- | --- |
| `concat` | Four vector projections, presence flags and a Cox MLP |
| `cnn` | 1D convolutions on the concatenated vectors and flags |
| `transformer` | A two-layer encoder over 64-feature patches of the same vector |
| `shaspec` | ShaSpec shared and specific branches with a Cox head |
| `m3care` | M3Care inspired imputation using up to 96 inner-training references |
| `mcat` | [MCAT](https://github.com/mahmoodlab/MCAT) pathology co-attention with RNA, mutation and clinical tokens |
| `healnet` | [HEALNet](https://github.com/konst-int-i/healnet) latent fusion with missing-modality updates skipped |

The last four are project adaptations. Only `healnet` requires the external
HEALNet implementation. Make its `healnet.py` and dependencies importable
so `from healnet import HealNet` works. The adapter needs the upstream
`latents`, `layers` and `to_logits` attributes. Upstream code is excluded here.

## Interpretation

- Pathology combines global features and the local mean. MCAT and HEALNet
  use one global token and eight pooled local tokens. RNA combines global and
  flattened local features. Mutation uses flattened node features without edges.
  Clinical features are TF–IDF vectors of token IDs. Input encoders differ
  from the full model, so performance reflects the whole prediction system.
- The inner split holds out 20% of training patient groups. TF–IDF and scaling
  are fitted on the remaining groups. Training drops pathology with probability
  0.06 and other inputs with probability 0.05, retaining at least one input.
  M3Care now excludes a training query's direct self-match in the similarity
  weights even when the training set exceeds the reference bank size.
- Early stopping averages natural and masked validation Cox losses. Historical
  validation mask rates are 0.50 for concat, ShaSpec and M3Care and 0.05 for
  the rest, with a 1.2 multiplier for pathology. Pass the same
  `--validation-rate 0.05` to every baseline for a controlled comparison.
  Check the full model's checkpoint selection protocol separately.
