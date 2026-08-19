[Back to the project README](../../../README.md) ·
[Completed natural-prior evaluation](../natural_prior_baseline/README.md)

# Multi-bin age-resampled model evaluation

This page tracks the evaluation of the model trained with an explicitly rebalanced `logAge`
proposal. It is intentionally separate from the completed natural-prior baseline because the two
models learn under different age priors and require different probability treatment.

## Current status

| Item | Status |
| --- | --- |
| Training run | Slurm job `39632315`, run name `astro-fields1234-agebins10` |
| Training state | Active as of 2026-08-19 09:45 EDT; epoch 119 was in progress |
| Best completed epoch observed then | Epoch 117, validation loss `229.424` |
| Active checkpoint | `model_checkpoint_astro_fields1234_streaming_agebins10/best_model.pkl` |
| Final checkpoint | Pending; the active file can still be replaced by training |
| Final evaluation | Pending |
| Final plots | Pending |

Do not interpret or publish an evaluation of the active checkpoint as the final result. After the
training job ends, first copy or otherwise freeze the selected checkpoint, record its hash and best
epoch, and then run the evaluation below.

## Why this model is evaluated separately

The completed baseline preserved the catalog's natural young-star fraction. This model instead
uses seven `logAge` bins with boundaries

```text
7.2, 7.5, 7.8, 8.5, 9.2, 9.8
```

and normalized training-proposal fractions

```text
0.035, 0.025, 0.040, 0.100, 0.150, 0.250, 0.400
```

The first three bins make the training proposal 10% young for the event
`logAge <= 7.8`, compared with about 0.760% in the source catalog. Rows are thinned without
replacement; no synthetic duplicates are introduced. The proposal retains about 7.497% of the
source catalog, giving approximately 5.18 million rows and 5,060 optimizer steps per epoch.

The saved proportional validation draw contains about 0.812% young stars and is therefore much
closer to the source catalog than the legacy baseline validation set. Posterior samples still
inherit the rebalanced training proposal, so all reported deployment-scale posterior metrics must
restore the source age-bin prior through importance weighting.

## Planned evaluation

The final run will use the exact training-excluded validation row IDs saved in
`astro_training_setup.json`. Young-star probability diagnostics use 8,192 cases with 512 posterior
samples per case. Full-posterior and evidence-removal diagnostics use a disjoint set of 2,048 cases,
256 posterior samples, and five nested evidence levels.

```bash
python -u evaluate_astro_model.py \
  --checkpoint model_checkpoint_astro_fields1234_streaming_agebins10/best_model.pkl \
  --test-source validation \
  --output-dir evaluation_outputs_astro_fields1234_agebins10_final \
  --young-logage-max 7.8 \
  --young-probability-cases 8192 \
  --young-probability-samples 512 \
  --young-probability-bins 10 \
  --young-probability-target-logage-bin-fractions source \
  --young-probability-post-calibration-fraction 0.5 \
  --information-degradation-cases 2048 \
  --information-degradation-samples 256 \
  --information-degradation-fractions 1,0.75,0.5,0.25,0 \
  --information-degradation-bins 5 \
  --corner-cases 0 \
  --posterior-mean-cases 0 \
  --tarp-cases 0
```

`--young-probability-target-logage-bin-fractions source` applies the source-to-proposal age-bin
importance weights to posterior samples. The evaluator must report the resulting per-case effective
sample size so that noisy prior-corrected probabilities are visible. The optional intercept-only
post-calibrator is fitted on one half of the probability holdout and scored on the untouched half;
it is not part of the checkpoint.

## Results

These entries remain pending until training has stopped and the evaluated checkpoint is frozen.

| Quantity | Multi-bin age-resampled result | Natural-prior baseline |
| --- | ---: | ---: |
| Evaluated checkpoint SHA-256 | Pending | `01292231901d...` |
| Best epoch | Pending | 26 |
| Young-probability cases | Pending | 8,192 |
| Holdout young fraction | Pending | 0.02966 (legacy-biased) |
| Mean source-prior-corrected young probability | Pending | Not applicable |
| Prior-correction mean ESS | Pending | Not applicable |
| Brier score | Pending | 0.02492 |
| Constant-prevalence Brier score | Pending | 0.02878 |
| Log loss | Pending | 0.11040 |
| Expected calibration error | Pending | 0.02073 |
| Average precision | Pending | 0.41748 |
| Mean `logAge` CRPS | Pending | 0.20366 |
| Mean posterior `logAge` SD | Pending | 0.31614 dex |
| 50% / 80% / 90% coverage | Pending | 0.509 / 0.776 / 0.875 |
| Metadata-only `logAge` CRPS | Pending | 0.21587 |
| Metadata-only posterior `logAge` SD | Pending | 0.32332 dex |

The baseline column is context only. Its validation sample overrepresents young stars, whereas this
run's validation design is source-representative. Probability scores should be compared only after
the final report states the evaluated populations and transformations explicitly.

## Plot inventory

The completed evaluation page will show every final plot rather than linking to an external output
directory.

| Plot | Status |
| --- | --- |
| Saved validation `logAge` distribution | Pending |
| Raw young-probability reliability | Pending |
| Source-prior-corrected reliability | Pending |
| Post-calibrated reliability, if retained | Pending |
| Young-probability precision-recall | Pending |
| Posterior quality by parallax SNR and natural availability | Pending |
| Controlled evidence-removal stress test | Pending |

## Completion checklist

- Confirm the Slurm job ended cleanly and identify the selected best epoch.
- Freeze the checkpoint and record checkpoint/setup SHA-256 hashes.
- Verify exact saved validation-row reconstruction and training exclusion.
- Report raw and source-prior-corrected probability metrics separately.
- Report importance-sampling effective sample size, including its lower tail.
- Compare Brier score with the same-case constant-prevalence score and average precision with
  prevalence.
- Report PIT behavior, central interval coverage, CRPS, posterior width, and age bias.
- Check controlled degradation across all five evidence levels.
- Add every generated evaluation plot to this directory and embed it in this page.
- Replace every `Pending` result above and update the short comparison in the project README.
