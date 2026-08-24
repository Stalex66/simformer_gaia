[Back to the project README](../../../README.md) ·
[Completed natural-prior evaluation](../natural_prior_baseline/README.md)

# Multi-bin age-resampled model evaluation

- Evaluation date: 2026-08-24
- Training job: `39632315` (`TIMEOUT` after 2-23:00:14; best fully completed epoch 420)
- Evaluation job: `41565057` (`COMPLETED`, exit code 0, runtime 03:42:39)
- Evaluated checkpoint: immutable epoch-420 snapshot
- Evaluation status: completed, including all nine planned plots

## Executive summary

This report evaluates the Simformer trained with an explicitly rebalanced seven-bin `logAge`
proposal. The first three proposal bins contain 10% young stars for the event

$$
Y=\mathbf{1}[\mathrm{logAge}\leq7.8],\qquad p_Y(x)=P(Y=1\mid x),
$$

compared with `0.7597%` in the source catalog. Because the learned posterior inherits the training
proposal, raw young probabilities are not deployment probabilities. The primary probability
results below importance-weight posterior samples back to the source age-bin prior.

On 8,192 source-representative validation cases, the source-prior-corrected young probability has
average precision `0.22320` against a `0.00793` prevalence baseline. Its Brier score is `0.007062`,
about 10.3% better than the same-case constant-prevalence score of `0.007872`. Prior correction is
numerically stable at 512 posterior draws: mean effective sample size is `453.80`, the 10th
percentile is `358.56`, and the minimum is `140.13`.

The uncalibrated corrected probabilities underpredict the held-out young fraction. An optional
intercept-only calibrator, fitted on one half of the probability cases, brings the untouched test
half's mean probability from `0.00557` to `0.00785` versus `0.00757` observed. On that same test
half, Brier score improves from `0.006667` to `0.006592` and ECE from `0.003709` to `0.002227`.
This calibrator is an evaluation-layer adjustment, not part of the checkpoint.

The corrected complete `logAge` posterior is well calibrated on the 2,048-case posterior subset.
Its mean CRPS is `0.16206`, mean posterior standard deviation is `0.31280` dex, and central
50%/80%/90% coverage is `0.515`/`0.804`/`0.899`. Removing all observable values while retaining
missingness, uncertainty, and survey metadata worsens CRPS to `0.17115` and broadens the posterior
to `0.32987` dex, the expected aggregate directions.

At the fixed post-adjustment threshold $p_Y\geq0.10$, the model recovers 49 of 133 true-young
validation stars (`36.84%`) and falsely classifies 130 of 16,251 true-old stars (`0.800%`). The
threshold was fixed for the diagnostic and was not optimized on validation labels.

## Run and checkpoint status

| Item | Status |
| --- | --- |
| Original training run | Slurm job `39632315`, run name `astro-fields1234-agebins10` |
| Original terminal state | `TIMEOUT` on 2026-08-21 after epoch 420 completed |
| Selected checkpoint | Epoch 420; validation loss `221.638`, training loss `229.711` |
| Frozen snapshot | `evaluation_checkpoint_snapshots/agebins10_job39632315_epoch420/best_model.pkl` |
| Full evaluation | Slurm job `41565057`, `COMPLETED` with exit code 0 |
| Warm-start continuation | Slurm job `41564321`; separate experiment, not allowed to modify this snapshot or report |

The training job reached its wall-time limit rather than exiting normally. The evaluated file is
nevertheless the best checkpoint from a fully completed epoch, copied to an immutable snapshot
before evaluation. The warm-start continuation writes to a separate directory. If it eventually
selects a better checkpoint, that checkpoint requires its own frozen manifest and evaluation; it
does not invalidate or silently replace the result documented here.

## Data, checkpoint, and code provenance

| Item | Exact source |
| --- | --- |
| Training parquet | `/n/holystore01/LABS/itc_lab/Lab/to-Sebastian/filledNANs_emulator_galaxyfull/galaxia_clusters_fields1234_balanced_young_filledNANs.parquet` |
| Catalog size | 69,121,949 rows |
| Source training job | `39632315` |
| Best completed epoch | 420 |
| Frozen checkpoint SHA-256 | `79ed84f7a5615f23539ef2dd995ccd86d27f61ea458b3f8b6f0af90345cc16d1` |
| Frozen setup SHA-256 | `18183f9d32aeeed584f2fab2089c2fbafa78c3b0747a68e1dd5b36c518f04a5f` |
| Frozen manifest | `evaluation_checkpoint_snapshots/agebins10_job39632315_epoch420/FROZEN_CHECKPOINT.json` |
| Evaluator base commit | `2668be9` (`Handle young-age boundary consistently`) |
| Evaluator source SHA-256 | `e8b7db93e02c426b509ab4dd996599eebf303b102426f7f76edbc8f47e2c88a7` |
| Evaluation Slurm job | `41565057` |
| Raw evaluation output | `evaluation_outputs_astro_fields1234_agebins10_epoch420_frozen_full_20260824/` |

The evaluator reconstructed all 16,384 global validation row IDs stored in the frozen setup,
verified the IDs, and confirmed that the saved streaming validation protocol excluded them from
training. The full validation draw contains 133 young stars (`0.8118%`). The randomly selected
8,192 probability cases contain 65 young stars (`0.7935%`), close to the `0.7597%` source
prevalence. The 2,048 posterior cases are disjoint from the probability cases.

## Training proposal and probability treatment

The seven `logAge` bins use boundaries

```text
7.2, 7.5, 7.8, 8.5, 9.2, 9.8
```

and normalized training-proposal fractions

```text
0.035, 0.025, 0.040, 0.100, 0.150, 0.250, 0.400
```

Rows were thinned without replacement; no synthetic duplicates were introduced. The proposal
retained about 7.497% of the source catalog, or approximately 5.18 million rows and 5,060 optimizer
steps per epoch.

For posterior samples in age bin $b$, the source correction uses weights proportional to
$q_{\mathrm{source}}(b)/q_{\mathrm{train}}(b)$ and renormalizes them within each case. The reported
effective sample size is

$$
\mathrm{ESS}=\frac{(\sum_s w_s)^2}{\sum_s w_s^2}.
$$

The optional post-calibrator adds one fitted intercept to the corrected probability's log odds. It
uses 4,096 fitting cases and is scored on 4,096 untouched cases; because it is monotone, it changes
calibration but not ranking on a fixed case set.

## Evaluation command

```bash
python -u evaluate_astro_model.py \
  --checkpoint evaluation_checkpoint_snapshots/agebins10_job39632315_epoch420/best_model.pkl \
  --test-source validation \
  --output-dir evaluation_outputs_astro_fields1234_agebins10_epoch420_frozen_full_20260824 \
  --young-logage-max 7.8 \
  --young-probability-cases 8192 \
  --young-probability-samples 512 \
  --young-probability-bins 10 \
  --young-probability-target-logage-bin-fractions source \
  --young-probability-post-calibration-fraction 0.5 \
  --young-cmd-samples 512 \
  --old-cmd-samples 512 \
  --young-cmd-probability-threshold 0.10 \
  --information-degradation-cases 2048 \
  --information-degradation-samples 256 \
  --information-degradation-fractions 1,0.75,0.5,0.25,0 \
  --information-degradation-bins 5 \
  --corner-cases 0 \
  --posterior-mean-cases 0 \
  --tarp-cases 0
```

## Holdout age distribution

![Saved validation logAge distribution](test_logage_distribution.png)

The exact saved validation rows are training-excluded and were sampled with proportional
row-group selection. Their `0.8118%` young fraction agrees closely with the source population,
unlike the legacy baseline's prevalence-biased validation draw.

## Young-star probability results

### Raw and source-prior-corrected probabilities

| Quantity | Raw proposal-prior posterior | Source-prior corrected |
| --- | ---: | ---: |
| Evaluation cases | 8,192 | 8,192 |
| True young stars | 65 | 65 |
| Observed young fraction | 0.007935 | 0.007935 |
| Mean predicted $p_Y$ | 0.032289 | 0.004767 |
| Brier score | 0.010092 | 0.007062 |
| Constant-prevalence Brier | 0.007872 | 0.007872 |
| Log loss | 0.045191 | 0.029544 |
| Equal-count-bin ECE | 0.024354 | 0.003688 |
| Average precision | 0.20320 | 0.22320 |
| No-skill AP baseline | 0.007935 | 0.007935 |

The raw posterior reflects the deliberately young-heavy training proposal and therefore
overpredicts young stars in the source-representative holdout. Age-bin importance weighting fixes
most of that prior mismatch and produces useful probability skill. Its mean remains low relative
to observed prevalence, motivating the separately assessed intercept calibration below.

![Raw young-probability reliability](young_probability_reliability.png)

![Source-prior-corrected young-probability reliability](young_probability_reliability_prior_corrected.png)

![Young-probability precision-recall](young_probability_precision_recall.png)

### Importance-sampling stability

| ESS summary from 512 samples | Result |
| --- | ---: |
| Mean | 453.80 |
| Minimum | 140.13 |
| 10th percentile | 358.56 |
| Median | 477.91 |
| 90th percentile | 508.88 |
| Maximum | 512.00 |

Even the minimum retains about 27% of the nominal 512 draws, while the median retains more than
93%. The lower tail is visible but does not indicate widespread weight collapse.

### Held-out post-calibration check

| Quantity on untouched 4,096-case test half | Before intercept | After intercept |
| --- | ---: | ---: |
| True young stars | 31 | 31 |
| Observed young fraction | 0.007568 | 0.007568 |
| Mean predicted $p_Y$ | 0.005569 | 0.007853 |
| Brier score | 0.006667 | 0.006592 |
| Log loss | 0.028960 | 0.028606 |
| Equal-count-bin ECE | 0.003709 | 0.002227 |

The fitted logit intercept is `+0.38485`. It improves every reported proper/calibration score on
the untouched half, although the Brier improvement is modest. The test-half average precision is
`0.21928`; it is unchanged by the monotone intercept transform.

![Post-calibrated young-probability reliability](young_probability_reliability_post_calibrated.png)

## Thresholded classification across the Gaia CMD

The CMD diagnostics evaluate all 16,384 validation stars, not just the probability subset. For
each star the evaluator draws 512 posterior samples, applies source age-bin importance weighting
and the held-out intercept adjustment, and classifies the star as young when $p_Y\geq0.10$.

CMD positions use simulated-truth quantities so intrinsically valid stars remain visible despite
naturally missing Gaia measurements. The horizontal coordinate is
`GAIA_GAIA3.Gbp_mag - GAIA_GAIA3.Grp_mag`; the vertical coordinate is
`GAIA_GAIA3.G_mag - 5*log10(rad_kpc) - 10`. These are morphology diagnostics rather than a proposed
observable CMD selection cut.

### True-young recovery

![Recovered and missed true-young stars across the Gaia CMD](young_star_recovery_cmd.png)

At the fixed threshold, 49 of 133 true-young stars are recovered and 84 are missed, for a recovery
fraction of `0.3684`.

### True-old false positives

![False-positive and correctly rejected true-old stars across the Gaia CMD](old_star_false_positive_cmd.png)

At the same threshold, 130 of 16,251 true-old stars are false positives and 16,121 are correctly
rejected, giving a false-positive rate of `0.00800`. The selected set contains 49 true positives
and 130 false positives (`27.37%` precision on this source-representative validation population).

## Full `logAge` posterior results

| Metric | Full naturally available evidence | Assessment |
| --- | ---: | --- |
| Cases / samples per case | 2,048 / 256 | Disjoint from probability cases |
| Mean CRPS | 0.16206 | Lower is better |
| Mean posterior SD | 0.31280 dex | Posterior sharpness |
| Mean bias | -0.00667 dex | Consistent with zero at SE 0.00847 |
| RMSE of posterior mean | 0.38311 dex | Secondary location summary |
| Median absolute error | 0.22565 dex | Secondary location summary |
| PIT mean | 0.52039 | Slight shift above 0.5 |
| PIT KS distance | 0.05425 | Modest deviation from uniformity |
| 50% central coverage | 0.51465 | Nominal 0.50 |
| 80% central coverage | 0.80420 | Nominal 0.80 |
| 90% central coverage | 0.89941 | Nominal 0.90 |

Coverage is within about two percentage points of nominal at all three levels. The mean bias is
smaller than one standard error, and the PIT mean indicates only a small residual asymmetry.

## Posterior quality by observed information

![Posterior quality by parallax SNR and natural availability](posterior_quality_by_information.png)

Parallax-SNR and natural-availability bins are observational strata, so their stellar populations
can differ and the curves are not causal effects. They show the expected broad pattern that the
best-observed subsets can achieve sharper, lower-CRPS age posteriors, while also exposing
population heterogeneity that a single aggregate score would hide.

## Controlled evidence-removal stress test

The controlled test uses the same 2,048 stars at every level. Nested prefixes retain nominal
fractions `1, 0.75, 0.5, 0.25, 0` of each star's naturally available observable values. Detection
flags, uncertainty features, dust context, and other global metadata remain fixed. The final level
is therefore metadata-only, not prior-only and not a counterfactual non-detection.

| Retained value fraction | Mean CRPS | Mean posterior SD | 90% coverage | Young AP | Young Brier |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1.00 | 0.16206 | 0.31280 | 0.8994 | 0.55637 | 0.00831 |
| 0.75 | 0.16431 | 0.31700 | 0.8999 | 0.53419 | 0.00833 |
| 0.50 | 0.16575 | 0.32065 | 0.8989 | 0.55308 | 0.00828 |
| 0.25 | 0.16793 | 0.32520 | 0.8970 | 0.48844 | 0.00872 |
| 0.00 | 0.17115 | 0.32987 | 0.8989 | 0.41233 | 0.00942 |

![Controlled evidence-removal stress test](posterior_information_degradation.png)

CRPS worsens monotonically and posterior width increases monotonically as values are removed.
Young-star ranking and Brier score fluctuate slightly at intermediate levels because only 23 young
stars occur in this subset, but both are clearly worse at metadata-only than at full evidence.
Coverage remains close to nominal throughout.

## Comparison with the natural-prior baseline

| Quantity | Multi-bin age-resampled | Natural-prior baseline |
| --- | ---: | ---: |
| Probability-holdout young fraction | 0.00793 | 0.02966 (legacy-biased) |
| Young average precision | 0.22320 corrected | 0.41748 raw |
| Brier score | 0.00706 corrected | 0.02492 raw |
| Constant-prevalence Brier | 0.00787 | 0.02878 |
| Mean `logAge` CRPS | 0.16206 | 0.20366 |
| Mean posterior `logAge` SD | 0.31280 dex | 0.31614 dex |
| 50% / 80% / 90% coverage | 0.515 / 0.804 / 0.899 | 0.509 / 0.776 / 0.875 |
| Metadata-only `logAge` CRPS | 0.17115 | 0.21587 |
| Metadata-only posterior SD | 0.32987 dex | 0.32332 dex |

The probability columns are not a controlled head-to-head comparison: the baseline evaluation
uses a young-enriched legacy holdout, whereas this evaluation uses a source-representative holdout
and corrects a deliberately changed model prior. Within each model, compare AP with that row's
prevalence and Brier with that row's constant-prevalence reference. The full-posterior results are
more directly comparable and favor the epoch-420 age-resampled checkpoint in CRPS and coverage.
