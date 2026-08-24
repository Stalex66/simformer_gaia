[Back to the project README](../../../README.md) ·
[Multi-bin age-resampled evaluation](../multi_bin_age_resampled/README.md)

# Natural-prior streaming model posterior evaluation

- Evaluation date: 2026-08-19
- Slurm job: `40258236` (`COMPLETED`, exit code 0, runtime 01:42:23)
- Evaluator source commit: `9901ef2` (`Prepare young-star posterior handoff`)
- True-young CMD follow-up: 2026-08-20, Slurm job `40563550`, source commit `2668be9`
- True-old CMD follow-up: 2026-08-20, Slurm job `40595228` (`COMPLETED`, runtime 01:59:14)

## Executive summary

This report evaluates the completed streaming Simformer that distributed rare young stars across
training batches while preserving the catalog's natural age distribution. It is the baseline for
the newer explicitly age-resampled model. The scientific target is the posterior event probability

$$
Y=\mathbf{1}[\mathrm{logAge}\leq7.8],\qquad p_Y(x)=P(Y=1\mid x),
$$

as well as the calibration and sharpness of the complete `logAge` posterior.

The baseline learned useful age information. Its young-star average precision is `0.417`, compared
with the evaluated sample's `0.0297` prevalence baseline. Its Brier score is `0.02492`, about 13.4%
better than the constant-prevalence score on the same cases. True young stars receive mean posterior
young mass `0.0985` and median mass `0.0605`.

At the fixed $p_Y\geq0.10$ CMD operating point, the model recovers 169 of 515 true-young stars
(`32.82%`) while falsely classifying 147 of 15,869 true-old stars as young (`0.926%`). The selected
set contains 169 true positives and 147 false positives, corresponding to `53.48%` precision on
this prevalence-biased validation population.

The complete age posterior is reasonably but not perfectly calibrated. The central 50% interval
covers `50.9%` of cases, while the 80% and 90% intervals cover only `77.6%` and `87.5%`. The latter
two results indicate mild tail overconfidence. The posterior mean also has a `+0.071` dex age bias.

The paired evidence-removal stress test behaves in the correct aggregate direction. Removing all
measured values while preserving the real missingness and uncertainty metadata raises mean CRPS
from `0.2037` to `0.2159` and posterior standard deviation from `0.3161` to `0.3233`. The changes are
statistically clear but modest, showing that the selection/missingness metadata retains substantial
information and/or that the model uses measured values only moderately.

### Headline results

| Quantity | Result | Reference or interpretation |
| --- | ---: | --- |
| Young-probability cases | 8,192 | 243 true young stars |
| Average precision | 0.41748 | 0.02966 prevalence baseline |
| Brier score | 0.02492 | 0.02878 constant-prevalence score |
| Log loss | 0.11040 | Lower is better |
| True-young recovery at $p_Y\geq0.10$ | 169 / 515 (32.82%) | All true-young validation stars |
| True-old false-positive rate at $p_Y\geq0.10$ | 147 / 15,869 (0.926%) | All true-old validation stars |
| Mean `logAge` CRPS | 0.20366 | Full naturally available evidence |
| Mean posterior `logAge` SD | 0.31614 dex | Full naturally available evidence |
| 50% / 80% / 90% coverage | 0.509 / 0.776 / 0.875 | Central credible intervals |
| Metadata-only CRPS | 0.21587 | 0.01221 worse than full evidence |
| Metadata-only posterior SD | 0.32332 dex | 0.00718 broader than full evidence |

This run does **not** establish catalog-wide calibration of $p_Y$. The legacy saved validation set
contains about 3.14% young stars, versus 0.76% in the source catalog, because its old row-group
candidate sampler was not proportional to row-group size. Those rows were genuinely excluded from
training, so posterior-quality and paired degradation tests remain useful, but prevalence-based
reliability cannot be transported directly to the source catalog.

## Data, checkpoint, and code provenance

| Item | Exact source |
| --- | --- |
| Training parquet | `/n/holystore01/LABS/itc_lab/Lab/to-Sebastian/filledNANs_emulator_galaxyfull/galaxia_clusters_fields1234_balanced_young_filledNANs.parquet` |
| Catalog size | 69,121,949 rows; 34,876,983,088 bytes |
| Checkpoint | `model_checkpoint_astro_fields1234_streaming/best_model.pkl` |
| Checkpoint SHA-256 | `01292231901dc0f2a91148a9a3ab82e9f121477c2c6052dd8e01e7cdfca28d6b` |
| Saved setup | `model_checkpoint_astro_fields1234_streaming/astro_training_setup.json` |
| Setup SHA-256 | `16b517105766c5499b3c2ad0e7054a8511ec8b59d261ce6d2ddad460c8308dbd` |
| Training log | `train_26173155.out` (server-local, ignored by Git) |
| Evaluator | `evaluate_astro_model.py` at commit `9901ef2` |
| Raw evaluation output | `/n/home12/sratzenboeck/code/AstroSimformer/evaluation_outputs_astro_fields1234_natural_prior_full_20260819` |
| True-young CMD output | `/n/home12/sratzenboeck/code/AstroSimformer/evaluation_outputs_astro_fields1234_natural_prior_young_cmd_20260820` |
| True-old CMD output | `/n/home12/sratzenboeck/code/AstroSimformer/evaluation_outputs_astro_fields1234_natural_prior_old_cmd_20260820` |

The evaluation reconstructs the exact 16,384 validation row IDs stored in the setup JSON, verifies
the IDs, and confirms that they were excluded from every streaming training epoch. It does not use
`--strict-holdout`, which is incompatible with the saved streaming-validation protocol.

## How the model was trained

The model streamed the full parquet rather than loading a fixed subset into memory. It used batches
of 1,024 and 67,486 optimizer steps per epoch. `age_stratified_batches=true` distributed young rows
across batches at the unchanged source fraction `0.0075967`, corresponding to about 7.8 expected
young stars per batch. It did not oversample young stars, duplicate rows, or change the effective
training prior. This distinction matters: the checkpoint learns the natural-prior joint model,
whereas the newer age-bin run deliberately trains under a different age proposal and requires prior
correction at evaluation/deployment time.

The model has 624,070 parameters. Its transformer has four layers, four attention heads, attention
size 64, and widening factor 4. Training used AdamW with initial learning rate `1e-3`, weight decay
`1e-4`, a cosine schedule, and parameter EMA decay `0.999`. Training stopped after 46 complete
epochs; validation loss selected epoch 26 (`225.15`) as `best_model.pkl`.

There are eight physical/theta nodes (`feh`, `m_init`, `logAge`, `rad`, `logL`, `logT`, `logg`,
`Av`) and 31 observable nodes. The observable set contains 19 base measurements, observed parallax
SNR, and 11 derived colors. Naturally missing values are excluded from the posterior condition
mask. Per-node uncertainty and availability features, survey detection summaries, the naturally
observed fraction, and `Av_2d_infinity` are also provided. The posterior is therefore conditioned
on both measured values and the real missingness/selection pattern.

The training mask mixture exposed the model to full and partial posterior queries: 50% of masks use
the posterior branch, each naturally available posterior node is retained with probability 0.7 in
that branch, and 15% use the joint/no-value branch. This provides training support for the nested
information-removal evaluation below.

## Evaluation design

The completed evaluation used:

```bash
python -u evaluate_astro_model.py \
  --checkpoint model_checkpoint_astro_fields1234_streaming/best_model.pkl \
  --test-source validation \
  --output-dir evaluation_outputs_astro_fields1234_natural_prior_full_20260819 \
  --young-logage-max 7.8 \
  --young-probability-cases 8192 \
  --young-probability-samples 512 \
  --young-probability-bins 10 \
  --information-degradation-cases 2048 \
  --information-degradation-samples 256 \
  --information-degradation-fractions 1,0.75,0.5,0.25,0 \
  --information-degradation-bins 5 \
  --corner-cases 0 \
  --posterior-mean-cases 0 \
  --tarp-cases 0
```

No prior correction was used because the training batches preserved the source age prior. No
post-calibration intercept was fitted because the legacy validation set is not representative of
the source population.

### Thresholded Gaia CMD procedure

The CMD diagnostics are thresholded classification views of the same posterior event probability;
they are not separate point-age estimators. The evaluator reconstructed all 16,384 saved validation
rows and split them at `logAge <= 7.8`, including stars exactly on the young boundary. This produced
515 true-young and 15,869 true-old cases. For each case, it drew 512 posterior samples while
conditioning on all naturally available measurements and metadata, then computed

$$
p_Y(x)=\frac{1}{512}\sum_{s=1}^{512}
\mathbf{1}[\mathrm{logAge}_s\leq7.8].
$$

Because this checkpoint retained the natural training prior, the plotted score is the raw model
posterior: no prior correction or post-calibration was applied. A star was classified as young when
$p_Y\geq0.10$. The 10% threshold was fixed in advance for these diagnostics and was not optimized on
the validation labels.

CMD positions use simulated-truth quantities so intrinsically valid stars remain in the morphology
view even when Gaia measurements are naturally missing. The horizontal coordinate is
`GAIA_GAIA3.Gbp_mag - GAIA_GAIA3.Grp_mag`; the vertical coordinate is
`GAIA_GAIA3.G_mag - 5*log10(rad_kpc) - 10`. Thus the plot describes where recovery occurs in the
simulated population, not a directly observable catalog-selection diagram.

### Probability and posterior metrics

For each calibration case, $p_Y(x)$ is the fraction of posterior `logAge` samples at or below 7.8.
The evaluation reports reliability bins, precision-recall, average precision, Brier score

$$
\mathrm{Brier}=\frac1N\sum_i(p_i-y_i)^2,
$$

log loss, and equal-count-bin expected calibration error. Average precision tests ranking, not
calibration; its no-skill baseline is the positive prevalence in the evaluated cases.

The full posterior is evaluated using empirical CRPS

$$
\mathrm{CRPS}=\frac1S\sum_s|z_s-y|
-\frac{1}{2S^2}\sum_{s,r}|z_s-z_r|,
$$

PIT/rank uniformity, central credible-interval coverage, posterior standard deviation, and secondary
location summaries. CRPS rewards both calibration and sharpness.

### SNR, natural availability, and controlled removal

The baseline posterior is grouped by absolute observed parallax SNR and, separately, by the number
of naturally detected base measurements. These are observational strata: their stellar populations
can differ, so they do not identify a causal effect of SNR or survey coverage.

The controlled stress test is paired. For each star, one deterministic ordering of naturally
available observable value nodes is generated; nested prefixes retain nominal fractions
`1, 0.75, 0.5, 0.25, 0`. Detection flags, uncertainty features, dust context, and other global
metadata remain fixed. The zero-value condition is therefore **metadata-only**, not prior-only and
not a simulated counterfactual non-detection.

## Holdout age distribution

![Saved validation logAge distribution](test_logage_distribution.png)

The exact validation rows are training-excluded, but the legacy candidate scan overrepresents young
row groups. The full saved validation set is 3.143% young. The randomly selected 8,192 probability
cases contain 243 young stars, or 2.966%, while the training/source fraction is 0.760%. This is why
the reliability comparison below must not be read as a source-population calibration curve.

## Young-star probability results

| Quantity | Result | Interpretation |
| --- | ---: | --- |
| Evaluation cases | 8,192 | 243 true young stars |
| Observed young fraction | 0.02966 | Biased legacy holdout prevalence |
| Training/source young fraction | 0.00760 | Prior learned by this checkpoint |
| Mean predicted $p_Y$ | 0.00894 | Close to training/source prevalence |
| Brier score | 0.02492 | Lower is better |
| Constant-holdout-prevalence Brier | 0.02878 | Same-case reference |
| Brier skill | 0.134 | Useful discrimination on these cases |
| Log loss | 0.11040 | Proper probability score |
| ECE | 0.02073 | Dominated by holdout/training prevalence mismatch |
| Average precision | 0.41748 | Strong versus 0.02966 no-skill baseline |

![Young-star reliability](young_probability_reliability.png)

The reliability points sit above the diagonal, most visibly in the highest-probability bin
(`0.0746` predicted versus `0.2271` observed). This is consistent with the validation sample's
higher young prevalence. It is not evidence that an intercept fitted on this validation set would
be valid for the source catalog; fitting one here would encode the sampling artifact.

![Young-star precision-recall](young_probability_precision_recall.png)

Ranking is clearly better than chance over most recall levels. Separating cases by their true label
shows that the posterior places useful young mass on true young stars:

| Group | Cases | Mean $p_Y$ | Median $p_Y$ | Zero sampled mass | $p_Y\geq0.01$ | $p_Y\geq0.10$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| True old | 7,949 | 0.00620 | 0.00000 | 68.8% | 12.3% | 1.12% |
| True young | 243 | 0.09852 | 0.06055 | 4.53% | 81.1% | 34.2% |

With 512 posterior draws, raw probabilities have resolution `1/512 = 0.001953`. Rare-event
probabilities near the 0.76% source prevalence still have substantial Monte Carlo noise, so larger
posterior sample counts are preferable for final deployment-level calibration.

## Thresholded classification across the Gaia CMD

### True-young recovery

![Recovered and missed true-young stars across the Gaia CMD](young_star_recovery_cmd.png)

At the fixed $p_Y\geq0.10$ threshold, 169 of all 515 true-young validation stars are recovered and
346 are missed, for a recovery fraction of `0.3282`. Each panel repeats the full true-young CMD in
gray and highlights one threshold outcome. The colored points show that both recovered and missed
objects span the simulated young-star sequence; the figure is therefore a morphology diagnostic,
not evidence for a clean CMD cut.

### True-old false positives

![False-positive and correctly rejected true-old stars across the Gaia CMD](old_star_false_positive_cmd.png)

At the same threshold, 147 of 15,869 true-old stars are false positives and 15,722 are correctly
rejected, giving a false-positive rate of `0.009263`. Each panel again shows the full true-old CMD
in gray and highlights one classification outcome. False positives are distributed across the
simulated old-star CMD rather than forming a single clean morphology cut. Together, the two CMD
diagnostics give the complete threshold confusion counts: 169 true positives, 346 false negatives,
147 false positives, and 15,722 true negatives.

## Full `logAge` posterior results

| Metric | Full-information result | Assessment |
| --- | ---: | --- |
| Mean CRPS | 0.20366 | Baseline proper score |
| Mean posterior SD | 0.31614 dex | Aggregate sharpness |
| Mean posterior-age bias | +0.07130 dex | Ages biased somewhat old |
| RMSE of posterior mean | 0.48432 dex | Secondary location metric |
| Median absolute error | 0.28190 dex | Secondary location metric |
| PIT mean | 0.48358 | Slightly below ideal 0.5 |
| PIT KS distance | 0.04150 | Mild non-uniformity at this sample size |
| 50% interval coverage | 0.5093 | Consistent with nominal |
| 80% interval coverage | 0.7759 | 2.4 percentage points low |
| 90% interval coverage | 0.8755 | 2.5 percentage points low |

The central posterior is well calibrated at the 50% level, but the 80% and 90% intervals are too
narrow in aggregate. For 2,048 cases, the 90% coverage standard error is about 0.0073, making the
2.45-point shortfall scientifically meaningful rather than just plot noise.

## Information dependence and degradation

| Values retained | Mean conditioned nodes | CRPS | Posterior SD | 90% coverage | Young AP |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100% | 6.65 | 0.20366 | 0.31614 | 0.8755 | 0.3683 |
| 75% | 4.51 | 0.20583 | 0.31750 | 0.8760 | 0.3928 |
| 50% | 3.02 | 0.20845 | 0.31906 | 0.8750 | 0.3641 |
| 25% | 1.29 | 0.21237 | 0.32082 | 0.8716 | 0.3196 |
| 0% (metadata-only) | 0.00 | 0.21587 | 0.32332 | 0.8667 | 0.3156 |

![Controlled evidence removal](posterior_information_degradation.png)

Both CRPS and posterior width worsen monotonically in aggregate as measured values are removed. In
the paired full-versus-metadata-only comparison, CRPS increases by `0.01221 ± 0.00153` and posterior
SD increases by `0.00718 ± 0.00113`. The corresponding changes are positive for about 58.6% and
58.5% of individual stars. Per-star monotonicity is not required because a surprising measurement
can broaden or shift an individual posterior.

The overall effect is modest: metadata-only CRPS is about 6.0% worse and posterior SD about 2.3%
larger than with all naturally available values. This is evidence that the model responds to value
information, but it also motivates a future ablation that separately removes detection metadata,
uncertainties, and dust context in combinations that remain valid under the training distribution.

## SNR and natural measurement availability

![Posterior quality by information](posterior_quality_by_information.png)

Only 742 of the 2,048 information cases have detected parallax. Across their five SNR bins, CRPS
increases from `0.119` to `0.262`, posterior SD from `0.248` to about `0.362`, and 90% coverage falls
to `0.819` in the highest-SNR bin. This is counter to a naive expectation that larger SNR should
always improve inference. It should not be interpreted causally: the SNR bins contain different
stellar populations, and the highest-SNR group also has a `+0.151` dex mean age bias. Nevertheless,
the conditional undercoverage in that group is a real diagnostic that should be investigated.

Natural availability is non-monotonic as expected for observational strata. Cases with 4--7 base
measurements have the best CRPS (`0.186`) and nearly nominal 90% coverage (`0.895`), while cases
with one measurement have CRPS `0.202` and coverage `0.862`, and cases with 8--18 measurements have
CRPS `0.204` and coverage `0.873`. These differences combine information content with changes in
the underlying star populations and selection functions.

Young-event metrics within individual SNR bins are not reliable: the five bins contain only
1, 1, 2, 4, and 6 young stars. The full calibration sample and the controlled paired removal test
should carry more interpretive weight.

## Conclusions and limitations

1. The baseline is a useful young-star ranker and assigns non-negligible young posterior mass to
   most true young stars.
2. The full `logAge` posterior is close to calibrated centrally but mildly overconfident in its
   80% and 90% tails, with a positive age bias.
3. Posterior quality and sharpness degrade in the expected direction when values are withheld,
   although the response is small because selection/missingness metadata remains available.
4. The SNR and availability plots expose conditional structure but are observational comparisons;
   they should not be treated as controlled feature ablations.
5. The legacy validation prevalence prevents a catalog-wide claim about calibration of $p_Y$ and
   must not be used to fit a deployment post-calibrator.

The explicitly age-resampled model should be evaluated after training stops using its proportional,
source-representative saved validation set. Its posterior samples must first be corrected from the
multi-bin training proposal back to the source prior. That evaluation, not this baseline run, is the
decisive test of source-population young-star probability calibration.
