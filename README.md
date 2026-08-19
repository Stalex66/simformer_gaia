
# All-in-one simulation-based inference

Amortized Bayesian inference trains neural networks to solve stochastic inference problems using model simulations, thereby making it possible to rapidly perform Bayesian inference for any newly observed data. However, current simulation-based amortized inference methods are simulation-hungry and inflexible: They require the specification of a fixed parametric prior, simulator, and inference tasks ahead of time. Here, we present a new amortized inference method -- the Simformer -- which overcomes these limitations. By training a probabilistic diffusion model with transformer architectures, the Simformer outperforms current state-of-the-art amortized inference approaches on benchmark tasks and is substantially more flexible: It can be applied to models with function-valued parameters, it can handle inference scenarios with missing or unstructured data, and it can sample arbitrary conditionals of the joint distribution of parameters and data, including both posterior and likelihood. We showcase the performance and flexibility of the Simformer on simulators from ecology, epidemiology, and neuroscience, and demonstrate that it opens up new possibilities and application domains for amortized Bayesian inference on simulation-based models.


## Installation

Install the Python dependencies from the repo root. In this trimmed checkout the active code paths are rooted at `probjax/` and `train_interface/`; the older benchmark package layout does not apply here.

```bash
pip install -r requirements_nocuda.txt
pip install -e ./probjax
```

For CUDA machines, install the GPU requirements and the CUDA-enabled `probjax` extra:

```bash
pip install -r requirements.txt
pip install -e ./probjax[cuda]
```

## Repository layout

The repository root contains only the supported young-star workflow and its configuration:

| Path | Purpose |
| --- | --- |
| `train_astro_model_streaming.py` | Production full-catalog trainer |
| `evaluate_astro_model.py` | Posterior calibration and information-degradation suite |
| `simformer_config_astro_medium.json` | Production model/training configuration |
| `run_train.sh` | Site-specific Slurm launcher; inspect local edits before reuse |
| `train_interface/` | Astro data adapter, experiment wrapper, and trainer |
| `probjax/` | Local probabilistic/JAX model dependency |
| `tests/` | Focused regression and calibration tests |
| `archive/legacy_workflows/` | Preserved synthetic, subset-training, and point-regression experiments |
| `artifacts/` | Completed local Slurm logs, kept separate from source entry points |

Historical entry points were moved to `archive/legacy_workflows/` so they are not confused with the
posterior workflow. They remain documented and runnable for provenance but are not the recommended
handover path.

## Production training data

All current fields1234 models use this exact parquet file on the SSH/HPC filesystem:

```text
/n/holystore01/LABS/itc_lab/Lab/to-Sebastian/filledNANs_emulator_galaxyfull/galaxia_clusters_fields1234_balanced_young_filledNANs.parquet
```

It contains 69,121,949 rows (34,876,983,088 bytes on the server). There is no separate validation
parquet: the streaming trainer saves
16,384 global row IDs from this file in `astro_training_setup.json` and excludes them from every
training epoch. The evaluator reconstructs and verifies those exact IDs.

`train_astro_model_streaming.py` uses the server path above as its default. Passing it explicitly is
still recommended in submitted commands so the provenance is visible in scheduler records:

```bash
ASTRO_FIELDS1234_PARQUET=/n/holystore01/LABS/itc_lab/Lab/to-Sebastian/filledNANs_emulator_galaxyfull/galaxia_clusters_fields1234_balanced_young_filledNANs.parquet
test -r "$ASTRO_FIELDS1234_PARQUET"
```

### Astro workflow

The adapter uses `feh,m_init,logAge,rad,logL,logT,logg,Av` as theta nodes and 31
metadata-aware observable nodes: 19 Gaia/2MASS/WISE/PS1/DECam measurements, `parallax_snr`, and
available colors. Per-node features carry theta/measurement type, detectability, and normalized
log uncertainty. The global token carries detection summaries and `Av_2d_infinity`; sky
coordinates, source bookkeeping, raw `det_mask_u32`, and `distance_obs` are excluded by default.

For HPC runs over the full parquet, use the streaming launcher. It first computes full-dataset
normalization statistics, then streams normalized parquet batches into the same Simformer update
loop without materializing all 69M rows in memory. Age-stratified streaming batches are enabled
by default: the launcher uses the full-parquet `logAge <= 7.8` fraction to distribute young rows
across batches without changing per-epoch row weights.

```bash
python train_astro_model_streaming.py \
  --parquet-path /n/holystore01/LABS/itc_lab/Lab/to-Sebastian/filledNANs_emulator_galaxyfull/galaxia_clusters_fields1234_balanced_young_filledNANs.parquet \
  --checkpoint-dir model_checkpoint_astro_fields1234_streaming \
  --config-path simformer_config_astro_medium.json \
  --epochs 10 \
  --batch-size 1024 \
  --stream-batch-rows 65536 \
  --age-stratified-batches \
  --min-young-per-batch 0 \
  --max-stratification-buffer-batches 256 \
  --validation-rows 16384 \
  --validation-scan-rows 2000000 \
  --wandb-mode online
```

For the large young-star run, prefer explicit multi-bin `logAge` resampling. First scan candidate
boundaries and inspect the source counts; `7.8` must be one of the boundaries:

```bash
python train_astro_model_streaming.py \
  --parquet-path "$ASTRO_FIELDS1234_PARQUET" \
  --checkpoint-dir model_checkpoint_astro_age_bins \
  --stats-only \
  --resample-logage-bin-boundaries 7.2,7.5,7.8,8.5,9.2,9.8
```

Then choose positive target weights only after confirming every bucket contains enough rows. The
following source-informed weights allocate 10% of the model prior to `logAge <= 7.8` while retaining
more resolution within the young population and near the threshold:

```bash
python train_astro_model_streaming.py \
  --parquet-path "$ASTRO_FIELDS1234_PARQUET" \
  --checkpoint-dir model_checkpoint_astro_age_bins \
  --config-path simformer_config_astro_medium.json \
  --age-stratified-batches \
  --resample-logage-bin-boundaries 7.2,7.5,7.8,8.5,9.2,9.8 \
  --resample-logage-target-weights 7,5,8,20,30,50,80 \
  --young-logage-max 7.8
```

For the current 69,121,949-row fields1234 catalog, those bins contain
`182098,135717,207283,1267009,5833789,20108768,41387285` rows. The example
weights therefore keep approximately 7.50% of the catalog (about 5.18 million unique rows per
epoch), retain essentially all young rows, and set model-bin fractions to
`0.035,0.025,0.04,0.10,0.15,0.25,0.40`.

Weights are normalized automatically. Streaming batches follow the resulting bucket quotas. The
sampler retains every row in the limiting bucket and reproducibly thins the other buckets without
duplicating stars. The setup JSON records source counts and fractions, model fractions, inclusion
probabilities, and the expected retained-row fraction for every bucket.

Binary young/old resampling remains available as a simpler alternative. For example, a 10% young
training prior is configured with:

```bash
python train_astro_model_streaming.py \
  --parquet-path "$ASTRO_FIELDS1234_PARQUET" \
  --checkpoint-dir model_checkpoint_astro_balanced \
  --config-path simformer_config_astro_medium.json \
  --age-stratified-batches \
  --resample-young-fraction 0.10 \
  --young-logage-max 7.8
```

The launcher automatically updates the default steps per epoch to the expected retained data
volume. Use `--steps-per-epoch` only when intentionally overriding that behavior. The complete
saved validation row set remains excluded from training and available for scientific calibration;
only the validation-loss view is resampled to the model prior.
New streaming checkpoints draw validation candidates in proportion to parquet row-group sizes,
which avoids the young-star prevalence bias caused by giving unequal-sized row groups equal weight.
The sampler version is saved so validation rows from older checkpoints still reconstruct exactly.

The streaming setup file records the validation row IDs that were excluded from every training
epoch. Use that exact holdout to test whether the posterior assigns calibrated mass to young ages:

```bash
python evaluate_astro_model.py \
  --checkpoint model_checkpoint_astro_fields1234_streaming/best_model.pkl \
  --test-source validation \
  --output-dir evaluation_outputs_astro_fields1234_calibration \
  --young-logage-max 7.8 \
  --young-probability-cases 4096 \
  --young-probability-samples 128 \
  --young-probability-bins 10 \
  --corner-cases 0 \
  --posterior-mean-cases 0 \
  --tarp-cases 0
```

For a quick server smoke test, first use `--young-probability-cases 128`. The full run writes
per-star posterior masses to `young_probability_predictions.csv`, plus reliability and
precision-recall plots and Brier score, log loss, calibration error, and mean posterior young
probability in `astro_evaluation_summary.json`. The cases are sampled without selecting on true
age, so their mean posterior young probability can be compared directly with the holdout young
fraction. Do not use `--strict-holdout` with a streaming checkpoint; `--test-source validation`
is the exact holdout for that training mode.

`--young-probability-target-young-fraction` is optional and must describe a target population
chosen independently of the evaluated labels. It restores that prior from the effective model
prior recorded in `training_age_prior`, adds corrected probability columns to CSV/NPZ outputs,
and writes `young_probability_reliability_prior_corrected.png`. The optional
`--young-probability-post-calibration-fraction` then fits a one-parameter logit intercept on the
requested fraction of cases and reports before/after metrics only on the untouched remainder.
It uses Jeffreys-smoothed Monte Carlo probabilities for the fit, which avoids infinite logits for
zero-count cases. Only fit that intercept on a holdout representative of the target population
(or with appropriate selection weights). Prefer at least 512 posterior samples per case for final
calibration work. For a balanced checkpoint and an independently specified 0.76% target prior,
the additional flags are:

```bash
--young-probability-target-young-fraction 0.0076 \
--young-probability-post-calibration-fraction 0.5
```

For a multi-bin checkpoint, use per-bin sample importance weighting instead of the binary-odds
flag. `source` restores the original catalog fractions saved before training resampling:

```bash
--young-probability-target-logage-bin-fractions source \
--young-probability-post-calibration-fraction 0.5
```

Alternatively provide comma-separated positive target fractions with the same bin count; they
must sum to one. The evaluator weights each posterior age sample by target-bin fraction divided by
model-bin fraction, reports effective sample-size quantiles, and then calculates the corrected
young probability. The binary and multi-bin correction flags are mutually exclusive.

### Young-star posterior handover

This section is the operational and scientific handover for the fields1234 young-star work. The
target is the posterior event probability

$$
Y = \mathbf{1}[\mathrm{logAge}\leq 7.8],\qquad
p_Y(x)=P(Y=1\mid x),
$$

not a point estimator of age. A small posterior-mean error does not establish a calibrated
posterior, and a broad posterior can be correct when the measurements are weak or missing.

#### Data, code, and model lineage

The server paths below are the paths used for the current run. A handover to another filesystem
must update the parquet path; checkpoint setup JSON files retain the original absolute path.

| Item | Path | Role |
| --- | --- | --- |
| Training parquet | `/n/holystore01/LABS/itc_lab/Lab/to-Sebastian/filledNANs_emulator_galaxyfull/galaxia_clusters_fields1234_balanced_young_filledNANs.parquet` | 69,121,949-row simulated fields1234 catalog |
| Streaming trainer | `train_astro_model_streaming.py` | Full-catalog statistics, validation exclusion, streaming/resampling, checkpointing |
| Data adapter | `train_interface/astro_data.py` | Parquet columns, detection masks, derived colors, normalization, age-bin sampling |
| Model/training loop | `train_interface/experiment.py`, `train_interface/model_trainer.py` | Simformer construction, conditioning-mask mixture, optimization, checkpoint saves |
| Architecture config | `simformer_config_astro_medium.json` | Medium transformer and diffusion/training configuration |
| Full-catalog statistics | `model_checkpoint_astro_fields1234_age_bins_stats_smoke/astro_streaming_stats.json` | Frozen normalization and source-age counts used by the age-bin run |
| Existing natural-prior model | `model_checkpoint_astro_fields1234_streaming/best_model.pkl` | Completed baseline checkpoint available for evaluation |
| Existing model setup | `model_checkpoint_astro_fields1234_streaming/astro_training_setup.json` | Exact features, normalization, training prior, and saved validation row IDs |
| Active age-bin model | `model_checkpoint_astro_fields1234_streaming_agebins10/best_model.pkl` | Best completed epoch from Slurm job `39632315`; file changes while training continues |
| Active model setup | `model_checkpoint_astro_fields1234_streaming_agebins10/astro_training_setup.json` | Seven-bin proposal and proportional validation metadata |
| Evaluator | `evaluate_astro_model.py` | Calibration, proper posterior scores, coverage, SNR/availability strata, evidence removal |
| Focused tests | `tests/test_evaluate_astro_model.py`, `tests/test_astro_age_resampling.py` | Calibration math, validation reconstruction, resampling, and degradation-suite tests |

The active training command is equivalent to the following. It starts from scratch, uses the full
statistics file, and writes to a directory separate from the completed baseline model:

```bash
python -u train_astro_model_streaming.py \
  --parquet-path /n/holystore01/LABS/itc_lab/Lab/to-Sebastian/filledNANs_emulator_galaxyfull/galaxia_clusters_fields1234_balanced_young_filledNANs.parquet \
  --checkpoint-dir model_checkpoint_astro_fields1234_streaming_agebins10 \
  --stats-json model_checkpoint_astro_fields1234_age_bins_stats_smoke/astro_streaming_stats.json \
  --config-path simformer_config_astro_medium.json \
  --batch-size 1024 \
  --stream-batch-rows 65536 \
  --age-stratified-batches \
  --resample-logage-bin-boundaries 7.2,7.5,7.8,8.5,9.2,9.8 \
  --resample-logage-target-weights 7,5,8,20,30,50,80 \
  --young-logage-max 7.8 \
  --min-young-per-batch 0 \
  --max-stratification-buffer-batches 256 \
  --validation-rows 16384 \
  --validation-scan-rows 2000000 \
  --validation-steps 50 \
  --early-stopping-patience 300 \
  --wandb-run-name astro-fields1234-agebins10 \
  --wandb-mode online
```

The Slurm allocation is one A100 80 GB, 8 CPUs, 128 GB RAM, with wall time `2-23:00:00`.
`best_model.pkl` is replaced only after an epoch improves validation loss. A wall-time kill during
an epoch therefore leaves the best previously completed epoch available. Do not evaluate the
active file as the final model until the training job ends; copy or otherwise freeze the chosen
checkpoint before a long evaluation if training is still updating it.

#### What the model is conditioned on

There are 39 value nodes: eight latent/physical theta nodes and 31 observable nodes. The theta
nodes are `feh,m_init,logAge,rad,logL,logT,logg,Av`. The observables comprise 19 base measurements
(Gaia, parallax, 2MASS, WISE, PS1, and DECam), observed parallax SNR, and 11 derived colors.

Missingness is not represented by replacing a missing value with a special scalar alone. Each
observable has node features

`is_theta, is_measurement, observable_flag, normalized_log_uncertainty`.

Only nodes with `observable_flag=1` are eligible as posterior conditions. A global context token
also includes the naturally observed fraction, base-survey detection flags and counts, and
`Av_2d_infinity`. Thus the posterior is conditioned on both the available values and the observed
detection/missingness pattern. This is scientifically relevant because the selection pattern can
itself contain information.

The training mask mixture exposes the model to posterior masks, random subsets, and a joint/no-value
branch. For this checkpoint, 50% of masks use the posterior branch, each naturally available
posterior node is retained with probability 0.7 in that branch, and 15% use the joint branch.
Consequently, evaluating nested subsets of available values is supported by the training task.

The information-degradation diagnostic deliberately leaves node/global detection metadata fixed
while withholding value nodes through the Simformer condition mask. It therefore asks, “what does
the model infer if these measured values are not supplied, while the real selection pattern remains
known?” It does not simulate a counterfactual survey non-detection. Do not zero detection metadata
to imitate that counterfactual: that can create combinations absent from training. Test genuine
non-detections using the naturally missing validation strata, or regenerate all dependent node and
global features consistently.

#### Why the age-stratified proposal is valid, and why correction is needed

Let the source catalog place fraction $\pi_k$ in age bin $k$, and let the desired training
proposal place fraction $q_k$ there. The streaming sampler accepts a source row in bin $k$ with

$$
a_k = c\,\frac{q_k}{\pi_k},\qquad
c=\min_j\frac{\pi_j}{q_j}.
$$

The constant makes the largest acceptance probability one. It follows that the retained fraction
in each bin is proportional to $\pi_k a_k=cq_k$, so the retained sample has bin fractions
$q_k$. Rows are thinned without replacement; no synthetic duplicates are introduced.

For boundaries `7.2,7.5,7.8,8.5,9.2,9.8`, the source counts are
`182098,135717,207283,1267009,5833789,20108768,41387285`. The normalized model fractions are
`0.035,0.025,0.04,0.10,0.15,0.25,0.40`, versus source fractions
`0.002634,0.001963,0.002999,0.018330,0.084399,0.290917,0.598757`. This makes the model proposal
10% young while retaining about 7.497% of the source, or approximately 5.18 million rows and 5,060
optimizer steps per epoch. The actual per-bin inclusion probabilities are recorded in the setup
JSON and are approximately `0.9960,0.9546,1.0,0.4090,0.1332,0.0644,0.0501`.

The trained posterior initially inherits the proposal prior $q$, not an arbitrary deployment
prior $t$. Under prior-probability shift—meaning the age-bin prior changes but the conditional
measurement model within each bin does not—a posterior sample in bin $k$ receives importance
weight

$$
w_k=\frac{t_k}{q_k}.
$$

For posterior samples $z_s=\mathrm{logAge}_s$, the corrected young probability is

$$
\widehat P_t(Y=1\mid x)=
\frac{\sum_s w_{b(z_s)}\,\mathbf 1[z_s\leq7.8]}
     {\sum_s w_{b(z_s)}}.
$$

`--young-probability-target-logage-bin-fractions source` sets $t$ to the original catalog
fractions stored before resampling. The evaluator reports the per-star importance-sampling
effective sample size

$$
\mathrm{ESS}=\frac{(\sum_s w_s)^2}{\sum_s w_s^2}.
$$

A low ESS means that too few posterior samples landed in bins important under the target prior;
increase `--young-probability-samples` rather than trusting a noisy corrected probability.

For a binary young/old proposal the equivalent odds correction is

$$
\frac{p_t(Y=1\mid x)}{1-p_t(Y=1\mid x)}=
\frac{t/(1-t)}{q/(1-q)}
\frac{p_q(Y=1\mid x)}{1-p_q(Y=1\mid x)}.
$$

The optional post-calibrator fits only an intercept $b$:

$$
p_{\mathrm{cal}}(x)=\sigma\!\left(\operatorname{logit}(p_t(x))+b\right).
$$

This preserves ranking and corrects a global log-odds offset; it cannot repair wrong ranking,
feature-dependent miscalibration, or missing posterior support. It is fit on one random part of the
holdout and scored on the untouched part. The information-degradation cases are additionally chosen
disjoint from all young-probability calibration cases. The target prior must be specified from the
intended population independently of those evaluation labels.

Neither prior correction nor the logit intercept is baked into `best_model.pkl`. They are explicit,
auditable evaluation/deployment transformations implemented in `evaluate_astro_model.py`.
When those flags are active, the information suite uses the same piecewise-constant posterior
sample weights for `logAge` CRPS, intervals, and width, and records the resulting ESS. It also keeps
the raw young probability in the per-case CSV so the model and adjusted scores remain separable.

#### Holdout caveat for the completed baseline

Streaming validation row IDs are saved and excluded from every training epoch. Always use
`--test-source validation` for these checkpoints. It reconstructs the exact rows and verifies their
IDs; do not combine it with `--strict-holdout`.

The completed natural-prior checkpoint predates the proportional row-group validation sampler. Its
training/catalog young fraction is 0.7597%, but its realized saved validation subset is 3.1433%
young because the legacy candidate draw landed on unusually young row groups. It is still a real
training-excluded holdout, so conditional diagnostics on those rows are useful, but it is not a
representative estimate of catalog-wide prevalence calibration.

The existing 4,096-case baseline evaluation found:

| Quantity | Result | Interpretation |
| --- | ---: | --- |
| Holdout young fraction | 0.02905 | Higher than the source prior because of the legacy holdout draw |
| Mean raw posterior young probability | 0.00923 | Close to the 0.00760 training prior, well below this holdout prevalence |
| Brier score | 0.02416 | Better than the prevalence-only score of about 0.02821, but not well calibrated |
| Log loss | 0.12150 | Proper score; lower is better and only meaningful against the same cases |
| ECE | 0.01982 | Dominated by under-assigned young probability; bin uncertainty must also be inspected |
| Average precision | 0.41570 | Strong ranking relative to the 0.02905 prevalence baseline |

This is the characteristic pattern behind the decision to rebalance and correct: the old model can
rank young candidates, but its probability scale tracks its much lower training prior. An
exploratory 512-case binary prior correction to the saved holdout prevalence moved the mean
probability from 0.00800 to 0.02626 versus 0.02734 observed and improved Brier score from 0.02325 to
0.02051. That run contained only 14 young stars. Its additional post-calibration test half contained
only six, so it demonstrates code behavior rather than a publishable calibration estimate.

The active age-bin model fixes both experimental-design issues: it has much more young training
support, and its proportional validation draw contains 0.8118% young, close to the 0.7597% source
fraction. Final conclusions must come from that model after training completes.

#### Posterior evaluation suite

The event-calibration outputs remain the reliability curve, precision-recall curve, Brier score,
log loss, equal-count-bin ECE, and average precision. Brier and log loss are proper probability
scores. Average precision measures ranking, not calibration, and its no-skill baseline is the young
fraction. Always compare Brier score with the constant-prevalence reference $\bar y(1-\bar y)$;
the information summary also reports Brier skill relative to that reference.

The information diagnostic adds full `logAge` posterior checks:

- empirical CRPS,
  $N^{-1}\sum_s|z_s-y|-\tfrac12N^{-2}\sum_{s,r}|z_s-z_r|$, which rewards both calibration and
  sharpness;
- PIT/rank uniformity and central 50%, 80%, and 90% credible-interval coverage;
- posterior standard deviation as a sharpness measure;
- bias/RMSE/MAE as secondary location summaries, not the primary success criterion;
- young-probability Brier, log loss, ECE, and average precision in each information stratum.

Baseline cases are divided by absolute observed parallax SNR
`abs(parallax_obs/parallax_err)` among stars with detected parallax, and separately by the number of
naturally detected base measurements. Derived colors and `parallax_snr` are not double-counted in
the availability number. There is no fabricated “combined photometric SNR”: magnitude errors remain
available to the model as per-node uncertainty features, while parallax provides the one explicit
dimensionless SNR in this dataset.

SNR and natural-availability strata are observational slices, not controlled interventions. Their
stellar populations can differ in distance, age, extinction, and selection, so CRPS or width need
not vary monotonically across those bins. The nested removal ladder is the paired test of whether
the same cases respond sensibly when value information is withheld.

For controlled removal, each star receives one deterministic random ordering of its naturally
available observable nodes. Fractions `1,0.75,0.5,0.25,0` take nested prefixes of that ordering.
The zero-value case still receives its detection pattern, uncertainty metadata, dust-map context,
and other global context, so it is correctly labeled metadata-only rather than prior-only.

The two additional plots are intentionally compact:

- `posterior_quality_by_information.png`: CRPS, posterior width, and 90% coverage across parallax
  SNR and natural measurement availability;
- `posterior_information_degradation.png`: the same core behavior as measured values are removed.

Per-case/per-level values go to `posterior_information_predictions.csv`; exact aggregate values and
bin membership go to `posterior_information_summary.json` and `astro_evaluation_summary.json`.
Expected behavior is aggregate posterior broadening and worsening CRPS as evidence is removed,
while interval coverage remains near nominal. Monotonicity is not required for every star: a
surprising measurement can broaden or shift an individual posterior. Systematic overconfidence at
low SNR, low availability, or reduced evidence is a failure even when aggregate calibration looks
acceptable.

Use this technical smoke test against the completed baseline checkpoint:

```bash
python -u evaluate_astro_model.py \
  --checkpoint model_checkpoint_astro_fields1234_streaming/best_model.pkl \
  --test-source validation \
  --output-dir evaluation_outputs_astro_fields1234_information_smoke \
  --young-logage-max 7.8 \
  --young-probability-cases 128 \
  --young-probability-samples 128 \
  --young-probability-bins 8 \
  --information-degradation-cases 64 \
  --information-degradation-samples 128 \
  --information-degradation-fractions 1,0.75,0.5,0.25,0 \
  --information-degradation-bins 4 \
  --corner-cases 0 \
  --posterior-mean-cases 0 \
  --tarp-cases 0
```

Small smoke runs can contain no young stars in some bins and are only execution checks.

The first real-checkpoint implementation smoke was Slurm job `39791032` and wrote
`evaluation_outputs_astro_fields1234_information_smoke/`. It completed all 64 stars at five
evidence levels with 64 posterior samples per level. From all values to metadata-only, mean
posterior `logAge` SD increased from 0.3249 to 0.3403 and CRPS worsened from 0.2340 to 0.2505, the
expected directions. Baseline 90% coverage was 0.828 with binomial standard error 0.047. Only 24
stars had detected parallax and only three were young, so none of these numbers is a scientific
calibration conclusion; they verify checkpoint loading, exact holdout reconstruction, sampling,
aggregation, and plot generation.

For a final age-bin-model run after training has stopped, use a new output directory, at least 512
posterior samples per calibration case, and restore the source catalog prior:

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

The final review should check counts and uncertainty, not just whether a curve looks close to a
diagonal. Required evidence is: representative holdout provenance; mean probability versus
prevalence; reliability points with Wilson intervals; Brier/log loss versus stated baselines;
average precision versus prevalence; adequate importance ESS; PIT/coverage; and stable degradation
behavior across SNR and missingness. Do not choose the target prior, calibration intercept, SNR-bin
boundaries, or stopping checkpoint because they improve the same reported test metrics.

For quick debugging only, add `--stats-scan-rows 100000 --steps-per-epoch 10`. Do not use
those caps for the actual full-data run.
Use `--no-age-stratified-batches` for purely sequential faithful streaming. Use
`--stratified-young-fraction` only to control how an existing age mixture is spread across batches;
use `--resample-young-fraction` or the multi-bin flags when intentionally changing the effective
model prior. Nonzero
`--min-young-per-batch` can also alter local batch composition. `--max-stratification-buffer-batches`
bounds memory when the row-group order is temporarily old-heavy.

The production root is intentionally limited to the streaming astro workflow. Older compact,
subset-training, and point-regression experiments are preserved under `archive/legacy_workflows/`.

### Creating the plots

In the `figures` folder, we provide notebooks to create the plots from the paper. These notebooks require the experiments (or subsets) to be run first. The experiments needed to create the figure is specified in the README of the respective figure folder.

## Examples

We provide a set of examples to demonstrate the method and its capabilities in the `examples` directory.

This currently includes a
* [Example 1](example/1_minimal_code_example.ipynb): Minimal code example.<a target="_blank" href="https://colab.research.google.com/github/mackelab/simformer/blob/main/example/1_minimal_code_example.ipynb">
  <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/>
</a>

* [Example 2](example/2_two_moons_example.ipynb): Two moons interactive plot + guidance <a target="_blank" href="https://colab.research.google.com/github/mackelab/simformer/blob/main/example/2_two_moons_example.ipynb">
  <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/>
</a>

* [Example 3](example/3_slcp_example.ipynb): SLCP interactive plot.<a target="_blank" href="https://colab.research.google.com/github/mackelab/simformer/blob/main/example/3_slcp_example.ipynb">
  <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/>
</a>


## Citation

If you use this code, please cite the following [paper](https://arxiv.org/abs/2404.09636):

```
@misc{gloeckler2024allinone,
      title={All-in-one simulation-based inference}, 
      author={Manuel Gloeckler and Michael Deistler and Christian Weilbach and Frank Wood and Jakob H. Macke},
      year={2024},
      eprint={2404.09636},
      archivePrefix={arXiv},
      primaryClass={cs.LG}
}
```

## Completed evaluation: natural-prior streaming baseline

The completed baseline checkpoint
`model_checkpoint_astro_fields1234_streaming/best_model.pkl` was evaluated on 2026-08-19 using
the exact validation row IDs in its saved `astro_training_setup.json`. Its training source was:

```text
/n/holystore01/LABS/itc_lab/Lab/to-Sebastian/filledNANs_emulator_galaxyfull/galaxia_clusters_fields1234_balanced_young_filledNANs.parquet
```

This is the earlier model that spread young stars across streaming batches at the unchanged natural
young fraction (`0.0075967`, about 7.8 expected young stars per 1,024-row batch). It did not use the
new multi-bin age proposal and therefore does not require prior correction. Training stopped after
46 epochs and selected epoch 26 by validation loss.

The evaluation used 8,192 cases with 512 posterior samples for young-star probability diagnostics,
plus 2,048 cases with 256 samples at each of five nested evidence levels. Main findings are:

- average precision `0.417`, versus the evaluated sample's `0.0297` prevalence baseline;
- Brier score `0.02492`, versus `0.02878` for the same-case constant-prevalence predictor;
- central 50%, 80%, and 90% age-posterior coverage of `50.9%`, `77.6%`, and `87.5%`;
- mean `logAge` CRPS worsening from `0.2037` to `0.2159` as all measured values are removed;
- mean posterior age SD broadening from `0.3161` to `0.3233` under the same removal;
- useful young posterior mass for true young stars: mean `0.0985`, median `0.0605`.

The saved legacy validation set overrepresents young stars (about 3.14% versus 0.76% in the source
catalog). It is a genuine training-excluded holdout, but it cannot establish catalog-wide
prevalence calibration or be used to fit a deployment post-calibrator. The evaluation instead
provides a baseline for ranking, full-posterior coverage, and paired information degradation.

![Baseline young-star reliability](docs/figures/natural_prior_baseline/young_probability_reliability.png)

![Baseline controlled evidence removal](docs/figures/natural_prior_baseline/posterior_information_degradation.png)

See [the full natural-prior baseline evaluation](docs/evaluation_natural_prior_baseline.md) for
the checkpoint and setup hashes, exact command, training configuration, metric definitions,
complete interpretation, SNR/availability results, limitations, and all five tracked figures.
