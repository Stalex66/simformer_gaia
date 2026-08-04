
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

The compact training workflow in this branch has been refactored around the reusable `train_interface.experiment` module.


### Astro workflow

The astro setup and training code now lives in `train_interface.experiment`. The notebook `compact_version.ipynb` is a thin front-end over that module.

Minimal synthetic smoke test:

```python
import jax.random as jrandom
from train_interface.experiment import SimformerExperiment

experiment = SimformerExperiment.from_synthetic_example(
    config_path="simformer_config.json",
    master_key=jrandom.PRNGKey(5),
    num_samples=2**13,
    include_metadata=False,
)
experiment.fit(epochs=10)
samples = experiment.sample(jrandom.PRNGKey(0), (1000,))
```

For the metadata-aware synthetic workflow with per-node features and the global context token, use `compact_version.ipynb`. After training, run the held-out evaluation script to generate TARP, posterior-mean, joint-sample, and corner-plot diagnostics:

```bash
python evaluate_compact_model.py --checkpoint model_checkpoint/best_model.pkl --output-dir evaluation_outputs
```

To train from the mock-galaxy parquet, use the astro adapter. By default it uses
`feh,m_init,logAge,rad,logL,logT,logg,Av` as theta nodes and metadata-aware observable nodes:
the 19 Gaia/2MASS/WISE/PS1/DECam observed-value columns, `parallax_snr`, and the available color indices.
Per-node features carry theta/measurement type, detectability, and normalized log uncertainty. The global token carries
detection summaries and `Av_2d_infinity` when that column is present; sky coordinates, source bookkeeping, raw
`det_mask_u32`, and `distance_obs` are excluded by default.

```python
import jax.random as jrandom
from train_interface.experiment import SimformerExperiment

experiment = SimformerExperiment.from_astro_parquet(
    "/Users/ratzenboe/Documents/work/data_local/mock_galaxy/processed/filledNANs_emulator_gaiafull/galaxia_clusters_fields1234_balanced_young_filledNANs.parquet",
    max_rows=100_000,
    init_key=jrandom.PRNGKey(5),
    checkpoint_dir="model_checkpoint_astro",
)
experiment.fit(epochs=10)
```

For the first logAge-aware astro pilot, prefer the training launcher. It scans more rows than it keeps
and randomly samples within parquet row groups, which avoids taking source-ordered prefixes from the file:

```bash
python train_astro_model.py \
  --max-rows 100000 \
  --scan-rows 2000000 \
  --target-young-fraction none \
  --young-logage-max 7.8 \
  --checkpoint-dir model_checkpoint_astro \
  --wandb-mode offline
```

By default the launcher uses stratified logAge batches: the loaded dataset remains faithful, but
`logAge <= 7.8` rows are distributed across batch schedules instead of being left to random clustering.
The optional `--target-young-fraction` flag can deliberately build a young-enriched proposal set for stress tests,
but that changes the effective `logAge` prior unless the loss or posterior samples are corrected.

After training, evaluate the best checkpoint on a fresh faithful test subset. The evaluator rebuilds the training
normalizers from `astro_training_setup.json`, then saves logAge-split posterior diagnostics:

```bash
python evaluate_astro_model.py \
  --checkpoint model_checkpoint_astro/best_model.pkl \
  --output-dir evaluation_outputs_astro \
  --test-rows 2048 \
  --test-scan-rows 200000
```

For HPC runs over the full parquet, use the streaming launcher instead of setting
`--max-rows none` in the subset trainer. The streaming launcher first computes full-dataset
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

For quick debugging only, add `--stats-scan-rows 100000 --steps-per-epoch 10`. Do not use
those caps for the actual full-data run.
Use `--no-age-stratified-batches` for purely sequential faithful streaming. Use
`--stratified-young-fraction` or nonzero `--min-young-per-batch` only deliberately, because those
can change the effective training age prior. `--max-stratification-buffer-batches` bounds memory
when the row-group order is temporarily old-heavy.

The repository is currently trimmed to the compact synthetic workflow plus the mock-galaxy astro adapter. The previous benchmark stack has been removed for now.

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
