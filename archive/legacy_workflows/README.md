# Archived exploratory workflows

These files are preserved for provenance but are not part of the production young-star
Simformer workflow. The supported handover entry points remain at the repository root:

- `train_astro_model_streaming.py`
- `evaluate_astro_model.py`
- `simformer_config_astro_medium.json`
- `run_train.sh`

The archive contains the original compact synthetic notebook/evaluator, the in-memory astro
pilot trainer, and direct `logAge` regression and ablation experiments. They answer earlier
point-prediction or architecture questions and should not be used to assess calibrated posterior
mass for `logAge <= 7.8`.

Run an archived Python entry point from the repository root so `train_interface/` and `probjax/`
are importable. The regression launchers resolve their sibling trainer from this directory.

```bash
PYTHONPATH=. python archive/legacy_workflows/train_astro_model.py --help
PYTHONPATH=. python archive/legacy_workflows/train_logage_regressor.py --help
```

The archived Python trainers now default to the server parquet for reproducibility. Passing it
explicitly is still preferred when reproducing an old experiment:

```text
/n/holystore01/LABS/itc_lab/Lab/to-Sebastian/filledNANs_emulator_galaxyfull/galaxia_clusters_fields1234_balanced_young_filledNANs.parquet
```

See the root `README.md` for the supported full-catalog training and posterior-evaluation commands.
