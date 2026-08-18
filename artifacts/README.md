# Local run artifacts

This directory separates scheduler/runtime artifacts from source entry points.

- `slurm_logs/` contains completed technical evaluation and setup logs.
- Model checkpoints and scientific evaluation output directories remain at their recorded paths
  because setup/summary JSON files contain those absolute locations.
- The active age-bin training logs remain at the repository root until Slurm job `39632315` ends.

`*.out` and `*.err` are intentionally ignored by Git. They are operational evidence, not source
files. Do not rely on this directory as the only copy of a scientific result; the structured JSON,
CSV, and plots live in their corresponding `evaluation_outputs_*` directories.
