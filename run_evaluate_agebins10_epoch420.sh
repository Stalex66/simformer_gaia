#!/bin/bash
#SBATCH -J astro_agebins10_eval420
#SBATCH -p gpu
#SBATCH -t 1-00:00
#SBATCH --mem=128000
#SBATCH -c 8
#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:1
#SBATCH -o astro_agebins10_epoch420_eval_slurm_%j.out
#SBATCH -e astro_agebins10_epoch420_eval_slurm_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=sebastian.ratzenboeck@cfa.harvard.edu
#SBATCH --account=itc_lab

module purge
module load python
mamba activate py_gpu_cuda12.4

cd /n/home12/sratzenboeck/code/AstroSimformer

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
