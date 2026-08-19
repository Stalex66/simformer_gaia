#!/bin/bash
#SBATCH -J simformer_jax
#SBATCH -p gpu
#SBATCH -t 2-23:00
#SBATCH --mem=128000
#SBATCH -c 8
#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:1
#SBATCH -o train_%j.out
#SBATCH -e train_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=sebastian.ratzenboeck@cfa.harvard.edu
#SBATCH --account=itc_lab

module purge
module load python
mamba activate py_gpu_cuda12.4

cd "$HOME/code/AstroSimformer"

python train_astro_model_streaming.py \
  --parquet-path /n/holystore01/LABS/itc_lab/Lab/to-Sebastian/filledNANs_emulator_galaxyfull/galaxia_clusters_fields1234_balanced_young_filledNANs.parquet \
  --checkpoint-dir model_checkpoint_astro_fields1234_streaming \
  --config-path simformer_config_astro_medium.json \
  --batch-size 1024 \
  --stream-batch-rows 65536 \
  --age-stratified-batches \
  --min-young-per-batch 0 \
  --max-stratification-buffer-batches 256 \
  --validation-rows 16384 \
  --validation-scan-rows 2000000 \
  --validation-steps 50 \
  --early-stopping-patience 300 \
  --wandb-mode online
