#!/bin/bash
#SBATCH -J astro_agebins10_cont
#SBATCH -p gpu
#SBATCH -t 2-23:00
#SBATCH --mem=128000
#SBATCH -c 8
#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:1
#SBATCH -o agebins10_continuation_slurm_%j.out
#SBATCH -e agebins10_continuation_slurm_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=sebastian.ratzenboeck@cfa.harvard.edu
#SBATCH --account=itc_lab

module purge
module load python
mamba activate py_gpu_cuda12.4

cd /n/home12/sratzenboeck/code/AstroSimformer

python -u train_astro_model_streaming.py \
  --parquet-path /n/holystore01/LABS/itc_lab/Lab/to-Sebastian/filledNANs_emulator_galaxyfull/galaxia_clusters_fields1234_balanced_young_filledNANs.parquet \
  --checkpoint-dir model_checkpoint_astro_fields1234_streaming_agebins10_continuation_epoch420 \
  --resume-from evaluation_checkpoint_snapshots/agebins10_job39632315_epoch420/best_model.pkl \
  --stats-json model_checkpoint_astro_fields1234_age_bins_stats_smoke/astro_streaming_stats.json \
  --config-path simformer_config_astro_medium.json \
  --epochs 400 \
  --batch-size 1024 \
  --learning-rate 0.0006 \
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
  --wandb-run-name astro-fields1234-agebins10-continuation-epoch420 \
  --wandb-mode online
