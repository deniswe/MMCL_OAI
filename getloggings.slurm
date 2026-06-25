#!/bin/bash

#SBATCH --job-name=getloggings
#SBATCH --output=logs/getloggings-%A.out
#SBATCH --error=logs/getloggings-%A.err
#SBATCH --partition=universe,asteroids
#SBATCH --qos=master-queuesave
#SBATCH --time=0-12:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

ml python/anaconda3
source /meta/opt/anaconda3/etc/profile.d/conda.sh
conda activate /meta/users/wden/envs/selfsuper

cd /vol/miltank/users/wden/ContLearn/MMCL-Tabular-Imaging

/meta/users/wden/envs/selfsuper/bin/python -c "import wandb; print(wandb.__file__)"

python getloggings.py \
  --wandb-file wandb/offline-run-20260531_203400-2wclumnv/run-2wclumnv.wandb \
  --out-dir plots/run_158511 \
  --format jpg