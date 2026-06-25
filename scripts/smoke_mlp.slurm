#!/bin/bash

#SBATCH --job-name=testmlp
#SBATCH --output=logs/testmlp-%A.out
#SBATCH --error=logs/testmlp-%A.err
#SBATCH --partition=universe,asteroids
#SBATCH --qos=master-queuesave
#SBATCH --time=0-08:15:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

ml python/anaconda3
source /meta/opt/anaconda3/etc/profile.d/conda.sh
conda activate /meta/users/wden/envs/selfsuper

REPO_DIR="${SLURM_SUBMIT_DIR}"
cd "$REPO_DIR"

python -m predictors.train_pain_progression \
  --epochs 2 \
  --patience 2 \
  --batch-size 32 \
  --out-dir runs/pain_progression_mlp_smoke