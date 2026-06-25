#!/bin/bash

#SBATCH --job-name=testsinglepatientmlp
#SBATCH --output=logs/testestsinglepatientmlptmlp-%A.out
#SBATCH --error=logs/testestsinglepatientmlptmlp-%A.err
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

python -m predictors.predict_pain_progression \
  --checkpoint runs/pain_progression_mlp/best_model.pt \
  --womac-pain-y1 4.0 \
  --womac-total-y1 17.5 \
  --koos-pain-y1 79.7 \
  --nrs-pain-y1 5.0 \
  --bmi-y1 32.8 \
  --age-y1 58.0