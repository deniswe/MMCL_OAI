#!/bin/bash

#SBATCH --job-name=mpl_train
#SBATCH --output=logs/mpl_train-%A.out
#SBATCH --error=logs/mpl_train-%A.err
#SBATCH --partition=universe,asteroids
#SBATCH --qos=master-queuesave
#SBATCH --time=0-12:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

ml python/anaconda3
source /meta/opt/anaconda3/etc/profile.d/conda.sh
conda activate /meta/users/wden/envs/selfsuper

REPO_DIR="${SLURM_SUBMIT_DIR}"
cd "$REPO_DIR"

python -m predictors.train_pain_progression \
  --epochs 100 \
  --patience 20 \
  --batch-size 32 \
  --lr 1e-3 \
  --weight-decay 1e-4 \
  --hidden-dims 64,32 \
  --dropout 0.2