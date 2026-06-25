#!/bin/bash

#SBATCH --job-name=mlp_create_data
#SBATCH --output=logs/mlp_create_data%A.out
#SBATCH --error=logs/mlp_create_data-%A.err
#SBATCH --partition=universe,asteroids
#SBATCH --qos=master-queuesave
#SBATCH --time=0-00:45:00
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G

ml python/anaconda3
source /meta/opt/anaconda3/etc/profile.d/conda.sh
conda activate /meta/users/wden/envs/selfsuper

REPO_DIR="${SLURM_SUBMIT_DIR}"
cd "$REPO_DIR"

python datasets/make_oai_pain_progression_manifest.py
