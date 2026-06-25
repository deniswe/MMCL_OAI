#!/bin/bash

#SBATCH --job-name=testdata
#SBATCH --output=logs/testdata%A.out
#SBATCH --error=logs/testdata-%A.err
#SBATCH --partition=universe,asteroids
#SBATCH --qos=master-queuesave
#SBATCH --time=0-01:45:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G

ml python/anaconda3
source /meta/opt/anaconda3/etc/profile.d/conda.sh
conda activate /meta/users/wden/envs/selfsuper

REPO_DIR="${SLURM_SUBMIT_DIR}"
cd "$REPO_DIR"

python datasets/prepare_oai_1year_mmcl.py
