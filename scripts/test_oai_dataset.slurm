#!/bin/bash

#SBATCH --job-name=test_oai_dataset
#SBATCH --output=logs/test_oai_dataset%A.out
#SBATCH --error=logs/test_oai_dataset-%A.err
#SBATCH --partition=universe,asteroids
#SBATCH --qos=master-queuesave
#SBATCH --time=0-00:15:00
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G

ml python/anaconda3
source /meta/opt/anaconda3/etc/profile.d/conda.sh
conda activate /meta/users/wden/envs/selfsuper

REPO_DIR="${SLURM_SUBMIT_DIR}"
cd "$REPO_DIR"

python test_oai_dataset.py