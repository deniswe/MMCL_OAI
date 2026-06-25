#!/bin/bash

#SBATCH --job-name=dataprocessing
#SBATCH --output=logs/dataprocessing-%A.out
#SBATCH --error=logs/dataprocessing-%A.err
#SBATCH --partition=universe,asteroids
#SBATCH --qos=master-queuesave
#SBATCH --time=0-02:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G

ml python/anaconda3
source /meta/opt/anaconda3/etc/profile.d/conda.sh
conda activate /meta/users/wden/envs/selfsuper

REPO_DIR="${SLURM_SUBMIT_DIR}"
cd "$REPO_DIR"


echo "Step 1/4: create OAI 1-year image inventory"
python datasets/make_oai_1year_image_inventory.py

echo "Step 2/4: create OAI 1-year clinical manifest"
python datasets/make_oai_1year_manifest.py

echo "Step 3/4: prepare MMCL tensor/CSV files"
python datasets/prepare_oai_1year_mmcl.py

echo "Step 4/4: smoke test generated MMCL files"
python datasets/smoke_oai_1year_mmcl.py

echo "Data processing completed successfully."
