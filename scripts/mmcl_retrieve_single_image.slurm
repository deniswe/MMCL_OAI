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

IMAGE_PATH="/vol/miltank/projects/practical_sose26/Osteoarthritis/Xray_1year/download/image03/12m/1.C.2/9000798/20051118/001"

python -m predictors.retrieve_tabular_from_image   --image-path "$IMAGE_PATH"   --checkpoint runs/multimodal/2wclumnv/checkpoints/checkpoint_last_epoch_49.ckpt   --data-dir data/oai_1year_mmcl   --manifest data/oai_1year_manifest.csv   --top-k 10   --output-csv "runs/retrieval/mmcl_retrieval_${SLURM_JOB_ID}.csv"
