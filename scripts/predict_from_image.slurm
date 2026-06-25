#!/bin/bash

#SBATCH --job-name=predict_from_image
#SBATCH --output=logs/predict_from_image-%A.out
#SBATCH --error=logs/predict_from_image-%A.err
#SBATCH --partition=universe,asteroids
#SBATCH --qos=master-queuesave
#SBATCH --time=0-00:06:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

ml python/anaconda3
source /meta/opt/anaconda3/etc/profile.d/conda.sh
conda activate /meta/users/wden/envs/selfsuper

REPO_DIR="${SLURM_SUBMIT_DIR}"
cd "$REPO_DIR"

MMCL_CHECKPOINT="runs/multimodal/2wclumnv/checkpoints/checkpoint_last_epoch_49.ckpt"
PREDICTOR_CHECKPOINT="runs/predictor/162331/best_model.pt"
IMAGE_PATH="/vol/miltank/projects/practical_sose26/Osteoarthritis/Xray_1year/download/image03/12m/1.C.2/9000798/20051118/001"


python predict.py \
  --image-path "$IMAGE_PATH" \
  --mmcl-checkpoint "$MMCL_CHECKPOINT" \
  --predictor-checkpoint "$PREDICTOR_CHECKPOINT" \
  --top-k 5 \
  --aggregation top1 \
  --output-csv "runs/pipeline/prediction_${SLURM_JOB_ID}.csv" \
  --matches-output-csv "runs/pipeline/retrieval_matches_${SLURM_JOB_ID}.csv"