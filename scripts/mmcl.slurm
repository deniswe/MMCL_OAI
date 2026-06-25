#!/bin/bash

#SBATCH --job-name=test_run
#SBATCH --output=logs/test_run-%A.out
#SBATCH --error=logs/test_run-%A.err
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

python run.py \
  dataset=oai_1year \
  models=resnet18 \
  data_base=/vol/miltank/users/wden/ContLearn/MMCL-Tabular-Imaging/data/oai_1year_mmcl \
  datatype=multimodal \
  pretrain=True \
  evaluate=False \
  test=False \
  use_wandb=False \
  offline=True \
  max_epochs=2 \
  batch_size=64 \
  num_workers=8 \
  online_mlp=False \
  one_hot=True \
  img_size=192 \
  limit_train_batches=1.0 \
  limit_val_batches=1.0 \
  check_val_every_n_epoch=1