#!/bin/bash
#SBATCH --job-name=clf_v4
#SBATCH --nodes=1 --ntasks-per-node=4
#SBATCH --gres=gpu:V100:1
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --qos=coc-ice
#SBATCH --output=/home/hice1/nfischer30/cs7641/logs/%j_clf_v4.out

cd $SLURM_SUBMIT_DIR

SCRATCH=/storage/ice1/9/7/nfischer30
PROJECT=/home/hice1/nfischer30/cs7641
PYTHON=/storage/ice1/9/7/nfischer30/.conda/envs/cs7641-proj/bin/python

mkdir -p $PROJECT/logs

# Train classifier on v2 dataset (134 imgs) with auto-balanced focal loss
$PYTHON $PROJECT/src/scripts/train_classifier_roboflow.py \
    --data_dir $SCRATCH/roboflow_labeled_v2 \
    --output_dir $SCRATCH/results/classifier_roboflow_v4 \
    --epochs 100 \
    --batch_size 8 \
    --lr 5e-4 \
    --weight_decay 1e-4 \
    --val_split 0.2 \
    --num_workers 4 \
    --num_classes 5

# Evaluate
$PYTHON $PROJECT/src/scripts/eval_classifier_roboflow.py \
    --checkpoint $SCRATCH/results/classifier_roboflow_v4/best_classifier.pth \
    --data_dir $SCRATCH/roboflow_labeled_v2 \
    --output_dir $SCRATCH/results/classifier_roboflow_v4/eval \
    --num_classes 5
