#!/bin/bash
#SBATCH --job-name=predict_v4
#SBATCH --nodes=1 --ntasks-per-node=4
#SBATCH --gres=gpu:V100:1
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --qos=coc-ice
#SBATCH --output=/home/hice1/nfischer30/cs7641/logs/%j_predict_v4.out

cd $SLURM_SUBMIT_DIR

SCRATCH=/storage/ice1/9/7/nfischer30
PROJECT=/home/hice1/nfischer30/cs7641
PYTHON=/storage/ice1/9/7/nfischer30/.conda/envs/cs7641-proj/bin/python

mkdir -p $PROJECT/logs

$PYTHON $PROJECT/src/scripts/predict_classifier.py \
    --checkpoint $SCRATCH/results/classifier_roboflow_v4/best_classifier.pth \
    --parquet_dir $SCRATCH/baseprod_parquet \
    --output_dir $SCRATCH/results/classifier_pseudo_masks_v4 \
    --batch_size 64 \
    --num_workers 4 \
    --num_classes 5
