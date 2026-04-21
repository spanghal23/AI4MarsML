#!/bin/bash
#SBATCH --job-name=predict_dl_v4
#SBATCH --nodes=1 --ntasks-per-node=4
#SBATCH --gres=gpu:V100:1
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --qos=coc-ice
#SBATCH --output=/home/hice1/nfischer30/cs7641/logs/%j_predict_dl_v4.out

cd $SLURM_SUBMIT_DIR

SCRATCH=/storage/ice1/9/7/nfischer30
PROJECT=/home/hice1/nfischer30/cs7641
PYTHON=/storage/ice1/9/7/nfischer30/.conda/envs/cs7641-proj/bin/python

mkdir -p $PROJECT/logs

$PYTHON $PROJECT/src/scripts/predict_deeplabv3.py \
    --checkpoint $SCRATCH/results/segmentation/deeplabv3_clf_v4/best_model.pth \
    --parquet_dir $SCRATCH/baseprod_parquet \
    --labels_path $SCRATCH/results/classifier_pseudo_masks_v4/all_labels.npy \
    --output_dir $SCRATCH/results/segmentation/deeplabv3_clf_v4/predictions_grid_200 \
    --n_images 200 \
    --per_page 5 \
    --image_size 512 \
    --num_classes 5
