#!/bin/bash
#SBATCH --job-name=vis_v4
#SBATCH --nodes=1 --ntasks-per-node=2
#SBATCH --mem=16G
#SBATCH --time=0:30:00
#SBATCH --qos=coc-ice
#SBATCH --output=/home/hice1/nfischer30/cs7641/logs/%j_vis_v4.out

cd $SLURM_SUBMIT_DIR

SCRATCH=/storage/ice1/9/7/nfischer30
PROJECT=/home/hice1/nfischer30/cs7641
PYTHON=/storage/ice1/9/7/nfischer30/.conda/envs/cs7641-proj/bin/python

$PYTHON $PROJECT/src/scripts/visualize_pseudo_masks.py \
    --labels_path $SCRATCH/results/classifier_pseudo_masks_v4/all_labels.npy \
    --parquet_dir $SCRATCH/baseprod_parquet \
    --output_dir $SCRATCH/results/classifier_pseudo_masks_v4/vis \
    --n_images 50 \
    --per_page 5
