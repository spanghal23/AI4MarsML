#!/bin/bash
#SBATCH --job-name=export_imgs
#SBATCH --nodes=1 --ntasks-per-node=2
#SBATCH --mem=16G
#SBATCH --time=0:30:00
#SBATCH --qos=coc-ice
#SBATCH --output=/home/hice1/nfischer30/cs7641/logs/%j_export.out

cd $SLURM_SUBMIT_DIR

SCRATCH=/storage/ice1/9/7/nfischer30
PROJECT=/home/hice1/nfischer30/cs7641
PYTHON=/storage/ice1/9/7/nfischer30/.conda/envs/cs7641-proj/bin/python

mkdir -p $PROJECT/logs

$PYTHON $PROJECT/src/scripts/export_images_no_conflict.py \
    --parquet_dir $SCRATCH/baseprod_parquet \
    --existing_dir $SCRATCH/roboflow_images \
    --output_dir $SCRATCH/roboflow_images_v2 \
    --n_images 500
