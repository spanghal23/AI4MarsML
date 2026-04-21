#!/bin/bash
#SBATCH --job-name=deeplabv3_v4
#SBATCH --nodes=1 --ntasks-per-node=12
#SBATCH --gres=gpu:V100:1
#SBATCH --mem=128G
#SBATCH --time=8:00:00
#SBATCH --qos=coc-ice
#SBATCH --output=/home/hice1/nfischer30/cs7641/logs/%j_train_seg_v4.out

cd $SLURM_SUBMIT_DIR

SCRATCH=/storage/ice1/9/7/nfischer30
PROJECT=/home/hice1/nfischer30/cs7641
PYTHON=/storage/ice1/9/7/nfischer30/.conda/envs/cs7641-proj/bin/python

mkdir -p $PROJECT/logs
export TORCH_HOME=$SCRATCH/.torch_hub

$PYTHON $PROJECT/src/scripts/train_segmentation.py \
    --parquet_dir $SCRATCH/baseprod_parquet \
    --labels_path $SCRATCH/results/classifier_pseudo_masks_v4/all_labels.npy \
    --output_dir $SCRATCH/results/segmentation/deeplabv3_clf_v4 \
    --num_classes 5 \
    --image_size 512 \
    --batch_size 16 \
    --epochs 10 \
    --lr 6e-5 \
    --num_workers 4
