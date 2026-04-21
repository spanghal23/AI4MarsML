#!/bin/bash
#SBATCH --job-name=deeplabv3_v5
#SBATCH --nodes=1 --ntasks-per-node=12
#SBATCH --gres=gpu:V100:1
#SBATCH --mem=128G
#SBATCH --time=8:00:00
#SBATCH --qos=coc-ice
#SBATCH --output=/home/hice1/nfischer30/cs7641/logs/%j_train_seg_v5.out

cd $SLURM_SUBMIT_DIR

SCRATCH=/storage/ice1/9/7/nfischer30
PROJECT=/home/hice1/nfischer30/cs7641
PYTHON=/storage/ice1/9/7/nfischer30/.conda/envs/cs7641-proj/bin/python

mkdir -p $PROJECT/logs
export TORCH_HOME=$SCRATCH/.torch_hub

# Run the new pseudo-label DeepLabV3 script
# Uses v4 pseudo masks + confidence filtering at 0.5 threshold
# --ignore_index 0 skips background patches (class 0)
$PYTHON $PROJECT/src/scripts/train_segmentation_pseudo_stage1.py \
    --parquet_dir $SCRATCH/baseprod_parquet \
    --labels_path $SCRATCH/results/classifier_pseudo_masks_v4/all_labels.npy \
    --confidence_path $SCRATCH/results/classifier_pseudo_masks_v4/all_confidence.npy \
    --confidence_threshold 0.5 \
    --output_dir $SCRATCH/results/segmentation/deeplabv3_v5 \
    --num_classes 4 \
    --ignore_index 0 \
    --image_size 512 \
    --batch_size 16 \
    --epochs 15 \
    --freeze_backbone_epochs 3 \
    --lr 1e-4 \
    --backbone_lr_mult 0.1 \
    --val_split 0.1 \
    --num_workers 4
