#!/bin/bash
#SBATCH --job-name=eval_ai4mars
#SBATCH --nodes=1 --ntasks-per-node=4
#SBATCH --gres=gpu:V100:1
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --qos=coc-ice
#SBATCH --output=/home/hice1/nfischer30/cs7641/logs/%j_eval_ai4mars.out

cd $SLURM_SUBMIT_DIR

SCRATCH=/storage/ice1/9/7/nfischer30
PROJECT=/home/hice1/nfischer30/cs7641
PYTHON=/storage/ice1/9/7/nfischer30/.conda/envs/cs7641-proj/bin/python

mkdir -p $PROJECT/logs

# v5 evaluation
$PYTHON $PROJECT/src/scripts/eval_ai4mars.py \
    --checkpoint $SCRATCH/results/segmentation/deeplabv3_v5/best_model.pth \
    --parquet_path $SCRATCH/ai4mars/data/test_min1-00000-of-00001.parquet \
    --output_dir $SCRATCH/results/ai4mars_eval/v5 \
    --image_size 512 \
    --num_classes 4 \
    --num_visualize 30

# v6 evaluation (only if v6 finished training)
if [ -f $SCRATCH/results/segmentation/deeplabv3_v6/best_model.pth ]; then
    $PYTHON $PROJECT/src/scripts/eval_ai4mars.py \
        --checkpoint $SCRATCH/results/segmentation/deeplabv3_v6/best_model.pth \
        --parquet_path $SCRATCH/ai4mars/data/test_min1-00000-of-00001.parquet \
        --output_dir $SCRATCH/results/ai4mars_eval/v6 \
        --image_size 512 \
        --num_classes 4 \
        --num_visualize 30
else
    echo "v6 model not found yet — skipping"
fi
