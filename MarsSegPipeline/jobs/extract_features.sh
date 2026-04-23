#!/bin/bash
#SBATCH --job-name=dino-extract
#SBATCH --nodes=1 --ntasks-per-node=12
#SBATCH --gres=gpu:V100:1
#SBATCH --time=2:00:00
#SBATCH --qos=coc-ice
#SBATCH --output=/home/hice1/nfischer30/cs7641/logs/%j_extract.out
#SBATCH --mail-type=NONE

cd $SLURM_SUBMIT_DIR

SCRATCH=/storage/ice1/9/7/nfischer30
PROJECT=/home/hice1/nfischer30/cs7641

PYTHON=/storage/ice1/9/7/nfischer30/.conda/envs/cs7641-proj/bin/python

mkdir -p $PROJECT/logs
mkdir -p $SCRATCH/artifacts/features

export HF_HOME=$SCRATCH/.hf_cache
export TORCH_HOME=$SCRATCH/.torch_hub

$PYTHON $PROJECT/src/scripts/extract_all.py \
    --data_dir  $SCRATCH/baseprod_parquet \
    --output    $SCRATCH/artifacts/features/patch_features_896.npy \
    --res 896 \
    --batch_size 32
