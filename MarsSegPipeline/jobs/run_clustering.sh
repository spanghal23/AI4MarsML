#!/bin/bash
#SBATCH --job-name=clustering
#SBATCH --nodes=1 --ntasks-per-node=16
#SBATCH --gres=gpu:V100:1
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --qos=coc-ice
#SBATCH --output=/home/hice1/nfischer30/cs7641/logs/%j_clustering.out
#SBATCH --error=/home/hice1/nfischer30/cs7641/logs/%j_clustering.err

set -e

SCRATCH=/storage/ice1/9/7/nfischer30
PROJECT=/home/hice1/nfischer30/cs7641
PYTHON=/storage/ice1/9/7/nfischer30/.conda/envs/cs7641-proj/bin/python

mkdir -p $PROJECT/logs
export HF_HOME=$SCRATCH/.hf_cache
export TORCH_HOME=$SCRATCH/.torch_hub

$PYTHON $PROJECT/src/scripts/clustering_faissKMEANS.py \
    --features_path  $SCRATCH/artifacts/features/patch_features_896.npy \
    --k 3 \
    --train_images 2000 \
    --assign_chunk 500 \
    --vis_images 20 \
    --niter 20 \
    --parquet_dir $SCRATCH/baseprod_parquet \
    --output_dir  $SCRATCH/results/clustering_k3_debias
