# Mars Rover Semantic Segmentation

**CS 7641 – Machine Learning | Spring 2026 | Group 6**

Semantic segmentation of Martian terrain using unsupervised learning on Earth-analog data with cross-domain transfer to Mars imagery.

## Team
- Trisha Singh
- Noah Fischer
- Steven Baker
- Sameer Panghal
- Harrison Jenkins

## Setup

```bash
conda env create -f environment.yml
conda activate cs7641-proj
# Later - as needed to sync environment updates 
conda env update -f environment.yml --prune
```

## Pipeline

1. Data Preprocessing - Resize, normalize, augment Earth/Mars imagery
2. Feature Extraction - DINO ViT (primary) + SimCLR (comparison)
3. Clustering - Spectral clustering + K-Means baseline
4. Pseudo-Label Generation - Cluster IDs → pixel-level masks
5. Supervised Segmentation - DeepLabV3+ with self-training
6. Evaluation - Three-stage: Earth baseline → Mars zero-shot → Domain adaptation

## Directory & File Structure

```
/environment.yaml                                       : Conda environment definition (with dependencies)
/MarsSegPipeline/                                       : Various results from our pipeline
/MarsSegPipeline/clustering_results/                    : Results from our earlier clustering experiments
/MarsSegPipeline/deeplabv3_prediction_results           : Results from predictions using our DeepLabV3-trained models with the AI4MARS dataset.
/MarsSegPipeline/deeplabv3_prediction_results/
     ai4mars_eval_summaries                             : Spreadsheet containing the mIoU and pixel accuracy values from each AI4MARS prediction run
/MarsSegPipeline/deeplabv3_training_results             : Output from training our DeepLabV3 models with the BASEPROD dataset.
/notebooks/                                             : Jupyter notebooks for exploration and experiments
/notebooks/Clustering.ipynb                             : K-Means and Spectral Clustering Analysis
/notebooks/Encoder.ipynb                                : Data pre-processing
/slurm_jobs/                                            : Various slurm jobs used for our pipeline
/src/scripts/                                           : All source code 
/src/scripts/archive                                    : Various scripts not used in the final pipeline
/src/scripts/archive/clustering_comparison.py           : Comparison of K-Means vs Spectral Clustering
/src/scripts/archive/clustering_faissKMEANS_debias.py   : Faiss GPU KMeans with per-position mean subtraction
/src/scripts/archive/common.py                          : Helper functions used by improved_training.py
/src/scripts/archive/Encoder.py                         : Early DINOv2 student-teacher encoder
/src/scripts/archive/evaluate_representations.py        : Compare pretrained vs adapted DINOv2 encoder features
/src/scripts/archive/improved_training.py               : Improved DINOv2 training pipeline
/src/scripts/archive/train_dino_improved.py             : Entrypoint for improved_training.py
/src/scripts/archive/trainer.py                         : Early training loop for DINOv2 encoder
/src/scripts/clustering_faissKMEANS.py                  : Faiss GPU KMeans on raw DINOv2 patch features
/src/scripts/data_preprocess.py                         : Data pre-processing scripts
/src/scripts/eval_ai4mars.py                            : Evaluate trained DeepLabV3(+) model against AI4MARS dataset
/src/scripts/extract_all.py                             : Run DINOv2 patch-token extraction on BASEPROD dataset
/src/scripts/train_segmentation.py                      : Relatively simple DeepLabV3+ training script, used on our v3/v4 models
/src/scripts/train_segmentation_pseudo_stage1.py        : Advanced DeepLabV3 training script, used on our v5-v8 models
/src/scripts/train_segmentation_adv.py                  : Advanced DeepLabV3+ training script, used on our v9-v10 models
```

## Reports
- `index.md` (Project proposal)
- `midterm_checkpoint.md`
- `final_report.md`