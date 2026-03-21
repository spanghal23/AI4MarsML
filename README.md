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

1. Data Preprocessing — Resize, normalize, augment Earth/Mars imagery
2. Feature Extraction — DINO ViT (primary) + SimCLR (comparison)
3. Clustering — Spectral clustering + K-Means baseline
4. Pseudo-Label Generation — Cluster IDs → pixel-level masks
5. Supervised Segmentation — DeepLabV3+ and U-Net with self-training
6. Evaluation — Three-stage: Earth baseline → Mars zero-shot → Domain adaptation

## Directory & File Structure

```
/environment.yaml                               : Conda environment definition (with dependencies)
/notebooks/                                     : Jupyter notebooks for exploration and experiments
/notebooks/Clustering.ipynb                     : K-Means and Spectral Clustering Analysis
/notebooks/Encoder.ipynb                        : Data pre-processing
/LocalSubset/                                   : Folder containing sample images to test data pre-processing
/Results/                                       : Output metrics/plots
/Results/64x64/clustering_k3_debias/            : Results of debiased k=3 clustering
/Results/64x64/clustering_k4/                   : Results of k=4 clustering
/Results/64x64/clustering_k4_500/               : Results of k=4 clustering, trained on only 500 images 
/Results/64x64/clustering_k4_debias/            : Results of debiased k=4 clustering
/Results/64x64/clustering_k6/                   : Results of k=6 clustering
/Results/64x64/<folder>/k-means_001.png         : Images 0-4 with clustering results
/Results/64x64/<folder>/k-means_002.png         : Images 5-9 with clustering results
/Results/64x64/<folder>/k-means_003.png         : Images 10-14 with clustering results
/Results/64x64/<folder>/k-means_004.png         : Images 15-19 with clustering results
/Results/64x64/<folder>/pseudo_masks.png        : Pseudo-mask visualization 
/Results/64x64/<folder>/tsne_kmeans.png         : t-SNE visualization of clustering results
/Results/<others>/                              : Miscellaneous testing results preserved for context
/src/scripts/                                   : All source code 
/src/scripts/clustering_comparison.py           : Comparison of K-Means vs Spectral Clustering
/src/scripts/clustering_faissKMEANS.py          : Faiss GPU KMeans on raw DINOv2 patch features
/src/scripts/clustering_faissKMEANS_debias.py   : Faiss GPU KMeans with per-position mean subtraction
/src/scripts/common.py                          : Helper functions used by improved_training.py
/src/scripts/data_preprocess.py                 : Data pre-processing scripts
/src/scripts/Encoder.py                         : Early DINOv2 student-teacher encoder
/src/scripts/evaluate_representations.py        : Compare pretrained vs adapted DINOv2 encoder features
/src/scripts/extract_all.py                     : Run DINOv2 patch-token extraction on BASEPROD dataset
/src/scripts/improved_training.py               : Improved DINOv2 training pipeline
/src/scripts/train_dino_improved.py             : Entrypoint for improved_training.py
/src/scripts/trainer.py                         : Early training loop for DINOv2 encoder

```
