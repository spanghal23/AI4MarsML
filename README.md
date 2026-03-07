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
pip install -r requirements.txt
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
/data/                              : All datasets (Earth and Mars imagery)
/data/earth/baseprod/images/        : BASEPROD Earth-analog RGB images (Realsense D435i)
/data/earth/baseprod/metadata/      : BASEPROD camera metadata and timestamps
/data/earth/rugd/images/            : RUGD outdoor terrain images (supplementary)
/data/earth/rugd/labels/            : RUGD ground truth segmentation labels
/data/mars/ai4mars/images/          : AI4Mars rover images (test set — not for training)
/data/mars/ai4mars/labels/          : AI4Mars crowd-sourced segmentation labels
/data/mars/ai4mars/expert_labels/   : AI4Mars high-quality expert labels (~1K images)
/data/mars/s5mars/images/           : S5Mars semi-supervised dataset images (optional)
/data/mars/s5mars/labels/           : S5Mars segmentation labels

/src/                               : All source code
/src/data/dataset.py                : PyTorch Dataset classes for BASEPROD and AI4Mars
/src/data/preprocessing.py          : Image resizing, normalization, augmentation pipeline
/src/features/dino_extract.py       : DINO ViT feature extraction (CLS token + dense patches)
/src/features/simclr_train.py       : SimCLR self-supervised training loop (comparison)
/src/clustering/spectral.py         : Spectral clustering with uncertainty filtering
/src/clustering/kmeans.py           : K-Means baseline clustering
/src/clustering/pseudo_labels.py    : Pixel-level pseudo-mask generation from clusters
/src/models/deeplabv3.py            : DeepLabV3+ training and inference
/src/models/unet.py                 : U-Net training and inference
/src/models/self_training.py        : Iterative teacher-student self-training loop
/src/evaluation/metrics.py          : mIoU, per-class IoU, pixel accuracy, Silhouette, ARI
/src/evaluation/visualization.py    : t-SNE, PCA, confusion matrices, prediction overlays
/src/evaluation/domain_gap.py       : Earth vs Mars feature distribution comparison
/src/utils/config.py                : Config loader and project path definitions

/configs/default.yaml               : All hyperparameters (clustering, training, evaluation)
/notebooks/                         : Jupyter notebooks for exploration and experiments
/checkpoints/                       : Saved model weights (.pt/.pth files)
/results/                           : Output metrics, plots, and tables

/docs/                              : Project documentation
/docs/proposal_slides.pdf           : Original project proposal presentation
/docs/proposal_guidelines.pdf       : CS 7641 proposal rubric and requirements
/docs/midterm_checkpoint_guidelines.pdf : CS 7641 midterm checkpoint rubric and requirements
/docs/comus_paper.pdf               : Zadaianchuk et al. COMUS paper (methodological reference)
/docs/Mars_Segmentation_Project_Roadmap.md          : Full step-by-step project roadmap
/docs/COMUS_Summary_and_Updated_Methodology.md      : COMUS paper summary + updated methodology
/docs/meeting_notes/                : Team meeting notes and task breakdowns

/PROJECT_CONTEXT.md                 : Complete project context (start here)
/MIDTERM_REQUIREMENTS.md            : Midterm checkpoint deliverables and priority order
/requirements.txt                   : Python dependencies
```

See `PROJECT_CONTEXT.md` for full project details, methodology, and current objectives.
See `MIDTERM_REQUIREMENTS.md` for the midterm checkpoint deliverables we're working toward.
