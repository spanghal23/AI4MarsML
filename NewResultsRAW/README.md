# Mars Terrain Segmentation — Results Story

This folder tells the chronological story of how we arrived at our final segmentation pipeline. The work moves through three phases: a purely unsupervised clustering approach, a transition to manual annotations via Roboflow, and finally a DeepLabV3+ trained on classifier-generated pseudo masks.

> **Folder layout convention:** Each phase has a `summary/` directory with the headline figures (training curves, confusion matrices, PDF write-ups) and a `visuals/` directory containing the bulk prediction grids. Inside `visuals/`, each major experiment is stored both as a `.zip` archive (full set of images, downloadable) and as a `highlights/` folder with 2-3 representative PNGs that GitHub renders inline.

---

## Phase 1 — Clustering attempts (`01_clustering_attempts/`)

**Hypothesis:** Use DINOv2 patch features and cluster them with KMeans / spectral clustering to discover terrain classes without any labels.

**What we tried:**
- KMeans with `k = 4` (matching AI4Mars classes), `k = 6` (over-cluster + merge), and a `k = 3` position-debiased variant
- Spectral clustering at `k = 4` on a 400-image subset (it doesn't scale to all 31K)
- Multimodal experiments combining color, depth, and thermal features
- Silhouette-score and elbow analyses across `k = 2..10`

**Best silhouette scores:**
- `k = 3` debiased: **0.1086**
- `k = 4` raw: **0.1074**
- `k = 6`: 0.0971

**Why this didn't deliver a usable Mars segmenter on its own:**
- Cluster IDs are arbitrary — they don't map to soil/bedrock/sand/big_rock without manual interpretation
- Boundaries between similar classes (bedrock vs. soil) are noisy
- Class collapse: small classes (sand, big rock) don't form distinct clusters at this scale
- Silhouette in the 0.10s indicates very weak cluster separability

Useful outputs preserved here:
- `summary/clustering_analysis_report.pdf` — full LaTeX writeup of the clustering experiments
- `summary/elbow_silhouette.png` — k-selection analysis
- `summary/tsne_kmeans.png`, `summary/tsne_spectral.png` — feature space visualizations
- `visuals/kmeans_k4/`, `visuals/kmeans_k6/`, `visuals/kmeans_k3_debiased/` — clustered patch grids per image
- `visuals/spectral_k4/` — spectral clustering on subset
- `visuals/pixel_overlays_k4/` — clusters upsampled to pixel masks and overlaid on original images

This phase generated `clustering_k4/all_labels.npy` (31707 × 64 × 64) which was the first set of pseudo masks fed into early DeepLabV3+ training as a baseline.

---

## Phase 2 — Manual annotations + classifier (`02_manual_annotations_classifier/`)

**Hypothesis:** A small number of human annotations can teach a classifier head to map DINOv2 features to real terrain classes — no need to manually interpret cluster IDs.

**What we did:**
- Exported a stratified sample of BASEPROD images and uploaded them to Roboflow
- Team annotated polygons with 4 terrain classes (bedrock, big rock, sand, soil)
- Iterated: 55 images → 134 images
- Trained a small MLP head on top of frozen DINOv2 ViT-S/14
- Several iterations to fix issues:

| Run | Annotations | Loss / weights | Val mIoU | Notes |
|---|---|---|---|---|
| v1 | 55 | Cross-entropy | 0.13 | class collapse — model predicted only bedrock/soil |
| **v2** | 55 | Focal loss + oversampling + ignore background | **0.23** | classes balanced, big_rock and sand finally learned |
| 448 | 55 | v2 settings, 32×32 patches | 0.23 | resolution didn't help — bottleneck is data |
| v3 | 134 | v2 settings | 0.35 | bedrock and soil jumped, big_rock regressed |
| v4 | 134 | Auto-balanced focal loss (weights from pixel frequencies) | 0.30 | better balance but lower headline mIoU because eval rewards bias |

**Key finding:** focal loss + oversampling + ignoring the background class is what made the classifier actually learn the rare classes. Going from 55 → 134 annotations exposed that the new annotation distribution was soil-heavy, which the auto-balanced focal loss in v4 corrected.

Then we ran the trained classifier on **all 31,707 BASEPROD images** to produce per-patch pseudo masks (16×16 grid per image) plus per-patch confidence.

Useful outputs:
- `summary/v2_training_curves.png` — loss + mIoU per epoch for v2
- `summary/v2_confusion_matrix.png` — per-class agreement on the v2 validation split
- `visuals/v2_classifier_eval/` — predictions vs. ground truth for the 55-image v2 set
- `visuals/v4_448_classifier_eval/` — same but for the higher-resolution variant
- `visuals/v2_pseudo_masks_on_baseprod/` — v2 pseudo masks generated for unlabeled BASEPROD images
- `visuals/v4_pseudo_masks_on_baseprod/` — v4 pseudo masks (used to train the final DeepLabV3)

---

## Phase 3 — DeepLabV3+ on pseudo masks (`03_deeplab_final/`)

**Hypothesis:** A full segmentation model (DeepLabV3+) trained at pixel resolution on the classifier's blocky 16×16 pseudo masks will smooth them into clean, full-resolution segmentations.

**What we did:** trained DeepLabV3+ on multiple iterations of pseudo masks.

| Run | Pseudo masks | Backbone | Val mIoU | Notes |
|---|---|---|---|---|
| v2 | v2 classifier | smp DeepLabV3+ ResNet-50 | 0.6565 | first promising result |
| v3 | v3 classifier | smp DeepLabV3+ ResNet-50 | 0.6365 | regressed slightly because v3 pseudo masks were soil-skewed |
| v4 | v4 classifier (auto-balanced) | smp DeepLabV3+ ResNet-50 | 0.6505 | recovered — visually better than v2 |
| **v5** | v4 + confidence ≥ 0.5 + ignore background | torchvision `deeplabv3_resnet50` (aux loss, 4 classes) | **0.8978** (epoch 8) | confidence filtering made the biggest jump |
| v6 | same as v5 + class weights `3.0/0.5/1.0/1.0` to favor bedrock | same | TBD | rover-safety bias: prefers bedrock (drivable) over big_rock |

**The big jump from v4 → v5** came from three changes layered together: filtering out low-confidence pseudo-mask patches (only training on patches the classifier was sure about), explicitly ignoring the background class via `ignore_index`, and the staged training schedule (freeze backbone for 3 epochs, then unfreeze with reduced LR).

**v6 motivation:** for an actual rover, falsely calling a region `big_rock` blocks safe driving paths. v6 trades a bit of headline mIoU for safer behavior — predict `bedrock` when uncertain.

Useful outputs:
- `summary/v2_training_curves.png` — loss and mIoU curves for the first DeepLabV3 run
- `visuals/deeplabv3_v2_initial/` — per-epoch sample predictions from the v2 run
- `visuals/deeplabv3_v3_grid/` — v3 prediction grid (50 images)
- `visuals/deeplabv3_v4_grid_200/` — v4 prediction grid (200 evenly-spaced images)
- `visuals/deeplabv3_v5_grid_200/` — **the current best results** (200 evenly-spaced images, pseudo-mask vs. v5 prediction)

---

## Where this is going next

Stage 11 of the project is evaluating these models on **AI4Mars** (real Mars rover imagery with human ground truth). Code is written (`src/scripts/eval_ai4mars.py`); results will land here once the model is run on AI4Mars test parquets.

Best Earth-trained model so far: **DeepLabV3 v5 — val mIoU 0.90 against pseudo-labels.** The unknown is the Earth → Mars domain gap.
