# Mars Terrain Segmentation Pipeline

> This file was partially AI-generated based on the variety of training scripts and testing results that we made on PACE
> at an earlier point in time and may not be representative of our final project state.

---

## Overview

Semantic segmentation of Mars-analog terrain (4 classes: bedrock, big rock, sand, soil) using a hybrid unsupervised/semi-supervised pipeline:

1. Pretrained **DINOv2** extracts patch features from BASEPROD Earth imagery
2. A small **classifier head** is trained on 134 hand-labeled images
3. The classifier generates **pseudo masks** for all 31,707 BASEPROD images
4. **DeepLabV3+** is trained on those pseudo masks at full resolution

Best result so far: **DeepLabV3+ mIoU = 0.65** against pseudo masks; visually coherent predictions.

---

## Prerequisites (PACE)

- Conda environment: `/storage/ice1/9/7/nfischer30/.conda/envs/cs7641-proj`
- BASEPROD parquet data: `/storage/ice1/9/7/nfischer30/baseprod_parquet`
- Results directory: `/storage/ice1/9/7/nfischer30/results/`
- Project code directory: `/home/hice1/nfischer30/cs7641/`
- All job scripts assume those paths — update them if running under a different account

---

## Pipeline Stages

### Stage 1 — DINO Feature Extraction
Extract DINOv2 ViT-S/14 patch features for every BASEPROD image.

- **Script**: `src/scripts/extract_all.py`
- **Job**: `jobs/extract_features.sh`
- **Input**: parquet images
- **Output**: `patch_features_color_{res}.npy` of shape `(N, P, 384)` where P = (res/14)²
- **Time**: ~2 hours on V100

```bash
sbatch jobs/extract_features.sh
```

---

### Stage 2 — Baseline KMeans Clustering (optional, for comparison)
Pure unsupervised cluster IDs — useful as a baseline.

- **Script**: `src/scripts/clustering_faissKMEANS.py`
- **Job**: `jobs/run_clustering.sh`
- **Output**: `results/clustering_k4/all_labels.npy` of shape `(N, 64, 64)`
- **Time**: ~30 min

---

### Stage 3 — Export Images for Annotation
Samples evenly-spaced images from BASEPROD, skipping any already labeled.

- **Script**: `src/scripts/export_images_no_conflict.py`
- **Job**: `jobs/export_more_images.sh`
- **Output**: PNG images named `baseprod_{index}.png`

Then upload those PNGs to **Roboflow**, annotate polygons, and export as **COCO Segmentation**.

---

### Stage 4 — Convert COCO to PNG Masks
Converts Roboflow's COCO JSON (polygons + RLE) into class-ID PNG masks.

- **Script**: `src/scripts/coco_to_masks.py`
- **Output**: `data/roboflow_labeled_v2/{images,masks}/` — image/mask pairs at 224×224

Class mapping:
- `0` = background (unlabeled)
- `1` = Bedrock
- `2` = Big Rock
- `3` = Sand
- `4` = Soil

```bash
python src/scripts/coco_to_masks.py \
    --coco_json data/roboflow_coco_v2/_annotations.coco.json \
    --image_dir data/roboflow_coco_v2 \
    --output_dir data/roboflow_labeled_v2 \
    --image_size 224
```

---

### Stage 5 — Train Classifier Head
Frozen DINOv2 backbone + MLP head (384 → 64 → 5 classes). Trained on hand-labeled patches.

- **Script**: `src/scripts/train_classifier_roboflow.py`
- **Job**: `jobs/train_classifier_v4.sh`
- **Key features**:
  - Focal loss with alpha weights auto-derived from pixel-level class frequencies (handles skew)
  - WeightedRandomSampler oversamples images with rare classes
  - Augmentation: h/v flips + 90° rotations
  - Background (class 0) ignored in loss via `ignore_index=0`
- **Output**: `classifier_roboflow_v4/best_classifier.pth`
- **Time**: ~5 minutes

```bash
sbatch jobs/train_classifier_v4.sh
```

The job also runs evaluation (Stage 6) automatically at the end.

---

### Stage 6 — Evaluate Classifier
Produces per-class IoU, confusion matrix, and prediction/ground-truth comparison grids.

- **Script**: `src/scripts/eval_classifier_roboflow.py`
- **Output**: `eval_summary.json`, `confusion_matrix.png`, `predictions_001.png` …

---

### Stage 7 — Generate Pseudo Masks on All BASEPROD
Runs the trained classifier on every BASEPROD image to produce pseudo masks.

- **Script**: `src/scripts/predict_classifier.py`
- **Job**: `jobs/predict_classifier_v4.sh`
- **Output**:
  - `classifier_pseudo_masks_v4/all_labels.npy` — `(31707, 16, 16)` uint8 class IDs
  - `classifier_pseudo_masks_v4/all_confidence.npy` — `(31707, 16, 16)` float16 softmax max
- **Time**: ~40 minutes

```bash
sbatch jobs/predict_classifier_v4.sh
```

---

### Stage 8 — Visualize Pseudo Masks (optional)
Sanity-check before committing 3 hours to DeepLabV3 training.

- **Script**: `src/scripts/visualize_pseudo_masks.py`
- **Job**: `jobs/visualize_v4.sh`
- **Output**: PNG pages of image | pseudo-mask | overlay

---

### Stage 9 — Train DeepLabV3 (v5)
Full-resolution segmentation model trained on pseudo masks with confidence filtering and staged backbone unfreezing.

- **Script**: `src/scripts/train_segmentation_pseudo_stage1.py`
- **Job**: `jobs/train_segmentation_v5.sh`
- **Key features**:
  - torchvision `deeplabv3_resnet50` with auxiliary loss head
  - Backbone frozen for first 3 epochs (decoder pretrain), then unfrozen with `backbone_lr_mult=0.1`
  - Confidence filtering: patches below `--confidence_threshold 0.5` become `ignore_index`
  - Background class (id 0) fully ignored via `--ignore_index 0`, `--num_classes 4` — labels get auto-remapped from 1..4 to 0..3
  - Persistent disk cache of resized images + labels; subsequent runs skip the cache build
  - Fully resumable via `resume_latest.pth` if the SLURM job is preempted
  - Per-class IoU tracked via global confusion matrix (not batch-averaged)
- **Input**:
  - `classifier_pseudo_masks_v4/all_labels.npy` (1-based pseudo labels)
  - `classifier_pseudo_masks_v4/all_confidence.npy`
- **Output**: `segmentation/deeplabv3_v5/best_model.pth`, `training_curves.png`, per-epoch sample predictions
- **Time**: ~3-4 hours

```bash
sbatch jobs/train_segmentation_v5.sh
```

---

### Stage 10 — Inspect DeepLabV3 Predictions
Large-batch visualization of image | pseudo-mask | DeepLabV3 prediction for visual QA.

- **Script**: `src/scripts/predict_deeplabv3_v5.py`
- **Job**: `jobs/predict_deeplabv3_v5.sh`
- **Note**: This script is specific to the v5 model (torchvision `deeplabv3_resnet50` with dict outputs and 4-class remapped labels). Don't use it on older models.
- **Output**: 200 evenly-spaced image triples in `predictions_grid_200/`

```bash
sbatch jobs/predict_deeplabv3_v5.sh
```

---

### Stage 11 — AI4Mars Evaluation
The actual final goal: evaluate the trained DeepLabV3 on real Mars rover images with human-labeled ground truth.

- **Script**: `src/scripts/eval_ai4mars.py`
- **Job**: `jobs/eval_ai4mars.sh`
- **Input**:
  - Trained DeepLabV3 v5 (and v6 if available) `best_model.pth`
  - AI4Mars test parquet (`test_min1-00000-of-00001.parquet`, 322 images, expert-labeled)
- **Class mapping** (AI4Mars → our model):
  - 0 (soil) → 3 (soil)
  - 1 (bedrock) → 0 (bedrock)
  - 2 (sand) → 2 (sand)
  - 3 (big rock) → 1 (big_rock)
  - 255 (NULL — sky/rover/out of range) → ignored
- **Output**: `ai4mars_eval/{v5,v6}/` containing
  - `ai4mars_eval_summary.json` — per-class IoU, mIoU, pixel accuracy, full confusion matrix
  - `ai4mars_confusion_matrix.png`
  - `ai4mars_predictions_*.png` — side-by-side image / GT / prediction grids
- **Time**: ~10-30 min depending on queue

```bash
sbatch jobs/eval_ai4mars.sh
```

#### Getting the AI4Mars data onto PACE (one-time setup)
The script expects parquet shards from the Hugging Face dataset `hassanjbara/AI4MARS`. Download with:

```bash
mkdir -p /storage/ice1/9/7/nfischer30/ai4mars
$PYTHON -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='hassanjbara/AI4MARS',
    repo_type='dataset',
    local_dir='/storage/ice1/9/7/nfischer30/ai4mars'
)
"
```

If `huggingface_hub` is missing, `pip install huggingface_hub` into the conda env first.

---

## Supporting Modules

- `src/scripts/data_preprocess.py` — `BaseProdDataset`, `get_parquet_files`, normalization constants
- `src/scripts/learnFeatures.py` — `Classifier` class (frozen DINOv2 + MLP head)

These are imported by multiple pipeline scripts — keep them alongside the others.

---

## Current Artifacts on PACE

| Output | Path |
|---|---|
| DINO features | `/storage/ice1/9/7/nfischer30/artifacts/features/patch_features_color_*.npy` |
| KMeans pseudo labels | `/storage/ice1/9/7/nfischer30/results/clustering_k4/all_labels.npy` |
| Trained classifier (v4) | `/storage/ice1/9/7/nfischer30/results/classifier_roboflow_v4/best_classifier.pth` |
| Classifier pseudo masks (v4) | `/storage/ice1/9/7/nfischer30/results/classifier_pseudo_masks_v4/all_labels.npy` |
| Classifier confidence (v4) | `/storage/ice1/9/7/nfischer30/results/classifier_pseudo_masks_v4/all_confidence.npy` |
| Trained DeepLabV3 (v4, smp) | `/storage/ice1/9/7/nfischer30/results/segmentation/deeplabv3_clf_v4/best_model.pth` |
| Trained DeepLabV3 (v5, torchvision) | `/storage/ice1/9/7/nfischer30/results/segmentation/deeplabv3_v5/best_model.pth` |

---

## Key Lessons Learned

1. **Class imbalance destroys performance** — early runs collapsed onto dominant classes (bedrock/soil). Fixed with focal loss + oversampling + ignore_index for background.
2. **Auto-balanced weights beat hand-tuned ones** when the annotation distribution shifts between dataset versions.
3. **Label quality beats label quantity** — going from 55 to 134 images only helped once class weights were auto-derived from pixel frequencies.
4. **Higher input resolution (448 vs 224) didn't help** — bottleneck is data quantity, not model capacity.
5. **DeepLabV3+ cleans up noisy pseudo labels** — 0.23 mIoU classifier → 0.65 mIoU segmentation model, producing coherent predictions at full pixel resolution.
