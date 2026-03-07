# Mars Rover Semantic Segmentation — Project Context & Handoff Document

**CS 7641 Group 6 | Spring 2026**
**Team**: Trisha Singh, Noah Fischer, Steven Baker, Sameer Panghal, Harrison Jenkins

---

## CURRENT OBJECTIVE: Midterm Checkpoint (10% of grade)

**Read `MIDTERM_REQUIREMENTS.md` for full details.** The midterm requires:
- At least 1 preprocessing method AND 1 ML model **implemented with working code**
- Both unsupervised AND supervised methods implemented (CS 7641 requirement)
- Actual **visualizations and quantitative metrics** (not just planned — real results)
- Updated report on GT GitHub Pages with Gantt chart and contribution table
- GitHub repo with README.md documenting all directories and files

**Minimum deliverables**: DINO feature extraction → spectral clustering with t-SNE/Silhouette plots (unsupervised) → train DeepLabV3+ on pseudo-labels with mIoU results (supervised).

See `docs/midterm_checkpoint_guidelines.pdf` for the official rubric.
See `docs/proposal_guidelines.pdf` for the original proposal requirements (already completed).

---

## Project Summary

We're building a deep learning pipeline for semantic segmentation of Mars terrain. The goal is to train on Earth-based Mars-analog imagery (no labels) and transfer to actual Mars imagery. The model classifies every pixel as one of 4 terrain types: soil, bedrock, sand, or big rock.

**Why it matters**: Mars rovers (Spirit, Opportunity, Curiosity) have gotten stuck or damaged because their navigation systems lack semantic understanding of terrain. Our model would give a rover "eyes that understand what it's looking at."

**Core research question**: Can a model trained entirely on Earth analog data generalize to real Martian terrain?

---

## Datasets

### Earth (Training)
- **BASEPROD** — ESA's Benchmark for Autonomous Systems on Earth for Planetary Robotic Operations. RGB imagery from Realsense D435i camera (1920×1080). Unlabeled. This is our primary Earth training data.
- **RUGD** (optional supplement) — Labeled outdoor terrain data from Earth environments.

### Mars (Evaluation Only — DO NOT train on this)
- **AI4Mars** — 326K+ crowd-labeled images from actual Mars rovers. 4 classes: Soil, Bedrock, Sand, Big Rock. Has both expert labels (~1K images) and citizen science labels (~10K+). This is our test set.
- **S5Mars** (optional) — Semi-supervised Mars segmentation dataset from Zenodo.

---

## Pipeline Overview

```
Earth Images (BASEPROD, unlabeled)
        │
        ▼
[1] Preprocessing — resize, normalize, augment
        │
        ▼
[2] Feature Extraction — DINO ViT (pretrained, off-the-shelf)
    │                       Also train SimCLR for comparison
    ▼
[3] Clustering — Spectral Clustering (primary) + K-Means (baseline)
    │              Filter 20% most uncertain samples per cluster
    ▼
[4] Pseudo-Label Generation — cluster IDs → pixel-level segmentation masks
        │
        ▼
[5] Supervised Segmentation — DeepLabV3+ and U-Net trained on pseudo-labels
    │                          2 rounds of iterative self-training
    ▼
[6] Three-Stage Evaluation
    ├── Stage 1: Evaluate on Earth validation data (baseline)
    ├── Stage 2: Evaluate on AI4Mars zero-shot (domain gap measurement)
    └── Stage 3: Domain adaptation → re-evaluate (improvement measurement)
```

---

## Methods Detail

### Feature Extraction
- **DINO** (primary): Pretrained Vision Transformer from Facebook Research. Use ViT-B/8 or ViT-S/8. Extract CLS token for global features OR dense patch features (32×32 grid of 768-dim vectors for 256×256 input). No training needed — just download weights and run inference.
- **SimCLR** (comparison/ablation): ResNet-50 backbone, trained from scratch on BASEPROD. NT-Xent loss, temperature=0.5, 100-200 epochs. This fulfills the original proposal and gives us an ablation comparing self-supervised approaches.

### Clustering (Noah + Trisha's responsibility)
- **Spectral Clustering**: sklearn implementation, nearest neighbors affinity (30 neighbors), n_clusters=4, n_components=4. Based on COMUS paper showing it outperforms K-Means.
- **K-Means**: Baseline comparison. Run k=2 through k=10, evaluate with Silhouette Score and elbow plot.
- **Filtering**: Remove 20% most uncertain samples per cluster (distance to centroid in spectral embedding). COMUS showed 20-40% filtering works well.
- **Pseudo-mask creation**: For dense DINO features, cluster the 32×32 patch feature map per image, upsample to original resolution. For SimCLR, use superpixel regions.

### Segmentation Models
- **DeepLabV3+**: Primary model. ResNet-50 encoder initialized with DINO pretrained weights. Trained on pseudo-labels.
- **U-Net**: Comparison model. Same encoder setup.
- **Self-training** (from COMUS): Train teacher on pseudo-labels → teacher predicts new masks on all images → train student on improved masks. 2 iterations. Adam optimizer, lr=0.00006, batch size 56, input 512×512, cross-entropy loss.
- **Loss functions to compare**: Cross-entropy, Dice Loss, Focal Loss (for class imbalance).

### Evaluation Metrics
- Mean IoU (mIoU) — primary metric
- Per-class IoU — identifies hardest terrain types
- Pixel accuracy — baseline metric
- Silhouette Score & ARI — clustering quality
- Confusion matrices
- t-SNE and PCA visualizations

### Domain Adaptation (Stage 3 — needs owner)
- Easiest: Fine-tune Earth-trained model on small AI4Mars expert label subset
- Style transfer: Histogram matching or CycleGAN (Earth→Mars appearance)
- Feature alignment: Adversarial domain discriminator
- Test-time augmentation: Average predictions across augmented versions

---

## Task Assignments

| Task | Owner |
|------|-------|
| Earth Data Acquisition (BASEPROD, RUGD) | Harrison, Steven |
| Mars Data Acquisition (AI4Mars, S5Mars) | Sameer, Trisha |
| Data Preprocessing & Augmentation | Steven, Harrison |
| DINO Feature Extraction | Steven, Harrison |
| SimCLR Training (for comparison) | Steven, Harrison |
| Spectral Clustering + Filtering + Pseudo-labels | Noah, Trisha |
| DeepLabV3+ Training + Self-Training Loop | Harrison, Sameer |
| U-Net Comparison Model | Harrison, Sameer |
| Domain Adaptation (Stage 3) | **UNASSIGNED** |
| Evaluation & Visualizations | All |
| Final Report & Presentation | All |

---

## File Structure (Target)

```
mars-segmentation/
├── README.md
├── requirements.txt
├── data/
│   ├── earth/
│   │   ├── baseprod/
│   │   │   ├── images/
│   │   │   └── metadata/
│   │   └── rugd/
│   │       ├── images/
│   │       └── labels/
│   └── mars/
│       ├── ai4mars/
│       │   ├── images/
│       │   ├── labels/
│       │   └── expert_labels/
│       └── s5mars/
│           ├── images/
│           └── labels/
├── src/
│   ├── data/
│   │   ├── dataset.py            # PyTorch Dataset classes
│   │   ├── preprocessing.py      # Resize, normalize, augment
│   │   └── superpixels.py        # SLIC superpixel extraction
│   ├── features/
│   │   ├── dino_extract.py       # DINO feature extraction
│   │   └── simclr_train.py       # SimCLR training loop
│   ├── clustering/
│   │   ├── spectral.py           # Spectral clustering + filtering
│   │   ├── kmeans.py             # K-Means baseline
│   │   └── pseudo_labels.py      # Generate pixel-level pseudo-masks
│   ├── models/
│   │   ├── deeplabv3.py          # DeepLabV3+ setup and training
│   │   ├── unet.py               # U-Net setup and training
│   │   └── self_training.py      # Iterative self-training loop
│   ├── evaluation/
│   │   ├── metrics.py            # mIoU, per-class IoU, pixel acc
│   │   ├── visualization.py      # t-SNE, PCA, confusion matrices
│   │   └── domain_gap.py         # Earth vs Mars comparison
│   └── utils/
│       ├── config.py             # Hyperparameters and paths
│       └── logging.py            # Experiment tracking (wandb)
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_extraction.ipynb
│   ├── 03_clustering_analysis.ipynb
│   ├── 04_training.ipynb
│   └── 05_evaluation.ipynb
├── configs/
│   └── default.yaml              # All hyperparameters
├── checkpoints/                  # Saved model weights
├── results/                      # Metrics, plots, tables
└── docs/
    ├── proposal_slides.pdf
    ├── comus_paper.pdf
    └── meeting_notes/
```

---

## Requirements

```
torch>=2.0
torchvision>=0.15
segmentation-models-pytorch>=0.3.3
albumentations>=1.3
scikit-learn>=1.3
scikit-image>=0.21          # for SLIC superpixels
matplotlib>=3.7
seaborn>=0.12
numpy>=1.24
pandas>=2.0
wandb>=0.15                 # experiment tracking
timm>=0.9                   # for DINO model loading
opencv-python>=4.8
Pillow>=10.0
scipy>=1.11
tqdm>=4.65
pyyaml>=6.0
```

---

## Key References

1. Swan et al., "AI4Mars: A Dataset for Terrain-Aware Autonomous Driving on Mars," CVPR 2021
2. Arvidson et al., "Spirit Mars Rover Mission: Overview and Selected Results," NASA 2016
3. Eder et al., "Curiosity Wheel Damage and Its Impact," IEEE Aerospace 2022
4. S5Mars: Self-Supervised and Semi-Supervised Learning for Mars Segmentation, Zenodo 2023
5. Zhang et al., "S5Mars: Semi-Supervised Learning for Mars Semantic Segmentation," arXiv 2023
6. MarsScapes: A Semantic Segmentation Dataset for Mars, InRobots, GitHub
7. ESA BASEPROD: Benchmark for Autonomous Systems on Earth for Planetary Robotic Operations
8. **Zadaianchuk et al., "Unsupervised semantic segmentation with self-supervised object-centric representations," arXiv 2022 — Primary methodological reference (COMUS paper)**
9. Caron et al., "Emerging Properties in Self-Supervised Vision Transformers" (DINO), ICCV 2021

---

## Immediate Next Steps (Prioritized for Midterm)

**Everything below is ordered by midterm priority — do these in order.**

1. **Create the project file structure** (done — this repo)
2. **Install dependencies** (`pip install -r requirements.txt`)
3. **Download datasets**: BASEPROD from ESA, AI4Mars from NASA, DINO weights from `facebookresearch/dino`
4. **Build data loading pipeline** — `src/data/dataset.py` and `src/data/preprocessing.py`
5. **Run DINO feature extraction** — `src/features/dino_extract.py` on BASEPROD images
6. **Spectral clustering + K-Means** — `src/clustering/spectral.py` — produce Silhouette scores, t-SNE/PCA plots ← THIS IS THE UNSUPERVISED REQUIREMENT
7. **Generate pseudo-labels** — `src/clustering/pseudo_labels.py`
8. **Train DeepLabV3+** on pseudo-labels — `src/models/deeplabv3.py` — produce mIoU, per-class IoU, sample predictions ← THIS IS THE SUPERVISED REQUIREMENT
9. **Write evaluation code** — `src/evaluation/metrics.py` and `src/evaluation/visualization.py`
10. **Update GT GitHub Pages report** with actual results, updated Gantt chart, contribution table
11. **Update README.md** with directory/file descriptions (required format: `/dir/ : Description`)

---

## Important Design Decisions Still Open

- **Dense patch features vs. superpixel regions**: Dense DINO patches (32×32 grid) are probably better for terrain since there's no foreground/background. Test both.
- **Grayscale vs. color**: Grayscale reduces domain gap but loses discriminative info. Run experiments both ways.
- **Domain adaptation owner**: Someone needs to claim Stage 3.
- **Over-clustering**: Try 4 clusters (matching AI4Mars) vs. 6-8 clusters then merging. COMUS showed over-clustering + majority voting can outperform exact-match clustering.
- **Image resolution**: 256×256 for dev, 512×512 for final. Confirm GPU can handle 512.
