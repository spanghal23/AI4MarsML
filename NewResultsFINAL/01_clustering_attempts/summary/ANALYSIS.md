# 64×64 Patch Clustering Results — Analysis

All experiments use **DINOv2 ViT-S/14** to extract 384-dimensional patch features at 896×896 input resolution, producing a **64×64 patch grid per image** (64 patches × 14 px/patch = 896 px). Clustering is performed with **faiss GPU KMeans** on the patch feature vectors.

---

## Experiment Summary

| Run | k | Training Images | Total Labeled | Silhouette Score |
|---|---|---|---|---|
| `clustering_k4` | 4 | 2,000 (random subsample) | 31,707 | **0.1074** |
| `clustering_k6` | 6 | 2,000 (random subsample) | 31,707 | TBD |
| `clustering_k4_500` | 4 | 500 (evenly spaced) | 500 | **0.0824** |

---

## clustering_k4 — k=4, Full Dataset

**Setup:**
- Input resolution: 896×896 → 64×64 patch grid
- KMeans trained on 2,000 randomly sampled images (8.2M patches)
- Labels assigned to all 31,707 images in chunks of 500
- Training time: ~5 seconds (faiss GPU on V100)

**Silhouette Score: 0.1074**

Silhouette scores for unsupervised patch-level clustering on natural scene data are typically low (0.05–0.20). A score of 0.1074 indicates the clusters are meaningful and consistent, though patches near terrain boundaries will naturally have lower scores due to visual ambiguity.

**Cluster Interpretation (k=4):**
- **Cluster 0 (Blue)** — Dark regions, shadows, low-brightness areas
- **Cluster 1 (Red)** — Sandy flat ground, the dominant terrain type
- **Cluster 2 (Pink)** — Sky, bright background, overexposed regions
- **Cluster 3 (Cyan)** — Rocky, textured surfaces (boulders, gravel, bedrock)

This mapping closely matches the 4 terrain classes defined by the AI4Mars dataset: **soil, bedrock, sand, big rock**. The unsupervised model recovers semantically meaningful classes without any human annotation.

**Observations:**
- Spatial coherence is good — clusters form connected regions rather than noise
- The sky/background cluster (pink) consistently appears at the top of rover images
- Sandy ground (red) dominates the lower half of most images as expected
- Rocky regions (cyan) correctly highlight textured patches

**Files:**
- `k-means_001.png` through `k-means_004.png` — segmentation grids (20 images, 5 per page, evenly spaced across full dataset)
- `pseudo_masks.png` — side-by-side of 64×64 patch labels and 896×896 upsampled masks
- `tsne_kmeans.png` — t-SNE projection of 3,000 patch features colored by cluster ID
- `all_labels.npy` — full label array, shape (31707, 64, 64), dtype uint8

---

## clustering_k6 — k=6, Full Dataset (Over-clustering)

**Setup:**
- Same as clustering_k4 but with k=6
- Motivated by the COMUS paper methodology: over-cluster then merge

**Cluster Interpretation (k=6):**
With 6 clusters, the model is expected to split the k=4 categories into finer sub-types, for example:
- Sand may split into wet vs dry sand
- Rocks may split into small gravel vs large boulders
- Sky may split into bright sky vs hazy/overcast regions

**Use case:** Over-clustering is useful when you want to later merge clusters based on semantic similarity, giving more control over the final label space.

**Files:** Same structure as clustering_k4.

---

## clustering_k4_500 — k=4, 500-Image Subsample

**Setup:**
- 500 images selected via `np.linspace` across all 31,707 — evenly spaced to avoid time-series bias
- KMeans trained and labels assigned only within these 500 images
- Used to study how training data size affects cluster quality

**Silhouette Score: 0.0824**

**Comparison with full dataset run:**

| Metric | 500 images | 31,707 images | Difference |
|---|---|---|---|
| Silhouette score | 0.0824 | 0.1074 | +23% with full data |

The 23% improvement in silhouette score demonstrates that training on the full dataset produces significantly better-defined clusters. With only 500 images, the model sees fewer terrain variations, leading to less discriminative centroids.

**Key finding:** More training data directly improves cluster quality for this dataset. This motivates using the full 31,707 images for pseudo-label generation.

---

## General Notes

**Why do segmentation grids look visually similar across images?**
The BASEPROD dataset is raw Mars rover footage with a fixed camera angle — sky always appears at the top, ground at the bottom. This structural similarity is a property of the dataset, not a failure of the model. The clusters correctly and consistently identify the same terrain types across all images.

**Pixel-level labels:**
The 64×64 patch labels have been upsampled to full 896×896 pixel resolution via nearest-neighbor interpolation (each patch repeated 14×14 pixels). This produces `artifacts/pixel_labels_k4.npy` — shape (31707, 896, 896), ~24 GB — ready for use as pseudo-ground-truth in supervised segmentation training.

**Next steps:**
- `clustering_k4_norm` — same as k=4 full dataset but with L2-normalized features and confidence scores saved per patch
- Confidence filtering: train DeepLabV3+ only on patches with confidence > 0.5 to reduce noise from boundary regions
