# Midterm Checkpoint Requirements

**Weight: 10% of final grade**
**Current objective — this is what we're working toward right now.**

---

## What Must Be Done by Midterm

At least ONE machine learning model must be **implemented and evaluated** with results presented using visualizations and quantitative metrics.

---

## Required Sections (added to the existing proposal report)

### 1. Introduction/Background
- Same as proposal (already done)

### 2. Problem Definition
- Same as proposal (already done)

### 3. Methods — MUST HAVE IMPLEMENTED CODE
- At least 1 data preprocessing method **implemented** (not just planned)
- At least 1 ML algorithm/model **implemented** (not just planned)
- **CS 7641 requirement**: Both unsupervised AND supervised learning methods implemented
- Explain why chosen model(s) and method(s) were selected

### 4. Results and Discussion — MUST HAVE ACTUAL RESULTS
- **Visualizations** (t-SNE plots, clustering results, sample predictions, etc.)
- **Quantitative metrics** (Silhouette Score, ARI, mIoU, pixel accuracy, etc.)
- **Analysis of 1+ algorithm/model** — what does the data tell you? Why did it perform well/poorly?
- **Next steps** — what remains to be done for the final report

### 5. References
- Same as proposal, update if new references added (e.g., COMUS paper)

### Additional Requirements
- **Gantt Chart**: Updated with actual progress and remaining timeline
- **Contribution Table**: Each member's midterm contributions listed
- **GitHub Repository**: Must contain all relevant code, directories, files
- **README.md**: Must explain all directories and files in the format:
  ```
  /dir/ : Description of the directory
  /dir/file.txt : Description of the file
  ```

---

## Report Format
- Hosted on GT GitHub Pages (same site as proposal, updated)
- No word limit for midterm
- Reuse proposal content, add updates and results

---

## What This Means for Our Pipeline

To satisfy the midterm, we need AT MINIMUM:

### Unsupervised Learning (required for 7641)
- [x] Data preprocessing implemented (resize, normalize, augment)
- [ ] DINO feature extraction running on BASEPROD images
- [ ] Spectral clustering on extracted features (with K-Means comparison)
- [ ] t-SNE / PCA visualizations of clusters
- [ ] Silhouette scores, cluster quality metrics
- [ ] Pseudo-label generation from clusters

### Supervised Learning (required for 7641)
- [ ] At least one segmentation model (DeepLabV3+ or U-Net) trained on pseudo-labels
- [ ] Evaluation on Earth validation set (mIoU, per-class IoU, pixel accuracy)
- [ ] Sample prediction visualizations (input → ground truth → prediction)

### Analysis
- [ ] Discussion of what worked, what didn't, domain gap observations
- [ ] Clear next steps for final report (self-training iterations, domain adaptation, Mars evaluation)

---

## Priority Order for Implementation

Since we need working code + results, prioritize in this order:

1. **Data loading & preprocessing** — get images loading and normalized
2. **DINO feature extraction** — extract features from Earth images
3. **Clustering + visualization** — spectral clustering, t-SNE plots, Silhouette scores (this alone satisfies the unsupervised requirement with visualizations)
4. **Pseudo-label generation** — create segmentation masks from clusters
5. **Train one segmentation model** — DeepLabV3+ on pseudo-labels, evaluate on Earth val set (this satisfies the supervised requirement)
6. **Write up results** — update the GT GitHub Pages report with actual numbers and plots
