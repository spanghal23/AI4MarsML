# Classifier Head (MLP) Training Summary

## Architecture
- Backbone: DINOv2 ViT-S/14 (frozen)
- Head: Linear(384, 64) -> ReLU -> Dropout(0.3) -> Linear(64, 4)
- Optimizer: AdamW (lr=1e-4, weight_decay=1e-4)
- Batch size: 32
- Dataset: 31,707 BASEPROD images
- Labels: KMeans k=4 pseudo-labels (64x64 -> 16x16 patches)

## Per-Epoch Loss

| Epoch | Loss   | Delta  |
|-------|--------|--------|
| 1     | 1.0190 | —      |
| 2     | 0.8246 | -0.194 |
| 3     | 0.7276 | -0.097 |
| 4     | 0.6621 | -0.066 |
| 5     | 0.6145 | -0.048 |
| 6     | 0.5862 | -0.028 |
| 7     | 0.5630 | -0.023 |
| 8     | 0.5520 | -0.011 |
| 9     | 0.5420 | -0.010 |
| 10    | 0.5342 | -0.008 |

**Best loss: 0.5342 (epoch 10)**

Note: Job was killed during epoch 11 due to 12-hour wall time limit. Loss was still decreasing but converging.

## Comparison with Linear Head Baseline

| Model        | Epochs | Final Loss | Notes                    |
|--------------|--------|------------|--------------------------|
| Linear head  | 5      | 0.841      | nn.Linear(384, 4)        |
| MLP head     | 10     | 0.534      | 384->64->ReLU->Drop->4   |

MLP head achieved **36.5% lower loss** than the linear baseline, confirming the nonlinear head adds meaningful capacity.
