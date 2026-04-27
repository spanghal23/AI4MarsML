from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.scripts.additional.Encoder import Encoder
from src.scripts.data_preprocess import BaseProdDataset
from src.scripts.additional.common import (
    build_extract_transform,
    choose_device,
    ensure_dir,
    resolve_parquet_paths,
    save_json,
    seed_everything,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare frozen pretrained DINO features against an adapted checkpoint."
    )
    parser.add_argument(
        "--run-dir",
        type=str,
        required=True,
        help="Training run directory containing run_config.json and checkpoints.",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=str,
        help="Optional checkpoint override. Defaults to run-dir/checkpoints/epoch_001_training_state.pt.",
    )
    parser.add_argument(
        "--output-file",
        type=str,
        help="Optional output JSON file. Defaults to run-dir/evaluation/frozen_vs_adapted.json.",
    )
    parser.add_argument("--device", type=str, default="cuda", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--max-val-images",
        type=int,
        default=256,
        help="Cap the number of validation images used for a quick comparison.",
    )
    parser.add_argument(
        "--patch-sample-size",
        type=int,
        default=20000,
        help="Number of patch tokens to sample for clustering metrics.",
    )
    parser.add_argument("--cluster-k", type=int, default=4)
    parser.add_argument("--silhouette-sample-size", type=int, default=5000)
    return parser


def _split_indices(num_samples: int, train_fraction: float, seed: int) -> tuple[list[int], list[int]]:
    if num_samples <= 0:
        raise ValueError("Dataset is empty.")
    if num_samples == 1 or train_fraction == 1:
        return list(range(num_samples)), []

    shuffled = np.random.default_rng(seed).permutation(num_samples).tolist()
    train_size = max(1, int(num_samples * train_fraction))
    if train_size >= num_samples:
        train_size = num_samples - 1
    return shuffled[:train_size], shuffled[train_size:]


def load_training_config(run_dir: Path) -> dict[str, Any]:
    config_path = run_dir / "run_config.json"
    return json.loads(config_path.read_text(encoding="utf-8"))


def resolve_output_file(run_dir: Path, requested: str | None) -> Path:
    if requested:
        target = Path(requested).expanduser().resolve()
    else:
        target = ensure_dir(run_dir / "evaluation") / "frozen_vs_adapted.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def select_val_subset(
    data_root: str,
    parquet_files: list[str] | None,
    image_col: str,
    limit: int | None,
    seed: int,
    train_fraction: float,
    max_val_images: int,
) -> tuple[Subset, list[int]]:
    dataset = BaseProdDataset(
        parquet_paths=resolve_parquet_paths(data_root, parquet_files),
        transform=build_extract_transform(224),
        image_col=image_col,
        limit=limit,
    )
    _train_indices, val_indices = _split_indices(len(dataset), train_fraction, seed)
    if max_val_images is not None and len(val_indices) > max_val_images:
        rng = np.random.default_rng(seed)
        chosen = rng.choice(val_indices, size=max_val_images, replace=False).tolist()
        val_indices = sorted(chosen)
    return Subset(dataset, val_indices), val_indices


def load_encoder(device: str, checkpoint_path: str | Path | None) -> Encoder:
    encoder = Encoder().to(device)
    if checkpoint_path is not None:
        state = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        encoder.load_state_dict(state)
    encoder.eval()
    return encoder


def collect_features(
    encoder: Encoder,
    dataloader: DataLoader,
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    patch_batches = []
    image_batches = []
    with torch.no_grad():
        for images, _labels in tqdm(dataloader, desc="Extracting eval features", leave=False):
            images = images.to(device, non_blocking=(device == "cuda"))
            image_features = encoder.forward(images, use_teacher=False).detach().cpu().numpy()
            patch_features = encoder.get_patch_features(images).detach().cpu().numpy()
            image_batches.append(image_features.astype(np.float32))
            patch_batches.append(patch_features.astype(np.float32))
    image_matrix = np.concatenate(image_batches, axis=0)
    patch_matrix = np.concatenate(patch_batches, axis=0)
    return image_matrix, patch_matrix


def sample_patch_matrix(patch_matrix: np.ndarray, patch_sample_size: int, seed: int) -> np.ndarray:
    flat = patch_matrix.reshape(-1, patch_matrix.shape[-1])
    if len(flat) <= patch_sample_size:
        return flat
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(flat), size=patch_sample_size, replace=False)
    return flat[idx]


def compute_metrics(
    name: str,
    image_matrix: np.ndarray,
    patch_matrix: np.ndarray,
    cluster_k: int,
    silhouette_sample_size: int,
    seed: int,
) -> dict[str, Any]:
    kmeans = KMeans(n_clusters=cluster_k, random_state=seed, n_init=10)
    labels = kmeans.fit_predict(patch_matrix)
    sil = silhouette_score(
        patch_matrix,
        labels,
        sample_size=min(silhouette_sample_size, len(patch_matrix)),
        random_state=seed,
    )
    db = davies_bouldin_score(patch_matrix, labels)

    return {
        "name": name,
        "num_images": int(len(image_matrix)),
        "num_patch_samples": int(len(patch_matrix)),
        "silhouette": float(sil),
        "davies_bouldin": float(db),
    }


def main() -> None:
    args = build_parser().parse_args()
    run_dir = Path(args.run_dir).expanduser().resolve()
    run_info = load_training_config(run_dir)
    config = run_info["config"]

    checkpoint_path = (
        Path(args.checkpoint_path).expanduser().resolve()
        if args.checkpoint_path
        else run_dir / "checkpoints" / "epoch_001_training_state.pt"
    )
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    device = choose_device(args.device)
    seed_everything(int(config["seed"]))

    val_subset, val_indices = select_val_subset(
        data_root=config["data_root"],
        parquet_files=config["parquet_files"],
        image_col=config["image_col"],
        limit=config["limit"],
        seed=int(config["seed"]),
        train_fraction=float(config["train_fraction"]),
        max_val_images=args.max_val_images,
    )
    dataloader = DataLoader(
        val_subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )

    print(f"Evaluating on {len(val_indices)} validation images using device={device}")

    frozen_encoder = load_encoder(device, checkpoint_path=None)
    frozen_image_matrix, frozen_patch_matrix = collect_features(frozen_encoder, dataloader, device)
    del frozen_encoder
    if device == "cuda":
        torch.cuda.empty_cache()

    adapted_encoder = load_encoder(device, checkpoint_path=checkpoint_path)
    adapted_image_matrix, adapted_patch_matrix = collect_features(adapted_encoder, dataloader, device)
    del adapted_encoder
    if device == "cuda":
        torch.cuda.empty_cache()

    frozen_patch_sample = sample_patch_matrix(frozen_patch_matrix, args.patch_sample_size, int(config["seed"]))
    adapted_patch_sample = sample_patch_matrix(adapted_patch_matrix, args.patch_sample_size, int(config["seed"]))

    frozen_metrics = compute_metrics(
        "frozen_pretrained",
        frozen_image_matrix,
        frozen_patch_sample,
        cluster_k=args.cluster_k,
        silhouette_sample_size=args.silhouette_sample_size,
        seed=int(config["seed"]),
    )
    adapted_metrics = compute_metrics(
        "adapted_epoch1",
        adapted_image_matrix,
        adapted_patch_sample,
        cluster_k=args.cluster_k,
        silhouette_sample_size=args.silhouette_sample_size,
        seed=int(config["seed"]),
    )

    comparison = {
        "run_dir": str(run_dir),
        "checkpoint_path": str(checkpoint_path),
        "device": device,
        "val_subset_size": len(val_indices),
        "metrics": {
            "frozen_pretrained": frozen_metrics,
            "adapted_epoch1": adapted_metrics,
        },
        "delta_adapted_minus_frozen": {
            key: adapted_metrics[key] - frozen_metrics[key]
            for key in ("silhouette", "davies_bouldin")
        },
    }

    output_file = resolve_output_file(run_dir, args.output_file)
    save_json(comparison, output_file)

    print(json.dumps(comparison, indent=2, sort_keys=True))
    print(f"Saved comparison to {output_file}")


if __name__ == "__main__":
    main()
