from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.scripts.additional.improved_training import ImprovedTrainingConfig, run_training


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Improved DINO-style self-supervised adaptation on BASEPROD."
    )
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(PROJECT_ROOT / "artifacts" / "self_supervised" / "improved_dino_v1"),
    )
    parser.add_argument("--parquet-files", nargs="*")
    parser.add_argument("--image-col", type=str, default="color")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--train-fraction", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--teacher-momentum-start", type=float, default=0.996)
    parser.add_argument("--teacher-momentum-end", type=float, default=0.9995)
    parser.add_argument("--center-momentum", type=float, default=0.9)
    parser.add_argument("--student-temp", type=float, default=0.1)
    parser.add_argument("--teacher-temp-start", type=float, default=0.04)
    parser.add_argument("--teacher-temp-end", type=float, default=0.07)
    parser.add_argument("--teacher-temp-warmup-epochs", type=int, default=5)
    parser.add_argument("--freeze-blocks", type=int, default=9)
    parser.add_argument("--num-global-crops", type=int, default=2)
    parser.add_argument("--num-local-crops", type=int, default=6)
    parser.add_argument("--global-crop-size", type=int, default=224)
    parser.add_argument("--local-crop-size", type=int, default=98)
    parser.add_argument("--row-group-cache-size", type=int, default=8)
    parser.add_argument("--prefetch-factor", type=int, default=4)
    parser.add_argument("--head-hidden-dim", type=int, default=2048)
    parser.add_argument("--head-bottleneck-dim", type=int, default=256)
    parser.add_argument("--head-out-dim", type=int, default=4096)
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--log-every-steps", type=int, default=50)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--max-grad-norm", type=float, default=3.0)
    parser.add_argument(
        "--preload",
        action="store_true",
        help="Pre-decode all images into RAM at startup (fastest single-process access, high host RAM use).",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Directory for the encoded image cache. Works with or without --preload and avoids repeated parquet reads.",
    )
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument(
        "--pool-mode",
        type=str,
        default="cls_patch_mean",
        choices=["cls", "mean_patch", "cls_patch_mean"],
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
    )
    parser.add_argument("--resume-state", type=str)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = ImprovedTrainingConfig(
        data_root=args.data_root,
        output_dir=args.output_dir,
        parquet_files=args.parquet_files,
        image_col=args.image_col,
        limit=args.limit,
        train_fraction=args.train_fraction,
        seed=args.seed,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        teacher_momentum_start=args.teacher_momentum_start,
        teacher_momentum_end=args.teacher_momentum_end,
        center_momentum=args.center_momentum,
        student_temp=args.student_temp,
        teacher_temp_start=args.teacher_temp_start,
        teacher_temp_end=args.teacher_temp_end,
        teacher_temp_warmup_epochs=args.teacher_temp_warmup_epochs,
        freeze_blocks=args.freeze_blocks,
        num_global_crops=args.num_global_crops,
        num_local_crops=args.num_local_crops,
        global_crop_size=args.global_crop_size,
        local_crop_size=args.local_crop_size,
        row_group_cache_size=args.row_group_cache_size,
        prefetch_factor=args.prefetch_factor,
        head_hidden_dim=args.head_hidden_dim,
        head_bottleneck_dim=args.head_bottleneck_dim,
        head_out_dim=args.head_out_dim,
        save_every=args.save_every,
        log_every_steps=args.log_every_steps,
        warmup_epochs=args.warmup_epochs,
        min_lr=args.min_lr,
        max_grad_norm=args.max_grad_norm,
        preload=args.preload,
        cache_dir=args.cache_dir,
        use_amp=not args.no_amp,
        pool_mode=args.pool_mode,
        device=args.device,
        resume_state=args.resume_state,
    )
    summary = run_training(config)
    print(f"Best weights: {summary['best_weights_path']}")
    print(f"Final weights: {summary['final_weights_path']}")


if __name__ == "__main__":
    main()
