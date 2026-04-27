from __future__ import annotations

import copy
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

from src.scripts.additional.cached_data import CachedDINOMultiCropDataset, dino_multicrop_collate

from .common import choose_device, ensure_dir, resolve_parquet_paths, save_json, seed_everything


@dataclass
class ImprovedTrainingConfig:
    """Configuration for the improved DINO-style domain adaptation run."""

    data_root: str
    output_dir: str
    parquet_files: list[str] | None = None
    image_col: str = "color"
    limit: int | None = None
    train_fraction: float = 0.95
    seed: int = 42
    batch_size: int = 8
    num_workers: int = 4
    epochs: int = 10
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    teacher_momentum_start: float = 0.996
    teacher_momentum_end: float = 0.9995
    center_momentum: float = 0.9
    student_temp: float = 0.1
    teacher_temp_start: float = 0.04
    teacher_temp_end: float = 0.07
    teacher_temp_warmup_epochs: int = 5
    freeze_blocks: int = 9
    warmup_epochs: int = 1
    min_lr: float = 1e-6
    max_grad_norm: float = 3.0
    num_global_crops: int = 2
    num_local_crops: int = 6
    global_crop_size: int = 224
    local_crop_size: int = 98
    row_group_cache_size: int = 8
    prefetch_factor: int = 4
    head_hidden_dim: int = 2048
    head_bottleneck_dim: int = 256
    head_out_dim: int = 4096
    norm_last_layer: bool = True
    pool_mode: str = "cls_patch_mean"
    save_every: int = 1
    log_every_steps: int = 50
    use_amp: bool = True
    device: str = "auto"
    preload: bool = False
    cache_dir: str | None = None
    resume_state: str | None = None


def _split_indices(num_samples: int, train_fraction: float, seed: int) -> tuple[list[int], list[int]]:
    if num_samples <= 0:
        raise ValueError("Dataset is empty.")
    if not 0 < train_fraction <= 1:
        raise ValueError("--train-fraction must be in the range (0, 1].")
    if num_samples == 1 or train_fraction == 1:
        return list(range(num_samples)), []

    shuffled = np.random.default_rng(seed).permutation(num_samples).tolist()
    train_size = max(1, int(num_samples * train_fraction))
    if train_size >= num_samples:
        train_size = num_samples - 1
    return shuffled[:train_size], shuffled[train_size:]


def _make_loader(
    dataset,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    seed: int,
    device: str,
    prefetch_factor: int,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader_kwargs = dict(
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
        persistent_workers=(num_workers > 0),
        collate_fn=dino_multicrop_collate,
        generator=generator,
    )
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = prefetch_factor
    return DataLoader(dataset, **loader_kwargs)


def build_dataloaders(
    config: ImprovedTrainingConfig, device: str
) -> tuple[DataLoader, DataLoader | None, dict[str, Any]]:
    parquet_paths = resolve_parquet_paths(config.data_root, config.parquet_files)
    dataset = CachedDINOMultiCropDataset(
        parquet_paths=parquet_paths,
        num_global_crops=config.num_global_crops,
        num_local_crops=config.num_local_crops,
        global_size=config.global_crop_size,
        local_size=config.local_crop_size,
        image_col=config.image_col,
        limit=config.limit,
        row_group_cache_size=config.row_group_cache_size,
        preload=config.preload,
        cache_dir=config.cache_dir,
    )

    train_indices, val_indices = _split_indices(len(dataset), config.train_fraction, config.seed)
    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices) if val_indices else None

    # When data is preloaded into RAM, workers just waste memory duplicating the
    # image list via fork.  Use num_workers=0 so transforms run in the main process.
    num_workers = 0 if config.preload else config.num_workers

    train_loader = _make_loader(
        train_dataset,
        batch_size=config.batch_size,
        num_workers=num_workers,
        shuffle=True,
        seed=config.seed,
        device=device,
        prefetch_factor=config.prefetch_factor,
    )
    val_loader = None
    if val_dataset is not None:
        val_loader = _make_loader(
            val_dataset,
            batch_size=config.batch_size,
            num_workers=num_workers,
            shuffle=False,
            seed=config.seed,
            device=device,
            prefetch_factor=config.prefetch_factor,
        )

    summary = {
        "num_parquet_files": len(parquet_paths),
        "num_total_samples": len(dataset),
        "num_train_samples": len(train_dataset),
        "num_val_samples": 0 if val_dataset is None else len(val_dataset),
    }
    return train_loader, val_loader, summary


class MetricsLogger:
    """Append line-delimited JSON metrics and keep a small latest snapshot."""

    def __init__(self, output_dir: Path):
        self.metrics_file = output_dir / "metrics.jsonl"
        self.latest_file = output_dir / "latest_metrics.json"

    def log(self, payload: dict[str, Any]) -> None:
        record = dict(payload)
        with self.metrics_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        with self.latest_file.open("w", encoding="utf-8") as handle:
            json.dump(record, handle, indent=2, sort_keys=True)


class DINOHead(nn.Module):
    """Projection head similar to the one used in DINO."""

    def __init__(
        self,
        in_dim: int = 384,
        hidden_dim: int = 2048,
        bottleneck_dim: int = 256,
        out_dim: int = 4096,
        norm_last_layer: bool = True,
    ):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, bottleneck_dim),
        )
        self.last_layer = nn.utils.weight_norm(nn.Linear(bottleneck_dim, out_dim, bias=False))
        self.last_layer.weight_g.data.fill_(1.0)
        if norm_last_layer:
            self.last_layer.weight_g.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.mlp(x)
        x = F.normalize(x, dim=-1)
        return self.last_layer(x)


class ImprovedDINOModel(nn.Module):
    """Improved DINO student-teacher setup with separate heads."""

    def __init__(self, config: ImprovedTrainingConfig):
        super().__init__()
        self.config = config
        self.student_backbone = torch.hub.load(
            "facebookresearch/dinov2", "dinov2_vits14", pretrained=True
        )
        self.teacher_backbone = copy.deepcopy(self.student_backbone)

        self.student_head = DINOHead(
            in_dim=384,
            hidden_dim=config.head_hidden_dim,
            bottleneck_dim=config.head_bottleneck_dim,
            out_dim=config.head_out_dim,
            norm_last_layer=config.norm_last_layer,
        )
        self.teacher_head = DINOHead(
            in_dim=384,
            hidden_dim=config.head_hidden_dim,
            bottleneck_dim=config.head_bottleneck_dim,
            out_dim=config.head_out_dim,
            norm_last_layer=config.norm_last_layer,
        )
        self.teacher_head.load_state_dict(self.student_head.state_dict())

        self.freeze_student_backbone(config.freeze_blocks)
        self._freeze_teacher()

    def freeze_student_backbone(self, num_blocks: int) -> None:
        for name, param in self.student_backbone.named_parameters():
            if "patch_embed" in name:
                param.requires_grad = False
            for i in range(num_blocks):
                if f"blocks.{i}" in name:
                    param.requires_grad = False

    def _freeze_teacher(self) -> None:
        for param in self.teacher_backbone.parameters():
            param.requires_grad = False
        for param in self.teacher_head.parameters():
            param.requires_grad = False

    def _pool_tokens(self, fdict: dict[str, torch.Tensor]) -> torch.Tensor:
        cls_token = fdict["x_norm_clstoken"]
        patch_tokens = fdict["x_norm_patchtokens"]
        if self.config.pool_mode == "cls":
            return cls_token
        if self.config.pool_mode == "mean_patch":
            return patch_tokens.mean(dim=1)
        return cls_token + patch_tokens.mean(dim=1)

    def _encode(self, backbone: nn.Module, head: nn.Module, x: torch.Tensor) -> torch.Tensor:
        fdict = backbone.forward_features(x)
        pooled = self._pool_tokens(fdict)
        return head(pooled)

    def forward_student(self, x: torch.Tensor) -> torch.Tensor:
        return self._encode(self.student_backbone, self.student_head, x)

    def forward_teacher(self, x: torch.Tensor) -> torch.Tensor:
        return self._encode(self.teacher_backbone, self.teacher_head, x)

    def get_patch_features(self, x: torch.Tensor) -> torch.Tensor:
        fdict = self.student_backbone.forward_features(x)
        return fdict["x_norm_patchtokens"]

    @torch.no_grad()
    def update_teacher(self, momentum: float) -> None:
        for student_param, teacher_param in zip(
            self.student_backbone.parameters(), self.teacher_backbone.parameters()
        ):
            teacher_param.data.mul_(momentum).add_(student_param.data, alpha=1 - momentum)
        for student_param, teacher_param in zip(
            self.student_head.parameters(), self.teacher_head.parameters()
        ):
            teacher_param.data.mul_(momentum).add_(student_param.data, alpha=1 - momentum)


class DINOCrossViewLoss(nn.Module):
    """DINO loss with centering and cross-view matching."""

    def __init__(
        self,
        out_dim: int,
        student_temp: float = 0.1,
        center_momentum: float = 0.9,
    ):
        super().__init__()
        self.student_temp = student_temp
        self.center_momentum = center_momentum
        self.register_buffer("center", torch.zeros(1, out_dim))

    def forward(
        self,
        student_outputs: list[torch.Tensor],
        teacher_outputs: list[torch.Tensor],
        teacher_temp: float,
        update_center: bool,
    ) -> torch.Tensor:
        student_log_probs = [F.log_softmax(output / self.student_temp, dim=-1) for output in student_outputs]
        teacher_probs = [
            F.softmax((output.detach() - self.center) / teacher_temp, dim=-1)
            for output in teacher_outputs
        ]

        total_loss = 0.0
        num_terms = 0
        for teacher_idx, teacher_prob in enumerate(teacher_probs):
            for student_idx, student_log_prob in enumerate(student_log_probs):
                if student_idx == teacher_idx:
                    continue
                total_loss += (-teacher_prob * student_log_prob).sum(dim=-1).mean()
                num_terms += 1

        loss = total_loss / max(num_terms, 1)
        if update_center:
            self.update_center(torch.cat(teacher_outputs, dim=0))
        return loss

    @torch.no_grad()
    def update_center(self, teacher_output: torch.Tensor) -> None:
        batch_center = teacher_output.mean(dim=0, keepdim=True)
        self.center.mul_(self.center_momentum).add_(batch_center, alpha=1 - self.center_momentum)


import math


def _cosine_schedule(base_value: float, final_value: float, step: int, total_steps: int) -> float:
    """Cosine schedule from base_value to final_value over total_steps."""
    if total_steps <= 1:
        return final_value
    progress = min(step / (total_steps - 1), 1.0)
    return final_value + 0.5 * (base_value - final_value) * (1 + math.cos(math.pi * progress))


def _teacher_momentum_schedule(config: ImprovedTrainingConfig, global_step: int, total_steps: int) -> float:
    """Cosine schedule for teacher momentum: starts low (faster updates), ramps to high."""
    return _cosine_schedule(config.teacher_momentum_start, config.teacher_momentum_end, global_step, total_steps)


def _teacher_temperature(config: ImprovedTrainingConfig, epoch_index: int) -> float:
    if config.teacher_temp_warmup_epochs <= 0:
        return config.teacher_temp_end
    if epoch_index >= config.teacher_temp_warmup_epochs:
        return config.teacher_temp_end

    warmup_progress = epoch_index / max(config.teacher_temp_warmup_epochs - 1, 1)
    return config.teacher_temp_start + warmup_progress * (
        config.teacher_temp_end - config.teacher_temp_start
    )


def _move_crops(batch: dict[str, list[torch.Tensor]], device: str) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    non_blocking = device == "cuda"
    global_crops = [crop.to(device, non_blocking=non_blocking) for crop in batch["global_crops"]]
    local_crops = [crop.to(device, non_blocking=non_blocking) for crop in batch["local_crops"]]
    return global_crops, local_crops


def _compute_batch_loss(
    model: ImprovedDINOModel,
    loss_fn: DINOCrossViewLoss,
    batch: dict[str, list[torch.Tensor]],
    device: str,
    teacher_temp: float,
    update_center: bool,
    use_amp: bool,
) -> torch.Tensor:
    global_crops, local_crops = _move_crops(batch, device)

    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
        with torch.no_grad():
            teacher_outputs = [model.forward_teacher(crop) for crop in global_crops]

        student_outputs = [model.forward_student(crop) for crop in global_crops + local_crops]
    teacher_outputs = [output.float() for output in teacher_outputs]
    student_outputs = [output.float() for output in student_outputs]
    return loss_fn(
        student_outputs=student_outputs,
        teacher_outputs=teacher_outputs,
        teacher_temp=teacher_temp,
        update_center=update_center,
    )


def _run_epoch(
    model: ImprovedDINOModel,
    loss_fn: DINOCrossViewLoss,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.cuda.amp.GradScaler,
    device: str,
    config: ImprovedTrainingConfig,
    teacher_temp: float,
    desc: str,
    epoch_index: int,
    num_epochs: int,
    phase: str,
    log_every_steps: int,
    metrics_logger: MetricsLogger,
    use_amp: bool,
    lr_scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    global_step_offset: int = 0,
    total_training_steps: int = 1,
) -> tuple[float, int]:
    is_training = optimizer is not None
    if is_training:
        model.train()
        model.teacher_backbone.eval()
        model.teacher_head.eval()
    else:
        model.eval()

    running_loss = 0.0
    num_steps = 0
    epoch_start = time.time()
    context = torch.enable_grad() if is_training else torch.no_grad()
    progress_bar = tqdm(dataloader, desc=desc, leave=False)

    with context:
        for batch in progress_bar:
            global_step = global_step_offset + num_steps

            loss = _compute_batch_loss(
                model=model,
                loss_fn=loss_fn,
                batch=batch,
                device=device,
                teacher_temp=teacher_temp,
                update_center=is_training,
                use_amp=use_amp,
            )

            if is_training:
                optimizer.zero_grad(set_to_none=True)
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad],
                        max_norm=config.max_grad_norm,
                    )
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad],
                        max_norm=config.max_grad_norm,
                    )
                    optimizer.step()

                if lr_scheduler is not None:
                    lr_scheduler.step()

                teacher_mom = _teacher_momentum_schedule(config, global_step, total_training_steps)
                model.update_teacher(teacher_mom)

            running_loss += loss.item()
            num_steps += 1
            average_loss = running_loss / num_steps
            progress_bar.set_postfix(loss=f"{average_loss:.4f}")

            should_log = (
                num_steps == 1
                or num_steps % log_every_steps == 0
                or num_steps == len(dataloader)
            )
            if should_log:
                elapsed = time.time() - epoch_start
                steps_remaining = max(len(dataloader) - num_steps, 0)
                eta_seconds = (elapsed / max(num_steps, 1)) * steps_remaining
                current_lr = optimizer.param_groups[0]["lr"] if optimizer else 0.0
                current_teacher_mom = _teacher_momentum_schedule(
                    config, global_step, total_training_steps
                ) if is_training else config.teacher_momentum_end
                payload = {
                    "phase": phase,
                    "epoch": epoch_index,
                    "num_epochs": num_epochs,
                    "step": num_steps,
                    "steps_in_epoch": len(dataloader),
                    "loss": float(loss.item()),
                    "average_loss": float(average_loss),
                    "elapsed_seconds": round(elapsed, 2),
                    "eta_seconds": round(eta_seconds, 2),
                    "teacher_temp": float(teacher_temp),
                    "learning_rate": float(current_lr),
                    "teacher_momentum": float(current_teacher_mom),
                }
                metrics_logger.log(payload)
                print(
                    f"[{phase}] epoch {epoch_index}/{num_epochs} "
                    f"step {num_steps}/{len(dataloader)} "
                    f"loss={loss.item():.6f} avg_loss={average_loss:.6f} "
                    f"lr={current_lr:.2e} teacher_mom={current_teacher_mom:.6f} "
                    f"teacher_temp={teacher_temp:.4f} eta_sec={eta_seconds:.1f}",
                    flush=True,
                )

    return running_loss / max(num_steps, 1), num_steps


def _save_training_state(
    model: ImprovedDINOModel,
    loss_fn: DINOCrossViewLoss,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    history: dict[str, Any],
    config: ImprovedTrainingConfig,
    target_file: Path,
) -> None:
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "loss_state_dict": loss_fn.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "history": history,
            "config": asdict(config),
        },
        target_file,
    )


def _load_resume_state(
    model: ImprovedDINOModel,
    loss_fn: DINOCrossViewLoss,
    optimizer: torch.optim.Optimizer,
    resume_state: str | None,
    device: str,
) -> tuple[int, dict[str, Any]]:
    if not resume_state:
        return 0, {"train_loss": [], "val_loss": [], "best_epoch": None, "best_metric": None}

    state = torch.load(resume_state, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    loss_fn.load_state_dict(state["loss_state_dict"])
    optimizer.load_state_dict(state["optimizer_state_dict"])
    history = state.get(
        "history",
        {"train_loss": [], "val_loss": [], "best_epoch": None, "best_metric": None},
    )
    return int(state["epoch"]) + 1, history


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def run_training(config: ImprovedTrainingConfig) -> dict[str, Any]:
    """Run the improved DINO-style domain adaptation training loop."""
    seed_everything(config.seed)
    device = choose_device(config.device)
    if device == "cuda":
        torch.backends.cudnn.benchmark = True

    output_dir = ensure_dir(config.output_dir)
    checkpoints_dir = ensure_dir(output_dir / "checkpoints")
    weights_dir = ensure_dir(output_dir / "weights")
    metrics_logger = MetricsLogger(output_dir)

    train_loader, val_loader, data_summary = build_dataloaders(config, device)

    model = ImprovedDINOModel(config).to(device)
    loss_fn = DINOCrossViewLoss(
        out_dim=config.head_out_dim,
        student_temp=config.student_temp,
        center_momentum=config.center_momentum,
    ).to(device)
    trainable_params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda" and config.use_amp))

    # Build LR scheduler: linear warmup + cosine decay
    steps_per_epoch = len(train_loader)
    total_training_steps = steps_per_epoch * config.epochs
    warmup_steps = steps_per_epoch * config.warmup_epochs

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return current_step / max(warmup_steps, 1)
        progress = (current_step - warmup_steps) / max(total_training_steps - warmup_steps, 1)
        cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
        min_factor = config.min_lr / config.learning_rate
        return min_factor + (1.0 - min_factor) * cosine_decay

    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    start_epoch, history = _load_resume_state(
        model=model,
        loss_fn=loss_fn,
        optimizer=optimizer,
        resume_state=config.resume_state,
        device=device,
    )
    best_metric = history.get("best_metric")


    # Fast-forward LR scheduler if resuming
    if start_epoch > 0:
        for _ in range(start_epoch * steps_per_epoch):
            lr_scheduler.step()

    save_json(
        {
            "config": asdict(config),
            "device": device,
            "trainable_parameters": count_trainable_parameters(model),
            "data_summary": data_summary,
        },
        output_dir / "run_config.json",
    )

    print(f"Training on device: {device}")
    print(f"Trainable parameters: {count_trainable_parameters(model):,}")
    print(
        "Samples - train: "
        f"{data_summary['num_train_samples']:,}, val: {data_summary['num_val_samples']:,}"
    )
    print(
        f"LR schedule: warmup {warmup_steps} steps, "
        f"cosine decay over {total_training_steps} total steps, "
        f"grad clip max_norm={config.max_grad_norm}"
    )

    global_step = start_epoch * steps_per_epoch
    for epoch in range(start_epoch, config.epochs):
        teacher_temp = _teacher_temperature(config, epoch)
        train_loss, epoch_steps = _run_epoch(
            model=model,
            loss_fn=loss_fn,
            dataloader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            config=config,
            teacher_temp=teacher_temp,
            desc=f"Epoch {epoch + 1}/{config.epochs} train",
            epoch_index=epoch + 1,
            num_epochs=config.epochs,
            phase="train",
            log_every_steps=config.log_every_steps,
            metrics_logger=metrics_logger,
            use_amp=scaler.is_enabled(),
            lr_scheduler=lr_scheduler,
            global_step_offset=global_step,
            total_training_steps=total_training_steps,
        )
        global_step += epoch_steps
        val_loss = None
        if val_loader is not None:
            val_loss, _ = _run_epoch(
                model=model,
                loss_fn=loss_fn,
                dataloader=val_loader,
                optimizer=None,
                scaler=scaler,
                device=device,
                config=config,
                teacher_temp=teacher_temp,
                desc=f"Epoch {epoch + 1}/{config.epochs} val",
                epoch_index=epoch + 1,
                num_epochs=config.epochs,
                phase="val",
                log_every_steps=config.log_every_steps,
                metrics_logger=metrics_logger,
                use_amp=scaler.is_enabled(),
            )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        metric = train_loss if val_loss is None else val_loss
        if best_metric is None or metric < best_metric:
            best_metric = metric
            history["best_metric"] = metric
            history["best_epoch"] = epoch + 1
            torch.save(model.state_dict(), weights_dir / "best_model_state.pt")

        print(
            f"Epoch {epoch + 1}/{config.epochs} "
            f"train_loss={train_loss:.6f} "
            + ("" if val_loss is None else f"val_loss={val_loss:.6f} ")
            + f"teacher_temp={teacher_temp:.4f} best_metric={best_metric:.6f}"
        )

        latest_state = checkpoints_dir / "latest_training_state.pt"
        _save_training_state(model, loss_fn, optimizer, epoch, history, config, latest_state)

        if (epoch + 1) % config.save_every == 0:
            epoch_state = checkpoints_dir / f"epoch_{epoch + 1:03d}_training_state.pt"
            _save_training_state(model, loss_fn, optimizer, epoch, history, config, epoch_state)

        save_json(history, output_dir / "history.json")

    final_weights = weights_dir / "final_model_state.pt"
    torch.save(model.state_dict(), final_weights)

    summary = {
        "device": device,
        "history_path": str((output_dir / "history.json").resolve()),
        "best_weights_path": str((weights_dir / "best_model_state.pt").resolve()),
        "final_weights_path": str(final_weights.resolve()),
        "trainable_parameters": count_trainable_parameters(model),
        "data_summary": data_summary,
        "history": history,
    }
    save_json(summary, output_dir / "training_summary.json")
    return summary
