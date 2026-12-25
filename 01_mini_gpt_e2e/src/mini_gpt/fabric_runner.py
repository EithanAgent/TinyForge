"""Ready-to-use Lightning Fabric training wrapper for Stage 01 (MiniGPT).

Handles device placement, mixed precision (bf16-mixed), gradient accumulation sync,
DDP/FSDP strategy switching, TensorBoard / W&B logging, interval checkpointing, and resume.
"""

from __future__ import annotations

import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import yaml

from .config import GPTConfig
from .optim import configure_optimizers, get_cosine_lr


@dataclass
class FabricTrainConfig:
    accelerator: str = "auto"
    devices: int | str = 1
    strategy: str = "auto"
    precision: str = "32-true"
    seed: int = 42
    batch_size: int = 16
    grad_accum_steps: int = 1
    max_steps: int = 500
    log_interval: int = 20
    eval_interval: int = 50
    save_interval: int = 0
    resume_from: str | None = None
    data_dir: str | None = None
    lr: float = 1e-3
    min_lr: float = 1e-4
    warmup_steps: int = 50
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    compile: bool = False
    checkpoint_dir: str = "checkpoints/mini_gpt"
    # Logging options
    tensorboard: bool = False
    wandb: bool = False
    log_dir: str = "logs"
    project: str = "tinyforge-mini-gpt"
    run_name: str | None = None


def _build_loggers(train_config: FabricTrainConfig) -> list[Any]:
    """Build optional TensorBoard and/or W&B loggers for Lightning Fabric."""
    loggers: list[Any] = []
    if train_config.tensorboard:
        try:
            from lightning.fabric.loggers import TensorBoardLogger
        except ImportError as exc:
            raise ImportError(
                "TensorBoard logging is enabled but `tensorboard` is not installed. "
                "Run `uv sync --extra logging` (or disable `logging.tensorboard`)."
            ) from exc
        loggers.append(
            TensorBoardLogger(
                root_dir=train_config.log_dir,
                name=train_config.run_name or train_config.project,
            )
        )

    if train_config.wandb:
        try:
            from wandb.integration.lightning.fabric import WandbLogger
        except ImportError:
            try:
                from lightning.pytorch.loggers import WandbLogger
            except ImportError as exc:
                raise ImportError(
                    "W&B logging is enabled but `wandb` is not installed. "
                    "Run `uv sync --extra logging` (or disable `logging.wandb`)."
                ) from exc
        loggers.append(
            WandbLogger(
                project=train_config.project,
                name=train_config.run_name,
                save_dir=train_config.log_dir,
            )
        )
    return loggers


class MiniGPTFabricRunner:
    """Thin, transparent Lightning Fabric wrapper around your MiniGPT core."""

    def __init__(self, model_config: GPTConfig, train_config: FabricTrainConfig) -> None:
        try:
            from lightning.fabric import Fabric
        except ImportError as exc:
            raise ImportError(
                "Lightning Fabric is required for MiniGPTFabricRunner. "
                "Install it with `uv sync --extra cpu` or `uv sync --extra cu124`."
            ) from exc

        self.model_config = model_config
        self.train_config = train_config
        loggers = _build_loggers(train_config)
        self.fabric = Fabric(
            accelerator=train_config.accelerator,
            devices=train_config.devices,
            strategy=train_config.strategy,
            precision=train_config.precision,
            loggers=loggers or None,
        )
        self.fabric.launch()
        self.fabric.seed_everything(train_config.seed + self.fabric.global_rank)

    @classmethod
    def from_yaml(cls, yaml_path: str | Path) -> MiniGPTFabricRunner:
        with Path(yaml_path).open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        model_cfg = GPTConfig(**raw.get("model", {}))
        fabric_raw = raw.get("fabric", {})
        train_raw = raw.get("train", {})
        log_raw = raw.get("logging", {})
        train_cfg = FabricTrainConfig(
            accelerator=fabric_raw.get("accelerator", "auto"),
            devices=fabric_raw.get("devices", 1),
            strategy=fabric_raw.get("strategy", "auto"),
            precision=str(fabric_raw.get("precision", "32-true")),
            seed=int(fabric_raw.get("seed", 42)),
            batch_size=int(train_raw.get("batch_size", 16)),
            grad_accum_steps=int(train_raw.get("grad_accum_steps", 1)),
            max_steps=int(train_raw.get("max_steps", 500)),
            log_interval=int(train_raw.get("log_interval", 20)),
            eval_interval=int(train_raw.get("eval_interval", 50)),
            save_interval=int(train_raw.get("save_interval", 0)),
            resume_from=train_raw.get("resume_from"),
            data_dir=train_raw.get("data_dir"),
            lr=float(train_raw.get("lr", 1e-3)),
            min_lr=float(train_raw.get("min_lr", 1e-4)),
            warmup_steps=int(train_raw.get("warmup_steps", 50)),
            weight_decay=float(train_raw.get("weight_decay", 0.1)),
            grad_clip=float(train_raw.get("grad_clip", 1.0)),
            compile=bool(train_raw.get("compile", False)),
            checkpoint_dir=str(train_raw.get("checkpoint_dir", "checkpoints/mini_gpt")),
            tensorboard=bool(log_raw.get("tensorboard", False)),
            wandb=bool(log_raw.get("wandb", False)),
            log_dir=str(log_raw.get("log_dir", "logs")),
            project=str(log_raw.get("project", "tinyforge-mini-gpt")),
            run_name=log_raw.get("run_name"),
        )
        return cls(model_cfg, train_cfg)

    def setup_model(self, model: nn.Module) -> tuple[Any, Any]:
        """Move model to target device (enabling fused CUDA AdamW) and wrap with Fabric."""
        if self.train_config.strategy != "fsdp":
            model = model.to(self.fabric.device)
        if self.train_config.compile and hasattr(torch, "compile"):
            model = torch.compile(model)
        # Fabric's 16-mixed GradScaler + clip_gradients does not support fused AdamW unscaling
        allow_fused = self.train_config.precision != "16-mixed"
        optimizer = configure_optimizers(
            model,
            weight_decay=self.train_config.weight_decay,
            learning_rate=self.train_config.lr,
            allow_fused=allow_fused,
        )
        return self.fabric.setup(model, optimizer)

    def fit(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        train_batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
        val_batches: Iterable[tuple[torch.Tensor, torch.Tensor]] | None = None,
        start_step: int = 0,
    ) -> dict[str, float]:
        """Run transparent pretraining loop with logging, interval checkpoints & resume."""
        cfg = self.train_config
        model.train()
        batch_iter = iter(train_batches)
        last_metrics: dict[str, float] = {}

        if start_step >= cfg.max_steps:
            self.fabric.print(
                f"[resume] start_step ({start_step}) >= max_steps ({cfg.max_steps}); "
                "nothing to train."
            )
            return last_metrics

        t_log = time.perf_counter()
        log_steps = 0
        log_tokens = 0
        device = self.fabric.device
        tokens_per_step = (
            cfg.batch_size * cfg.grad_accum_steps * self.model_config.block_size
            * self.fabric.world_size
        )

        for step in range(start_step, cfg.max_steps):
            lr = get_cosine_lr(
                step=step,
                max_lr=cfg.lr,
                min_lr=cfg.min_lr,
                warmup_steps=cfg.warmup_steps,
                max_steps=cfg.max_steps,
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            accum_loss: torch.Tensor | None = None

            for micro_step in range(cfg.grad_accum_steps):
                try:
                    x, y = next(batch_iter)
                except StopIteration:
                    batch_iter = iter(train_batches)
                    x, y = next(batch_iter)
                if device.type == "cuda":
                    x = x.to(device, non_blocking=True)
                    y = y.to(device, non_blocking=True)
                else:
                    x, y = self.fabric.to_device((x, y))

                is_accumulating = micro_step < cfg.grad_accum_steps - 1
                with self.fabric.no_backward_sync(model, enabled=is_accumulating):
                    _, loss = model(x, targets=y)
                    scaled_loss = loss / cfg.grad_accum_steps
                    self.fabric.backward(scaled_loss)
                    if accum_loss is None:
                        accum_loss = scaled_loss.detach()
                    else:
                        accum_loss = accum_loss + scaled_loss.detach()

            grad_norm = self.fabric.clip_gradients(model, optimizer, max_norm=cfg.grad_clip)
            optimizer.step()

            log_steps += 1
            log_tokens += tokens_per_step

            is_log_step = (cfg.log_interval > 0 and step % cfg.log_interval == 0) or (
                step == cfg.max_steps - 1
            )
            is_eval_step = (cfg.eval_interval > 0 and step % cfg.eval_interval == 0) or (
                step == cfg.max_steps - 1
            )
            if is_log_step or is_eval_step:
                # Sync GPU via .item() BEFORE reading perf_counter for accurate tok/s timing
                loss_val = float(accum_loss.item()) if accum_loss is not None else 0.0
                dt = max(time.perf_counter() - t_log, 1e-6)
                tok_per_sec = log_tokens / dt
                ms_per_step = (dt / log_steps) * 1000.0
                eta_sec = (cfg.max_steps - step - 1) * (dt / log_steps)
                eta_h, eta_rem = divmod(int(eta_sec), 3600)
                eta_m = eta_rem // 60

                last_metrics = {
                    "train/loss": loss_val,
                    "train/lr": lr,
                    "train/grad_norm": float(grad_norm) if grad_norm is not None else 0.0,
                    "train/tok_per_sec": tok_per_sec,
                }
                if is_eval_step and val_batches is not None:
                    last_metrics["val/loss"] = self.evaluate(model, val_batches)
                    model.train()

                self.fabric.log_dict(last_metrics, step=step)
                msg = (
                    f"[step {step:05d}/{cfg.max_steps}] "
                    f"loss={last_metrics['train/loss']:.4f} | "
                    f"lr={lr:.2e} | "
                    f"gn={last_metrics['train/grad_norm']:.2f} | "
                    f"{ms_per_step:.0f}ms/step | "
                    f"{tok_per_sec:,.0f} tok/s | "
                    f"eta={eta_h}h{eta_m:02d}m"
                )
                if "val/loss" in last_metrics:
                    msg += f" | val/loss={last_metrics['val/loss']:.4f}"
                self.fabric.print(msg)

                t_log = time.perf_counter()
                log_steps = 0
                log_tokens = 0

            next_step = step + 1
            if (
                cfg.save_interval > 0
                and next_step % cfg.save_interval == 0
                and next_step < cfg.max_steps
            ):
                ckpt_path = self.save_checkpoint(
                    model, optimizer, step=next_step, filename=f"step_{next_step:05d}.ckpt"
                )
                self.save_checkpoint(model, optimizer, step=next_step, filename="last.ckpt")
                self.fabric.print(f"[ckpt] Interval checkpoint saved to {ckpt_path}")

        return last_metrics

    @torch.no_grad()
    def evaluate(
        self,
        model: nn.Module,
        val_batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
        max_batches: int = 20,
    ) -> float:
        model.eval()
        losses = []
        for idx, (x, y) in enumerate(val_batches):
            if idx >= max_batches:
                break
            x, y = self.fabric.to_device((x, y))
            _, loss = model(x, targets=y)
            losses.append(float(loss.item()))
        return sum(losses) / max(len(losses), 1)

    def save_checkpoint(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        step: int,
        filename: str = "last.ckpt",
    ) -> Path:
        ckpt_path = Path(self.train_config.checkpoint_dir) / filename
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        self.fabric.save(
            ckpt_path,
            {"model": model, "optimizer": optimizer, "step": step},
        )
        return ckpt_path

    def load_checkpoint(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        ckpt_path: str | Path,
    ) -> int:
        state = {"model": model, "optimizer": optimizer, "step": 0}
        self.fabric.load(ckpt_path, state)
        return int(state["step"])
