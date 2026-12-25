"""Task 3: Training Core (Cosine LR Schedule, AdamW Parameter Grouping, Train Step).

With Lightning Fabric:
  - Fabric handles device placement, bf16-mixed precision, DDP/FSDP, grad sync, and checkpointing
    (see `fabric_runner.py` — already implemented for you!).
  - YOU only implement the core learning math here: LR schedule, weight-decay parameter grouping,
    and single optimization step.

Hands-on reference:
  - refers/repos/nanoGPT/train.py
  - refers/repos/LLMs-from-scratch/ch05/
  - refers/repos/cs336-assignment1-basics/
"""

from __future__ import annotations

import inspect
import math
from typing import TYPE_CHECKING

import torch
from torch import nn

if TYPE_CHECKING:
    from lightning.fabric import Fabric


def get_cosine_lr(
    step: int,
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
    max_steps: int,
) -> float:
    """Linear warmup followed by cosine decay down to min_lr.

    Rules:
      - If step < warmup_steps: linear warmup 0 -> max_lr (max_lr * (step + 1) / warmup_steps)
      - If step >= max_steps: return min_lr
      - Otherwise: cosine interpolation between max_lr and min_lr over [warmup_steps, max_steps].
    """
    # 1) linear warmup for warmup_iters steps
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    # 2) if it > lr_decay_iters, return min learning rate
    if step >= max_steps:
        return min_lr
    # 3) in between, use cosine decay down to min learning rate
    decay_ratio = (step - warmup_steps) / (max_steps - warmup_steps)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))  # coeff ranges 0..1
    return min_lr + coeff * (max_lr - min_lr)


def configure_optimizers(
    model: nn.Module,
    weight_decay: float,
    learning_rate: float,
    betas: tuple[float, float] = (0.9, 0.95),
    allow_fused: bool = True,
) -> torch.optim.AdamW:
    """Create AdamW with decoupled weight decay ONLY on >= 2D weight tensors.

    Why? Biases and LayerNorm gain/shift (1D tensors) should NOT receive weight decay!
    Make sure tied weights (e.g., tok_emb.weight & lm_head.weight) are not duplicated.
    """
    param_dict = {pn: p for pn, p in model.named_parameters()}
    # filter out those that do not require grad
    param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}

    # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
    # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
    decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
    nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]

    optim_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]

    num_decay_params = sum(p.numel() for p in decay_params)
    num_nodecay_params = sum(p.numel() for p in nodecay_params)
    print(
        f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters"
    )
    print(
        f"num non-decayed parameter tensors: {len(nodecay_params)}, "
        f"with {num_nodecay_params:,} parameters"
    )

    # Create AdamW optimizer; fused CUDA kernel conflicts with Fabric's 16-mixed GradScaler clip
    fused_available = "fused" in inspect.signature(torch.optim.AdamW).parameters
    use_fused = allow_fused and fused_available and any(p.is_cuda for p in decay_params)
    extra_args = {"fused": True} if use_fused else {}
    print(f"using fused AdamW: {use_fused}")
    optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)
    return optimizer


def train_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    grad_clip: float = 1.0,
    fabric: Fabric | None = None,
) -> dict[str, float]:
    """Run a single forward -> backward -> clip_grad_norm -> optimizer.step() iteration.

    Supports both pure PyTorch (`fabric=None`, used in unit tests) and Lightning Fabric
    (`fabric is not None`, using `fabric.backward(loss)` and `fabric.clip_gradients(...)`).

    Returns:
        Dictionary containing at least {"loss": float, "grad_norm": float}.
    """
    optimizer.zero_grad(set_to_none=True)
    _, loss = model(input_ids, targets=targets)
    if fabric is not None:
        fabric.backward(loss)
        grad_norm = fabric.clip_gradients(model, optimizer, max_norm=grad_clip)
    else:
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    return {
        "loss": float(loss.item()),
        "grad_norm": float(grad_norm) if grad_norm is not None else 0.0,
    }
