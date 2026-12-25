#!/usr/bin/env python3
"""Runnable training & sampling entry point for Stage 01 (MiniGPT + Lightning Fabric).

Supports two data sources:
  1. Pre-tokenized uint16 memmap directory (--data-dir, e.g. from prepare_fineweb_edu.py)
     -> zero-copy, ~0 MB RAM overhead, ideal for multi-GPU DDP on Kaggle / RTX 4090!
  2. Plain UTF-8 text file (--data input.txt) or built-in Shakespeare toy sample.

Quick start:
    # Fast smoke test (CPU / MX450, built-in toy corpus)
    uv run python 01_mini_gpt_e2e/train.py --config 01_mini_gpt_e2e/configs/tiny_dev.yaml

    # Train GPT-2 Small on FineWeb-Edu uint16 .bin (Kaggle dual T4 DDP)
    python 01_mini_gpt_e2e/train.py --config 01_mini_gpt_e2e/configs/kaggle_t4x2.yaml \
        --data-dir /kaggle/working/data/fineweb_edu

    # Train on any local .txt file (GPT-2 BPE via tiktoken)
    uv run python 01_mini_gpt_e2e/train.py --data input.txt
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import tiktoken
import torch

# Allow running directly via `python 01_mini_gpt_e2e/train.py` without editable install
_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from mini_gpt import MiniGPT, MiniGPTFabricRunner, generate  # noqa: E402

DEFAULT_SAMPLE_TEXT = (
    "To be, or not to be, that is the question:\n"
    "Whether 'tis nobler in the mind to suffer\n"
    "The slings and arrows of outrageous fortune,\n"
    "Or to take arms against a sea of troubles,\n"
    "And by opposing end them. To die: to sleep;\n"
    "No more; and by a sleep to say we end\n"
    "The heart-ache and the thousand natural shocks\n"
    "That flesh is heir to, 'tis a consummation\n"
    "Devoutly to be wish'd. To die, to sleep;\n"
    "To sleep: perchance to dream: ay, there's the rub;\n"
) * 64


def load_text_tokens(
    data_path: str | None,
    enc: tiktoken.Encoding,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split text 90/10 and tokenize with tiktoken GPT-2 BPE (encode_ordinary)."""
    if data_path is not None:
        text = Path(data_path).read_text(encoding="utf-8")
        print(f"[data] Loaded {len(text):,} chars from {data_path}")
    else:
        text = DEFAULT_SAMPLE_TEXT
        print(
            f"[data] Using built-in sample corpus ({len(text):,} chars). "
            "Pass --data <file.txt> or --data-dir <dir> for custom data."
        )

    n = len(text)
    train_data = text[: int(n * 0.9)]
    val_data = text[int(n * 0.9) :]
    train_ids = enc.encode_ordinary(train_data)
    val_ids = enc.encode_ordinary(val_data)
    print(f"[data] train has {len(train_ids):,} tokens, val has {len(val_ids):,} tokens (gpt2 BPE)")
    return (
        torch.tensor(train_ids, dtype=torch.long),
        torch.tensor(val_ids, dtype=torch.long),
    )


def make_batch_iter(
    tokens: torch.Tensor,
    batch_size: int,
    block_size: int,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Infinite random contiguous (x, y) batch generator for in-memory tensors."""
    max_start = len(tokens) - block_size - 1
    if max_start <= 0:
        raise ValueError(f"Corpus too short ({len(tokens)} tokens) for block_size={block_size}.")
    while True:
        ix = torch.randint(0, max_start, (batch_size,))
        x = torch.stack([tokens[i : i + block_size] for i in ix])
        y = torch.stack([tokens[i + 1 : i + 1 + block_size] for i in ix])
        yield x, y


def make_memmap_batch_iter(
    bin_path: Path,
    batch_size: int,
    block_size: int,
    reopen_every: int = 1000,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Infinite low-overhead batch generator reading uint16 memmap `.bin` (nanoGPT pattern)."""
    data = np.memmap(bin_path, dtype=np.uint16, mode="r")
    n_tokens = len(data)
    max_start = n_tokens - block_size - 1
    if max_start <= 0:
        raise ValueError(f"{bin_path} too short ({n_tokens} tokens) for block_size={block_size}.")

    use_pin = torch.cuda.is_available()
    x_np = np.empty((batch_size, block_size), dtype=np.int64)
    y_np = np.empty((batch_size, block_size), dtype=np.int64)
    step = 0

    while True:
        if step > 0 and step % reopen_every == 0:
            # Periodically refresh memmap view to prevent OS page-cache bloat on huge corpora
            data = np.memmap(bin_path, dtype=np.uint16, mode="r")
        ix = torch.randint(0, max_start, (batch_size,)).tolist()
        for row, i in enumerate(ix):
            x_np[row] = data[i : i + block_size]
            y_np[row] = data[i + 1 : i + 1 + block_size]
        if use_pin:
            # pin_memory() allocates a fresh pinned tensor directly (avoids double CPU copy)
            x = torch.from_numpy(x_np).pin_memory()
            y = torch.from_numpy(y_np).pin_memory()
        else:
            x = torch.from_numpy(x_np.copy())
            y = torch.from_numpy(y_np.copy())
        step += 1
        yield x, y


def decode_tokens(ids: torch.Tensor, enc: tiktoken.Encoding) -> str:
    """Decode GPT-2 BPE token IDs [T] back into text (ignoring padding IDs >= enc.n_vocab)."""
    valid_ids = [int(t) for t in ids.tolist() if 0 <= int(t) < enc.n_vocab]
    return enc.decode(valid_ids)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 01 MiniGPT training & sampling CLI (Lightning Fabric)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="01_mini_gpt_e2e/configs/tiny_dev.yaml",
        help="Path to YAML config (tiny_dev.yaml, kaggle_t4x2.yaml, or rtx4090.yaml)",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Directory containing uint16 train.bin and val.bin (overrides config train.data_dir)",
    )
    parser.add_argument("--data", type=str, default=None, help="Path to UTF-8 text file (optional)")
    parser.add_argument("--max-steps", type=int, default=None, help="Override train.max_steps")
    parser.add_argument(
        "--save-interval", type=int, default=None, help="Override train.save_interval (0 disables)"
    )
    parser.add_argument(
        "--resume", type=str, default=None, help="Path to checkpoint to resume training from"
    )
    parser.add_argument(
        "--prompt", type=str, default="To be", help="Prompt text for post-training sample"
    )
    parser.add_argument(
        "--max-new-tokens", type=int, default=80, help="Tokens to generate after training"
    )
    parser.add_argument(
        "--temperature", type=float, default=0.8, help="Sampling temperature (0=greedy)"
    )
    parser.add_argument("--top-k", type=int, default=40, help="Top-k sampling cutoff")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    enc = tiktoken.get_encoding("gpt2")

    runner = MiniGPTFabricRunner.from_yaml(args.config)
    if runner.model_config.vocab_size < enc.n_vocab:
        raise ValueError(
            f"model.vocab_size ({runner.model_config.vocab_size}) < gpt2 vocab ({enc.n_vocab}); "
            "update config to 50257 or 50304."
        )
    if args.max_steps is not None:
        runner.train_config.max_steps = args.max_steps
    if args.save_interval is not None:
        runner.train_config.save_interval = args.save_interval

    # Prefer --data (explicit .txt), else --data-dir, else config train.data_dir, else toy corpus
    data_dir = None if args.data else (args.data_dir or runner.train_config.data_dir)
    if data_dir is not None:
        train_bin = Path(data_dir) / "train.bin"
        val_bin = Path(data_dir) / "val.bin"
        if not train_bin.exists() or not val_bin.exists():
            raise FileNotFoundError(
                f"Expected train.bin and val.bin under {data_dir}. "
                "Run `python 01_mini_gpt_e2e/src/data/prepare_fineweb_edu.py --out-dir ...` first."
            )
        n_train = len(np.memmap(train_bin, dtype=np.uint16, mode="r"))
        n_val = len(np.memmap(val_bin, dtype=np.uint16, mode="r"))
        runner.fabric.print(
            f"[data] memmap {data_dir}: train={n_train:,} tokens, val={n_val:,} tokens (uint16)"
        )
        train_iter = make_memmap_batch_iter(
            train_bin, runner.train_config.batch_size, runner.model_config.block_size
        )
        val_iter = make_memmap_batch_iter(
            val_bin, runner.train_config.batch_size, runner.model_config.block_size
        )
    else:
        train_tokens, val_tokens = load_text_tokens(args.data, enc)
        train_iter = make_batch_iter(
            train_tokens, runner.train_config.batch_size, runner.model_config.block_size
        )
        val_iter = make_batch_iter(
            val_tokens, runner.train_config.batch_size, runner.model_config.block_size
        )

    model, optimizer = runner.setup_model(MiniGPT(runner.model_config))

    resume_path = args.resume or runner.train_config.resume_from
    start_step = 0
    if resume_path:
        start_step = runner.load_checkpoint(model, optimizer, resume_path)
        runner.fabric.print(
            f"[resume] Loaded checkpoint from {resume_path} (start_step={start_step})"
        )

    runner.fit(model, optimizer, train_iter, val_iter, start_step=start_step)
    ckpt_path = runner.save_checkpoint(model, optimizer, step=runner.train_config.max_steps)
    runner.fabric.print(f"[ckpt] Saved checkpoint to {ckpt_path}")

    # Post-training sample generation on rank 0 only (avoids duplicate prints under DDP)
    if runner.fabric.is_global_zero:
        model.eval()
        prompt_ids = torch.tensor(
            [enc.encode_ordinary(args.prompt)], dtype=torch.long, device=runner.fabric.device
        )
        out_ids = generate(
            model,
            prompt_ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            use_kv_cache=True,
        )
        runner.fabric.print("\n=== SAMPLE ===")
        runner.fabric.print(decode_tokens(out_ids[0], enc))


if __name__ == "__main__":
    main()
