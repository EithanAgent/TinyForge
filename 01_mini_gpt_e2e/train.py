#!/usr/bin/env python3
"""Runnable training & sampling entry point for Stage 01 (MiniGPT + Lightning Fabric).

Uses your own implemented core (`MiniGPT`, `generate`, `configure_optimizers`, `get_cosine_lr`)
wrapped in `MiniGPTFabricRunner` (Lightning Fabric) for device / mixed-precision / grad-accum /
DDP / checkpoint management.

Quick start:
    # Fast smoke test (CPU / MX450, built-in toy corpus)
    uv run python 01_mini_gpt_e2e/train.py --config 01_mini_gpt_e2e/configs/tiny_dev.yaml

    # Train on any local .txt file (GPT-2 BPE via tiktoken)
    uv run python 01_mini_gpt_e2e/train.py --data input.txt

    # Override steps and sample prompt after training
    uv run python 01_mini_gpt_e2e/train.py --max-steps 500 --prompt "ROMEO:" --max-new-tokens 120
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterator
from pathlib import Path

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
            "Pass --data <file.txt> for custom data."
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
    """Infinite random contiguous (x, y) batch generator for language modeling."""
    max_start = len(tokens) - block_size - 1
    if max_start <= 0:
        raise ValueError(f"Corpus too short ({len(tokens)} tokens) for block_size={block_size}.")
    while True:
        ix = torch.randint(0, max_start, (batch_size,))
        x = torch.stack([tokens[i : i + block_size] for i in ix])
        y = torch.stack([tokens[i + 1 : i + 1 + block_size] for i in ix])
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
        help="Path to YAML config (tiny_dev.yaml or rtx4090.yaml)",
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
    train_tokens, val_tokens = load_text_tokens(args.data, enc)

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

    model, optimizer = runner.setup_model(MiniGPT(runner.model_config))

    resume_path = args.resume or runner.train_config.resume_from
    start_step = 0
    if resume_path:
        start_step = runner.load_checkpoint(model, optimizer, resume_path)
        runner.fabric.print(
            f"[resume] Loaded checkpoint from {resume_path} (start_step={start_step})"
        )

    train_iter = make_batch_iter(
        train_tokens, runner.train_config.batch_size, runner.model_config.block_size
    )
    val_iter = make_batch_iter(
        val_tokens, runner.train_config.batch_size, runner.model_config.block_size
    )

    runner.fit(model, optimizer, train_iter, val_iter, start_step=start_step)
    ckpt_path = runner.save_checkpoint(model, optimizer, step=runner.train_config.max_steps)
    runner.fabric.print(f"[ckpt] Saved checkpoint to {ckpt_path}")

    # Post-training sample generation with KV Cache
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
