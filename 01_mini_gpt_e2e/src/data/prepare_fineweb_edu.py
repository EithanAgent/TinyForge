#!/usr/bin/env python3
"""Stream & tokenize HuggingFaceFW/fineweb-edu into compact uint16 .bin files (nanoGPT style).

Why uint16 memmap?
  - GPT-2 vocab size is 50,257 (< 65,535), so every token fits in 2 bytes.
  - 350M tokens = ~700 MB on disk and ~0 MB RAM during DDP training via np.memmap.
  - Documents are separated by GPT-2 EOT token (50256).

Usage:
    # Default: stream ~350M train tokens + 2M val tokens from sample-10BT
    python 01_mini_gpt_e2e/src/data/prepare_fineweb_edu.py

    # Custom output path & token budget (e.g., on Kaggle)
    python 01_mini_gpt_e2e/src/data/prepare_fineweb_edu.py \
        --out-dir /kaggle/working/data/fineweb_edu \
        --max-train-tokens 350000000 \
        --max-val-tokens 2000000
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import tiktoken

DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "fineweb_edu"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stream HuggingFaceFW/fineweb-edu and pack into uint16 train.bin / val.bin"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="HuggingFaceFW/fineweb-edu",
        help="Hugging Face dataset repo ID",
    )
    parser.add_argument(
        "--subset",
        type=str,
        default="sample-10BT",
        help="Dataset config/subset name (e.g., sample-10BT, sample-100BT)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for train.bin, val.bin, and meta.json",
    )
    parser.add_argument(
        "--max-train-tokens",
        type=int,
        default=350_000_000,
        help="Target number of training tokens (kaggle_t4x2 5000 steps ~= 328M)",
    )
    parser.add_argument(
        "--max-val-tokens",
        type=int,
        default=2_000_000,
        help="Target number of validation tokens",
    )
    parser.add_argument(
        "--val-every",
        type=int,
        default=200,
        help="Assign every Nth document to validation until max-val-tokens is reached",
    )
    parser.add_argument(
        "--flush-tokens",
        type=int,
        default=1_000_000,
        help="Flush buffered uint16 tokens to disk every N tokens",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=10_000_000,
        help="Print progress every N processed tokens",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-generate even if train.bin and val.bin already exist",
    )
    return parser.parse_args()


def _flush_buffer(handle, buf: list[int]) -> int:
    if not buf:
        return 0
    arr = np.asarray(buf, dtype=np.uint16)
    handle.write(arr.tobytes())
    n = len(buf)
    buf.clear()
    return n


def main() -> int:
    args = parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    train_bin = out_dir / "train.bin"
    val_bin = out_dir / "val.bin"
    meta_json = out_dir / "meta.json"

    if train_bin.exists() and val_bin.exists() and not args.overwrite:
        print(f"[skip] Found existing {train_bin} and {val_bin}. Pass --overwrite to rebuild.")
        return 0

    try:
        from datasets import load_dataset
    except ImportError:
        print(
            "Error: `datasets` package is required.\n"
            "Install it with: pip install -q datasets   (or: uv sync --extra data)",
            file=sys.stderr,
        )
        return 1

    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token  # 50256
    assert enc.n_vocab <= np.iinfo(np.uint16).max, "Tokenizer vocab does not fit in uint16"

    print(f"[data] Streaming {args.dataset} ({args.subset}) -> {out_dir}")
    print(
        f"[data] Target: train={args.max_train_tokens:,} tokens, "
        f"val={args.max_val_tokens:,} tokens"
    )
    ds = load_dataset(args.dataset, name=args.subset, split="train", streaming=True)

    train_tmp = train_bin.with_suffix(".bin.tmp")
    val_tmp = val_bin.with_suffix(".bin.tmp")
    train_buf: list[int] = []
    val_buf: list[int] = []
    train_count = 0
    val_count = 0
    doc_count = 0
    next_log = args.log_every
    t0 = time.perf_counter()

    try:
        with train_tmp.open("wb") as ft, val_tmp.open("wb") as fv:
            for row in ds:
                text = row.get("text", "")
                if not text:
                    continue

                ids = enc.encode_ordinary(text)
                ids.append(eot)
                doc_count += 1

                send_to_val = (doc_count % args.val_every == 0) and (
                    val_count < args.max_val_tokens
                )
                if send_to_val:
                    remaining = args.max_val_tokens - val_count
                    val_buf.extend(ids[:remaining])
                    val_count += min(len(ids), remaining)
                    if len(val_buf) >= args.flush_tokens:
                        _flush_buffer(fv, val_buf)
                elif train_count < args.max_train_tokens:
                    remaining = args.max_train_tokens - train_count
                    train_buf.extend(ids[:remaining])
                    train_count += min(len(ids), remaining)
                    if len(train_buf) >= args.flush_tokens:
                        _flush_buffer(ft, train_buf)

                total = train_count + val_count
                if total >= next_log:
                    elapsed = max(time.perf_counter() - t0, 1e-6)
                    rate = total / elapsed
                    print(
                        f"[prog] docs={doc_count:,} | train={train_count:,} | "
                        f"val={val_count:,} | {rate / 1e6:.2f}M tok/s"
                    )
                    next_log += args.log_every

                if train_count >= args.max_train_tokens and val_count >= args.max_val_tokens:
                    break

            _flush_buffer(ft, train_buf)
            _flush_buffer(fv, val_buf)
    except Exception:
        train_tmp.unlink(missing_ok=True)
        val_tmp.unlink(missing_ok=True)
        raise

    train_tmp.replace(train_bin)
    val_tmp.replace(val_bin)

    elapsed = max(time.perf_counter() - t0, 1e-6)
    meta = {
        "dataset": args.dataset,
        "subset": args.subset,
        "tokenizer": "tiktoken:gpt2",
        "dtype": "uint16",
        "vocab_size": enc.n_vocab,
        "eot_token": eot,
        "docs": doc_count,
        "train_tokens": train_count,
        "val_tokens": val_count,
        "elapsed_sec": round(elapsed, 2),
    }
    meta_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(
        f"[done] train.bin={train_bin.stat().st_size / 1e6:.1f} MB ({train_count:,} tokens), "
        f"val.bin={val_bin.stat().st_size / 1e6:.1f} MB ({val_count:,} tokens) "
        f"in {elapsed:.1f}s"
    )
    print(f"[done] meta written to {meta_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
