#!/usr/bin/env python3
"""Reproducible downloader for TinyForge reference repositories and arXiv papers.

Usage:
    python scripts/sync_refers.py --all
    python scripts/sync_refers.py --stage 01 --stage 02
    python scripts/sync_refers.py --all --papers-only
    python scripts/sync_refers.py --all --repos-only --workers 4
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class RepoSpec:
    name: str
    url: str
    note: str


@dataclass(frozen=True)
class PaperSpec:
    filename: str
    url: str
    title: str


STAGE_DIRS: Dict[str, str] = {
    "01": "01_mini_gpt_e2e",
    "02": "02_tokenizer_and_data",
    "03": "03_modern_arch_and_pretrain",
    "04": "04_posttrain_align_rl",
    "05": "05_eval_and_inference",
}

REPOS_BY_STAGE: Dict[str, List[RepoSpec]] = {
    "01": [
        RepoSpec("LLMs-from-scratch", "https://github.com/rasbt/LLMs-from-scratch.git", "Raschka from-scratch textbook + bonus modern archs"),
        RepoSpec("LLMs-from-scratch-CN", "https://github.com/MLNLP-World/LLMs-from-scratch-CN.git", "Chinese translation & notes"),
        RepoSpec("nanoGPT", "https://github.com/karpathy/nanoGPT.git", "Minimal ~300-line GPT-2 pretraining reference"),
        RepoSpec("nanochat", "https://github.com/karpathy/nanochat.git", "Karpathy full-stack successor to nanoGPT"),
        RepoSpec("llm.c", "https://github.com/karpathy/llm.c.git", "Pure C/CUDA LLM training reference"),
        RepoSpec("cs336-assignment1-basics", "https://github.com/stanford-cs336/assignment1-basics.git", "Stanford CS336 Assignment 1 (BPE + Transformer + Training)"),
    ],
    "02": [
        RepoSpec("minbpe", "https://github.com/karpathy/minbpe.git", "Minimal byte-level BPE & GPT-4 regex tokenizer"),
        RepoSpec("datatrove", "https://github.com/huggingface/datatrove.git", "Hugging Face industrial pretraining data pipeline"),
        RepoSpec("minimind", "https://github.com/jingyaogong/minimind.git", "Single-GPU full-pipeline mini LLM (Pretrain/SFT/DPO/GRPO)"),
        RepoSpec("cs336-assignment4-data", "https://github.com/stanford-cs336/assignment4-data.git", "Stanford CS336 Assignment 4 (Data filtering, MinHash, PII)"),
    ],
    "03": [
        RepoSpec("llama3", "https://github.com/meta-llama/llama3.git", "Clean reference Dense Transformer (RMSNorm/RoPE/SwiGLU/GQA)"),
        RepoSpec("DeepSeek-V3", "https://github.com/deepseek-ai/DeepSeek-V3.git", "MLA + Aux-loss-free MoE + FP8 inference model code"),
        RepoSpec("Qwen3", "https://github.com/QwenLM/Qwen3.git", "Qwen3 official repo & recipes"),
        RepoSpec("OLMo", "https://github.com/allenai/OLMo.git", "Open Language Model full training & eval suite"),
        RepoSpec("OLMo-core", "https://github.com/allenai/OLMo-core.git", "Modular open-science pretraining building blocks"),
        RepoSpec("picotron", "https://github.com/huggingface/picotron.git", "Minimal educational 4D parallelism (DP/TP/PP/CP)"),
        RepoSpec("torchtitan", "https://github.com/pytorch/torchtitan.git", "PyTorch native FSDP2/TP/PP/CP production pretraining"),
        RepoSpec("flash-attention", "https://github.com/Dao-AILab/flash-attention.git", "FlashAttention CUDA/Triton kernels"),
        RepoSpec("cs336-assignment2-systems", "https://github.com/stanford-cs336/assignment2-systems.git", "Stanford CS336 Assignment 2 (Triton FlashAttn2, DDP, ZeRO-1)"),
        RepoSpec("cs336-assignment3-scaling", "https://github.com/stanford-cs336/assignment3-scaling.git", "Stanford CS336 Assignment 3 (Scaling Laws & IsoFLOPs)"),
    ],
    "04": [
        RepoSpec("reasoning-from-scratch", "https://github.com/rasbt/reasoning-from-scratch.git", "From-scratch Qwen3 reasoning, inference scaling & GRPO"),
        RepoSpec("trl", "https://github.com/huggingface/trl.git", "Standard SFT / DPO / ORPO / GRPO trainers"),
        RepoSpec("alignment-handbook", "https://github.com/huggingface/alignment-handbook.git", "Hugging Face alignment recipes"),
        RepoSpec("verl", "https://github.com/volcengine/verl.git", "Volcano Engine RLHF/RLVR framework (vLLM/SGLang + FSDP/Megatron)"),
        RepoSpec("OpenRLHF", "https://github.com/OpenRLHF/OpenRLHF.git", "Ray + vLLM distributed RLHF/GRPO framework"),
        RepoSpec("cs336-assignment5-alignment", "https://github.com/stanford-cs336/assignment5-alignment.git", "Stanford CS336 Assignment 5 (SFT, EI, GRPO, DPO)"),
    ],
    "05": [
        RepoSpec("lm-evaluation-harness", "https://github.com/EleutherAI/lm-evaluation-harness.git", "Standard LLM benchmark evaluation framework"),
        RepoSpec("vllm", "https://github.com/vllm-project/vllm.git", "PagedAttention high-throughput serving engine"),
        RepoSpec("sglang", "https://github.com/sgl-project/sglang.git", "RadixAttention structured generation & serving engine"),
        RepoSpec("llama.cpp", "https://github.com/ggml-org/llama.cpp.git", "C/C++ GGUF quantization, KV cache quant & speculative decoding"),
    ],
}

PAPERS_BY_STAGE: Dict[str, List[PaperSpec]] = {
    "01": [
        PaperSpec("1706.03762_Attention_Is_All_You_Need.pdf", "https://arxiv.org/pdf/1706.03762.pdf", "Attention Is All You Need"),
        PaperSpec("2001.08361_Scaling_Laws_OpenAI.pdf", "https://arxiv.org/pdf/2001.08361.pdf", "Scaling Laws for Neural Language Models"),
    ],
    "02": [
        PaperSpec("2406.17557_FineWeb.pdf", "https://arxiv.org/pdf/2406.17557.pdf", "The FineWeb Datasets"),
    ],
    "03": [
        PaperSpec("2104.09864_RoFormer_RoPE.pdf", "https://arxiv.org/pdf/2104.09864.pdf", "RoFormer: Enhanced Transformer with Rotary Position Embedding"),
        PaperSpec("2203.15556_Chinchilla_Scaling_Laws.pdf", "https://arxiv.org/pdf/2203.15556.pdf", "Training Compute-Optimal Large Language Models (Chinchilla)"),
        PaperSpec("2205.14135_FlashAttention.pdf", "https://arxiv.org/pdf/2205.14135.pdf", "FlashAttention: Fast and Memory-Efficient Exact Attention"),
        PaperSpec("2305.13245_GQA.pdf", "https://arxiv.org/pdf/2305.13245.pdf", "GQA: Training Generalized Multi-Query Transformer Models"),
        PaperSpec("2307.08691_FlashAttention2.pdf", "https://arxiv.org/pdf/2307.08691.pdf", "FlashAttention-2: Faster Attention with Better Parallelism"),
        PaperSpec("2412.06464_Gated_DeltaNet.pdf", "https://arxiv.org/pdf/2412.06464.pdf", "Gated Delta Networks: Improving Mamba2 with Delta Rule"),
        PaperSpec("2412.19437_DeepSeek_V3.pdf", "https://arxiv.org/pdf/2412.19437.pdf", "DeepSeek-V3 Technical Report"),
        PaperSpec("2505.09388_Qwen3.pdf", "https://arxiv.org/pdf/2505.09388.pdf", "Qwen3 Technical Report"),
    ],
    "04": [
        PaperSpec("2305.18290_DPO.pdf", "https://arxiv.org/pdf/2305.18290.pdf", "Direct Preference Optimization"),
        PaperSpec("2402.03300_DeepSeekMath_GRPO.pdf", "https://arxiv.org/pdf/2402.03300.pdf", "DeepSeekMath (GRPO)"),
        PaperSpec("2501.12948_DeepSeek_R1.pdf", "https://arxiv.org/pdf/2501.12948.pdf", "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via RL"),
        PaperSpec("2503.14476_DAPO.pdf", "https://arxiv.org/pdf/2503.14476.pdf", "DAPO: An Open-Source LLM RL System at Scale"),
    ],
    "05": [
        PaperSpec("2211.17192_Speculative_Decoding.pdf", "https://arxiv.org/pdf/2211.17192.pdf", "Fast Inference from Transformers via Speculative Decoding"),
        PaperSpec("2309.06180_vLLM_PagedAttention.pdf", "https://arxiv.org/pdf/2309.06180.pdf", "Efficient Memory Management for LLM Serving with PagedAttention"),
        PaperSpec("2312.07104_SGLang_RadixAttention.pdf", "https://arxiv.org/pdf/2312.07104.pdf", "SGLang: Efficient Execution of Structured Language Model Programs"),
    ],
}


def clone_repo(stage: str, spec: RepoSpec, update: bool = False) -> Tuple[str, bool, str]:
    target = ROOT / STAGE_DIRS[stage] / "refers" / "repos" / spec.name
    target.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["GIT_LFS_SKIP_SMUDGE"] = "1"
    env["GIT_TERMINAL_PROMPT"] = "0"

    if (target / ".git").exists():
        if not update:
            return (f"[{stage}] repo:{spec.name}", True, "already exists (skipped)")
        cmd = ["git", "-C", str(target), "pull", "--ff-only"]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
        if res.returncode == 0:
            return (f"[{stage}] repo:{spec.name}", True, "updated")
        return (f"[{stage}] repo:{spec.name}", False, res.stderr.strip()[-300:])

    if target.exists():
        shutil.rmtree(target, ignore_errors=True)

    cmd = [
        "git",
        "-c",
        "core.longpaths=true",
        "clone",
        "--depth",
        "1",
        "--single-branch",
        spec.url,
        str(target),
    ]
    try:
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
        if res.returncode == 0:
            return (f"[{stage}] repo:{spec.name}", True, "cloned")
        shutil.rmtree(target, ignore_errors=True)
        return (f"[{stage}] repo:{spec.name}", False, res.stderr.strip()[-300:])
    except Exception as exc:
        shutil.rmtree(target, ignore_errors=True)
        return (f"[{stage}] repo:{spec.name}", False, str(exc))


def download_paper(stage: str, spec: PaperSpec) -> Tuple[str, bool, str]:
    target = ROOT / STAGE_DIRS[stage] / "refers" / "papers" / spec.filename
    target.parent.mkdir(parents=True, exist_ok=True)

    if target.exists() and target.stat().st_size > 10_000:
        with target.open("rb") as f:
            if f.read(4) == b"%PDF":
                return (f"[{stage}] paper:{spec.filename}", True, "already exists (skipped)")

    tmp = target.with_suffix(".pdf.tmp")
    cmd = [
        "curl.exe" if os.name == "nt" else "curl",
        "-fsSL",
        "--retry",
        "3",
        "--retry-delay",
        "2",
        "-A",
        "TinyForge-RefDownloader/1.0",
        "-o",
        str(tmp),
        spec.url,
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if res.returncode != 0 or not tmp.exists():
            tmp.unlink(missing_ok=True)
            return (f"[{stage}] paper:{spec.filename}", False, res.stderr.strip()[-300:])
        size = tmp.stat().st_size
        with tmp.open("rb") as f:
            magic = f.read(4)
        if magic != b"%PDF" or size < 10_000:
            tmp.unlink(missing_ok=True)
            return (f"[{stage}] paper:{spec.filename}", False, f"invalid PDF (magic={magic!r}, size={size})")
        tmp.replace(target)
        return (f"[{stage}] paper:{spec.filename}", True, f"downloaded ({size // 1024} KB)")
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        return (f"[{stage}] paper:{spec.filename}", False, str(exc))


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync TinyForge reference repos and papers.")
    parser.add_argument("--all", action="store_true", help="Sync all stages (01-05)")
    parser.add_argument("--stage", action="append", choices=list(STAGE_DIRS.keys()), help="Specific stage(s) to sync")
    parser.add_argument("--repos-only", action="store_true", help="Only clone/update GitHub repos")
    parser.add_argument("--papers-only", action="store_true", help="Only download arXiv PDFs")
    parser.add_argument("--update", action="store_true", help="Pull updates for existing repos")
    parser.add_argument("--workers", type=int, default=5, help="Max concurrent downloads (default: 5)")
    args = parser.parse_args()

    stages = list(STAGE_DIRS.keys()) if (args.all or not args.stage) else args.stage
    do_repos = not args.papers_only
    do_papers = not args.repos_only

    futures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for st in stages:
            if do_papers:
                for p in PAPERS_BY_STAGE[st]:
                    futures.append(pool.submit(download_paper, st, p))
            if do_repos:
                for r in REPOS_BY_STAGE[st]:
                    futures.append(pool.submit(clone_repo, st, r, args.update))

        ok_count = 0
        fail_items = []
        for fut in as_completed(futures):
            label, ok, msg = fut.result()
            status = "OK  " if ok else "FAIL"
            print(f"[{status}] {label}: {msg}", flush=True)
            if ok:
                ok_count += 1
            else:
                fail_items.append((label, msg))

    print(f"\nSummary: {ok_count} succeeded, {len(fail_items)} failed.", flush=True)
    if fail_items:
        print("Failed items:", flush=True)
        for label, msg in fail_items:
            print(f"  - {label}: {msg}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
