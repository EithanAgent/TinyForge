#!/usr/bin/env python3
"""Download Stage 01 reference papers (arXiv PDFs) into this directory.

Usage:
    python 01_mini_gpt_e2e/refers/papers/download_papers.py
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

PAPERS_DIR = Path(__file__).resolve().parent

# (local filename, arXiv PDF URL, description)
PAPERS: list[tuple[str, str, str]] = [
    (
        "1706.03762_Attention_Is_All_You_Need.pdf",
        "https://arxiv.org/pdf/1706.03762.pdf",
        "Attention Is All You Need (Transformer)",
    ),
    (
        "2001.08361_Scaling_Laws_OpenAI.pdf",
        "https://arxiv.org/pdf/2001.08361.pdf",
        "Scaling Laws for Neural Language Models (OpenAI)",
    ),
]


def is_valid_pdf(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 10_000:
        return False
    with path.open("rb") as f:
        return f.read(4) == b"%PDF"


def download_pdf(filename: str, url: str, title: str) -> bool:
    target = PAPERS_DIR / filename
    if is_valid_pdf(target):
        print(f"[SKIP] {filename} (already exists, {target.stat().st_size // 1024} KB)")
        return True

    tmp = target.with_suffix(".pdf.tmp")
    curl_bin = "curl.exe" if os.name == "nt" else "curl"
    cmd = [
        curl_bin,
        "-fsSL",
        "--retry",
        "3",
        "--retry-delay",
        "2",
        "-A",
        "TinyForge-PaperDownloader/1.0",
        "-o",
        str(tmp),
        url,
    ]
    print(f"[GET ] {title} -> {filename}")
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if res.returncode != 0 or not is_valid_pdf(tmp):
        tmp.unlink(missing_ok=True)
        err = res.stderr.strip() or "invalid PDF response"
        print(f"[FAIL] {filename}: {err}")
        return False

    tmp.replace(target)
    print(f"[OK  ] {filename} ({target.stat().st_size // 1024} KB)")
    return True


def main() -> int:
    ok = True
    for filename, url, title in PAPERS:
        if not download_pdf(filename, url, title):
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
