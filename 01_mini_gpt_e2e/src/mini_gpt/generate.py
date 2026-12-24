"""Task 5: Autoregressive Text Generation (Temperature, Top-k, Top-p, KV Cache).

Hands-on reference:
  - refers/repos/LLMs-from-scratch/ch05/
  - refers/repos/nanoGPT/sample.py
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .model import MiniGPT


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> torch.Tensor:
    """Sample next token IDs from last-step logits.

    Args:
        logits: FloatTensor of shape [B, vocab_size].
        temperature: If <= 0.0, perform deterministic greedy argmax.
        top_k: If set (> 0), keep only top_k highest logits (mask others to -inf).
        top_p: If set (0 < top_p < 1), keep smallest set of tokens whose cumulative
               probability >= top_p (always keeping at least the top-1 token).

    Returns:
        LongTensor of shape [B, 1].
    """
    # Implement greedy / temperature / top-k / top-p (nucleus) sampling.
    if temperature <= 0:
        return torch.argmax(logits, dim=-1, keepdim=True)
    logits = logits / temperature
    if top_k is not None and top_k > 0:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        # 丢弃累计概率超过 top_p 的 token，右移一位确保保留 top-1 及刚跨过阈值的 token
        sorted_mask = cum_probs > top_p
        sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
        sorted_mask[..., 0] = False
        # 映射回原始词表下标
        mask = torch.zeros_like(logits, dtype=torch.bool).scatter(1, sorted_indices, sorted_mask)
        logits = logits.masked_fill(mask, float("-inf"))

    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


@torch.no_grad()
def generate(
    model: MiniGPT,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    use_kv_cache: bool = True,
) -> torch.Tensor:
    """Autoregressively generate max_new_tokens given prompt_ids [B, T_prompt].

    When use_kv_cache=True:
      1. Prefill full prompt_ids once with kv_caches = model.init_kv_caches()
      2. For each subsequent step, pass ONLY the single newly sampled token [B, 1] with kv_caches!
    When use_kv_cache=False:
      Crop sequence to last model.config.block_size tokens and run full forward each step.

    Returns:
        LongTensor of shape [B, T_prompt + max_new_tokens].
    """
    # Implement both naive and KV-cached autoregressive decoding loops.
    if max_new_tokens <= 0:
        return prompt_ids
    if use_kv_cache:
        kv_caches = model.init_kv_caches()
        # 1. Prefill：一次喂入完整 prompt
        logits, _ = model(prompt_ids, kv_caches=kv_caches)
        idx_next = sample_next_token(logits[:, -1, :], temperature, top_k, top_p)
        prompt_ids = torch.cat((prompt_ids, idx_next), dim=1)

        # 2. Decode：后续每步只喂入上一个新生成的 token [B, 1]
        for _ in range(max_new_tokens - 1):
            logits, _ = model(idx_next, kv_caches=kv_caches)
            idx_next = sample_next_token(logits[:, -1, :], temperature, top_k, top_p)
            prompt_ids = torch.cat((prompt_ids, idx_next), dim=1)
    else:
        for _ in range(max_new_tokens):
            # if the sequence context is growing too long, we must crop it at block size
            idx_cond = (
                prompt_ids
                if prompt_ids.size(1) <= model.config.block_size
                else prompt_ids[:, -model.config.block_size :]
            )
            # [B, T, vocab_size]
            logits, _ = model(idx_cond)

            # sample from the distribution
            idx_next = sample_next_token(logits[:, -1, :], temperature, top_k, top_p)
            prompt_ids = torch.cat((prompt_ids, idx_next), dim=1)

    return prompt_ids
