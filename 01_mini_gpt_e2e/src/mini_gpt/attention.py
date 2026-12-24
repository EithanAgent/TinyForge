"""Task 1 & Task 4: Causal Multi-Head Self-Attention and KV Cache.

Hands-on reference:
  - refers/repos/LLMs-from-scratch/ch03/
  - refers/repos/nanoGPT/model.py
  - refers/repos/LLMs-from-scratch/ch04/03_kv-cache/
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn

from .config import GPTConfig


@dataclass
class KVCache:
    """Per-layer Key/Value cache for autoregressive decoding.

    Expected tensor shapes once populated:
      k: [B, n_head, T_past, head_dim]
      v: [B, n_head, T_past, head_dim]
    """

    k: torch.Tensor | None = None
    v: torch.Tensor | None = None

    def update(self, new_k: torch.Tensor, new_v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Append new_k, new_v along the sequence dimension (dim=2) and return full (k, v).

        Args:
            new_k: [B, n_head, T_new, head_dim]
            new_v: [B, n_head, T_new, head_dim]

        Returns:
            (full_k, full_v) each of shape [B, n_head, T_past + T_new, head_dim]
        """
        # Concatenate along dim=2 if self.k/self.v already exist,
        if self.k is None or self.v is None:
            self.k, self.v = new_k, new_v
        else:
            # store updated (self.k, self.v) and return them.
            self.k = torch.concat((self.k, new_k), dim=2)
            self.v = torch.concat((self.v, new_v), dim=2)
        return self.k, self.v

    @property
    def seq_len(self) -> int:
        return 0 if self.k is None else self.k.size(2)


class CausalSelfAttention(nn.Module):
    """Multi-Head Causal Self-Attention with optional KV Cache."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.n_head = config.n_head
        self.head_dim = config.head_dim
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        # QKV projection
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        # regularization
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        self.flash = hasattr(nn.functional, "scaled_dot_product_attention")
        # register a causal mask buffer (register_buffer) if implementing manual attention.
        if not self.flash:
            # causal mask to ensure that attention is only applied to the left in the input sequence
            self.register_buffer(
                "bias",
                torch.tril(
                    torch.ones(config.block_size, config.block_size).view(
                        1, 1, config.block_size, config.block_size
                    )
                ),
            )

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:
        """Compute causal multi-head self-attention.

        Args:
            x: Input hidden states of shape [B, T, n_embd].
            kv_cache: Optional KVCache.
                - When kv_cache is None: standard causal attention over T tokens.
                - When kv_cache is provided:
                  * Prefill (T > 1, cache empty): apply causal mask and populate cache.
                  * Decode step (T == 1, cache has T_past tokens): query attends to all
                    (T_past + 1) cached keys with NO future mask needed!
                  * General chunked prefill (T > 1, cache has T_past tokens): query position
                    i (0..T-1) corresponds to absolute position (T_past + i), so it can attend
                    to key positions <= T_past + i.

        Returns:
            Output tensor of shape [B, T, n_embd].
        """
        # batch size, sequence length, embedding dimensionality (n_embd)
        # x: [B, T, C]
        B, T, C = x.size()
        # 1. Project x -> q, k, v with shape [B, n_head, T, head_dim]
        # c_attn: [B, T, C] -> [B, T, 3 * C]
        # split:  [B, T, 3 * C] -> 3 x [B, T, C]
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        # view:      [B, T, C] -> [B, T, n_head, head_dim]
        # transpose: [B, T, n_head, head_dim] -> [B, n_head, T, head_dim]
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        # 2. If kv_cache is not None, update kv_cache with (k, v)
        #    记拼接后的 key/value 序列长度为 T_k = past_len + T
        past_len = kv_cache.seq_len if kv_cache is not None else 0
        if kv_cache is not None:
            # kv_cache.update: [B, n_head, T, head_dim] -> [B, n_head, T_k, head_dim]
            k, v = kv_cache.update(k, v)
        if past_len == 0:
            is_causal = True
            attn_mask = None
        elif T == 1:
            is_causal = False
            attn_mask = None
        else:
            # 例如 past_len = 4（缓存 0..3），新进来 T = 3 个 token（绝对位置 4..6）。
            # 拼接后 T_k = past_len + T = 7，注意力矩阵形状为 [3, 7]：
            # arange + unsqueeze: [T] -> [T, 1]
            q_pos = torch.arange(past_len, past_len + T, device=x.device)[:, None]
            # arange + unsqueeze: [T_k] -> [1, T_k]
            k_pos = torch.arange(0, past_len + T, device=x.device)[None, :]
            # broadcast <=: [1, T_k] <= [T, 1] -> [T, T_k]
            attn_mask = k_pos <= q_pos
            is_causal = False

        # 3. Compute scaled dot-product attention: (q @ k^T) / sqrt(head_dim)
        #    Apply proper causal mask (watch out for T_q != T_k when kv_cache is used!)
        if self.flash:
            # scaled_dot_product_attention:
            # q: [B, n_head, T, head_dim], k/v: [B, n_head, T_k, head_dim] -> [B, n_head, T, head_dim]
            y: torch.Tensor = nn.functional.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=self.dropout if self.training else 0,
                is_causal=is_causal,
            )
        else:
            # manual implementation of attention
            # k.transpose(-2, -1): [B, n_head, T_k, head_dim] -> [B, n_head, head_dim, T_k]
            # q @ k^T:             [B, n_head, T, head_dim] @ [B, n_head, head_dim, T_k] -> [B, n_head, T, T_k]
            att: torch.Tensor = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            if is_causal:
                # masked_fill (此时 past_len == 0, T_k == T; bias 切片 [1, 1, T, T]):
                # [B, n_head, T, T] -> [B, n_head, T, T]
                att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
            elif attn_mask is not None:
                # masked_fill (attn_mask: [T, T_k] 广播到 [B, n_head, T, T_k]):
                # [B, n_head, T, T_k] -> [B, n_head, T, T_k]
                att = att.masked_fill(~attn_mask, float("-inf"))
            # softmax: [B, n_head, T, T_k] -> [B, n_head, T, T_k]
            att = nn.functional.softmax(att, dim=-1)
            # attn_dropout: [B, n_head, T, T_k] -> [B, n_head, T, T_k]
            att = self.attn_dropout(att)
            # att @ v: [B, n_head, T, T_k] @ [B, n_head, T_k, head_dim] -> [B, n_head, T, head_dim]
            y: torch.Tensor = att @ v
        # transpose(1, 2):       [B, n_head, T, head_dim] -> [B, T, n_head, head_dim]
        # contiguous().view(...): [B, T, n_head, head_dim] -> [B, T, C]
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        # output projection
        # c_proj:        [B, T, C] -> [B, T, C]
        # resid_dropout: [B, T, C] -> [B, T, C]
        y = self.resid_dropout(self.c_proj(y))
        return y
