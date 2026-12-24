# Stage 01 实战教程：从零手写一个麻雀虽小五脏俱全的 GPT

本教程指导你分 5 个里程碑亲手写出 `src/mini_gpt/` 的全部核心代码，并通过 `tests/test_mini_gpt.py` 的严格数学验证。

---

## 全局张量维度流（先刻在脑子里）

设 Batch 大小为 $B$，序列长度为 $T$，词表大小 $V$，隐藏维 $C = d_{\text{model}}$，头数 $H = n_{\text{heads}}$，每头维度 $D = C / H$：

```text
input_ids [B, T] (int64)
   │
   ├── tok_emb(input_ids) + pos_emb(positions)  ──▶  x [B, T, C]
   │
   ▼  (× n_layers Pre-Norm TransformerBlock)
   │   ├── h = LN1(x)                           ──▶  [B, T, C]
   │   ├── Q, K, V = proj(h)                    ──▶  each [B, H, T, D]
   │   ├── Attn = softmax(mask(Q K^T / √D)) V   ──▶  [B, H, T, D] -> [B, T, C]
   │   ├── x = x + W_o(Attn)                    ──▶  [B, T, C]
   │   └── x = x + FFN(LN2(x))                  ──▶  [B, T, C]
   │
   ▼
   ln_f(x) ──▶ lm_head (Weight Tied!) ──▶ logits [B, T, V]
   │
   └── CrossEntropy(logits.view(-1, V), targets.view(-1), ignore_index=-100)
```

---

## Task 1：Causal Multi-Head Self-Attention（`src/mini_gpt/attention.py`）

### 核心数学
对每个注意力头 $h \in \{1,\dots,H\}$：
$$\text{Attn}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{D}} + M_{\text{causal}}\right) V$$
其中因果掩码 $M_{\text{causal}}[i, j] = 0$（当 $j \le i$），否则 $-\infty$。

### 动手要点
1. **投影与分头**：可以用一个 fused `nn.Linear(C, 3*C)` 再 `split(C, dim=-1)`，也可以三个独立 `Linear`。分头必须先 `view(B, T, H, D)` 再 `transpose(1, 2)` 变为 `[B, H, T, D]`——**千万不要直接 `view(B, H, T, D)`**（那样会把序列维和特征维揉乱！）。
2. **因果掩码**：用 `torch.triu(torch.ones(T_q, T_k, dtype=torch.bool), diagonal=...)` 或 `register_buffer` 下三角掩码，把未来位置设为 `-torch.inf`（或 `torch.finfo(scores.dtype).min`）。
3. **合并多头**：`out.transpose(1, 2).contiguous().view(B, T, C)` 后再经过输出投影 `W_o`。
4. **验证**：运行 `pytest 01_mini_gpt_e2e/tests -k task1 -v`。单测会暴力篡改位置 `5..9` 的输入，验证位置 `0..4` 的输出是否纹丝不动（零未来泄漏）。

---

## Task 2：Pre-Norm Block、Weight Tying 与 GPT-2 初始化（`src/mini_gpt/model.py`）

### 关键细节（工业界踩坑高发区）
1. **Pre-Norm vs Post-Norm**：原版《Attention Is All You Need》是 Post-Norm（`LN(x + Sublayer(x))`），深层极难训练；GPT-2 及现代 LLM 全部采用 **Pre-Norm**（`x + Sublayer(LN(x))`）并在最后一个 Block 之后额外加一层 `ln_f`。
2. **Weight Tying（权重绑定）**：`self.lm_head.weight = self.tok_emb.weight`，可省下 $V \times C$ 参数并加速小模型收敛。注意：初始化权重时要在绑定之后或避免重复缩放到错误方差。
3. **残差分支初始化缩放（GPT-2 技巧）**：
   - 一般 `Linear` / `Embedding` 权重用 $\mathcal{N}(0, 0.02^2)$，bias 置 0；
   - **每个残差分支的最后一个投影层**（Attention 的 `W_o` 和 FFN 的第二层 `Linear`）标准差额外乘以 $\frac{1}{\sqrt{2 \cdot n_{\text{layers}}}}$，防止 $2L$ 次残差累加后激活方差随深度发散！
4. **初始 Loss 自检**：在词表 $V=100$ 下，如果初始化正确，第 0 步随机交叉熵 Loss 应非常接近 $\ln(100) \approx 4.605$（若偏离很大，通常是初始化方差过大或未设 `bias=False`）。
5. **验证**：`pytest 01_mini_gpt_e2e/tests -k task2 -v`。

---

## Task 3：Cosine LR、AdamW 参数分组与训练循环（`src/mini_gpt/optim.py`）

### 为什么必须对 Weight Decay 分组？
- 2D 及以上权重矩阵（Linear、Embedding）：施加 `weight_decay=0.1`。
- 1D 参数（LayerNorm `weight`/`bias`、Linear `bias`）：**绝对不要加 weight decay**（`weight_decay=0.0`），否则会把 LayerNorm 缩放因子拉向 0 导致训练崩塌。
- 注意 Weight Tying 后，`model.parameters()` 会自动去重，而 `model.named_parameters()` 默认也会去重（可先过滤 `p.requires_grad`）。

### Cosine Decay 公式
当 $\text{warmup\_steps} \le t < \text{max\_steps}$：
$$\text{ratio} = \frac{t - T_{\text{warmup}}}{T_{\text{max}} - T_{\text{warmup}}}, \quad \eta(t) = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})(1 + \cos(\pi \cdot \text{ratio}))$$

### 验证
运行 `pytest 01_mini_gpt_e2e/tests -k task3 -v`，单测会检查单 batch 40 步快速过拟合（这是深度学习调试第一铁律：先过拟合一个 batch，再谈全量训练！）。

---

## Task 4：KV Cache 增量推理深度解析（`attention.py` & `model.py`）

### 4.1 作用：用空间换时间，消除自回归生成的重复计算
LLM 是自回归（逐 token）生成的。假设输入 Prompt 长度 $T_p$，要继续生成 $N$ 个新 token：
- **无 KV Cache**：生成第 $t$ 个新 token 时，把历史上所有 $T_p + t - 1$ 个 token 重新喂进模型做完整前向计算，**但我们最后只取最后一个位置的 `logits[:, -1, :]`**！前面所有 token 的 Embedding、QKV 投影、Attention、FFN 全都白算了一遍：
  - 单步 Attention 计算量：$O((T_p + t)^2)$
  - 生成 $N$ 个 token 总 Attention 计算量：$\sum_{t=1}^{N} O((T_p + t)^2) = \mathbf{O(N^3)}$（Prompt 较长时极其缓慢）
- **有 KV Cache**：每层把历史算好的 Key 和 Value 缓存下来。生成第 $t$ 个新 token 时，**只需要把这 1 个新 token 送进模型**：
  - 单步 Attention 计算量：$O(T_p + t)$（Query 长度永远是 1！）
  - 生成 $N$ 个 token 总 Attention 计算量：$\sum_{t=1}^{N} O(T_p + t) = \mathbf{O(N^2)}$，且 FFN/LN/投影也从处理 $T_p+t$ 行降到只处理 **1 行**！

---

### 4.2 原理：为什么可以缓存 `K, V`，而不需要缓存 `Q`？
这是因果掩码（Causal Mask）赋予的数学不变性：

1. **历史 token 的隐藏状态永不改变**：
   在第 0 层，位置 $0 \dots t-1$ 的 token 只看自己左侧的 token，看不到未来新增的第 $t$ 个 token；因此第 0 层输出不变，递推到第 $1 \dots L-1$ 层，**所有历史位置的 $h_j^{(l)}$ 及其线性投影 $k_j^{(l)}, v_j^{(l)}$ 严格不变**。
2. **新 token 只需要历史 token 的 `K` 和 `V`**：
   位置 $t$ 的注意力输出为：
   $$\text{Attn}(q_t,\; K_{0:t},\; V_{0:t}) = \text{softmax}\!\left(\frac{q_t K_{0:t}^\top}{\sqrt{D}}\right) V_{0:t}$$
   - 这里只用到了**当前**的 $q_t$，与历史 $K_{0:t-1}$ 做点积算权重，再对历史 $V_{0:t-1}$ 加权求和；
   - **历史 $Q_{0:t-1}$ 再也不会被任何未来 token 用到**，所以绝不需要缓存 $Q$。

---

### 4.3 两个推理阶段与张量形状演进

```text
假设 Prompt 长度 T_p = 4（token 0..3），随后逐个生成 token 4, token 5

[阶段 1: Prefill（预填充，执行 1 次）]
  输入: input_ids [B, 4]      (pos = 0, 1, 2, 3)
  计算: q, k, v   [B, H, 4, D]
  缓存: cache.k ← k [B, H, 4, D]
        cache.v ← v [B, H, 4, D]
  输出: logits    [B, 4, V]   ── 取 logits[:, -1, :] 采样得到 token 4

[阶段 2: Decode（解码，每生成一个 token 执行 1 次）]
  输入: input_ids [B, 1]      (仅 token 4，pos = 4 !)
  计算: q_new, k_new, v_new   [B, H, 1, D]
  拼接: cache.k ← cat([cache.k, k_new], dim=2)  ──▶ [B, H, 5, D]
        cache.v ← cat([cache.v, v_new], dim=2)  ──▶ [B, H, 5, D]
  注意力: q_new [B,H,1,D] @ cache.k^T [B,H,D,5] ──▶ [B,H,1,5] @ cache.v ──▶ [B,H,1,D]
  输出: logits    [B, 1, V]   ── 采样得到 token 5，下一轮再拼成 [B, H, 6, D]...
```

---

### 4.4 三分支因果掩码与广播机制（`attention.py`）
当 `kv_cache` 更新后，`q` 的长度是 `T`，而 `k, v` 的长度是 `past_len + T`，注意力分数矩阵不再是方阵，而是 **`[T, past_len + T]`**。

| 场景 | 条件 | `is_causal` | `attn_mask` | 原因说明 |
| :--- | :--- | :--- | :--- | :--- |
| 普通训练 / Prefill | `past_len == 0` | `True` | `None` | 方阵 `[T, T]`，直接走 FlashAttention/SDPA 最快下三角内核 |
| 单 token Decode | `past_len > 0` 且 `T == 1` | **`False`** | `None` | 唯一 query 在最右侧（绝对位置 `past_len`），**允许看全部历史 key** |
| 分块 Prefill | `past_len > 0` 且 `T > 1` | **`False`** | `k_pos <= q_pos` | 矩阵 `[T, past_len + T]`，左块全允许、右块下三角 |

> **⚠️ SDPA 最经典陷阱**：在单 token Decode（`T=1, T_k=5`）时**绝不能传 `is_causal=True`**！PyTorch SDPA 的 `is_causal=True` 是按矩阵**左上角 `(0, 0)`** 对齐的（`k_idx <= q_idx`），在 `[1, 5]` 矩阵上只会保留第 0 列，把历史 `1..4` 全部 mask 掉！

**分块 Prefill 广播图解**（例：`past_len=4, T=3, T_k=7`）：
```python
q_pos = torch.arange(past_len, past_len + T, device=x.device)[:, None]  # [3, 1] 竖向量: [4,5,6]^T
k_pos = torch.arange(0, past_len + T, device=x.device)[None, :]         # [1, 7] 横向量: [0..6]
attn_mask = k_pos <= q_pos                                              # 广播比较 -> [3, 7]
```
```text
             历史缓存 Key           本次新 Key
             0   1   2   3   |   4   5   6   ← k_pos
q_pos = 4: [ T   T   T   T   |   T   F   F ]  # token 4 看 0..4，不偷看 5, 6
q_pos = 5: [ T   T   T   T   |   T   T   F ]  # token 5 看 0..5，不偷看 6
q_pos = 6: [ T   T   T   T   |   T   T   T ]  # token 6 看 0..6
```
**布尔极性注意**：
- `F.scaled_dot_product_attention(..., attn_mask=attn_mask)` 中 `True` = 保留、`False` = 屏蔽 → 直接传 `attn_mask`；
- 手动 `att.masked_fill(mask, float("-inf"))` 中 `True` = 填入 `-inf`（屏蔽）→ 必须传 **`~attn_mask`**。

---

### 4.5 代价：KV Cache 的显存占用账本（衔接 Stage 03 / 05）
KV Cache 是**典型的空间换时间**，每个 token 每层都要存一份 `K` 和一份 `V`：
$$\text{KV Cache Bytes} = 2 \times n_{\text{layer}} \times B \times T_{\text{total}} \times n_{\text{head}} \times D \times \text{sizeof(dtype)}$$

以 **GPT-2 Small**（`n_layer=12, n_embd=768, T=1024, BF16=2B`）为例：
- 单条序列（`B=1`）：`2 × 12 × 1 × 1024 × 768 × 2 ≈ 37.7 MB`；
- 大并发（`B=64`）：`≈ 2.4 GB`；如果是 70B 长上下文模型（`T=128k`），KV Cache 往往会**比模型权重本身还大**！

这也正是后续两个阶段核心技术的由来：
- **Stage 03**：**GQA**（共享 KV 头，压缩 `n_rep` 倍）与 **DeepSeek MLA**（低秩潜向量压缩，节省 80%–95% KV 显存）；
- **Stage 05**：**PagedAttention**（分页消除碎片）、**RadixAttention**（前缀树跨请求复用 KV）、**KV Cache INT8/INT4 量化**。

---

### 4.6 两个最容易写错的 Bug！
1. **Position Embedding 偏移量**：Decode 时只传入 1 个 token，但它的位置编号是 `past_len`（而不是 `0`！），即 `pos = torch.arange(past_len, past_len + T, device=device)`，且长度检查要写 `assert past_len + T <= self.config.block_size`。
2. **类属性 vs 实例属性 & 逐层独立 cache**：每一层必须有自己独立的 `KVCache` 实例（`kv_caches[i]`），读取历史长度时要写 `kv_cache.seq_len`（不要误写成类名 `KVCache.seq_len`）。

### 验证
`pytest 01_mini_gpt_e2e/tests -k task4 -v` —— 要求 Prefill + 逐步 KV Cache 解码与全序列前向逐元素误差 `< 1e-5`。

---

## Task 5：Temperature、Top-k、Top-p (Nucleus) 采样与生成闭环（`src/mini_gpt/generate.py`）

### 采样管线顺序
1. 若 `temperature <= 0`：直接 `torch.argmax(logits, dim=-1, keepdim=True)`。
2. 否则先缩放：`logits = logits / temperature`。
3. **Top-k**：找出每行第 `k` 大的值 `v_k`，把 `< v_k` 的位置置为 `-inf`。
4. **Top-p（Nucleus）**：
   - 将 logits 降序排列并计算 softmax 累积概率 `cum_probs`；
   - 把 `cum_probs > top_p` 的位置标记为丢弃，但**向右移一位（shift right）确保第一个超过阈值的 token 保留，且第 0 位永远为 False**！
   - 用 `scatter` 把 mask 映射回原始词表顺序后置 `-inf`。
5. `probs = F.softmax(logits, dim=-1)` → `torch.multinomial(probs, num_samples=1)`。

### 验证
`pytest 01_mini_gpt_e2e/tests -v` —— 全部 6 项测试变绿即达成 Stage 01 里程碑！

---

## 进阶实操：双硬件实验

- **本机（CPU / MX450 2GB）**：用 `configs/tiny_dev.yaml` 在字符级 TinyShakespeare（可参考 `refers/repos/nanoGPT/data/shakespeare_char/prepare.py`）跑 500 步验证端到端训练与生成。
- **RTX 4090 (24GB)**：切到 `configs/rtx4090.yaml`，开启 `torch.amp.autocast("cuda", dtype=torch.bfloat16)`、`torch.compile(model)` 和梯度累积（`grad_accum_steps=8`），对比开启/关闭 KV Cache 生成 512 tokens 的速度差异。
