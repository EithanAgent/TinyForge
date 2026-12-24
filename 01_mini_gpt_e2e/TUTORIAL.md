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

## Task 4：手写 KV Cache 增量推理（`attention.py` & `model.py`）

### 核心痛点：为什么无 Cache 解码是 $O(T^2)$ 甚至总计 $O(T^3)$？
每生成一个新 token，前面所有 token 的 $K, V$ 其实**完全不会变**（因果性保证）。缓存每层历史 $(K_{\text{past}}, V_{\text{past}})$ 后：
- **Prefill 阶段**：输入 prompt `[B, T_p]`，cache 为空，做标准因果注意力，存入 `[B, H, T_p, D]`。
- **Decode 阶段**：每次只输入 1 个新 token `[B, 1]`！

### 两个最容易写错的 Bug！
1. **Position Embedding 偏移量**：输入只有 1 个 token 时，它的位置编号是 `past_len`（而不是 `0`！）。即 `pos = torch.arange(past_len, past_len + T, device=...)`。
2. **非方阵因果掩码**：当 `T_q < T_k`（例如 `T_q = 1, T_k = past_len + 1` 或分块 Prefill `T_q = 4, T_k = 10`）时，第 `i` 个 query 的绝对位置是 `past_len + i`，它能看到所有满足 `j <= past_len + i` 的 key！用：
   ```python
   q_pos = torch.arange(past_len, past_len + T_q, device=device)[:, None]
   k_pos = torch.arange(0, T_k, device=device)[None, :]
   causal_mask = k_pos <= q_pos  # [T_q, T_k], True = allowed
   ```
   一行通用代码同时覆盖：普通训练（`past_len=0`）、Prefill、单 token Decode、甚至 Chunked Prefill！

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
