# TinyForge Roadmap Review & 工程化学习架构评审

> 本文档是对你提出的「从零构建现代 LLM（五阶段路线图）」的系统性 **Review**，指出原路线的亮点、2025–2026 前沿视角下的关键缺口、实操踩坑点，以及在 `TinyForge` 中落地的工程化动手方案。

---

## 一、总体评价：为什么这是一条高质量主线

原路线拆解为 **端到端最小闭环 → Tokenizer 与数据管道 → 现代架构与分布式预训练 → 后训练/对齐与推理 RL → 评估与推理加速**，整体设计非常成熟：

1. **拒绝黑盒**：明确避开一开始就调 `transformers.Trainer`，强调手写底层组件与反向/训练循环，这是真正掌握 LLM 原理的唯一捷径。
2. **双轨选材**：每个阶段都同时配了“教学级极简仓库”（`LLMs-from-scratch`、`nanoGPT`、`minbpe`、`picotron`、`reasoning-from-scratch`）和“工业级前沿代码”（`DeepSeek-V3`、`Qwen3`、`torchtitan`、`verl`、`vLLM`、`SGLang`、`llama.cpp`）。
3. **紧跟范式转移**：阶段四已经从早期纯 RLHF/DPO 升级到了 **RLVR / GRPO（可验证奖励强化学习）**，抓住了 2025–2026 推理模型（Reasoning Model）的核心脉搏。

---

## 二、深度 Review：6 个关键缺口与前沿补齐

为了让你学完后真正与 2025–2026 一线模型研发能力接轨，以下 6 个原路线未展开或略显分散的关键环节，已在 `TinyForge` 项目与 `refers/` 资料库中系统补齐：

### 1. 补齐 `karpathy/nanochat`（`nanoGPT` 的正统全栈接班人）
- **问题**：原路线阶段一列了 `nanoGPT`（2023 年 GPT-2 预训练）和 `llm.c`，但 `nanoGPT` 只到预训练且架构较老（LayerNorm + Learned PosEmb + GELU）。
- **补齐**：加入 **`karpathy/nanochat`**。它用约 8,000 行极其干净的代码串起了 **Tokenizer → Pretrain → Midtrain → SFT → RL → Eval → Web Chat UI** 全流程，并且融入了现代架构与 Muon 优化器，是连接五阶段的最佳“全栈活地图”。

### 2. 把 Stanford CS336 从“阶段四附注”升级为“贯穿全流程的黄金骨架”
- **问题**：原路线仅在阶段四提到了 CS336，但 CS336 的 5 个官方 Assignment 恰好覆盖全部核心阶段：
  | CS336 Assignment | 对应 TinyForge 阶段 | 核心动手内容 |
  | :--- | :--- | :--- |
  | `assignment1-basics` | 阶段一 / 二 | 从零写 BPE、现代 Transformer（RoPE/SwiGLU/RMSNorm）、AdamW、训练循环 |
  | `assignment4-data` | 阶段二 | Common Crawl WARC 提取、语言/质量过滤、MinHash LSH 去重、PII 脱敏 |
  | `assignment2-systems` | 阶段三 | Triton 手写 FlashAttention-2、DDP、Optimizer Sharding (ZeRO-1)、BF16、Profiling |
  | `assignment3-scaling` | 阶段三 | Chinchilla Scaling Laws 拟合与 IsoFLOPs 算力预算分配 |
  | `assignment5-alignment` | 阶段四 | SFT、Expert Iteration、GRPO、DPO 数学推理对齐 |
- **落地方式**：全部 5 个官方作业仓已按阶段归类下载至对应子项目的 `refers/repos/`，且 `TinyForge` 借鉴了 CS336 最优秀的 **TDD（Skeleton + Pytest 数学不变量单测）** 模式，让你自己写代码并立刻自动化验算。

### 3. 补齐“预训练为什么训得稳、训得快”：Scaling Laws、优化器与稳定性三件套
- **问题**：原路线阶段三重架构（RoPE/GQA/MLA/MoE）与并行，但工程实战中 80% 的预训练失败来自**数值不稳定与超参配方**。
- **补齐清单**（已融入 `03_modern_arch_and_pretrain`）：
  - **Scaling Laws 与 Over-training**：Chinchilla（$D \approx 20N$）是训练算力最优，而现代小模型（Llama 3 8B / Qwen3）刻意严重过训练（$D \gg 20N$）以换取**推理成本最优**。
  - **训练稳定性三件套**：
    1. **QK-Norm**（Qwen3 / Gemma 3 / OLMo 2 标配：在点积前对 $Q, K$ 做 RMSNorm，根治深层/长上下文 attention logit 爆炸）；
    2. **Z-loss**（抑制输出 softmax 分母 $\log Z$ 漂移）；
    3. **Weight Decay 分组**（只对 2D 权重矩阵做 decay，**禁止**对 Norm / Bias / Embedding 盲目 decay）+ 梯度范数监控与裁剪。
  - **现代优化器与调度器**：除了手写 `AdamW`，增加 **WSD（Warmup-Stable-Decay）** 调度器（支持随时分支退火和 Mid-training）与前沿 **Muon 优化器**（基于 Newton-Schulz 迭代的矩阵正交化动量）的阅读与实验引导。

### 4. 补齐阶段二工程细节：Sequence Packing + Document Masking + Mid-training
- **问题**：真实预训练不是把每条样本 pad 到 2048，那样算力浪费严重；但简单拼成一条长序列（concat & chunk）若不隔离跨文档注意力，会造成跨文档噪声污染。
- **补齐**：在 `02_tokenizer_and_data` 中显式加入了 **Sequence Packing & 跨文档块对角因果掩码（Document-level Causal Mask）** 的动手任务，并在教程中衔接了 **Mid-training（高质量语料退火 + RoPE $\theta$ 缩放/YaRN 上下文扩展）**。

### 5. 阶段四 RLVR 进阶：从原生 GRPO 升级到 DAPO / Dr.GRPO
- **问题**：2025 年社区在复现 DeepSeek-R1 的 GRPO 时发现了三个典型缺陷：
  1. 相同上下裁剪 $\epsilon$ 导致探索受限与**熵坍塌（Entropy Collapse）**；
  2. 组内全部答对或全错时优势 $A_i = 0$，浪费大量 rollout 算力；
  3. 样本级平均 + 除以组内标准差会引入**长度偏置（Length Bias）**（错误的长回答被惩罚得更轻，诱导模型“废话连篇”）。
- **补齐**：在 `04_posttrain_align_rl` 中纳入 **DAPO**（`arXiv:2503.14476`：Clip-Higher、Dynamic Sampling、Token-level Loss、Overlong Reward Shaping）与 **Dr.GRPO**（去除 std 归一化偏差），手写实现不到 50 行代码增量，却能直击前沿 RLVR 精髓。

### 6. 阶段三/五前沿衔接：Hybrid Attention（Gated DeltaNet）、MTP 与推理 Roofline 分析
- **架构演进**：除了标准 Attention + MoE，补充了 **Gated DeltaNet**（`arXiv:2412.06464`，代表线性注意力/状态空间混合架构方向）和 **DeepSeek-V3 Multi-Token Prediction (MTP)** 论文资料。
- **系统第一性原理**：在 `05_eval_and_inference` 中强调先建立 **Roofline 性能模型**——量化理解为什么 **Prefill 是 Compute-bound** 而 **Decode 是 Memory-bandwidth-bound**（Arithmetic Intensity 极低），从而一眼看穿 GQA、MLA、INT4 权重量化、PagedAttention、RadixAttention 和 Speculative Decoding 各自打的是哪一块硬件瓶颈。

---

## 三、关键避坑指南与硬件适配策略

### 避坑 1：把参考仓库分为「逐行精读」和「按图索骥查字典」两类
千万不要把 `vllm`、`sglang`、`llama.cpp`、`torchtitan`、`verl` 当小说从第一行读到最后一行！
- **逐行精读类**（几百～几千行，配合自己手写）：`minbpe`、`nanoGPT`、`LLMs-from-scratch`、`reasoning-from-scratch`、`picotron`、`llama3`、`DeepSeek-V3/inference/model.py`、`minimind`、`CS336 assignments`。
- **查字典对照类**（十万行级工业框架，只看 `refers/README.md` 标出的核心文件）：`datatrove`、`torchtitan`、`flash-attention`、`trl`、`verl`、`OpenRLHF`、`lm-evaluation-harness`、`vllm`、`sglang`、`llama.cpp`。

### 避坑 2：严防“看懂了 = 会写了”幻觉（TDD 驱动自己动手）
在 `TinyForge` 中，每个阶段的代码骨架（`src/`）**只提供接口签名、张量维度契约（Shape Contracts）与详细 TODO 提示，核心算法留空由你亲手实现**，同时配套了严格的 `pytest` 单元测试（`tests/`）：
- 因果掩码是否泄漏未来 token？
- KV Cache 增量解码是否与全量前向在 `< 1e-5` 精度内完全等价？
- RoPE 是否严格满足相对位置内积不变性？
- DPO Loss 是否正确推动 chosen 概率上升、rejected 概率下降？
- GRPO 组内优势是否零均值、Clip Ratio 梯度是否正确截断？
- Speculative Decoding 的拒绝采样是否保持目标分布严格无偏？

**只有你的实现跑通对应 `pytest`，才算真正拿下该模块！**

### 避坑 3：双硬件配置策略（当前本地设备 vs RTX 4090）
检测到当前工作机 GPU 为 **NVIDIA GeForce MX450 (2GB VRAM)**，而你计划在 **RTX 4090 (24GB VRAM)** 上运行真实中小模型实验：
- **开发调试档（`tiny_dev`，CPU / 2GB GPU 即可）**：所有单元测试、微型模型（1M–5M 参数）单 batch 过拟合、数值对齐、模拟 KV Cache / PagedAttention / GRPO 逻辑验证，均在当前机器几秒内完成。
- **实战训练档（`rtx4090`，24GB BF16）**：把本仓库 `git push` 后在 4090 机器拉取，运行 `python scripts/sync_refers.py` 一键恢复参考库，再使用 `configs/rtx4090.yaml` 跑 30M–150M 参数预训练与 `Qwen3-0.6B` / `MiniMind` 的 SFT → GRPO/DAPO 完整实验。

---

## 四、推荐动手顺序与里程碑总表

| 阶段 | 项目目录 | 核心交付物（你亲手实现） | 验收标准（Pytest + 实验） | 建议节奏 |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1** | [`01_mini_gpt_e2e/`](01_mini_gpt_e2e/) | Causal Multi-Head Attention、GPT Block、完整训练循环、Top-k/Top-p 采样、KV Cache | `pytest` 全绿；TinyShakespeare 上 loss < 1.5 并生成连贯文本 | 1–2 周 |
| **Stage 2** | [`02_tokenizer_and_data/`](02_tokenizer_and_data/) | Byte-level BPE + Regex 分词器、启发式清洗、PII 脱敏、MinHash LSH 去重、Sequence Packing + Doc Mask | `pytest` 全绿；在自定义语料上训练 4k–32k 词表并统计压缩率 | 1–2 周 |
| **Stage 3** | [`03_modern_arch_and_pretrain/`](03_modern_arch_and_pretrain/) | RMSNorm、RoPE、SwiGLU、GQA + QK-Norm、MLA、Aux-Loss-Free MoE、分块 Online Softmax (FlashAttn 原理)、WSD 调度、Scaling Law 拟合、DDP/ZeRO-1 原理 | `pytest` 全绿；4090 上用现代架构预训练 30M–100M 模型并记录 MFU/Loss 曲线 | 3–4 周 |
| **Stage 4** | [`04_posttrain_align_rl/`](04_posttrain_align_rl/) | Assistant-only Mask SFT、DPO Loss、规则验证器（Math/Countdown Verifier）、GRPO & DAPO 完整策略更新循环 | `pytest` 全绿；4090 上跑通 SFT → GRPO/DAPO，观察推理准确率与响应长度演化 | 2–3 周 |
| **Stage 5** | [`05_eval_and_inference/`](05_eval_and_inference/) | PagedAttention Block Manager、RadixAttention 前缀缓存树、INT8/INT4 Group-wise 权重量化、无损 Speculative Decoding、Mini Eval Harness + Roofline 计算器 | `pytest` 全绿；对比原生 Decode vs KV Cache vs 量化 vs Speculative 的吞吐与延迟 | 2–3 周 |

---

## 五、协作方式（如何让我持续辅助你）

1. **按阶段推进**：进入某个子目录，先读 `README.md` 与 `TUTORIAL.md`，按阅读清单精读 `refers/` 中指定文件。
2. **自己动手填空**：打开 `src/` 下带 `TODO` 的模块自己写代码，运行 `uv run pytest <子项目>/tests`。
3. **随时找我 Code Review / Debug**：
   - 卡在数学推导、维度对齐或单测失败时，把你的实现或报错告诉我，我按“先启发定位、不直接剧透答案，或逐行 Review 你的代码”的方式辅助你；
   - 每完成一个模块，可以让我对照 `refers/` 中的前沿实现给你做工业级优化 Review（数值精度、显存占用、向量化、`torch.compile` 友好度）。
