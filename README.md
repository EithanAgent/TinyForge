# TinyForge: Build Modern LLMs From Scratch

**TinyForge** 是一个面向动手实践（Hands-on + TDD）的现代大语言模型从零构建工程实验室。  
五个阶段逐层推进，每个子项目均提供：**系统教程（`TUTORIAL.md`） + 核心算法骨架（`src/`，你亲手实现） + Lightning Fabric 轻量训练外壳（已就绪，免写设备/精度/分布式样板代码） + 数学不变量单元测试（`tests/`） + 精选前沿参考仓库与论文（`refers/`）**。

> 先读：[ROADMAP_REVIEW.md](ROADMAP_REVIEW.md) —— 对五阶段路线的深度 Review、前沿补齐（`nanochat`、CS336 全 5 作业、DAPO/Dr.GRPO、QK-Norm/WSD/Muon、Gated DeltaNet、Roofline 分析）与双硬件实操策略。

---

## 项目全景

| 阶段 | 子项目 | 核心主题 | 关键自研模块 |
| :--- | :--- | :--- | :--- |
| **01** | [`01_mini_gpt_e2e/`](01_mini_gpt_e2e/) | 端到端最小 GPT 闭环 | Causal Self-Attention、GPT Block、KV Cache、训练循环、Top-k/Top-p 采样 |
| **02** | [`02_tokenizer_and_data/`](02_tokenizer_and_data/) | Tokenizer 与预训练数据管道 | Byte-level BPE、GPT-4 Regex 分词、质量过滤、PII 脱敏、MinHash LSH 去重、Sequence Packing & Doc Mask |
| **03** | [`03_modern_arch_and_pretrain/`](03_modern_arch_and_pretrain/) | 现代架构、算子与分布式预训练 | RMSNorm、RoPE、SwiGLU、GQA + QK-Norm、DeepSeek MLA、Aux-Loss-Free MoE、Online Softmax / Tiled FlashAttention、WSD + AdamW、Scaling Laws、ZeRO-1 / DDP |
| **04** | [`04_posttrain_align_rl/`](04_posttrain_align_rl/) | 后训练、对齐与推理 RL | Assistant-only SFT、DPO、规则验证器（RLVR）、GRPO、DAPO（Clip-Higher / Dynamic Sampling / Token-level Loss） |
| **05** | [`05_eval_and_inference/`](05_eval_and_inference/) | 评测框架与推理加速引擎 | PagedAttention Block Table、RadixAttention 前缀树、INT8/INT4 Group-wise 量化、无损 Speculative Decoding、Roofline 分析与 Mini Eval Harness |

---

## 快速开始

### 1. 环境初始化（推荐使用 `uv`）

```powershell
# CPU / 轻量调试环境（如本机 MX450 / 无 CUDA 环境）
uv sync --extra cpu

# RTX 4090 / CUDA 12.4 环境
uv sync --extra cu124

# 如需运行 .ipynb Notebook，可叠加 notebook 依赖组：
uv sync --extra cu124 --extra notebook
```

### 2. 同步参考仓库与论文（新机器拉取时一键恢复）

`**/refers/repos/` 与 `**/refers/papers/` 已被 `.gitignore` 忽略，避免污染主仓库 git 历史。在新机器（如 RTX 4090）拉取 `TinyForge` 后，可一键同步所有参考资料：

```powershell
python scripts/sync_refers.py --all
# 或仅同步某个阶段：
python scripts/sync_refers.py --stage 01
```

### 3. 开始动手（TDD 驱动）

以阶段一为例：

```powershell
# 1. 阅读阶段指南与教程
#    01_mini_gpt_e2e/README.md
#    01_mini_gpt_e2e/TUTORIAL.md
#    01_mini_gpt_e2e/refers/README.md

# 2. 运行测试（初始状态 TODO 项会报 NotImplementedError，环境检查项应通过）
uv run pytest 01_mini_gpt_e2e/tests -v

# 3. 按 TUTORIAL.md 顺序实现 01_mini_gpt_e2e/src/mini_gpt/ 下的模块，逐个点绿测试！
```

---

## 学习进度看板

- [ ] **Stage 01**: 端到端 Mini GPT + KV Cache + TinyShakespeare 训练生成
- [ ] **Stage 02**: Byte-level BPE + Regex Tokenizer + FineWeb 风格清洗/去重/Packing 管道
- [ ] **Stage 03**: Modern Transformer (RMSNorm / RoPE / SwiGLU / GQA / MLA / MoE) + Tiled Attention + Scaling Law + 预训练实验
- [ ] **Stage 04**: SFT (Assistant Mask) + DPO + Verifier + GRPO / DAPO 推理训练闭环
- [ ] **Stage 05**: PagedAttention + RadixCache + INT4 量化 + Speculative Decoding + Eval & Roofline Profiling
