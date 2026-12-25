# Stage 01: 端到端最小 GPT 闭环（`01_mini_gpt_e2e`）

> **阶段目标**：不依赖任何黑盒训练框架，用纯 PyTorch 从零手写一个完整的 Decoder-only Transformer（Causal Self-Attention → Pre-Norm Block → MiniGPT → 训练循环 → KV Cache → Top-k/Top-p 采样），并跑通单 batch 过拟合与文本生成闭环。

## 项目结构

```text
01_mini_gpt_e2e/
├── README.md                  # 本文件（阶段概览与命令清单）
├── TUTORIAL.md                # 详细原理、维度流、5 个任务指引与常见踩坑
├── KAGGLE.md                  # Kaggle 免费双 T4 + FineWeb-Edu 完整实战指南
├── train.py                   # 可直接运行的训练 + 采样入口（Lightning Fabric）
├── configs/
│   ├── tiny_dev.yaml          # CPU / 2GB MX450 调试配置（几秒跑完）
│   ├── kaggle_t4x2.yaml       # Kaggle 免费双 T4 (2×16GB, FP16 DDP) GPT-2 Small 配置
│   └── rtx4090.yaml           # RTX 4090 (24GB BF16) 完整 GPT-2 Small 配置
├── src/
│   ├── data/                  # shakespeare/download.py & prepare_fineweb_edu.py
│   └── mini_gpt/
│   ├── config.py              # GPTConfig（已完成）
│   ├── fabric_runner.py       # Lightning Fabric 训练外壳（已完成：设备/bf16/梯度累积/DDP/Checkpoint）
│   ├── attention.py           # [TODO Task 1 & 4] CausalSelfAttention + KVCache
│   ├── model.py               # [TODO Task 2] FeedForward, TransformerBlock, MiniGPT
│   ├── optim.py               # [TODO Task 3] Cosine LR, AdamW 参数分组, train_step (支持可选 Fabric)
│   └── generate.py            # [TODO Task 5] Temperature / Top-k / Top-p / KV-Cached Decode
├── tests/
│   └── test_mini_gpt.py       # 自动化数学不变量与数值等价测试
└── refers/
    ├── README.md              # 精准源码与论文精读索引
    ├── repos/                 # 已下载：LLMs-from-scratch, nanoGPT, nanochat, llm.c, CS336-A1
    └── papers/                # 已下载：Attention Is All You Need, OpenAI Scaling Laws
```

## 快速验收命令

```powershell
# 运行本阶段全部测试（初始仅环境检查通过，随你完成 Task 1~5 逐个点绿）
pytest 01_mini_gpt_e2e/tests -v

# 按任务逐个验证
pytest 01_mini_gpt_e2e/tests -k "task1" -v
pytest 01_mini_gpt_e2e/tests -k "task2" -v
pytest 01_mini_gpt_e2e/tests -k "task3" -v
pytest 01_mini_gpt_e2e/tests -k "task4" -v
pytest 01_mini_gpt_e2e/tests -k "task5" -v

# 端到端训练 + KV Cache 采样入口（Lightning Fabric + tiktoken GPT-2 BPE）
uv run python 01_mini_gpt_e2e/train.py --config 01_mini_gpt_e2e/configs/tiny_dev.yaml --max-steps 500

# 使用本地文本文件训练 + 每 100 步存一次 checkpoint
uv run python 01_mini_gpt_e2e/train.py --config 01_mini_gpt_e2e/configs/tiny_dev.yaml --data input.txt --save-interval 100 --prompt "ROMEO:"

# 从 checkpoint 断点续训
uv run python 01_mini_gpt_e2e/train.py --config 01_mini_gpt_e2e/configs/tiny_dev.yaml --data input.txt --resume checkpoints/tiny_dev/last.ckpt

# Kaggle 免费双 T4 + FineWeb-Edu（详见 KAGGLE.md）
python 01_mini_gpt_e2e/src/data/prepare_fineweb_edu.py --out-dir /kaggle/working/data/fineweb_edu
python 01_mini_gpt_e2e/train.py --config 01_mini_gpt_e2e/configs/kaggle_t4x2.yaml --data-dir /kaggle/working/data/fineweb_edu

# 查看 TensorBoard 日志（需安装 uv sync --extra logging）
tensorboard --logdir logs
```

## 下一步阅读顺序

1. 先读本目录 [`TUTORIAL.md`](TUTORIAL.md) 理清公式、张量维度和 5 个任务细节。
2. 对照 [`refers/README.md`](refers/README.md) 打开对应参考源码精读，再自己动手写 `src/mini_gpt/`。
3. 全部 `pytest` 变绿后，尝试用 `refers/repos/nanoGPT/data/shakespeare_char/` 的数据在自己写的 `MiniGPT` 上训 500 步并生成莎士比亚风格文本！
