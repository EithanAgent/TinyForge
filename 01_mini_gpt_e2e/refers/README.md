# Stage 01 参考资料阅读地图（`refers/`）

> **初始化说明**：
> - `repos/` 下的 6 个仓库已登记为根目录 `.gitmodules` 中的 **shallow git submodule**（提交主仓库时只占 40 字节 SHA 指针，不增加仓库体积）。新机器拉取后执行：
>   ```powershell
>   git submodule update --init --depth 1
>   ```
> - `papers/` 下的 PDF 已被 `.gitignore` 忽略，新机器拉取后执行：
>   ```powershell
>   python 01_mini_gpt_e2e/refers/papers/download_papers.py
>   ```

## 一、开源代码精读清单（按推荐阅读顺序）

| 仓库目录 | 定位 | 必读核心文件 | 对应 TinyForge 任务 |
| :--- | :--- | :--- | :--- |
| `repos/LLMs-from-scratch/` | **主线教材**（Raschka） | `ch03/`（注意力演进）、`ch04/`（GPT 架构 & `03_kv-cache`）、`ch05/01_main-chapter-code/`（预训练 & 采样）、`ch05/18_muon/`（前沿 Muon 优化器） | Task 1–5 |
| `repos/LLMs-from-scratch-CN/` | 中文注释辅助 | 对应 `ch03`–`ch05` 中文笔记 | 辅助理解 |
| `repos/nanoGPT/` | **极简标杆**（~600 行） | `model.py`（逐行精读初始化、weight tying、FlashAttention 切换）、`train.py`（DDP、grad accum、cosine lr、MFU） | Task 1–3 |
| `repos/cs336-assignment1-basics/` | **斯坦福 CS336 作业 1** | `cs336_assignment1_basics.pdf`（必读作业文档！）、`tests/`（看顶校如何写数值单元测试） | Task 1–3 & Stage 02 |
| `repos/nanochat/` | **Karpathy 全栈新标杆** | `nanochat/gpt.py`、`scripts/base_train.py`（对比 2023 `nanoGPT` 与 2025/2026 现代全栈写法差异） | 全局视野升级 |
| `repos/llm.c/` | 底层 C/CUDA 透视 | `train_gpt2.c`（看懂手动前向/反向传梯度与显存连续布局） | 选读进阶 |

## 二、核心论文（`papers/`）

- `papers/1706.03762_Attention_Is_All_You_Need.pdf` —— Transformer 原论文（重点对比原文 Post-Norm 与现代 Pre-Norm 差异）。
- `papers/2001.08361_Scaling_Laws_OpenAI.pdf` —— OpenAI 初代 Scaling Laws（为 Stage 03 Chinchilla 铺垫）。

## 三、推荐在线延伸文章（Sebastian Raschka 博客）

- *A Visual Guide to Attention Variants in Modern LLMs*（`magazine.sebastianraschka.com`）
- *The Big LLM Architecture Comparison* & *LLM Architecture Gallery*（`sebastianraschka.com`）
