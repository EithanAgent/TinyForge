# Kaggle 免费双 T4 实战指南（GPT-2 Small + FineWeb-Edu）

使用 Kaggle 免费每周 30 小时的 **GPU T4 x2**（2 × 16GB VRAM），用 `TinyForge` 从零预训练 **GPT-2 Small (~124M 参数)**，语料采用现代高质量网页数据集 **`HuggingFaceFW/fineweb-edu` (`sample-10BT`)**。

---

## 前置设置（Kaggle Notebook 右侧栏）

1. **Accelerator**：选择 **`GPU T4 x2`**
2. **Internet**：打开 **`Internet ON`**（用于拉取代码和流式读取 Hugging Face 数据）
3. *可选*：在 `Add-ons → Secrets` 添加 `HF_TOKEN`（避免 Hugging Face 未认证限速）

---

## Cell 1：拉取仓库与安装依赖

```bash
!git clone --depth 1 https://github.com/EithanAgent/TinyForge.git /kaggle/working/TinyForge
%cd /kaggle/working/TinyForge
!pip install -q lightning tiktoken tensorboard datasets
```

---

## Cell 2：流式下载并分词 FineWeb-Edu（一次运行，输出 ~700MB `.bin`）

默认抽取 **3.5 亿训练 tokens + 200 万验证 tokens**（刚好覆盖 `kaggle_t4x2.yaml` 的 `5000 × 65,536 ≈ 3.28 亿 tokens`，全程流式写入 `uint16` `.bin`，内存占用 `< 300 MB`）：

```bash
!python 01_mini_gpt_e2e/src/data/prepare_fineweb_edu.py \
  --out-dir /kaggle/working/data/fineweb_edu \
  --max-train-tokens 350000000 \
  --max-val-tokens 2000000
```

> **快速冒烟建议**：第一次测试链路时，先改 `--max-train-tokens 20000000`（2000 万 tokens，几十秒完成），跑通 `--max-steps 50` 确认 Loss 下降、双卡 DDP 和 Checkpoint 正常，再全量拉取 3.5 亿 tokens！

---

## Cell 3：双 T4 DDP 混合精度（FP16）启动训练

```bash
!python 01_mini_gpt_e2e/train.py \
  --config 01_mini_gpt_e2e/configs/kaggle_t4x2.yaml \
  --data-dir /kaggle/working/data/fineweb_edu \
  --prompt "The history of artificial intelligence" \
  --max-new-tokens 120
```

### 关键参数说明
- **`precision: "16-mixed"`**：T4 是 Turing 架构（`sm_75`），没有原生 BF16 Tensor Core，使用 FP16 + 自动 GradScaler。
- **有效 Batch**：`batch_size=4 × 2 卡 × grad_accum_steps=8 × block_size=1024 = 65,536 tokens/step`。
- **零拷贝内存**：双卡进程各自通过 `np.memmap` 只读挂载 `train.bin`，内存开销几乎为 0 MB，避免 Kaggle 30GB 内存 OOM。
- **自动保存 Checkpoint**：每 500 步写入 `checkpoints/kaggle_t4x2/step_XXXXX.ckpt` 并更新 `last.ckpt`。

---

## Cell 4：断点续训（跨 Session）

如果单次会话中断，将上次保存的 `last.ckpt`（以及 `fineweb_edu` 文件夹）保存到 Kaggle Dataset 并在新 Notebook 挂载后执行：

```bash
!python 01_mini_gpt_e2e/train.py \
  --config 01_mini_gpt_e2e/configs/kaggle_t4x2.yaml \
  --data-dir /kaggle/input/<your-fineweb-dataset>/fineweb_edu \
  --resume /kaggle/input/<your-ckpt-dataset>/last.ckpt
```

---

## Cell 5：查看 TensorBoard Loss 曲线

```bash
%load_ext tensorboard
%tensorboard --logdir logs
```

---

## 常见排查

| 现象 | 原因与处理 |
| :--- | :--- |
| Hugging Face 下载限速 / 429 | 在 Kaggle Secrets 设置 `HF_TOKEN`，Cell 2 前加 `import os; from kaggle_secrets import UserSecretsClient; os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")` |
| T4 显存 OOM | 把 `kaggle_t4x2.yaml` 的 `batch_size` 改为 `2`，`grad_accum_steps` 改为 `16`（保持有效 batch 不变） |
| `/kaggle/working` 空间不足 | Kaggle 工作目录通常限 20GB；350M `uint16` tokens 仅 ~700MB，124M checkpoint 单份 ~1.5GB，定期清理旧的 `step_*.ckpt` 即可 |
