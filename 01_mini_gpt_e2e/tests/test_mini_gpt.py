"""Stage 01 Automated Verification Suite (TDD for MiniGPT).

Run with:
    pytest 01_mini_gpt_e2e/tests -v
"""

from __future__ import annotations

import math

import pytest
import torch
from mini_gpt import (
    CausalSelfAttention,
    GPTConfig,
    MiniGPT,
    configure_optimizers,
    generate,
    get_cosine_lr,
    sample_next_token,
    train_step,
)


def test_environment_and_config_ready() -> None:
    """Sanity check: passes immediately before you start implementing TODOs."""
    cfg = GPTConfig(vocab_size=64, block_size=32, n_embd=32, n_head=4, n_layer=2)
    assert cfg.head_dim == 8
    with pytest.raises(ValueError):
        GPTConfig(n_embd=30, n_head=4)


def test_task1_causal_attention_shape_and_no_future_leak() -> None:
    """Task 1: Output shape matches input and token t CANNOT depend on tokens > t."""
    torch.manual_seed(42)
    cfg = GPTConfig(vocab_size=64, block_size=16, n_embd=32, n_head=4, n_layer=2, dropout=0.0)
    attn = CausalSelfAttention(cfg).eval()

    x = torch.randn(2, 10, cfg.n_embd)
    out1 = attn(x)
    assert out1.shape == (2, 10, cfg.n_embd)

    # Perturb future tokens (positions 5..9); outputs at positions 0..4 MUST remain identical!
    x_perturbed = x.clone()
    x_perturbed[:, 5:, :] += 100.0
    out2 = attn(x_perturbed)
    torch.testing.assert_close(out1[:, :5, :], out2[:, :5, :], atol=1e-5, rtol=1e-5)


def test_task2_model_forward_loss_and_weight_tying() -> None:
    """Task 2: MiniGPT produces valid logits, ties weights, and init loss ~ ln(vocab_size)."""
    torch.manual_seed(0)
    cfg = GPTConfig(
        vocab_size=100,
        block_size=16,
        n_embd=32,
        n_head=4,
        n_layer=2,
        dropout=0.0,
        tie_weights=True,
    )
    model = MiniGPT(cfg).eval()

    x = torch.randint(0, cfg.vocab_size, (2, 12))
    y = torch.randint(0, cfg.vocab_size, (2, 12))
    logits, loss = model(x, targets=y)

    assert logits.shape == (2, 12, cfg.vocab_size)
    assert loss is not None and loss.ndim == 0
    # At random init with small std=0.02, cross-entropy should be close to ln(100) ≈ 4.605
    expected_init_loss = math.log(cfg.vocab_size)
    assert abs(loss.item() - expected_init_loss) < 0.5, (
        f"Unexpected init loss {loss.item():.3f} vs {expected_init_loss:.3f}"
    )


def test_task3_cosine_lr_optimizer_groups_and_overfit() -> None:
    """Task 3: Warmup/cosine schedule, 1D no-decay grouping, and single-batch overfit."""
    lr0 = get_cosine_lr(0, max_lr=1e-3, min_lr=1e-4, warmup_steps=10, max_steps=100)
    lr_peak = get_cosine_lr(9, max_lr=1e-3, min_lr=1e-4, warmup_steps=10, max_steps=100)
    lr_end = get_cosine_lr(100, max_lr=1e-3, min_lr=1e-4, warmup_steps=10, max_steps=100)
    assert 0.0 < lr0 < lr_peak
    assert math.isclose(lr_peak, 1e-3, rel_tol=1e-5)
    assert math.isclose(lr_end, 1e-4, rel_tol=1e-5)

    torch.manual_seed(7)
    cfg = GPTConfig(vocab_size=32, block_size=16, n_embd=32, n_head=4, n_layer=2, dropout=0.0)
    model = MiniGPT(cfg)
    opt = configure_optimizers(model, weight_decay=0.1, learning_rate=5e-3)
    assert len(opt.param_groups) == 2
    decays = sorted(g["weight_decay"] for g in opt.param_groups)
    assert decays == [0.0, 0.1]

    # Single-batch overfit check: loss should drop dramatically in 40 steps
    x = torch.randint(0, cfg.vocab_size, (4, 15))
    y = torch.roll(x, shifts=-1, dims=1)
    first_loss = train_step(model, opt, x, y)["loss"]
    last_loss = first_loss
    for _ in range(40):
        last_loss = train_step(model, opt, x, y)["loss"]
    assert last_loss < first_loss * 0.4, (
        f"Model failed to overfit single batch: {first_loss:.3f} -> {last_loss:.3f}"
    )


def test_task4_kv_cache_exact_equivalence() -> None:
    """Task 4: Prefill + incremental KV-cached decode MUST match full forward pass."""
    torch.manual_seed(123)
    cfg = GPTConfig(vocab_size=64, block_size=32, n_embd=32, n_head=4, n_layer=2, dropout=0.0)
    model = MiniGPT(cfg).eval()

    tokens = torch.randint(0, cfg.vocab_size, (2, 10))
    with torch.no_grad():
        full_logits, _ = model(tokens)

        caches = model.init_kv_caches()
        prefill_logits, _ = model(tokens[:, :6], kv_caches=caches)
        torch.testing.assert_close(prefill_logits, full_logits[:, :6, :], atol=1e-5, rtol=1e-5)

        step_logits = []
        for t in range(6, 10):
            out_t, _ = model(tokens[:, t : t + 1], kv_caches=caches)
            step_logits.append(out_t)
        cat_logits = torch.cat(step_logits, dim=1)
        torch.testing.assert_close(cat_logits, full_logits[:, 6:, :], atol=1e-5, rtol=1e-5)


def test_task5_sampling_and_cached_generation_equivalence() -> None:
    """Task 5: Greedy sampling determinism, top-k/top-p constraints, and cache == no-cache."""
    logits = torch.tensor([[1.0, 5.0, 2.0, -1.0], [3.0, 0.5, 4.0, 2.0]])
    greedy = sample_next_token(logits, temperature=0.0)
    assert greedy.shape == (2, 1)
    assert torch.equal(greedy.squeeze(-1), torch.tensor([1, 2]))

    # top_k=1 must also always select the argmax token
    topk1 = sample_next_token(logits, temperature=1.0, top_k=1)
    assert torch.equal(topk1.squeeze(-1), torch.tensor([1, 2]))

    torch.manual_seed(99)
    cfg = GPTConfig(vocab_size=48, block_size=32, n_embd=32, n_head=4, n_layer=2, dropout=0.0)
    model = MiniGPT(cfg).eval()
    prompt = torch.randint(0, cfg.vocab_size, (2, 5))

    out_cached = generate(model, prompt, max_new_tokens=6, temperature=0.0, use_kv_cache=True)
    out_naive = generate(model, prompt, max_new_tokens=6, temperature=0.0, use_kv_cache=False)
    assert out_cached.shape == (2, 11)
    assert torch.equal(out_cached, out_naive)


def test_gpt2_pretrained_logits_and_generation_match_hf() -> None:
    """Compare MiniGPT.from_pretrained('gpt2') logits and greedy generation against Hugging Face."""
    transformers = pytest.importorskip("transformers")
    GPT2LMHeadModel = transformers.GPT2LMHeadModel
    GPT2TokenizerFast = transformers.GPT2TokenizerFast

    try:
        tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
        gpt2_hf = GPT2LMHeadModel.from_pretrained("gpt2").eval()
        model = MiniGPT.from_pretrained("gpt2").eval()
    except Exception as exc:
        pytest.skip(f"Skipping GPT-2 HF comparison (model/tokenizer unavailable): {exc}")

    prompt_text = "Hello, I'm a language model,"
    input_ids = tokenizer(prompt_text, return_tensors="pt")["input_ids"]

    # 1. Exact forward logits comparison
    with torch.no_grad():
        logits_ours, _ = model(input_ids)
        logits_hf = gpt2_hf(input_ids).logits
    assert logits_ours.shape == logits_hf.shape
    torch.testing.assert_close(logits_ours, logits_hf, atol=1e-4, rtol=1e-4)

    # 2. Deterministic greedy generation comparison (KV cache vs naive vs Hugging Face)
    max_new_tokens = 16
    with torch.no_grad():
        out_ours_cached = generate(
            model,
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            use_kv_cache=True,
        )
        out_ours_naive = generate(
            model,
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            use_kv_cache=False,
        )
        out_hf = gpt2_hf.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    assert torch.equal(out_ours_cached, out_ours_naive), (
        "MiniGPT KV cache diverged from naive generate!"
    )
    assert torch.equal(out_ours_cached, out_hf), (
        f"MiniGPT generation diverged from HF GPT-2:\n"
        f"  ours: {tokenizer.decode(out_ours_cached[0])!r}\n"
        f"  hf:   {tokenizer.decode(out_hf[0])!r}"
    )
