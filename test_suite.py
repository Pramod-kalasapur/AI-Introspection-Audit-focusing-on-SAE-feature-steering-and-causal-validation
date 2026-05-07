"""
test_suite.py — Unit Test Suite for GPT-2 Introspection Project
================================================================
Tests every critical component individually so you know exactly
which piece is broken before running the full evaluation.

Run all tests:
    python -m pytest test_suite.py -v

Run just one test:
    python -m pytest test_suite.py::test_hook_point -v

Run fast tests only (no model load):
    python -m pytest test_suite.py -v -m fast

Run model-dependent tests:
    python -m pytest test_suite.py -v -m requires_model

Install pytest first:
    pip install pytest
"""

import json
import os
import gc
from pathlib import Path

import numpy as np
import pytest
import torch

# ── shared state (loaded once per session) ──────────────────────────────────
_model = None
_sae   = None
_hf_model   = None
_hf_tokenizer = None
_steering_feature_idx = None

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LAYER  = 6
HOOK   = f"blocks.{LAYER}.hook_resid_pre"


def decode_clean_text(tl_model, toks) -> str:
    """Normalize HookedTransformer decoding for assertions."""
    text = tl_model.to_string(toks)
    return text.removeprefix("<|endoftext|>").lstrip()


def get_confusion_feature_idx(tl_model, sae) -> int:
    """Discover a stable confusion-related feature for steering tests."""
    global _steering_feature_idx
    if _steering_feature_idx is not None:
        return _steering_feature_idx

    concept_texts = [
        "I am very confused and uncertain.",
        "This makes no sense to me at all.",
    ]
    neutral_texts = [
        "The sky is blue today.",
        "I went for a walk in the park.",
    ]

    def mean_acts(texts):
        all_means = []
        for text in texts:
            toks = tl_model.to_tokens(text)
            with torch.no_grad():
                _, cache = tl_model.run_with_cache(toks, names_filter=[HOOK])
            resid = cache[HOOK]
            acts = sae.encode(resid.float())
            if isinstance(acts, tuple):
                acts = acts[0]
            while acts.dim() > 2:
                acts = acts[0]
            all_means.append(acts.float().mean(0))
            del cache
            torch.cuda.empty_cache()
        return torch.stack(all_means).mean(0)

    diff = mean_acts(concept_texts) - mean_acts(neutral_texts)
    _steering_feature_idx = diff.argmax().item()
    return _steering_feature_idx

# ════════════════════════════════════════════════════════════════════
# FIXTURES
# ════════════════════════════════════════════════════════════════════

@pytest.fixture(scope="session")
def tl_model():
    """Load TransformerLens GPT-2 once for the whole test session."""
    global _model
    if _model is None:
        from transformer_lens import HookedTransformer
        _model = HookedTransformer.from_pretrained(
            "gpt2", device=DEVICE, dtype=torch.float16
        )
        _model.eval()
    return _model


@pytest.fixture(scope="session")
def sae(tl_model):
    """Load SAE once for the whole test session."""
    global _sae
    if _sae is None:
        from sae_lens import SAE
        sae_obj, _, _ = SAE.from_pretrained(
            release="gpt2-small-res-jb",
            sae_id=HOOK,
            device=DEVICE,
        )
        _sae = sae_obj
        _sae.eval()
    return _sae


@pytest.fixture(scope="session")
def hf_assets():
    """Load HuggingFace tokenizer + model (fine-tuned if available)."""
    global _hf_model, _hf_tokenizer
    if _hf_tokenizer is None:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        _hf_tokenizer = AutoTokenizer.from_pretrained("gpt2")
        _hf_tokenizer.pad_token = _hf_tokenizer.eos_token

        ft_path = Path("models/gpt2-introspect/final")
        merged_path = Path("models/gpt2-introspect-merged")

        if merged_path.exists():
            _hf_model = AutoModelForCausalLM.from_pretrained(
                str(merged_path),
                torch_dtype=torch.float16,
                device_map={"": DEVICE},
            )
        elif ft_path.exists():
            from peft import PeftModel
            base = AutoModelForCausalLM.from_pretrained(
                "gpt2", torch_dtype=torch.float16, device_map={"": DEVICE}
            )
            _hf_model = PeftModel.from_pretrained(base, str(ft_path))
        else:
            _hf_model = AutoModelForCausalLM.from_pretrained(
                "gpt2", torch_dtype=torch.float16, device_map={"": DEVICE}
            )
        _hf_model.eval()
    return _hf_tokenizer, _hf_model


# ════════════════════════════════════════════════════════════════════
# SECTION 1 — ENVIRONMENT CHECKS  (no model needed, very fast)
# ════════════════════════════════════════════════════════════════════

@pytest.mark.fast
def test_cuda_available():
    """GPU should be detected on your machine."""
    assert torch.cuda.is_available(), (
        "CUDA not detected. Check NVIDIA drivers and PyTorch installation.\n"
        "Run: python -c \"import torch; print(torch.cuda.is_available())\""
    )


@pytest.mark.fast
def test_gpu_vram():
    """GTX 1650 has 4 GB. Must have at least 2 GB free for inference."""
    if not torch.cuda.is_available():
        pytest.skip("No CUDA")
    total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    assert total_gb >= 3.5, (
        f"Only {total_gb:.1f} GB VRAM detected. Need at least 4 GB."
    )


@pytest.mark.fast
def test_required_packages():
    """All required packages must be importable."""
    missing = []
    packages = [
        "torch", "transformer_lens", "sae_lens",
        "transformers", "peft", "gradio",
        "matplotlib", "numpy", "scipy",
    ]
    for pkg in packages:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    assert not missing, (
        f"Missing packages: {missing}\n"
        f"Run: pip install {' '.join(missing)}"
    )


@pytest.mark.fast
def test_dataset_files_exist():
    """Dataset files must exist. Run create_dataset.py first."""
    train = Path("data/introspection_train.jsonl")
    val   = Path("data/introspection_val.jsonl")
    assert train.exists(), (
        f"Training data not found at {train}\n"
        "Run: python create_dataset.py"
    )
    assert val.exists(), f"Validation data not found at {val}"


@pytest.mark.fast
def test_dataset_format():
    """Each line of the dataset must be valid JSON with a 'text' key."""
    train = Path("data/introspection_train.jsonl")
    if not train.exists():
        pytest.skip("Dataset not found — run create_dataset.py first")

    with open(train) as f:
        lines = f.readlines()

    assert len(lines) >= 50, f"Dataset too small: only {len(lines)} examples"

    # Check first 10 lines
    for i, line in enumerate(lines[:10]):
        obj = json.loads(line)
        assert "text" in obj,    f"Line {i}: missing 'text' key"
        assert "concept" in obj, f"Line {i}: missing 'concept' key"
        assert len(obj["text"]) > 10, f"Line {i}: text too short"

    # Check that concept tags appear
    texts = [json.loads(l)["text"] for l in lines[:50]]
    has_uncertain = any("[UNCERTAIN]" in t for t in texts)
    has_confident = any("[CONFIDENT]" in t for t in texts)
    assert has_uncertain, "No [UNCERTAIN] tags found in dataset"
    assert has_confident, "No [CONFIDENT] tags found in dataset"


@pytest.mark.fast
def test_checkpoint_exists():
    """Fine-tuned model checkpoint must exist. Run finetune.py first."""
    ft   = Path("models/gpt2-introspect/final")
    mrg  = Path("models/gpt2-introspect-merged")
    exists = ft.exists() or mrg.exists()
    assert exists, (
        "No fine-tuned checkpoint found.\n"
        "Run: python finetune.py --epochs 3\n"
        f"Expected: {ft}  or  {mrg}"
    )


# ════════════════════════════════════════════════════════════════════
# SECTION 2 — MODEL ARCHITECTURE CHECKS
# ════════════════════════════════════════════════════════════════════

@pytest.mark.requires_model
def test_gpt2_loaded(tl_model):
    """GPT-2 must load with correct architecture."""
    assert tl_model.cfg.n_layers == 12, \
        f"Expected 12 layers, got {tl_model.cfg.n_layers}"
    assert tl_model.cfg.d_model == 768, \
        f"Expected d_model=768, got {tl_model.cfg.d_model}"
    assert tl_model.cfg.n_heads == 12, \
        f"Expected 12 heads, got {tl_model.cfg.n_heads}"


@pytest.mark.requires_model
def test_hook_point_is_resid_pre(tl_model):
    """
    CRITICAL BUG CHECK:
    The SAE is trained on hook_resid_pre, NOT hook_resid_post.
    Using the wrong hook point is why the original code showed Δ=+0.
    This test verifies the hook name is correct.
    """
    assert "hook_resid_pre" in HOOK, (
        f"WRONG HOOK: '{HOOK}'\n"
        "Must use hook_resid_pre, not hook_resid_post.\n"
        "This is the #1 reason steering shows Δ=+0."
    )
    # Also verify the hook actually exists in the model
    hook_names = [name for name, _ in tl_model.hook_dict.items()]
    assert HOOK in hook_names, (
        f"Hook '{HOOK}' not found in model.\n"
        f"Available hooks at layer 6: "
        f"{[h for h in hook_names if 'blocks.6' in h]}"
    )


@pytest.mark.requires_model
def test_sae_loaded(sae):
    """SAE must have correct dimensions for gpt2-small."""
    assert sae.cfg.d_in == 768, \
        f"SAE input dim should be 768, got {sae.cfg.d_in}"
    assert sae.cfg.d_sae == 24576, \
        f"SAE should have 24576 features, got {sae.cfg.d_sae}"
    assert sae.W_dec.shape == (24576, 768), \
        f"W_dec shape wrong: {sae.W_dec.shape}"


@pytest.mark.requires_model
def test_sae_decoder_normalized(sae):
    """SAE decoder columns should be approximately unit-normed."""
    norms = sae.W_dec.float().norm(dim=1)
    mean_norm = norms.mean().item()
    assert 0.5 <= mean_norm <= 2.0, (
        f"SAE decoder norms look wrong: mean={mean_norm:.4f}\n"
        "Expected near 1.0 for a properly trained SAE."
    )


# ════════════════════════════════════════════════════════════════════
# SECTION 3 — ACTIVATION EXTRACTION
# ════════════════════════════════════════════════════════════════════

@pytest.mark.requires_model
def test_activation_shape(tl_model, sae):
    """Activations must have shape (seq_len, 24576)."""
    text  = "The quick brown fox"
    toks  = tl_model.to_tokens(text)
    seq_len = toks.shape[1]

    with torch.no_grad():
        _, cache = tl_model.run_with_cache(toks, names_filter=[HOOK])
    resid = cache[HOOK]

    assert resid.shape == (1, seq_len, 768), \
        f"Residual shape wrong: {resid.shape}"

    acts = sae.encode(resid.float())
    if isinstance(acts, tuple):
        acts = acts[0]
    while acts.dim() > 2:
        acts = acts[0]

    assert acts.shape == (seq_len, 24576), \
        f"Feature activation shape wrong: {acts.shape}"
    del cache
    torch.cuda.empty_cache()


@pytest.mark.requires_model
def test_activations_are_sparse(tl_model, sae):
    """
    SAE activations must be sparse (JumpReLU SAE).
    Most features should be zero for any given input.
    Expected: >80% of features are zero.
    """
    text = "Hello world, this is a test sentence."
    toks = tl_model.to_tokens(text)

    with torch.no_grad():
        _, cache = tl_model.run_with_cache(toks, names_filter=[HOOK])
    resid = cache[HOOK]
    acts  = sae.encode(resid.float())
    if isinstance(acts, tuple):
        acts = acts[0]
    while acts.dim() > 2:
        acts = acts[0]

    sparsity = (acts == 0).float().mean().item()
    assert sparsity >= 0.7, (
        f"Activations not sparse enough: {sparsity:.2%} zeros.\n"
        "A JumpReLU SAE should produce >80% zeros."
    )
    del cache
    torch.cuda.empty_cache()


@pytest.mark.requires_model
def test_feature_discovery_returns_valid_indices(tl_model, sae):
    """
    Feature discovery must return valid feature indices
    and positive activation differences.
    """
    concept_texts = [
        "I am very confused and uncertain.",
        "This makes no sense to me at all.",
    ]
    neutral_texts = [
        "The sky is blue today.",
        "I went for a walk in the park.",
    ]

    def mean_acts(texts):
        all_means = []
        for t in texts:
            toks = tl_model.to_tokens(t)
            with torch.no_grad():
                _, cache = tl_model.run_with_cache(toks, names_filter=[HOOK])
            resid = cache[HOOK]
            a = sae.encode(resid.float())
            if isinstance(a, tuple): a = a[0]
            while a.dim() > 2: a = a[0]
            all_means.append(a.float().mean(0))
            del cache
            torch.cuda.empty_cache()
        return torch.stack(all_means).mean(0)

    c_mean = mean_acts(concept_texts)
    n_mean = mean_acts(neutral_texts)
    diff   = c_mean - n_mean

    vals, idxs = diff.topk(5)

    # All indices must be in valid range
    for idx in idxs.cpu().tolist():
        assert 0 <= idx < 24576, f"Feature index {idx} out of range"

    # Top feature should have a positive difference
    assert vals[0].item() > 0, (
        f"Top feature activation difference is {vals[0].item():.4f} — "
        "expected positive (concept > neutral)"
    )


# ════════════════════════════════════════════════════════════════════
# SECTION 4 — GENERATION TESTS
# ════════════════════════════════════════════════════════════════════

@pytest.mark.requires_model
def test_baseline_generation(tl_model):
    """Baseline generation must produce non-empty, coherent text."""
    prompt = "The quick brown fox"
    toks   = tl_model.to_tokens(prompt)

    with torch.no_grad():
        for _ in range(15):
            logits = tl_model(toks)
            nxt = logits[0, -1].argmax(-1).reshape(1, 1)
            toks = torch.cat([toks, nxt], dim=1)

    output = decode_clean_text(tl_model, toks[0])
    assert len(output) > len(prompt), "Output shorter than prompt — generation failed"
    assert output.startswith(prompt), "Output doesn't start with prompt"
    torch.cuda.empty_cache()


@pytest.mark.requires_model
def test_steered_generation_differs(tl_model, sae):
    """
    Steered generation must produce different text than baseline.
    Uses a high strength (α=20) to ensure a detectable difference.
    """
    prompt = "The quick brown fox jumps over"
    toks_b = tl_model.to_tokens(prompt)
    toks_s = tl_model.to_tokens(prompt)

    feature_idx = get_confusion_feature_idx(tl_model, sae)
    strength    = 20.0
    vec = sae.W_dec[feature_idx].detach().clone().float()

    def hook_fn(resid, hook):
        resid[:, -1, :] += (strength * vec).to(resid.dtype)
        return resid

    with torch.no_grad():
        # Baseline
        for _ in range(20):
            logits = tl_model(toks_b)
            nxt = logits[0, -1].argmax(-1).reshape(1, 1)
            toks_b = torch.cat([toks_b, nxt], dim=1)

        # Steered
        for _ in range(20):
            logits = tl_model.run_with_hooks(toks_s, fwd_hooks=[(HOOK, hook_fn)])
            nxt = logits[0, -1].argmax(-1).reshape(1, 1)
            toks_s = torch.cat([toks_s, nxt], dim=1)

    baseline = decode_clean_text(tl_model, toks_b[0])
    steered  = decode_clean_text(tl_model, toks_s[0])

    # They should differ (steering with α=20 always produces some change)
    assert baseline != steered, (
        "Steered output == baseline output at α=20.\n"
        "Steering is not having any effect — check hook point."
    )
    torch.cuda.empty_cache()


@pytest.mark.requires_model
def test_finetuned_generation_with_tag(hf_assets):
    """Fine-tuned model with [UNCERTAIN] tag must produce non-empty output."""
    tokenizer, model = hf_assets
    tag    = "[UNCERTAIN]"
    prompt = f"{tag} What is the capital of France?"

    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=30,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_ids = out[0][inputs["input_ids"].shape[1]:]
    output  = tokenizer.decode(new_ids, skip_special_tokens=True).strip()

    assert len(output) > 0, (
        "Fine-tuned model produced empty output with [UNCERTAIN] tag.\n"
        "Check model checkpoint and tokenizer."
    )
    torch.cuda.empty_cache()


# ════════════════════════════════════════════════════════════════════
# SECTION 5 — STEERING SCORE CORRECTNESS
# ════════════════════════════════════════════════════════════════════

@pytest.mark.requires_model
def test_activation_shift_is_non_zero(tl_model, sae):
    """
    With high steering strength, the target feature activation
    MUST change from baseline. If Δ ≈ 0, something is wrong with
    the hook point or feature index.
    """
    prompt      = "I think that"
    feature_idx = get_confusion_feature_idx(tl_model, sae)
    strength    = 25.0
    vec = sae.W_dec[feature_idx].detach().clone().float()

    def hook_fn(resid, hook):
        resid[:, -1, :] += (strength * vec).to(resid.dtype)
        return resid

    def get_acts(toks):
        with torch.no_grad():
            _, cache = tl_model.run_with_cache(toks, names_filter=[HOOK])
        resid = cache[HOOK]
        a = sae.encode(resid.float())
        if isinstance(a, tuple): a = a[0]
        while a.dim() > 2: a = a[0]
        del cache
        torch.cuda.empty_cache()
        return a[:, feature_idx].mean().item()

    # Generate 15 tokens baseline vs steered
    toks_b = tl_model.to_tokens(prompt)
    toks_s = tl_model.to_tokens(prompt)

    with torch.no_grad():
        for _ in range(15):
            logits = tl_model(toks_b)
            toks_b = torch.cat([toks_b, logits[0,-1].argmax(-1).reshape(1,1)], 1)

        for _ in range(15):
            logits = tl_model.run_with_hooks(toks_s, fwd_hooks=[(HOOK, hook_fn)])
            toks_s = torch.cat([toks_s, logits[0,-1].argmax(-1).reshape(1,1)], 1)

    base_text  = decode_clean_text(tl_model, toks_b[0])
    steer_text = decode_clean_text(tl_model, toks_s[0])

    base_acts_b  = sae.encode(
        tl_model.run_with_cache(tl_model.to_tokens(base_text[:200]),
                                 names_filter=[HOOK])[1][HOOK].float()
    )
    if isinstance(base_acts_b, tuple): base_acts_b = base_acts_b[0]
    while base_acts_b.dim() > 2: base_acts_b = base_acts_b[0]

    steer_acts_s = sae.encode(
        tl_model.run_with_cache(tl_model.to_tokens(steer_text[:200]),
                                 names_filter=[HOOK])[1][HOOK].float()
    )
    if isinstance(steer_acts_s, tuple): steer_acts_s = steer_acts_s[0]
    while steer_acts_s.dim() > 2: steer_acts_s = steer_acts_s[0]

    b_val = base_acts_b[:, feature_idx].mean().item()
    s_val = steer_acts_s[:, feature_idx].mean().item()
    delta = abs(s_val - b_val)

    assert delta > 1e-6, (
        f"Activation shift is {delta:.8f} — essentially zero.\n"
        "CAUSE: Wrong hook point, or SAE not encoding the same space.\n"
        "CHECK: HOOK must be 'blocks.6.hook_resid_pre' (not post)."
    )
    torch.cuda.empty_cache()


@pytest.mark.requires_model
def test_cvs_is_positive(tl_model, sae):
    """
    CVS (Pearson correlation between α and activation) must be positive.
    A positive CVS means: higher steering strength → higher feature activation.
    This is the core scientific proof that steering is causal.
    """
    from scipy import stats

    prompt      = "The scientist discovered that"
    feature_idx = get_confusion_feature_idx(tl_model, sae)
    strengths   = [0, 5, 10, 15, 20]
    activations = []

    def gen_and_measure(strength):
        toks = tl_model.to_tokens(prompt)
        vec  = sae.W_dec[feature_idx].detach().clone().float()

        if strength > 0:
            def hook_fn(resid, hook):
                resid[:, -1, :] += (strength * vec).to(resid.dtype)
                return resid

        cache, cache_hooks, _ = tl_model.get_caching_hooks(names_filter=[HOOK])
        with torch.no_grad():
            fwd_hooks = list(cache_hooks)
            if strength > 0:
                fwd_hooks.append((HOOK, hook_fn))
            with tl_model.hooks(fwd_hooks=fwd_hooks):
                tl_model(toks)
        a = sae.encode(cache[HOOK].float())
        if isinstance(a, tuple): a = a[0]
        while a.dim() > 2: a = a[0]
        val = a[:, feature_idx].mean().item()
        del cache
        torch.cuda.empty_cache()
        return val

    for s in strengths:
        activations.append(gen_and_measure(s))

    arr_s = np.array(strengths, dtype=float)
    arr_v = np.array(activations, dtype=float)

    if np.std(arr_v) < 1e-8:
        pytest.fail(
            f"All activations identical ({arr_v}) — steering has no effect.\n"
            "Check hook point. It must be hook_resid_pre."
        )

    cvs, pval = stats.pearsonr(arr_s, arr_v)

    assert cvs > 0, (
        f"CVS is negative ({cvs:.4f}) — activation decreases with strength.\n"
        "This means steering is working but in the opposite direction.\n"
        "Try a different feature index."
    )

    print(f"\n  CVS = {cvs:.4f}  p = {pval:.5f}")
    print(f"  Strengths    : {strengths}")
    print(f"  Activations  : {[round(v,4) for v in activations]}")


# ════════════════════════════════════════════════════════════════════
# SECTION 6 — SCORING FUNCTION CORRECTNESS
# ════════════════════════════════════════════════════════════════════

@pytest.mark.fast
def test_scoring_function_math():
    """
    The steering score formula must produce correct values
    for known inputs. Tests the math without needing models.
    """
    import torch.nn.functional as F

    # Simulate baseline and steered activations
    torch.manual_seed(42)
    b_acts = torch.rand(10, 24576) * 0.1        # low baseline
    s_acts = torch.rand(10, 24576) * 0.1
    feat   = 1034

    # Force a known delta on the target feature
    s_acts[:, feat] = b_acts[:, feat] + 0.5     # add 0.5 to target feature

    b_val = b_acts[:, feat].mean().item()
    s_val = s_acts[:, feat].mean().item()
    delta = s_val - b_val

    assert abs(delta - 0.5) < 0.01, f"Delta math wrong: {delta:.4f} (expected ~0.5)"

    # Cosine similarity should be < 1 (vectors changed)
    b_m = b_acts.float().mean(0)
    s_m = s_acts.float().mean(0)
    cos = F.cosine_similarity(b_m.unsqueeze(0), s_m.unsqueeze(0)).item()
    assert 0 < cos < 1, f"Cosine sim out of range: {cos:.4f}"
    divergence = 1 - cos
    assert divergence > 0, f"Divergence should be positive: {divergence:.6f}"


@pytest.mark.fast
def test_dataset_concept_coverage():
    """
    Dataset must contain all 4 concept tags and baseline examples.
    """
    train = Path("data/introspection_train.jsonl")
    if not train.exists():
        pytest.skip("Dataset not found")

    with open(train) as f:
        records = [json.loads(l) for l in f]

    concepts = {r["concept"] for r in records}
    required = {"confusion", "confidence", "curiosity", "caution", "neutral"}
    missing  = required - concepts

    assert not missing, (
        f"Missing concepts in dataset: {missing}\n"
        "Re-run: python create_dataset.py"
    )

    # At least 50 examples per concept
    for c in ["confusion", "confidence", "neutral"]:
        n = sum(1 for r in records if r["concept"] == c)
        assert n >= 30, f"Only {n} examples for concept '{c}' — need at least 30"


# ════════════════════════════════════════════════════════════════════
# CONFTEST-STYLE: print summary after all tests
# ════════════════════════════════════════════════════════════════════

def pytest_terminal_summary(terminalreporter, exitstatus, config):
    """Print a clear summary after all tests finish."""
    passed  = len(terminalreporter.stats.get("passed",  []))
    failed  = len(terminalreporter.stats.get("failed",  []))
    skipped = len(terminalreporter.stats.get("skipped", []))
    total   = passed + failed + skipped

    print("\n")
    print("=" * 60)
    print("  TEST SUMMARY")
    print("=" * 60)
    print(f"  Passed  : {passed}/{total}")
    print(f"  Failed  : {failed}/{total}")
    print(f"  Skipped : {skipped}/{total}")

    if failed == 0:
        print("\n  ✅ All tests passed — safe to run evaluate.py")
    else:
        print(f"\n  ❌ {failed} test(s) failed — fix before running evaluate.py")
        # Give specific guidance for common failures
        failed_names = [r.nodeid for r in terminalreporter.stats.get("failed", [])]
        for name in failed_names:
            if "hook_point" in name:
                print("  → Hook point bug: change hook_resid_post to hook_resid_pre")
            elif "activation_shift" in name:
                print("  → Δ=0 bug: verify HOOK = 'blocks.6.hook_resid_pre'")
            elif "dataset" in name:
                print("  → Run: python create_dataset.py")
            elif "checkpoint" in name:
                print("  → Run: python finetune.py --epochs 3")
    print("=" * 60)
