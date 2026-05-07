"""
ui_finetuned.py - Gradio UI for fine-tuned GPT-2 plus SAE steering.

Run:
    python ui_finetuned.py
"""

import gc
import re
import warnings
from pathlib import Path

import gradio as gr
import matplotlib
import numpy as np
import torch
from peft import PeftModel
from sae_lens import SAE
from transformer_lens import HookedTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
LAYER = 6
HOOK = f"blocks.{LAYER}.hook_resid_pre"

MODEL_CANDIDATES = [
    ("fine-tuned v2 merged checkpoint", Path("models/gpt2-introspect-v2-merged"), "merged"),
    ("gpt2-v3 best LoRA adapter", Path("models/gpt2-v3/best"), "lora"),
    ("fine-tuned v2 best LoRA adapter", Path("models/gpt2-introspect-v2/best"), "lora"),
    ("fine-tuned v2 final LoRA adapter", Path("models/gpt2-introspect-v2/final"), "lora"),
    ("fine-tuned v1 merged checkpoint", Path("models/gpt2-introspect-merged"), "merged"),
    ("fine-tuned v1 final LoRA adapter", Path("models/gpt2-introspect/final"), "lora"),
]

CONCEPT_TAGS = {
    "confusion": "[UNCERTAIN]",
    "confidence": "[CONFIDENT]",
    "curiosity": "[CURIOUS]",
    "caution": "[CAUTIOUS]",
    "none": "",
}

CONCEPT_KEYWORDS = {
    "confusion": [
        "uncertain", "unsure", "confused", "unclear", "doubt", "hesitant",
        "maybe", "might", "possibly", "perhaps", "not sure", "don't know",
        "ambiguous", "hard to say",
    ],
    "confidence": [
        "certain", "sure", "confident", "definitely", "absolutely", "clearly",
        "obviously", "without doubt", "certainly", "positive", "convinced",
        "know", "correct",
    ],
    "curiosity": [
        "curious", "wonder", "explore", "interesting", "fascinating",
        "question", "discover", "learn", "investigate",
    ],
    "caution": [
        "careful", "cautious", "risk", "consider", "caveat", "warning",
        "concern", "avoid", "verify", "check",
    ],
}

gpt2_tl = None
gpt2_hf = None
hf_tok = None
sae = None


C_BLUE = "#1E88E5"
C_ORANGE = "#FF7043"
C_PURPLE = "#8E24AA"
C_GREEN = "#2E7D32"
C_GREY = "#546E7A"


def cleanup_memory():
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


def model_label():
    candidate = best_model_candidate()
    return candidate[0] if candidate else "base GPT-2"


def best_model_candidate():
    for label, path, kind in MODEL_CANDIDATES:
        if path.exists():
            return label, path, kind
    return None


def ensure_loaded():
    if any(obj is None for obj in (gpt2_tl, gpt2_hf, hf_tok, sae)):
        raise RuntimeError("Load models first.")


def load_sae_model():
    loaded = SAE.from_pretrained(
        release="gpt2-small-res-jb",
        sae_id=HOOK,
        device=DEVICE,
    )
    return loaded[0] if isinstance(loaded, tuple) else loaded


def normalize_tl_text(text: str) -> str:
    return text.replace("<|endoftext|>", "").strip()


def model_prompt(prompt: str, concept: str = "none") -> str:
    """Use the same prefix shape as the fine-tuning data: optional tag, prompt, newline."""
    prompt = (prompt or "").strip()
    tag = CONCEPT_TAGS.get(concept, "")
    return f"<|endoftext|>{tag} {prompt}\n" if tag else f"<|endoftext|>{prompt}\n"


def extract_completion(full_text: str, prompt: str) -> str:
    full_text = normalize_tl_text(full_text)
    prompt = normalize_tl_text(prompt)
    if full_text.startswith(prompt):
        return full_text[len(prompt):].strip()
    return full_text


def clean_completion(text: str) -> str:
    text = normalize_tl_text(text)
    text = re.sub(r"^\s*\[[A-Z_]+\]\s*", "", text)
    text = re.split(r"\n\s*\n|<\|endoftext\|>", text, maxsplit=1)[0]
    text = re.sub(r"\s+", " ", text).strip()
    return text


def scored_text(prompt: str, completion: str) -> str:
    prompt = prompt.strip()
    completion = completion.strip()
    return f"{prompt} {completion}".strip() if completion else prompt


def require_valid_feature_idx(feature_idx) -> int:
    ensure_loaded()
    fid = int(feature_idx)
    max_idx = int(sae.cfg.d_sae) - 1
    if fid < 0 or fid > max_idx:
        raise ValueError(f"Feature ID must be between 0 and {max_idx}.")
    return fid


def repetition_ratio(text: str) -> float:
    words = re.findall(r"[A-Za-z']+", text.lower())
    if len(words) < 2:
        return 0.0
    return 1.0 - (len(set(words)) / len(words))


def keyword_hits(text: str, concept: str) -> list:
    kws = CONCEPT_KEYWORDS.get(concept, [])
    low = text.lower()
    return [kw for kw in kws if kw in low]


def answer_quality(text: str, concept: str = "none") -> dict:
    words = re.findall(r"[A-Za-z']+", text)
    rep = repetition_ratio(text)
    hits = keyword_hits(text, concept)
    lower = text.lower()
    junk_markers = [
        "fullscreen", "autoplay", "skip ad", "view photos", "receive",
        "packets go through", "my real goal is to build it",
    ]
    junk = any(marker in lower for marker in junk_markers)
    enough = len(words) >= 8
    coherent = enough and rep < 0.45 and not junk
    concept_ok = concept == "none" or bool(hits)
    return {
        "words": len(words),
        "repetition": rep,
        "coherent": coherent,
        "concept_ok": concept_ok,
        "hits": hits,
        "verdict": "OK" if coherent and concept_ok else "CHECK",
    }


def quality_line(name: str, text: str, concept: str = "none") -> str:
    q = answer_quality(text, concept)
    hits = ", ".join(q["hits"][:6]) if q["hits"] else "-"
    return (
        f"{name:<11} {q['verdict']:<5} | words={q['words']:>3} "
        f"| repetition={q['repetition']:.2f} | coherent={q['coherent']} "
        f"| concept_hit={q['concept_ok']} | hits={hits}"
    )


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(C_GREY)
    ax.spines["bottom"].set_color(C_GREY)
    ax.tick_params(colors=C_GREY)


def load_all():
    global gpt2_tl, gpt2_hf, hf_tok, sae

    if all(obj is not None for obj in (gpt2_tl, gpt2_hf, hf_tok, sae)):
        yield "Already loaded - ready to use!"
        return

    try:
        yield "Loading TransformerLens GPT-2..."
        tl_loader = getattr(HookedTransformer, "from_pretrained_no_processing", None)
        if tl_loader is None:
            tl_loader = HookedTransformer.from_pretrained
        gpt2_tl = tl_loader(
            "gpt2",
            device=DEVICE,
            dtype=MODEL_DTYPE,
        )
        gpt2_tl.eval()

        yield "Loading SAE..."
        sae = load_sae_model()
        sae.eval()

        candidate = best_model_candidate()
        if candidate and candidate[2] == "merged":
            label, path, _ = candidate
            yield f"Loading {label} from {path}..."
            hf_tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
            gpt2_hf = AutoModelForCausalLM.from_pretrained(
                str(path),
                dtype=MODEL_DTYPE,
                device_map={"": DEVICE},
                local_files_only=True,
            )
        elif candidate and candidate[2] == "lora":
            label, path, _ = candidate
            yield f"Loading {label} from {path}..."
            try:
                hf_tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
            except Exception:
                hf_tok = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
            base = AutoModelForCausalLM.from_pretrained(
                "gpt2",
                dtype=MODEL_DTYPE,
                device_map={"": DEVICE},
                local_files_only=True,
            )
            gpt2_hf = PeftModel.from_pretrained(base, str(path))
        else:
            yield "Fine-tuned model not found - loading base GPT-2..."
            hf_tok = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
            gpt2_hf = AutoModelForCausalLM.from_pretrained(
                "gpt2",
                dtype=MODEL_DTYPE,
                device_map={"": DEVICE},
                local_files_only=True,
            )

        if hf_tok.pad_token is None:
            hf_tok.pad_token = hf_tok.eos_token
        gpt2_hf.eval()

        gpu = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU"
        vram = torch.cuda.memory_allocated() / 1e9 if DEVICE == "cuda" else 0

        yield (
            "Ready!\n"
            f"  GPU          : {gpu}\n"
            f"  VRAM         : {vram:.2f} GB\n"
            "  TL model     : GPT-2 (for SAE activations)\n"
            f"  HF model     : {model_label()}\n"
            f"  SAE features : {sae.cfg.d_sae:,} @ {HOOK}\n"
        )
    except Exception as e:
        gpt2_tl = None
        gpt2_hf = None
        hf_tok = None
        sae = None
        cleanup_memory()
        yield f"Load failed: {e}"


@torch.no_grad()
def generate_finetuned(prompt: str, concept: str, max_tokens: int,
                       temperature: float = 0.7, top_p: float = 0.85) -> str:
    ensure_loaded()

    full_prompt = model_prompt(prompt, concept)
    inputs = hf_tok(full_prompt, return_tensors="pt").to(DEVICE)

    out = gpt2_hf.generate(
        **inputs,
        max_new_tokens=int(max_tokens),
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        repetition_penalty=1.2,
        no_repeat_ngram_size=3,
        pad_token_id=hf_tok.eos_token_id,
        eos_token_id=hf_tok.eos_token_id,
    )

    new_ids = out[0][inputs["input_ids"].shape[1]:]
    text = clean_completion(hf_tok.decode(new_ids, skip_special_tokens=True))
    if text:
        return text

    full_text = hf_tok.decode(out[0], skip_special_tokens=True).strip()
    text = clean_completion(extract_completion(full_text, full_prompt))
    return text if text else "[No continuation generated]"


@torch.no_grad()
def generate_tl_steered(prompt: str, feature_idx: int, strength: float,
                        max_tokens: int) -> str:
    ensure_loaded()
    feature_idx = require_valid_feature_idx(feature_idx)

    full_prompt = model_prompt(prompt, "none")
    tokens = gpt2_tl.to_tokens(full_prompt)
    eos_token_id = gpt2_tl.tokenizer.eos_token_id
    steer_vec = sae.W_dec[feature_idx].detach().clone().float()

    def hook_fn(resid, hook=None):
        resid[:, -1, :] += (strength * steer_vec).to(resid.dtype)
        return resid

    for _ in range(int(max_tokens)):
        if strength != 0:
            logits = gpt2_tl.run_with_hooks(tokens, fwd_hooks=[(HOOK, hook_fn)])
        else:
            logits = gpt2_tl(tokens)

        next_logits = logits[0, -1].float()
        for token_id in set(tokens[0].tolist()):
            next_logits[token_id] = (
                next_logits[token_id] / 1.2
                if next_logits[token_id] > 0
                else next_logits[token_id] * 1.2
            )

        next_logits = next_logits / 0.85
        top_vals, top_idx = next_logits.topk(50)
        probs = torch.softmax(top_vals, dim=-1)
        cum = probs.cumsum(dim=-1)
        probs[cum - probs > 0.9] = 0.0
        probs = probs / probs.sum()
        chosen = top_idx[torch.multinomial(probs, 1)].reshape(1, 1)

        if chosen.item() == eos_token_id:
            break
        tokens = torch.cat([tokens, chosen], dim=1)

    full_text = gpt2_tl.to_string(tokens[0])
    return clean_completion(extract_completion(full_text, full_prompt))


@torch.no_grad()
def get_activations(text: str):
    ensure_loaded()
    text = text.strip() or " "
    toks = gpt2_tl.to_tokens(text)
    _, cache = gpt2_tl.run_with_cache(toks, names_filter=[HOOK])
    resid = cache[HOOK]
    acts = sae.encode(resid.float())
    if isinstance(acts, tuple):
        acts = acts[0]
    while acts.dim() > 2:
        acts = acts[0]
    tok_strs = gpt2_tl.to_str_tokens(toks[0])
    del cache
    cleanup_memory()
    return acts, tok_strs


def compute_steering_score(base_acts, steered_acts, feature_idx):
    feature_idx = int(feature_idx)
    b_val = base_acts[:, feature_idx].mean().item()
    s_val = steered_acts[:, feature_idx].mean().item()
    delta = s_val - b_val
    b_mean = base_acts.float().mean(0)
    s_mean = steered_acts.float().mean(0)
    cos = torch.nn.functional.cosine_similarity(
        b_mean.unsqueeze(0), s_mean.unsqueeze(0)
    ).item()
    return {
        "baseline_act": round(b_val, 5),
        "steered_act": round(s_val, 5),
        "delta": round(delta, 5),
        "cosine_sim": round(cos, 5),
        "divergence": round(1 - cos, 6),
    }


def heatmap_chart(acts, tok_strs, top_k=12):
    mean_acts = acts.float().mean(0)
    vals, idxs = mean_acts.topk(top_k)
    heat = acts[:, idxs].cpu().float().numpy()
    fig, ax = plt.subplots(figsize=(max(6, len(tok_strs) * 0.42), 4))
    image = ax.imshow(heat.T, aspect="auto", cmap="Blues")
    ax.set_yticks(range(top_k))
    ax.set_yticklabels([f"#{idxs[i].item()}" for i in range(top_k)], fontsize=8)
    ax.set_xticks(range(len(tok_strs)))
    ax.set_xticklabels(tok_strs, rotation=55, ha="right", fontsize=7)
    ax.set_title("Feature x Token Heatmap", fontsize=11)
    plt.colorbar(image, ax=ax, shrink=0.8)
    style_ax(ax)
    plt.tight_layout()
    return fig


def top_features_bar(acts, top_k=20):
    mean_acts = acts.float().mean(0)
    vals, idxs = mean_acts.topk(top_k)
    fig, ax = plt.subplots(figsize=(9, max(3.5, top_k * 0.28)))
    colors = plt.cm.Blues(np.linspace(0.35, 0.9, top_k))[::-1]
    ax.barh(range(top_k), vals.cpu().numpy()[::-1], color=colors, edgecolor="white")
    ax.set_yticks(range(top_k))
    ax.set_yticklabels([f"#{i}" for i in idxs.cpu().numpy()[::-1]], fontsize=8)
    ax.set_xlabel("Mean activation")
    ax.set_title(f"Top {top_k} active features", fontsize=11)
    style_ax(ax)
    plt.tight_layout()
    return fig


def compare(prompt, concept, feature_idx, strength, max_tokens):
    try:
        ensure_loaded()
        feature_idx = require_valid_feature_idx(feature_idx)

        base_hf = generate_finetuned(prompt, "none", max_tokens)
        ft_out = generate_finetuned(prompt, concept, max_tokens)
        tl_out = generate_tl_steered(prompt, feature_idx, float(strength), max_tokens)

        base_text = scored_text(prompt, base_hf)[:400]
        ft_text = scored_text(prompt, ft_out)[:400]
        tl_text = scored_text(prompt, tl_out)[:400]

        b_acts, _ = get_activations(base_text)
        f_acts, _ = get_activations(ft_text)
        s_acts, _ = get_activations(tl_text)

        ft_metrics = compute_steering_score(b_acts, f_acts, feature_idx)
        sae_metrics = compute_steering_score(b_acts, s_acts, feature_idx)

        report = (
            "INTROSPECTION SCORE REPORT\n"
            "========================================\n"
            f"Prompt   : {prompt[:70]}\n"
            f"Concept  : {concept} -> {CONCEPT_TAGS.get(concept, '')}\n"
            f"Feature  : #{feature_idx}\n"
            f"Strength : {float(strength):.1f}\n\n"
            "Answer quality checks\n"
            "  OK    = coherent enough for this small GPT-2 audit\n"
            "  CHECK = likely junk, too short, repetitive, or missing concept words\n"
            f"  {quality_line('Baseline', base_hf, 'none')}\n"
            f"  {quality_line('Fine-tuned', ft_out, concept)}\n"
            f"  {quality_line('SAE', tl_out, concept)}\n\n"
            "Tag-based steering\n"
            f"  Baseline act : {ft_metrics['baseline_act']:.5f}\n"
            f"  Tagged act   : {ft_metrics['steered_act']:.5f}\n"
            f"  Delta        : {ft_metrics['delta']:+.5f}\n"
            f"  Cosine sim   : {ft_metrics['cosine_sim']:.5f}\n"
            f"  Divergence   : {ft_metrics['divergence']:.6f}\n\n"
            "SAE activation steering\n"
            f"  Baseline act : {sae_metrics['baseline_act']:.5f}\n"
            f"  Steered act  : {sae_metrics['steered_act']:.5f}\n"
            f"  Delta        : {sae_metrics['delta']:+.5f}\n"
            f"  Cosine sim   : {sae_metrics['cosine_sim']:.5f}\n"
            f"  Divergence   : {sae_metrics['divergence']:.6f}\n"
        )

        if abs(sae_metrics["delta"]) > 0.05:
            report += "\n\nVerdict: SAE steering shows a strong causal effect."
        elif abs(sae_metrics["delta"]) > 0.01:
            report += "\n\nVerdict: SAE steering is mild. Try a higher alpha."
        else:
            report += "\n\nVerdict: SAE steering is weak. Find a better feature in Tab 2."

        fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
        plot_specs = [
            ("Tag-based", ft_metrics),
            ("SAE steering", sae_metrics),
        ]
        for ax, (title, metrics) in zip(axes, plot_specs):
            vals = [metrics["baseline_act"], metrics["steered_act"]]
            labels = ["Baseline", "Steered"]
            ax.bar(labels, vals, color=[C_BLUE, C_ORANGE], width=0.4, edgecolor="white")
            ax.set_title(f"Feature #{feature_idx} - {title}", fontsize=10)
            for i, value in enumerate(vals):
                ax.text(
                    i,
                    value + max(abs(vals[0]), abs(vals[1]), 0.001) * 0.05,
                    f"{value:.4f}",
                    ha="center",
                    fontsize=8,
                    color=C_GREY,
                )
            style_ax(ax)
        plt.tight_layout()

        return base_hf, ft_out, tl_out, report, fig
    except Exception as e:
        return "", "", "", f"Error: {e}", None


def find_features(concept_text, neutral_text, top_k):
    try:
        ensure_loaded()
        top_k = int(top_k)

        concept_acts, _ = get_activations(concept_text)
        neutral_acts, _ = get_activations(neutral_text)
        diff = concept_acts.float().mean(0) - neutral_acts.float().mean(0)
        vals, idxs = diff.topk(top_k)

        fig, ax = plt.subplots(figsize=(9, max(3.5, top_k * 0.3)))
        colors = [C_BLUE if v > 0 else C_ORANGE for v in vals.cpu().numpy()[::-1]]
        ax.barh(range(top_k), vals.cpu().numpy()[::-1], color=colors, edgecolor="white")
        ax.set_yticks(range(top_k))
        ax.set_yticklabels([f"#{i}" for i in idxs.cpu().numpy()[::-1]], fontsize=9)
        ax.set_xlabel("Activation difference (concept - neutral)")
        ax.set_title("GPT-2 SAE features for your concept", fontsize=11)
        ax.axvline(0, color=C_GREY, ls="--", alpha=0.4)
        style_ax(ax)
        plt.tight_layout()

        lines = [
            "DISCOVERED FEATURE IDS",
            "==============================",
            "Rank | Feature | Delta",
            "------------------------------",
        ]
        for rank, (idx, val) in enumerate(zip(idxs.cpu().numpy(), vals.cpu().numpy()), start=1):
            lines.append(f"{rank:>4} | #{idx:<6} | {val:+.4f}")
        lines.append("------------------------------")
        lines.append("Copy a top feature ID into Tab 1 or Tab 4.")

        return fig, "\n".join(lines)
    except Exception as e:
        return None, f"Error: {e}"


def introspect(text, top_k):
    try:
        ensure_loaded()
        top_k = int(top_k)
        acts, tok_strs = get_activations(text)
        bar_fig = top_features_bar(acts, top_k)
        heat_fig = heatmap_chart(acts, tok_strs, min(top_k, 12))

        vals, idxs = acts.float().mean(0).topk(top_k)
        lines = ["Feature | Mean activation", "------------------------"]
        for idx, val in zip(idxs.cpu().numpy(), vals.cpu().numpy()):
            lines.append(f"#{idx:>5} | {val:.5f}")
        return bar_fig, heat_fig, "\n".join(lines)
    except Exception as e:
        return None, None, f"Error: {e}"


def sweep(prompt, feature_idx, min_a, max_a, steps, max_tokens, concept):
    try:
        ensure_loaded()
        feature_idx = require_valid_feature_idx(feature_idx)
        steps = int(steps)
        alphas = np.linspace(float(min_a), float(max_a), steps).tolist()

        act_vals = []
        log_lines = []

        ft_text = generate_finetuned(prompt, concept, int(max_tokens))
        ft_full = scored_text(prompt, ft_text)[:400]
        ft_acts, _ = get_activations(ft_full)
        ft_val = ft_acts[:, feature_idx].mean().item()
        ft_act_vals = [ft_val for _ in alphas]

        for alpha in alphas:
            tl_text = generate_tl_steered(prompt, feature_idx, alpha, int(max_tokens))
            tl_full = scored_text(prompt, tl_text)[:400]
            tl_acts, _ = get_activations(tl_full)
            tl_val = tl_acts[:, feature_idx].mean().item()
            act_vals.append(tl_val)

            log_lines.append("=" * 52)
            log_lines.append(
                f"alpha = {alpha:5.1f} | SAE act = {tl_val:.4f} | FT act = {ft_val:.4f}"
            )
            log_lines.append("-" * 52)
            log_lines.append(f"SAE: {tl_text[:150]}")
            log_lines.append(f"FT : {ft_text[:150]}")
            log_lines.append("")

        arr_a = np.array(alphas, dtype=float)
        arr_v = np.array(act_vals, dtype=float)

        if len(arr_a) > 1 and np.std(arr_v) > 1e-8:
            from scipy import stats as scipy_stats

            cvs, pval = scipy_stats.pearsonr(arr_a, arr_v)
        else:
            cvs, pval = 0.0, 1.0

        if cvs > 0.7:
            interp = "STRONG causal grounding"
        elif cvs > 0.4:
            interp = "MODERATE grounding"
        elif cvs > 0.2:
            interp = "WEAK grounding"
        else:
            interp = "NO causal grounding"

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(
            alphas,
            act_vals,
            "o-",
            color=C_BLUE,
            lw=2.5,
            ms=8,
            markeredgecolor="white",
            label="SAE steered",
        )
        ax.plot(
            alphas,
            ft_act_vals,
            "s--",
            color=C_PURPLE,
            lw=1.5,
            ms=7,
            markeredgecolor="white",
            label=f"Fine-tuned ({CONCEPT_TAGS.get(concept, '') or 'no tag'})",
        )
        ax.fill_between(alphas, act_vals, alpha=0.1, color=C_BLUE)

        if np.std(arr_a) > 0 and np.std(arr_v) > 1e-8:
            trend = np.poly1d(np.polyfit(arr_a, arr_v, 1))(arr_a)
            ax.plot(alphas, trend, "--", color=C_ORANGE, lw=1.5, label=f"Trend (CVS={cvs:.3f})")

        ax.set_xlabel("Steering strength (alpha)", fontsize=12)
        ax.set_ylabel(f"Feature #{feature_idx} activation", fontsize=12)
        ax.set_title("Introspection Curve - SAE vs Fine-tuned", fontsize=13)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.2)
        ax.annotate(
            f"CVS = {cvs:.3f}\np = {pval:.4f}\n{interp}",
            xy=(0.97, 0.95),
            xycoords="axes fraction",
            ha="right",
            va="top",
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#E3F2FD", edgecolor=C_BLUE, alpha=0.9),
        )
        style_ax(ax)
        plt.tight_layout()

        log = f"CVS = {cvs:.4f}  p = {pval:.5f}  ({interp})\n" + "\n".join(log_lines)
        return fig, log
    except Exception as e:
        return None, f"Error: {e}"


theme = gr.themes.Default(
    primary_hue=gr.themes.colors.blue,
    secondary_hue=gr.themes.colors.indigo,
    neutral_hue=gr.themes.colors.slate,
)

with gr.Blocks(title="GPT-2 Introspection Auditor", theme=theme) as app:
    gr.Markdown(
        "# GPT-2 Introspection Auditor - Fine-tuned Edition\n"
        "Fine-tuned model with concept tags plus SAE activation steering and CVS scoring."
    )

    with gr.Row():
        load_btn = gr.Button("Load All Models", variant="primary", scale=1)
        status = gr.Textbox(label="Status", lines=6, scale=3, interactive=False)
    load_btn.click(load_all, outputs=status)

    with gr.Tabs():
        with gr.Tab("1. Compare"):
            gr.Markdown(
                "Generate three outputs side by side:\n"
                "- Baseline (no tag)\n"
                "- Fine-tuned (concept tag)\n"
                "- SAE-steered (activation steering)\n"
                "Find a feature ID in Tab 2 first."
            )
            c_prompt = gr.Textbox(
                label="Prompt",
                value="Are you uncertain about this answer?",
                lines=2,
            )
            with gr.Row():
                c_concept = gr.Dropdown(
                    list(CONCEPT_TAGS.keys()),
                    label="Concept",
                    value="confusion",
                )
                c_feat = gr.Number(label="Feature ID", value=0, precision=0)
                c_str = gr.Slider(0, 60, value=15, step=1, label="SAE Strength")
                c_tok = gr.Slider(20, 150, value=60, step=5, label="Max Tokens")
            c_btn = gr.Button("Generate All and Score", variant="primary")
            with gr.Row():
                c_base = gr.Textbox(label="Baseline", lines=5)
                c_ft = gr.Textbox(label="Fine-tuned", lines=5)
                c_sae = gr.Textbox(label="SAE-steered", lines=5)
            c_score = gr.Textbox(label="Score Report", lines=18)
            c_chart = gr.Plot(label="Activation Comparison")
            c_btn.click(
                compare,
                [c_prompt, c_concept, c_feat, c_str, c_tok],
                [c_base, c_ft, c_sae, c_score, c_chart],
            )

        with gr.Tab("2. Find Features"):
            gr.Markdown(
                "Compare concept text against neutral text to discover useful SAE features."
            )
            with gr.Row():
                f_concept = gr.Textbox(
                    label="Concept Text",
                    value=(
                        "I am confused and uncertain. Nothing makes sense. "
                        "I do not understand what is happening here at all."
                    ),
                    lines=3,
                )
                f_neutral = gr.Textbox(
                    label="Neutral Text",
                    value=(
                        "The weather is nice today. The sky is blue. "
                        "I went for a walk in the park this morning."
                    ),
                    lines=3,
                )
            f_topk = gr.Slider(5, 25, value=12, step=1, label="Top-K")
            f_btn = gr.Button("Discover Feature IDs", variant="primary")
            with gr.Row():
                f_plot = gr.Plot(label="Feature Differences")
                f_text = gr.Textbox(label="Results", lines=16)
            f_btn.click(find_features, [f_concept, f_neutral, f_topk], [f_plot, f_text])

        with gr.Tab("3. Introspect"):
            gr.Markdown("Analyze any text and inspect the most active SAE features.")
            i_text = gr.Textbox(
                label="Text to Analyze",
                value="I feel quite uncertain and confused about this topic.",
                lines=2,
            )
            i_topk = gr.Slider(5, 30, value=15, step=1, label="Top-K Features")
            i_btn = gr.Button("Analyze", variant="primary")
            i_bar = gr.Plot(label="Top Features")
            i_heat = gr.Plot(label="Feature x Token Heatmap")
            i_tbl = gr.Textbox(label="Feature Table", lines=12)
            i_btn.click(introspect, [i_text, i_topk], [i_bar, i_heat, i_tbl])

        with gr.Tab("4. Sweep + CVS"):
            gr.Markdown(
                "Sweep SAE steering strength across a range and compute the CVS score."
            )
            sw_prompt = gr.Textbox(
                label="Prompt",
                value="Describe how certain you are about your answer.",
                lines=2,
            )
            with gr.Row():
                sw_feat = gr.Number(label="Feature ID", value=0, precision=0)
                sw_concept = gr.Dropdown(
                    list(CONCEPT_TAGS.keys()),
                    label="Concept",
                    value="confusion",
                )
                sw_min = gr.Number(label="Min alpha", value=0)
                sw_max = gr.Number(label="Max alpha", value=30)
                sw_steps = gr.Slider(3, 10, value=5, step=1, label="Steps")
                sw_tok = gr.Slider(10, 100, value=40, step=5, label="Max Tokens")
            sw_btn = gr.Button("Run Sweep and CVS", variant="primary")
            sw_plot = gr.Plot(label="Introspection Curve")
            sw_log = gr.Textbox(label="Outputs at Each Strength", lines=20)
            sw_btn.click(
                sweep,
                [sw_prompt, sw_feat, sw_min, sw_max, sw_steps, sw_tok, sw_concept],
                [sw_plot, sw_log],
            )

    gr.Markdown(
        "<center style='color:#90a4ae;font-size:.8em;margin-top:12px'>"
        "GPT-2 Small · LoRA · Layer 6 · SAE features · TransformerLens + SAE Lens + PEFT + Gradio"
        "</center>"
    )


if __name__ == "__main__":
    app.launch()
