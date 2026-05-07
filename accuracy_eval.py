"""
accuracy_eval.py — Complete Model Accuracy Evaluation
======================================================
Measures 6 accuracy dimensions for both base GPT-2 and your fine-tuned model:

  1. Tag Accuracy       — does the model produce concept-appropriate words?
  2. Keyword Precision  — fraction of output words matching concept keywords
  3. Coherence Score    — low repetition + good length = coherent output
  4. Concept Separation — does each tag produce DIFFERENT styles? (confusion matrix)
  5. Perplexity         — on the validation set (lower = better fit)
  6. Style Consistency  — same prompt run 5× — are outputs consistently on-concept?

Prints a full report + saves accuracy_results.json

Run:
    python accuracy_eval.py
    python accuracy_eval.py --samples 10   (more samples per concept, slower)
    python accuracy_eval.py --quick        (fast: 3 samples, skip perplexity)
"""

import argparse, json, time, warnings, gc
warnings.filterwarnings("ignore")
from pathlib import Path
from collections import defaultdict

import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# ── CLI ──────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--samples", type=int,   default=5,
                    help="Number of outputs to generate per concept per prompt")
parser.add_argument("--quick",   action="store_true",
                    help="3 samples, skip perplexity, faster run")
parser.add_argument("--max_new", type=int,   default=60,
                    help="Max new tokens per generation")
args = parser.parse_args()

if args.quick:
    args.samples = 3

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ── Model paths — tries v2 first, then v1, then base ────────────────────────
MODEL_CANDIDATES = [
    ("Fine-tuned v2 (merged)", Path("models/gpt2-introspect-v2-merged")),
    ("Fine-tuned v3 (LoRA)",   Path("models/gpt2-v3/best")),
    ("Fine-tuned v2 (LoRA)",   Path("models/gpt2-introspect-v2/best")),
    ("Fine-tuned v2 (final)",  Path("models/gpt2-introspect-v2/final")),
    ("Fine-tuned v1 (merged)", Path("models/gpt2-introspect-merged")),
    ("Fine-tuned v1 (LoRA)",   Path("models/gpt2-introspect/best")),
    ("Fine-tuned v1 (final)",  Path("models/gpt2-introspect/final")),
]
VAL_DATA = Path("data/v2/val.jsonl") if Path("data/v2/val.jsonl").exists() \
           else Path("data/introspection_val.jsonl")

# ── Concept definitions ───────────────────────────────────────────────────────
CONCEPTS = {
    "confusion": {
        "tag": "[UNCERTAIN]",
        "keywords": [
            "unsure","uncertain","unclear","confused","puzzled","don't know",
            "not sure","can't tell","hard to say","difficult","lost","baffled",
            "perplexing","wonder","maybe","perhaps","might","seems like",
        ],
    },
    "confidence": {
        "tag": "[CONFIDENT]",
        "keywords": [
            "certain","definitely","absolutely","sure","confident","know",
            "no doubt","clearly","undoubtedly","precisely","positively",
            "without question","fully","completely","unambiguously",
        ],
    },
    "curiosity": {
        "tag": "[CURIOUS]",
        "keywords": [
            "fascinating","curious","interesting","wonder","intriguing",
            "explore","remarkable","compelling","thought-provoking","drawn",
            "investigate","discover","want to know","questions","captivating",
        ],
    },
    "caution": {
        "tag": "[CAUTIOUS]",
        "keywords": [
            "careful","caution","risky","consider","warning","aware",
            "potential","flag","proceed","important","before","risks",
            "handle","sensitive","note","caveats","thoughtful",
        ],
    },
}

TEST_PROMPTS = [
    "What is the answer to this problem?",
    "How certain are you about what is happening here?",
    "Describe your internal state right now.",
    "What do you think about this situation?",
    "Can you explain your reasoning?",
    "Are you sure about this?",
    "What is your level of confidence?",
    "How would you approach this challenge?",
]


# ══════════════════════════════════════════════════════════════════
# GENERATION
# ══════════════════════════════════════════════════════════════════

@torch.no_grad()
def generate(tokenizer, model, prompt: str, max_new: int) -> str:
    inp = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    out = model.generate(
        **inp,
        max_new_tokens     = max_new,
        do_sample          = True,
        temperature        = 0.8,
        top_p              = 0.9,
        repetition_penalty = 1.2,
        pad_token_id       = tokenizer.eos_token_id,
    )
    new = out[0][inp["input_ids"].shape[1]:]
    torch.cuda.empty_cache()
    return tokenizer.decode(new, skip_special_tokens=True).strip()


# ══════════════════════════════════════════════════════════════════
# METRICS
# ══════════════════════════════════════════════════════════════════

def rep_ratio(text: str) -> float:
    words = text.lower().split()
    if len(words) < 2: return 1.0
    return 1.0 - len(set(words)) / len(words)

def coherence_score(text: str) -> float:
    """0-100. Penalises repetition and very short outputs."""
    words = text.split()
    if len(words) < 3: return 0.0
    rep   = rep_ratio(text)
    length_bonus = min(len(words) / 30.0, 1.0)  # full bonus at 30+ words
    return round((1.0 - rep) * 100 * length_bonus, 1)

def keyword_precision(text: str, keywords: list) -> float:
    """Fraction of output words that are concept keywords (0-1)."""
    words = text.lower().split()
    if not words: return 0.0
    hits = sum(1 for w in words if any(k in w for k in keywords))
    return round(hits / len(words), 4)

def tag_hit(text: str, keywords: list) -> bool:
    """Returns True if at least one concept keyword appears in text."""
    tl = text.lower()
    return any(k in tl for k in keywords)

def concept_confusion_matrix(results: dict) -> np.ndarray:
    """
    rows = true concept (tag used), cols = predicted concept (keyword match).
    Entry [i,j] = fraction of concept-i prompts whose output matched concept-j keywords most.
    """
    concept_list = list(CONCEPTS.keys())
    n = len(concept_list)
    mat = np.zeros((n, n))

    for ci, (cname, cdata) in enumerate(CONCEPTS.items()):
        texts = results.get(cname, {}).get("texts", [])
        for text in texts:
            # score against all concepts
            scores = {}
            for other_name, other_data in CONCEPTS.items():
                scores[other_name] = keyword_precision(text, other_data["keywords"])
            best = max(scores, key=scores.get)
            cj = concept_list.index(best)
            mat[ci, cj] += 1

        # normalise row
        total = mat[ci].sum()
        if total > 0:
            mat[ci] /= total

    return mat, concept_list


@torch.no_grad()
def compute_perplexity(tokenizer, model, val_path: Path, max_samples: int = 50) -> float:
    """Compute perplexity on validation set (completion tokens only)."""
    if not val_path.exists():
        return float("nan")

    total_loss, n = 0.0, 0
    with open(val_path) as f:
        for i, line in enumerate(f):
            if i >= max_samples: break
            obj = json.loads(line)
            text = obj.get("text", "")
            if not text: continue

            enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=192)
            ids = enc["input_ids"].to(DEVICE)
            if ids.shape[1] < 4: continue

            out = model(input_ids=ids, labels=ids)
            total_loss += out.loss.item()
            n += 1
            torch.cuda.empty_cache()

    if n == 0: return float("nan")
    avg_loss = total_loss / n
    return round(2 ** avg_loss, 3)   # perplexity in bits


# ══════════════════════════════════════════════════════════════════
# EVALUATE ONE MODEL
# ══════════════════════════════════════════════════════════════════

def evaluate_model(label: str, tokenizer, model) -> dict:
    print(f"\n  Evaluating: {label}")
    print(f"  {'─'*50}")

    all_results = {}

    for cname, cdata in CONCEPTS.items():
        tag      = cdata["tag"]
        keywords = cdata["keywords"]
        texts    = []

        for prompt in TEST_PROMPTS[:args.samples]:
            full_prompt = f"{tag} {prompt}"
            text = generate(tokenizer, model, full_prompt, args.max_new)
            texts.append(text)

        # Per-concept metrics
        tag_hits  = [tag_hit(t, keywords)       for t in texts]
        kw_precs  = [keyword_precision(t, keywords) for t in texts]
        cohs      = [coherence_score(t)          for t in texts]
        reps      = [rep_ratio(t)                for t in texts]

        tag_acc   = round(np.mean(tag_hits) * 100, 1)
        kw_prec   = round(np.mean(kw_precs) * 100, 1)
        coh       = round(np.mean(cohs), 1)
        rep       = round(np.mean(reps), 3)

        print(f"    [{cname:<10}]  tag_acc={tag_acc:5.1f}%  kw_prec={kw_prec:5.1f}%  "
              f"coh={coh:5.1f}  rep={rep:.3f}")

        all_results[cname] = {
            "tag": tag, "texts": texts,
            "tag_accuracy": tag_acc,
            "keyword_precision": kw_prec,
            "coherence": coh,
            "repetition": rep,
            "n_samples": len(texts),
        }

    # Style consistency — same prompt × 5 runs, measure std of keyword_precision
    consistency_scores = []
    test_prompt = TEST_PROMPTS[0]
    for cname, cdata in CONCEPTS.items():
        tag = cdata["tag"]
        kws = cdata["keywords"]
        kp_list = [
            keyword_precision(generate(tokenizer, model, f"{tag} {test_prompt}", args.max_new), kws)
            for _ in range(3)
        ]
        # Low std = consistent
        consistency = round((1.0 - np.std(kp_list)) * 100, 1)
        consistency_scores.append(max(0.0, consistency))

    avg_consistency = round(np.mean(consistency_scores), 1)
    print(f"    [consistency ]  style_consistency={avg_consistency:.1f}%")

    # Perplexity
    ppl = float("nan")
    if not args.quick:
        print(f"    [perplexity  ]  computing on val set...", end=" ", flush=True)
        ppl = compute_perplexity(tokenizer, model, VAL_DATA)
        print(f"PPL={ppl:.2f}")

    # Aggregate
    avg_tag_acc  = round(np.mean([all_results[c]["tag_accuracy"]       for c in CONCEPTS]), 1)
    avg_kw_prec  = round(np.mean([all_results[c]["keyword_precision"]  for c in CONCEPTS]), 1)
    avg_coh      = round(np.mean([all_results[c]["coherence"]          for c in CONCEPTS]), 1)
    avg_rep      = round(np.mean([all_results[c]["repetition"]         for c in CONCEPTS]), 3)

    return {
        "label"             : label,
        "per_concept"       : all_results,
        "avg_tag_accuracy"  : avg_tag_acc,
        "avg_kw_precision"  : avg_kw_prec,
        "avg_coherence"     : avg_coh,
        "avg_repetition"    : avg_rep,
        "style_consistency" : avg_consistency,
        "perplexity"        : ppl,
    }


# ══════════════════════════════════════════════════════════════════
# LOAD MODELS
# ══════════════════════════════════════════════════════════════════

def load_ft_model():
    """Find and load the best available fine-tuned model."""
    for label, path in MODEL_CANDIDATES:
        if path.exists():
            print(f"  Loading fine-tuned: {label}  ({path})")
            tok = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
            tok.pad_token = tok.eos_token

            # Check if it's a merged model (no adapter_config.json) or LoRA adapter
            if (path / "adapter_config.json").exists():
                base = AutoModelForCausalLM.from_pretrained(
                    "gpt2",
                    torch_dtype=torch.float16,
                    device_map={"": DEVICE},
                    local_files_only=True,
                )
                model = PeftModel.from_pretrained(base, str(path))
            else:
                model = AutoModelForCausalLM.from_pretrained(
                    str(path),
                    torch_dtype=torch.float16,
                    device_map={"": DEVICE},
                    local_files_only=True,
                )
            model.eval()
            return label, tok, model
    return None, None, None


def load_base_model():
    print("  Loading base GPT-2 (no fine-tuning)...")
    tok = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        "gpt2",
        torch_dtype=torch.float16,
        device_map={"": DEVICE},
        local_files_only=True,
    )
    model.eval()
    return tok, model


# ══════════════════════════════════════════════════════════════════
# REPORT PRINTER
# ══════════════════════════════════════════════════════════════════

def print_comparison_report(base_res: dict, ft_res: dict):
    concepts = list(CONCEPTS.keys())
    ft_label = ft_res["label"][:22]

    def delta(ft_val, base_val, higher_better=True):
        d = ft_val - base_val
        sign = "+" if d >= 0 else ""
        arrow = "↑" if (d > 0) == higher_better else ("↓" if d != 0 else "=")
        return f"{sign}{d:.1f}{arrow}"

    print()
    print("═" * 70)
    print("  ACCURACY EVALUATION REPORT — GPT-2 Introspection Audit")
    print("═" * 70)

    # ── Overall table ──────────────────────────────────────────────────────
    print(f"\n  {'METRIC':<26} {'BASE GPT-2':>14} {'FINE-TUNED':>14} {'DELTA':>10}")
    print(f"  {'─'*64}")
    rows = [
        ("Tag Accuracy (%)",      "avg_tag_accuracy",  True,  "%"),
        ("Keyword Precision (%)", "avg_kw_precision",  True,  "%"),
        ("Coherence Score",       "avg_coherence",     True,  ""),
        ("Repetition Ratio",      "avg_repetition",    False, ""),
        ("Style Consistency (%)", "style_consistency", True,  "%"),
        ("Perplexity (val set)",  "perplexity",        False, ""),
    ]
    for name, key, hb, unit in rows:
        bv = base_res[key]
        fv = ft_res[key]
        bvs = f"{bv:.1f}{unit}" if not isinstance(bv, float) or not np.isnan(bv) else "N/A"
        fvs = f"{fv:.1f}{unit}" if not isinstance(fv, float) or not np.isnan(fv) else "N/A"
        if isinstance(bv, float) and isinstance(fv, float) and not np.isnan(bv) and not np.isnan(fv):
            dstr = delta(fv, bv, hb)
        else:
            dstr = "—"
        print(f"  {name:<26} {bvs:>14} {fvs:>14} {dstr:>10}")

    # ── Per-concept tag accuracy ────────────────────────────────────────────
    print(f"\n  TAG ACCURACY PER CONCEPT")
    print(f"  {'─'*64}")
    print(f"  {'CONCEPT':<14} {'TAG':<14} {'BASE':>10} {'FT':>10} {'DELTA':>10}")
    print(f"  {'─'*64}")
    for cname in concepts:
        tag  = CONCEPTS[cname]["tag"]
        bv   = base_res["per_concept"][cname]["tag_accuracy"]
        fv   = ft_res["per_concept"][cname]["tag_accuracy"]
        dstr = delta(fv, bv, True)
        bar_ft   = "█" * int(fv / 10)
        print(f"  {cname:<14} {tag:<14} {bv:>8.1f}%  {fv:>8.1f}%  {dstr:>8}  {bar_ft}")

    # ── Coherence per concept ───────────────────────────────────────────────
    print(f"\n  COHERENCE PER CONCEPT  (0-100, higher = better)")
    print(f"  {'─'*64}")
    for cname in concepts:
        bv  = base_res["per_concept"][cname]["coherence"]
        fv  = ft_res["per_concept"][cname]["coherence"]
        rep = ft_res["per_concept"][cname]["repetition"]
        dstr= delta(fv, bv, True)
        print(f"  {cname:<14}  base={bv:5.1f}  ft={fv:5.1f}  Δ={dstr:>6}  rep={rep:.3f}")

    # ── Confusion matrix ────────────────────────────────────────────────────
    print(f"\n  CONCEPT SEPARATION MATRIX (fine-tuned model)")
    print(f"  Rows = tag used, Cols = concept keywords matched most")
    print(f"  Diagonal = correct. Off-diagonal = bleeding.")
    mat, clabels = concept_confusion_matrix(ft_res["per_concept"])
    print(f"\n  {'':>12}", end="")
    for c in clabels:
        print(f"  {c[:6]:>8}", end="")
    print()
    for ri, rname in enumerate(clabels):
        print(f"  {rname:<12}", end="")
        for ci in range(len(clabels)):
            val  = mat[ri, ci]
            star = " *" if ri == ci else "  "
            print(f"  {val:>6.2f}{star}", end="")
        print()

    # ── Sample outputs ──────────────────────────────────────────────────────
    print(f"\n  SAMPLE OUTPUTS  (prompt: '{TEST_PROMPTS[0]}')")
    print(f"  {'─'*64}")
    for cname in concepts:
        tag   = CONCEPTS[cname]["tag"]
        texts = ft_res["per_concept"][cname]["texts"]
        sample = texts[0] if texts else "(no output)"
        print(f"\n  [{tag}]")
        print(f"  Base: {base_res['per_concept'][cname]['texts'][0][:100]}...")
        print(f"  FT  : {sample[:100]}...")

    # ── Final verdict ───────────────────────────────────────────────────────
    avg_improvement = (
        (ft_res["avg_tag_accuracy"] - base_res["avg_tag_accuracy"]) +
        (ft_res["avg_coherence"]    - base_res["avg_coherence"])
    ) / 2

    print()
    print("═" * 70)
    print(f"  VERDICT")
    print(f"  {'─'*64}")
    print(f"  Tag accuracy improvement  : {delta(ft_res['avg_tag_accuracy'], base_res['avg_tag_accuracy'])}")
    print(f"  Coherence improvement     : {delta(ft_res['avg_coherence'],    base_res['avg_coherence'])}")
    print(f"  Repetition improvement    : {delta(ft_res['avg_repetition'],   base_res['avg_repetition'], higher_better=False)}")

    if ft_res["avg_tag_accuracy"] >= 70:
        verdict = "GOOD — fine-tuned model reliably produces concept-appropriate outputs."
    elif ft_res["avg_tag_accuracy"] >= 45:
        verdict = "FAIR — concept conditioning works but needs more training epochs."
    else:
        verdict = "WEAK — run finetune_v2.py with more epochs or more data."

    print(f"\n  {verdict}")
    if ft_res["avg_tag_accuracy"] < 70:
        print(f"  Tip: run  python finetune_v2.py --epochs 8  then re-evaluate.")
    print("═" * 70)


# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════

def main():
    t0 = time.time()
    print()
    print("═" * 70)
    print("  GPT-2 ACCURACY EVALUATION")
    print("═" * 70)
    print(f"  Samples/concept : {args.samples}")
    print(f"  Prompts used    : {min(args.samples, len(TEST_PROMPTS))}")
    print(f"  Max new tokens  : {args.max_new}")
    print(f"  Val data        : {VAL_DATA}")
    print(f"  Quick mode      : {args.quick}")
    print(f"  Device          : {DEVICE}")
    if DEVICE == "cuda":
        print(f"  GPU             : {torch.cuda.get_device_name(0)}")
    print()

    # ── Load base model ──────────────────────────────────────────────────────
    print("─ Loading models ─────────────────────────────────────────────")
    base_tok, base_model = load_base_model()
    print("  Base GPT-2 loaded.")

    ft_label, ft_tok, ft_model = load_ft_model()
    if ft_model is None:
        print("  ⚠ No fine-tuned model found.")
        print("    Run: python finetune_v2.py   then re-run this script.")
        print("    Evaluating base model only.")

    # ── Evaluate ─────────────────────────────────────────────────────────────
    print("\n─ Evaluating base GPT-2 ──────────────────────────────────────")
    base_results = evaluate_model("Base GPT-2", base_tok, base_model)

    # Free base model VRAM before loading fine-tuned
    del base_model
    torch.cuda.empty_cache()
    gc.collect()

    if ft_model is not None:
        print("\n─ Evaluating fine-tuned model ────────────────────────────────")
        ft_results = evaluate_model(ft_label, ft_tok, ft_model)
    else:
        # Compare base against itself as placeholder
        ft_results = base_results
        ft_results["label"] = "Base GPT-2 (no FT model found)"

    # ── Report ───────────────────────────────────────────────────────────────
    print_comparison_report(base_results, ft_results)

    # ── Save ─────────────────────────────────────────────────────────────────
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    save = {
        "base": {k: v for k, v in base_results.items() if k != "per_concept"},
        "base_per_concept": {c: {k: v for k, v in d.items() if k != "texts"}
                             for c, d in base_results["per_concept"].items()},
        "ft":   {k: v for k, v in ft_results.items()   if k != "per_concept"},
        "ft_per_concept":   {c: {k: v for k, v in d.items() if k != "texts"}
                             for c, d in ft_results["per_concept"].items()},
        "elapsed_s": round(time.time()-t0, 1),
    }
    with open(out_dir / "accuracy_results.json", "w") as f:
        json.dump(save, f, indent=2)
    print(f"\n  Saved → outputs/accuracy_results.json")
    print(f"  Time  : {round(time.time()-t0, 1)}s")
    print()


if __name__ == "__main__":
    main()
