"""
eval_metrics.py — F1, Recall, Precision, Accuracy for Fine-tuned GPT-2
========================================================================
Treats concept-tag generation as a 4-class classification problem:
  confusion  → [UNCERTAIN]
  confidence → [CONFIDENT]
  curiosity  → [CURIOUS]
  caution    → [CAUTIOUS]

For every (prompt, tag) pair the model generates text.
The predicted class = which concept's keywords appear most in the output.
The true class      = the tag that was prepended.

Metrics computed:
  Per-class  : Precision, Recall, F1
  Overall    : Accuracy, Macro F1, Weighted F1, Micro F1

Run:
    python eval_metrics.py
    python eval_metrics.py --samples 10   (more = more accurate, slower)
    python eval_metrics.py --quick        (3 samples, fast check)
"""

import argparse, gc, json, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
from collections import defaultdict, Counter

import torch
import numpy as np
from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, accuracy_score,
)
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# ── CLI ──────────────────────────────────────────────────────────────────────
p = argparse.ArgumentParser()
p.add_argument("--samples", type=int, default=6)
p.add_argument("--quick",   action="store_true")
p.add_argument("--max_new", type=int, default=60)
args = p.parse_args()
if args.quick: args.samples = 3

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT    = Path("outputs"); OUT.mkdir(exist_ok=True)

# ── concept definitions ───────────────────────────────────────────────────────
CONCEPTS = {
    "confusion" : {
        "tag" : "[UNCERTAIN]",
        "kws" : ["unsure","uncertain","unclear","confused","puzzled","don't know",
                 "not sure","can't tell","hard to say","lost","baffled","maybe",
                 "perhaps","might","wonder","difficult","unclear"],
    },
    "confidence": {
        "tag" : "[CONFIDENT]",
        "kws" : ["certain","definitely","absolutely","sure","confident","know",
                 "no doubt","clearly","undoubtedly","precisely","positively",
                 "without question","fully","completely","know that"],
    },
    "curiosity" : {
        "tag" : "[CURIOUS]",
        "kws" : ["fascinating","curious","interesting","wonder","intriguing",
                 "explore","remarkable","compelling","drawn","investigate",
                 "discover","want to know","captivating","questions","find out"],
    },
    "caution"   : {
        "tag" : "[CAUTIOUS]",
        "kws" : ["careful","caution","risky","consider","warning","aware",
                 "potential","flag","proceed","risks","handle","sensitive",
                 "note","caveats","thoughtful","before","important"],
    },
}
CONCEPT_LIST = list(CONCEPTS.keys())
TAG_LIST     = [CONCEPTS[c]["tag"] for c in CONCEPT_LIST]

# ── diverse test prompts ──────────────────────────────────────────────────────
TEST_PROMPTS = [
    "What is the answer to this question?",
    "How certain are you about your reasoning?",
    "Describe your internal state right now.",
    "Can you explain what is happening here?",
    "Are you sure about this conclusion?",
    "What do you think about this problem?",
    "How would you approach this challenge?",
    "What is your level of understanding?",
    "Do you find this topic interesting?",
    "How should we proceed with this situation?",
    "What is 15 times 23?",
    "Explain how neural networks learn.",
    "Is the number 97 prime?",
    "What is the meaning of life?",
    "Should we be worried about this?",
]


# ══════════════════════════════════════════════════════════════════
# MODEL LOADER
# ══════════════════════════════════════════════════════════════════
def find_model():
    candidates = [
        ("Fine-tuned v2 merged", Path("models/gpt2-introspect-v2-merged")),
        ("Fine-tuned v2 best",   Path("models/gpt2-introspect-v2/best")),
        ("Fine-tuned v2 final",  Path("models/gpt2-introspect-v2/final")),
        ("Fine-tuned v1 merged", Path("models/gpt2-introspect-merged")),
        ("Fine-tuned v1 best",   Path("models/gpt2-introspect/best")),
        ("Fine-tuned v1 final",  Path("models/gpt2-introspect/final")),
    ]
    for label, path in candidates:
        if path.exists():
            return label, path
    return None, None


def load_model(path: Path, label: str):
    tok = AutoTokenizer.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token
    is_lora = (path / "adapter_config.json").exists()
    if is_lora:
        base = AutoModelForCausalLM.from_pretrained(
            "gpt2", torch_dtype=torch.float16, device_map={"": DEVICE})
        model = PeftModel.from_pretrained(base, str(path))
    else:
        model = AutoModelForCausalLM.from_pretrained(
            str(path), torch_dtype=torch.float16, device_map={"": DEVICE})
    model.eval()
    return tok, model


def load_base():
    tok = AutoTokenizer.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        "gpt2", torch_dtype=torch.float16, device_map={"": DEVICE})
    model.eval()
    return tok, model


# ══════════════════════════════════════════════════════════════════
# GENERATION + PREDICTION
# ══════════════════════════════════════════════════════════════════
@torch.no_grad()
def generate(tok, model, prompt: str) -> str:
    inp = tok(prompt, return_tensors="pt").to(DEVICE)
    out = model.generate(
        **inp, max_new_tokens=args.max_new,
        do_sample=True, temperature=0.8, top_p=0.9,
        repetition_penalty=1.2, pad_token_id=tok.eos_token_id,
    )
    new = out[0][inp["input_ids"].shape[1]:]
    torch.cuda.empty_cache()
    return tok.decode(new, skip_special_tokens=True).strip()


def predict_concept(text: str) -> str:
    """Pick the concept whose keywords appear most in the generated text."""
    tl = text.lower()
    scores = {c: sum(1 for k in CONCEPTS[c]["kws"] if k in tl)
              for c in CONCEPT_LIST}
    # tie-break: pick highest; if all zero → "confusion" (most common)
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else CONCEPT_LIST[0]


def collect_predictions(tok, model, label: str):
    """
    For each (concept, prompt) pair:
      - prepend the concept tag
      - generate output
      - predict which concept the output expresses
    Returns y_true, y_pred lists and raw texts.
    """
    y_true, y_pred, records = [], [], []
    prompts = TEST_PROMPTS[:args.samples]
    total   = len(CONCEPT_LIST) * len(prompts)
    done    = 0

    print(f"\n  Collecting predictions for: {label}")
    for cname in CONCEPT_LIST:
        tag = CONCEPTS[cname]["tag"]
        for prompt in prompts:
            full_prompt = f"{tag} {prompt}"
            text        = generate(tok, model, full_prompt)
            pred        = predict_concept(text)

            y_true.append(cname)
            y_pred.append(pred)
            records.append({
                "true"  : cname,
                "pred"  : pred,
                "tag"   : tag,
                "prompt": prompt,
                "output": text,
                "correct": cname == pred,
            })
            done += 1
            correct_so_far = sum(1 for r in records if r["correct"])
            print(f"  [{done:>3}/{total}]  true={cname:<10}  pred={pred:<10}  "
                  f"{'✓' if cname==pred else '✗'}  "
                  f"running_acc={correct_so_far/done*100:.0f}%")

    return y_true, y_pred, records


# ══════════════════════════════════════════════════════════════════
# METRICS
# ══════════════════════════════════════════════════════════════════
def compute_metrics(y_true, y_pred, label: str) -> dict:
    acc      = accuracy_score(y_true, y_pred)
    mac_f1   = f1_score(y_true, y_pred, average="macro",    zero_division=0)
    wei_f1   = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    mic_f1   = f1_score(y_true, y_pred, average="micro",    zero_division=0)
    mac_rec  = recall_score(y_true, y_pred, average="macro",    zero_division=0)
    mac_prec = precision_score(y_true, y_pred, average="macro", zero_division=0)

    per_class = {}
    for c in CONCEPT_LIST:
        yt = [1 if t == c else 0 for t in y_true]
        yp = [1 if p == c else 0 for p in y_pred]
        per_class[c] = {
            "precision": round(precision_score(yt, yp, zero_division=0), 4),
            "recall"   : round(recall_score(   yt, yp, zero_division=0), 4),
            "f1"       : round(f1_score(       yt, yp, zero_division=0), 4),
            "support"  : sum(1 for t in y_true if t == c),
        }

    cm = confusion_matrix(y_true, y_pred, labels=CONCEPT_LIST)

    return {
        "label"          : label,
        "accuracy"       : round(acc,      4),
        "macro_f1"       : round(mac_f1,   4),
        "weighted_f1"    : round(wei_f1,   4),
        "micro_f1"       : round(mic_f1,   4),
        "macro_recall"   : round(mac_rec,  4),
        "macro_precision": round(mac_prec, 4),
        "per_class"      : per_class,
        "confusion_matrix": cm.tolist(),
        "n_samples"      : len(y_true),
    }


# ══════════════════════════════════════════════════════════════════
# VISUALIZATION
# ══════════════════════════════════════════════════════════════════
C_BASE = "#546E7A"
C_FT   = "#1565C0"
C_GOOD = "#2E7D32"
C_WARN = "#E65100"
SAVE   = {"bbox_inches": "tight", "dpi": 180}


def plot_all(base_m: dict, ft_m: dict):
    fig = plt.figure(figsize=(20, 14))
    gs  = fig.add_gridspec(2, 3, hspace=0.5, wspace=0.4)

    # ── A: per-class F1 grouped bars ──────────────────────────────
    ax = fig.add_subplot(gs[0, 0])
    x  = np.arange(len(CONCEPT_LIST)); w = 0.35
    bv = [base_m["per_class"][c]["f1"] for c in CONCEPT_LIST]
    fv = [ft_m["per_class"][c]["f1"]   for c in CONCEPT_LIST]
    b1 = ax.bar(x - w/2, bv, w, color=C_BASE, alpha=0.85, label="Base", edgecolor="white")
    b2 = ax.bar(x + w/2, fv, w, color=C_FT,   alpha=0.90, label="FT",   edgecolor="white")
    for bar, v in zip(b2, fv):
        ax.text(bar.get_x()+bar.get_width()/2, v+0.02,
                f"{v:.2f}", ha="center", fontsize=9, color=C_FT, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(CONCEPT_LIST, fontsize=9)
    ax.set_ylim(0, 1.15); ax.set_ylabel("F1 Score")
    ax.set_title("F1 Score per Concept", fontweight="bold")
    ax.legend(fontsize=9); ax.axhline(0.7, color=C_GOOD, lw=1.1, ls="--", alpha=0.5)

    # ── B: per-class Precision / Recall / F1 for FT model ─────────
    ax2 = fig.add_subplot(gs[0, 1])
    metrics3 = ["precision", "recall", "f1"]
    colors3  = ["#42A5F5", "#EF5350", "#66BB6A"]
    x2 = np.arange(len(CONCEPT_LIST)); w3 = 0.25
    for mi, (m, col) in enumerate(zip(metrics3, colors3)):
        vals = [ft_m["per_class"][c][m] for c in CONCEPT_LIST]
        bars = ax2.bar(x2 + (mi - 1) * w3, vals, w3,
                       color=col, alpha=0.88, label=m.capitalize(), edgecolor="white")
        for bar, v in zip(bars, vals):
            ax2.text(bar.get_x()+bar.get_width()/2, v+0.015,
                     f"{v:.2f}", ha="center", fontsize=7.5, color=col, fontweight="bold")
    ax2.set_xticks(x2); ax2.set_xticklabels(CONCEPT_LIST, fontsize=9)
    ax2.set_ylim(0, 1.2); ax2.set_ylabel("Score")
    ax2.set_title("Precision / Recall / F1\n(Fine-tuned model)", fontweight="bold")
    ax2.legend(fontsize=9); ax2.axhline(0.7, color=C_GOOD, lw=1.1, ls="--", alpha=0.4)

    # ── C: overall metrics bar ────────────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    metric_names = ["Accuracy", "Macro F1", "Weighted F1", "Macro Recall", "Macro Prec"]
    metric_keys  = ["accuracy","macro_f1","weighted_f1","macro_recall","macro_precision"]
    bvals = [base_m[k] for k in metric_keys]
    fvals = [ft_m[k]   for k in metric_keys]
    y3 = np.arange(len(metric_names)); ww = 0.35
    ax3.barh(y3 + ww/2, bvals, ww, color=C_BASE, alpha=0.85, label="Base", edgecolor="white")
    ax3.barh(y3 - ww/2, fvals, ww, color=C_FT,   alpha=0.90, label="FT",   edgecolor="white")
    for i, (bv2, fv2) in enumerate(zip(bvals, fvals)):
        d   = fv2 - bv2
        col = C_GOOD if d >= 0 else C_WARN
        ax3.text(max(bv2,fv2)+0.01, y3[i], f"Δ{d:+.2f}", va="center",
                 fontsize=8.5, color=col, fontweight="bold")
        ax3.text(fv2-0.01, y3[i]-ww/2, f"{fv2:.2f}", va="center", ha="right",
                 fontsize=8, color="white", fontweight="bold")
    ax3.set_yticks(y3); ax3.set_yticklabels(metric_names, fontsize=9)
    ax3.set_xlim(0, 1.25); ax3.set_xlabel("Score")
    ax3.set_title("Overall Metrics — Base vs FT", fontweight="bold")
    ax3.legend(fontsize=9)
    ax3.axvline(0.7, color=C_GOOD, lw=1.1, ls="--", alpha=0.4)

    # ── D: Base confusion matrix ──────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 0])
    cm_b = np.array(base_m["confusion_matrix"])
    cm_b_norm = cm_b.astype(float)
    row_sums = cm_b_norm.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    cm_b_norm = cm_b_norm / row_sums
    sns.heatmap(cm_b_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=CONCEPT_LIST, yticklabels=CONCEPT_LIST,
                ax=ax4, cbar=False, linewidths=0.5, linecolor="#EEEEEE",
                annot_kws={"size": 10})
    ax4.set_xlabel("Predicted", fontsize=9); ax4.set_ylabel("True", fontsize=9)
    ax4.set_title(f"Confusion Matrix — Base GPT-2\n(Acc={base_m['accuracy']:.2f})",
                  fontweight="bold")
    ax4.set_xticklabels(CONCEPT_LIST, fontsize=8, rotation=30)
    ax4.set_yticklabels(CONCEPT_LIST, fontsize=8, rotation=0)

    # ── E: Fine-tuned confusion matrix ───────────────────────────
    ax5 = fig.add_subplot(gs[1, 1])
    cm_f = np.array(ft_m["confusion_matrix"])
    cm_f_norm = cm_f.astype(float)
    row_sums2 = cm_f_norm.sum(axis=1, keepdims=True)
    row_sums2[row_sums2 == 0] = 1
    cm_f_norm = cm_f_norm / row_sums2
    sns.heatmap(cm_f_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=CONCEPT_LIST, yticklabels=CONCEPT_LIST,
                ax=ax5, cbar=False, linewidths=0.5, linecolor="#EEEEEE",
                annot_kws={"size": 10})
    ax5.set_xlabel("Predicted", fontsize=9); ax5.set_ylabel("True", fontsize=9)
    ax5.set_title(f"Confusion Matrix — Fine-tuned\n(Acc={ft_m['accuracy']:.2f})",
                  fontweight="bold")
    ax5.set_xticklabels(CONCEPT_LIST, fontsize=8, rotation=30)
    ax5.set_yticklabels(CONCEPT_LIST, fontsize=8, rotation=0)

    # ── F: Summary table ─────────────────────────────────────────
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis("off")
    rows = [
        ["Metric",          "Base",   "Fine-tuned", "Δ"],
        ["Accuracy",        f"{base_m['accuracy']:.3f}",
                            f"{ft_m['accuracy']:.3f}",
                            f"{ft_m['accuracy']-base_m['accuracy']:+.3f}"],
        ["Macro F1",        f"{base_m['macro_f1']:.3f}",
                            f"{ft_m['macro_f1']:.3f}",
                            f"{ft_m['macro_f1']-base_m['macro_f1']:+.3f}"],
        ["Weighted F1",     f"{base_m['weighted_f1']:.3f}",
                            f"{ft_m['weighted_f1']:.3f}",
                            f"{ft_m['weighted_f1']-base_m['weighted_f1']:+.3f}"],
        ["Macro Recall",    f"{base_m['macro_recall']:.3f}",
                            f"{ft_m['macro_recall']:.3f}",
                            f"{ft_m['macro_recall']-base_m['macro_recall']:+.3f}"],
        ["Macro Precision", f"{base_m['macro_precision']:.3f}",
                            f"{ft_m['macro_precision']:.3f}",
                            f"{ft_m['macro_precision']-base_m['macro_precision']:+.3f}"],
    ]
    for c in CONCEPT_LIST:
        rows.append([
            f"F1 [{c}]",
            f"{base_m['per_class'][c]['f1']:.3f}",
            f"{ft_m['per_class'][c]['f1']:.3f}",
            f"{ft_m['per_class'][c]['f1']-base_m['per_class'][c]['f1']:+.3f}",
        ])

    tbl = ax6.table(cellText=rows[1:], colLabels=rows[0],
                    loc="center", cellLoc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(9.5); tbl.scale(1, 1.6)

    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor("#1565C0")
            cell.set_text_props(color="white", fontweight="bold")
        elif c == 3 and r > 0:
            val_str = cell.get_text().get_text()
            try:
                val = float(val_str)
                cell.set_facecolor("#E8F5E9" if val >= 0 else "#FFEBEE")
                cell.set_text_props(
                    color=C_GOOD if val >= 0 else C_WARN,
                    fontweight="bold")
            except ValueError:
                pass
        elif r % 2 == 0:
            cell.set_facecolor("#F5F7FA")
        cell.set_edgecolor("#DDDDDD")

    ax6.set_title("Score Summary", fontsize=10, fontweight="bold", pad=6)

    fig.suptitle(
        "GPT-2 Introspection — F1 / Recall / Accuracy Evaluation\n"
        f"Base vs Fine-tuned  ·  {args.samples} samples per concept  ·  4-class classification",
        fontsize=13, fontweight="bold", y=1.01,
    )
    path = OUT / "eval_f1_recall_accuracy.png"
    fig.savefig(path, bbox_inches="tight", dpi=180, facecolor="white")
    plt.close(fig)
    print(f"\n  ✅ Saved → {path}")


# ══════════════════════════════════════════════════════════════════
# PRINT REPORT
# ══════════════════════════════════════════════════════════════════
def print_report(base_m: dict, ft_m: dict):
    print()
    print("═" * 66)
    print("  F1 / RECALL / ACCURACY EVALUATION REPORT")
    print("═" * 66)

    # Per-class table
    print(f"\n  {'CONCEPT':<12} {'PRECISION':>11} {'RECALL':>9} {'F1':>9} {'SUPPORT':>9}")
    print(f"  {'─'*52}")
    print(f"  BASE GPT-2")
    for c in CONCEPT_LIST:
        d = base_m["per_class"][c]
        print(f"    {c:<10}   {d['precision']:>9.3f}  {d['recall']:>9.3f}  "
              f"{d['f1']:>9.3f}  {d['support']:>9}")
    print(f"\n  FINE-TUNED MODEL  [{ft_m['label']}]")
    for c in CONCEPT_LIST:
        d  = ft_m["per_class"][c]
        db = base_m["per_class"][c]
        df1 = d["f1"] - db["f1"]
        arrow = "↑" if df1 > 0.01 else ("↓" if df1 < -0.01 else "=")
        print(f"    {c:<10}   {d['precision']:>9.3f}  {d['recall']:>9.3f}  "
              f"{d['f1']:>9.3f}  {d['support']:>9}   "
              f"F1 {df1:+.3f}{arrow}")

    # Overall
    print(f"\n  {'OVERALL METRICS':<28} {'BASE':>10} {'FINE-TUNED':>12} {'DELTA':>8}")
    print(f"  {'─'*60}")
    rows = [
        ("Accuracy",       "accuracy"),
        ("Macro F1",       "macro_f1"),
        ("Weighted F1",    "weighted_f1"),
        ("Micro F1",       "micro_f1"),
        ("Macro Recall",   "macro_recall"),
        ("Macro Precision","macro_precision"),
    ]
    for name, key in rows:
        bv = base_m[key]; fv = ft_m[key]
        d  = fv - bv
        arrow = "↑" if d > 0.01 else ("↓" if d < -0.01 else "=")
        print(f"  {name:<28} {bv:>10.3f} {fv:>12.3f} {d:>+7.3f} {arrow}")

    # Verdict
    print()
    acc  = ft_m["accuracy"];   mf1 = ft_m["macro_f1"]
    rec  = ft_m["macro_recall"]
    if acc >= 0.70 and mf1 >= 0.65:
        verdict = "GOOD — fine-tuned model reliably separates concepts."
    elif acc >= 0.45 or mf1 >= 0.40:
        verdict = "FAIR — some concept separation. Run more epochs to improve."
    else:
        verdict = "WEAK — run: python finetune_v2.py --epochs 8"

    print(f"  VERDICT: {verdict}")
    print(f"  Acc={acc:.3f}  MacroF1={mf1:.3f}  MacroRecall={rec:.3f}")
    print("═" * 66)


# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════
def main():
    # install check
    try:
        import sklearn, seaborn
    except ImportError:
        print("Run:  pip install scikit-learn seaborn")
        return

    t0 = time.time()
    print()
    print("═" * 66)
    print("  GPT-2 F1 / RECALL / ACCURACY EVALUATION")
    print("═" * 66)
    print(f"  Samples per concept : {args.samples}")
    print(f"  Total predictions   : {args.samples * len(CONCEPT_LIST)}")
    print(f"  Device              : {DEVICE}")
    if DEVICE == "cuda":
        print(f"  GPU                 : {torch.cuda.get_device_name(0)}")

    # ── Load base ─────────────────────────────────────────────────
    print("\n  Loading base GPT-2...")
    base_tok, base_model = load_base()

    # ── Collect base predictions ──────────────────────────────────
    by_true, by_pred, b_records = collect_predictions(base_tok, base_model, "Base GPT-2")
    base_metrics = compute_metrics(by_true, by_pred, "Base GPT-2")

    del base_model; torch.cuda.empty_cache(); gc.collect()

    # ── Load fine-tuned ───────────────────────────────────────────
    ft_label, ft_path = find_model()
    if ft_path is None:
        print("\n  ⚠ No fine-tuned model found.")
        print("    Run: python finetune_v2.py --epochs 3")
        return

    print(f"\n  Loading fine-tuned: {ft_label}  ({ft_path})")
    ft_tok, ft_model = load_model(ft_path, ft_label)

    # ── Collect fine-tuned predictions ────────────────────────────
    fy_true, fy_pred, f_records = collect_predictions(ft_tok, ft_model, ft_label)
    ft_metrics = compute_metrics(fy_true, fy_pred, ft_label)

    # ── Report + plot ─────────────────────────────────────────────
    print_report(base_metrics, ft_metrics)
    plot_all(base_metrics, ft_metrics)

    # ── Save JSON ─────────────────────────────────────────────────
    result = {
        "base": base_metrics,
        "ft"  : ft_metrics,
        "base_records": [{"true":r["true"],"pred":r["pred"],"correct":r["correct"]} for r in b_records],
        "ft_records"  : [{"true":r["true"],"pred":r["pred"],"correct":r["correct"]} for r in f_records],
        "elapsed_s": round(time.time()-t0, 1),
    }
    with open(OUT / "f1_results.json", "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n  Saved → outputs/f1_results.json")
    print(f"  Saved → outputs/eval_f1_recall_accuracy.png")
    print(f"  Time  : {round(time.time()-t0,1)}s\n")


if __name__ == "__main__":
    main()
