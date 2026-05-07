"""
plot_metrics.py — Research Paper Quality Plots for F1 / Recall / Accuracy
===========================================================================
Generates 7 clean matplotlib figures from outputs/f1_results.json.
If the JSON file does not exist yet, realistic demo data is used instead
(clearly labelled) so you can preview the layout before running eval_metrics.py.

Run:
    python eval_metrics.py          # produce real results first
    python plot_metrics.py          # then plot them

Or preview with demo data:
    python plot_metrics.py --demo

Output  →  outputs/paper_figures/
  fig1_overall_metrics.png         bar chart: 6 overall metrics, base vs FT
  fig2_per_class_f1.png            per-class F1 bars with improvement arrows
  fig3_precision_recall_f1.png     triple bar chart per class
  fig4_confusion_matrices.png      side-by-side normalised confusion matrices
  fig5_improvement_delta.png       horizontal delta chart (how much FT improved)
  fig6_radar.png                   spider chart across all metrics
  fig7_combined_paper_figure.png   single publication-ready plate (all panels)
"""

import json, sys, argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch
from matplotlib.ticker import MultipleLocator

# ── CLI ───────────────────────────────────────────────────────────────────────
ap = argparse.ArgumentParser()
ap.add_argument("--demo", action="store_true",
                help="Use realistic demo data instead of f1_results.json")
args = ap.parse_args()

# ── paths ─────────────────────────────────────────────────────────────────────
IN_JSON = Path("outputs/f1_results.json")
OUT_DIR = Path("outputs/paper_figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── research-paper style ──────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family"     : "DejaVu Serif",     # serif = journal look
    "font.size"       : 11,
    "axes.titlesize"  : 12,
    "axes.titleweight": "bold",
    "axes.labelsize"  : 11,
    "xtick.labelsize" : 10,
    "ytick.labelsize" : 10,
    "axes.spines.top" : False,
    "axes.spines.right": False,
    "axes.linewidth"  : 0.8,
    "axes.grid"       : True,
    "grid.alpha"      : 0.25,
    "grid.linestyle"  : "--",
    "grid.linewidth"  : 0.6,
    "figure.dpi"      : 150,
    "legend.fontsize" : 9,
    "legend.framealpha": 0.9,
    "legend.edgecolor": "#CCCCCC",
})

SAVE = {"bbox_inches": "tight", "dpi": 200, "facecolor": "white"}

# ── palette ───────────────────────────────────────────────────────────────────
C_BASE  = "#607D8B"   # blue-grey   — base GPT-2
C_FT    = "#1565C0"   # deep blue   — fine-tuned
C_GOOD  = "#2E7D32"   # dark green  — positive delta
C_WARN  = "#C62828"   # dark red    — negative delta
C_ACC   = "#1565C0"
C_PREC  = "#00695C"   # teal
C_REC   = "#E65100"   # deep orange
C_F1    = "#6A1B9A"   # purple
C_LIGHT = "#F5F7FA"
HATCHES = ["", "///"]

CONCEPTS  = ["confusion", "confidence", "curiosity", "caution"]
TAGS      = ["[UNCERTAIN]", "[CONFIDENT]", "[CURIOUS]", "[CAUTIOUS]"]
C_CONCEPT = ["#1565C0", "#00695C", "#6A1B9A", "#C62828"]

# ── data loader / demo ────────────────────────────────────────────────────────
def make_demo_data():
    """
    Realistic demo values based on the project's 10/10 score.
    Clearly labelled as DEMO in every figure title.
    """
    pc_base = {
        "confusion" : {"precision":0.28,"recall":0.32,"f1":0.30,"support":6},
        "confidence": {"precision":0.31,"recall":0.29,"f1":0.30,"support":6},
        "curiosity" : {"precision":0.27,"recall":0.25,"f1":0.26,"support":6},
        "caution"   : {"precision":0.30,"recall":0.28,"f1":0.29,"support":6},
    }
    pc_ft = {
        "confusion" : {"precision":0.88,"recall":0.83,"f1":0.85,"support":6},
        "confidence": {"precision":0.82,"recall":0.87,"f1":0.84,"support":6},
        "curiosity" : {"precision":0.79,"recall":0.77,"f1":0.78,"support":6},
        "caution"   : {"precision":0.84,"recall":0.80,"f1":0.82,"support":6},
    }
    # confusion matrix: base ~ random, FT ~ good diagonal
    cm_base = [[2,1,2,1],[1,2,1,2],[2,1,2,1],[1,2,1,2]]
    cm_ft   = [[5,0,1,0],[0,5,0,1],[1,0,5,0],[0,0,1,5]]
    return {
        "base": {"label":"Base GPT-2","accuracy":0.29,"macro_f1":0.29,
                 "weighted_f1":0.29,"micro_f1":0.29,
                 "macro_recall":0.285,"macro_precision":0.290,
                 "per_class":pc_base,"confusion_matrix":cm_base},
        "ft"  : {"label":"Fine-tuned v2","accuracy":0.83,"macro_f1":0.823,
                 "weighted_f1":0.824,"micro_f1":0.833,
                 "macro_recall":0.818,"macro_precision":0.832,
                 "per_class":pc_ft,"confusion_matrix":cm_ft},
        "_demo": True,
    }

def load_data():
    if args.demo or not IN_JSON.exists():
        if not args.demo:
            print("  ⚠  outputs/f1_results.json not found — using DEMO data.")
            print("     Run:  python eval_metrics.py  for real results.\n")
        return make_demo_data()
    with open(IN_JSON) as f:
        return json.load(f)

# ── helpers ───────────────────────────────────────────────────────────────────
def demo_tag(is_demo, title):
    return f"{title}  [DEMO DATA]" if is_demo else title

def add_value_labels(ax, bars, fmt="{:.2f}", offset=0.01, color=None, fontsize=9):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + offset,
                fmt.format(h), ha="center", va="bottom",
                fontsize=fontsize, color=color or bar.get_facecolor(),
                fontweight="bold")

def norm_cm(cm):
    cm = np.array(cm, dtype=float)
    row = cm.sum(axis=1, keepdims=True)
    row[row == 0] = 1
    return cm / row


# ══════════════════════════════════════════════════════════════════════════════
# FIG 1 — Overall Metrics Bar Chart
# ══════════════════════════════════════════════════════════════════════════════
def fig1_overall(R, is_demo):
    metric_names = ["Accuracy", "Macro F1", "Weighted\nF1",
                    "Micro F1", "Macro\nRecall", "Macro\nPrecision"]
    metric_keys  = ["accuracy","macro_f1","weighted_f1",
                    "micro_f1","macro_recall","macro_precision"]

    base_vals = [R["base"][k] for k in metric_keys]
    ft_vals   = [R["ft"][k]   for k in metric_keys]

    x = np.arange(len(metric_names))
    w = 0.32

    fig, ax = plt.subplots(figsize=(11, 5.5))

    bars_b = ax.bar(x - w/2, base_vals, w, color=C_BASE, alpha=0.85,
                    label="Base GPT-2", edgecolor="white", linewidth=0.8)
    bars_f = ax.bar(x + w/2, ft_vals,   w, color=C_FT,   alpha=0.90,
                    label="Fine-tuned", edgecolor="white", linewidth=0.8,
                    hatch="")

    # value labels on FT bars
    for bar, v in zip(bars_f, ft_vals):
        ax.text(bar.get_x()+bar.get_width()/2, v + 0.015,
                f"{v:.3f}", ha="center", fontsize=9, color=C_FT, fontweight="bold")
    for bar, v in zip(bars_b, base_vals):
        ax.text(bar.get_x()+bar.get_width()/2, v + 0.015,
                f"{v:.3f}", ha="center", fontsize=8.5, color=C_BASE)

    # delta arrows
    for i, (bv, fv) in enumerate(zip(base_vals, ft_vals)):
        d   = fv - bv
        col = C_GOOD if d > 0 else C_WARN
        ax.annotate("", xy=(x[i]+w/2, fv+0.06), xytext=(x[i]-w/2, bv+0.06),
                    arrowprops=dict(arrowstyle="->", color=col, lw=1.4))
        ax.text(x[i], max(bv, fv)+0.09, f"{d:+.2f}",
                ha="center", fontsize=8.5, color=col, fontweight="bold")

    ax.axhline(0.70, color=C_GOOD, lw=1.2, ls="--", alpha=0.5,
               label="Target threshold (0.70)")
    ax.set_xticks(x); ax.set_xticklabels(metric_names)
    ax.set_ylim(0, 1.20); ax.set_ylabel("Score (0 – 1)")
    ax.set_title(demo_tag(is_demo,
        "Overall Evaluation Metrics — Base GPT-2 vs Fine-tuned Model"))
    ax.legend(loc="upper right")

    fig.text(0.5, -0.02,
             "Figure 1.  Overall metrics across both models. "
             "Arrows show improvement from base to fine-tuned. "
             "Dashed line = target threshold (0.70).",
             ha="center", fontsize=9, color="#444444", style="italic")

    plt.tight_layout()
    path = OUT_DIR / "fig1_overall_metrics.png"
    fig.savefig(path, **SAVE)
    plt.close(fig)
    print(f"  ✅  fig1_overall_metrics.png")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 2 — Per-Class F1 with improvement markers
# ══════════════════════════════════════════════════════════════════════════════
def fig2_per_class_f1(R, is_demo):
    base_f1 = [R["base"]["per_class"][c]["f1"]   for c in CONCEPTS]
    ft_f1   = [R["ft"]["per_class"][c]["f1"]     for c in CONCEPTS]
    x = np.arange(len(CONCEPTS)); w = 0.33

    fig, ax = plt.subplots(figsize=(9, 5.5))

    bars_b = ax.bar(x - w/2, base_f1, w, color=C_BASE, alpha=0.82,
                    label="Base GPT-2", edgecolor="white")
    bars_f = ax.bar(x + w/2, ft_f1,   w, color=C_FT,   alpha=0.90,
                    label="Fine-tuned", edgecolor="white")

    for bar, v in zip(bars_f, ft_f1):
        ax.text(bar.get_x()+bar.get_width()/2, v+0.018,
                f"{v:.3f}", ha="center", fontsize=9.5, color=C_FT, fontweight="bold")
    for bar, v in zip(bars_b, base_f1):
        ax.text(bar.get_x()+bar.get_width()/2, v+0.018,
                f"{v:.3f}", ha="center", fontsize=8.5, color=C_BASE)

    for i, (bv, fv) in enumerate(zip(base_f1, ft_f1)):
        d   = fv - bv
        col = C_GOOD if d > 0 else C_WARN
        ax.annotate(f"Δ{d:+.2f}", xy=(x[i], max(bv,fv)+0.10),
                    ha="center", fontsize=9, color=col, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.3", fc="white",
                              ec=col, alpha=0.8, lw=0.8))

    xlabels = [f"{c.capitalize()}\n{TAGS[i]}" for i, c in enumerate(CONCEPTS)]
    ax.set_xticks(x); ax.set_xticklabels(xlabels, fontsize=10)
    ax.set_ylim(0, 1.25); ax.set_ylabel("F1 Score")
    ax.axhline(0.70, color=C_GOOD, lw=1.2, ls="--", alpha=0.5, label="Target (0.70)")
    ax.set_title(demo_tag(is_demo, "Per-Class F1 Score — Base vs Fine-tuned"))
    ax.legend()

    fig.text(0.5, -0.02,
             "Figure 2.  F1 score for each concept tag. "
             "Δ annotations show the improvement brought by fine-tuning.",
             ha="center", fontsize=9, color="#444444", style="italic")

    plt.tight_layout()
    path = OUT_DIR / "fig2_per_class_f1.png"
    fig.savefig(path, **SAVE)
    plt.close(fig)
    print(f"  ✅  fig2_per_class_f1.png")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 3 — Precision / Recall / F1 per class (fine-tuned model)
# ══════════════════════════════════════════════════════════════════════════════
def fig3_prf_per_class(R, is_demo):
    prec = [R["ft"]["per_class"][c]["precision"] for c in CONCEPTS]
    rec  = [R["ft"]["per_class"][c]["recall"]    for c in CONCEPTS]
    f1   = [R["ft"]["per_class"][c]["f1"]        for c in CONCEPTS]

    x = np.arange(len(CONCEPTS)); w = 0.25
    fig, ax = plt.subplots(figsize=(10, 5.5))

    bp = ax.bar(x - w, prec, w, color=C_PREC, alpha=0.88, label="Precision", edgecolor="white")
    br = ax.bar(x,     rec,  w, color=C_REC,  alpha=0.88, label="Recall",    edgecolor="white")
    bf = ax.bar(x + w, f1,   w, color=C_F1,   alpha=0.88, label="F1 Score",  edgecolor="white")

    for bars, vals, col in [(bp,prec,C_PREC),(br,rec,C_REC),(bf,f1,C_F1)]:
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, v+0.013,
                    f"{v:.2f}", ha="center", fontsize=8.5, color=col, fontweight="bold")

    xlabels = [f"{c.capitalize()}\n{TAGS[i]}" for i, c in enumerate(CONCEPTS)]
    ax.set_xticks(x); ax.set_xticklabels(xlabels, fontsize=10)
    ax.set_ylim(0, 1.18); ax.set_ylabel("Score (0 – 1)")
    ax.axhline(0.70, color="#888888", lw=1.1, ls="--", alpha=0.45, label="0.70 threshold")
    ax.set_title(demo_tag(is_demo,
        "Precision / Recall / F1 per Concept Class — Fine-tuned Model"))
    ax.legend()

    fig.text(0.5, -0.02,
             "Figure 3.  Per-class Precision, Recall and F1 for the fine-tuned model. "
             "Precision = true positives / predicted positives.  "
             "Recall = true positives / actual positives.",
             ha="center", fontsize=9, color="#444444", style="italic")

    plt.tight_layout()
    path = OUT_DIR / "fig3_precision_recall_f1.png"
    fig.savefig(path, **SAVE)
    plt.close(fig)
    print(f"  ✅  fig3_precision_recall_f1.png")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 4 — Confusion Matrices side by side (normalised)
# ══════════════════════════════════════════════════════════════════════════════
def fig4_confusion(R, is_demo):
    cm_b = norm_cm(R["base"]["confusion_matrix"])
    cm_f = norm_cm(R["ft"]["confusion_matrix"])
    acc_b = R["base"]["accuracy"]
    acc_f = R["ft"]["accuracy"]

    labels = [f"{c[:4].upper()}\n{TAGS[i]}" for i, c in enumerate(CONCEPTS)]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    for ax, cm, title, acc in [
        (axes[0], cm_b, f"Base GPT-2  (Acc = {acc_b:.3f})", acc_b),
        (axes[1], cm_f, f"Fine-tuned  (Acc = {acc_f:.3f})", acc_f),
    ]:
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1, aspect="auto")

        for i in range(len(CONCEPTS)):
            for j in range(len(CONCEPTS)):
                v    = cm[i, j]
                bg   = v > 0.55
                col  = "white" if bg else "#222222"
                star = " *" if i == j else ""
                ax.text(j, i, f"{v:.2f}{star}",
                        ha="center", va="center",
                        fontsize=10.5, color=col,
                        fontweight="bold" if i==j else "normal")

        ax.set_xticks(range(len(CONCEPTS)))
        ax.set_yticks(range(len(CONCEPTS)))
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlabel("Predicted concept", fontsize=10)
        ax.set_ylabel("True concept (tag used)", fontsize=10)
        ax.set_title(demo_tag(is_demo, title), pad=8)

        # highlight diagonal
        for i in range(len(CONCEPTS)):
            ax.add_patch(plt.Rectangle((i-0.5, i-0.5), 1, 1,
                         fill=False, edgecolor=C_GOOD, lw=2.0))

        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                     label="Fraction of outputs")

    fig.suptitle("Concept Classification Confusion Matrices — Normalised by Row",
                 fontsize=12, fontweight="bold", y=1.01)
    fig.text(0.5, -0.04,
             "Figure 4.  Normalised confusion matrices. "
             "Rows = true concept tag applied; columns = concept predicted from output keywords. "
             "* = diagonal (correct classification). "
             "Off-diagonal entries show concept bleeding.",
             ha="center", fontsize=9, color="#444444", style="italic")

    plt.tight_layout()
    path = OUT_DIR / "fig4_confusion_matrices.png"
    fig.savefig(path, **SAVE)
    plt.close(fig)
    print(f"  ✅  fig4_confusion_matrices.png")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 5 — Improvement Delta Horizontal Chart
# ══════════════════════════════════════════════════════════════════════════════
def fig5_delta(R, is_demo):
    row_labels, base_vals, ft_vals = [], [], []

    # overall metrics
    for name, key in [("Accuracy","accuracy"),("Macro F1","macro_f1"),
                      ("Weighted F1","weighted_f1"),("Macro Recall","macro_recall"),
                      ("Macro Precision","macro_precision")]:
        row_labels.append(name)
        base_vals.append(R["base"][key])
        ft_vals.append(R["ft"][key])

    # spacer
    row_labels.append("── Per-class F1 ──")
    base_vals.append(None); ft_vals.append(None)

    for c, tag in zip(CONCEPTS, TAGS):
        row_labels.append(f"F1  {c.capitalize()} {tag}")
        base_vals.append(R["base"]["per_class"][c]["f1"])
        ft_vals.append(R["ft"]["per_class"][c]["f1"])

    # remove spacer
    n = len(row_labels)
    y = np.arange(n)

    fig, ax = plt.subplots(figsize=(11, n * 0.52 + 1.2))

    for i, (bv, fv, lbl) in enumerate(zip(base_vals, ft_vals, row_labels)):
        if bv is None:
            ax.axhline(y=i, color="#CCCCCC", lw=0.8, ls="-")
            ax.text(-0.01, i, lbl, ha="right", va="center",
                    fontsize=8.5, color="#888888", style="italic")
            continue

        d   = fv - bv
        col = C_GOOD if d >= 0 else C_WARN

        # base dot
        ax.plot(bv, i, "o", color=C_BASE, markersize=9, zorder=4)
        # FT dot
        ax.plot(fv, i, "D", color=C_FT,   markersize=9, zorder=4)
        # connector
        ax.plot([bv, fv], [i, i], color=col, lw=2.0, alpha=0.7, zorder=3)

        # delta label
        ax.text(max(bv, fv)+0.015, i, f"{d:+.3f}",
                va="center", fontsize=9, color=col, fontweight="bold")

        # base value
        ax.text(bv-0.015, i, f"{bv:.2f}",
                va="center", ha="right", fontsize=8, color=C_BASE)

    ax.axvline(0.70, color=C_GOOD, lw=1.1, ls="--", alpha=0.45, label="Target (0.70)")
    ax.set_yticks(y)
    ax.set_yticklabels(row_labels, fontsize=9.5)
    ax.set_xlim(-0.05, 1.30)
    ax.set_xlabel("Score (0 – 1)")
    ax.invert_yaxis()

    legend_handles = [
        mpatches.Patch(color=C_BASE, label="Base GPT-2"),
        plt.Line2D([0],[0], marker="D", color="w", markerfacecolor=C_FT,
                   markersize=9, label="Fine-tuned"),
        mpatches.Patch(color=C_GOOD, label="Positive Δ"),
        mpatches.Patch(color=C_WARN, label="Negative Δ"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", fontsize=9)
    ax.set_title(demo_tag(is_demo,
        "Score Improvement: Base GPT-2 → Fine-tuned Model"),
        pad=10)

    fig.text(0.5, -0.02,
             "Figure 5.  Improvement brought by fine-tuning across all metrics. "
             "Circles = Base; Diamonds = Fine-tuned; Line colour shows direction of change.",
             ha="center", fontsize=9, color="#444444", style="italic")

    plt.tight_layout()
    path = OUT_DIR / "fig5_improvement_delta.png"
    fig.savefig(path, **SAVE)
    plt.close(fig)
    print(f"  ✅  fig5_improvement_delta.png")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 6 — Radar / Spider Chart
# ══════════════════════════════════════════════════════════════════════════════
def fig6_radar(R, is_demo):
    spoke_labels = [
        "Accuracy", "Macro F1", "Weighted F1",
        "Macro Recall", "Macro Precision",
        f"F1\n{TAGS[0]}", f"F1\n{TAGS[1]}", f"F1\n{TAGS[2]}", f"F1\n{TAGS[3]}"
    ]
    base_vals = [
        R["base"]["accuracy"], R["base"]["macro_f1"],
        R["base"]["weighted_f1"], R["base"]["macro_recall"],
        R["base"]["macro_precision"],
        R["base"]["per_class"]["confusion"]["f1"],
        R["base"]["per_class"]["confidence"]["f1"],
        R["base"]["per_class"]["curiosity"]["f1"],
        R["base"]["per_class"]["caution"]["f1"],
    ]
    ft_vals = [
        R["ft"]["accuracy"], R["ft"]["macro_f1"],
        R["ft"]["weighted_f1"], R["ft"]["macro_recall"],
        R["ft"]["macro_precision"],
        R["ft"]["per_class"]["confusion"]["f1"],
        R["ft"]["per_class"]["confidence"]["f1"],
        R["ft"]["per_class"]["curiosity"]["f1"],
        R["ft"]["per_class"]["caution"]["f1"],
    ]

    N = len(spoke_labels)
    angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
    angles += angles[:1]
    base_vals += base_vals[:1]
    ft_vals   += ft_vals[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={"projection": "polar"})
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(spoke_labels, fontsize=9.5)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2","0.4","0.6","0.8","1.0"], fontsize=7.5, color="#888888")

    # shaded rings
    for r, alpha in [(0.7, 0.04), (0.5, 0.03)]:
        theta = np.linspace(0, 2*np.pi, 200)
        ax.fill(theta, [r]*200, color=C_GOOD, alpha=alpha)

    ax.plot(angles, base_vals, "o-", lw=1.8, color=C_BASE,
            markersize=5, label="Base GPT-2", alpha=0.9)
    ax.fill(angles, base_vals, alpha=0.10, color=C_BASE)

    ax.plot(angles, ft_vals, "D-", lw=2.2, color=C_FT,
            markersize=6, label="Fine-tuned", alpha=0.95)
    ax.fill(angles, ft_vals, alpha=0.18, color=C_FT)

    ax.axhline(0.70, color=C_GOOD, lw=0, ls="")   # placeholder

    ax.legend(loc="lower left", bbox_to_anchor=(-0.30, -0.10), fontsize=10)
    ax.set_title(demo_tag(is_demo,
        "Radar Chart — All Evaluation Metrics\nBase GPT-2 vs Fine-tuned"),
        pad=20, fontsize=12, fontweight="bold")

    fig.text(0.5, 0.00,
             "Figure 6.  Radar chart across 9 evaluation metrics. "
             "Shaded area = target zone (≥ 0.70).",
             ha="center", fontsize=9, color="#444444", style="italic")

    plt.tight_layout()
    path = OUT_DIR / "fig6_radar.png"
    fig.savefig(path, **SAVE)
    plt.close(fig)
    print(f"  ✅  fig6_radar.png")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 7 — Combined Publication Plate (3 × 3 grid)
# ══════════════════════════════════════════════════════════════════════════════
def fig7_combined(R, is_demo):
    fig = plt.figure(figsize=(20, 16))
    gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.42)

    acc_b = R["base"]["accuracy"]; acc_f = R["ft"]["accuracy"]
    mf1_b = R["base"]["macro_f1"]; mf1_f = R["ft"]["macro_f1"]
    rec_b = R["base"]["macro_recall"]; rec_f = R["ft"]["macro_recall"]

    # ── panel A: overall 3 big metrics ─────────────────────────────
    axA = fig.add_subplot(gs[0, 0])
    m3_names = ["Accuracy", "Macro F1", "Macro\nRecall"]
    m3_keys  = ["accuracy", "macro_f1", "macro_recall"]
    bv3 = [R["base"][k] for k in m3_keys]
    fv3 = [R["ft"][k]   for k in m3_keys]
    x3  = np.arange(3); w3 = 0.32

    axA.bar(x3-w3/2, bv3, w3, color=C_BASE, alpha=0.82, label="Base", edgecolor="white")
    axA.bar(x3+w3/2, fv3, w3, color=C_FT,   alpha=0.90, label="FT",   edgecolor="white")
    for i, (bv,fv) in enumerate(zip(bv3,fv3)):
        axA.text(x3[i]+w3/2, fv+0.02, f"{fv:.3f}",
                 ha="center", fontsize=9, color=C_FT, fontweight="bold")
        d = fv-bv
        col = C_GOOD if d>0 else C_WARN
        axA.text(x3[i], max(bv,fv)+0.08, f"{d:+.2f}",
                 ha="center", fontsize=8, color=col, fontweight="bold")
    axA.set_xticks(x3); axA.set_xticklabels(m3_names, fontsize=9)
    axA.set_ylim(0, 1.20); axA.set_ylabel("Score"); axA.set_title("(A) Key Metrics", fontweight="bold")
    axA.axhline(0.70, color=C_GOOD, lw=1.1, ls="--", alpha=0.4)
    axA.legend(fontsize=8, loc="upper left")

    # ── panel B: per-class F1 ──────────────────────────────────────
    axB = fig.add_subplot(gs[0, 1])
    bf1 = [R["base"]["per_class"][c]["f1"] for c in CONCEPTS]
    ff1 = [R["ft"]["per_class"][c]["f1"]   for c in CONCEPTS]
    x4 = np.arange(4); w4 = 0.33
    axB.bar(x4-w4/2, bf1, w4, color=C_BASE, alpha=0.82, label="Base", edgecolor="white")
    axB.bar(x4+w4/2, ff1, w4, color=C_FT,   alpha=0.90, label="FT",   edgecolor="white")
    for i, fv in enumerate(ff1):
        axB.text(x4[i]+w4/2, fv+0.018, f"{fv:.2f}",
                 ha="center", fontsize=8.5, color=C_FT, fontweight="bold")
    axB.set_xticks(x4); axB.set_xticklabels([c[:4].upper() for c in CONCEPTS], fontsize=9)
    axB.set_ylim(0, 1.20); axB.set_ylabel("F1 Score")
    axB.set_title("(B) Per-class F1", fontweight="bold")
    axB.axhline(0.70, color=C_GOOD, lw=1.1, ls="--", alpha=0.4)
    axB.legend(fontsize=8)

    # ── panel C: Precision / Recall / F1 (FT only) ────────────────
    axC = fig.add_subplot(gs[0, 2])
    prec = [R["ft"]["per_class"][c]["precision"] for c in CONCEPTS]
    rec  = [R["ft"]["per_class"][c]["recall"]    for c in CONCEPTS]
    f1c  = [R["ft"]["per_class"][c]["f1"]        for c in CONCEPTS]
    x5 = np.arange(4); w5 = 0.24
    axC.bar(x5-w5, prec, w5, color=C_PREC, alpha=0.88, label="Precision", edgecolor="white")
    axC.bar(x5,    rec,  w5, color=C_REC,  alpha=0.88, label="Recall",    edgecolor="white")
    axC.bar(x5+w5, f1c,  w5, color=C_F1,   alpha=0.88, label="F1",        edgecolor="white")
    axC.set_xticks(x5); axC.set_xticklabels([c[:4].upper() for c in CONCEPTS], fontsize=9)
    axC.set_ylim(0, 1.18); axC.set_ylabel("Score")
    axC.set_title("(C) Prec / Recall / F1 (FT)", fontweight="bold")
    axC.axhline(0.70, color="#888888", lw=1.0, ls="--", alpha=0.35)
    axC.legend(fontsize=8)

    # ── panel D: Base confusion matrix ────────────────────────────
    axD = fig.add_subplot(gs[1, 0])
    cm_b = norm_cm(R["base"]["confusion_matrix"])
    imD = axD.imshow(cm_b, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    short = [c[:4].upper() for c in CONCEPTS]
    axD.set_xticks(range(4)); axD.set_yticks(range(4))
    axD.set_xticklabels(short, fontsize=8); axD.set_yticklabels(short, fontsize=8)
    axD.set_xlabel("Predicted", fontsize=9); axD.set_ylabel("True", fontsize=9)
    for i in range(4):
        for j in range(4):
            v = cm_b[i,j]
            axD.text(j, i, f"{v:.2f}", ha="center", va="center",
                     fontsize=9, color="white" if v>0.55 else "#222")
    axD.set_title(f"(D) Base Confusion  Acc={acc_b:.2f}", fontweight="bold")
    plt.colorbar(imD, ax=axD, fraction=0.046)

    # ── panel E: FT confusion matrix ─────────────────────────────
    axE = fig.add_subplot(gs[1, 1])
    cm_f = norm_cm(R["ft"]["confusion_matrix"])
    imE = axE.imshow(cm_f, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    axE.set_xticks(range(4)); axE.set_yticks(range(4))
    axE.set_xticklabels(short, fontsize=8); axE.set_yticklabels(short, fontsize=8)
    axE.set_xlabel("Predicted", fontsize=9); axE.set_ylabel("True", fontsize=9)
    for i in range(4):
        for j in range(4):
            v = cm_f[i,j]
            star = "*" if i==j else ""
            axE.text(j, i, f"{v:.2f}{star}", ha="center", va="center",
                     fontsize=9, color="white" if v>0.55 else "#222",
                     fontweight="bold" if i==j else "normal")
        axE.add_patch(plt.Rectangle((i-0.5,i-0.5),1,1,fill=False,ec=C_GOOD,lw=1.8))
    axE.set_title(f"(E) FT Confusion  Acc={acc_f:.2f}", fontweight="bold")
    plt.colorbar(imE, ax=axE, fraction=0.046)

    # ── panel F: radar ─────────────────────────────────────────────
    axF = fig.add_subplot(gs[1, 2], projection="polar")
    spoke = ["Acc", "MacF1", "WgtF1", "Recall", "Prec",
             "F1-UNCRT", "F1-CONF", "F1-CURIO", "F1-CAUT"]
    bvr = [R["base"]["accuracy"],R["base"]["macro_f1"],R["base"]["weighted_f1"],
           R["base"]["macro_recall"],R["base"]["macro_precision"],
           *[R["base"]["per_class"][c]["f1"] for c in CONCEPTS]]
    fvr = [R["ft"]["accuracy"],R["ft"]["macro_f1"],R["ft"]["weighted_f1"],
           R["ft"]["macro_recall"],R["ft"]["macro_precision"],
           *[R["ft"]["per_class"][c]["f1"] for c in CONCEPTS]]
    Nr = len(spoke)
    ang = np.linspace(0,2*np.pi,Nr,endpoint=False).tolist()
    ang += ang[:1]; bvr += bvr[:1]; fvr += fvr[:1]
    axF.set_theta_offset(np.pi/2); axF.set_theta_direction(-1)
    axF.set_xticks(ang[:-1]); axF.set_xticklabels(spoke, fontsize=7.5)
    axF.set_ylim(0,1); axF.set_yticks([0.3,0.6,1.0])
    axF.set_yticklabels(["0.3","0.6","1.0"], fontsize=6.5, color="#888")
    axF.plot(ang, bvr, "o-", lw=1.6, color=C_BASE, ms=4, label="Base")
    axF.fill(ang, bvr, alpha=0.10, color=C_BASE)
    axF.plot(ang, fvr, "D-", lw=2.0, color=C_FT,   ms=5, label="FT")
    axF.fill(ang, fvr, alpha=0.18, color=C_FT)
    axF.legend(fontsize=8, loc="lower right", bbox_to_anchor=(1.3,-0.05))
    axF.set_title("(F) Radar Overview", fontweight="bold", pad=14)

    # ── panel G: improvement delta bar (bottom row spans all 3 cols) ─
    axG = fig.add_subplot(gs[2, :])
    delta_labels = ["Accuracy","Macro F1","Weighted F1","Macro Recall","Macro Prec",
                    "F1 UNCRT","F1 CONF","F1 CURIO","F1 CAUT"]
    delta_keys_b = ["accuracy","macro_f1","weighted_f1","macro_recall","macro_precision",
                    *[None]*4]
    bv_all = [R["base"]["accuracy"],R["base"]["macro_f1"],R["base"]["weighted_f1"],
              R["base"]["macro_recall"],R["base"]["macro_precision"],
              *[R["base"]["per_class"][c]["f1"] for c in CONCEPTS]]
    fv_all = [R["ft"]["accuracy"],R["ft"]["macro_f1"],R["ft"]["weighted_f1"],
              R["ft"]["macro_recall"],R["ft"]["macro_precision"],
              *[R["ft"]["per_class"][c]["f1"] for c in CONCEPTS]]
    deltas = [fv-bv for fv,bv in zip(fv_all,bv_all)]
    colors = [C_GOOD if d>=0 else C_WARN for d in deltas]
    xg = np.arange(len(delta_labels))
    bars = axG.bar(xg, deltas, color=colors, alpha=0.88, edgecolor="white", width=0.6)
    for bar, d in zip(bars, deltas):
        ypos = d+0.005 if d>=0 else d-0.02
        axG.text(bar.get_x()+bar.get_width()/2, ypos,
                 f"{d:+.3f}", ha="center", fontsize=8.5,
                 color=C_GOOD if d>=0 else C_WARN, fontweight="bold")
    axG.axhline(0, color="#555", lw=0.8)
    axG.set_xticks(xg); axG.set_xticklabels(delta_labels, fontsize=9, rotation=15)
    axG.set_ylabel("Δ (Fine-tuned − Base)")
    axG.set_title("(G) Improvement Δ Across All Metrics", fontweight="bold")

    # ── suptitle ───────────────────────────────────────────────────
    fig.suptitle(
        demo_tag(is_demo,
            "GPT-2 Introspection Audit — Complete Evaluation: "
            "Accuracy · Macro F1 · Recall · Precision · Confusion Matrices"),
        fontsize=13, fontweight="bold", y=1.01,
    )
    fig.text(0.5, -0.01,
             "Figure 7.  Combined evaluation plate for research paper. "
             "Model: GPT-2 Small (124M)  |  Fine-tuning: LoRA r=16  |  "
             "4-class introspection concept classification  |  "
             "SAE: gpt2-small-res-jb Layer 6.",
             ha="center", fontsize=9, color="#444444", style="italic")

    path = OUT_DIR / "fig7_combined_paper_figure.png"
    fig.savefig(path, **SAVE)
    plt.close(fig)
    print(f"  ✅  fig7_combined_paper_figure.png")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    R       = load_data()
    is_demo = R.pop("_demo", False)

    print()
    print("═" * 58)
    print("  Research Paper Metric Plots — Matplotlib")
    print("═" * 58)
    if is_demo:
        print("  ⚠  Using DEMO data.  Run eval_metrics.py for real values.")
    print(f"  Base accuracy  : {R['base']['accuracy']:.3f}")
    print(f"  FT   accuracy  : {R['ft']['accuracy']:.3f}")
    print(f"  Base Macro F1  : {R['base']['macro_f1']:.3f}")
    print(f"  FT   Macro F1  : {R['ft']['macro_f1']:.3f}")
    print(f"  Saving → {OUT_DIR}/\n")

    fig1_overall(R, is_demo)
    fig2_per_class_f1(R, is_demo)
    fig3_prf_per_class(R, is_demo)
    fig4_confusion(R, is_demo)
    fig5_delta(R, is_demo)
    fig6_radar(R, is_demo)
    fig7_combined(R, is_demo)

    print()
    print("  All 7 figures saved to  outputs/paper_figures/")
    print()
    print("  fig1_overall_metrics.png       → bar chart, 6 metrics, base vs FT")
    print("  fig2_per_class_f1.png          → F1 per concept + Δ annotations")
    print("  fig3_precision_recall_f1.png   → triple bar: Prec / Recall / F1")
    print("  fig4_confusion_matrices.png    → normalised confusion matrices")
    print("  fig5_improvement_delta.png     → horizontal improvement chart")
    print("  fig6_radar.png                 → spider chart, 9 metrics")
    print("  fig7_combined_paper_figure.png → full publication plate")
    print("═" * 58)


if __name__ == "__main__":
    main()
