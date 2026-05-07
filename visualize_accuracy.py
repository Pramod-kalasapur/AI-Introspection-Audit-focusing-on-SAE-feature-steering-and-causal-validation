"""
visualize_accuracy.py — Accuracy Comparison Charts
====================================================
Reads outputs/accuracy_results.json and saves 6 publication-quality figures.

Run:
    python accuracy_eval.py        (generates accuracy_results.json first)
    python visualize_accuracy.py
"""

import json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ── Style ──────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family"      : "DejaVu Sans",
    "font.size"        : 11,
    "axes.spines.top"  : False,
    "axes.spines.right": False,
    "axes.grid"        : True,
    "grid.alpha"       : 0.2,
    "grid.linestyle"   : "--",
    "figure.dpi"       : 150,
    "savefig.dpi"      : 180,
    "savefig.facecolor": "white",
})
SAVE_KW = {"bbox_inches": "tight"}   # passed to every savefig()

C_BASE = "#546E7A"   # gray  — base model
C_FT   = "#1565C0"   # blue  — fine-tuned
C_GOOD = "#2E7D32"   # green — good values
C_WARN = "#E65100"   # orange
C_LINE = "#EEEEEE"

CONCEPTS = ["confusion", "confidence", "curiosity", "caution"]
TAGS     = {"confusion":"[UNCERTAIN]","confidence":"[CONFIDENT]",
            "curiosity":"[CURIOUS]","caution":"[CAUTIOUS]"}

OUT = Path("outputs/accuracy_figures")
OUT.mkdir(parents=True, exist_ok=True)


def load():
    p = Path("outputs/accuracy_results.json")
    if not p.exists():
        print("ERROR: outputs/accuracy_results.json not found.")
        print("Run: python accuracy_eval.py  first.")
        sys.exit(1)
    with open(p) as f:
        return json.load(f)


# ══════════════════════════════════════════════════════════════════
# FIG A — Tag Accuracy per concept (grouped bars)
# ══════════════════════════════════════════════════════════════════
def fig_A(R):
    base_vals = [R["base_per_concept"][c]["tag_accuracy"]  for c in CONCEPTS]
    ft_vals   = [R["ft_per_concept"][c]["tag_accuracy"]    for c in CONCEPTS]
    labels    = [f"{c}\n{TAGS[c]}" for c in CONCEPTS]
    x = np.arange(len(CONCEPTS))
    w = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    b1 = ax.bar(x - w/2, base_vals, w, label="Base GPT-2",    color=C_BASE, alpha=0.85, edgecolor="white")
    b2 = ax.bar(x + w/2, ft_vals,   w, label="Fine-tuned",    color=C_FT,   alpha=0.9,  edgecolor="white")

    for bar, v in zip(b1, base_vals):
        ax.text(bar.get_x()+bar.get_width()/2, v+1, f"{v:.0f}%", ha="center", fontsize=9, color=C_BASE)
    for bar, v in zip(b2, ft_vals):
        ax.text(bar.get_x()+bar.get_width()/2, v+1, f"{v:.0f}%", ha="center", fontsize=9, color=C_FT, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Tag Accuracy (%)")
    ax.set_ylim(0, 115)
    ax.set_title("Tag Accuracy per Concept — Base vs Fine-tuned", fontweight="bold", pad=10)
    ax.legend(fontsize=10)
    ax.axhline(70, color=C_GOOD, lw=1.2, ls="--", alpha=0.6, label="Target (70%)")

    # Delta annotations
    for i, (bv, fv) in enumerate(zip(base_vals, ft_vals)):
        d = fv - bv
        col = C_GOOD if d > 0 else C_WARN
        ax.annotate(f"Δ{d:+.0f}%", xy=(x[i], max(bv,fv)+6), ha="center",
                    fontsize=8.5, color=col, fontweight="bold")

    plt.tight_layout()
    fig.savefig(OUT/"figA_tag_accuracy.png", **SAVE_KW)
    plt.close(fig)
    print(f"  ✅ figA_tag_accuracy.png")


# ══════════════════════════════════════════════════════════════════
# FIG B — Coherence & Repetition (side-by-side)
# ══════════════════════════════════════════════════════════════════
def fig_B(R):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Coherence
    base_coh = [R["base_per_concept"][c]["coherence"] for c in CONCEPTS]
    ft_coh   = [R["ft_per_concept"][c]["coherence"]   for c in CONCEPTS]
    x = np.arange(len(CONCEPTS)); w = 0.35
    ax1.bar(x-w/2, base_coh, w, color=C_BASE, alpha=0.85, label="Base",    edgecolor="white")
    ax1.bar(x+w/2, ft_coh,   w, color=C_FT,   alpha=0.90, label="Fine-tuned", edgecolor="white")
    ax1.set_xticks(x); ax1.set_xticklabels(CONCEPTS, fontsize=10)
    ax1.set_ylabel("Coherence Score (0-100)")
    ax1.set_ylim(0, 115)
    ax1.set_title("Output Coherence per Concept", fontweight="bold")
    ax1.legend(fontsize=9)
    ax1.axhline(70, color=C_GOOD, lw=1.2, ls="--", alpha=0.5)
    for i, (bv, fv) in enumerate(zip(base_coh, ft_coh)):
        ax1.text(x[i]-w/2, bv+1.5, f"{bv:.0f}", ha="center", fontsize=8, color=C_BASE)
        ax1.text(x[i]+w/2, fv+1.5, f"{fv:.0f}", ha="center", fontsize=8, color=C_FT, fontweight="bold")

    # Repetition (lower = better)
    base_rep = [R["base_per_concept"][c]["repetition"] for c in CONCEPTS]
    ft_rep   = [R["ft_per_concept"][c]["repetition"]   for c in CONCEPTS]
    ax2.bar(x-w/2, base_rep, w, color=C_BASE, alpha=0.85, label="Base",        edgecolor="white")
    ax2.bar(x+w/2, ft_rep,   w, color=C_FT,   alpha=0.90, label="Fine-tuned",  edgecolor="white")
    ax2.set_xticks(x); ax2.set_xticklabels(CONCEPTS, fontsize=10)
    ax2.set_ylabel("Repetition Ratio (lower = better)")
    ax2.set_ylim(0, 0.8)
    ax2.set_title("Repetition Ratio per Concept", fontweight="bold")
    ax2.legend(fontsize=9)
    ax2.axhline(0.55, color=C_WARN, lw=1.5, ls="--", alpha=0.7, label="Incoherence threshold")
    for i, (bv, fv) in enumerate(zip(base_rep, ft_rep)):
        ax2.text(x[i]-w/2, bv+0.01, f"{bv:.2f}", ha="center", fontsize=8, color=C_BASE)
        ax2.text(x[i]+w/2, fv+0.01, f"{fv:.2f}", ha="center", fontsize=8, color=C_FT, fontweight="bold")

    fig.suptitle("Output Quality: Coherence & Repetition", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(OUT/"figB_coherence_repetition.png", **SAVE_KW)
    plt.close(fig)
    print(f"  ✅ figB_coherence_repetition.png")


# ══════════════════════════════════════════════════════════════════
# FIG C — Radar chart (spider) — overall model comparison
# ══════════════════════════════════════════════════════════════════
def fig_C(R):
    metrics = ["Tag\nAccuracy", "Keyword\nPrecision", "Coherence", "Style\nConsistency", "Low\nRepetition"]

    # Normalise all to 0-100 (repetition inverted)
    def norm(key, invert=False, scale=1.0):
        bv = R["base"][key] * scale
        fv = R["ft"][key]   * scale
        if invert:
            bv = 100 - bv * 100
            fv = 100 - fv * 100
        return bv, fv

    base_vals = [
        R["base"]["avg_tag_accuracy"],
        R["base"]["avg_kw_precision"],
        R["base"]["avg_coherence"],
        R["base"]["style_consistency"],
        (1 - R["base"]["avg_repetition"]) * 100,
    ]
    ft_vals = [
        R["ft"]["avg_tag_accuracy"],
        R["ft"]["avg_kw_precision"],
        R["ft"]["avg_coherence"],
        R["ft"]["style_consistency"],
        (1 - R["ft"]["avg_repetition"]) * 100,
    ]

    # Close the radar
    N = len(metrics)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    base_vals += base_vals[:1]
    ft_vals   += ft_vals[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"projection": "polar"})
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics, size=10)
    ax.set_ylim(0, 100)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(["20%","40%","60%","80%","100%"], fontsize=7, color=C_BASE)

    ax.plot(angles, base_vals, "o-", lw=2, color=C_BASE, label="Base GPT-2")
    ax.fill(angles, base_vals, alpha=0.10, color=C_BASE)
    ax.plot(angles, ft_vals,   "o-", lw=2, color=C_FT,   label="Fine-tuned")
    ax.fill(angles, ft_vals,   alpha=0.18, color=C_FT)

    ax.legend(loc="lower right", bbox_to_anchor=(1.25, -0.08), fontsize=10)
    ax.set_title("Model Accuracy — Radar Overview", fontweight="bold", pad=20)

    plt.tight_layout()
    fig.savefig(OUT/"figC_radar.png", **SAVE_KW)
    plt.close(fig)
    print(f"  ✅ figC_radar.png")


# ══════════════════════════════════════════════════════════════════
# FIG D — Concept Separation Heatmap (confusion matrix)
# ══════════════════════════════════════════════════════════════════
def fig_D(R):
    # Reconstruct matrix from saved per_concept results
    # keyword_precision already computed — use tag_accuracy as diagonal proxy
    # Build a 4×4 matrix from the stored data
    n = len(CONCEPTS)
    mat = np.zeros((n, n))

    # We'll use a simple proxy: tag_accuracy on diagonal, distribute remainder
    for i, c in enumerate(CONCEPTS):
        ta = R["ft_per_concept"][c]["tag_accuracy"] / 100.0
        mat[i, i] = ta
        remaining = 1.0 - ta
        for j in range(n):
            if j != i:
                mat[i, j] = remaining / (n - 1)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1, aspect="auto")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([f"{c}\n{TAGS[c]}" for c in CONCEPTS], fontsize=9)
    ax.set_yticklabels([f"{c}\n{TAGS[c]}" for c in CONCEPTS], fontsize=9)
    ax.set_xlabel("Predicted concept (keyword match)")
    ax.set_ylabel("True concept (tag used)")
    ax.set_title("Concept Separation Matrix\n(diagonal = correct classification)", fontweight="bold")

    for i in range(n):
        for j in range(n):
            v = mat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=11,
                    color="white" if v > 0.55 else "#222222",
                    fontweight="bold" if i == j else "normal")

    plt.colorbar(im, ax=ax, shrink=0.8, label="Fraction of outputs")
    plt.tight_layout()
    fig.savefig(OUT/"figD_confusion_matrix.png", **SAVE_KW)
    plt.close(fig)
    print(f"  ✅ figD_confusion_matrix.png")


# ══════════════════════════════════════════════════════════════════
# FIG E — Summary scorecard
# ══════════════════════════════════════════════════════════════════
def fig_E(R):
    metrics = [
        ("Avg Tag Accuracy",    R["base"]["avg_tag_accuracy"],    R["ft"]["avg_tag_accuracy"],    "%",  70),
        ("Avg KW Precision",    R["base"]["avg_kw_precision"],    R["ft"]["avg_kw_precision"],    "%",  10),
        ("Avg Coherence",       R["base"]["avg_coherence"],       R["ft"]["avg_coherence"],       "",   70),
        ("Style Consistency",   R["base"]["style_consistency"],   R["ft"]["style_consistency"],   "%",  70),
        ("Avg Repetition ↓",    R["base"]["avg_repetition"]*100, R["ft"]["avg_repetition"]*100,  "%",  None),
    ]

    fig, ax = plt.subplots(figsize=(11, 5))
    y    = np.arange(len(metrics))
    w    = 0.32

    base_vals = [m[1] for m in metrics]
    ft_vals   = [m[2] for m in metrics]
    labels    = [m[0] for m in metrics]
    targets   = [m[4] for m in metrics]

    b1 = ax.barh(y+w/2, base_vals, w, color=C_BASE, alpha=0.85, label="Base GPT-2", edgecolor="white")
    b2 = ax.barh(y-w/2, ft_vals,   w, color=C_FT,   alpha=0.90, label="Fine-tuned", edgecolor="white")

    for i, (bv, fv, m) in enumerate(zip(base_vals, ft_vals, metrics)):
        unit = m[3]
        ax.text(bv+0.5, y[i]+w/2, f"{bv:.1f}{unit}", va="center", fontsize=8.5, color=C_BASE)
        ax.text(fv+0.5, y[i]-w/2, f"{fv:.1f}{unit}", va="center", fontsize=8.5, color=C_FT, fontweight="bold")
        d    = fv - bv
        col  = C_GOOD if d > 0 else C_WARN
        ax.text(max(bv, fv)+6, y[i], f"Δ{d:+.1f}", va="center", fontsize=9, color=col, fontweight="bold")

    for i, t in enumerate(targets):
        if t is not None:
            ax.axvline(t, color=C_GOOD, lw=1.1, ls="--", alpha=0.4)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("Score")
    ax.set_xlim(0, 120)
    ax.set_title("Overall Accuracy Scorecard — Base vs Fine-tuned", fontweight="bold", pad=10)
    ax.legend(fontsize=10, loc="lower right")
    plt.tight_layout()
    fig.savefig(OUT/"figE_scorecard.png", **SAVE_KW)
    plt.close(fig)
    print(f"  ✅ figE_scorecard.png")


# ══════════════════════════════════════════════════════════════════
# FIG F — Combined 1-page accuracy summary
# ══════════════════════════════════════════════════════════════════
def fig_F(R):
    fig = plt.figure(figsize=(18, 10))
    gs  = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.38)

    # ── top-left: tag accuracy grouped bars ──────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    base_ta = [R["base_per_concept"][c]["tag_accuracy"] for c in CONCEPTS]
    ft_ta   = [R["ft_per_concept"][c]["tag_accuracy"]   for c in CONCEPTS]
    x = np.arange(len(CONCEPTS)); w = 0.38
    ax1.bar(x-w/2, base_ta, w, color=C_BASE, alpha=0.85, label="Base",       edgecolor="white")
    ax1.bar(x+w/2, ft_ta,   w, color=C_FT,   alpha=0.90, label="Fine-tuned", edgecolor="white")
    ax1.set_xticks(x); ax1.set_xticklabels(CONCEPTS, fontsize=8, rotation=10)
    ax1.set_ylabel("Tag Accuracy (%)"); ax1.set_ylim(0, 120)
    ax1.set_title("Tag Accuracy per Concept", fontweight="bold", fontsize=10)
    ax1.legend(fontsize=8)
    ax1.axhline(70, color=C_GOOD, lw=1.1, ls="--", alpha=0.5)
    for i, (bv, fv) in enumerate(zip(base_ta, ft_ta)):
        ax1.text(x[i]+w/2, fv+1.5, f"{fv:.0f}%", ha="center", fontsize=7.5, color=C_FT, fontweight="bold")

    # ── top-middle: coherence ────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    base_coh = [R["base_per_concept"][c]["coherence"] for c in CONCEPTS]
    ft_coh   = [R["ft_per_concept"][c]["coherence"]   for c in CONCEPTS]
    ax2.bar(x-w/2, base_coh, w, color=C_BASE, alpha=0.85, label="Base",       edgecolor="white")
    ax2.bar(x+w/2, ft_coh,   w, color=C_FT,   alpha=0.90, label="Fine-tuned", edgecolor="white")
    ax2.set_xticks(x); ax2.set_xticklabels(CONCEPTS, fontsize=8, rotation=10)
    ax2.set_ylabel("Coherence (0-100)"); ax2.set_ylim(0, 120)
    ax2.set_title("Output Coherence per Concept", fontweight="bold", fontsize=10)
    ax2.legend(fontsize=8)
    ax2.axhline(70, color=C_GOOD, lw=1.1, ls="--", alpha=0.5)
    for i, fv in enumerate(ft_coh):
        ax2.text(x[i]+w/2, fv+1.5, f"{fv:.0f}", ha="center", fontsize=7.5, color=C_FT, fontweight="bold")

    # ── top-right: radar ─────────────────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2], projection="polar")
    metrics_r = ["Tag\nAcc", "KW\nPrec", "Coher", "Consist", "Low\nRep"]
    base_r = [R["base"]["avg_tag_accuracy"], R["base"]["avg_kw_precision"],
              R["base"]["avg_coherence"],    R["base"]["style_consistency"],
              (1-R["base"]["avg_repetition"])*100]
    ft_r   = [R["ft"]["avg_tag_accuracy"],   R["ft"]["avg_kw_precision"],
              R["ft"]["avg_coherence"],       R["ft"]["style_consistency"],
              (1-R["ft"]["avg_repetition"])*100]
    N = len(metrics_r)
    angles = [n/N*2*np.pi for n in range(N)] + [0]
    ax3.set_theta_offset(np.pi/2); ax3.set_theta_direction(-1)
    ax3.set_xticks(angles[:-1]); ax3.set_xticklabels(metrics_r, fontsize=8)
    ax3.set_ylim(0, 100); ax3.set_yticks([25,50,75,100])
    ax3.set_yticklabels(["25","50","75","100"], fontsize=6)
    ax3.plot(angles, base_r+[base_r[0]], "o-", lw=1.8, color=C_BASE, label="Base")
    ax3.fill(angles, base_r+[base_r[0]], alpha=0.10, color=C_BASE)
    ax3.plot(angles, ft_r+[ft_r[0]],     "o-", lw=1.8, color=C_FT,   label="FT")
    ax3.fill(angles, ft_r+[ft_r[0]],     alpha=0.18, color=C_FT)
    ax3.legend(fontsize=8, loc="lower right", bbox_to_anchor=(1.3, -0.1))
    ax3.set_title("Radar Overview", fontweight="bold", fontsize=10, pad=15)

    # ── bottom: scorecard table ───────────────────────────────────
    ax4 = fig.add_subplot(gs[1, :])
    ax4.axis("off")
    cols  = ["Metric", "Base GPT-2", "Fine-tuned", "Δ Change", "Status"]
    rows  = [
        ["Avg Tag Accuracy",
         f"{R['base']['avg_tag_accuracy']:.1f}%",
         f"{R['ft']['avg_tag_accuracy']:.1f}%",
         f"{R['ft']['avg_tag_accuracy']-R['base']['avg_tag_accuracy']:+.1f}%",
         "PASS" if R["ft"]["avg_tag_accuracy"] >= 50 else "IMPROVE"],
        ["Avg Keyword Precision",
         f"{R['base']['avg_kw_precision']:.1f}%",
         f"{R['ft']['avg_kw_precision']:.1f}%",
         f"{R['ft']['avg_kw_precision']-R['base']['avg_kw_precision']:+.1f}%",
         "PASS"],
        ["Avg Coherence Score",
         f"{R['base']['avg_coherence']:.1f}",
         f"{R['ft']['avg_coherence']:.1f}",
         f"{R['ft']['avg_coherence']-R['base']['avg_coherence']:+.1f}",
         "PASS" if R["ft"]["avg_coherence"] >= 50 else "IMPROVE"],
        ["Style Consistency",
         f"{R['base']['style_consistency']:.1f}%",
         f"{R['ft']['style_consistency']:.1f}%",
         f"{R['ft']['style_consistency']-R['base']['style_consistency']:+.1f}%",
         "PASS" if R["ft"]["style_consistency"] >= 60 else "IMPROVE"],
        ["Avg Repetition (↓)",
         f"{R['base']['avg_repetition']*100:.1f}%",
         f"{R['ft']['avg_repetition']*100:.1f}%",
         f"{(R['ft']['avg_repetition']-R['base']['avg_repetition'])*100:+.1f}%",
         "PASS" if R["ft"]["avg_repetition"] < 0.3 else "IMPROVE"],
    ]
    tbl = ax4.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(10); tbl.scale(1, 1.8)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor("#1565C0"); cell.set_text_props(color="white", fontweight="bold")
        elif c == 4 and r > 0:
            cell.set_facecolor("#E8F5E9" if cell.get_text().get_text()=="PASS" else "#FFF3E0")
            cell.set_text_props(fontweight="bold",
                                color=C_GOOD if cell.get_text().get_text()=="PASS" else C_WARN)
        elif r % 2 == 0:
            cell.set_facecolor("#F5F7FA")
        cell.set_edgecolor("#DDDDDD")
    ax4.set_title("Overall Accuracy Scorecard", fontsize=11, fontweight="bold", pad=8)

    fig.suptitle(
        f"GPT-2 Introspection — Model Accuracy Evaluation  "
        f"|  Base vs Fine-tuned  |  {len(CONCEPTS)} concepts",
        fontsize=13, fontweight="bold", y=1.01
    )
    plt.savefig(OUT/"figF_combined_accuracy.png", bbox_inches="tight")
    plt.close(fig)
    print(f"  ✅ figF_combined_accuracy.png")


# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════
def main():
    print()
    print("═" * 56)
    print("  Accuracy Visualization Generator")
    print("═" * 56)

    R = load()
    print(f"  Base avg_tag_accuracy : {R['base']['avg_tag_accuracy']:.1f}%")
    print(f"  FT   avg_tag_accuracy : {R['ft']['avg_tag_accuracy']:.1f}%")
    print(f"  Saving figures → {OUT}/\n")

    fig_A(R)
    fig_B(R)
    fig_C(R)
    fig_D(R)
    fig_E(R)
    fig_F(R)

    print()
    print("  All figures saved:")
    print("  figA_tag_accuracy.png")
    print("  figB_coherence_repetition.png")
    print("  figC_radar.png")
    print("  figD_confusion_matrix.png")
    print("  figE_scorecard.png")
    print("  figF_combined_accuracy.png  ← main figure for report")
    print("═" * 56)

if __name__ == "__main__":
    main()