"""
visualize_results.py — Research Paper Figures
===============================================
Generates publication-quality figures from outputs/eval_report.json.

Run:
    python evaluate.py        # generates eval_report.json first
    python visualize_results.py

Output files in outputs/figures/:
    fig1_performance_matrix.png   — 10-point score breakdown
    fig2_introspection_curve.png  — CVS sweep (activation vs α)
    fig3_baseline_vs_models.png   — 3-way text comparison
    fig4_feature_heatmap.png      — top-K feature activations
    fig5_paper_summary.png        — combined 1-page summary figure
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import numpy as np

# ── Style ──────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family"       : "DejaVu Sans",
    "font.size"         : 11,
    "axes.titlesize"    : 13,
    "axes.titleweight"  : "bold",
    "axes.labelsize"    : 11,
    "axes.spines.top"   : False,
    "axes.spines.right" : False,
    "axes.grid"         : True,
    "grid.alpha"        : 0.25,
    "grid.linestyle"    : "--",
    "figure.dpi"        : 150,
    "savefig.dpi"       : 200,
    "savefig.facecolor" : "white",
})
SAVE_KW = {"bbox_inches": "tight"}

C_BLUE   = "#1565C0"
C_ORANGE = "#E65100"
C_GREEN  = "#2E7D32"
C_PURPLE = "#6A1B9A"
C_GRAY   = "#546E7A"
C_TEAL   = "#00695C"
C_PASS   = "#43A047"
C_FAIL   = "#E53935"

OUT_DIR = Path("outputs/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_report():
    p = Path("outputs/eval_report.json")
    if not p.exists():
        print("ERROR: outputs/eval_report.json not found.")
        print("Run: python evaluate.py  first.")
        sys.exit(1)
    with open(p) as f:
        return json.load(f)


# ══════════════════════════════════════════════════════════════════
# FIG 1 — PERFORMANCE MATRIX BAR CHART
# ══════════════════════════════════════════════════════════════════
def fig1_performance_matrix(R):
    sc = R["score"]["breakdown"]
    dt = R["score"]["details"]
    total = R["score"]["total"]

    labels = [
        "1. Model + SAE loaded",
        "2. Baseline coherent",
        "3. Steered coherent",
        "4. Activation Δ > 0.01",
        "5. Output text changed",
        "6. Internal divergence",
        "7. CVS > 0.25",
        "8. CVS p-val < 0.10",
        "9. Fine-tuned output",
        "10. FT ≠ SAE output",
    ]
    keys   = list(sc.keys())
    values = [sc[k] for k in keys]
    colors = [C_PASS if v else C_FAIL for v in values]

    fig, (ax_bar, ax_gauge) = plt.subplots(
        1, 2, figsize=(14, 6),
        gridspec_kw={"width_ratios": [3, 1]}
    )

    bars = ax_bar.barh(range(len(labels)), values, color=colors,
                       height=0.6, edgecolor="white", linewidth=1.2)
    ax_bar.set_yticks(range(len(labels)))
    ax_bar.set_yticklabels(labels, fontsize=10)
    ax_bar.set_xlim(0, 1.3)
    ax_bar.set_xlabel("Score (0 = fail, 1 = pass)")
    ax_bar.set_title("10-Point Performance Matrix — Metric Breakdown",
                     pad=12)
    ax_bar.invert_yaxis()

    # Value + detail annotation
    for i, (v, k) in enumerate(zip(values, keys)):
        d = dt[k][:22]
        ax_bar.text(v + 0.03, i, f"{'PASS' if v else 'FAIL'} | {d}",
                    va="center", fontsize=8.5,
                    color=C_PASS if v else C_FAIL, fontweight="bold")

    # Gauge / donut
    wedge_colors = [C_PASS, "#E8F5E9"]
    wedges, _ = ax_gauge.pie(
        [total, 10 - total],
        colors=wedge_colors,
        startangle=90,
        wedgeprops={"width": 0.55, "edgecolor": "white", "linewidth": 2},
        counterclock=False,
    )
    grade = ("Excellent" if total>=9 else "Good" if total>=7
             else "Fair" if total>=5 else "Needs work")
    ax_gauge.text(0, 0.08, f"{total}/10",  ha="center", va="center",
                  fontsize=28, fontweight="bold", color=C_BLUE)
    ax_gauge.text(0, -0.25, grade,          ha="center", va="center",
                  fontsize=13, color=C_GRAY)
    ax_gauge.set_title("Overall\nScore", pad=6)

    feat  = R.get("feat", R.get("feature", {}))
    conc  = feat.get("concept", "?")
    fid   = feat.get("primary", "?")
    alpha = feat.get("strength", "?")
    gpu   = R["sys"]["gpu"]
    ft    = R["sys"]["ft"]
    fig.suptitle(
        f"GPT-2 Introspection Audit  |  Concept: {conc}  "
        f"Feature #{fid}  α={alpha}  |  {gpu}",
        fontsize=12, y=1.01,
    )
    plt.tight_layout()
    path = OUT_DIR / "fig1_performance_matrix.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✅ Saved: {path}")


# ══════════════════════════════════════════════════════════════════
# FIG 2 — INTROSPECTION CURVE (CVS sweep)
# ══════════════════════════════════════════════════════════════════
def fig2_introspection_curve(R):
    sw      = R["sweep"]
    alphas  = sw["alphas"]
    acts    = sw["acts"]
    cvs     = sw["cvs"]
    pval    = sw["pval"]
    label   = sw["label"]
    steer   = R["steer"]
    feat    = R.get("feat", R.get("feature", {}))
    fid     = feat.get("primary", "?")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # ── Left: activation curve + trend ──
    ax = axes[0]
    ax.plot(alphas, acts, "o-", color=C_BLUE, lw=2.5, ms=9,
            markeredgecolor="white", markeredgewidth=1.5,
            label=f"Feature #{fid} activation")

    arr_a = np.array(alphas, float)
    arr_v = np.array(acts,   float)
    if np.std(arr_a) > 0 and np.std(arr_v) > 1e-8:
        z = np.polyfit(arr_a, arr_v, 1)
        trend = np.poly1d(z)(arr_a)
        ax.plot(alphas, trend, "--", color=C_ORANGE, lw=1.8,
                label=f"Linear trend (CVS = {cvs:.3f})")

    ax.fill_between(alphas, acts, alpha=0.12, color=C_BLUE)
    ax.set_xlabel("Steering Strength α")
    ax.set_ylabel(f"Feature #{fid} Mean Activation")
    ax.set_title("Introspection Curve — Causal Validity Score")
    ax.legend(fontsize=9)
    ax.annotate(
        f"CVS = {cvs:.3f}\np = {pval:.4f}\n{label}",
        xy=(0.97, 0.05), xycoords="axes fraction",
        ha="right", va="bottom", fontsize=10,
        bbox=dict(boxstyle="round,pad=0.5",
                  facecolor="#E3F2FD", edgecolor=C_BLUE, alpha=0.9),
    )

    # ── Right: activation before vs after (bar) ──
    ax2 = axes[1]
    b   = steer["baseline_act"]
    s   = steer["steered_act"]
    d   = steer["delta"]
    cos = steer["cos"]

    bars = ax2.bar(
        ["Baseline\n(α=0)", f"Steered\n(α={feat.get('strength','?')})"],
        [b, s],
        color=[C_GRAY, C_BLUE], width=0.5, edgecolor="white", linewidth=1.2,
    )
    ax2.set_ylabel("Feature Activation")
    ax2.set_title(f"Baseline vs Steered Activation\n(Feature #{fid})")
    for bar, v in zip(bars, [b, s]):
        ax2.text(bar.get_x() + bar.get_width()/2, v + max(abs(b),abs(s))*0.03,
                 f"{v:.4f}", ha="center", fontsize=10,
                 fontweight="bold", color=C_GRAY)
    ax2.annotate(
        f"Δ = {d:+.4f}\n1-cos = {steer['div']:.5f}",
        xy=(0.5, 0.85), xycoords="axes fraction",
        ha="center", fontsize=11,
        color=C_GREEN if abs(d)>0.01 else C_FAIL,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F1F8E9" if abs(d)>0.01 else "#FFEBEE"),
    )

    fig.suptitle("GPT-2 SAE Steering — Causal Validity Score Analysis",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = OUT_DIR / "fig2_introspection_curve.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✅ Saved: {path}")


# ══════════════════════════════════════════════════════════════════
# FIG 3 — 3-WAY TEXT COMPARISON TABLE
# ══════════════════════════════════════════════════════════════════
def fig3_text_comparison(R):
    gen     = R["gen"]
    ft_data = R["ft"]
    feat    = R.get("feat", R.get("feature", {}))
    concept = feat.get("concept", "?")
    tag     = feat.get("tag",     "?")
    alpha   = feat.get("strength","?")

    def wrap(text, w=55):
        """Simple word wrap."""
        words, lines, cur = text.split(), [], ""
        for wd in words:
            if len(cur) + len(wd) + 1 > w:
                lines.append(cur.strip())
                cur = wd
            else:
                cur += " " + wd
        if cur: lines.append(cur.strip())
        return "\n".join(lines[:8])  # max 8 lines

    outputs = [
        ("Baseline GPT-2\n(no steering, no tag)", gen["baseline"], C_GRAY,   gen["brep"]),
        (f"Fine-tuned GPT-2\n(tag: {tag})",        ft_data["out"],  C_GREEN,  0.0),
        (f"SAE-steered GPT-2\n(α={alpha})",         gen["steered"],  C_BLUE,   gen["srep"]),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 6))
    fig.suptitle(
        f"Three-Way Output Comparison  |  Concept: {concept}  "
        f"|  Prompt: \"{gen['prompt'][:55]}\"",
        fontsize=11, fontweight="bold", y=1.01
    )

    for ax, (title, text, color, rep) in zip(axes, outputs):
        wrapped = wrap(text)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.axis("off")

        # Title box
        ax.add_patch(mpatches.FancyBboxPatch(
            (0, 0.88), 1, 0.12, boxstyle="round,pad=0.02",
            facecolor=color, alpha=0.15, transform=ax.transAxes,
            linewidth=2, edgecolor=color,
        ))
        ax.text(0.5, 0.94, title, ha="center", va="center",
                fontsize=10, fontweight="bold", color=color,
                transform=ax.transAxes)

        # Text box
        ax.add_patch(mpatches.FancyBboxPatch(
            (0, 0.05), 1, 0.82, boxstyle="round,pad=0.02",
            facecolor="#F8F9FA", transform=ax.transAxes,
            linewidth=1.2, edgecolor="#DEE2E6",
        ))
        ax.text(0.05, 0.83, wrapped, ha="left", va="top",
                fontsize=9.5, transform=ax.transAxes,
                color="#212529", linespacing=1.5,
                fontfamily="DejaVu Sans")

        # Metrics footer
        tdiv = text_div_simple(gen["baseline"], text)
        ax.text(0.5, 0.02,
                f"Repetition: {rep:.2f}  |  Divergence from baseline: {tdiv:.2f}",
                ha="center", va="bottom", fontsize=8.5,
                color=C_GRAY, transform=ax.transAxes)

    plt.tight_layout()
    path = OUT_DIR / "fig3_baseline_vs_models.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✅ Saved: {path}")


def text_div_simple(a, b):
    wa, wb = set(a.lower().split()), set(b.lower().split())
    u = wa | wb
    return 0.0 if not u else 1.0 - len(wa & wb) / len(u)


# ══════════════════════════════════════════════════════════════════
# FIG 4 — CVS + FEATURE DISCOVERY BAR
# ══════════════════════════════════════════════════════════════════
def fig4_feature_discovery(R):
    feat = R.get("feat", R.get("feature", {}))
    top5_idx  = feat.get("top5",      [0,1,2,3,4])
    top5_vals = feat.get("top5_vals", [1.0,0.8,0.6,0.4,0.2])
    concept   = feat.get("concept",   "confusion")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # ── Left: feature discovery bar ──
    colors = [C_BLUE if i==0 else C_GRAY for i in range(len(top5_idx))]
    bars   = ax1.barh(
        [f"Feature #{i}" for i in reversed(top5_idx)],
        list(reversed(top5_vals)),
        color=list(reversed(colors)),
        height=0.55, edgecolor="white",
    )
    ax1.set_xlabel("Activation Difference (concept − neutral)")
    ax1.set_title(f"Top-5 GPT-2 SAE Features for '{concept}'\n(contrastive activation discovery)")
    for bar, v in zip(bars, reversed(top5_vals)):
        ax1.text(v + max(top5_vals)*0.02, bar.get_y()+bar.get_height()/2,
                 f"+{v:.3f}", va="center", fontsize=9, color=C_BLUE,
                 fontweight="bold")
    ax1.axvline(0, color=C_GRAY, lw=0.8, ls="--", alpha=0.5)

    primary = top5_idx[0] if top5_idx else 0
    ax1.annotate(
        f"Selected: Feature #{primary}\n(highest Δ activation)",
        xy=(top5_vals[0] if top5_vals else 0, len(top5_vals)-1),
        xytext=(0.55, 0.92), textcoords="axes fraction",
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.5),
        fontsize=9, color=C_ORANGE, fontweight="bold",
    )

    # ── Right: sweep texts repetition across α ──
    sw = R["sweep"]
    sw_texts = sw.get("texts", [])
    if sw_texts:
        alphas_t = [t["alpha"] for t in sw_texts]
        reps     = [t["rep"]   for t in sw_texts]
        ax2.plot(alphas_t, reps, "s-", color=C_ORANGE, lw=2, ms=8,
                 markeredgecolor="white", label="Repetition ratio")
        ax2.axhline(0.55, color=C_FAIL, lw=1.5, ls="--", alpha=0.7,
                    label="Incoherence threshold (0.55)")
        ax2.fill_between(alphas_t, reps, 0, alpha=0.1, color=C_ORANGE)
        ax2.set_ylim(0, 1)
        ax2.set_xlabel("Steering Strength α")
        ax2.set_ylabel("Repetition Ratio (lower = better)")
        ax2.set_title("Output Coherence Across Steering Strengths")
        ax2.legend(fontsize=9)
    else:
        ax2.text(0.5, 0.5, "No sweep texts available\nRun evaluate.py",
                 ha="center", va="center", transform=ax2.transAxes, color=C_GRAY)
        ax2.axis("off")

    fig.suptitle("SAE Feature Discovery and Generation Quality",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = OUT_DIR / "fig4_feature_discovery.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✅ Saved: {path}")


# ══════════════════════════════════════════════════════════════════
# FIG 5 — COMBINED 1-PAGE PAPER SUMMARY (main figure)
# ══════════════════════════════════════════════════════════════════
def fig5_paper_summary(R):
    sw   = R["sweep"]
    sc   = R["score"]["breakdown"]
    gen  = R["gen"]
    ft   = R["ft"]
    steer= R["steer"]
    feat = R.get("feat", R.get("feature", {}))
    fid  = feat.get("primary",  0)
    conc = feat.get("concept",  "confusion")
    alpha= feat.get("strength", 20)
    total= R["score"]["total"]
    cvs  = sw["cvs"]
    pval = sw["pval"]

    fig = plt.figure(figsize=(18, 11), constrained_layout=True)
    gs  = gridspec.GridSpec(3, 4, figure=fig,
                             hspace=0.45, wspace=0.38)

    # ─────────────────────────────────────────────────────────────
    # Row 0, col 0: score donut
    ax0 = fig.add_subplot(gs[0, 0])
    wedge_colors = [C_PASS, "#E8F5E9"]
    ax0.pie(
        [total, 10-total],
        colors=wedge_colors, startangle=90,
        wedgeprops={"width": 0.52, "edgecolor": "white", "linewidth": 2},
        counterclock=False,
    )
    grade = "Excellent" if total>=9 else "Good" if total>=7 else "Fair" if total>=5 else "Needs work"
    ax0.text(0, 0.08,  f"{total}/10", ha="center", va="center",
             fontsize=24, fontweight="bold", color=C_BLUE)
    ax0.text(0, -0.22, grade,         ha="center", va="center",
             fontsize=11, color=C_GRAY)
    ax0.set_title("Overall\nScore", fontsize=11, fontweight="bold")

    # ─────────────────────────────────────────────────────────────
    # Row 0, col 1-2: metric pass/fail heatmap
    ax1 = fig.add_subplot(gs[0, 1:3])
    keys   = list(sc.keys())
    values = np.array([[sc[k] for k in keys]])
    colors_map = matplotlib.colors.ListedColormap([C_FAIL, C_PASS])
    im = ax1.imshow(values, cmap=colors_map, vmin=0, vmax=1,
                    aspect="auto", interpolation="none")
    ax1.set_xticks(range(len(keys)))
    ax1.set_xticklabels(
        [f"M{i+1}" for i in range(len(keys))],
        fontsize=9,
    )
    ax1.set_yticks([])
    for j, k in enumerate(keys):
        ax1.text(j, 0, "✓" if sc[k] else "✗", ha="center", va="center",
                 fontsize=14, color="white", fontweight="bold")
    ax1.set_title("Metric Scores  (M1–M10)", fontsize=11, fontweight="bold")
    metric_names = ["Load","Base\ncoh","Steer\ncoh","Δ>0.01",
                    "Text\ncng","Diverg","CVS\n>0.25","p<0.10",
                    "FT\nout","FT≠\nSAE"]
    ax1.set_xticklabels(metric_names, fontsize=8)

    # ─────────────────────────────────────────────────────────────
    # Row 0, col 3: activation bar
    ax2 = fig.add_subplot(gs[0, 3])
    b, s = steer["baseline_act"], steer["steered_act"]
    ax2.bar(["Baseline", "Steered"], [b, s],
            color=[C_GRAY, C_BLUE], width=0.5,
            edgecolor="white", linewidth=1.2)
    ax2.set_title(f"Feature #{fid}\nActivation", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Mean Activation")
    d = steer["delta"]
    ax2.text(0.5, max(b,s)*1.05,
             f"Δ = {d:+.4f}",
             ha="center", fontsize=10, color=C_GREEN if abs(d)>0.01 else C_FAIL,
             fontweight="bold")

    # ─────────────────────────────────────────────────────────────
    # Row 1 full width: CVS curve
    ax3 = fig.add_subplot(gs[1, :])
    alphas = sw["alphas"]; acts = sw["acts"]
    ax3.plot(alphas, acts, "o-", color=C_BLUE, lw=2.5, ms=8,
             markeredgecolor="white", markeredgewidth=1.5,
             label=f"Feature #{fid} activation @ hook_resid_pre (Layer {6})")
    arr_a = np.array(alphas, float); arr_v = np.array(acts, float)
    if np.std(arr_a) > 0 and np.std(arr_v) > 1e-8:
        z = np.polyfit(arr_a, arr_v, 1)
        ax3.plot(alphas, np.poly1d(z)(arr_a), "--",
                 color=C_ORANGE, lw=2,
                 label=f"Linear trend  (CVS = {cvs:.3f},  p = {pval:.4f})")
    ax3.fill_between(alphas, acts, alpha=0.1, color=C_BLUE)
    ax3.set_xlabel("Steering Strength  α", fontsize=11)
    ax3.set_ylabel("SAE Feature Activation", fontsize=11)
    ax3.set_title("Introspection Curve — Causal Validity Score (CVS)",
                  fontsize=12, fontweight="bold")
    ax3.legend(fontsize=10)

    cvs_color = C_GREEN if cvs>0.4 else C_ORANGE if cvs>0.2 else C_FAIL
    ax3.annotate(
        f"CVS = {cvs:.3f}  ({sw['label']})\np-value = {pval:.4f}",
        xy=(0.97, 0.92), xycoords="axes fraction",
        ha="right", va="top", fontsize=11,
        color=cvs_color, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white",
                  edgecolor=cvs_color, alpha=0.9),
    )

    # ─────────────────────────────────────────────────────────────
    # Row 2: three text boxes
    texts = [
        ("Baseline GPT-2\n(no steering)", gen["baseline"], C_GRAY, gen["brep"]),
        (f"Fine-tuned GPT-2\n({feat.get('tag','[TAG]')})", ft["out"], C_GREEN, 0.0),
        (f"SAE-steered GPT-2\n(α = {alpha})", gen["steered"], C_BLUE, gen["srep"]),
    ]

    for col, (title, text, color, rep) in enumerate(texts):
        ax = fig.add_subplot(gs[2, col])
        ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis("off")

        # header
        ax.add_patch(mpatches.FancyBboxPatch(
            (0, 0.87), 1, 0.13, boxstyle="round,pad=0.02",
            facecolor=color, alpha=0.18, transform=ax.transAxes,
            linewidth=1.5, edgecolor=color,
        ))
        ax.text(0.5, 0.935, title, ha="center", va="center",
                fontsize=9, fontweight="bold", color=color,
                transform=ax.transAxes)

        # body
        ax.add_patch(mpatches.FancyBboxPatch(
            (0, 0.05), 1, 0.82, boxstyle="round,pad=0.02",
            facecolor="#F8F9FA", transform=ax.transAxes,
            linewidth=1, edgecolor="#DEE2E6",
        ))
        words  = text.split()
        snippet = " ".join(words[:55]) + ("..." if len(words)>55 else "")
        # simple wrap
        wrapped = []
        line, w = "", 42
        for wd in snippet.split():
            if len(line)+len(wd)+1 > w:
                wrapped.append(line.strip()); line = wd
            else:
                line += " " + wd
        if line: wrapped.append(line.strip())
        ax.text(0.04, 0.84, "\n".join(wrapped[:7]),
                ha="left", va="top", fontsize=8.5,
                transform=ax.transAxes, color="#212529",
                linespacing=1.55, fontfamily="DejaVu Sans")

        td = text_div_simple(gen["baseline"], text)
        ax.text(0.5, 0.02,
                f"Rep={rep:.2f}  Div={td:.2f}",
                ha="center", va="bottom", fontsize=8,
                color=C_GRAY, transform=ax.transAxes)

    # Col 3 row 2: summary stats table
    ax_t = fig.add_subplot(gs[2, 3])
    ax_t.axis("off")
    tbl_data = [
        ["Metric",         "Value"],
        ["Score",          f"{total}/10"],
        ["CVS",            f"{cvs:.4f}"],
        ["p-value",        f"{pval:.4f}"],
        ["Δ activation",   f"{steer['delta']:+.4f}"],
        ["1 - cosine",     f"{steer['div']:.5f}"],
        ["Baseline rep",   f"{gen['brep']:.3f}"],
        ["Steered rep",    f"{gen['srep']:.3f}"],
        ["Text divergence",f"{gen['tdiff']:.4f}"],
        ["FT model",       R['sys']['ft'][:16]],
        ["GPU",            R['sys']['gpu'][:16]],
    ]
    tbl = ax_t.table(
        cellText=tbl_data[1:], colLabels=tbl_data[0],
        loc="center", cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    tbl.scale(1, 1.35)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor(C_BLUE)
            cell.set_text_props(color="white", fontweight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#EEF2F7")
        cell.set_edgecolor("#DEE2E6")
    ax_t.set_title("Summary Statistics", fontsize=10, fontweight="bold", pad=8)

    # ─────────────────────────────────────────────────────────────
    fig.suptitle(
        f"GPT-2 Introspection Audit  ·  Concept: {conc}  ·  "
        f"Feature #{fid}  ·  SAE: gpt2-small-res-jb  ·  Layer 6  ·  {R['sys']['gpu']}",
        fontsize=12, fontweight="bold", y=1.005,
    )

    path = OUT_DIR / "fig5_paper_summary.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✅ Saved: {path}")


# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════
def main():
    print()
    print("═" * 56)
    print("  GPT-2 Introspection — Research Paper Figures")
    print("═" * 56)

    R = load_report()
    total  = R["score"]["total"]
    feat   = R.get("feat", R.get("feature", {}))
    conc   = feat.get("concept", "?")
    cvs    = R["sweep"]["cvs"]
    delta  = R["steer"]["delta"]

    print(f"\n  Loaded: outputs/eval_report.json")
    print(f"  Concept   : {conc}")
    print(f"  Score     : {total}/10")
    print(f"  CVS       : {cvs:.4f}")
    print(f"  Δ act     : {delta:+.5f}")
    print(f"\n  Generating figures → {OUT_DIR}/")
    print()

    fig1_performance_matrix(R)
    fig2_introspection_curve(R)
    fig3_text_comparison(R)
    fig4_feature_discovery(R)
    fig5_paper_summary(R)

    print()
    print("═" * 56)
    print("  All figures saved to outputs/figures/")
    print()
    print("  fig1_performance_matrix.png  — 10-point score breakdown")
    print("  fig2_introspection_curve.png — CVS sweep + activation Δ")
    print("  fig3_baseline_vs_models.png  — 3-way text comparison")
    print("  fig4_feature_discovery.png   — feature discovery + coherence")
    print("  fig5_paper_summary.png       — combined 1-page paper figure")
    print("═" * 56)


if __name__ == "__main__":
    main()
    