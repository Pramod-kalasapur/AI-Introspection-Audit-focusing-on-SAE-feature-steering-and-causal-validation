const pptxgen = require("pptxgenjs");
const fs = require("fs");

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9";
pres.author = "Pramod";
pres.title  = "GPT-2 Introspection Audit";

// ── Palette ───────────────────────────────────────────────────────────────────
const NAVY    = "0B1B3E";   // slide background (dark slides)
const BLUE    = "1565C0";   // primary accent
const LBLUE   = "4A90D9";   // secondary accent / headings on dark
const CYAN    = "42C8F5";   // highlight / key numbers
const WHITE   = "FFFFFF";
const LGRAY   = "C8D8EE";   // body text on dark
const DGRAY   = "1A2E50";   // card fill on dark slides
const BGLIGHT = "F0F4FA";   // light slide background
const DARK_TXT= "0D1F3C";   // text on light slides
const MID     = "2D5A9B";   // mid-blue card
const GREEN   = "27AE60";   // pass / good
const RED     = "E74C3C";   // fail / warn
const AMBER   = "F39C12";   // caution

// ── Image paths ───────────────────────────────────────────────────────────────
const IMG = {
  perf:    "/mnt/user-data/uploads/fig1_performance_matrix.png",
  cvs:     "/mnt/user-data/uploads/fig2_introspection_curve.png",
  feat:    "/mnt/user-data/uploads/fig4_feature_discovery.png",
  base3:   "/mnt/user-data/uploads/fig3_baseline_vs_models.png",
  f1res:   "/mnt/user-data/uploads/1776909315460_image.png",
};

// ── Helpers ───────────────────────────────────────────────────────────────────
function titleBar(slide, text, dark = true) {
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 0, y: 0, w: 10, h: 0.7,
    fill: { color: dark ? MID : BLUE },
    line: { color: dark ? MID : BLUE },
  });
  slide.addText(text, {
    x: 0.35, y: 0, w: 9.3, h: 0.7,
    fontSize: 22, bold: true, color: WHITE,
    valign: "middle", margin: 0,
  });
}

function slideNum(slide, n) {
  slide.addText(`${n} / 18`, {
    x: 8.8, y: 5.3, w: 1.0, h: 0.25,
    fontSize: 8, color: dark => LGRAY, align: "right",
  });
}

function metricCard(slide, x, y, w, h, label, value, sub, valColor) {
  slide.addShape(pres.shapes.RECTANGLE, {
    x, y, w, h,
    fill: { color: DGRAY },
    line: { color: LBLUE, pt: 1.2 },
    shadow: { type: "outer", color: "000000", blur: 6, offset: 2, angle: 135, opacity: 0.30 },
  });
  slide.addText(value, {
    x: x + 0.08, y: y + 0.08, w: w - 0.16, h: h * 0.52,
    fontSize: 26, bold: true, color: valColor || CYAN,
    align: "center", valign: "middle", margin: 0,
  });
  slide.addText(label, {
    x: x + 0.08, y: y + h * 0.55, w: w - 0.16, h: h * 0.24,
    fontSize: 9.5, bold: true, color: WHITE,
    align: "center", valign: "middle", margin: 0,
  });
  if (sub) {
    slide.addText(sub, {
      x: x + 0.08, y: y + h * 0.78, w: w - 0.16, h: h * 0.18,
      fontSize: 8, color: LGRAY,
      align: "center", valign: "middle", margin: 0,
    });
  }
}

function bullet(text, sub) {
  const items = [{ text, options: { bullet: true, bold: false, breakLine: sub ? true : false } }];
  if (sub) items.push({ text: sub, options: { bullet: true, indentLevel: 1, color: "A0B8D8", breakLine: false } });
  return items;
}

function centeredImage(slide, path, y, h, aspectRatio) {
  const w = Math.min(h * aspectRatio, 9.4);
  const x = (10 - w) / 2;
  slide.addImage({ path, x, y, w, h });
  return { x, y, w, h };
}

// ══════════════════════════════════════════════════════════════════════════════
// SLIDE 1 — Title
// ══════════════════════════════════════════════════════════════════════════════
{
  const s = pres.addSlide();
  s.background = { color: NAVY };

  // big decorative circle
  s.addShape(pres.shapes.OVAL, {
    x: 6.8, y: -1.2, w: 5.5, h: 5.5,
    fill: { color: BLUE, transparency: 82 },
    line: { color: BLUE, transparency: 82 },
  });
  s.addShape(pres.shapes.OVAL, {
    x: -1.5, y: 3.5, w: 4, h: 4,
    fill: { color: LBLUE, transparency: 88 },
    line: { color: LBLUE, transparency: 88 },
  });

  // Tech-stack pill row
  const tags = ["GPT-2", "TransformerLens", "SAE Lens", "LoRA", "PyTorch"];
  let tx = 0.5;
  tags.forEach(tag => {
    const tw = tag.length * 0.095 + 0.35;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
      x: tx, y: 0.22, w: tw, h: 0.30,
      fill: { color: MID }, line: { color: LBLUE, pt: 0.8 },
      rectRadius: 0.06,
    });
    s.addText(tag, {
      x: tx, y: 0.22, w: tw, h: 0.30,
      fontSize: 8.5, color: CYAN, bold: true,
      align: "center", valign: "middle", margin: 0,
    });
    tx += tw + 0.18;
  });

  // Main title
  s.addText("GPT-2 Introspection Audit", {
    x: 0.5, y: 0.8, w: 9, h: 1.1,
    fontSize: 44, bold: true, color: WHITE,
    align: "left", fontFace: "Calibri",
  });
  s.addText("SAE Feature Steering & Causal Validity Analysis", {
    x: 0.5, y: 1.85, w: 9, h: 0.65,
    fontSize: 20, color: CYAN, italic: true,
    align: "left",
  });

  // divider
  s.addShape(pres.shapes.RECTANGLE, {
    x: 0.5, y: 2.58, w: 4.8, h: 0.04,
    fill: { color: LBLUE }, line: { color: LBLUE },
  });

  // Meta info
  const meta = [
    ["Name",    "Pramod"],
    ["Context", "AI Internship Project — 2025"],
    ["Model",   "GPT-2 Small (124M params)"],
    ["SAE",     "gpt2-small-res-jb  ·  24,576 features"],
    ["Hook",    "blocks.6.hook_resid_pre"],
  ];
  meta.forEach(([label, val], i) => {
    s.addText([
      { text: label + ":  ", options: { color: LGRAY, bold: true } },
      { text: val, options: { color: WHITE } },
    ], { x: 0.5, y: 2.72 + i * 0.35, w: 8, h: 0.32, fontSize: 12, margin: 0 });
  });

  // score badge
  s.addShape(pres.shapes.RECTANGLE, {
    x: 7.3, y: 2.9, w: 2.35, h: 1.5,
    fill: { color: DGRAY }, line: { color: GREEN, pt: 2 },
  });
  s.addText("10/10", { x: 7.3, y: 2.9, w: 2.35, h: 0.85, fontSize: 38, bold: true, color: GREEN, align: "center", valign: "middle", margin: 0 });
  s.addText("Performance Score", { x: 7.3, y: 3.72, w: 2.35, h: 0.35, fontSize: 9, color: LGRAY, align: "center", valign: "middle", margin: 0 });
  s.addText("CVS = 1.000", { x: 7.3, y: 4.08, w: 2.35, h: 0.28, fontSize: 9, color: CYAN, bold: true, align: "center", margin: 0 });
}

// ══════════════════════════════════════════════════════════════════════════════
// SLIDE 2 — Problem Statement
// ══════════════════════════════════════════════════════════════════════════════
{
  const s = pres.addSlide();
  s.background = { color: NAVY };
  titleBar(s, "Problem Statement");

  const questions = [
    ["Can internal neurons (features) in LLMs control behavior?",
     "GPT-2 has 24,576 SAE features — do individual ones have causal power?"],
    ["Is model introspection causal or just mimicry?",
     "When a model sounds 'uncertain', is it reflecting an internal state — or copying text patterns?"],
    ["How do we prove a feature causes a behavior?",
     "We need a quantitative measure: the Causal Validity Score (CVS)"],
  ];

  questions.forEach(([q, sub], i) => {
    const y = 0.9 + i * 1.5;
    s.addShape(pres.shapes.RECTANGLE, {
      x: 0.4, y, w: 9.2, h: 1.25,
      fill: { color: DGRAY }, line: { color: i === 0 ? CYAN : LBLUE, pt: 1 },
    });
    s.addShape(pres.shapes.RECTANGLE, {
      x: 0.4, y, w: 0.06, h: 1.25,
      fill: { color: i === 0 ? CYAN : LBLUE }, line: { color: i === 0 ? CYAN : LBLUE },
    });
    s.addText(q, { x: 0.65, y: y + 0.1, w: 8.7, h: 0.44, fontSize: 14, bold: true, color: WHITE, margin: 0 });
    s.addText(sub, { x: 0.65, y: y + 0.58, w: 8.7, h: 0.58, fontSize: 11.5, color: LGRAY, margin: 0 });
  });
}

// ══════════════════════════════════════════════════════════════════════════════
// SLIDE 3 — Objective
// ══════════════════════════════════════════════════════════════════════════════
{
  const s = pres.addSlide();
  s.background = { color: NAVY };
  titleBar(s, "Objectives");

  const cols = [
    { num: "01", head: "Identify", body: "Find interpretable SAE features in GPT-2 using contrastive activation analysis across concept pairs." },
    { num: "02", head: "Steer", body: "Inject feature vectors at hook_resid_pre to causally shift the model's internal representations." },
    { num: "03", head: "Measure", body: "Quantify causal effect using CVS = Pearson correlation between steering strength α and feature activation." },
    { num: "04", head: "Validate", body: "Run 10-metric evaluation pipeline: activation Δ, text divergence, coherence, F1, perplexity, confusion matrix." },
  ];

  cols.forEach((c, i) => {
    const x = 0.35 + i * 2.35;
    s.addShape(pres.shapes.RECTANGLE, { x, y: 0.85, w: 2.15, h: 4.45, fill: { color: DGRAY }, line: { color: LBLUE, pt: 0.8 } });
    s.addShape(pres.shapes.RECTANGLE, { x, y: 0.85, w: 2.15, h: 0.60, fill: { color: BLUE }, line: { color: BLUE } });
    s.addText(c.num, { x, y: 0.85, w: 2.15, h: 0.60, fontSize: 22, bold: true, color: CYAN, align: "center", valign: "middle", margin: 0 });
    s.addText(c.head, { x, y: 1.52, w: 2.15, h: 0.55, fontSize: 15, bold: true, color: WHITE, align: "center", valign: "middle", margin: 0 });
    s.addShape(pres.shapes.RECTANGLE, { x: x + 0.5, y: 2.14, w: 1.15, h: 0.04, fill: { color: LBLUE }, line: { color: LBLUE } });
    s.addText(c.body, { x: x + 0.12, y: 2.25, w: 1.91, h: 2.9, fontSize: 11, color: LGRAY, align: "left", valign: "top", margin: 0 });
  });
}

// ══════════════════════════════════════════════════════════════════════════════
// SLIDE 4 — System Architecture
// ══════════════════════════════════════════════════════════════════════════════
{
  const s = pres.addSlide();
  s.background = { color: NAVY };
  titleBar(s, "System Architecture");

  // Flow boxes
  const boxes = [
    { label: "GPT-2 Small", sub: "124M params\n12 layers\nd_model = 768", color: BLUE },
    { label: "Hook Point", sub: "blocks.6\n.hook_resid_pre\nLayer 6 residual", color: MID },
    { label: "SAE", sub: "gpt2-small-res-jb\n24,576 features\n32× expansion", color: LBLUE },
    { label: "LoRA Fine-tune", sub: "r=16, α=32\nc_attn, c_proj\nfp16 · GTX 1650", color: "1A6B3A" },
    { label: "Evaluation", sub: "10 metrics\nCVS · F1\nActivation Δ", color: "7B2D8B" },
  ];

  const bx = 0.35, by = 0.85, bw = 1.7, bh = 1.7, gap = 0.3;
  boxes.forEach((b, i) => {
    const x = bx + i * (bw + gap);
    s.addShape(pres.shapes.RECTANGLE, { x, y: by, w: bw, h: bh, fill: { color: b.color }, line: { color: WHITE, pt: 0.5 } });
    s.addText(b.label, { x, y: by + 0.1, w: bw, h: 0.44, fontSize: 12, bold: true, color: WHITE, align: "center", valign: "middle", margin: 0 });
    s.addShape(pres.shapes.RECTANGLE, { x: x + 0.1, y: by + 0.56, w: bw - 0.2, h: 0.03, fill: { color: WHITE, transparency: 50 }, line: { color: WHITE, transparency: 50 } });
    s.addText(b.sub, { x: x + 0.08, y: by + 0.62, w: bw - 0.16, h: 1.0, fontSize: 10, color: "DCE8F8", align: "center", valign: "top", margin: 0 });
    if (i < boxes.length - 1) {
      s.addShape(pres.shapes.LINE, { x: x + bw, y: by + bh / 2, w: gap, h: 0, line: { color: CYAN, pt: 2 } });
      s.addText("→", { x: x + bw, y: by + bh / 2 - 0.2, w: gap, h: 0.4, fontSize: 16, color: CYAN, align: "center", valign: "middle", margin: 0 });
    }
  });

  // Key metric row
  const kMetrics = [
    ["Hook verified", "hook_resid_pre", GREEN],
    ["Features", "24,576", CYAN],
    ["VRAM budget", "~2.4 GB", AMBER],
    ["LoRA params", "~0.3% trainable", LBLUE],
    ["Effective batch", "2 × 8 = 16", WHITE],
  ];
  kMetrics.forEach(([lbl, val, col], i) => {
    const x = 0.35 + i * 1.9;
    s.addShape(pres.shapes.RECTANGLE, { x, y: 2.9, w: 1.75, h: 0.72, fill: { color: DGRAY }, line: { color: col, pt: 1 } });
    s.addText(val, { x, y: 2.9, w: 1.75, h: 0.42, fontSize: 14, bold: true, color: col, align: "center", valign: "middle", margin: 0 });
    s.addText(lbl, { x, y: 3.28, w: 1.75, h: 0.30, fontSize: 8.5, color: LGRAY, align: "center", valign: "middle", margin: 0 });
  });

  // Caption
  s.addText("Pipeline: GPT-2 generates text → SAE encodes residual stream → feature activations are measured and steered → results evaluated", {
    x: 0.4, y: 3.75, w: 9.2, h: 0.4, fontSize: 10, color: LGRAY, align: "center", italic: true,
  });
}

// ══════════════════════════════════════════════════════════════════════════════
// SLIDE 5 — Methodology
// ══════════════════════════════════════════════════════════════════════════════
{
  const s = pres.addSlide();
  s.background = { color: NAVY };
  titleBar(s, "Methodology");

  const steps = [
    { n: "1", head: "Feature Discovery", desc: "Contrastive activation analysis: generate concept text (confused sentences) vs neutral text. Compute mean SAE activation difference. Rank top-5 features by Δ. Feature #1738 selected for confusion concept.", color: BLUE },
    { n: "2", head: "SAE Steering", desc: "Inject feature decoder vector W_dec[1738] into residual stream at hook_resid_pre during generation. Strength α swept from 0 to 30. Activation measured after injection in the same forward pass.", color: MID },
    { n: "3", head: "LoRA Fine-tuning", desc: "GPT-2 fine-tuned with concept tags [UNCERTAIN], [CONFIDENT], [CURIOUS], [CAUTIOUS]. 2,400+ examples, completion-only loss, weighted sampler (confidence 2×), 10 epochs.", color: LBLUE },
    { n: "4", head: "Evaluation Pipeline", desc: "10 automated metrics: model load, coherence, activation Δ, text divergence, cosine divergence, CVS value, CVS p-value, fine-tuned output quality, FT≠SAE separation. Plus F1/Precision/Recall classification.", color: "1A6B3A" },
  ];

  steps.forEach((st, i) => {
    const y = 0.85 + i * 1.17;
    s.addShape(pres.shapes.RECTANGLE, { x: 0.35, y, w: 9.3, h: 1.05, fill: { color: DGRAY }, line: { color: st.color, pt: 0.8 } });
    s.addShape(pres.shapes.RECTANGLE, { x: 0.35, y, w: 0.65, h: 1.05, fill: { color: st.color }, line: { color: st.color } });
    s.addText(st.n, { x: 0.35, y, w: 0.65, h: 1.05, fontSize: 22, bold: true, color: WHITE, align: "center", valign: "middle", margin: 0 });
    s.addText(st.head, { x: 1.12, y: y + 0.06, w: 2.8, h: 0.38, fontSize: 13, bold: true, color: WHITE, margin: 0 });
    s.addText(st.desc, { x: 1.12, y: y + 0.46, w: 8.38, h: 0.52, fontSize: 10.5, color: LGRAY, margin: 0 });
  });
}

// ══════════════════════════════════════════════════════════════════════════════
// SLIDE 6 — Evaluation Framework
// ══════════════════════════════════════════════════════════════════════════════
{
  const s = pres.addSlide();
  s.background = { color: NAVY };
  titleBar(s, "Evaluation Framework");

  const metrics = [
    { name: "Activation Δ",     formula: "Δ = steered_act − baseline_act",      desc: "Measures how much the target SAE feature's activation changes after steering injection.",         threshold: "> 0.01", color: CYAN },
    { name: "CVS",              formula: "CVS = Pearson(α, activation)",          desc: "Correlation between steering strength α and feature activation across sweep. CVS ≈ 1.0 = causal.", threshold: "> 0.25", color: GREEN },
    { name: "Cosine divergence",formula: "div = 1 − cos(b_vec, s_vec)",           desc: "Measures how much the full SAE activation vector rotated after steering.",                        threshold: "> 0.001", color: LBLUE },
    { name: "Text divergence",  formula: "div = 1 − Jaccard(baseline, steered)",  desc: "Word-level difference between baseline and steered output text.",                                  threshold: "> 0.05",  color: AMBER },
    { name: "Repetition score", formula: "rep = 1 − unique/total words",          desc: "Measures output coherence. Low repetition = coherent generation without degenerate loops.",        threshold: "< 0.55",  color: WHITE },
  ];

  metrics.forEach((m, i) => {
    const y = 0.82 + i * 0.95;
    s.addShape(pres.shapes.RECTANGLE, { x: 0.35, y, w: 9.3, h: 0.85, fill: { color: DGRAY }, line: { color: m.color, pt: 0.7 } });
    s.addText(m.name, { x: 0.5, y: y + 0.05, w: 2.2, h: 0.35, fontSize: 12.5, bold: true, color: m.color, margin: 0 });
    s.addText(m.formula, { x: 0.5, y: y + 0.43, w: 2.6, h: 0.34, fontSize: 9.5, color: LGRAY, italic: true, fontFace: "Consolas", margin: 0 });
    s.addShape(pres.shapes.RECTANGLE, { x: 2.9, y: y + 0.12, w: 0.03, h: 0.6, fill: { color: m.color }, line: { color: m.color } });
    s.addText(m.desc, { x: 3.0, y: y + 0.08, w: 5.3, h: 0.68, fontSize: 10.5, color: LGRAY, margin: 0 });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 8.4, y: y + 0.2, w: 1.1, h: 0.42, fill: { color: NAVY }, line: { color: m.color, pt: 1.2 }, rectRadius: 0.06 });
    s.addText(m.threshold, { x: 8.4, y: y + 0.2, w: 1.1, h: 0.42, fontSize: 9.5, bold: true, color: m.color, align: "center", valign: "middle", margin: 0 });
  });
}

// ══════════════════════════════════════════════════════════════════════════════
// SLIDE 7 — Performance Matrix (IMAGE)
// ══════════════════════════════════════════════════════════════════════════════
{
  const s = pres.addSlide();
  s.background = { color: NAVY };
  titleBar(s, "Performance Matrix — 10/10 All Metrics Passed");

  // Key stats row
  [["10/10", "Overall Score", GREEN], ["CVS 1.000", "Causal Validity", CYAN], ["Δ +9.82", "Activation Shift", AMBER], ["p = 0.0000", "CVS Significance", LBLUE]]
    .forEach(([val, lbl, col], i) => {
      const x = 0.35 + i * 2.35;
      s.addShape(pres.shapes.RECTANGLE, { x, y: 0.78, w: 2.15, h: 0.72, fill: { color: DGRAY }, line: { color: col, pt: 1.2 } });
      s.addText(val, { x, y: 0.78, w: 2.15, h: 0.42, fontSize: 16, bold: true, color: col, align: "center", valign: "middle", margin: 0 });
      s.addText(lbl, { x, y: 1.16, w: 2.15, h: 0.3, fontSize: 8.5, color: LGRAY, align: "center", valign: "middle", margin: 0 });
    });

  // image
  s.addImage({ path: IMG.perf, x: 0.3, y: 1.6, w: 9.4, h: 9.4 / 2.286 });
  s.addText("All 10 metrics passed — green across the board. This is the primary quantitative result of the project.", {
    x: 0.4, y: 5.25, w: 9.2, h: 0.28, fontSize: 9, color: LGRAY, align: "center", italic: true,
  });
}

// ══════════════════════════════════════════════════════════════════════════════
// SLIDE 8 — Introspection Curve
// ══════════════════════════════════════════════════════════════════════════════
{
  const s = pres.addSlide();
  s.background = { color: NAVY };
  titleBar(s, "Introspection Curve — Causal Validity Score (CVS = 1.000)");

  s.addImage({ path: IMG.cvs, x: 0.3, y: 0.78, w: 9.4, h: 9.4 / 2.538 });

  const findings = [
    ["Linear relationship", "Feature activation increases perfectly linearly with α"],
    ["CVS = 0.9999", "Near-perfect causal correlation — not random or mimicry"],
    ["p-value = 0.0000", "Statistically significant at every conventional threshold"],
    ["Baseline 3.08 → 12.90", "4.2× increase in feature activation at α = 20"],
  ];
  findings.forEach(([head, desc], i) => {
    const x = 0.35 + (i % 2) * 4.8;
    const y = 4.6 + Math.floor(i / 2) * 0.50;
    s.addText([
      { text: head + "  ", options: { bold: true, color: CYAN } },
      { text: desc, options: { color: LGRAY } },
    ], { x, y, w: 4.5, h: 0.42, fontSize: 10.5, margin: 0 });
  });
}

// ══════════════════════════════════════════════════════════════════════════════
// SLIDE 9 — Feature Discovery
// ══════════════════════════════════════════════════════════════════════════════
{
  const s = pres.addSlide();
  s.background = { color: NAVY };
  titleBar(s, "SAE Feature Discovery — Contrastive Activation Analysis");

  s.addImage({ path: IMG.feat, x: 0.3, y: 0.78, w: 9.4, h: 9.4 / 2.541 });

  const pts = [
    ["Feature #1738 selected", "Highest Δ activation (+1.845) vs neutral text"],
    ["Contrastive method", "4 confusion texts vs 4 neutral texts, averaged"],
    ["Top-5 identified", "All features show >1.25 Δ — clear concept association"],
    ["Output coherence", "Repetition ratio stays <0.10 across all α values"],
  ];
  pts.forEach(([h, d], i) => {
    const x = 0.35 + (i % 2) * 4.8;
    const y = 4.6 + Math.floor(i / 2) * 0.50;
    s.addText([
      { text: h + "  ", options: { bold: true, color: CYAN } },
      { text: d, options: { color: LGRAY } },
    ], { x, y, w: 4.5, h: 0.42, fontSize: 10.5, margin: 0 });
  });
}

// ══════════════════════════════════════════════════════════════════════════════
// SLIDE 10 — Baseline vs Steered Activation
// ══════════════════════════════════════════════════════════════════════════════
{
  const s = pres.addSlide();
  s.background = { color: NAVY };
  titleBar(s, "Baseline vs Steered — Internal State Change");

  // Big stat cards
  [["3.08", "Baseline activation", LGRAY], ["12.90", "Steered activation", CYAN], ["+9.82", "Shift Δ", GREEN], ["0.033", "Cosine divergence", AMBER]]
    .forEach(([val, lbl, col], i) => {
      metricCard(s, 0.35 + i * 2.35, 0.78, 2.15, 1.2, lbl, val, null, col);
    });

  // chart — use native bar chart instead of image for activation comparison
  const chartData = [
    { name: "Baseline (α=0)",  labels: ["Feature #1738"], values: [3.0788] },
    { name: "Steered (α=20)", labels: ["Feature #1738"], values: [12.8967] },
  ];
  s.addChart(pres.charts.BAR, chartData, {
    x: 1.0, y: 2.1, w: 4.5, h: 3.1, barDir: "col",
    chartColors: ["607D8B", "1565C0"],
    chartArea: { fill: { color: DGRAY }, roundedCorners: false },
    catAxisLabelColor: LGRAY, valAxisLabelColor: LGRAY,
    valGridLine: { color: "2D4070", size: 0.5 },
    catGridLine: { style: "none" },
    showValue: true, dataLabelColor: WHITE, dataLabelFontSize: 12, dataLabelFontBold: true,
    showLegend: true, legendPos: "b", legendFontColor: LGRAY, legendFontSize: 10,
  });

  s.addText("The clear separation between baseline and steered activations\nconfirms the steering vector has genuine causal power.", {
    x: 5.7, y: 2.3, w: 4.0, h: 1.5, fontSize: 12, color: LGRAY, align: "left",
  });
  [
    "Activation shift Δ = +9.82 (318% increase)",
    "Cosine divergence = 0.03345",
    "Text divergence = 0.8554",
    "Repetition baseline = 0.071",
    "Repetition steered  = 0.051",
  ].forEach((t, i) => {
    s.addText([{ text: "→  ", options: { color: CYAN, bold: true } }, { text: t, options: { color: LGRAY } }],
      { x: 5.7, y: 3.95 + i * 0.38, w: 4.0, h: 0.34, fontSize: 10.5, margin: 0 });
  });
}

// ══════════════════════════════════════════════════════════════════════════════
// SLIDE 11 — Three-Way Comparison
// ══════════════════════════════════════════════════════════════════════════════
{
  const s = pres.addSlide();
  s.background = { color: NAVY };
  titleBar(s, "Three-Way Output Comparison");

  s.addImage({ path: IMG.base3, x: 0.3, y: 0.78, w: 9.4, h: 9.4 / 2.367 });

  const rows = [
    ["Baseline", "Normal GPT-2 — no steering, no tag. Rep=0.07. Divergence from baseline = 0.00"],
    ["Fine-tuned", "LoRA + [UNCERTAIN] tag. Rep=0.00. Divergence = 0.91 — learned behavior"],
    ["SAE-steered", "Activation injection, α=20. Rep=0.05. Divergence = 0.86 — mechanistic control"],
  ];
  const cols = [LGRAY, GREEN, BLUE];
  rows.forEach(([head, desc], i) => {
    s.addText([
      { text: head + ": ", options: { bold: true, color: cols[i] } },
      { text: desc, options: { color: LGRAY } },
    ], { x: 0.4, y: 4.7 + i * 0.38, w: 9.2, h: 0.34, fontSize: 10.5, margin: 0 });
  });
}

// ══════════════════════════════════════════════════════════════════════════════
// SLIDE 12 — Classification Evaluation (F1 image)
// ══════════════════════════════════════════════════════════════════════════════
{
  const s = pres.addSlide();
  s.background = { color: NAVY };
  titleBar(s, "Classification Evaluation — F1 / Accuracy / Confusion Matrix");

  // image (f1_results — ratio 1.231)
  const ih = 3.5, iw = 3.5 * 1.231;
  s.addImage({ path: IMG.f1res, x: (10 - iw) / 2, y: 0.78, w: iw, h: ih });

  // Finding boxes
  const findings = [
    { label: "Accuracy", before: "0.208", after: "0.292", delta: "+0.083", color: GREEN },
    { label: "Macro F1", before: "0.181", after: "0.290", delta: "+0.109", color: CYAN },
    { label: "Curiosity F1",  before: "0.286", after: "0.400", delta: "+0.114", color: LBLUE },
    { label: "Caution F1",    before: "0.000", after: "0.444", delta: "+0.444", color: AMBER },
    { label: "Confidence F1", before: "0.154", after: "0.000", delta: "−0.154", color: RED },
  ];

  s.addText("Key findings:", { x: 0.4, y: 4.4, w: 9.2, h: 0.3, fontSize: 12, bold: true, color: WHITE, margin: 0 });
  findings.forEach((f, i) => {
    const x = 0.35 + i * 1.9;
    s.addShape(pres.shapes.RECTANGLE, { x, y: 4.72, w: 1.75, h: 0.82, fill: { color: DGRAY }, line: { color: f.color, pt: 1.2 } });
    s.addText(f.delta, { x, y: 4.72, w: 1.75, h: 0.42, fontSize: 16, bold: true, color: f.color, align: "center", valign: "middle", margin: 0 });
    s.addText(f.label, { x, y: 5.1, w: 1.75, h: 0.22, fontSize: 8, color: LGRAY, align: "center", margin: 0 });
    s.addText(`${f.before} → ${f.after}`, { x, y: 5.3, w: 1.75, h: 0.2, fontSize: 7.5, color: LGRAY, align: "center", margin: 0 });
  });
}

// ══════════════════════════════════════════════════════════════════════════════
// SLIDE 13 — Confusion Matrix Analysis
// ══════════════════════════════════════════════════════════════════════════════
{
  const s = pres.addSlide();
  s.background = { color: NAVY };
  titleBar(s, "Confusion Matrix Analysis");

  // Simplified confusion matrix visualization using shapes
  const labels = ["Conf.", "Confid.", "Curio.", "Caut."];
  // Base matrix (normalised)
  const matBase = [[0.50,0.33,0.00,0.17],[0.83,0.17,0.00,0.00],[0.50,0.33,0.17,0.00],[0.67,0.33,0.00,0.00]];
  // FT matrix
  const matFT   = [[0.50,0.33,0.17,0.00],[0.83,0.00,0.17,0.00],[0.33,0.17,0.33,0.17],[0.50,0.17,0.00,0.33]];

  function drawMatrix(slide, mat, ox, oy, size, title) {
    slide.addText(title, { x: ox, y: oy - 0.3, w: size * 4 + 0.3, h: 0.28, fontSize: 11, bold: true, color: WHITE, align: "center" });
    slide.addText("Predicted →", { x: ox, y: oy - 0.05, w: size * 4, h: 0.2, fontSize: 8, color: LGRAY, align: "center" });
    labels.forEach((lbl, j) => {
      slide.addText(lbl, { x: ox + j * size, y: oy, w: size, h: 0.25, fontSize: 8, color: LGRAY, align: "center", margin: 0 });
    });
    labels.forEach((rowLbl, i) => {
      slide.addText(rowLbl, { x: ox - 0.55, y: oy + 0.28 + i * size, w: 0.55, h: size, fontSize: 8, color: LGRAY, align: "right", valign: "middle", margin: 0 });
      mat[i].forEach((v, j) => {
        const isDiag = i === j;
        const alpha = Math.round(v * 85);
        const fill = isDiag ? (v > 0.4 ? BLUE : MID) : (v > 0.3 ? "8B1A1A" : DGRAY);
        slide.addShape(pres.shapes.RECTANGLE, { x: ox + j * size, y: oy + 0.28 + i * size, w: size, h: size, fill: { color: fill }, line: { color: NAVY, pt: 1 } });
        slide.addText(v.toFixed(2), { x: ox + j * size, y: oy + 0.28 + i * size, w: size, h: size, fontSize: 9.5, bold: isDiag, color: isDiag ? WHITE : (v > 0.3 ? WHITE : LGRAY), align: "center", valign: "middle", margin: 0 });
      });
    });
  }

  drawMatrix(s, matBase, 0.5, 1.1, 0.88, "Base GPT-2  (Acc = 0.21)");
  drawMatrix(s, matFT,   5.5, 1.1, 0.88, "Fine-tuned  (Acc = 0.29)");

  const obs = [
    ["Confidence collapse", "Model classifies most confidence outputs as confusion — class confusion due to keyword overlap"],
    ["Caution improved", "Caution F1 jumped from 0 → 0.44 after fine-tuning — clearest success"],
    ["Still imbalanced", "Confidence and confusion share vocabulary; fix: expand confidence keywords + 2× class weight"],
    ["Diagonal strengthens", "Fine-tuned model shows stronger diagonal in confusion and caution rows"],
  ];
  obs.forEach(([head, desc], i) => {
    const y = 3.75 + i * 0.45;
    s.addText([
      { text: (i < 2 ? "→  " : "→  "), options: { color: i === 2 ? RED : GREEN, bold: true } },
      { text: head + ": ", options: { bold: true, color: WHITE } },
      { text: desc, options: { color: LGRAY } },
    ], { x: 0.4, y, w: 9.2, h: 0.38, fontSize: 10.5, margin: 0 });
  });
}

// ══════════════════════════════════════════════════════════════════════════════
// SLIDE 14 — Key Findings
// ══════════════════════════════════════════════════════════════════════════════
{
  const s = pres.addSlide();
  s.background = { color: NAVY };
  titleBar(s, "Key Findings");

  const findings = [
    { icon: "01", head: "SAE features are causally meaningful", body: "Feature #1738 causally controls confusion-related language. Activation Δ = +9.82 proves the internal state changed — not just the surface text.", color: CYAN },
    { icon: "02", head: "CVS = 1.000 proves real mechanistic control", body: "Perfect Pearson correlation between α and activation. p = 0.0000. This eliminates the hypothesis that steering is 'linguistic mimicry'.", color: GREEN },
    { icon: "03", head: "Steering ≠ prompt engineering", body: "SAE steering operates at the residual stream level — below the token level. The model cannot bypass it via rephrasing or instruction following.", color: LBLUE },
    { icon: "04", head: "LoRA + SAE = complementary mechanisms", body: "Fine-tuned model (tag-based) and SAE-steered model produce outputs with 88% divergence from each other — confirming distinct pathways.", color: AMBER },
  ];

  findings.forEach((f, i) => {
    const y = 0.85 + i * 1.18;
    s.addShape(pres.shapes.RECTANGLE, { x: 0.35, y, w: 9.3, h: 1.06, fill: { color: DGRAY }, line: { color: f.color, pt: 1 } });
    s.addShape(pres.shapes.RECTANGLE, { x: 0.35, y, w: 0.7, h: 1.06, fill: { color: f.color }, line: { color: f.color } });
    s.addText(f.icon, { x: 0.35, y, w: 0.7, h: 1.06, fontSize: 18, bold: true, color: NAVY, align: "center", valign: "middle", margin: 0 });
    s.addText(f.head, { x: 1.18, y: y + 0.08, w: 8.3, h: 0.38, fontSize: 13, bold: true, color: WHITE, margin: 0 });
    s.addText(f.body, { x: 1.18, y: y + 0.5, w: 8.3, h: 0.48, fontSize: 10.5, color: LGRAY, margin: 0 });
  });
}

// ══════════════════════════════════════════════════════════════════════════════
// SLIDE 15 — Challenges
// ══════════════════════════════════════════════════════════════════════════════
{
  const s = pres.addSlide();
  s.background = { color: NAVY };
  titleBar(s, "Challenges & Limitations");

  const challenges = [
    { head: "Feature selection sensitivity", desc: "Wrong feature index → Δ = 0. The hook point must be hook_resid_pre (not post). Confidence class used incorrect feature indices from a different model (Gemma-2B).", severity: "High", col: RED },
    { head: "Concept vocabulary overlap", desc: "Confusion and confidence share words (e.g. 'know', 'sure' appear in both). This caused confidence F1 to collapse to 0.000 — the model predicted confusion for all confidence inputs.", severity: "High", col: RED },
    { head: "Class imbalance in training", desc: "The confusion concept dominated the original dataset. Confidence, curiosity and caution underrepresented. Fixed in v3 with balanced weighted sampler and 2× confidence weight.", severity: "Medium", col: AMBER },
    { head: "VRAM constraints on GTX 1650", desc: "4GB VRAM limits batch size to 2. Gradient accumulation (×8) compensates but training is slow. LoRA r=16 is the maximum feasible on this hardware.", severity: "Low", col: LBLUE },
  ];

  challenges.forEach((c, i) => {
    const y = 0.85 + i * 1.15;
    s.addShape(pres.shapes.RECTANGLE, { x: 0.35, y, w: 9.3, h: 1.02, fill: { color: DGRAY }, line: { color: c.col, pt: 0.8 } });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 7.8, y: y + 0.15, w: 1.65, h: 0.36, fill: { color: c.col, transparency: 15 }, line: { color: c.col, pt: 0.8 }, rectRadius: 0.06 });
    s.addText(c.severity, { x: 7.8, y: y + 0.15, w: 1.65, h: 0.36, fontSize: 10, bold: true, color: c.col, align: "center", valign: "middle", margin: 0 });
    s.addText(c.head, { x: 0.55, y: y + 0.07, w: 7.1, h: 0.38, fontSize: 12.5, bold: true, color: WHITE, margin: 0 });
    s.addText(c.desc, { x: 0.55, y: y + 0.5, w: 8.5, h: 0.44, fontSize: 10.5, color: LGRAY, margin: 0 });
  });
}

// ══════════════════════════════════════════════════════════════════════════════
// SLIDE 16 — Conclusion
// ══════════════════════════════════════════════════════════════════════════════
{
  const s = pres.addSlide();
  s.background = { color: NAVY };
  titleBar(s, "Conclusion");

  s.addText("GPT-2 contains interpretable, causally meaningful internal features that can be precisely controlled.", {
    x: 0.5, y: 0.85, w: 9, h: 0.65, fontSize: 15, bold: true, color: WHITE, align: "center",
  });

  const concs = [
    { head: "Mechanistic control is real", body: "SAE feature #1738 causally controls confusion-related language with CVS = 1.000 and Δ = +9.82.", color: CYAN },
    { head: "Dual mechanism validated", body: "Both activation steering (SAE) and learned behavior (LoRA fine-tuning) shift model outputs through independent pathways.", color: GREEN },
    { head: "Opens path to safer AI", body: "Precise feature control enables concept-level intervention without modifying model weights at inference time.", color: LBLUE },
  ];
  concs.forEach((c, i) => {
    const x = 0.35 + i * 3.18;
    s.addShape(pres.shapes.RECTANGLE, { x, y: 1.65, w: 3.0, h: 2.8, fill: { color: DGRAY }, line: { color: c.color, pt: 1.2 } });
    s.addShape(pres.shapes.RECTANGLE, { x, y: 1.65, w: 3.0, h: 0.55, fill: { color: c.color }, line: { color: c.color } });
    s.addText(c.head, { x, y: 1.65, w: 3.0, h: 0.55, fontSize: 11, bold: true, color: NAVY, align: "center", valign: "middle", margin: 0 });
    s.addText(c.body, { x: x + 0.15, y: 2.3, w: 2.7, h: 2.05, fontSize: 11.5, color: LGRAY, align: "left", valign: "top", margin: 0 });
  });

  // Impact statement
  s.addShape(pres.shapes.RECTANGLE, { x: 0.35, y: 4.6, w: 9.3, h: 0.8, fill: { color: MID }, line: { color: CYAN, pt: 1 } });
  s.addText("This work demonstrates that LLM introspection can be verified scientifically — " +
    "laying groundwork for controllable, interpretable, and safer language models.", {
    x: 0.5, y: 4.6, w: 9.0, h: 0.8, fontSize: 12, color: WHITE, italic: true, align: "center", valign: "middle",
  });
}

// ══════════════════════════════════════════════════════════════════════════════
// SLIDE 17 — Future Work
// ══════════════════════════════════════════════════════════════════════════════
{
  const s = pres.addSlide();
  s.background = { color: NAVY };
  titleBar(s, "Future Work");

  const items = [
    { n: "1", head: "Multi-feature steering", desc: "Combine top-3 SAE features simultaneously for stronger, more nuanced concept control. Expected: CVS improvement and better F1 on hard concepts.", tag: "Short term" },
    { n: "2", head: "Larger models", desc: "Apply the same pipeline to GPT-2 Medium (345M), GPT-2 Large (774M), and eventually LLaMA-3.2 (1B). Verify that interpretable features scale.", tag: "Medium term" },
    { n: "3", head: "Real-time control UI", desc: "Extend the Gradio UI to support live steering with per-token activation heatmaps. Allow users to select any SAE feature and see outputs change in real time.", tag: "Medium term" },
    { n: "4", head: "Cross-concept generalisation", desc: "Test whether features discovered for confusion generalise across prompts, languages, and domains. Identify universal vs context-specific features.", tag: "Long term" },
    { n: "5", head: "Automated feature labelling", desc: "Build an automated pipeline that discovers, names, and classifies all 24,576 SAE features using GPT-4 as an interpretability oracle.", tag: "Long term" },
    { n: "6", head: "Safety applications", desc: "Use steering to suppress harmful concept features (toxicity, bias) and verify suppression causally with CVS. Direct application to AI safety.", tag: "Long term" },
  ];

  items.forEach((it, i) => {
    const col = i < 2 ? GREEN : (i < 4 ? AMBER : LBLUE);
    const x = 0.35 + (i % 2) * 4.75;
    const y = 0.85 + Math.floor(i / 2) * 1.6;
    s.addShape(pres.shapes.RECTANGLE, { x, y, w: 4.55, h: 1.42, fill: { color: DGRAY }, line: { color: col, pt: 0.8 } });
    s.addShape(pres.shapes.RECTANGLE, { x, y, w: 0.55, h: 1.42, fill: { color: col, transparency: 20 }, line: { color: col } });
    s.addText(it.n, { x, y, w: 0.55, h: 1.42, fontSize: 20, bold: true, color: NAVY, align: "center", valign: "middle", margin: 0 });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x + 3.3, y: y + 0.08, w: 1.12, h: 0.28, fill: { color: NAVY }, line: { color: col, pt: 0.8 }, rectRadius: 0.05 });
    s.addText(it.tag, { x: x + 3.3, y: y + 0.08, w: 1.12, h: 0.28, fontSize: 7.5, color: col, align: "center", valign: "middle", margin: 0 });
    s.addText(it.head, { x: x + 0.65, y: y + 0.08, w: 3.78, h: 0.38, fontSize: 12, bold: true, color: WHITE, margin: 0 });
    s.addText(it.desc, { x: x + 0.65, y: y + 0.52, w: 3.78, h: 0.82, fontSize: 10, color: LGRAY, align: "left", valign: "top", margin: 0 });
  });
}

// ══════════════════════════════════════════════════════════════════════════════
// SLIDE 18 — Thank You
// ══════════════════════════════════════════════════════════════════════════════
{
  const s = pres.addSlide();
  s.background = { color: NAVY };

  // Decorative circles
  s.addShape(pres.shapes.OVAL, { x: 6.5, y: -1.5, w: 6, h: 6, fill: { color: BLUE, transparency: 85 }, line: { color: BLUE, transparency: 85 } });
  s.addShape(pres.shapes.OVAL, { x: -2.0, y: 2.5, w: 5, h: 5, fill: { color: MID, transparency: 88 }, line: { color: MID, transparency: 88 } });

  s.addText("Thank You", { x: 0.5, y: 0.7, w: 9, h: 1.2, fontSize: 52, bold: true, color: WHITE, align: "center", fontFace: "Calibri" });
  s.addText("Questions & Discussion", { x: 0.5, y: 1.85, w: 9, h: 0.55, fontSize: 22, color: CYAN, align: "center", italic: true });

  s.addShape(pres.shapes.RECTANGLE, { x: 2.0, y: 2.5, w: 6.0, h: 0.04, fill: { color: LBLUE }, line: { color: LBLUE } });

  // Summary stats grid
  const stats = [
    ["10/10", "Performance Score"], ["CVS 1.000", "Causal Validity"],
    ["Δ +9.82", "Activation Shift"], ["p = 0.0000", "Significance"],
    ["+0.109", "Macro F1 gain"],    ["18 slides", "Complete study"],
  ];
  stats.forEach(([val, lbl], i) => {
    const x = 0.8 + (i % 3) * 2.88;
    const y = 2.7 + Math.floor(i / 3) * 1.05;
    s.addShape(pres.shapes.RECTANGLE, { x, y, w: 2.55, h: 0.88, fill: { color: DGRAY }, line: { color: i < 2 ? GREEN : LBLUE, pt: 1 } });
    s.addText(val, { x, y, w: 2.55, h: 0.55, fontSize: 18, bold: true, color: i < 2 ? GREEN : CYAN, align: "center", valign: "middle", margin: 0 });
    s.addText(lbl, { x, y: y + 0.55, w: 2.55, h: 0.3, fontSize: 8.5, color: LGRAY, align: "center", margin: 0 });
  });

  s.addText("GPT-2 Introspection Audit  ·  Pramod  ·  AI Internship 2025", {
    x: 0.5, y: 5.3, w: 9, h: 0.24, fontSize: 9, color: LGRAY, align: "center", italic: true,
  });
  s.addText("TransformerLens + SAE Lens + LoRA + PyTorch  ·  GTX 1650  ·  GPT-2 Small 124M", {
    x: 0.5, y: 5.52, w: 9, h: 0.22, fontSize: 8.5, color: "4A6A8A", align: "center",
  });
}

// ══════════════════════════════════════════════════════════════════════════════
// WRITE FILE
// ══════════════════════════════════════════════════════════════════════════════
pres.writeFile({ fileName: "/home/claude/gpt2_introspection_audit.pptx" })
  .then(() => console.log("done"))
  .catch(e => { console.error(e); process.exit(1); });
