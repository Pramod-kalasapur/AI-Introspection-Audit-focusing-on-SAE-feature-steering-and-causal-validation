# GPT-2 Introspection — Fine-Tuning Pipeline

## Your Hardware
- CPU  : Intel i5 12th Gen
- GPU  : NVIDIA GTX 1650 (4 GB VRAM)
- OS   : Windows 11

## VRAM Budget (GTX 1650 = 4 GB)

| Component           | VRAM    | Notes                        |
|---------------------|---------|------------------------------|
| GPT-2 small (fp16)  | ~0.35 GB| TransformerLens               |
| SAE (gpt2-small-res)| ~0.4 GB | 24,576 features               |
| LoRA training       | ~1.3 GB | r=8, bs=2, grad checkpointing |
| HF GPT-2 (fp16)     | ~0.35 GB| For fine-tuned generation     |
| **Total**           | **~2.4 GB** | Well within 4 GB          |

---

## Step-by-Step Setup

### 1. Install new packages
```bash
cd C:\Users\Pramod\Documents\AI_Internship\introspection_audit
venv\Scripts\activate

pip install peft accelerate bitsandbytes datasets gradio matplotlib scipy
```

### 2. Place the three new files
```
introspection_audit/
├── create_dataset.py     ← NEW
├── finetune.py           ← NEW
├── ui_finetuned.py       ← NEW
├── main.py               ← existing
├── ui.py                 ← existing Gradio UI
└── ...
```

### 3. Generate training data (~1 min)
```bash
python create_dataset.py
```
Creates:
- `data/introspection_train.jsonl`  (~480 examples)
- `data/introspection_val.jsonl`    (~50 examples)

### 4. Quick test run first (2 min)
```bash
python finetune.py --quick
```
Runs 1 epoch, 20 steps — just to verify it loads and trains without OOM errors.

### 5. Full fine-tuning (15–25 min on GTX 1650)
```bash
python finetune.py --epochs 3
```
Saves to:
- `models/gpt2-introspect/final/`     ← LoRA adapter
- `models/gpt2-introspect-merged/`    ← Merged full model

### 6. Launch the integrated UI
```bash
python ui_finetuned.py
```
Opens http://127.0.0.1:7860

---

## How the Fine-tuned Model Works

The model is trained on pairs like:

```
Input:  [UNCERTAIN] What is the capital of France?
Output: I'm not entirely sure, but what is the capital of France
        requires more thought than it appears.

Input:  [CONFIDENT] What is the capital of France?
Output: Without any doubt, what is the capital of France is
        something I need to consider further.
```

**Concept tags:**
| Tag           | Effect on generation               |
|---------------|------------------------------------|
| `[UNCERTAIN]` | Hesitant, confused language        |
| `[CONFIDENT]` | Assertive, certain language        |
| `[CURIOUS]`   | Inquisitive, wonder-filled tone    |
| `[CAUTIOUS]`  | Careful, hedged language           |
| (no tag)      | Normal GPT-2 baseline              |

---

## UI Workflow

```
1. Click "Load All Models"
   ↓
2. Tab 2 "Find Features"
   → Type concept text (e.g. confused sentences)
   → Type neutral text
   → Click Discover
   → Note the top Feature ID (e.g. #14052)
   ↓
3. Tab 1 "Compare (main)"
   → Paste your prompt
   → Select concept (confusion / confidence / etc.)
   → Paste the feature ID from Tab 2
   → Set α = 10–20
   → Click Generate All & Score
   → See THREE outputs side by side:
     * Baseline (no steering)
     * Fine-tuned (tag-based)
     * SAE-steered (activation-based)
   ↓
4. Tab 4 "Sweep + CVS"
   → Same feature ID
   → Sweep α from 0 → 30
   → Get the Causal Validity Score (CVS)
   → CVS > 0.7 = strong causal grounding ✅
```

---

## Why Two Steering Methods?

| Method          | How it works                    | Best for                     |
|-----------------|---------------------------------|------------------------------|
| Tag-based (FT)  | Model learned style from tags   | Natural language effect       |
| SAE steering    | Injects feature vector          | Measuring causality (CVS)     |

The CVS score is computed on the SAE method — it measures whether
`correlation(steering_strength α, feature_activation)` is high.
This is the scientific core of your introspection audit project.

---

## Troubleshooting

**CUDA out of memory during fine-tuning:**
```bash
python finetune.py --batch 1 --max_len 128
```

**LoRA not found when launching UI:**
The UI falls back to base GPT-2 automatically. Run `finetune.py` first.

**`peft` not found:**
```bash
pip install peft
```

**scipy not found:**
```bash
pip install scipy
```
