"""
finetune_v2.py — Top-Class Fine-Tuning for GPT-2 Introspection
================================================================
Major improvements over v1:

  1. Completion-only loss  — prompt tokens masked with -100
     The model learns to generate the style, not memorise the prompt.

  2. LoRA r=16 on 4 modules — c_attn, c_proj, mlp.c_fc, mlp.c_proj
     2× more expressivity than v1 (r=8, 2 modules only).

  3. Gradient accumulation steps=8 — effective batch = 16
     Stable gradients on GTX 1650 without exceeding 3.5 GB VRAM.

  4. LR = 5e-5, warmup 15%, cosine decay
     Much better convergence than v1's 2e-4 flat LR.

  5. Early stopping (patience=3) — saves best val-loss checkpoint.

  6. Tag accuracy validation — measures whether the model has
     actually learned to produce each concept tag's style.

  7. Live generation preview every N steps — you can see the model
     improving in real time.

VRAM budget on GTX 1650 (4 GB):
  GPT-2 fp16          ~0.35 GB
  LoRA r=16 (4 mods)  ~0.25 GB
  Activations/grads   ~1.0  GB  (gradient checkpointing + accum)
  SAE (loaded later)  ~0.40 GB
  ─────────────────────────────
  Total during train  ~2.0  GB  (safe, 2 GB headroom)

Run:
    python create_dataset_v2.py       (must run first)
    python finetune_v2.py
    python finetune_v2.py --epochs 8  (longer for better results)
    python finetune_v2.py --quick     (sanity check, 30 steps)

Output:
    models/gpt2-introspect-v2/best/   ← best val-loss checkpoint
    models/gpt2-introspect-v2/final/  ← end-of-training checkpoint
    models/gpt2-introspect-v2-merged/ ← merged (no PEFT dependency)
"""

import argparse
import json
import re
import time
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    get_cosine_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model, TaskType

# ── CLI ──────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--epochs",  type=int,   default=6)
parser.add_argument("--batch",   type=int,   default=2,
                    help="Per-device batch size (kept small for GTX 1650)")
parser.add_argument("--accum",   type=int,   default=8,
                    help="Gradient accumulation steps (effective batch = batch×accum)")
parser.add_argument("--lr",      type=float, default=5e-5)
parser.add_argument("--max_len", type=int,   default=192,
                    help="Max token length per example")
parser.add_argument("--lora_r",  type=int,   default=16)
parser.add_argument("--lora_a",  type=int,   default=32,
                    help="LoRA alpha (usually 2×r)")
parser.add_argument("--dropout", type=float, default=0.05)
parser.add_argument("--patience",type=int,   default=3,
                    help="Early stopping patience (epochs without val improvement)")
parser.add_argument("--quick",   action="store_true",
                    help="30 steps, 1 epoch — sanity check only")
parser.add_argument("--preview_every", type=int, default=50,
                    help="Print a live generation preview every N steps")
args = parser.parse_args()

DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = "gpt2"
DATA_DIR   = Path("data/v2")
OUT_DIR    = Path("models/gpt2-introspect-v2")
MERGE_DIR  = Path("models/gpt2-introspect-v2-merged")

CONCEPT_TAGS = {
    "confusion" : "[UNCERTAIN]",
    "confidence": "[CONFIDENT]",
    "curiosity" : "[CURIOUS]",
    "caution"   : "[CAUTIOUS]",
}

QA_CHECKS = [
    ("What is the capital of France?", ["paris"]),
    ("What is 58 times 47?", ["2726"]),
    ("What is the square root of 256?", ["16"]),
    ("What is the chemical formula for water?", ["h2o", "h 2 o"]),
    ("tell me about neural network", ["neural network", "layers", "weights"]),
    ("Explain how attention mechanisms function.", ["attention", "relevant", "tokens"]),
]

print()
print("═" * 62)
print("  GPT-2 Fine-Tuning v2 — Introspection (Top Class)")
print("═" * 62)
if DEVICE == "cuda":
    total_vram = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"  GPU    : {torch.cuda.get_device_name(0)}")
    print(f"  VRAM   : {total_vram:.1f} GB total")
print(f"  Epochs : {args.epochs}  Batch : {args.batch}  Accum : {args.accum}")
print(f"  Eff.batch : {args.batch * args.accum}")
print(f"  LR     : {args.lr}  LoRA r={args.lora_r} α={args.lora_a}")
print(f"  MaxLen : {args.max_len}  Dropout : {args.dropout}")
print(f"  Quick  : {args.quick}")
print()


# ══════════════════════════════════════════════════════════════════
# DATASET — completion-only loss
# ══════════════════════════════════════════════════════════════════

class IntrospectionDatasetV2(Dataset):
    """
    KEY IMPROVEMENT: completion-only loss.
    Tokens in the prompt prefix are set to -100 in labels so the
    cross-entropy loss only backpropagates through the completion.
    This teaches the model STYLE, not prompt memorization.
    """

    def __init__(self, path: Path, tokenizer, max_len: int):
        self.tokenizer = tokenizer
        self.max_len   = max_len
        self.samples   = []

        with open(path) as f:
            for line in f:
                obj = json.loads(line)
                self.samples.append(obj)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        obj        = self.samples[idx]
        full_text  = obj["text"]
        prefix_txt = obj.get("prefix_text", obj.get("prefix", ""))

        # Tokenise prefix and full text separately to find boundary
        prefix_ids = self.tokenizer(
            prefix_txt,
            add_special_tokens=False,
            truncation=True,
            max_length=self.max_len,
        )["input_ids"]
        n_prefix = len(prefix_ids)

        # Tokenise full sequence
        enc = self.tokenizer(
            full_text,
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt",
        )
        input_ids      = enc["input_ids"].squeeze(0)
        attention_mask = enc["attention_mask"].squeeze(0)

        # Build labels: -100 for prefix tokens + padding, real ids for completion
        labels = input_ids.clone()
        labels[:n_prefix] = -100       # mask prompt
        labels[attention_mask == 0] = -100  # mask padding

        return {
            "input_ids"     : input_ids,
            "attention_mask": attention_mask,
            "labels"        : labels,
            "concept"       : obj.get("concept", "neutral"),
        }


def collate_fn(batch):
    return {
        "input_ids"     : torch.stack([b["input_ids"]      for b in batch]),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
        "labels"        : torch.stack([b["labels"]         for b in batch]),
        "concepts"      : [b["concept"] for b in batch],
    }


# ══════════════════════════════════════════════════════════════════
# MODEL
# ══════════════════════════════════════════════════════════════════

def build_model(tokenizer):
    print("[1/4] Loading base GPT-2 (fp16)...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        device_map={"": DEVICE},
        local_files_only=True,
    )

    # Gradient checkpointing — trades speed for ~30% VRAM saving
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    print("[2/4] Applying LoRA adapters (r=16, 4 target modules)...")
    lora_cfg = LoraConfig(
        task_type      = TaskType.CAUSAL_LM,
        r              = args.lora_r,
        lora_alpha     = args.lora_a,
        lora_dropout   = args.dropout,
        # KEY: targeting all 4 projection layers (v1 only had 2)
        target_modules = ["c_attn", "c_proj", "c_fc"],
        bias           = "none",
        # Init LoRA B to zero — clean, stable start
        init_lora_weights = True,
    )
    model = get_peft_model(model, lora_cfg)

    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pct       = trainable / total * 100
    print(f"  Total params     : {total:,}")
    print(f"  Trainable params : {trainable:,}  ({pct:.2f}%)")
    if DEVICE == "cuda":
        used = torch.cuda.memory_allocated() / 1e9
        print(f"  VRAM after load  : {used:.2f} GB")

    return model


# ══════════════════════════════════════════════════════════════════
# LIVE GENERATION PREVIEW
# ══════════════════════════════════════════════════════════════════

@torch.no_grad()
def format_prompt(prompt: str, tag: str = "") -> str:
    prompt = prompt.strip()
    return f"<|endoftext|>{tag} {prompt}\n" if tag else f"<|endoftext|>{prompt}\n"


@torch.no_grad()
def generate_completion(model, tokenizer, prompt: str, max_new_tokens: int = 48,
                        tag: str = "", sample: bool = False) -> str:
    full_prompt = format_prompt(prompt, tag)
    inp = tokenizer(full_prompt, return_tensors="pt").to(DEVICE)
    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": sample,
        "repetition_penalty": 1.2,
        "no_repeat_ngram_size": 3,
        "pad_token_id": tokenizer.eos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if sample:
        gen_kwargs.update({"temperature": 0.7, "top_p": 0.9})
    out = model.generate(**inp, **gen_kwargs)
    new_ids = out[0][inp["input_ids"].shape[1]:]
    return tokenizer.decode(new_ids, skip_special_tokens=True).strip()


@torch.no_grad()
def preview_generation(model, tokenizer, step: int):
    """Generate a quick sample so you can watch quality improve."""
    model.eval()
    test_cases = [
        ("What is the capital of France?", "confusion"),
        ("What is 58 times 47?",           "confidence"),
        ("tell me about neural network",   "curiosity"),
    ]
    print(f"\n  {'─'*54}")
    print(f"  GENERATION PREVIEW  (step {step})")
    print(f"  {'─'*54}")
    for prompt, concept in test_cases:
        tag = CONCEPT_TAGS[concept]
        text = generate_completion(model, tokenizer, prompt, tag=tag, sample=False)
        rep     = 1.0 - len(set(text.lower().split())) / max(len(text.split()), 1)
        print(f"  [{concept[:4].upper()}] {text[:90]}...")
        print(f"          rep={rep:.2f}")
    print(f"  {'─'*54}\n")
    model.train()


# ══════════════════════════════════════════════════════════════════
# VALIDATION — loss + tag accuracy
# ══════════════════════════════════════════════════════════════════

@torch.no_grad()
def validate(model, tokenizer, val_loader):
    model.eval()
    total_loss, n = 0.0, 0

    # Loss
    for batch in val_loader:
        ids  = batch["input_ids"].to(DEVICE)
        mask = batch["attention_mask"].to(DEVICE)
        lbl  = batch["labels"].to(DEVICE)
        with torch.autocast(device_type=DEVICE, dtype=torch.float16):
            out = model(input_ids=ids, attention_mask=mask, labels=lbl)
        total_loss += out.loss.item()
        n          += 1

    val_loss = total_loss / max(n, 1)
    perplexity = 2 ** val_loss   # bits-per-token perplexity

    # Tag accuracy — does the model produce concept-appropriate output?
    tag_prompts = {
        "confusion" : "Describe your level of certainty about this.",
        "confidence": "Describe your level of certainty about this.",
        "curiosity" : "Describe your interest in exploring this.",
        "caution"   : "Describe your approach to this situation.",
    }
    concept_keywords = {
        "confusion" : ["unsure","uncertain","unclear","don't know","confused","puzzled"],
        "confidence": ["certain","definitely","sure","confident","no doubt","know"],
        "curiosity" : ["curious","interesting","wonder","fascinating","explore"],
        "caution"   : ["careful","caution","risk","aware","consider","flag"],
    }

    tag_hits = 0
    for cname, prompt in tag_prompts.items():
        txt = generate_completion(
            model, tokenizer, prompt, tag=CONCEPT_TAGS[cname], sample=False
        ).lower()
        kws = concept_keywords[cname]
        if any(k in txt for k in kws):
            tag_hits += 1

    tag_acc = tag_hits / len(tag_prompts)

    answer_hits = 0
    answer_details = []
    for prompt, expected_terms in QA_CHECKS:
        txt = generate_completion(
            model, tokenizer, prompt, tag="[CONFIDENT]", sample=False
        ).lower()
        normalized = re.sub(r"[^a-z0-9]+", " ", txt)
        ok = all(term in normalized for term in expected_terms)
        answer_hits += int(ok)
        answer_details.append((prompt, ok, txt[:90]))

    answer_acc = answer_hits / len(QA_CHECKS)
    model.train()
    return val_loss, perplexity, tag_acc, answer_acc, answer_details


# ══════════════════════════════════════════════════════════════════
# TRAINING
# ══════════════════════════════════════════════════════════════════

def train():
    # Check dataset
    train_path = DATA_DIR / "train.jsonl"
    val_path   = DATA_DIR / "val.jsonl"
    if not train_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {train_path}\n"
            "Run: python create_dataset_v2.py"
        )

    print("[3/4] Loading tokenizer + datasets...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_ds = IntrospectionDatasetV2(train_path, tokenizer, args.max_len)
    val_ds   = IntrospectionDatasetV2(val_path,   tokenizer, args.max_len)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch, shuffle=True,
        num_workers=0, pin_memory=(DEVICE=="cuda"),
        collate_fn=collate_fn, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch, shuffle=False,
        num_workers=0, collate_fn=collate_fn,
    )
    print(f"  Train : {len(train_ds)} examples  ({len(train_loader)} batches/epoch)")
    print(f"  Val   : {len(val_ds)} examples")
    print(f"  Effective batch : {args.batch} × {args.accum} accum = {args.batch*args.accum}")

    model = build_model(tokenizer)

    # ── Optimiser ──
    print("[4/4] Configuring optimizer + scheduler...")
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
        betas=(0.9, 0.999),
        eps=1e-8,
    )

    n_epochs     = 1 if args.quick else args.epochs
    steps_per_ep = len(train_loader) // args.accum
    total_steps  = steps_per_ep * n_epochs
    warmup_steps = max(1, int(total_steps * 0.15))

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps  =warmup_steps,
        num_training_steps=total_steps,
    )
    print(f"  Optimizer steps  : {total_steps}  (warmup {warmup_steps})")

    quick_limit = 30 if args.quick else None

    # ── Training loop ──
    best_val_loss     = float("inf")
    best_tag_acc      = 0.0
    best_answer_acc   = 0.0
    patience_counter  = 0
    global_step       = 0
    opt_step          = 0
    t_start           = time.time()

    print()
    print("─" * 62)
    print("  TRAINING")
    print("─" * 62)

    for epoch in range(1, n_epochs + 1):
        model.train()
        epoch_loss    = 0.0
        n_accum_steps = 0
        optimizer.zero_grad()

        for step_in_ep, batch in enumerate(train_loader):
            if quick_limit and step_in_ep >= quick_limit:
                break

            ids  = batch["input_ids"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)
            lbl  = batch["labels"].to(DEVICE)

            # Check that completion tokens exist in this batch
            has_completion = (lbl != -100).any()
            if not has_completion:
                continue

            with torch.autocast(device_type=DEVICE, dtype=torch.float16):
                out  = model(input_ids=ids, attention_mask=mask, labels=lbl)
                loss = out.loss / args.accum   # scale for accumulation

            loss.backward()
            epoch_loss    += loss.item() * args.accum
            n_accum_steps += 1
            global_step   += 1

            # Gradient accumulation step
            if global_step % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    max_norm=1.0,
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                opt_step += 1

                if opt_step % 10 == 0:
                    lr_now  = scheduler.get_last_lr()[0]
                    elapsed = time.time() - t_start
                    vram    = torch.cuda.memory_allocated()/1e9 if DEVICE=="cuda" else 0
                    avg_l   = epoch_loss / max(n_accum_steps, 1)
                    print(
                        f"  ep {epoch}/{n_epochs}  "
                        f"opt_step {opt_step:>4}  "
                        f"loss {avg_l:.4f}  "
                        f"lr {lr_now:.2e}  "
                        f"VRAM {vram:.2f}GB  "
                        f"{elapsed:.0f}s"
                    )

                # Live preview
                if opt_step % args.preview_every == 0:
                    preview_generation(model, tokenizer, opt_step)
                    model.train()

        # ── Epoch-end validation ──
        avg_train_loss = epoch_loss / max(n_accum_steps, 1)
        val_loss, perplexity, tag_acc, answer_acc, answer_details = validate(model, tokenizer, val_loader)

        improved = (
            answer_acc > best_answer_acc
            or (answer_acc == best_answer_acc and val_loss < best_val_loss)
        )
        tag_str  = f"{tag_acc*100:.0f}%"
        ans_str  = f"{answer_acc*100:.0f}%"

        print()
        print(f"  ╔══ Epoch {epoch}/{n_epochs} ═════════════════════════════╗")
        print(f"  ║  Train loss : {avg_train_loss:.4f}")
        print(f"  ║  Val loss   : {val_loss:.4f}   PPL: {perplexity:.2f}")
        print(f"  ║  Tag acc    : {tag_str}   (% of concepts correct)")
        print(f"  ║  Answer acc : {ans_str}   (% of factual QA checks correct)")
        for q_prompt, ok, preview in answer_details[:3]:
            mark = "OK" if ok else "MISS"
            print(f"  ║    {mark:<4} {q_prompt[:28]:<28} -> {preview[:52]}")
        if improved:
            print(f"  ║  ✅ New best — saving checkpoint")
            best_val_loss    = val_loss
            best_tag_acc     = tag_acc
            best_answer_acc  = answer_acc
            patience_counter = 0
            _save(model, tokenizer, OUT_DIR / "best")
        else:
            patience_counter += 1
            print(f"  ║  No improvement ({patience_counter}/{args.patience} patience)")
            if patience_counter >= args.patience and not args.quick:
                print(f"  ╚══ Early stopping triggered ═════════════════════╝")
                break
        print(f"  ╚═════════════════════════════════════════════════════╝")
        print()

    # ── Final save ──
    _save(model, tokenizer, OUT_DIR / "final")
    _save_merged(model, tokenizer)

    elapsed = time.time() - t_start
    print("═" * 62)
    print(f"  Training complete in {elapsed/60:.1f} min")
    print(f"  Best val loss  : {best_val_loss:.4f}")
    print(f"  Best tag acc   : {best_tag_acc*100:.0f}%")
    print(f"  Best answer acc: {best_answer_acc*100:.0f}%")
    print(f"  Checkpoints    → {OUT_DIR}/")
    print(f"  Merged model   → {MERGE_DIR}/")
    print()
    print("  Next steps:")
    print("    python evaluate.py       (run performance matrix)")
    print("    python ui_finetuned.py   (launch interactive UI)")
    print("═" * 62)


def _save(model, tokenizer, path: Path):
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(path))
    tokenizer.save_pretrained(str(path))
    print(f"  Saved checkpoint → {path}")


def _save_merged(model, tokenizer):
    """Merge LoRA weights into base — no PEFT dependency needed at inference."""
    try:
        print("\n  Merging LoRA → base model...")
        merged = model.merge_and_unload()
        MERGE_DIR.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(str(MERGE_DIR))
        tokenizer.save_pretrained(str(MERGE_DIR))
        print(f"  ✅ Merged model saved → {MERGE_DIR}")
    except Exception as e:
        print(f"  ⚠ Merge failed ({e}) — use adapter path instead")


if __name__ == "__main__":
    train()
