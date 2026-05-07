"""
finetune.py — LoRA Fine-Tuning for GPT-2 Introspection
=======================================================
Trains GPT-2 small with LoRA adapters on introspection data.
Optimized for GTX 1650 (4 GB VRAM).

Requirements:
    pip install peft accelerate bitsandbytes datasets transformers

Run:
    python finetune.py
    python finetune.py --epochs 5 --lr 2e-4 --batch 2 --quick

Output:
    models/gpt2-introspect/     ← LoRA adapter weights
    models/gpt2-introspect-merged/  ← merged full model (HuggingFace)
"""

import argparse
from contextlib import nullcontext
import json
import math
import os
import time
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    get_cosine_schedule_with_warmup,
)
from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
    prepare_model_for_kbit_training,
)

# ── CLI ─────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--epochs",    type=int,   default=3)
parser.add_argument("--batch",     type=int,   default=2)
parser.add_argument("--lr",        type=float, default=2e-4)
parser.add_argument("--max_len",   type=int,   default=256)
parser.add_argument("--lora_r",    type=int,   default=8)
parser.add_argument("--lora_alpha",type=int,   default=16)
parser.add_argument("--dropout",   type=float, default=0.05)
parser.add_argument("--grad_accum", type=int,  default=4)
parser.add_argument("--weight_decay", type=float, default=0.01)
parser.add_argument("--quick",     action="store_true",
                    help="Quick test: 1 epoch, 20 steps")
parser.add_argument("--save_merged", action="store_true", default=True,
                    help="Also save fully merged model (larger, but easier to load)")
args = parser.parse_args()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
MODEL_NAME    = "gpt2"
TRAIN_DATA    = Path("data/introspection_train.jsonl")
VAL_DATA      = Path("data/introspection_val.jsonl")
OUTPUT_DIR    = Path("models/gpt2-introspect")
MERGED_DIR    = Path("models/gpt2-introspect-merged")

if args.quick:
    args.epochs = 1

print()
print("═" * 60)
print("   GPT-2 LoRA Fine-Tuning — Introspection")
print("═" * 60)
print(f"  Device   : {DEVICE}")
if DEVICE == "cuda":
    print(f"  GPU      : {torch.cuda.get_device_name(0)}")
    print(f"  VRAM     : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
print(f"  Model    : {MODEL_NAME}")
print(f"  Epochs   : {args.epochs}")
print(f"  Batch    : {args.batch}")
print(f"  GradAcc  : {args.grad_accum}  (effective batch={args.batch * args.grad_accum})")
print(f"  LR       : {args.lr}")
print(f"  LoRA r   : {args.lora_r}  alpha={args.lora_alpha}")
print(f"  Max len  : {args.max_len}")
print(f"  Quick    : {args.quick}")


# ══════════════════════════════════════════════════════════════════
# DATASET
# ══════════════════════════════════════════════════════════════════

class IntrospectionDataset(Dataset):
    def __init__(self, path: Path, tokenizer, max_len: int = 256):
        self.samples  = []
        self.tokenizer = tokenizer
        self.max_len  = max_len

        with open(path) as f:
            for line in f:
                obj = json.loads(line)
                self.samples.append(obj["text"])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        text = self.samples[idx]
        prompt_prefix = text.split("\n", 1)[0]
        if "\n" in text:
            prompt_prefix += "\n"

        enc  = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt",
        )
        prefix_enc = self.tokenizer(
            prompt_prefix,
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt",
        )
        input_ids      = enc["input_ids"].squeeze(0)
        attention_mask = enc["attention_mask"].squeeze(0)
        prefix_len = int(prefix_enc["attention_mask"].sum().item())

        # Train on completion tokens only: the model conditions on the tag/prompt,
        # but does not spend loss budget memorizing the prompt itself.
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100   # ignore padding
        labels[:prefix_len] = -100           # ignore tag + prompt + newline

        return {
            "input_ids"     : input_ids,
            "attention_mask": attention_mask,
            "labels"        : labels,
        }


# ══════════════════════════════════════════════════════════════════
# MODEL + LoRA CONFIG
# ══════════════════════════════════════════════════════════════════

def load_model_with_lora():
    print("\n[1/5] Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    print(f"[2/5] Loading base model ({MODEL_DTYPE})...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=MODEL_DTYPE,
        device_map={"": DEVICE},
    )

    # Enable gradient checkpointing → saves ~30% VRAM
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    print("[3/5] Applying LoRA adapters...")
    lora_config = LoraConfig(
        task_type    = TaskType.CAUSAL_LM,
        r            = args.lora_r,
        lora_alpha   = args.lora_alpha,
        lora_dropout = args.dropout,
        # Target the attention projection layers in GPT-2
        target_modules = ["c_attn", "c_proj"],
        bias           = "none",
    )

    model = get_peft_model(model, lora_config)

    # Print trainable parameter count
    total    = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total params     : {total:,}")
    print(f"  Trainable params : {trainable:,}  ({trainable/total*100:.2f}%)")

    if DEVICE == "cuda":
        allocated = torch.cuda.memory_allocated() / 1e9
        print(f"  VRAM used        : {allocated:.2f} GB")

    return model, tokenizer


# ══════════════════════════════════════════════════════════════════
# TRAINING LOOP
# ══════════════════════════════════════════════════════════════════

def train(model, tokenizer):
    print("\n[4/5] Preparing datasets...")

    if not TRAIN_DATA.exists():
        raise FileNotFoundError(
            f"Training data not found at {TRAIN_DATA}\n"
            "Run:  python create_dataset.py"
        )

    train_ds = IntrospectionDataset(TRAIN_DATA, tokenizer, args.max_len)
    val_ds   = IntrospectionDataset(VAL_DATA,   tokenizer, args.max_len) \
               if VAL_DATA.exists() else None

    train_loader = DataLoader(
        train_ds, batch_size=args.batch, shuffle=True, num_workers=0,
        pin_memory=(DEVICE == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch, shuffle=False, num_workers=0,
    ) if val_ds else None

    print(f"  Train : {len(train_ds)} samples  ({len(train_loader)} batches/epoch)")
    if val_ds:
        print(f"  Val   : {len(val_ds)} samples")

    # ── Optimiser + scheduler ──
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=args.weight_decay,
    )
    train_batches_per_epoch = 20 if args.quick else len(train_loader)
    optimizer_steps_per_epoch = max(1, math.ceil(train_batches_per_epoch / args.grad_accum))
    total_steps  = optimizer_steps_per_epoch * args.epochs
    warmup_steps = max(1, total_steps // 10)

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps  = warmup_steps,
        num_training_steps= total_steps,
    )

    if args.quick:
        quick_limit = 20
        print(f"\n  ⚡ QUICK mode — only {quick_limit} steps")

    print(f"\n[5/5] Training for {args.epochs} epoch(s)...")
    print("─" * 60)

    best_val_loss = float("inf")
    global_step   = 0
    t_start       = time.time()
    autocast_ctx = (
        (lambda: torch.autocast(device_type="cuda", dtype=torch.float16))
        if DEVICE == "cuda"
        else nullcontext
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        n_batches  = 0
        optimizer.zero_grad(set_to_none=True)

        for batch_idx, batch in enumerate(train_loader):
            if args.quick and n_batches >= quick_limit:
                break

            input_ids      = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels         = batch["labels"].to(DEVICE)

            with autocast_ctx():
                outputs = model(
                    input_ids      = input_ids,
                    attention_mask = attention_mask,
                    labels         = labels,
                )
                loss = outputs.loss

            epoch_loss += loss.item()
            n_batches  += 1

            (loss / args.grad_accum).backward()

            should_step = (
                n_batches % args.grad_accum == 0
                or batch_idx == len(train_loader) - 1
                or (args.quick and n_batches >= quick_limit)
            )

            if should_step:
                # Gradient clipping — keeps training stable on limited VRAM
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % 10 == 0:
                    lr_now  = scheduler.get_last_lr()[0]
                    elapsed = time.time() - t_start
                    print(
                        f"  Step {global_step:>4} | epoch {epoch}/{args.epochs} "
                        f"| loss {loss.item():.4f} "
                        f"| lr {lr_now:.2e} "
                        f"| {elapsed:.0f}s"
                    )

                    if DEVICE == "cuda":
                        vram = torch.cuda.memory_allocated() / 1e9
                        print(f"            VRAM: {vram:.2f} GB")

        avg_train_loss = epoch_loss / max(n_batches, 1)

        # ── Validation ──
        val_loss = None
        if val_loader:
            model.eval()
            total_val_loss = 0.0
            n_val = 0
            with torch.no_grad():
                for vbatch in val_loader:
                    vids  = vbatch["input_ids"].to(DEVICE)
                    vmask = vbatch["attention_mask"].to(DEVICE)
                    vlbl  = vbatch["labels"].to(DEVICE)
                    with autocast_ctx():
                        vout = model(
                            input_ids=vids, attention_mask=vmask, labels=vlbl
                        )
                    total_val_loss += vout.loss.item()
                    n_val += 1
            val_loss = total_val_loss / max(n_val, 1)

        print(f"\n  ── Epoch {epoch} ──────────────────────")
        print(f"     Train loss : {avg_train_loss:.4f}")
        if val_loss:
            print(f"     Val loss   : {val_loss:.4f}")
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                _save(model, tokenizer, OUTPUT_DIR, tag="best")
                print(f"     ✅ New best — saved checkpoint")
        print()

    # ── Final save ──
    _save(model, tokenizer, OUTPUT_DIR, tag="final")

    if args.save_merged:
        _save_merged(model, tokenizer)

    elapsed = time.time() - t_start
    print("=" * 60)
    print(f"  Training complete in {elapsed/60:.1f} min")
    print(f"  Best val loss  : {best_val_loss:.4f}")
    print(f"  Adapter saved  → {OUTPUT_DIR}")
    if args.save_merged:
        print(f"  Merged saved   → {MERGED_DIR}")
    print("=" * 60)
    print("\nNext step → run:  python ui_finetuned.py")


def _save(model, tokenizer, path: Path, tag: str = "final"):
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path / tag)
    tokenizer.save_pretrained(path / tag)


def _save_merged(model, tokenizer):
    """Merge LoRA weights back into the base model and save."""
    try:
        from peft import PeftModel
        print("\n  Merging LoRA weights into base model...")
        merged = model.merge_and_unload()
        MERGED_DIR.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(MERGED_DIR)
        tokenizer.save_pretrained(MERGED_DIR)
        print(f"  ✅ Merged model saved → {MERGED_DIR}")
    except Exception as e:
        print(f"  ⚠ Could not merge: {e} — use adapter path instead")


# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    model, tokenizer = load_model_with_lora()
    train(model, tokenizer)
