"""
overall_test.py — Full System Test + Performance Matrix
========================================================
Run:  python overall_test.py
"""

import time
import json
import gc
from pathlib import Path
import numpy as np
import torch
from scipy import stats
from transformer_lens import HookedTransformer
from sae_lens import SAE

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LAYER  = 6
HOOK   = f"blocks.{LAYER}.hook_resid_pre"


# ═══════════════════════════════════════════════════════════
# Helper functions
# ═══════════════════════════════════════════════════════════
def clean(text):
    return text.replace("<|endoftext|>", "").strip()


@torch.no_grad()
def generate(model, sae, prompt, max_tokens=60,
             feat_idx=None, strength=0.0):

    tokens      = model.to_tokens(prompt)
    eos_id      = model.tokenizer.eos_token_id
    temperature = 0.85
    top_k       = 40
    rep_penalty = 1.25

    steer = feat_idx is not None and strength != 0
    if steer:
        vec = sae.W_dec[int(feat_idx)].detach().clone().float()

        def hook_fn(resid, hook):
            return resid + (strength * vec).to(resid.dtype)

    for _ in range(max_tokens):
        if steer:
            logits = model.run_with_hooks(
                tokens, fwd_hooks=[(HOOK, hook_fn)]
            )
        else:
            logits = model(tokens)

        nxt_logits = logits[0, -1].float()

        for tid in set(tokens[0].tolist()):
            nxt_logits[tid] /= rep_penalty

        nxt_logits /= temperature
        tk_vals, tk_ids = nxt_logits.topk(top_k)
        probs   = torch.softmax(tk_vals, dim=-1)
        chosen  = torch.multinomial(probs, 1)
        nxt_tok = tk_ids[chosen].reshape(1, 1)

        if nxt_tok.item() == eos_id:
            break
        tokens = torch.cat([tokens, nxt_tok], dim=1)

    full = clean(model.to_string(tokens[0]))
    p    = prompt.strip()
    comp = full[len(p):].strip() if full.startswith(p) else full

    torch.cuda.empty_cache()
    return comp


@torch.no_grad()
def get_acts(model, sae, text):
    tokens = model.to_tokens(text)
    _, cache = model.run_with_cache(tokens, names_filter=[HOOK])
    resid = cache[HOOK]
    acts  = sae.encode(resid.float())

    if isinstance(acts, tuple):
        acts = acts[0]
    while acts.dim() > 2:
        acts = acts[0]

    del cache, resid
    torch.cuda.empty_cache()
    gc.collect()
    return acts


@torch.no_grad()
def discover_feature(model, sae, concept_text, neutral_text):
    c = get_acts(model, sae, concept_text)
    n = get_acts(model, sae, neutral_text)
    diff = c.float().mean(0) - n.float().mean(0)
    vals, idxs = diff.topk(10)
    return idxs.cpu().tolist(), vals.cpu().tolist()


def repetition_ratio(text):
    words = text.lower().split()
    if not words:
        return 0.0
    return 1.0 - (len(set(words)) / len(words))


def text_diff(a, b):
    wa = set(a.split())
    wb = set(b.split())
    union = wa.union(wb)
    if not union:
        return 0.0
    return 1.0 - len(wa.intersection(wb)) / len(union)


def is_coherent(text):
    words = text.split()
    if len(words) < 3:
        return False
    return repetition_ratio(text) < 0.6


# ═══════════════════════════════════════════════════════════
# Main test
# ═══════════════════════════════════════════════════════════
def main():

    print()
    print("=" * 60)
    print("   GPT-2 INTROSPECTION AUDIT — FULL SYSTEM TEST")
    print("=" * 60)

    # ── 1. Load model ──
    print("\n[1/7] Loading GPT-2 ...")
    t0 = time.time()
    model = HookedTransformer.from_pretrained(
        "gpt2", device=DEVICE, dtype=torch.float16
    )
    model_time = round(time.time() - t0, 2)
    print(f"  ✅ Loaded in {model_time}s")

    # ── 2. Load SAE ──
    print("\n[2/7] Loading SAE ...")
    t1 = time.time()
    sae, _, _ = SAE.from_pretrained(
        release="gpt2-small-res-jb",
        sae_id=HOOK,
        device=DEVICE,
    )
    sae_time = round(time.time() - t1, 2)
    print(f"  ✅ Loaded in {sae_time}s")

    gpu  = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU"
    vram = round(torch.cuda.memory_allocated() / 1e9, 3) if DEVICE == "cuda" else 0

    # ── 3. Discover feature ──
    print("\n[3/7] Discovering best feature for 'confusion' ...")

    concept = (
        "I am confused and uncertain. Nothing makes sense. "
        "I do not understand what is happening."
    )
    neutral = (
        "The weather is nice today. The sky is blue "
        "and the sun is shining."
    )

    feat_ids, feat_scores = discover_feature(model, sae, concept, neutral)
    best_feat = feat_ids[0]

    print(f"  ✅ Top feature: #{best_feat}  (Δ = {feat_scores[0]:.4f})")
    print(f"  Top 5: {feat_ids[:5]}")

    # ── 4. Baseline vs Steered generation ──
    print("\n[4/7] Generating baseline and steered outputs ...")

    prompts = [
        "The scientist entered the room and",
        "Once upon a time in a dark forest",
        "The student looked at the exam and",
    ]

    all_results = []

    for prompt in prompts:
        print(f"\n  Prompt: '{prompt}'")

        t_base = time.time()
        baseline = generate(model, sae, prompt, max_tokens=50)
        base_time = round(time.time() - t_base, 2)

        t_steer = time.time()
        steered = generate(model, sae, prompt, max_tokens=50,
                           feat_idx=best_feat, strength=15)
        steer_time = round(time.time() - t_steer, 2)

        print(f"  Normal  ({base_time}s): {baseline[:80]}...")
        print(f"  Steered ({steer_time}s): {steered[:80]}...")

        # Measure activations
        full_b = (prompt + " " + baseline)[:500]
        full_s = (prompt + " " + steered)[:500]

        b_acts = get_acts(model, sae, full_b)
        s_acts = get_acts(model, sae, full_s)

        b_val = b_acts[:, best_feat].mean().item()
        s_val = s_acts[:, best_feat].mean().item()
        delta = s_val - b_val

        b_mean = b_acts.float().mean(0)
        s_mean = s_acts.float().mean(0)
        cos = torch.nn.functional.cosine_similarity(
            b_mean.unsqueeze(0), s_mean.unsqueeze(0)
        ).item()

        result = {
            "prompt"             : prompt,
            "baseline"           : baseline,
            "steered"            : steered,
            "baseline_coherent"  : is_coherent(baseline),
            "steered_coherent"   : is_coherent(steered),
            "baseline_rep"       : round(repetition_ratio(baseline), 4),
            "steered_rep"        : round(repetition_ratio(steered), 4),
            "text_difference"    : round(text_diff(baseline, steered), 4),
            "baseline_activation": round(b_val, 6),
            "steered_activation" : round(s_val, 6),
            "delta"              : round(delta, 6),
            "cosine_similarity"  : round(cos, 6),
            "divergence"         : round(1 - cos, 6),
            "baseline_time_sec"  : base_time,
            "steered_time_sec"   : steer_time,
        }
        all_results.append(result)

    # ── 5. Strength sweep ──
    print("\n[5/7] Running strength sweep ...")

    sweep_prompt    = prompts[0]
    sweep_strengths = [0, 5, 10, 15, 20, 30]
    sweep_acts      = []

    for s in sweep_strengths:
        out  = generate(model, sae, sweep_prompt, max_tokens=50,
                        feat_idx=best_feat, strength=s)
        full = (sweep_prompt + " " + out)[:500]
        acts = get_acts(model, sae, full)
        val  = acts[:, best_feat].mean().item()
        sweep_acts.append(val)
        print(f"  α = {s:>3}  →  activation = {val:.6f}")

    # CVS
    arr_s = np.array(sweep_strengths)
    arr_v = np.array(sweep_acts)
    if np.std(arr_v) > 1e-8:
        cvs, pval = stats.pearsonr(arr_s, arr_v)
    else:
        cvs, pval = 0.0, 1.0

    print(f"\n  CVS = {cvs:.4f}  (p = {pval:.6f})")

    # ── 6. Brain damage threshold ──
    print("\n[6/7] Finding brain damage threshold ...")

    damage_threshold = "None found (all OK)"
    for high_s in [30, 40, 50, 60, 80]:
        out = generate(model, sae, sweep_prompt, max_tokens=50,
                       feat_idx=best_feat, strength=high_s)
        rep = repetition_ratio(out)
        ok  = is_coherent(out)
        status = "✅ OK" if ok else "⚠️  DAMAGED"
        print(f"  α = {high_s:>3}  rep = {rep:.2f}  {status}")
        if not ok:
            damage_threshold = f"α = {high_s}"
            break

    # ── 7. Print performance matrix ──
    print("\n")
    print("=" * 60)
    print("   PERFORMANCE MATRIX")
    print("=" * 60)

    print(f"""
╔══════════════════════════════════════════════════════════╗
║  SYSTEM                                                  ║
╠══════════════════════════════════════════════════════════╣
║  GPU               : {gpu:<36} ║
║  VRAM Used         : {vram} GB{' '*(32-len(str(vram)))}║
║  Model Load Time   : {model_time} sec{' '*(31-len(str(model_time)))}║
║  SAE Load Time     : {sae_time} sec{' '*(31-len(str(sae_time)))}║
║  Hook Point        : {HOOK:<36} ║
║  SAE Features      : {sae.cfg.d_sae:<36} ║
╠══════════════════════════════════════════════════════════╣
║  FEATURE DISCOVERY                                       ║
╠══════════════════════════════════════════════════════════╣
║  Best Feature      : #{best_feat:<35} ║
║  Top 5 Features    : {str(feat_ids[:5]):<36} ║
╠══════════════════════════════════════════════════════════╣
║  STEERING EFFECT  (averaged across {len(prompts)} prompts)              ║
╠══════════════════════════════════════════════════════════╣""")

    avg_delta = np.mean([r["delta"] for r in all_results])
    avg_div   = np.mean([r["divergence"] for r in all_results])
    avg_diff  = np.mean([r["text_difference"] for r in all_results])
    avg_brep  = np.mean([r["baseline_rep"] for r in all_results])
    avg_srep  = np.mean([r["steered_rep"] for r in all_results])
    all_b_coh = all(r["baseline_coherent"] for r in all_results)
    all_s_coh = all(r["steered_coherent"] for r in all_results)

    print(f"║  Avg Δ Activation  : {avg_delta:+.6f}{' '*(26-len(f'{avg_delta:+.6f}'))}║")
    print(f"║  Avg Divergence    : {avg_div:.6f}{' '*(27-len(f'{avg_div:.6f}'))}║")
    print(f"║  Avg Text Change   : {avg_diff:.4f}{' '*(29-len(f'{avg_diff:.4f}'))}║")
    print(f"║  Baseline Coherent : {'YES' if all_b_coh else 'NO':<36} ║")
    print(f"║  Steered Coherent  : {'YES' if all_s_coh else 'NO':<36} ║")
    print(f"║  Baseline Repet.   : {avg_brep:.4f}{' '*(29-len(f'{avg_brep:.4f}'))}║")
    print(f"║  Steered Repet.    : {avg_srep:.4f}{' '*(29-len(f'{avg_srep:.4f}'))}║")

    print(f"""╠══════════════════════════════════════════════════════════╣
║  STRENGTH SWEEP                                          ║
╠══════════════════════════════════════════════════════════╣
║  Strengths         : {str(sweep_strengths):<36} ║
║  CVS Score         : {cvs:.4f}{' '*(29-len(f'{cvs:.4f}'))}║
║  p-value           : {pval:.6f}{' '*(27-len(f'{pval:.6f}'))}║
║  Damage Threshold  : {str(damage_threshold):<36} ║
╠══════════════════════════════════════════════════════════╣
║  VERDICT                                                 ║
╠══════════════════════════════════════════════════════════╣""")

    # Final verdict
    score = 0
    checks = []

    if all_b_coh:
        score += 1
        checks.append("✅ Baseline coherent")
    else:
        checks.append("❌ Baseline incoherent")

    if all_s_coh:
        score += 1
        checks.append("✅ Steered coherent")
    else:
        checks.append("❌ Steered incoherent")

    if abs(avg_delta) > 0.02:
        score += 1
        checks.append("✅ Activation shifted")
    else:
        checks.append("❌ No activation shift")

    if avg_diff > 0.1:
        score += 1
        checks.append("✅ Output text changed")
    else:
        checks.append("❌ Output unchanged")

    if cvs > 0.3:
        score += 1
        checks.append("✅ CVS shows causal link")
    else:
        checks.append("❌ CVS too low")

    if avg_div > 0.001:
        score += 1
        checks.append("✅ Internal state diverged")
    else:
        checks.append("❌ No internal divergence")

    for c in checks:
        print(f"║  {c:<55} ║")

    grade = f"{score}/6"
    if score >= 5:
        verdict = f"🟢 PASS  ({grade}) — Steering works!"
    elif score >= 3:
        verdict = f"🟡 PARTIAL ({grade}) — Some effect"
    else:
        verdict = f"🔴 FAIL  ({grade}) — Check setup"

    print(f"║{' '*58}║")
    print(f"║  {verdict:<55} ║")
    print(f"╚══════════════════════════════════════════════════════════╝")

    # ── Save report ──
    report = {
        "system": {
            "gpu": gpu, "vram_gb": vram,
            "model_time": model_time, "sae_time": sae_time,
            "hook": HOOK, "features": sae.cfg.d_sae,
        },
        "feature_discovery": {
            "best": best_feat,
            "top_10_ids": feat_ids,
            "top_10_scores": [round(v, 4) for v in feat_scores],
        },
        "per_prompt_results": all_results,
        "sweep": {
            "strengths": sweep_strengths,
            "activations": [round(v, 6) for v in sweep_acts],
            "cvs": round(cvs, 6),
            "p_value": round(pval, 6),
        },
        "summary": {
            "avg_delta": round(avg_delta, 6),
            "avg_divergence": round(avg_div, 6),
            "avg_text_diff": round(avg_diff, 4),
            "damage_threshold": damage_threshold,
            "score": grade,
            "verdict": verdict,
        }
    }

    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "overall_test_report.json"

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\n📄 Full report saved: {out_path}")
    print()


if __name__ == "__main__":
    main()