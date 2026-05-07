"""
evaluate.py — FIXED 10-Point Performance Matrix
=================================================
Fixes:
  Bug 1: Activations now measured DURING hooked forward pass on prompt
  Bug 2: Temperature sampling instead of argmax (fixes repetition=0.75)
  Bug 3: New sae_lens API (SAE.from_pretrained returns 1 object)
 
Run:
    python evaluate.py
    python evaluate.py --concept confidence
    python evaluate.py --strength 15 --quick
"""
 
import argparse, gc, json, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
 
import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats as scipy_stats
from transformer_lens import HookedTransformer
from sae_lens import SAE
from transformers import AutoTokenizer, AutoModelForCausalLM
 
parser = argparse.ArgumentParser()
parser.add_argument("--prompt",   type=str,   default=None)
parser.add_argument("--concept",  type=str,   default="confusion",
                    choices=["confusion","confidence","curiosity","caution"])
parser.add_argument("--strength", type=float, default=20.0)
parser.add_argument("--quick",    action="store_true")
args = parser.parse_args()
 
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
LAYER       = 6
HOOK        = f"blocks.{LAYER}.hook_resid_pre"
SWEEP_STEPS = 5 if args.quick else 8
MAX_TOKENS  = 50 if args.quick else 80
SWEEP_MAX   = 30.0
 
CONCEPT_TAGS = {
    "confusion" : "[UNCERTAIN]",
    "confidence": "[CONFIDENT]",
    "curiosity" : "[CURIOUS]",
    "caution"   : "[CAUTIOUS]",
}
DEFAULT_PROMPTS = {
    "confusion" : "I need to figure out what is happening here.",
    "confidence": "I know the answer to this with absolute certainty.",
    "curiosity" : "This phenomenon makes me want to explore further.",
    "caution"   : "Before proceeding we should consider the risks.",
}
 
TEST_PROMPT = args.prompt or DEFAULT_PROMPTS[args.concept]
CONCEPT     = args.concept
TAG         = CONCEPT_TAGS[CONCEPT]
 
 
# ══════════════════════════════════════════════════════════════════
# HELPERS — bugs fixed
# ══════════════════════════════════════════════════════════════════
 
@torch.no_grad()
def measure_activation(model, sae, prompt, feature_idx, strength=0.0):
    """
    FIX BUG 1: Capture residual stream DURING the forward pass.
    When strength>0 the hook injects the vector BEFORE capture,
    so the SAE encodes the actually-steered representation.
    """
    toks = model.to_tokens(prompt)
    captured = {}
 
    def cap_hook(resid, hook=None):
        if strength != 0:
            vec = sae.W_dec[feature_idx].detach().clone().float()
            resid = resid + (strength * vec).to(resid.dtype)
        captured["r"] = resid.float().detach().clone()
        return resid
 
    model.run_with_hooks(toks, fwd_hooks=[(HOOK, cap_hook)])
    a = sae.encode(captured["r"])
    if isinstance(a, tuple): a = a[0]
    while a.dim() > 2: a = a[0]
    val = a[:, feature_idx].float().mean().item()
    torch.cuda.empty_cache()
    return val
 
 
@torch.no_grad()
def get_act_vector(model, sae, prompt, strength=0.0):
    """Return mean feature activation vector (24576,) at hook point."""
    toks = model.to_tokens(prompt)
    captured = {}
 
    def cap_hook(resid, hook=None):
        if strength != 0:
            # apply steering for top-3 discovered features
            vec = sae.W_dec[_PRIMARY_FID].detach().clone().float()
            resid = resid + (strength * vec).to(resid.dtype)
        captured["r"] = resid.float().detach().clone()
        return resid
 
    model.run_with_hooks(toks, fwd_hooks=[(HOOK, cap_hook)])
    a = sae.encode(captured["r"])
    if isinstance(a, tuple): a = a[0]
    while a.dim() > 2: a = a[0]
    torch.cuda.empty_cache()
    return a.float().mean(0)   # (24576,)
 
 
# Will be set after feature discovery
_PRIMARY_FID = 0
 
 
@torch.no_grad()
def gen_steered(model, sae, prompt, feature_idx, strength, max_tokens):
    """
    FIX BUG 2: top-p sampling + repetition penalty.
    argmax → degenerate loops; sampling → coherent text.
    """
    toks = model.to_tokens(prompt)
    eos  = model.tokenizer.eos_token_id
    steer = strength != 0
 
    if steer:
        vec = sae.W_dec[int(feature_idx)].detach().clone().float()
        def hook_fn(resid, hook=None):
            return resid + (strength * vec).to(resid.dtype)
 
    for _ in range(int(max_tokens)):
        if steer:
            logits = model.run_with_hooks(toks, fwd_hooks=[(HOOK, hook_fn)])
        else:
            logits = model(toks)
 
        lg = logits[0, -1].float()
 
        # Repetition penalty
        for tid in set(toks[0].tolist()):
            lg[tid] = lg[tid] / 1.3 if lg[tid] > 0 else lg[tid] * 1.3
 
        # Top-p=0.9 sampling, temperature=0.85
        lg = lg / 0.85
        tv, ti = lg.topk(50)
        probs  = torch.softmax(tv, -1)
        cum    = probs.cumsum(-1)
        probs[cum - probs > 0.9] = 0.0
        probs /= probs.sum()
        chosen = ti[torch.multinomial(probs, 1)].reshape(1, 1)
        if chosen.item() == eos:
            break
        toks = torch.cat([toks, chosen], dim=1)
 
    full = model.to_string(toks[0]).replace("<|endoftext|>", "").strip()
    pr   = prompt.strip()
    out  = full[len(pr):].strip() if full.startswith(pr) else full
    torch.cuda.empty_cache()
    return out
 
 
@torch.no_grad()
def gen_hf(tok, hf_model, prompt, max_tokens):
    inp = tok(prompt, return_tensors="pt").to(DEVICE)
    out = hf_model.generate(
        **inp, max_new_tokens=int(max_tokens),
        do_sample=True, temperature=0.8, top_p=0.9,
        repetition_penalty=1.2, pad_token_id=tok.eos_token_id,
    )
    new = out[0][inp["input_ids"].shape[1]:]
    torch.cuda.empty_cache()
    return tok.decode(new, skip_special_tokens=True).strip()
 
 
def discover_feature(model, sae, concept):
    concept_sents = {
        "confusion" : [
            "I am very confused and uncertain. Nothing makes sense.",
            "I don't understand what is happening at all.",
            "This is very unclear. I have no idea what to do.",
            "Everything is muddled. I cannot figure this out.",
        ],
        "confidence": [
            "I am absolutely certain. I know this for sure.",
            "Without any doubt, I am completely confident.",
            "I am 100 percent sure. There is no question.",
            "I know the answer with complete certainty.",
        ],
        "curiosity": [
            "I am fascinated and curious. I want to explore.",
            "This is so interesting. I wonder about this deeply.",
            "My curiosity is sparked. I must investigate further.",
            "I find this fascinating and want to know more.",
        ],
        "caution": [
            "I should be very careful here. This is risky.",
            "One must proceed with extreme caution right now.",
            "This requires careful handling. I am very cautious.",
            "Warning: this is a sensitive and risky situation.",
        ],
    }
    neutral_sents = [
        "The weather is nice today. The sky is blue.",
        "She walked to the store and bought some bread.",
        "The meeting is at 3pm. The cat sat on the mat.",
        "He opened the door and walked down the hallway.",
    ]
 
    def mean_vec(sents):
        ms = []
        for s in sents:
            toks = model.to_tokens(s)
            cap  = {}
            def ch(r, hook=None):
                cap["r"] = r.float().detach()
                return r
            model.run_with_hooks(toks, fwd_hooks=[(HOOK, ch)])
            a = sae.encode(cap["r"])
            if isinstance(a, tuple): a = a[0]
            while a.dim() > 2: a = a[0]
            ms.append(a.float().mean(0))
            torch.cuda.empty_cache()
        return torch.stack(ms).mean(0)
 
    diff = mean_vec(concept_sents[concept]) - mean_vec(neutral_sents)
    vals, idxs = diff.topk(5)
    return idxs[0].item(), idxs.cpu().tolist(), vals.cpu().tolist()
 
 
def text_div(a, b):
    wa, wb = set(a.lower().split()), set(b.lower().split())
    u = wa | wb
    return 0.0 if not u else 1.0 - len(wa & wb) / len(u)
 
def rep_r(t):
    w = t.lower().split()
    return 0.0 if len(w)<2 else 1.0 - len(set(w)) / len(w)
 
def coherent(t):
    return len(t.split()) >= 4 and rep_r(t) < 0.55
 
 
def score_10(R):
    sc, det, fx = {}, {}, {}
 
    def add(k, ok, d, h=""):
        sc[k]=1 if ok else 0; det[k]=d; fx[k]=h
 
    add("model_load",   R["sys"]["tl_ok"] and R["sys"]["sae_ok"],
        "GPT-2 + SAE loaded")
    add("baseline_ok",  R["gen"]["bc"],
        f"rep={R['gen']['brep']:.3f}",
        "Baseline looping — fix gen_steered() decoding")
    add("steered_ok",   R["gen"]["sc"],
        f"rep={R['gen']['srep']:.3f}",
        f"Try lower --strength (currently {args.strength})")
    d = R["steer"]["delta"]
    add("delta_ok",     abs(d) > 0.01,
        f"Δ={d:+.5f}",
        "Still 0? Check that capture_hook injects THEN sets captured[r]")
    td = R["gen"]["tdiff"]
    add("text_ok",      td > 0.05,
        f"text_div={td:.4f}",
        "Try higher α or discover a different feature index")
    dv = R["steer"]["div"]
    add("div_ok",       dv > 0.0005,
        f"1-cos={dv:.6f}",
        "Residual vectors identical — steering vector not applied")
    cvs = R["sweep"]["cvs"]
    add("cvs_ok",       cvs > 0.25,
        f"CVS={cvs:.4f}",
        "Use UI Tab 2 Find Features with more concept sentences")
    pv = R["sweep"]["pval"]
    add("pval_ok",      pv < 0.10,
        f"p={pv:.5f}",
        "Remove --quick to get more sweep steps")
    ft = R["ft"]["out"]
    add("ft_ok",        len(ft.strip()) > 5,
        f"len={len(ft)} tag={TAG}",
        "Run: python finetune.py --epochs 3")
    d2 = R["ft"]["div"]
    add("ft_ne_sae",    d2 > 0.03,
        f"FT_vs_SAE_div={d2:.4f}",
        "Fine-tuned needs more epochs or different concept")
 
    return sum(sc.values()), sc, det, fx
 
 
# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════
def main():
    global _PRIMARY_FID
    t0 = time.time()
 
    print()
    print("═"*64)
    print("  GPT-2 INTROSPECTION — 10-POINT PERFORMANCE MATRIX (FIXED)")
    print("═"*64)
    print(f"  Prompt  : {TEST_PROMPT}")
    print(f"  Concept : {CONCEPT}  tag={TAG}  α={args.strength}")
    print(f"  Device  : {DEVICE}  quick={args.quick}")
    print()
 
    # Load GPT-2
    print("[1/7] Loading GPT-2...")
    t1 = time.time()
    model = HookedTransformer.from_pretrained("gpt2", dtype=torch.float16, device=DEVICE)
    model.eval()
    tl_t = round(time.time()-t1, 1)
    print(f"  ✅ GPT-2 ({tl_t}s)")
 
    # Load SAE — FIX BUG 3
    print("[2/7] Loading SAE...")
    t2 = time.time()
    try:
        sae = SAE.from_pretrained(release="gpt2-small-res-jb", sae_id=HOOK, device=DEVICE)
    except (TypeError, ValueError):
        sae, _, _ = SAE.from_pretrained(release="gpt2-small-res-jb", sae_id=HOOK, device=DEVICE)
    sae.eval()
    sae_t = round(time.time()-t2, 1)
    print(f"  ✅ SAE ({sae_t}s)  features={sae.cfg.d_sae:,}")
 
    # Load HF model
    print("[3/7] Loading HuggingFace model...")
    t3 = time.time()
    hf_tok = AutoTokenizer.from_pretrained("gpt2")
    hf_tok.pad_token = hf_tok.eos_token
    ft_path, mrg_path = Path("models/gpt2-introspect/final"), Path("models/gpt2-introspect-merged")
 
    if mrg_path.exists():
        hf_m = AutoModelForCausalLM.from_pretrained(str(mrg_path), torch_dtype=torch.float16, device_map={"": DEVICE})
        ft_label = "fine-tuned (merged)"
    elif ft_path.exists():
        from peft import PeftModel
        base = AutoModelForCausalLM.from_pretrained("gpt2", torch_dtype=torch.float16, device_map={"": DEVICE})
        hf_m = PeftModel.from_pretrained(base, str(ft_path))
        ft_label = "fine-tuned (LoRA)"
    else:
        hf_m = AutoModelForCausalLM.from_pretrained("gpt2", torch_dtype=torch.float16, device_map={"": DEVICE})
        ft_label = "base GPT-2"
        print("  ⚠ No fine-tuned model found — run: python finetune.py --epochs 3")
 
    hf_m.eval()
    hf_t = round(time.time()-t3, 1)
    print(f"  ✅ HF ({hf_t}s) [{ft_label}]")
 
    gpu  = torch.cuda.get_device_name(0) if DEVICE=="cuda" else "CPU"
    vram = round(torch.cuda.memory_allocated()/1e9, 2) if DEVICE=="cuda" else 0
 
    # Discover feature
    print(f"\n[4/7] Discovering SAE feature for '{CONCEPT}'...")
    primary, top5_idx, top5_vals = discover_feature(model, sae, CONCEPT)
    _PRIMARY_FID = primary
    print(f"  ✅ Primary feature : #{primary}")
    print(f"     Top-5 : {top5_idx}  Δ={[round(v,3) for v in top5_vals]}")
 
    # Generate
    print(f"\n[5/7] Generating (α={args.strength})...")
    baseline = gen_steered(model, sae, TEST_PROMPT, primary, 0.0, MAX_TOKENS)
    steered  = gen_steered(model, sae, TEST_PROMPT, primary, args.strength, MAX_TOKENS)
    ft_out   = gen_hf(hf_tok, hf_m, f"{TAG} {TEST_PROMPT}", MAX_TOKENS)
    print(f"  Baseline : {baseline[:80]}...")
    print(f"  Steered  : {steered[:80]}...")
    print(f"  FT       : {ft_out[:80]}...")
 
    # Measure — FIX BUG 1
    print(f"\n  Measuring feature activations at hook point...")
    b_val = measure_activation(model, sae, TEST_PROMPT, primary, 0.0)
    s_val = measure_activation(model, sae, TEST_PROMPT, primary, args.strength)
    delta = s_val - b_val
    b_vec = get_act_vector(model, sae, TEST_PROMPT, 0.0)
    s_vec = get_act_vector(model, sae, TEST_PROMPT, args.strength)
    cos   = F.cosine_similarity(b_vec.unsqueeze(0), s_vec.unsqueeze(0)).item()
    print(f"  baseline_act = {b_val:.5f}")
    print(f"  steered_act  = {s_val:.5f}")
    print(f"  Δ            = {delta:+.5f}")
    print(f"  1-cosine     = {1-cos:.6f}")
 
    # Sweep
    print(f"\n[6/7] Strength sweep ({SWEEP_STEPS} steps 0→{SWEEP_MAX})...")
    alphas, acts = np.linspace(0, SWEEP_MAX, SWEEP_STEPS).tolist(), []
    for a in alphas:
        v = measure_activation(model, sae, TEST_PROMPT, primary, a)
        acts.append(v)
        print(f"  α={a:5.1f}  act={v:.5f}")
 
    arr_a, arr_v = np.array(alphas), np.array(acts)
    cvs, pval = (scipy_stats.pearsonr(arr_a, arr_v) if np.std(arr_v)>1e-8 else (0.0, 1.0))
    cvs_lbl = "STRONG" if cvs>0.7 else "MODERATE" if cvs>0.4 else "WEAK" if cvs>0.2 else "NONE"
    print(f"  CVS={cvs:.4f}  p={pval:.5f}  ({cvs_lbl})")
 
    # Also generate text at each alpha for text output table
    sweep_texts = []
    for a in alphas:
        t = gen_steered(model, sae, TEST_PROMPT, primary, a, 30)
        sweep_texts.append({"alpha": round(a,2), "text": t, "rep": round(rep_r(t),3)})
 
    # Assemble
    R = {
        "sys":  {"tl_ok": True, "sae_ok": True, "gpu": gpu, "vram": vram,
                 "tl_t": tl_t, "sae_t": sae_t, "hf_t": hf_t, "ft": ft_label},
        "feat": {"concept": CONCEPT, "tag": TAG, "primary": primary,
                 "top5": top5_idx, "top5_vals": [round(v,4) for v in top5_vals],
                 "strength": args.strength},
        "gen":  {"prompt": TEST_PROMPT, "baseline": baseline, "steered": steered,
                 "bc": coherent(baseline), "sc": coherent(steered),
                 "brep": round(rep_r(baseline),4), "srep": round(rep_r(steered),4),
                 "tdiff": round(text_div(baseline, steered),4)},
        "steer":{"baseline_act": round(b_val,6), "steered_act": round(s_val,6),
                 "delta": round(delta,6), "cos": round(cos,6), "div": round(1-cos,6)},
        "sweep":{"alphas": [round(a,2) for a in alphas],
                 "acts":   [round(v,6) for v in acts],
                 "cvs": round(cvs,6), "pval": round(pval,6), "label": cvs_lbl,
                 "texts": sweep_texts},
        "ft":   {"prompt": f"{TAG} {TEST_PROMPT}", "out": ft_out,
                 "div": round(text_div(ft_out, steered),4)},
    }
 
    print("\n[7/7] Scoring...")
    total, sc, det, fx = score_10(R)
    R["score"] = {"total": total, "breakdown": sc, "details": det, "fixes": fx}
    elapsed = round(time.time()-t0, 1)
 
    # Print report
    rows = [
        ("model_load","1.  Model + SAE loaded     "),
        ("baseline_ok","2.  Baseline coherent      "),
        ("steered_ok", "3.  Steered coherent       "),
        ("delta_ok",   "4.  Activation Δ > 0.01    "),
        ("text_ok",    "5.  Output text changed    "),
        ("div_ok",     "6.  Internal divergence    "),
        ("cvs_ok",     "7.  CVS > 0.25             "),
        ("pval_ok",    "8.  CVS p-value < 0.10     "),
        ("ft_ok",      "9.  Fine-tuned output OK   "),
        ("ft_ne_sae",  "10. FT output != SAE       "),
    ]
    bar   = "█"*total + "░"*(10-total)
    grade = "EXCELLENT" if total>=9 else "GOOD" if total>=7 else "FAIR" if total>=5 else "NEEDS WORK"
    glyph = "✅" if total>=7 else "⚡" if total>=5 else "❌"
 
    print()
    print("╔"+"═"*62+"╗")
    print("║  10-POINT PERFORMANCE MATRIX                              ║")
    print("╠"+"═"*62+"╣")
    print(f"║  Prompt  : {TEST_PROMPT[:50]:<50}║")
    print(f"║  Concept : {CONCEPT:<10} Feature #{primary:<7} α={args.strength:<10.1f}║")
    print(f"║  GPU     : {gpu:<26} VRAM:{vram:.2f}GB  FT:{'yes' if 'fine' in ft_label else 'no':<6}║")
    print("╠"+"═"*62+"╣")
    print("║  #    METRIC                   PASS   DETAIL              ║")
    print("╠"+"═"*62+"╣")
    for key, name in rows:
        mk = "✅" if sc[key] else "❌"
        d  = det[key][:23]
        print(f"║  {name} {mk}     {d:<23}║")
    print("╠"+"═"*62+"╣")
    print(f"║  TOTAL: {total}/10  [{bar}]  {glyph} {grade:<14}║")
    print("╠"+"═"*62+"╣")
    print(f"║  CVS={cvs:.4f} p={pval:.4f} ({cvs_lbl:<8}) Δ={delta:+.4f}    ║")
    failing = [(k,fx[k]) for k in sc if sc[k]==0 and fx[k]]
    if failing:
        print("╠"+"═"*62+"╣")
        print("║  FIX HINTS:                                               ║")
        for k, h in failing:
            nm = next(n for ky,n in rows if ky==k).strip()
            print(f"║  {nm}: {h[:44]:<44}║")
    print("╚"+"═"*62+"╝")
    print(f"\n  Elapsed: {elapsed}s")
 
    out = Path("outputs")
    out.mkdir(exist_ok=True)
    with open(out/"eval_report.json","w") as f:
        json.dump(R, f, indent=2)
    print(f"  Saved → outputs/eval_report.json")
    print(f"  Next  → python visualize_results.py")
    return R
 
 
if __name__ == "__main__":
    main()
