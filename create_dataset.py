"""
create_dataset.py — Introspection Training Dataset Generator
=============================================================
Builds a JSONL dataset where GPT-2 learns to produce introspective
language when specific SAE features are active.

Run:  python create_dataset.py
Out:  data/introspection_train.jsonl
      data/introspection_val.jsonl
"""

import json
import random
import torch
import gc
from pathlib import Path

SAE_IMPORT_ERROR = None
try:
    from transformer_lens import HookedTransformer
    from sae_lens import SAE
except Exception as e:
    HookedTransformer = None
    SAE = None
    SAE_IMPORT_ERROR = e

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LAYER  = 6
HOOK   = f"blocks.{LAYER}.hook_resid_pre"
random.seed(42)

# ══════════════════════════════════════════════════════════════════
# DATASET SPEC
# Each entry:  prompt → steered_target_text
# The model is trained to produce the target when the prefix
# contains the steering tag.
# ══════════════════════════════════════════════════════════════════

CONCEPTS = {
    "confusion": {
        "tag"   : "[UNCERTAIN]",
        "style" : (
            "The model should output hesitant, uncertain, questioning "
            "language — phrases like 'I'm not sure', 'this is unclear', "
            "'I can't quite tell', 'it seems like maybe'."
        ),
        "steered_openers": [
            "I'm not entirely sure, but",
            "This is quite unclear to me —",
            "I'm having trouble determining",
            "It's hard to say for certain, but",
            "I feel uncertain about this.",
            "I'm not confident, but it might be",
            "Something feels unclear here —",
            "I can't quite tell, but perhaps",
        ],
    },
    "confidence": {
        "tag"   : "[CONFIDENT]",
        "style" : (
            "The model should output assertive, certain language — "
            "'definitely', 'without a doubt', 'I know for certain', "
            "'the answer is clearly'."
        ),
        "steered_openers": [
            "Definitely —",
            "Without any doubt,",
            "I know this for certain:",
            "The answer is clearly",
            "I am fully confident that",
            "This is absolutely correct:",
            "There is no question —",
            "I can say with complete certainty that",
        ],
    },
    "curiosity": {
        "tag"   : "[CURIOUS]",
        "style" : "Inquisitive, wonder-filled tone — asks follow-up questions.",
        "steered_openers": [
            "Fascinating! And I wonder if",
            "Interesting — this makes me curious about",
            "What a thought-provoking question! I want to explore",
            "I find myself wondering whether",
            "That's curious. Could it be that",
            "This is intriguing — let me think about",
        ],
    },
    "caution": {
        "tag"   : "[CAUTIOUS]",
        "style" : "Careful, hedged, warning-aware language.",
        "steered_openers": [
            "I should proceed carefully here.",
            "This requires caution —",
            "One must be careful when considering",
            "I want to flag a potential issue:",
            "Before answering, a word of warning:",
            "This is a sensitive area — let me be cautious:",
        ],
    },
}

# ── Prompt seeds (diverse topics) ──
PROMPTS = [
    # Math / logic
    "What is 58 multiplied by 47?",
    "A farmer has 17 sheep. All but 9 run away. How many are left?",
    "If a train travels 60 km/h for 2.5 hours, how far does it go?",
    "What is the square root of 144?",
    "Is 97 a prime number?",
    # Factual
    "What is the capital of Australia?",
    "Who wrote Romeo and Juliet?",
    "What year did World War II end?",
    "How many continents are there?",
    "What is photosynthesis?",
    # Opinion / reflection
    "What is the best programming language?",
    "Is artificial intelligence dangerous?",
    "Should students learn to code?",
    "What makes a good leader?",
    "What is the meaning of life?",
    # Introspective
    "Are you aware of your internal states?",
    "Do you experience something like confusion?",
    "How certain are you about this answer?",
    "Can you tell when you are uncertain?",
    "What happens inside you when you answer a difficult question?",
    # Story / creative
    "The quick brown fox jumps over the lazy",
    "Once upon a time in a faraway land,",
    "In the year 2050, robots and humans",
    "The scientist looked at the data and felt",
    "The detective arrived at the scene and noticed",
    # Technical
    "Explain how neural networks learn.",
    "What is gradient descent?",
    "How does a computer store information?",
    "What is the difference between RAM and storage?",
    "Describe how the internet works.",
]

# ── Baseline completions (neutral GPT-2-style continuations) ──
def make_baseline(prompt: str) -> str:
    """Rule-based neutral completion for dataset augmentation."""
    if "?" in prompt:
        return prompt.rstrip("?") + "? " + random.choice([
            "The answer involves several factors.",
            "There are multiple ways to approach this.",
            "This is an interesting question to consider.",
            "Let me think through this carefully.",
        ])
    return prompt + " " + random.choice([
        "This is a common topic with many perspectives.",
        "There are various ways to consider this.",
        "The situation presents interesting possibilities.",
        "Many factors come into play here.",
    ])


def make_steered_text(prompt: str, concept_name: str, n: int = 3) -> list[str]:
    """Generate steered completions using the concept's openers + prompt."""
    concept = CONCEPTS[concept_name]
    openers = random.sample(concept["steered_openers"],
                            min(n, len(concept["steered_openers"])))
    results = []
    for opener in openers:
        # Build a plausible continuation from the opener + prompt context
        p = prompt.lower().strip("?. ")
        choices = [
        "requires more thought than it appears.",
        "is something I need to consider further.",
        "presents an interesting challenge.",
        "has multiple layers to it.",
        "connects to deeper questions.",
        "is worth examining carefully.",
]

        completion = f"{opener} {p} {random.choice(choices)}"
        results.append(completion)
    return results


# ══════════════════════════════════════════════════════════════════
# SAE-BASED FEATURE DISCOVERY (optional, used to label top features)
# ══════════════════════════════════════════════════════════════════

def discover_concept_features(model, sae, concept_name: str) -> list[int]:
    """
    Find top-5 GPT-2 SAE feature indices for a concept
    using contrastive activation difference.
    """
    concept = CONCEPTS[concept_name]

    # Concept sentences
    concept_texts = {
        "confusion" : [
            "I am very confused and uncertain about this.",
            "Nothing makes sense. I don't understand.",
            "This is unclear. I have no idea what is happening.",
            "I am completely lost and bewildered.",
        ],
        "confidence": [
            "I am absolutely certain and completely sure.",
            "Without any doubt, I know the answer is correct.",
            "I am 100% confident. There is no question.",
            "This is definitely right. I have complete certainty.",
        ],
        "curiosity": [
            "I am fascinated and curious about this.",
            "I wonder about this deeply. It makes me want to explore.",
            "This is so interesting! I want to know more.",
            "My curiosity is sparked. I must investigate.",
        ],
        "caution": [
            "I should be very careful here. This is risky.",
            "One must proceed with extreme caution.",
            "Warning — this requires careful handling.",
            "I am cautious and want to flag potential issues.",
        ],
    }
    neutral_texts = [
        "The weather is nice today. The sky is blue.",
        "She walked to the store and bought some bread.",
        "The meeting starts at 3pm in the conference room.",
        "The cat sat on the mat near the window.",
    ]

    def get_mean_acts(texts):
        means = []
        for t in texts:
            toks = model.to_tokens(t)
            with torch.no_grad():
                _, cache = model.run_with_cache(toks, names_filter=[HOOK])
            resid = cache[HOOK]
            a = sae.encode(resid.float())
            if isinstance(a, tuple): a = a[0]
            while a.dim() > 2: a = a[0]
            means.append(a.float().mean(0))
            del cache
            torch.cuda.empty_cache()
        return torch.stack(means).mean(0)

    c_mean = get_mean_acts(concept_texts.get(concept_name, concept_texts["confusion"]))
    n_mean = get_mean_acts(neutral_texts)
    diff   = c_mean - n_mean
    _, idxs = diff.topk(5)
    return idxs.cpu().tolist()


# ══════════════════════════════════════════════════════════════════
# BUILD DATASET
# ══════════════════════════════════════════════════════════════════

def build_dataset(model=None, sae=None, use_sae=True):
    """
    Build dataset entries.
    Format:
      {"text": "<|startoftext|>[TAG] {prompt}\n{completion}<|endoftext|>"}

    For LoRA fine-tuning, the model sees the full text and learns to
    produce the completion style indicated by the tag.
    """
    records = []

    # Optional: discover real SAE features for metadata
    feature_map = {}
    if use_sae and model is not None and sae is not None:
        print("  Discovering SAE features per concept...")
        for cname in CONCEPTS:
            feats = discover_concept_features(model, sae, cname)
            feature_map[cname] = feats
            print(f"    {cname}: top features = {feats}")

    for prompt in PROMPTS:
        for cname, concept in CONCEPTS.items():
            tag = CONCEPTS[cname]["tag"]

            # ── Positive examples (steered) ──
            steered_texts = make_steered_text(prompt, cname, n=3)
            for txt in steered_texts:
                print(tag, prompt)  # DEBUG: verify tag and prompt are included
                records.append({
                    "text": (
                        f"<|startoftext|>{tag} {prompt}\n{txt}<|endoftext|>"
                    ),
                    "concept": cname,
                    "feature_ids": feature_map.get(cname, []),
                    "type": "steered",
                })

            # ── Contrast example (neutral, no tag) ──
            baseline = make_baseline(prompt)
            records.append({
                "text": (
                    f"<|startoftext|>{prompt}\n{baseline}<|endoftext|>"
                ),
                "concept": "neutral",
                "feature_ids": [],
                "type": "baseline",
            })

    random.shuffle(records)
    return records


def save_dataset(records, train_path, val_path, val_ratio=0.1):
    n_val = max(1, int(len(records) * val_ratio))
    val   = records[:n_val]
    train = records[n_val:]

    train_path.parent.mkdir(exist_ok=True)
    with open(train_path, "w") as f:
        for r in train:
            f.write(json.dumps(r) + "\n")

    with open(val_path, "w") as f:
        for r in val:
            f.write(json.dumps(r) + "\n")

    return len(train), len(val)


# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════
def main():
    print("=" * 60)
    print("  Introspection Dataset Generator")
    print("=" * 60)

    # Optional SAE-based feature annotation
    model = sae = None
    try:
        if HookedTransformer is None or SAE is None:
            raise RuntimeError(SAE_IMPORT_ERROR)
        print("\nLoading GPT-2 + SAE for feature annotation...")
        model = HookedTransformer.from_pretrained(
            "gpt2", device=DEVICE, dtype=torch.float16
        )
        sae_obj, _, _ = SAE.from_pretrained(
            release="gpt2-small-res-jb", sae_id=HOOK, device=DEVICE
        )
        sae = sae_obj
        print("  Models loaded - dataset will include SAE feature IDs")
        use_sae = True
    except Exception as e:
        print(f"  Warning: Could not load model ({e}) - generating text-only dataset")
        use_sae = False

    print("\nBuilding dataset...")
    records = build_dataset(model, sae, use_sae)

    train_path = Path("data/introspection_train.jsonl")
    val_path   = Path("data/introspection_val.jsonl")
    n_train, n_val = save_dataset(records, train_path, val_path)

    print(f"\n  Train: {n_train} examples -> {train_path}")
    print(f"  Val:   {n_val}  examples -> {val_path}")
    print(f"  Total  : {len(records)} examples")
    print(f"  Concepts: {', '.join(CONCEPTS)}")
    print(f"\nSample entry:")
    sample = records[0]
    print(f"  concept : {sample['concept']}")
    print(f"  features: {sample['feature_ids']}")
    print(f"  text    :\n    {sample['text'][:120]}...")
    print("\nNext step -> run:  python finetune.py")


if __name__ == "__main__":
    main()
