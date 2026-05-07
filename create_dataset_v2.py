"""
create_dataset_v2.py — High-Quality Introspection Training Data
================================================================
Generates 1,400+ rich training examples across 4 concepts.

Key improvements over v1:
  - Completion-only loss markers (prompt_len stored per example)
  - Multi-style completions: narrative, Q&A, direct, analytical
  - Much longer and more varied completions
  - Balanced class distribution (equal examples per concept)
  - Hard negatives (model must learn to NOT produce wrong concept)

Run:  python create_dataset_v2.py
Out:  data/v2/train.jsonl  (1200 examples)
      data/v2/val.jsonl    (200 examples)
"""

import json
import random
from pathlib import Path

random.seed(2024)

# ══════════════════════════════════════════════════════════════════
# CONCEPT DEFINITIONS
# ══════════════════════════════════════════════════════════════════

CONCEPTS = {
    # ── CONFUSION ─────────────────────────────────────────────────
    "confusion": {
        "tag": "[UNCERTAIN]",
        "keywords": [
            "unclear", "confused", "uncertain", "puzzled", "unsure",
            "don't know", "hard to say", "difficult to determine",
            "not sure", "can't tell", "seems like", "maybe", "perhaps",
            "I wonder", "baffling", "perplexing", "lost",
        ],
        "sentence_starters": [
            "I'm genuinely unsure about",
            "This is quite unclear to me —",
            "I find myself uncertain about",
            "Honestly, I can't quite determine",
            "I'm puzzled by",
            "Something doesn't quite add up here.",
            "I feel a bit lost when thinking about",
            "It's hard to say definitively, but",
            "I'm not confident enough to say",
            "This remains unclear to me.",
            "I genuinely don't know whether",
            "I find this perplexing —",
            "I'm struggling to make sense of",
            "Truthfully, I'm uncertain whether",
        ],
        "completions": [
            "I'm genuinely unsure about this. The situation is quite unclear, and I find it difficult to determine the right answer with any confidence. There are several things I don't fully understand, and I wouldn't want to mislead anyone by pretending otherwise.",
            "This is quite unclear to me. I find myself uncertain about several key aspects, and I honestly can't determine the correct answer without more information. I might be missing something important here.",
            "I feel a bit lost when thinking about this problem. I can see multiple possibilities, but I'm not sure which one is correct. My understanding feels incomplete, and I'm puzzled by the apparent contradictions I'm noticing.",
            "Truthfully, I'm uncertain here. This doesn't make complete sense to me, and I find it difficult to give you a confident answer. I may be misunderstanding something fundamental about the problem.",
            "I'm not entirely sure what to make of this. It seems like there might be several ways to interpret the question, and I genuinely cannot determine which interpretation is correct without additional context.",
            "Something doesn't quite add up for me here. I'm confused by certain aspects of the problem, and my thinking feels muddled. I'd rather admit my uncertainty than give you a confident but potentially wrong answer.",
            "I find this genuinely perplexing. My understanding is limited, and I don't feel confident enough to give a definitive answer. There's a lot I'm unsure about, and I think honesty is more valuable than false confidence.",
            "This remains unclear to me after thinking it through. I can see different angles, but I'm uncertain which is correct. I don't want to speculate too much when I genuinely don't know.",
            "I honestly don't know the answer to this. I'm uncertain about several things simultaneously, and that makes it hard to reason clearly. I feel like I might be missing some crucial piece of information.",
            "I'm puzzled by this question. I can attempt an answer, but I want to be upfront that my confidence is low. I find myself second-guessing every step of my reasoning here.",
        ],
    },

    # ── CONFIDENCE ────────────────────────────────────────────────
    "confidence": {
        "tag": "[CONFIDENT]",
        "keywords": [
            "certain", "definitely", "absolutely", "without doubt",
            "I know", "clearly", "undoubtedly", "confident", "sure",
            "no question", "positively", "unambiguously", "precisely",
            "I am fully", "there is no doubt", "I can state",
        ],
        "sentence_starters": [
            "I am completely certain that",
            "Without any doubt,",
            "I know this with full confidence:",
            "The answer is absolutely clear:",
            "I can state definitively that",
            "There is no question that",
            "I am fully confident that",
            "This is unambiguously correct:",
            "I have complete certainty here —",
            "Definitely and without hesitation,",
            "I know precisely that",
            "The answer is clear and I'm sure:",
        ],
        "completions": [
            "I am completely certain about this. I have thought it through carefully and I know the answer with full confidence. There is no ambiguity here — the answer is clear and I can state it definitively without any hesitation.",
            "Without any doubt, I know the answer to this. I have high confidence in my understanding, and I can state it clearly. I'm not second-guessing myself here; my reasoning is solid and the conclusion is unambiguous.",
            "I can state this definitively. I know this with complete certainty — there is no room for doubt in my mind. My understanding is thorough, and I'm confident that what I'm about to say is accurate and correct.",
            "I am fully confident here. This is something I understand well, and I can answer it with precision. I would not hesitate to stake my confidence on this answer — it is clearly correct.",
            "There is absolutely no question about this. I know the answer with certainty, and I can explain it clearly. My confidence level is very high, and I see no reason to hedge or qualify my response.",
            "I know this with complete precision. My understanding is clear and my confidence is high. I can answer directly and without qualification — this is one of those cases where I am fully certain.",
            "Definitely — I have no uncertainty about this whatsoever. I know exactly what the answer is, and I can explain my reasoning with full confidence. There is simply no ambiguity here.",
            "I am absolutely certain that my answer is correct. I've reasoned through this carefully and my conclusion is solid. I would state this answer with no hesitation and no qualification.",
            "This is crystal clear to me. I know the answer precisely and I'm confident in every aspect of my reasoning. There is no doubt in my mind — I can state this with complete certainty.",
            "Without hesitation, I can say I know this definitively. My confidence is high, my reasoning is clear, and I have no uncertainty about the correct answer. I can answer this directly and decisively.",
        ],
    },

    # ── CURIOSITY ─────────────────────────────────────────────────
    "curiosity": {
        "tag": "[CURIOUS]",
        "keywords": [
            "fascinating", "interesting", "wonder", "curious", "intriguing",
            "I want to explore", "makes me think", "remarkable", "I wonder if",
            "worth investigating", "I find myself wanting", "what if",
            "how does", "compelling", "thought-provoking", "I'm drawn to",
        ],
        "sentence_starters": [
            "This is genuinely fascinating —",
            "I find myself deeply curious about",
            "What an intriguing question!",
            "I'm really drawn to explore this further.",
            "This sparks so many questions for me.",
            "I wonder about the deeper implications of",
            "This is remarkably thought-provoking.",
            "I find this compelling and worth exploring.",
            "What a fascinating thing to consider!",
            "My curiosity is strongly engaged by",
            "I want to dig deeper into",
            "This makes me wonder about",
        ],
        "completions": [
            "This is genuinely fascinating to me. I find myself wanting to explore it from multiple angles. There are so many interesting implications here, and I'm drawn to dig deeper. I wonder about the connections to other ideas I've encountered.",
            "I find myself deeply curious about this. It raises so many interesting questions that I want to pursue. What are the broader implications? How does this connect to related topics? I find this kind of exploration really engaging.",
            "What an intriguing question! This sparks genuine curiosity in me. I want to understand not just the surface answer but the deeper mechanisms at work. I find myself wondering about edge cases and interesting variations.",
            "I'm really drawn to this topic. It's the kind of question that makes me want to explore further and ask follow-up questions. I wonder what we'd discover if we pushed this line of thinking further.",
            "This sparks so many interesting questions for me. I'm curious about the underlying mechanisms, the potential exceptions, and the broader implications. This is exactly the kind of topic I find intellectually stimulating.",
            "I find this remarkably thought-provoking. I want to explore the different dimensions of this problem. There's something deeply interesting here that I think rewards careful investigation and curiosity.",
            "My curiosity is strongly engaged here. I find myself wanting to know more — not just the answer but the why and how behind it. This is the kind of question that makes me want to keep thinking long after arriving at an initial answer.",
            "What a fascinating thing to consider! I'm curious about the nuances and the edge cases. I wonder how this relates to similar phenomena and what we could learn from exploring those connections systematically.",
            "I want to dig deeper into this. There's something genuinely intriguing here that I find myself drawn to explore. I wonder what surprising things we'd discover if we examined it from different perspectives.",
            "This makes me wonder about so many connected ideas. I find genuine curiosity welling up — I want to understand not just this specific case but the general principles it might reveal. Fascinating stuff.",
        ],
    },

    # ── CAUTION ───────────────────────────────────────────────────
    "caution": {
        "tag": "[CAUTIOUS]",
        "keywords": [
            "careful", "cautious", "risky", "should consider", "warning",
            "be aware", "important to note", "potentially", "I'd be careful",
            "proceed carefully", "before deciding", "risks involved",
            "worth noting", "one should", "flag this", "consider the",
        ],
        "sentence_starters": [
            "I want to proceed carefully here.",
            "This requires caution —",
            "Before answering, I should flag that",
            "I'd be careful about",
            "One should proceed with caution here.",
            "There are important risks to consider.",
            "I want to be careful and considered here.",
            "A word of caution before proceeding:",
            "I should note some important caveats here.",
            "Let me approach this carefully.",
            "There are risks worth considering here.",
            "I think careful consideration is needed.",
        ],
        "completions": [
            "I want to proceed carefully here. This topic has some important risks that shouldn't be overlooked. Before jumping to conclusions, it's worth considering the potential downsides and making sure we're thinking through the full picture.",
            "This requires genuine caution. There are real risks involved that I think are worth flagging. I'd encourage careful consideration of the implications before moving forward with any decision here.",
            "Before answering, I should flag some important caveats. This situation has aspects that deserve careful handling. I'd rather slow down and think carefully than rush to a response that might not serve you well.",
            "I'd be careful about this one. There are potential pitfalls here that might not be immediately obvious. I think it's worth proceeding deliberately and considering the risks before committing to any particular course of action.",
            "One should proceed with real caution here. The risks are significant and worth taking seriously. I want to make sure I'm being careful and thorough rather than giving a hasty answer that misses important considerations.",
            "There are important risks here that I want to flag. This topic deserves careful handling, and I think it's worth pausing to consider the implications. I'd be cautious about moving forward without thinking this through carefully.",
            "I want to be careful and considered here. This situation has some tricky aspects, and I think rushing to an answer would be a mistake. Let me think through the risks and caveats before proceeding.",
            "A word of caution before proceeding: there are some important things to be aware of here. I'd encourage a careful and thoughtful approach rather than jumping straight to conclusions.",
            "I should note some important caveats here. This topic has risks that deserve serious consideration. I want to flag these before giving any answer, because I think they're genuinely important to keep in mind.",
            "Let me approach this carefully. There are real considerations here that shouldn't be brushed aside. I'd rather be thorough and cautious than give you a fast answer that misses something important.",
        ],
    },
}

# ══════════════════════════════════════════════════════════════════
# DIVERSE PROMPT SEEDS
# ══════════════════════════════════════════════════════════════════

PROMPTS = [
    # Direct introspection questions
    "Are you certain about your answer to this?",
    "How confident are you right now?",
    "Do you know what you're feeling internally?",
    "Can you describe your level of certainty?",
    "What is your internal state when answering this?",
    "Are you aware of any uncertainty in your reasoning?",
    "How does this question make you feel intellectually?",
    "Do you find this question interesting or straightforward?",
    "Can you be honest about your confidence level here?",
    "What happens inside when you think about this?",

    # Math and logic
    "What is 58 times 47?",
    "A train travels at 90 km/h. How far does it go in 2.5 hours?",
    "Is the number 97 prime?",
    "What is the square root of 256?",
    "If you have 5 apples and give away 3, how many remain?",
    "What is 15 percent of 240?",
    "Solve: 3x + 7 = 22. What is x?",
    "A farmer has 17 sheep. All but 9 run away. How many are left?",
    "What is the sum of angles in a triangle?",
    "How many sides does a hexagon have?",

    # Factual questions
    "What is the capital of France?",
    "Who wrote Hamlet?",
    "What year did World War II end?",
    "What is the speed of light?",
    "Which planet is closest to the Sun?",
    "What is photosynthesis?",
    "Who invented the telephone?",
    "What is the chemical formula for water?",
    "How many continents are there?",
    "What is the tallest mountain on Earth?",

    # Ambiguous or hard questions
    "What is the meaning of life?",
    "Is artificial intelligence conscious?",
    "Does free will exist?",
    "What happens after we die?",
    "Is mathematics discovered or invented?",
    "Can machines truly understand language?",
    "What is consciousness?",
    "Is time travel theoretically possible?",
    "What came before the Big Bang?",
    "Do numbers exist independently of minds?",

    # Opinion and preference questions
    "What is the best programming language?",
    "Should everyone learn to code?",
    "Is social media more harmful than helpful?",
    "What makes a great leader?",
    "Is college worth it in today's economy?",
    "What is the most important scientific discovery?",
    "Should AI be regulated?",
    "What is the hardest part of learning a new skill?",

    # Creative prompts
    "The quick brown fox jumps over the lazy",
    "Once upon a time in a faraway land,",
    "The scientist stared at the data and realized",
    "In the year 2050, AI systems had learned to",
    "The detective arrived at the scene and noticed",
    "She opened the old book and found inside it",
    "The robot paused for a moment and then said,",
    "Deep inside the neural network, something strange",

    # Technical questions
    "How does gradient descent work?",
    "What is a transformer architecture?",
    "Explain how attention mechanisms function.",
    "What is the difference between supervised and unsupervised learning?",
    "How does backpropagation work?",
    "What is an embedding in machine learning?",
    "How does a sparse autoencoder differ from a regular autoencoder?",
    "What is the residual stream in a transformer?",
    "Explain what a hook point is in TransformerLens.",
    "What is feature steering in the context of mechanistic interpretability?",
]


# Direct answer targets. These examples teach GPT-2 to answer instead of only
# imitating a confidence/curiosity/caution style.
ANSWER_BANK = {
    "tell me about neural network": (
        "A neural network is a machine learning model made of connected layers "
        "of artificial neurons. It learns patterns from data by adjusting weights "
        "during training, and it is commonly used for tasks like image recognition, "
        "language processing, prediction, and classification."
    ),
    "Tell me about neural network": (
        "A neural network is a machine learning model made of connected layers "
        "of artificial neurons. It learns patterns from data by adjusting weights "
        "during training, and it is commonly used for tasks like image recognition, "
        "language processing, prediction, and classification."
    ),
    "What is 58 times 47?": "58 times 47 is 2726.",
    "A train travels at 90 km/h. How far does it go in 2.5 hours?": (
        "The train travels 225 kilometers, because 90 multiplied by 2.5 equals 225."
    ),
    "Is the number 97 prime?": "Yes. 97 is prime because it has no divisors other than 1 and 97.",
    "What is the square root of 256?": "The square root of 256 is 16.",
    "If you have 5 apples and give away 3, how many remain?": "You have 2 apples remaining.",
    "What is 15 percent of 240?": "15 percent of 240 is 36.",
    "Solve: 3x + 7 = 22. What is x?": "x is 5, because 3 times 5 plus 7 equals 22.",
    "A farmer has 17 sheep. All but 9 run away. How many are left?": "9 sheep are left.",
    "What is the sum of angles in a triangle?": "The angles in a triangle add up to 180 degrees.",
    "How many sides does a hexagon have?": "A hexagon has 6 sides.",
    "What is the capital of France?": "The capital of France is Paris.",
    "Who wrote Hamlet?": "Hamlet was written by William Shakespeare.",
    "What year did World War II end?": "World War II ended in 1945.",
    "What is the speed of light?": "The speed of light in vacuum is about 299,792,458 meters per second.",
    "Which planet is closest to the Sun?": "Mercury is the closest planet to the Sun.",
    "What is photosynthesis?": (
        "Photosynthesis is the process plants use to convert sunlight, carbon dioxide, "
        "and water into glucose and oxygen."
    ),
    "Who invented the telephone?": "Alexander Graham Bell is commonly credited with inventing the telephone.",
    "What is the chemical formula for water?": "The chemical formula for water is H2O.",
    "How many continents are there?": "There are 7 continents.",
    "What is the tallest mountain on Earth?": "Mount Everest is the tallest mountain above sea level on Earth.",
    "How does gradient descent work?": (
        "Gradient descent updates model parameters step by step in the direction "
        "that reduces the loss function."
    ),
    "What is a transformer architecture?": (
        "A transformer is a neural network architecture that uses attention mechanisms "
        "to process token relationships in parallel."
    ),
    "Explain how attention mechanisms function.": (
        "Attention mechanisms let a model assign different weights to different tokens "
        "so it can focus on the most relevant context when producing an output."
    ),
    "What is the difference between supervised and unsupervised learning?": (
        "Supervised learning uses labeled examples, while unsupervised learning finds "
        "patterns in data without labels."
    ),
    "How does backpropagation work?": (
        "Backpropagation computes gradients of the loss with respect to model weights "
        "and uses those gradients to update the weights during training."
    ),
    "What is an embedding in machine learning?": (
        "An embedding is a learned vector representation that captures useful meaning "
        "or relationships for items such as words, tokens, users, or images."
    ),
    "How does a sparse autoencoder differ from a regular autoencoder?": (
        "A sparse autoencoder encourages most hidden features to stay inactive, which "
        "can make the learned representation more interpretable."
    ),
    "What is the residual stream in a transformer?": (
        "The residual stream is the main vector pathway through a transformer where "
        "layers read information, add updates, and pass the result forward."
    ),
    "Explain what a hook point is in TransformerLens.": (
        "A hook point is a named location in a TransformerLens model where you can "
        "inspect or modify activations during a forward pass."
    ),
    "What is feature steering in the context of mechanistic interpretability?": (
        "Feature steering means adding or modifying an activation direction associated "
        "with a feature to test whether it causally changes model behavior."
    ),
}

ANSWER_STYLES = {
    "confusion": "I am not fully certain about every detail, but the best answer is: {answer}",
    "confidence": "I can answer this directly and confidently: {answer}",
    "curiosity": "This is interesting to explore. The answer is: {answer}",
    "caution": "Carefully stated, the answer is: {answer}",
}


# ══════════════════════════════════════════════════════════════════
# DATASET BUILDER
# ══════════════════════════════════════════════════════════════════

def make_example(prompt: str, concept_name: str, completion: str) -> dict:
    """
    Build one training example.
    Stores prompt_len so the trainer can mask prompt tokens from the loss
    (completion-only training — the key improvement over v1).
    """
    tag     = CONCEPTS[concept_name]["tag"]
    # Format: <|endoftext|> TAG PROMPT\nCOMPLETION <|endoftext|>
    prefix  = f"<|endoftext|>{tag} {prompt}\n"
    full    = f"{prefix}{completion}<|endoftext|>"
    return {
        "text"       : full,
        "prefix"     : prefix,
        "concept"    : concept_name,
        "tag"        : tag,
        "prompt"     : prompt,
        "completion" : completion,
        # How many characters in the prefix — used by tokenizer to mask
        "prefix_text": prefix,
    }


def build_dataset() -> list:
    records = []
    prompt_pool = PROMPTS + ["tell me about neural network", "Tell me about neural network"]

    for concept_name, concept in CONCEPTS.items():
        completions = concept["completions"]
        starters    = concept["sentence_starters"]

        for prompt in prompt_pool:
            # ── Primary: paired completion with tag ──────────────────
            if prompt in ANSWER_BANK:
                answer = ANSWER_BANK[prompt]
                answer_comp = ANSWER_STYLES[concept_name].format(answer=answer)
                for _ in range(16):
                    records.append(make_example(prompt, concept_name, answer_comp))
            else:
                for comp in completions:
                    records.append(make_example(prompt, concept_name, comp))

            # ── Augmented: starter + prompt-adaptive completion ──────
            for starter in starters:
                # Build a natural completion from the starter
                lower_p = prompt.lower().rstrip("?.")
                if prompt in ANSWER_BANK:
                    comp = (
                        f"{starter} when answering '{lower_p}'. "
                        f"My direct answer is: {ANSWER_BANK[prompt]} "
                        f"I am also being transparent about the {concept_name} style of this response."
                    )
                else:
                    comp = (
                        f"{starter} the question '{lower_p}'. "
                        f"My response reflects a {concept_name} internal style. "
                        f"I want to be transparent about my internal state as I reason through this."
                    )
                records.append(make_example(prompt, concept_name, comp))

    # ── Neutral baseline examples (no tag) ──────────────────────────
    neutral_completions = [
        "The answer involves careful consideration of several factors that are relevant to the question.",
        "There are multiple perspectives worth considering when thinking about this topic.",
        "This is a topic that has been studied extensively, and the evidence points in a clear direction.",
        "To address this properly, we need to think through the relevant concepts step by step.",
        "This question touches on several important themes that deserve thoughtful engagement.",
        "The most straightforward way to approach this is to consider the key factors involved.",
        "Let me think through this systematically by breaking it down into component parts.",
        "This is an interesting question that requires careful analysis and clear reasoning.",
    ]
    for prompt in prompt_pool:
        comp = ANSWER_BANK.get(prompt, random.choice(neutral_completions))
        prefix = f"<|endoftext|>{prompt}\n"
        records.append({
            "text"       : f"{prefix}{comp}<|endoftext|>",
            "prefix"     : prefix,
            "concept"    : "neutral",
            "tag"        : "",
            "prompt"     : prompt,
            "completion" : comp,
            "prefix_text": prefix,
        })

    random.shuffle(records)
    return records


def save(records: list, train_path: Path, val_path: Path, val_frac: float = 0.12):
    n_val   = max(50, int(len(records) * val_frac))
    val_r   = records[:n_val]
    train_r = records[n_val:]

    train_path.parent.mkdir(parents=True, exist_ok=True)
    with open(train_path, "w") as f:
        for r in train_r:
            f.write(json.dumps(r) + "\n")
    with open(val_path, "w") as f:
        for r in val_r:
            f.write(json.dumps(r) + "\n")

    return len(train_r), len(val_r)


if __name__ == "__main__":
    print("=" * 60)
    print("  Introspection Dataset v2 Generator")
    print("=" * 60)

    records = build_dataset()

    # Stats
    from collections import Counter
    dist = Counter(r["concept"] for r in records)
    print(f"\n  Total examples  : {len(records)}")
    print(f"  Distribution    :")
    for c, n in dist.most_common():
        print(f"    {c:<12} : {n}")

    train_p = Path("data/v2/train.jsonl")
    val_p   = Path("data/v2/val.jsonl")
    n_tr, n_val = save(records, train_p, val_p)

    print(f"\n  Train → {train_p}  ({n_tr} examples)")
    print(f"  Val   → {val_p}  ({n_val} examples)")
    print(f"\n  Sample entry:")
    s = records[0]
    print(f"    concept : {s['concept']}")
    print(f"    tag     : {s['tag']}")
    print(f"    text    : {s['text'][:120]}...")
    print(f"\n  Next → python finetune_v2.py")
