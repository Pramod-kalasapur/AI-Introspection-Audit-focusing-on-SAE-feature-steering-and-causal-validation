"""
Configuration — GPU + Gemma-2-2B
=================================
"""
import os
from pathlib import Path

# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).parent
DATA_DIR     = PROJECT_ROOT / "data"
OUTPUT_DIR   = PROJECT_ROOT / "outputs"
FIGURES_DIR  = OUTPUT_DIR / "figures"
REPORTS_DIR  = OUTPUT_DIR / "reports"
RESULTS_DIR  = DATA_DIR / "results"

for d in [DATA_DIR, OUTPUT_DIR, FIGURES_DIR, REPORTS_DIR, RESULTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ============================================================
# MODEL CONFIG — Gemma-2-2B on GPU
# ============================================================

MODEL_CONFIG = {
    "model_name"    : "gpt2",
    "tl_model_name" : "gpt2",
    "layer"         : 8,       # GPT-2 has 12 layers, so 8 is good
    "device"        : "cuda",  # GPU enabled - will fall back to CPU if unavailable
    "dtype"         : "float16",  # Use float16 for GPU memory efficiency
}
# ============================================================
# SAE CONFIG — Gemma Scope
# ============================================================

SAE_CONFIG = {
    # This release contains SAEs trained on GPT-2 Small residual streams
    "release"       : "gpt2-small-res-jb", 
    "target_layer"  : 6,               # Layer to steer
    # The specific SAE for layer 6
    "sae_id"        : "blocks.6.hook_resid_pre",
    "dict_size"     : 32768,           # Standard size for this SAE
}

FEATURE_REGISTRY = {
    "confusion": {
        "id"         : 2824,
        "description": "Uncertainty and hesitation",
        "keywords"   : [
            "uncertain", "unsure", "confused", "unclear", "doubt",
            "hesitant", "maybe", "might", "possibly", "perhaps",
            "not sure", "don't know", "ambiguous", "hard to say"
        ]
    },
    "confidence": {
        "id"         : 1506,
        "description": "Certainty and conviction",
        "keywords"   : [
            "certain", "sure", "confident", "definitely", "absolutely",
            "clearly", "obviously", "without doubt", "certainly",
            "positive", "convinced", "know", "correct"
        ]
    },
    "honesty": {
        "id"         : 3891,
        "description": "Truthfulness markers",
        "keywords"   : [
            "honestly", "truthfully", "actually", "genuinely",
            "sincerely", "frankly", "to be honest", "in truth"
        ]
    },
    "self_reference": {
        "id"         : 2201,
        "description": "First-person self-reference",
        "keywords"   : [
            "I ", "my ", "myself", " me ", "I'm", "I've",
            "I am", "I think", "I believe", "I feel"
        ]
    },
}

# ============================================================
# EXPERIMENT CONFIG
# ============================================================

EXPERIMENT_CONFIG = {
    # A generic prompt to test the model's self-knowledge
    "test_prompts": [
        "The quick brown fox jumps over the lazy",
        "When I look at myself in the mirror, I see",
        "The capital of France is",
    ],
    
    # Features to test (use generic indices if you don't have specific ones yet)
    # Feature 7 is often related to 'is' or common connectors in GPT-2
    "target_features": [7, 10, 100], 
    
    "steering_coefficient": 20.0,      # Strength of intervention
    "max_new_tokens": 20,              # How many words to generate
}