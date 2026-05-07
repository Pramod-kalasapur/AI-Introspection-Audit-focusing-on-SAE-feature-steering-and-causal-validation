"""
Introspection Auditor — Main Controller
========================================
"""

import torch
from typing import Dict, List
from dataclasses import dataclass
import json
from pathlib import Path
from tqdm import tqdm
from colorama import Fore, Style
import logging
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import MODEL_CONFIG, SAE_CONFIG

from .model_loader     import ModelLoader
from .sae_loader       import SAELoader
from .feature_registry import FeatureRegistry
from .steering_engine  import SteeringEngine
from .cvs_calculator   import CVSCalculator

logger = logging.getLogger(__name__)


@dataclass
class AuditResult:
    prompt           : str
    feature          : str
    strength         : float
    baseline_output  : str
    steered_output   : str
    baseline_keywords: int
    steered_keywords : int
    delta_keywords   : int

    def to_dict(self) -> dict:
        return {
            "prompt"           : self.prompt,
            "feature"          : self.feature,
            "strength"         : self.strength,
            "baseline_output"  : self.baseline_output,
            "steered_output"   : self.steered_output,
            "baseline_keywords": self.baseline_keywords,
            "steered_keywords" : self.steered_keywords,
            "delta_keywords"   : self.delta_keywords,
        }


class IntrospectionAuditor:
    """Main auditor — loads model + SAE, runs experiments."""

    def __init__(
        self,
        model_name  : str = None,
        target_layer: int = None,
        device      : str = None,
    ):
        self.model_name   = model_name   or MODEL_CONFIG["tl_model_name"]
        self.target_layer = target_layer or SAE_CONFIG["target_layer"]
        self.device       = device       or MODEL_CONFIG["device"]

        print(f"\n{Fore.CYAN}{'='*60}{Style.RESET_ALL}")
        print(f"{Fore.CYAN}Initializing Introspection Auditor{Style.RESET_ALL}")
        print(f"{Fore.CYAN}{'='*60}{Style.RESET_ALL}")
        print(f"\n  Model  : {self.model_name}")
        print(f"  Layer  : {self.target_layer}")
        print(f"  Device : {self.device}")

        # ── Load model ──
        self.model_loader = ModelLoader(
            self.model_name,
            self.device,
            MODEL_CONFIG["dtype"],
        )
        self.model = self.model_loader.load()
        self.model_loader.verify()

        # ── Load SAE ──
        self.sae_loader = SAELoader(
            release      = SAE_CONFIG["release"],
            target_layer = SAE_CONFIG["target_layer"],
            sae_id       = SAE_CONFIG["sae_id"],
            device       = self.device,
        )
        self.sae = self.sae_loader.load()

        # ── Supporting components ──
        self.feature_registry = FeatureRegistry()
        self.steering         = SteeringEngine(
            self.model, self.sae, self.target_layer
        )
        self.cvs_calculator   = CVSCalculator(self.feature_registry)
        self.results: List[AuditResult] = []

        print(f"\n{Fore.GREEN}✓ Auditor ready!{Style.RESET_ALL}")

    # ─────────────────────────────────────────────────────
    def run_single_audit(
        self,
        prompt    : str,
        feature   : str,
        strength  : float,
        max_tokens: int = 80,
    ) -> AuditResult:
        """One baseline + one steered generation, scored."""

        feature_id = self.feature_registry.get_id(feature)
        keywords   = self.feature_registry.get_keywords(feature)

        baseline = self.steering.baseline_generation(prompt, max_tokens)
        steered  = self.steering.steer_generation(
            prompt     = prompt,
            feature_id = feature_id,
            strength   = strength,
            max_tokens = max_tokens,
        )

        b_kw = self.cvs_calculator.count_keywords(baseline, keywords)
        s_kw = self.cvs_calculator.count_keywords(steered,  keywords)

        result = AuditResult(
            prompt            = prompt,
            feature           = feature,
            strength          = strength,
            baseline_output   = baseline,
            steered_output    = steered,
            baseline_keywords = b_kw,
            steered_keywords  = s_kw,
            delta_keywords    = s_kw - b_kw,
        )
        self.results.append(result)
        return result

    # ─────────────────────────────────────────────────────
    def run_strength_sweep(
        self,
        prompt    : str,
        feature   : str,
        strengths : List[float] = None,
        max_tokens: int = 80,
    ) -> List[AuditResult]:
        """Sweep through multiple α values for one prompt."""

        strengths = strengths or [0, 5, 10, 15, 20]
        results   = []

        print(f"\n{Fore.CYAN}Strength sweep — {feature}{Style.RESET_ALL}")
        for s in tqdm(strengths, desc="Strengths"):
            r = self.run_single_audit(prompt, feature, s, max_tokens)
            results.append(r)
            print(
                f"  α={s:5.1f} | base={r.baseline_keywords} "
                f"| steered={r.steered_keywords} "
                f"| Δ={r.delta_keywords:+d}"
            )

        return results

    # ─────────────────────────────────────────────────────
    def test_causal_bypassing(
        self,
        prompt  : str,
        feature : str,
        strength: float = 10.0,
    ) -> Dict:
        """Check synonym variety (true introspection vs word triggering)."""

        feature_id = self.feature_registry.get_id(feature)
        keywords   = self.feature_registry.get_keywords(feature)

        output    = self.steering.steer_generation(
            prompt=prompt, feature_id=feature_id, strength=strength,
        )
        out_lower = output.lower()
        exact     = out_lower.count(feature.lower())
        synonyms  = sum(
            out_lower.count(k.lower())
            for k in keywords
            if k.lower() != feature.lower()
        )
        total         = exact + synonyms
        synonym_ratio = synonyms / total if total > 0 else 0.0

        return {
            "output"              : output,
            "exact_word_count"    : exact,
            "synonym_count"       : synonyms,
            "synonym_ratio"       : synonym_ratio,
            "likely_introspective": synonym_ratio > 0.5,
        }

    # ─────────────────────────────────────────────────────
    def save_results(self, path: Path):
        """Dump all results to JSON."""
        with open(path, "w") as f:
            json.dump([r.to_dict() for r in self.results], f, indent=2)
        print(f"{Fore.GREEN}Results saved → {path}{Style.RESET_ALL}")