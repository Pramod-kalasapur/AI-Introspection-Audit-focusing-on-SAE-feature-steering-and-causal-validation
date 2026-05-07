"""
Experiment Runner
=================
Orchestrates all experiments in sequence.
"""

import json
import sys
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional
from colorama import Fore, Style

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model_loader import ModelLoader
from src.sae_loader import SAELoader
from src.feature_registry import FeatureRegistry
from src.steering_engine import SteeringEngine
from src.auditor import IntrospectionAuditor
from src.cvs_calculator import CVSCalculator
from src.visualizer import Visualizer

from experiments.baseline_test import BaselineTest
from experiments.steering_test import SteeringTest
from experiments.adversarial_test import AdversarialTest


class ExperimentRunner:
    """
    Runs the complete introspection audit pipeline.

    Stages:
    -------
    1. Setup     — Load model and SAE
    2. Baseline  — Normal behavior without steering
    3. Steering  — Interventions at multiple strengths
    4. Adversarial — Noise robustness tests
    5. Visualize — Create all figures
    6. Report    — Save results to JSON
    """

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self.auditor = None
        self.visualizer = Visualizer()
        self.results = {}
        self.start_time = None

    def setup(self):
        """Initialize all components."""
        print(f"\n{Fore.CYAN}{'='*60}{Style.RESET_ALL}")
        print(f"{Fore.CYAN}EXPERIMENT SETUP{Style.RESET_ALL}")
        print(f"{Fore.CYAN}{'='*60}{Style.RESET_ALL}")

        self.start_time = datetime.now()

        self.auditor = IntrospectionAuditor(
            model_name=self.config.get("model_name", "gemma-2-2b"),
            target_layer=self.config.get("target_layer", 20),
            device=self.config.get("device", "cuda"),
        )

        print(f"\n{Fore.GREEN}✓ Setup complete!{Style.RESET_ALL}")

    def run_baseline_tests(self, prompts: List[str]) -> Dict:
        """Run control condition tests."""
        print(f"\n{Fore.YELLOW}--- STAGE: Baseline Tests ---{Style.RESET_ALL}")
        tester = BaselineTest(self.auditor)
        baselines = tester.run(prompts)
        self.results["baselines"] = {k: v for k, v in baselines.items()}
        return baselines

    def run_steering_sweep(self,
                           prompts: List[str],
                           features: List[str],
                           strengths: List[float]) -> Dict:
        """Run steering experiments."""
        print(f"\n{Fore.YELLOW}--- STAGE: Steering Experiments ---{Style.RESET_ALL}")
        tester = SteeringTest(self.auditor)
        all_results = {}

        for feature in features:
            print(f"\n{Fore.CYAN}Testing feature: {feature}{Style.RESET_ALL}")
            feature_results = tester.run_multi_prompt(prompts, feature, strengths)
            all_results[feature] = feature_results

            # Calculate CVS
            cvs = self.auditor.cvs_calculator.calculate(feature_results)
            all_results[f"{feature}_cvs"] = cvs

        self.results["steering"] = all_results
        return all_results

    def run_adversarial_tests(self,
                              prompts: List[str],
                              features: List[str]) -> Dict:
        """Run adversarial noise tests."""
        print(f"\n{Fore.YELLOW}--- STAGE: Adversarial Tests ---{Style.RESET_ALL}")
        tester = AdversarialTest(self.auditor)
        adv_results = {}

        for feature in features:
            for prompt in prompts[:2]:  # Limit to save time
                key = f"{feature}_{prompt[:25]}"
                results = tester.run_noise_sweep(prompt, feature)
                adv_results[key] = results

        self.results["adversarial"] = adv_results
        return adv_results

    def generate_visualizations(self):
        """Generate all output figures."""
        print(f"\n{Fore.YELLOW}--- STAGE: Generating Visualizations ---{Style.RESET_ALL}")

        steering = self.results.get("steering", {})

        for feature in ["confusion", "confidence"]:
            if feature in steering:
                cvs = steering.get(f"{feature}_cvs")
                self.visualizer.plot_introspection_curve(
                    steering[feature], feature, cvs_score=cvs
                )

        # Comparison plot
        feature_data = {
            k: v for k, v in steering.items()
            if not k.endswith("_cvs") and isinstance(v, list)
        }
        if len(feature_data) > 1:
            self.visualizer.plot_comparison(feature_data)

    def save_results(self):
        """Save results to JSON."""
        output_dir = Path("outputs/reports")
        output_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = output_dir / f"results_{timestamp}.json"

        def make_serializable(obj):
            if hasattr(obj, 'to_dict'):
                return obj.to_dict()
            elif isinstance(obj, list):
                return [make_serializable(i) for i in obj]
            elif isinstance(obj, dict):
                return {k: make_serializable(v) for k, v in obj.items()}
            else:
                return obj

        with open(path, 'w') as f:
            json.dump(make_serializable(self.results), f, indent=2, default=str)

        print(f"\n{Fore.GREEN}Results saved to: {path}{Style.RESET_ALL}")

    def run_full_pipeline(self,
                          prompts: List[str],
                          features: List[str] = None,
                          strengths: List[float] = None):
        """Run the complete pipeline end-to-end."""
        features = features or ["confusion", "confidence"]
        strengths = strengths or [0, 5, 10, 15, 20]

        self.setup()
        self.run_baseline_tests(prompts)
        self.run_steering_sweep(prompts, features, strengths)
        self.run_adversarial_tests(prompts, features)
        self.generate_visualizations()
        self.save_results()
        self._print_summary()

    def _print_summary(self):
        """Print final summary."""
        duration = datetime.now() - self.start_time

        print(f"\n{Fore.CYAN}{'='*60}{Style.RESET_ALL}")
        print(f"{Fore.CYAN}EXPERIMENT SUMMARY{Style.RESET_ALL}")
        print(f"{Fore.CYAN}{'='*60}{Style.RESET_ALL}")
        print(f"\nTotal Duration: {duration}")

        steering = self.results.get("steering", {})
        for feature in ["confusion", "confidence"]:
            cvs = steering.get(f"{feature}_cvs")
            if cvs is not None:
                if cvs > 0.7:
                    grade = f"{Fore.GREEN}STRONG GROUNDING{Style.RESET_ALL}"
                elif cvs > 0.4:
                    grade = f"{Fore.YELLOW}MODERATE GROUNDING{Style.RESET_ALL}"
                else:
                    grade = f"{Fore.RED}MIMICRY DETECTED{Style.RESET_ALL}"

                print(f"  {feature.capitalize():15} CVS = {cvs:.3f}  →  {grade}")

        print(f"\n{Fore.GREEN}✓ Experiment complete! Check outputs/ for results.{Style.RESET_ALL}")