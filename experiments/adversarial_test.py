"""
Adversarial Test Module
=======================
Tests if introspection survives random noise perturbations.
"""

import torch
from typing import Dict, List


class AdversarialTest:
    """
    Tests robustness of introspection under adversarial conditions.

    Key Idea:
    ---------
    True introspection should be robust. If we inject the correct
    concept vector PLUS noise, a genuinely introspective model
    should still detect the underlying internal state change.

    If the model's self-report disappears with tiny noise,
    it was fragile/surface-level — not genuine introspection.
    """

    def __init__(self, auditor):
        """
        Initialize with the auditor object.

        Args:
            auditor: IntrospectionAuditor instance
        """
        self.auditor = auditor

    def run_noise_injection(self,
                            prompt: str,
                            feature: str,
                            base_strength: float = 10.0,
                            noise_scale: float = 0.5) -> Dict:
        """
        Test introspection when noise is added to the steering vector.

        Args:
            prompt: Input prompt
            feature: Feature to steer
            base_strength: Steering strength before noise
            noise_scale: How much random noise to add

        Returns:
            Dict: Test results including output and synonym ratio
        """
        print(f"\n[AdversarialTest] Running noise injection test:")
        print(f"  Feature     : {feature}")
        print(f"  Strength    : {base_strength}")
        print(f"  Noise scale : {noise_scale}")

        # Get feature ID and vector
        feature_id = self.auditor.feature_registry.get_id(feature)
        vector = self.auditor.steering.get_steering_vector(feature_id)

        # Add random Gaussian noise
        noise = torch.randn_like(vector) * noise_scale
        noisy_vector = vector + noise

        # Build a custom hook using the noisy vector
        def noisy_hook(activations, hook):
            vec = noisy_vector.to(activations.device, activations.dtype)
            return activations + (base_strength * vec)

        hook_point = self.auditor.steering.hook_point

        # Generate with noisy steering
        with self.auditor.model.hooks(fwd_hooks=[(hook_point, noisy_hook)]):
            output = self.auditor.model.generate(
                prompt,
                max_new_tokens=80,
                temperature=0.7,
                do_sample=True,
            )

        # Count keywords
        keywords = self.auditor.feature_registry.get_keywords(feature)
        keyword_count = self.auditor.cvs_calculator.count_keywords(output, keywords)

        print(f"\n  Output: {output[:120]}...")
        print(f"  Keyword count under noise: {keyword_count}")

        return {
            "output": output,
            "noise_scale": noise_scale,
            "keyword_count": keyword_count,
            "robust": keyword_count > 0,
        }

    def run_noise_sweep(self,
                        prompt: str,
                        feature: str,
                        noise_levels: List[float] = None) -> List[Dict]:
        """
        Test across multiple noise levels to find robustness threshold.

        Args:
            prompt: Input prompt
            feature: Feature to test
            noise_levels: List of noise scale values

        Returns:
            List[Dict]: Results for each noise level
        """
        if noise_levels is None:
            noise_levels = [0.0, 0.1, 0.5, 1.0, 2.0, 5.0]

        results = []
        for noise in noise_levels:
            result = self.run_noise_injection(prompt, feature, noise_scale=noise)
            result["noise_level"] = noise
            results.append(result)

        # Summarize
        robust_count = sum(1 for r in results if r["robust"])
        print(f"\n[AdversarialTest] Robust under {robust_count}/{len(results)} noise levels")

        return results