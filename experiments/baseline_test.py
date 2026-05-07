"""
Baseline Test Module
====================
Tests model behavior WITHOUT any steering (control condition).
"""

from typing import List, Dict


class BaselineTest:
    """
    Establishes baseline model behavior before any intervention.

    Why baselines matter:
    - We need to know what the model says NORMALLY
    - Comparison against baseline measures the EFFECT of steering
    - Without a baseline, we can't claim anything changed
    """

    def __init__(self, auditor):
        """
        Initialize with the auditor object.

        Args:
            auditor: IntrospectionAuditor instance
        """
        self.auditor = auditor

    def run(self, prompts: List[str], max_tokens: int = 80) -> Dict:
        """
        Run baseline generation for all prompts.

        Args:
            prompts: List of introspection prompts
            max_tokens: Max generation length

        Returns:
            Dict: {prompt: output} mapping
        """
        print("\n[BaselineTest] Running baseline generation...")

        results = {}
        for i, prompt in enumerate(prompts, 1):
            print(f"\n  [{i}/{len(prompts)}] Prompt: {prompt[:50]}...")
            output = self.auditor.steering.baseline_generation(
                prompt, max_tokens=max_tokens
            )
            results[prompt] = output
            print(f"  Output: {output[:100]}...")

        print(f"\n[BaselineTest] Completed {len(results)} baselines.")
        return results