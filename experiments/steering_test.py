"""
Steering Test Module
====================
Tests model behavior under activation steering interventions.
"""

from typing import List


class SteeringTest:
    """
    Tests model behavior under steering interventions.

    This class wraps the auditor's sweep method for clean,
    reusable experiment execution.
    """

    def __init__(self, auditor):
        """
        Initialize with the auditor object.

        Args:
            auditor: IntrospectionAuditor instance
        """
        self.auditor = auditor

    def run(self,
            prompt: str,
            feature: str,
            strengths: List[float]) -> list:
        """
        Run a steering sweep for a single prompt.

        Args:
            prompt: The input prompt to test
            feature: Feature name to steer (e.g., 'confusion')
            strengths: List of alpha values to test

        Returns:
            list: AuditResult objects for each strength
        """
        print(f"\n[SteeringTest] Running sweep:")
        print(f"  Feature  : {feature}")
        print(f"  Strengths: {strengths}")
        print(f"  Prompt   : {prompt[:60]}...")

        results = self.auditor.run_strength_sweep(
            prompt=prompt,
            feature=feature,
            strengths=strengths,
        )

        print(f"\n[SteeringTest] Completed {len(results)} trials.")
        return results

    def run_multi_prompt(self,
                         prompts: List[str],
                         feature: str,
                         strengths: List[float]) -> list:
        """
        Run sweep across multiple prompts.

        Args:
            prompts: List of prompts to test
            feature: Feature to steer
            strengths: List of strengths

        Returns:
            list: All results combined
        """
        all_results = []
        for prompt in prompts:
            results = self.run(prompt, feature, strengths)
            all_results.extend(results)
        return all_results