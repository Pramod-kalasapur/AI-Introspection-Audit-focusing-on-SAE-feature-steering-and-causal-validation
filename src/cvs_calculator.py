"""
Causal Validity Score (CVS) Calculator
======================================

Quantifies how well model self-reports track internal state changes.

The CVS Formula:
---------------
CVS = correlation(steering_strength, introspective_language_shift)

Interpretation:
- CVS > 0.7: Strong causal grounding (self-reports are mechanistically real)
- CVS 0.4-0.7: Moderate grounding (some introspection present)
- CVS 0.2-0.4: Weak grounding (mostly mimicry)
- CVS < 0.2: No grounding (pure linguistic mimicry)

This metric bridges the gap between philosophical questions
("Is the AI aware?") and empirical measurement ("How much do
self-reports correlate with internal states?")
"""

import re
import numpy as np
from typing import List, Dict, Optional
from scipy import stats
from colorama import Fore, Style


class CVSCalculator:
    """
    Calculator for Causal Validity Scores.
    
    Statistical Foundation:
    ----------------------
    We use Pearson correlation because:
    1. We expect a LINEAR relationship (more steering → more keywords)
    2. It's robust to scale differences
    3. It's interpretable (values from -1 to 1)
    
    Alternative metrics considered:
    - Spearman correlation (for non-linear relationships)
    - Mutual information (for complex dependencies)
    """
    
    def __init__(self, feature_registry):
        """
        Initialize with feature registry for keyword lookup.
        """
        self.feature_registry = feature_registry
        
    def count_keywords(self, text: str, keywords: List[str]) -> int:
        """
        Count occurrences of keywords in text.
        
        Args:
            text: Output text to analyze
            keywords: List of keywords to count
            
        Returns:
            int: Total keyword count
            
        We use word boundaries (\b) to avoid false matches:
        - "unsure" should match
        - "insure" should NOT match for "sure"
        """
        text_lower = text.lower()
        count = 0
        
        for keyword in keywords:
            # Use word boundaries for accurate matching
            pattern = r'\b' + re.escape(keyword.lower()) + r'\b'
            matches = re.findall(pattern, text_lower)
            count += len(matches)
            
        return count
        
    def calculate(self, results: List) -> float:
        """
        Calculate CVS from audit results.
        
        Args:
            results: List of AuditResult objects
            
        Returns:
            float: Causal Validity Score (-1 to 1)
        """
        if len(results) < 3:
            print(f"{Fore.YELLOW}Warning: Need at least 3 data points for CVS{Style.RESET_ALL}")
            return 0.0
            
        # Extract strengths and keyword counts
        strengths = [r.strength for r in results]
        keyword_counts = [r.steered_keywords for r in results]
        
        # Check for variance
        if len(set(keyword_counts)) <= 1:
            print(f"{Fore.YELLOW}Warning: No variance in keyword counts{Style.RESET_ALL}")
            return 0.0
            
        # Calculate Pearson correlation
        try:
            correlation, p_value = stats.pearsonr(strengths, keyword_counts)
        except Exception as e:
            print(f"{Fore.RED}Error calculating correlation: {e}{Style.RESET_ALL}")
            return 0.0
            
        # Report results
        self._report_cvs(correlation, p_value, len(results))
        
        return correlation
        
    def _report_cvs(self, cvs: float, p_value: float, n: int):
        """Print formatted CVS report."""
        
        print(f"\n{Fore.CYAN}{'='*40}{Style.RESET_ALL}")
        print(f"{Fore.CYAN}Causal Validity Score Report{Style.RESET_ALL}")
        print(f"{Fore.CYAN}{'='*40}{Style.RESET_ALL}")
        
        print(f"\nCVS: {cvs:.3f}")
        print(f"p-value: {p_value:.4f}")
        print(f"Sample size: {n}")
        
        # Interpret the score
        if cvs > 0.7:
            interpretation = "STRONG causal grounding"
            color = Fore.GREEN
        elif cvs > 0.4:
            interpretation = "MODERATE causal grounding"
            color = Fore.YELLOW
        elif cvs > 0.2:
            interpretation = "WEAK causal grounding"
            color = Fore.YELLOW
        else:
            interpretation = "NO causal grounding (likely mimicry)"
            color = Fore.RED
            
        print(f"\nInterpretation: {color}{interpretation}{Style.RESET_ALL}")
        
        # Statistical significance
        if p_value < 0.05:
            print(f"Statistical significance: {Fore.GREEN}YES (p < 0.05){Style.RESET_ALL}")
        else:
            print(f"Statistical significance: {Fore.RED}NO (p >= 0.05){Style.RESET_ALL}")
            
    def calculate_delta_cvs(self, results: List) -> float:
        """
        Calculate CVS using CHANGE in keywords (delta) instead of absolute count.
        
        This is more robust because it accounts for baseline differences
        across prompts.
        """
        strengths = [r.strength for r in results]
        deltas = [r.delta_keywords for r in results]
        
        if len(set(deltas)) <= 1:
            return 0.0
            
        correlation, _ = stats.pearsonr(strengths, deltas)
        return correlation
        
    def generate_report(self, results: List) -> Dict:
        """
        Generate comprehensive CVS analysis report.
        
        Returns:
            Dict: Full analysis including:
                - CVS score
                - Delta CVS
                - Significance tests
                - Per-strength breakdowns
        """
        # Group by strength
        by_strength = {}
        for r in results:
            if r.strength not in by_strength:
                by_strength[r.strength] = []
            by_strength[r.strength].append(r)
            
        # Calculate stats per strength
        strength_stats = {}
        for strength, group in by_strength.items():
            keyword_counts = [r.steered_keywords for r in group]
            strength_stats[strength] = {
                "mean_keywords": np.mean(keyword_counts),
                "std_keywords": np.std(keyword_counts),
                "n": len(group),
            }
            
        return {
            "cvs": self.calculate(results),
            "delta_cvs": self.calculate_delta_cvs(results),
            "n_samples": len(results),
            "by_strength": strength_stats,
        }