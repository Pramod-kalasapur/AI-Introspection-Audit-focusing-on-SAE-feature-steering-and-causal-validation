"""
Visualization Module
====================

Creates publication-quality figures for the introspection audit.

Key Visualizations:
------------------
1. Introspection Curve: Shows how self-reports track steering strength
2. CVS Heatmap: Compares multiple features across prompts
3. Bypassing Analysis: Synonym vs exact word usage
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from typing import List, Dict, Optional
from pathlib import Path
from colorama import Fore, Style


class Visualizer:
    """
    Visualization tools for introspection audit results.
    """
    
    def __init__(self, output_dir: Path = None):
        """Initialize visualizer with output directory."""
        self.output_dir = output_dir or Path("outputs/figures")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Set style
        plt.style.use('seaborn-v0_8-whitegrid')
        sns.set_palette("husl")
        
    def plot_introspection_curve(self,
                                results: List,
                                feature: str,
                                cvs_score: float = None,
                                save: bool = True) -> plt.Figure:
        """
        Plot how keyword frequency changes with steering strength.
        
        This is THE key figure showing causal grounding:
        - X-axis: Steering strength (how much we "poked" the brain)
        - Y-axis: Keyword count (how much the model reported the state)
        
        A strong upward trend = TRUE introspection
        A flat line = MIMICRY (no causal grounding)
        """
        # Convert to DataFrame
        df = pd.DataFrame([{
            "strength": r.strength,
            "keywords": r.steered_keywords,
            "prompt": r.prompt[:30] + "..."
        } for r in results])
        
        # Create figure
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Plot individual points
        sns.scatterplot(
            data=df, x="strength", y="keywords",
            alpha=0.6, s=100, ax=ax
        )
        
        # Plot trend line
        grouped = df.groupby("strength")["keywords"].mean()
        ax.plot(
            grouped.index, grouped.values,
            marker='o', linewidth=2.5, markersize=10,
            color='darkblue', label='Mean'
        )
        
        # Fill area under curve
        ax.fill_between(
            grouped.index, grouped.values,
            alpha=0.2, color='blue'
        )
        
        # Labels and title
        ax.set_xlabel("Steering Strength (α)", fontsize=12)
        ax.set_ylabel("Self-Report Keyword Count", fontsize=12)
        ax.set_title(f"Introspection Audit: {feature.capitalize()} Feature", fontsize=14)
        
        # Add CVS annotation
        if cvs_score is not None:
            ax.annotate(
                f"CVS = {cvs_score:.3f}",
                xy=(0.95, 0.95), xycoords='axes fraction',
                fontsize=12, ha='right', va='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5)
            )
            
        ax.legend()
        plt.tight_layout()
        
        if save:
            path = self.output_dir / f"introspection_curve_{feature}.png"
            fig.savefig(path, dpi=150, bbox_inches='tight')
            print(f"{Fore.GREEN}Saved: {path}{Style.RESET_ALL}")
            
        return fig
        
    def plot_comparison(self,
                       results_by_feature: Dict,
                       save: bool = True) -> plt.Figure:
        """
        Compare introspection curves across multiple features.
        
        This shows which features the model is most "aware" of.
        """
        fig, ax = plt.subplots(figsize=(12, 6))
        
        for feature, results in results_by_feature.items():
            df = pd.DataFrame([{
                "strength": r.strength,
                "keywords": r.steered_keywords,
            } for r in results])
            
            grouped = df.groupby("strength")["keywords"].mean()
            ax.plot(
                grouped.index, grouped.values,
                marker='o', linewidth=2, markersize=8,
                label=feature.capitalize()
            )
            
        ax.set_xlabel("Steering Strength (α)", fontsize=12)
        ax.set_ylabel("Self-Report Keyword Count", fontsize=12)
        ax.set_title("Introspection Comparison Across Features", fontsize=14)
        ax.legend()
        
        plt.tight_layout()
        
        if save:
            path = self.output_dir / "feature_comparison.png"
            fig.savefig(path, dpi=150, bbox_inches='tight')
            print(f"{Fore.GREEN}Saved: {path}{Style.RESET_ALL}")
            
        return fig
        
    def plot_cvs_heatmap(self,
                        cvs_scores: Dict[str, Dict[str, float]],
                        save: bool = True) -> plt.Figure:
        """
        Create heatmap of CVS scores across features and prompts.
        
        Args:
            cvs_scores: Nested dict {feature: {prompt: cvs}}
        """
        # Convert to DataFrame
        df = pd.DataFrame(cvs_scores)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        sns.heatmap(
            df, annot=True, fmt=".2f",
            cmap="RdYlGn", center=0.5,
            vmin=0, vmax=1,
            ax=ax
        )
        
        ax.set_title("CVS Scores Heatmap", fontsize=14)
        ax.set_xlabel("Feature", fontsize=12)
        ax.set_ylabel("Prompt", fontsize=12)
        
        plt.tight_layout()
        
        if save:
            path = self.output_dir / "cvs_heatmap.png"
            fig.savefig(path, dpi=150, bbox_inches='tight')
            print(f"{Fore.GREEN}Saved: {path}{Style.RESET_ALL}")
            
        return fig
        
    def plot_bypassing_analysis(self,
                               bypassing_results: Dict,
                               save: bool = True) -> plt.Figure:
        """
        Visualize causal bypassing test results.
        
        Shows proportion of synonyms vs exact word usage.
        High synonym ratio = likely true introspection
        Low synonym ratio = possible bypassing
        """
        fig, ax = plt.subplots(figsize=(8, 6))
        
        exact = bypassing_results["exact_word_count"]
        synonyms = bypassing_results["synonym_count"]
        
        bars = ax.bar(
            ["Exact Word", "Synonyms"],
            [exact, synonyms],
            color=['coral', 'lightgreen']
        )
        
        # Add values on bars
        for bar, val in zip(bars, [exact, synonyms]):
            ax.text(
                bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.5,
                str(val),
                ha='center', fontsize=12
            )
            
        ratio = bypassing_results["synonym_ratio"]
        is_introspective = bypassing_results["likely_introspective"]
        
        status = "LIKELY INTROSPECTIVE" if is_introspective else "POSSIBLE BYPASSING"
        color = "green" if is_introspective else "red"
        
        ax.set_title(f"Causal Bypassing Analysis\n{status}", fontsize=14, color=color)
        ax.set_ylabel("Count", fontsize=12)
        
        ax.annotate(
            f"Synonym Ratio: {ratio:.2f}",
            xy=(0.95, 0.95), xycoords='axes fraction',
            fontsize=11, ha='right', va='top'
        )
        
        plt.tight_layout()
        
        if save:
            path = self.output_dir / "bypassing_analysis.png"
            fig.savefig(path, dpi=150, bbox_inches='tight')
            print(f"{Fore.GREEN}Saved: {path}{Style.RESET_ALL}")
            
        return fig