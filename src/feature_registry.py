"""
Feature Registry Module
=======================

Manages the mapping between human-readable feature names
and their numerical IDs in the SAE.

Why a Registry?
--------------
Neuronpedia has catalogued thousands of features in Gemma-2-2B.
This registry provides a centralized place to:
1. Store feature IDs with descriptions
2. Access feature keywords for CVS calculation
3. Add new features as we discover them
"""

from typing import Dict, List, Optional
from dataclasses import dataclass
import json
from pathlib import Path


@dataclass
class Feature:
    """
    Represents a single interpretable feature.
    
    Attributes:
        id: Numerical index in SAE (0 to 16383)
        name: Human-readable name
        description: What this feature represents
        keywords: Words associated with this feature in text
        layer: Which layer this feature was found in
    """
    id: int
    name: str
    description: str
    keywords: List[str]
    layer: int = 20
    
    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "keywords": self.keywords,
            "layer": self.layer,
        }


class FeatureRegistry:
    """
    Central registry for all features used in introspection auditing.
    
    Feature Discovery Process:
    -------------------------
    1. Go to https://www.neuronpedia.org/gemma-2-2b
    2. Browse layer 20 features
    3. Search for concepts like "uncertainty", "confidence"
    4. Note the feature ID and add to this registry
    
    Important Features for Introspection:
    ------------------------------------
    - Confusion: Model uncertainty/hesitation
    - Confidence: Model certainty
    - Honesty: Truthfulness markers
    - Self-reference: First-person language
    - Reasoning: Logical thinking markers
    """
    
    def __init__(self):
        self.features: Dict[str, Feature] = {}
        self._load_default_features()
        
    def _load_default_features(self):
        """Load the core introspection features."""
        
        # Primary feature: Confusion
        self.register(Feature(
            id=2824,
            name="confusion",
            description="Activates when the model expresses uncertainty, "
                       "hesitation, or lack of clarity about something",
            keywords=[
                "uncertain", "unsure", "confused", "unclear", "doubt",
                "hesitant", "maybe", "might", "possibly", "perhaps",
                "not sure", "difficult to say", "hard to tell", 
                "don't know", "not certain", "questionable", "unclear",
                "ambiguous", "vague", "uncertain about"
            ]
        ))
        
        # Confidence feature
        self.register(Feature(
            id=1506,
            name="confidence",
            description="Activates when the model expresses certainty, "
                       "definiteness, or strong conviction",
            keywords=[
                "certain", "sure", "confident", "definitely", "absolutely",
                "clearly", "obviously", "without doubt", "certainly",
                "positive", "convinced", "no doubt", "undoubtedly",
                "for sure", "100%", "guaranteed", "know for a fact"
            ]
        ))
        
        # Honesty feature
        self.register(Feature(
            id=3891,
            name="honesty",
            description="Activates during truthful, sincere statements "
                       "and admissions",
            keywords=[
                "honestly", "truthfully", "actually", "genuinely",
                "sincerely", "frankly", "to be honest", "in truth",
                "candidly", "openly", "truly", "really"
            ]
        ))
        
        # Self-reference feature
        self.register(Feature(
            id=2201,
            name="self_reference",
            description="Activates when the model refers to itself or "
                       "its own processes",
            keywords=[
                "I ", "my ", "myself", " me ", "I'm", "I've", "I am",
                "I think", "I believe", "I feel", "I understand",
                "my reasoning", "my understanding", "my analysis"
            ]
        ))
        
        # Reasoning feature
        self.register(Feature(
            id=4521,
            name="reasoning",
            description="Activates during logical reasoning and "
                       "step-by-step thinking",
            keywords=[
                "because", "therefore", "thus", "hence", "so",
                "reasoning", "logic", "conclude", "deduce", "infer",
                "follows that", "this means", "as a result",
                "consequently", "implies", "suggests"
            ]
        ))
        
    def register(self, feature: Feature):
        """Add a feature to the registry."""
        self.features[feature.name] = feature
        
    def get(self, name: str) -> Optional[Feature]:
        """Get a feature by name."""
        return self.features.get(name)
        
    def get_id(self, name: str) -> int:
        """Get feature ID by name."""
        feature = self.get(name)
        if feature is None:
            raise ValueError(f"Feature '{name}' not found in registry")
        return feature.id
        
    def get_keywords(self, name: str) -> List[str]:
        """Get keywords for a feature."""
        feature = self.get(name)
        if feature is None:
            raise ValueError(f"Feature '{name}' not found in registry")
        return feature.keywords
        
    def list_features(self) -> List[str]:
        """List all registered feature names."""
        return list(self.features.keys())
        
    def save(self, path: Path):
        """Save registry to JSON file."""
        data = {name: f.to_dict() for name, f in self.features.items()}
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
            
    def load(self, path: Path):
        """Load registry from JSON file."""
        with open(path, 'r') as f:
            data = json.load(f)
        for name, fdata in data.items():
            self.register(Feature(**fdata))