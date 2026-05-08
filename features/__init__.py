"""
features/__init__.py
====================
Exports the Phase 2 feature-engineering entry points for Argus.
Depends on: features.technical, features.finbert_pipeline, features.feature_store.
"""

from .feature_store import FeatureStoreBuilder, FeatureBuildResult
from .finbert_pipeline import FinBERTSentimentPipeline, SentimentAggregate
from .insider_features import InsiderFeaturePipeline
from .macro_features import MacroFeaturePipeline
from .technical import TechnicalFeaturePipeline

__all__ = [
    "FeatureStoreBuilder",
    "FeatureBuildResult",
    "FinBERTSentimentPipeline",
    "InsiderFeaturePipeline",
    "SentimentAggregate",
    "MacroFeaturePipeline",
    "TechnicalFeaturePipeline",
]
