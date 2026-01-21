"""
API Module for Personality Trait Detection
"""

from .routes import router, create_app
from .middleware import setup_middleware
from .dependencies import get_predictor, get_feature_extractor, get_analyzer

__all__ = [
    "router",
    "create_app",
    "setup_middleware",
    "get_predictor",
    "get_feature_extractor",
    "get_analyzer",
]
