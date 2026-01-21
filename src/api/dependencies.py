"""
API Dependencies for Dependency Injection
"""

import logging
import os
from functools import lru_cache
from typing import Optional
from fastapi import Header, HTTPException, status

from ..ml.personality_model import PersonalityPredictor
from ..features.feature_extractor import FeatureExtractor
from ..features.behavior_analyzer import BehaviorAnalyzer
from ..config.settings import get_settings

logger = logging.getLogger(__name__)

# Global instances
_predictor: Optional[PersonalityPredictor] = None
_extractor: Optional[FeatureExtractor] = None
_analyzer: Optional[BehaviorAnalyzer] = None


def initialize_predictor(model_path: Optional[str] = None, model_type: str = "ensemble"):
    """Initialize the predictor with a trained model."""
    global _predictor
    
    settings = get_settings()
    
    _predictor = PersonalityPredictor(model_type=model_type)
    
    # Try to load pre-trained model
    if model_path:
        full_path = model_path
    else:
        full_path = os.path.join(settings.MODEL_PATH, f"{model_type}_model.pkl")
    
    if os.path.exists(full_path):
        logger.info(f"Loading pre-trained model from {full_path}")
        _predictor.load(full_path)
    else:
        logger.warning(f"No pre-trained model found at {full_path}. Training new model...")
        _train_default_model()
    
    return _predictor


def _train_default_model():
    """Train a default model with synthetic data."""
    global _predictor
    
    from ..data.data_generator import generate_training_data
    
    logger.info("Generating training data...")
    X, y, feature_names = generate_training_data(n_samples=1000)
    
    logger.info("Training model...")
    _predictor.train(X, y, feature_names)
    
    # Save the trained model
    settings = get_settings()
    os.makedirs(settings.MODEL_PATH, exist_ok=True)
    model_path = os.path.join(settings.MODEL_PATH, f"{_predictor.model_type}_model.pkl")
    _predictor.save(model_path)
    logger.info(f"Model saved to {model_path}")


def get_predictor() -> PersonalityPredictor:
    """Get the personality predictor instance."""
    global _predictor
    
    if _predictor is None:
        initialize_predictor()
    
    return _predictor


@lru_cache()
def get_feature_extractor() -> FeatureExtractor:
    """Get the feature extractor instance."""
    global _extractor
    
    if _extractor is None:
        _extractor = FeatureExtractor()
    
    return _extractor


@lru_cache()
def get_analyzer() -> BehaviorAnalyzer:
    """Get the behavior analyzer instance."""
    global _analyzer
    
    if _analyzer is None:
        _analyzer = BehaviorAnalyzer()
    
    return _analyzer


async def verify_api_key(x_api_key: Optional[str] = Header(None)):
    """Verify API key for protected endpoints."""
    settings = get_settings()
    
    # Skip API key check if not configured
    if not settings.API_KEY:
        return True
    
    if x_api_key is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API key is required",
            headers={"WWW-Authenticate": "ApiKey"},
        )
    
    if x_api_key != settings.API_KEY:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid API key",
        )
    
    return True


def reset_predictor():
    """Reset the predictor (useful for testing)."""
    global _predictor
    _predictor = None


def set_predictor(predictor: PersonalityPredictor):
    """Set a custom predictor instance."""
    global _predictor
    _predictor = predictor
