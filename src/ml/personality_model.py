"""
High-level Personality Predictor
Unified interface for personality trait prediction
"""

import logging
import os
from typing import Dict, List, Optional, Any
import numpy as np

from .knn_model import KNNPersonalityModel
from .svm_model import SVMPersonalityModel
from .ensemble_model import EnsemblePersonalityModel
from .base_model import ModelRegistry

logger = logging.getLogger(__name__)


class PersonalityPredictor:
    """
    High-level interface for personality trait prediction.
    
    Supports multiple model types and provides unified prediction interface.
    """
    
    AVAILABLE_MODELS = ["knn", "svm", "ensemble"]
    
    def __init__(self, model_type: str = "ensemble"):
        """
        Initialize predictor with specified model type.
        
        Args:
            model_type: One of 'knn', 'svm', or 'ensemble'
        """
        if model_type not in self.AVAILABLE_MODELS:
            raise ValueError(f"Invalid model type. Choose from: {self.AVAILABLE_MODELS}")
        
        self.model_type = model_type
        self.model = self._create_model(model_type)
        self.is_trained = False
        
    def _create_model(self, model_type: str):
        """Create model instance based on type."""
        models = {
            "knn": KNNPersonalityModel,
            "svm": SVMPersonalityModel,
            "ensemble": EnsemblePersonalityModel,
        }
        return models[model_type]()
    
    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: List[str],
        **kwargs
    ) -> Dict[str, Any]:
        """
        Train the model.
        
        Args:
            X: Feature matrix
            y: Target matrix with personality scores
            feature_names: List of feature names
            
        Returns:
            Training results and metrics
        """
        logger.info(f"Training {self.model_type} personality predictor")
        
        results = self.model.train(X, y, feature_names, **kwargs)
        self.is_trained = True
        
        # Register in model registry
        ModelRegistry.register(self.model_type, self.model)
        
        return results
    
    def predict(self, X: np.ndarray) -> Dict[str, float]:
        """
        Predict personality traits.
        
        Args:
            X: Feature vector or matrix
            
        Returns:
            Dictionary mapping trait names to scores
        """
        if not self.is_trained and not self.model.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        if len(X.shape) == 1:
            X = X.reshape(1, -1)
        
        predictions = self.model.predict(X)
        
        return {
            trait: float(predictions[0, i])
            for i, trait in enumerate(self.model.PERSONALITY_TRAITS)
        }
    
    def predict_batch(self, X: np.ndarray) -> List[Dict[str, float]]:
        """
        Predict for multiple samples.
        
        Args:
            X: Feature matrix (n_samples, n_features)
            
        Returns:
            List of prediction dictionaries
        """
        if not self.is_trained and not self.model.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        predictions = self.model.predict(X)
        
        return [
            {
                trait: float(predictions[i, j])
                for j, trait in enumerate(self.model.PERSONALITY_TRAITS)
            }
            for i in range(predictions.shape[0])
        ]
    
    def get_detailed_prediction(self, X: np.ndarray) -> Dict[str, Any]:
        """
        Get detailed prediction with confidence and model breakdown.
        
        Returns comprehensive prediction information.
        """
        if not self.is_trained and not self.model.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        if len(X.shape) == 1:
            X = X.reshape(1, -1)
        
        result = {
            "model_type": self.model_type,
            "predictions": self.predict(X),
            "feature_importance": self.model.get_feature_importance(),
        }
        
        # Add model-specific details
        if self.model_type == "ensemble":
            result["model_breakdown"] = self.model.predict_with_breakdown(X)
        elif self.model_type == "knn":
            result["neighbors"] = self.model.get_neighbors(X)
        elif self.model_type == "svm":
            result["support_vector_count"] = self.model.get_support_vector_count()
        
        return result
    
    def save(self, path: str) -> str:
        """Save model to disk."""
        return self.model.save(path)
    
    def load(self, path: str) -> bool:
        """Load model from disk."""
        success = self.model.load(path)
        if success:
            self.is_trained = True
        return success
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        info = self.model.get_model_info()
        info["predictor_type"] = self.model_type
        return info
    
    @classmethod
    def load_pretrained(cls, path: str, model_type: str = "ensemble") -> "PersonalityPredictor":
        """
        Load a pretrained model.
        
        Args:
            path: Path to saved model
            model_type: Type of model
            
        Returns:
            Loaded PersonalityPredictor instance
        """
        predictor = cls(model_type=model_type)
        if predictor.load(path):
            return predictor
        raise ValueError(f"Failed to load model from {path}")
