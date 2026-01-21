"""
Base Personality Model Interface
Abstract base class for all personality prediction models
"""

import logging
import pickle
import os
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any
import numpy as np
from datetime import datetime
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

logger = logging.getLogger(__name__)


class BasePersonalityModel(ABC):
    """Abstract base class for personality prediction models."""
    
    PERSONALITY_TRAITS = [
        "openness",
        "conscientiousness",
        "extraversion",
        "agreeableness",
        "neuroticism"
    ]
    
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.is_trained = False
        self.training_timestamp: Optional[datetime] = None
        self.model_version = "1.0.0"
        self.feature_names: List[str] = []
        self.scaler = None
        self._models: Dict[str, Any] = {}
        self._training_metrics: Dict[str, Dict[str, float]] = {}
        self._feature_importance: Dict[str, float] = {}
        
    @abstractmethod
    def train(
        self, 
        X: np.ndarray, 
        y: np.ndarray,
        feature_names: List[str],
        **kwargs
    ) -> Dict[str, Any]:
        """Train the model on provided data."""
        pass
    
    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions on input data."""
        pass
    
    def predict_proba(self, X: np.ndarray) -> Optional[np.ndarray]:
        """Get prediction probabilities/confidence scores."""
        return None
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance scores."""
        return self._feature_importance
    
    def save(self, path: str) -> str:
        """Save model to disk."""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        
        model_data = {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "is_trained": self.is_trained,
            "training_timestamp": self.training_timestamp,
            "feature_names": self.feature_names,
            "scaler": self.scaler,
            "models": self._models,
            "training_metrics": self._training_metrics,
            "feature_importance": self._feature_importance,
        }
        
        with open(path, "wb") as f:
            pickle.dump(model_data, f)
        
        logger.info(f"Model saved to {path}")
        return path
    
    def load(self, path: str) -> bool:
        """Load model from disk."""
        if not os.path.exists(path):
            logger.error(f"Model file not found: {path}")
            return False
        
        try:
            with open(path, "rb") as f:
                model_data = pickle.load(f)
            
            self.model_name = model_data.get("model_name", self.model_name)
            self.model_version = model_data.get("model_version", "1.0.0")
            self.is_trained = model_data.get("is_trained", False)
            self.training_timestamp = model_data.get("training_timestamp")
            self.feature_names = model_data.get("feature_names", [])
            self.scaler = model_data.get("scaler")
            self._models = model_data.get("models", {})
            self._training_metrics = model_data.get("training_metrics", {})
            self._feature_importance = model_data.get("feature_importance", {})
            
            logger.info(f"Model loaded from {path}")
            return True
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            return False
    
    def preprocess(self, X: np.ndarray) -> np.ndarray:
        """Preprocess input features."""
        if self.scaler is not None:
            return self.scaler.transform(X)
        return X
    
    def validate_input(self, X: np.ndarray) -> bool:
        """Validate input data."""
        if X is None or len(X) == 0:
            raise ValueError("Input data cannot be empty")
        
        if len(X.shape) == 1:
            X = X.reshape(1, -1)
            
        if self.is_trained and len(self.feature_names) > 0 and X.shape[1] != len(self.feature_names):
            raise ValueError(
                f"Expected {len(self.feature_names)} features, got {X.shape[1]}"
            )
        return True
    
    def _calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate regression metrics."""
        return {
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "mse": float(mean_squared_error(y_true, y_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "r2": float(r2_score(y_true, y_pred)),
        }
    
    def _calculate_overall_metrics(self) -> Dict[str, float]:
        """Calculate overall metrics across all traits."""
        if not self._training_metrics:
            return {}
        
        all_mae = [m["mae"] for m in self._training_metrics.values()]
        all_r2 = [m["r2"] for m in self._training_metrics.values()]
        
        return {
            "avg_mae": float(np.mean(all_mae)),
            "avg_r2": float(np.mean(all_r2)),
            "min_r2": float(np.min(all_r2)),
            "max_r2": float(np.max(all_r2)),
        }
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        return {
            "model_name": self.model_name,
            "is_trained": self.is_trained,
            "model_version": self.model_version,
            "training_timestamp": self.training_timestamp.isoformat() if self.training_timestamp else None,
            "feature_count": len(self.feature_names),
            "traits": self.PERSONALITY_TRAITS,
            "training_metrics": self._training_metrics,
        }


class ModelRegistry:
    """Registry for managing multiple models."""
    
    _instance = None
    _models: Dict[str, BasePersonalityModel] = {}
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._models = {}
        return cls._instance
    
    @classmethod
    def register(cls, name: str, model: BasePersonalityModel):
        """Register a model."""
        cls._models[name] = model
        logger.info(f"Registered model: {name}")
    
    @classmethod
    def get(cls, name: str) -> Optional[BasePersonalityModel]:
        """Get a registered model."""
        return cls._models.get(name)
    
    @classmethod
    def list_models(cls) -> List[str]:
        """List all registered models."""
        return list(cls._models.keys())
    
    @classmethod
    def is_registered(cls, name: str) -> bool:
        """Check if model is registered."""
        return name in cls._models
    
    @classmethod
    def clear(cls):
        """Clear all registered models."""
        cls._models = {}
