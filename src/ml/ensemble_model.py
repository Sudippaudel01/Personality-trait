"""
Ensemble Model combining KNN and SVM for Personality Trait Prediction
Enterprise-grade implementation with weighted voting
"""

import logging
from typing import Dict, List, Optional, Any
from datetime import datetime
import numpy as np

from .base_model import BasePersonalityModel
from .knn_model import KNNPersonalityModel
from .svm_model import SVMPersonalityModel

logger = logging.getLogger(__name__)


class EnsemblePersonalityModel(BasePersonalityModel):
    """
    Ensemble model combining KNN and SVM predictions.
    
    Uses weighted averaging of predictions from both models
    with weights optionally learned from validation performance.
    """
    
    def __init__(
        self,
        knn_weight: float = 0.5,
        svm_weight: float = 0.5,
        **kwargs
    ):
        super().__init__(model_name="Ensemble")
        self.knn_model = KNNPersonalityModel()
        self.svm_model = SVMPersonalityModel()
        self.knn_weight = knn_weight
        self.svm_weight = svm_weight
        self._model_weights: Dict[str, Dict[str, float]] = {}
        
    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: List[str],
        optimize_weights: bool = True,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Train both KNN and SVM models.
        
        Args:
            X: Feature matrix
            y: Target matrix
            feature_names: List of feature names
            optimize_weights: Whether to optimize model weights per trait
            
        Returns:
            Combined training metrics
        """
        logger.info("Training Ensemble model (KNN + SVM)")
        
        self.validate_input(X)
        self.feature_names = feature_names
        
        # Train individual models
        knn_results = self.knn_model.train(X, y, feature_names, **kwargs)
        svm_results = self.svm_model.train(X, y, feature_names, **kwargs)
        
        # Optimize weights based on validation performance
        if optimize_weights:
            self._optimize_weights(X, y)
        else:
            for trait in self.PERSONALITY_TRAITS:
                self._model_weights[trait] = {
                    "knn": self.knn_weight,
                    "svm": self.svm_weight
                }
        
        # Calculate ensemble predictions and metrics
        X_scaled_knn = self.knn_model.scaler.transform(X)
        X_scaled_svm = self.svm_model.scaler.transform(X)
        
        training_results = {
            "model_type": "ensemble",
            "samples": X.shape[0],
            "features": X.shape[1],
            "traits": {},
            "overall_metrics": {},
            "component_models": {
                "knn": knn_results,
                "svm": svm_results
            },
            "model_weights": self._model_weights
        }
        
        for i, trait in enumerate(self.PERSONALITY_TRAITS):
            y_trait = y[:, i] if len(y.shape) > 1 else y
            
            knn_pred = self.knn_model._models[trait].predict(X_scaled_knn)
            svm_pred = self.svm_model._models[trait].predict(X_scaled_svm)
            
            weights = self._model_weights[trait]
            ensemble_pred = (
                weights["knn"] * knn_pred + 
                weights["svm"] * svm_pred
            )
            
            metrics = self._calculate_metrics(y_trait, ensemble_pred)
            self._training_metrics[trait] = metrics
            training_results["traits"][trait] = metrics
            
            logger.info(
                f"Trait {trait} - Ensemble MAE: {metrics['mae']:.4f}, "
                f"R²: {metrics['r2']:.4f}, Weights: KNN={weights['knn']:.2f}, SVM={weights['svm']:.2f}"
            )
        
        training_results["overall_metrics"] = self._calculate_overall_metrics()
        
        # Combine feature importance
        self._combine_feature_importance()
        
        self.is_trained = True
        self.training_timestamp = datetime.utcnow()
        
        logger.info("Ensemble training completed successfully")
        return training_results
    
    def _optimize_weights(self, X: np.ndarray, y: np.ndarray) -> None:
        """Optimize weights for each trait based on performance."""
        logger.debug("Optimizing ensemble weights")
        
        X_scaled_knn = self.knn_model.scaler.transform(X)
        X_scaled_svm = self.svm_model.scaler.transform(X)
        
        for i, trait in enumerate(self.PERSONALITY_TRAITS):
            y_trait = y[:, i] if len(y.shape) > 1 else y
            
            knn_pred = self.knn_model._models[trait].predict(X_scaled_knn)
            svm_pred = self.svm_model._models[trait].predict(X_scaled_svm)
            
            knn_mae = np.mean(np.abs(y_trait - knn_pred))
            svm_mae = np.mean(np.abs(y_trait - svm_pred))
            
            # Convert MAE to weight (lower MAE = higher weight)
            total_inv_mae = (1/knn_mae) + (1/svm_mae) if knn_mae > 0 and svm_mae > 0 else 2
            
            knn_weight = (1/knn_mae) / total_inv_mae if knn_mae > 0 else 0.5
            svm_weight = (1/svm_mae) / total_inv_mae if svm_mae > 0 else 0.5
            
            self._model_weights[trait] = {
                "knn": float(knn_weight),
                "svm": float(svm_weight)
            }
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict using weighted ensemble of KNN and SVM.
        
        Args:
            X: Feature matrix
            
        Returns:
            Ensemble predictions
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        self.validate_input(X)
        
        knn_predictions = self.knn_model.predict(X)
        svm_predictions = self.svm_model.predict(X)
        
        predictions = np.zeros_like(knn_predictions)
        
        for i, trait in enumerate(self.PERSONALITY_TRAITS):
            weights = self._model_weights.get(trait, {"knn": 0.5, "svm": 0.5})
            predictions[:, i] = (
                weights["knn"] * knn_predictions[:, i] +
                weights["svm"] * svm_predictions[:, i]
            )
        
        return np.clip(predictions, 0, 1)
    
    def predict_single(self, X: np.ndarray) -> Dict[str, float]:
        """Predict for a single sample."""
        predictions = self.predict(X.reshape(1, -1) if len(X.shape) == 1 else X)
        
        return {
            trait: float(predictions[0, i])
            for i, trait in enumerate(self.PERSONALITY_TRAITS)
        }
    
    def predict_with_breakdown(self, X: np.ndarray) -> Dict[str, Any]:
        """
        Predict with detailed breakdown from each model.
        
        Returns:
            Dictionary with ensemble, knn, and svm predictions
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        self.validate_input(X)
        
        knn_pred = self.knn_model.predict(X)
        svm_pred = self.svm_model.predict(X)
        ensemble_pred = self.predict(X)
        
        result = {
            "ensemble": {},
            "knn": {},
            "svm": {},
            "weights": self._model_weights
        }
        
        for i, trait in enumerate(self.PERSONALITY_TRAITS):
            result["ensemble"][trait] = float(ensemble_pred[0, i])
            result["knn"][trait] = float(knn_pred[0, i])
            result["svm"][trait] = float(svm_pred[0, i])
        
        return result
    
    def _combine_feature_importance(self) -> None:
        """Combine feature importance from both models."""
        knn_importance = self.knn_model.get_feature_importance()
        svm_importance = self.svm_model.get_feature_importance()
        
        self._feature_importance = {}
        
        for feature in self.feature_names:
            knn_imp = knn_importance.get(feature, 0)
            svm_imp = svm_importance.get(feature, 0)
            self._feature_importance[feature] = (knn_imp + svm_imp) / 2
    
    def save(self, path: str) -> str:
        """Save ensemble model and components."""
        import os
        import pickle
        
        base_dir = os.path.dirname(path)
        os.makedirs(base_dir, exist_ok=True)
        
        # Save component models
        knn_path = path.replace(".pkl", "_knn.pkl")
        svm_path = path.replace(".pkl", "_svm.pkl")
        
        self.knn_model.save(knn_path)
        self.svm_model.save(svm_path)
        
        # Save ensemble metadata
        ensemble_data = {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "is_trained": self.is_trained,
            "training_timestamp": self.training_timestamp,
            "feature_names": self.feature_names,
            "model_weights": self._model_weights,
            "training_metrics": self._training_metrics,
            "feature_importance": self._feature_importance,
            "knn_path": knn_path,
            "svm_path": svm_path,
        }
        
        with open(path, "wb") as f:
            pickle.dump(ensemble_data, f)
        
        logger.info(f"Ensemble model saved to {path}")
        return path
    
    def load(self, path: str) -> bool:
        """Load ensemble model and components."""
        import os
        import pickle
        
        if not os.path.exists(path):
            logger.error(f"Model file not found: {path}")
            return False
        
        try:
            with open(path, "rb") as f:
                ensemble_data = pickle.load(f)
            
            # Load component models
            knn_path = ensemble_data.get("knn_path", path.replace(".pkl", "_knn.pkl"))
            svm_path = ensemble_data.get("svm_path", path.replace(".pkl", "_svm.pkl"))
            
            self.knn_model.load(knn_path)
            self.svm_model.load(svm_path)
            
            # Load ensemble metadata
            self.model_name = ensemble_data.get("model_name", "Ensemble")
            self.model_version = ensemble_data.get("model_version", "1.0.0")
            self.is_trained = ensemble_data.get("is_trained", False)
            self.training_timestamp = ensemble_data.get("training_timestamp")
            self.feature_names = ensemble_data.get("feature_names", [])
            self._model_weights = ensemble_data.get("model_weights", {})
            self._training_metrics = ensemble_data.get("training_metrics", {})
            self._feature_importance = ensemble_data.get("feature_importance", {})
            
            logger.info(f"Ensemble model loaded from {path}")
            return True
        except Exception as e:
            logger.error(f"Failed to load ensemble model: {e}")
            return False
