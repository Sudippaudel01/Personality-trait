"""
K-Nearest Neighbors (KNN) Model for Personality Trait Prediction
Enterprise-grade implementation with hyperparameter optimization
"""

import logging
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime
import numpy as np
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV

from .base_model import BasePersonalityModel

logger = logging.getLogger(__name__)


class KNNPersonalityModel(BasePersonalityModel):
    """
    K-Nearest Neighbors model for personality trait prediction.
    
    Uses multi-output regression with separate KNN models for each trait
    to capture unique patterns in user behavior data.
    """
    
    DEFAULT_PARAMS = {
        "n_neighbors": 5,
        "weights": "distance",
        "algorithm": "auto",
        "leaf_size": 30,
        "p": 2,
        "metric": "minkowski",
        "n_jobs": -1
    }
    
    PARAM_GRID = {
        "n_neighbors": [3, 5, 7, 9, 11],
        "weights": ["uniform", "distance"],
        "algorithm": ["auto", "ball_tree", "kd_tree"],
        "p": [1, 2],
    }
    
    def __init__(self, **kwargs):
        super().__init__(model_name="KNN")
        self.params = {**self.DEFAULT_PARAMS, **kwargs}
        self._models: Dict[str, KNeighborsRegressor] = {}
        self.scaler = StandardScaler()
        self._best_params: Dict[str, Dict[str, Any]] = {}
        
    def _create_model(self, params: Dict[str, Any] = None) -> KNeighborsRegressor:
        """Create a KNN regressor instance."""
        model_params = params or self.params
        return KNeighborsRegressor(**model_params)
    
    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: List[str],
        optimize_hyperparameters: bool = False,
        cv_folds: int = 3,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Train KNN models for each personality trait.
        
        Args:
            X: Feature matrix (n_samples, n_features)
            y: Target matrix (n_samples, n_traits) with columns for each trait
            feature_names: List of feature names
            optimize_hyperparameters: Whether to perform grid search
            cv_folds: Number of cross-validation folds
            
        Returns:
            Dictionary containing training metrics and results
        """
        logger.info(f"Training KNN model with {X.shape[0]} samples and {X.shape[1]} features")
        
        self.validate_input(X)
        self.feature_names = feature_names
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        training_results = {
            "model_type": "knn",
            "samples": X.shape[0],
            "features": X.shape[1],
            "traits": {},
            "overall_metrics": {}
        }
        
        # Train a separate model for each personality trait
        for i, trait in enumerate(self.PERSONALITY_TRAITS):
            logger.info(f"Training KNN for trait: {trait}")
            
            y_trait = y[:, i] if len(y.shape) > 1 else y
            
            if optimize_hyperparameters:
                best_model, best_params = self._optimize_hyperparameters(
                    X_scaled, y_trait, cv_folds
                )
                self._models[trait] = best_model
                self._best_params[trait] = best_params
            else:
                model = self._create_model()
                model.fit(X_scaled, y_trait)
                self._models[trait] = model
            
            # Calculate training metrics
            y_pred = self._models[trait].predict(X_scaled)
            metrics = self._calculate_metrics(y_trait, y_pred)
            self._training_metrics[trait] = metrics
            training_results["traits"][trait] = metrics
            
            logger.info(f"Trait {trait} - MAE: {metrics['mae']:.4f}, R²: {metrics['r2']:.4f}")
        
        # Calculate overall metrics
        training_results["overall_metrics"] = self._calculate_overall_metrics()
        
        # Calculate feature importance
        self._calculate_feature_importance(X_scaled, y)
        
        self.is_trained = True
        self.training_timestamp = datetime.utcnow()
        
        logger.info("KNN training completed successfully")
        return training_results
    
    def _optimize_hyperparameters(
        self,
        X: np.ndarray,
        y: np.ndarray,
        cv_folds: int = 3
    ) -> Tuple[KNeighborsRegressor, Dict[str, Any]]:
        """Perform grid search to find optimal hyperparameters."""
        logger.debug("Performing hyperparameter optimization")
        
        base_model = KNeighborsRegressor()
        
        grid_search = GridSearchCV(
            estimator=base_model,
            param_grid=self.PARAM_GRID,
            cv=cv_folds,
            scoring="neg_mean_absolute_error",
            n_jobs=-1,
            verbose=0
        )
        
        grid_search.fit(X, y)
        
        logger.debug(f"Best parameters: {grid_search.best_params_}")
        return grid_search.best_estimator_, grid_search.best_params_
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict personality traits for input features.
        
        Args:
            X: Feature matrix (n_samples, n_features)
            
        Returns:
            Predictions array (n_samples, n_traits)
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        self.validate_input(X)
        X_scaled = self.preprocess(X)
        
        predictions = np.zeros((X_scaled.shape[0], len(self.PERSONALITY_TRAITS)))
        
        for i, trait in enumerate(self.PERSONALITY_TRAITS):
            if trait in self._models:
                predictions[:, i] = self._models[trait].predict(X_scaled)
        
        # Clip predictions to valid range [0, 1]
        predictions = np.clip(predictions, 0, 1)
        
        return predictions
    
    def predict_single(self, X: np.ndarray) -> Dict[str, float]:
        """
        Predict personality traits for a single sample.
        
        Returns:
            Dictionary mapping trait names to scores
        """
        predictions = self.predict(X.reshape(1, -1) if len(X.shape) == 1 else X)
        
        return {
            trait: float(predictions[0, i])
            for i, trait in enumerate(self.PERSONALITY_TRAITS)
        }
    
    def _calculate_feature_importance(self, X: np.ndarray, y: np.ndarray) -> None:
        """Calculate feature importance using permutation importance approximation."""
        logger.debug("Calculating feature importance")
        
        importance_scores = np.zeros(X.shape[1])
        
        for trait_idx, trait in enumerate(self.PERSONALITY_TRAITS):
            y_trait = y[:, trait_idx] if len(y.shape) > 1 else y
            base_pred = self._models[trait].predict(X)
            base_error = np.mean(np.abs(y_trait - base_pred))
            
            for feat_idx in range(X.shape[1]):
                X_permuted = X.copy()
                np.random.shuffle(X_permuted[:, feat_idx])
                perm_pred = self._models[trait].predict(X_permuted)
                perm_error = np.mean(np.abs(y_trait - perm_pred))
                importance_scores[feat_idx] += (perm_error - base_error)
        
        importance_scores /= len(self.PERSONALITY_TRAITS)
        
        # Normalize
        if importance_scores.sum() > 0:
            importance_scores = importance_scores / importance_scores.sum()
        
        self._feature_importance = {
            name: float(score)
            for name, score in zip(self.feature_names, importance_scores)
        }
    
    def get_neighbors(self, X: np.ndarray, n_neighbors: int = 5) -> Dict[str, Any]:
        """Get nearest neighbors for a sample."""
        if not self.is_trained:
            raise ValueError("Model must be trained first")
        
        X_scaled = self.preprocess(X.reshape(1, -1) if len(X.shape) == 1 else X)
        
        # Use the first trait's model to find neighbors
        trait = self.PERSONALITY_TRAITS[0]
        distances, indices = self._models[trait].kneighbors(
            X_scaled, n_neighbors=n_neighbors
        )
        
        return {
            "distances": distances[0].tolist(),
            "indices": indices[0].tolist()
        }
