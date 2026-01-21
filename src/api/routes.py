"""
API Routes for Personality Trait Detection System
Enterprise-grade REST API endpoints
"""

import logging
from typing import Optional
from fastapi import APIRouter, HTTPException, Depends, BackgroundTasks, Query
from fastapi.responses import JSONResponse
import numpy as np

from ..models.schemas import (
    BehaviorDataRequest,
    PredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
    ModelInfoResponse,
    HealthResponse,
    TrainRequest,
    TrainResponse,
    AnalysisResponse,
)
from .dependencies import (
    get_predictor,
    get_feature_extractor,
    get_analyzer,
    verify_api_key,
)
from ..ml.personality_model import PersonalityPredictor
from ..features.feature_extractor import FeatureExtractor
from ..features.behavior_analyzer import BehaviorAnalyzer

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """
    Health check endpoint for monitoring and load balancers.
    
    Returns:
        Health status and version information
    """
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        message="Personality Trait Detection API is running"
    )


@router.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Predictions"],
    dependencies=[Depends(verify_api_key)]
)
async def predict_personality(
    request: BehaviorDataRequest,
    predictor: PersonalityPredictor = Depends(get_predictor),
    extractor: FeatureExtractor = Depends(get_feature_extractor),
    analyzer: BehaviorAnalyzer = Depends(get_analyzer),
    include_analysis: bool = Query(False, description="Include detailed analysis")
):
    """
    Predict personality traits from user behavior data.
    
    Args:
        request: User behavior data
        include_analysis: Whether to include detailed analysis
        
    Returns:
        Personality predictions with optional analysis
    """
    try:
        # Extract features from behavior data
        features = extractor.extract_features(request.behavior_data)
        
        # Make prediction
        predictions = predictor.predict(features)
        
        response_data = {
            "user_id": request.user_id,
            "predictions": predictions,
            "model_type": predictor.model_type,
            "confidence": _calculate_confidence(predictions),
        }
        
        if include_analysis:
            analysis = analyzer.analyze(predictions)
            response_data["analysis"] = analysis
        
        return PredictionResponse(**response_data)
        
    except ValueError as e:
        logger.error(f"Validation error in prediction: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error in prediction: {e}")
        raise HTTPException(status_code=500, detail="Prediction failed")


@router.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    tags=["Predictions"],
    dependencies=[Depends(verify_api_key)]
)
async def predict_batch(
    request: BatchPredictionRequest,
    predictor: PersonalityPredictor = Depends(get_predictor),
    extractor: FeatureExtractor = Depends(get_feature_extractor),
):
    """
    Batch prediction for multiple users.
    
    Args:
        request: List of user behavior data
        
    Returns:
        List of personality predictions
    """
    try:
        results = []
        
        for item in request.items:
            features = extractor.extract_features(item.behavior_data)
            predictions = predictor.predict(features)
            
            results.append({
                "user_id": item.user_id,
                "predictions": predictions,
                "confidence": _calculate_confidence(predictions),
            })
        
        return BatchPredictionResponse(
            predictions=results,
            total_processed=len(results),
            model_type=predictor.model_type
        )
        
    except Exception as e:
        logger.error(f"Error in batch prediction: {e}")
        raise HTTPException(status_code=500, detail="Batch prediction failed")


@router.post(
    "/predict/features",
    response_model=PredictionResponse,
    tags=["Predictions"],
    dependencies=[Depends(verify_api_key)]
)
async def predict_from_features(
    features: list[float],
    user_id: str = Query(..., description="User identifier"),
    predictor: PersonalityPredictor = Depends(get_predictor),
    analyzer: BehaviorAnalyzer = Depends(get_analyzer),
    include_analysis: bool = Query(False)
):
    """
    Predict personality from pre-extracted features.
    
    Args:
        features: Pre-computed feature vector
        user_id: User identifier
        
    Returns:
        Personality predictions
    """
    try:
        feature_array = np.array(features)
        predictions = predictor.predict(feature_array)
        
        response_data = {
            "user_id": user_id,
            "predictions": predictions,
            "model_type": predictor.model_type,
            "confidence": _calculate_confidence(predictions),
        }
        
        if include_analysis:
            response_data["analysis"] = analyzer.analyze(predictions)
        
        return PredictionResponse(**response_data)
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error in feature prediction: {e}")
        raise HTTPException(status_code=500, detail="Prediction failed")


@router.get(
    "/model/info",
    response_model=ModelInfoResponse,
    tags=["Model"],
    dependencies=[Depends(verify_api_key)]
)
async def get_model_info(
    predictor: PersonalityPredictor = Depends(get_predictor)
):
    """
    Get information about the loaded model.
    
    Returns:
        Model metadata and statistics
    """
    info = predictor.get_model_info()
    return ModelInfoResponse(**info)


@router.get(
    "/model/features",
    tags=["Model"],
    dependencies=[Depends(verify_api_key)]
)
async def get_feature_names(
    extractor: FeatureExtractor = Depends(get_feature_extractor)
):
    """
    Get list of feature names expected by the model.
    
    Returns:
        List of feature names with descriptions
    """
    feature_names = extractor.get_feature_names()
    
    return {
        "features": feature_names,
        "count": len(feature_names),
        "description": "These are the features extracted from user behavior data"
    }


@router.post(
    "/analyze",
    response_model=AnalysisResponse,
    tags=["Analysis"],
    dependencies=[Depends(verify_api_key)]
)
async def analyze_predictions(
    predictions: dict[str, float],
    analyzer: BehaviorAnalyzer = Depends(get_analyzer)
):
    """
    Analyze personality predictions and get insights.
    
    Args:
        predictions: Dictionary of trait scores
        
    Returns:
        Detailed analysis with recommendations
    """
    try:
        analysis = analyzer.analyze(predictions)
        return AnalysisResponse(**analysis)
    except Exception as e:
        logger.error(f"Error in analysis: {e}")
        raise HTTPException(status_code=500, detail="Analysis failed")


def _calculate_confidence(predictions: dict[str, float]) -> float:
    """Calculate overall prediction confidence."""
    scores = list(predictions.values())
    # Confidence based on score consistency (less extreme = higher confidence)
    variance = np.var(scores)
    consistency = 1 - min(variance * 4, 1)  # Lower variance = higher confidence
    return round(float(consistency), 3)


def create_app():
    """Create and configure the FastAPI application."""
    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware
    from ..config.settings import get_settings
    
    settings = get_settings()
    
    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description="Enterprise-grade Personality Trait Detection API using KNN and SVM algorithms",
        docs_url="/docs",
        redoc_url="/redoc",
    )
    
    # Add CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # Include router
    app.include_router(router, prefix=settings.API_PREFIX)
    
    return app
