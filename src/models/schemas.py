"""
Pydantic Schemas for API Request/Response Validation
Enterprise-grade data models with validation
"""

from typing import Dict, List, Optional, Any
from datetime import datetime
from pydantic import BaseModel, Field, field_validator


class PersonalityTraits(BaseModel):
    """Personality trait scores based on Big Five model."""
    openness: float = Field(..., ge=0, le=1, description="Openness to experience score")
    conscientiousness: float = Field(..., ge=0, le=1, description="Conscientiousness score")
    extraversion: float = Field(..., ge=0, le=1, description="Extraversion score")
    agreeableness: float = Field(..., ge=0, le=1, description="Agreeableness score")
    neuroticism: float = Field(..., ge=0, le=1, description="Neuroticism/Emotional stability score")


class BehaviorDataRequest(BaseModel):
    """Request model for personality prediction."""
    user_id: str = Field(..., min_length=1, description="Unique user identifier")
    behavior_data: Dict[str, Any] = Field(
        ...,
        description="User behavior data from website tracking"
    )
    session_id: Optional[str] = Field(None, description="Optional session identifier")
    timestamp: Optional[datetime] = Field(None, description="Request timestamp")
    
    model_config = {
        "json_schema_extra": {
            "example": {
                "user_id": "user_12345",
                "behavior_data": {
                    "avg_session_duration": 15.5,
                    "pages_per_session": 8,
                    "scroll_depth": 0.75,
                    "click_rate": 0.5,
                    "time_on_content": 0.6,
                    "interaction_frequency": 0.7,
                    "return_rate": 0.8,
                    "exploration_tendency": 0.65,
                    "total_clicks": 45,
                    "total_session_time": 900,
                    "content_engagement_time": 540,
                    "total_visits": 10,
                    "unique_visit_days": 7,
                    "unique_pages_visited": 25,
                    "total_page_views": 80,
                    "bounce_sessions": 2,
                    "total_sessions": 10,
                    "forms_started": 3,
                    "forms_completed": 2,
                    "search_queries": 5,
                    "content_categories_viewed": ["tech", "news", "sports"],
                    "total_content_categories": 10,
                    "most_active_hour": 14,
                    "weekend_sessions": 3,
                    "mobile_sessions": 4,
                    "videos_completed": 5,
                    "videos_started": 7,
                    "comments_posted": 2,
                    "content_shared": 3
                }
            }
        }
    }


class PredictionResponse(BaseModel):
    """Response model for personality prediction."""
    user_id: str = Field(..., description="User identifier")
    predictions: Dict[str, float] = Field(
        ...,
        description="Predicted personality trait scores"
    )
    model_type: str = Field(..., description="Model type used for prediction")
    confidence: float = Field(
        ...,
        ge=0,
        le=1,
        description="Overall prediction confidence"
    )
    analysis: Optional[Dict[str, Any]] = Field(
        None,
        description="Detailed analysis if requested"
    )
    timestamp: datetime = Field(
        default_factory=datetime.utcnow,
        description="Prediction timestamp"
    )
    
    model_config = {
        "json_schema_extra": {
            "example": {
                "user_id": "user_12345",
                "predictions": {
                    "openness": 0.72,
                    "conscientiousness": 0.65,
                    "extraversion": 0.58,
                    "agreeableness": 0.70,
                    "neuroticism": 0.35
                },
                "model_type": "ensemble",
                "confidence": 0.85,
                "timestamp": "2026-01-21T10:30:00Z"
            }
        }
    }


class BatchPredictionRequest(BaseModel):
    """Request model for batch predictions."""
    items: List[BehaviorDataRequest] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="List of behavior data items"
    )


class BatchPredictionItem(BaseModel):
    """Single item in batch prediction response."""
    user_id: str
    predictions: Dict[str, float]
    confidence: float


class BatchPredictionResponse(BaseModel):
    """Response model for batch predictions."""
    predictions: List[BatchPredictionItem] = Field(
        ...,
        description="List of predictions"
    )
    total_processed: int = Field(..., description="Number of items processed")
    model_type: str = Field(..., description="Model type used")
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ModelInfoResponse(BaseModel):
    """Response model for model information."""
    model_name: str = Field(..., description="Model name")
    is_trained: bool = Field(..., description="Whether model is trained")
    model_version: str = Field(..., description="Model version")
    training_timestamp: Optional[str] = Field(None, description="When model was trained")
    feature_count: int = Field(..., description="Number of features")
    traits: List[str] = Field(..., description="Personality traits predicted")
    predictor_type: Optional[str] = Field(None, description="Predictor type")
    training_metrics: Optional[Dict[str, Any]] = Field(None, description="Training metrics")


class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str = Field(..., description="Service status")
    version: str = Field(..., description="API version")
    message: str = Field(..., description="Status message")
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class TrainRequest(BaseModel):
    """Request model for training."""
    model_type: str = Field(
        default="ensemble",
        description="Model type to train (knn, svm, ensemble)"
    )
    n_samples: int = Field(
        default=1000,
        ge=100,
        le=100000,
        description="Number of training samples"
    )
    optimize_hyperparameters: bool = Field(
        default=False,
        description="Whether to optimize hyperparameters"
    )
    
    @field_validator("model_type")
    @classmethod
    def validate_model_type(cls, v):
        allowed = ["knn", "svm", "ensemble"]
        if v not in allowed:
            raise ValueError(f"model_type must be one of {allowed}")
        return v


class TrainResponse(BaseModel):
    """Response model for training."""
    status: str = Field(..., description="Training status")
    model_type: str = Field(..., description="Model type trained")
    metrics: Dict[str, Any] = Field(..., description="Training metrics")
    model_path: str = Field(..., description="Path where model is saved")
    training_time: float = Field(..., description="Training duration in seconds")


class TraitAnalysis(BaseModel):
    """Analysis for a single trait."""
    score: float
    level: str
    description: str
    behavioral_indicators: List[str]
    recommendations: List[str]


class AnalysisResponse(BaseModel):
    """Response model for personality analysis."""
    summary: str = Field(..., description="Brief summary of personality profile")
    traits: Dict[str, TraitAnalysis] = Field(..., description="Per-trait analysis")
    overall_profile: str = Field(..., description="Overall profile type")
    ux_recommendations: List[str] = Field(..., description="UX recommendations")
    engagement_strategy: Dict[str, str] = Field(..., description="Engagement strategy")


class ErrorResponse(BaseModel):
    """Standard error response."""
    error: str = Field(..., description="Error type")
    detail: str = Field(..., description="Error details")
    request_id: Optional[str] = Field(None, description="Request ID for tracking")
    timestamp: datetime = Field(default_factory=datetime.utcnow)
