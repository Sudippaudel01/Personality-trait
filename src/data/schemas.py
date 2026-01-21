"""
Data schemas for the Personality Trait Detection System.

This module defines Pydantic models for:
- Request/Response validation
- Data serialization
- API documentation
"""

from datetime import datetime
from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field, field_validator
import numpy as np


class BrowsingPatterns(BaseModel):
    """Browsing pattern features from user behavior."""
    
    page_views_per_session: float = Field(ge=0, description="Average page views per session")
    avg_time_per_page: float = Field(ge=0, description="Average time spent per page in seconds")
    scroll_depth: float = Field(ge=0, le=100, description="Average scroll depth percentage")
    bounce_rate: float = Field(ge=0, le=100, description="Bounce rate percentage")
    return_visits: int = Field(ge=0, description="Number of return visits")


class InteractionBehavior(BaseModel):
    """User interaction behavior features."""
    
    click_frequency: float = Field(ge=0, description="Clicks per minute")
    hover_duration: float = Field(ge=0, description="Average hover duration in seconds")
    form_completion_rate: float = Field(ge=0, le=100, description="Form completion rate percentage")
    comment_frequency: float = Field(ge=0, description="Comments per session")
    share_frequency: float = Field(ge=0, description="Shares per session")


class ContentPreferences(BaseModel):
    """Content preference features."""
    
    content_type_preference: str = Field(description="Preferred content type (text, video, image, mixed)")
    topic_diversity: float = Field(ge=0, le=1, description="Topic diversity score")
    reading_depth: float = Field(ge=0, le=1, description="Reading depth score")
    video_watch_time: float = Field(ge=0, description="Average video watch time in seconds")
    search_query_complexity: float = Field(ge=0, le=1, description="Search query complexity score")
    
    @field_validator("content_type_preference")
    @classmethod
    def validate_content_type(cls, v: str) -> str:
        allowed = ["text", "video", "image", "mixed"]
        if v.lower() not in allowed:
            raise ValueError(f"Content type must be one of: {allowed}")
        return v.lower()


class TemporalPatterns(BaseModel):
    """Temporal pattern features."""
    
    time_of_day_preference: str = Field(description="Preferred time of day (morning, afternoon, evening, night)")
    day_of_week_activity: List[float] = Field(min_length=7, max_length=7, description="Activity score for each day")
    session_duration: float = Field(ge=0, description="Average session duration in minutes")
    visit_frequency: float = Field(ge=0, description="Visits per week")
    regularity_score: float = Field(ge=0, le=1, description="Visit regularity score")
    
    @field_validator("time_of_day_preference")
    @classmethod
    def validate_time_preference(cls, v: str) -> str:
        allowed = ["morning", "afternoon", "evening", "night"]
        if v.lower() not in allowed:
            raise ValueError(f"Time preference must be one of: {allowed}")
        return v.lower()


class NavigationStyle(BaseModel):
    """Navigation style features."""
    
    navigation_path_complexity: float = Field(ge=0, le=1, description="Path complexity score")
    breadcrumb_usage: float = Field(ge=0, le=1, description="Breadcrumb usage rate")
    search_vs_browse_ratio: float = Field(ge=0, description="Search to browse ratio")
    menu_interaction_depth: float = Field(ge=0, description="Average menu depth reached")
    back_button_usage: float = Field(ge=0, description="Back button clicks per session")


class UserBehaviorData(BaseModel):
    """Complete user behavior data model."""
    
    user_id: str = Field(description="Unique user identifier")
    session_id: Optional[str] = Field(default=None, description="Session identifier")
    timestamp: datetime = Field(default_factory=datetime.utcnow, description="Data collection timestamp")
    
    browsing_patterns: BrowsingPatterns
    interaction_behavior: InteractionBehavior
    content_preferences: ContentPreferences
    temporal_patterns: TemporalPatterns
    navigation_style: NavigationStyle
    
    # Additional metadata
    device_type: str = Field(default="desktop", description="Device type (desktop, mobile, tablet)")
    browser: Optional[str] = Field(default=None, description="Browser name")
    location_country: Optional[str] = Field(default=None, description="User country")
    
    class Config:
        json_schema_extra = {
            "example": {
                "user_id": "user_12345",
                "session_id": "session_abc123",
                "browsing_patterns": {
                    "page_views_per_session": 8.5,
                    "avg_time_per_page": 45.2,
                    "scroll_depth": 72.5,
                    "bounce_rate": 25.0,
                    "return_visits": 5
                },
                "interaction_behavior": {
                    "click_frequency": 2.3,
                    "hover_duration": 1.5,
                    "form_completion_rate": 80.0,
                    "comment_frequency": 0.5,
                    "share_frequency": 0.2
                },
                "content_preferences": {
                    "content_type_preference": "mixed",
                    "topic_diversity": 0.65,
                    "reading_depth": 0.78,
                    "video_watch_time": 120.5,
                    "search_query_complexity": 0.55
                },
                "temporal_patterns": {
                    "time_of_day_preference": "evening",
                    "day_of_week_activity": [0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.4],
                    "session_duration": 15.5,
                    "visit_frequency": 3.5,
                    "regularity_score": 0.72
                },
                "navigation_style": {
                    "navigation_path_complexity": 0.45,
                    "breadcrumb_usage": 0.3,
                    "search_vs_browse_ratio": 0.4,
                    "menu_interaction_depth": 2.5,
                    "back_button_usage": 1.2
                }
            }
        }


class PersonalityTraitScore(BaseModel):
    """Individual personality trait score."""
    
    trait: str = Field(description="Personality trait name")
    score: float = Field(ge=0, le=1, description="Trait score (0-1)")
    confidence: float = Field(ge=0, le=1, description="Prediction confidence")
    percentile: Optional[float] = Field(default=None, ge=0, le=100, description="Percentile rank")


class PersonalityPrediction(BaseModel):
    """Complete personality prediction result."""
    
    user_id: str = Field(description="User identifier")
    prediction_id: str = Field(description="Unique prediction identifier")
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    
    # Big Five personality traits
    openness: PersonalityTraitScore
    conscientiousness: PersonalityTraitScore
    extraversion: PersonalityTraitScore
    agreeableness: PersonalityTraitScore
    neuroticism: PersonalityTraitScore
    
    # Overall prediction metadata
    overall_confidence: float = Field(ge=0, le=1, description="Overall prediction confidence")
    dominant_trait: str = Field(description="Most dominant personality trait")
    model_version: str = Field(description="Model version used for prediction")
    
    # Feature importance (optional)
    feature_importance: Optional[Dict[str, float]] = Field(default=None)


class PredictionRequest(BaseModel):
    """API request model for personality prediction."""
    
    user_behavior: UserBehaviorData
    include_feature_importance: bool = Field(default=False)
    include_percentiles: bool = Field(default=False)


class PredictionResponse(BaseModel):
    """API response model for personality prediction."""
    
    success: bool = Field(default=True)
    prediction: PersonalityPrediction
    processing_time_ms: float = Field(description="Processing time in milliseconds")
    warnings: Optional[List[str]] = Field(default=None)


class BatchPredictionRequest(BaseModel):
    """Batch prediction request model."""
    
    users: List[UserBehaviorData] = Field(min_length=1, max_length=100)
    include_feature_importance: bool = Field(default=False)


class BatchPredictionResponse(BaseModel):
    """Batch prediction response model."""
    
    success: bool = Field(default=True)
    predictions: List[PersonalityPrediction]
    total_processing_time_ms: float
    failed_users: Optional[List[str]] = Field(default=None)


class TrainingData(BaseModel):
    """Training data model for model training."""
    
    features: List[List[float]] = Field(description="Feature matrix")
    labels: Dict[str, List[float]] = Field(description="Label vectors for each trait")
    feature_names: List[str] = Field(description="Feature names")
    sample_count: int = Field(ge=1, description="Number of samples")
    
    @field_validator("features")
    @classmethod
    def validate_features(cls, v: List[List[float]]) -> List[List[float]]:
        if not v:
            raise ValueError("Features cannot be empty")
        feature_length = len(v[0])
        for i, row in enumerate(v):
            if len(row) != feature_length:
                raise ValueError(f"Inconsistent feature length at row {i}")
        return v


class ModelMetrics(BaseModel):
    """Model performance metrics."""
    
    model_name: str = Field(description="Model name")
    model_version: str = Field(description="Model version")
    
    # Per-trait metrics
    trait_metrics: Dict[str, Dict[str, float]] = Field(
        description="Metrics per personality trait"
    )
    
    # Overall metrics
    overall_accuracy: float = Field(ge=0, le=1)
    overall_f1_score: float = Field(ge=0, le=1)
    overall_precision: float = Field(ge=0, le=1)
    overall_recall: float = Field(ge=0, le=1)
    
    # Cross-validation metrics
    cv_mean_score: Optional[float] = Field(default=None)
    cv_std_score: Optional[float] = Field(default=None)
    
    # Training metadata
    training_samples: int = Field(ge=1)
    training_time_seconds: float = Field(ge=0)
    last_trained: datetime


class HealthResponse(BaseModel):
    """Health check response model."""
    
    status: str = Field(description="Service status")
    version: str = Field(description="API version")
    models_loaded: bool = Field(description="Whether models are loaded")
    database_connected: bool = Field(description="Database connection status")
    cache_connected: bool = Field(description="Cache connection status")
    uptime_seconds: float = Field(ge=0)
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ErrorResponse(BaseModel):
    """Error response model."""
    
    success: bool = Field(default=False)
    error_code: str = Field(description="Error code")
    error_message: str = Field(description="Human-readable error message")
    details: Optional[Dict[str, Any]] = Field(default=None)
    timestamp: datetime = Field(default_factory=datetime.utcnow)
