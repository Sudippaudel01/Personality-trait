"""
Enterprise-grade configuration settings for Personality Trait Detection System.

This module provides centralized configuration management with support for:
- Environment variables
- Validation
- Type safety
- Default values
"""

from functools import lru_cache
from typing import List, Optional
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings with environment variable support."""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )
    
    # Application Settings
    app_name: str = Field(default="Personality Trait Detection API", description="Application name")
    app_version: str = Field(default="1.0.0", description="Application version")
    debug: bool = Field(default=False, description="Debug mode")
    environment: str = Field(default="development", description="Environment (development, staging, production)")
    
    # API Settings
    api_host: str = Field(default="0.0.0.0", description="API host")
    api_port: int = Field(default=8000, description="API port")
    api_prefix: str = Field(default="/api/v1", description="API route prefix")
    cors_origins: List[str] = Field(default=["*"], description="CORS allowed origins")
    
    # Security Settings
    secret_key: str = Field(default="your-secret-key-change-in-production", description="Secret key for JWT")
    algorithm: str = Field(default="HS256", description="JWT algorithm")
    access_token_expire_minutes: int = Field(default=30, description="Access token expiration in minutes")
    
    # Database Settings
    database_url: str = Field(
        default="sqlite:///./personality_traits.db",
        description="Database connection URL"
    )
    db_pool_size: int = Field(default=5, description="Database connection pool size")
    db_max_overflow: int = Field(default=10, description="Database max overflow connections")
    
    # Redis Settings (for caching and session management)
    redis_url: str = Field(default="redis://localhost:6379/0", description="Redis connection URL")
    cache_ttl: int = Field(default=3600, description="Cache TTL in seconds")
    
    # ML Model Settings
    model_path: str = Field(default="src/models", description="Path to store trained models")
    knn_n_neighbors: int = Field(default=5, description="Number of neighbors for KNN")
    knn_weights: str = Field(default="distance", description="KNN weight function (uniform, distance)")
    knn_algorithm: str = Field(default="auto", description="KNN algorithm (auto, ball_tree, kd_tree, brute)")
    
    svm_kernel: str = Field(default="rbf", description="SVM kernel type")
    svm_c: float = Field(default=1.0, description="SVM regularization parameter")
    svm_gamma: str = Field(default="scale", description="SVM gamma parameter")
    
    ensemble_voting: str = Field(default="soft", description="Ensemble voting method (hard, soft)")
    ensemble_weights: Optional[List[float]] = Field(default=None, description="Ensemble model weights")
    
    # Feature Engineering Settings
    max_features: int = Field(default=100, description="Maximum number of features")
    feature_scaling: str = Field(default="standard", description="Feature scaling method (standard, minmax, robust)")
    
    # Personality Traits (Big Five Model)
    personality_traits: List[str] = Field(
        default=["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"],
        description="List of personality traits to detect"
    )
    
    # Logging Settings
    log_level: str = Field(default="INFO", description="Logging level")
    log_format: str = Field(default="json", description="Log format (json, text)")
    log_file: Optional[str] = Field(default="logs/app.log", description="Log file path")
    
    # Monitoring Settings
    enable_metrics: bool = Field(default=True, description="Enable Prometheus metrics")
    metrics_port: int = Field(default=9090, description="Prometheus metrics port")
    
    # Rate Limiting
    rate_limit_requests: int = Field(default=100, description="Rate limit requests per window")
    rate_limit_window: int = Field(default=60, description="Rate limit window in seconds")
    
    @field_validator("environment")
    @classmethod
    def validate_environment(cls, v: str) -> str:
        """Validate environment setting."""
        allowed = ["development", "staging", "production", "testing"]
        if v.lower() not in allowed:
            raise ValueError(f"Environment must be one of: {allowed}")
        return v.lower()
    
    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        """Validate log level."""
        allowed = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        if v.upper() not in allowed:
            raise ValueError(f"Log level must be one of: {allowed}")
        return v.upper()
    
    @field_validator("svm_kernel")
    @classmethod
    def validate_svm_kernel(cls, v: str) -> str:
        """Validate SVM kernel."""
        allowed = ["linear", "poly", "rbf", "sigmoid"]
        if v.lower() not in allowed:
            raise ValueError(f"SVM kernel must be one of: {allowed}")
        return v.lower()
    
    @field_validator("knn_weights")
    @classmethod
    def validate_knn_weights(cls, v: str) -> str:
        """Validate KNN weights."""
        allowed = ["uniform", "distance"]
        if v.lower() not in allowed:
            raise ValueError(f"KNN weights must be one of: {allowed}")
        return v.lower()


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


# Personality trait descriptions for documentation
TRAIT_DESCRIPTIONS = {
    "openness": "Appreciation for art, emotion, adventure, unusual ideas, curiosity, and variety of experience",
    "conscientiousness": "Tendency to be organized, dependable, self-disciplined, and aim for achievement",
    "extraversion": "Energy, positive emotions, assertiveness, sociability, and tendency to seek stimulation",
    "agreeableness": "Tendency to be compassionate and cooperative rather than suspicious and antagonistic",
    "neuroticism": "Tendency to experience unpleasant emotions easily, such as anger, anxiety, depression"
}

# Feature categories for website behavior analysis
FEATURE_CATEGORIES = {
    "browsing_patterns": [
        "page_views_per_session",
        "avg_time_per_page",
        "scroll_depth",
        "bounce_rate",
        "return_visits"
    ],
    "interaction_behavior": [
        "click_frequency",
        "hover_duration",
        "form_completion_rate",
        "comment_frequency",
        "share_frequency"
    ],
    "content_preferences": [
        "content_type_preference",
        "topic_diversity",
        "reading_depth",
        "video_watch_time",
        "search_query_complexity"
    ],
    "temporal_patterns": [
        "time_of_day_preference",
        "day_of_week_activity",
        "session_duration",
        "visit_frequency",
        "regularity_score"
    ],
    "navigation_style": [
        "navigation_path_complexity",
        "breadcrumb_usage",
        "search_vs_browse_ratio",
        "menu_interaction_depth",
        "back_button_usage"
    ]
}
