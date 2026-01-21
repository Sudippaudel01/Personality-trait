"""
Feature Extractor for Website User Behavior
Transforms raw user behavior data into ML-ready features
"""

import logging
from typing import Dict, List, Optional, Any
import numpy as np
from dataclasses import dataclass
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


@dataclass
class UserSession:
    """Represents a user browsing session."""
    session_id: str
    start_time: datetime
    end_time: datetime
    pages_visited: List[str]
    clicks: List[Dict[str, Any]]
    scroll_events: List[Dict[str, Any]]
    time_per_page: Dict[str, float]
    device_type: str
    browser: str


@dataclass
class UserBehaviorData:
    """Raw user behavior data from website tracking."""
    user_id: str
    sessions: List[UserSession]
    total_visits: int
    first_visit: datetime
    last_visit: datetime
    interactions: List[Dict[str, Any]]


class FeatureExtractor:
    """
    Extracts ML features from raw user behavior data.
    
    Transforms website tracking data into numerical features
    suitable for personality prediction models.
    """
    
    FEATURE_NAMES = [
        "avg_session_duration",
        "pages_per_session",
        "scroll_speed",
        "click_rate",
        "time_on_content",
        "interaction_frequency",
        "return_rate",
        "exploration_tendency",
        "bounce_rate",
        "avg_time_between_clicks",
        "mouse_movement_speed",
        "form_completion_rate",
        "search_frequency",
        "content_diversity_index",
        "peak_activity_hour",
        "weekend_activity_ratio",
        "mobile_usage_ratio",
        "video_watch_completion",
        "comment_frequency",
        "share_frequency",
    ]
    
    def __init__(self):
        """Initialize feature extractor."""
        self.feature_cache: Dict[str, np.ndarray] = {}
        
    def extract_features(self, behavior_data: Dict[str, Any]) -> np.ndarray:
        """
        Extract features from behavior data dictionary.
        
        Args:
            behavior_data: Dictionary containing user behavior metrics
            
        Returns:
            Feature vector as numpy array
        """
        features = np.zeros(len(self.FEATURE_NAMES))
        
        # Extract each feature with default fallback
        for i, name in enumerate(self.FEATURE_NAMES):
            features[i] = self._extract_single_feature(behavior_data, name)
        
        return features
    
    def _extract_single_feature(
        self,
        data: Dict[str, Any],
        feature_name: str
    ) -> float:
        """Extract a single feature from data."""
        
        # Direct mapping if feature exists in data
        if feature_name in data:
            return float(data[feature_name])
        
        # Computed features
        if feature_name == "avg_session_duration":
            sessions = data.get("sessions", [])
            if sessions:
                durations = [s.get("duration", 0) for s in sessions]
                return np.mean(durations) if durations else 0.0
            return data.get("session_duration", 15.0)
        
        elif feature_name == "pages_per_session":
            sessions = data.get("sessions", [])
            if sessions:
                pages = [len(s.get("pages", [])) for s in sessions]
                return np.mean(pages) if pages else 0.0
            return data.get("page_views", 5.0)
        
        elif feature_name == "scroll_speed":
            scroll_events = data.get("scroll_events", [])
            if scroll_events:
                speeds = [e.get("speed", 0.5) for e in scroll_events]
                return np.mean(speeds)
            return data.get("scroll_depth", 0.5) / data.get("time_on_page", 1.0) if data.get("time_on_page", 1.0) > 0 else 0.5
        
        elif feature_name == "click_rate":
            clicks = data.get("total_clicks", 0)
            session_time = data.get("total_session_time", 1.0)
            return min(clicks / max(session_time, 1.0) / 60, 1.0)  # Clicks per minute, capped at 1
        
        elif feature_name == "time_on_content":
            content_time = data.get("content_engagement_time", 0)
            total_time = data.get("total_session_time", 1.0)
            return content_time / max(total_time, 1.0)
        
        elif feature_name == "interaction_frequency":
            interactions = data.get("interactions", [])
            session_time = data.get("total_session_time", 1.0)
            return min(len(interactions) / max(session_time, 1.0) * 60, 1.0)
        
        elif feature_name == "return_rate":
            visits = data.get("total_visits", 1)
            unique_days = data.get("unique_visit_days", 1)
            return min(visits / max(unique_days * 2, 1), 1.0)
        
        elif feature_name == "exploration_tendency":
            unique_pages = data.get("unique_pages_visited", 0)
            total_pages = data.get("total_page_views", 1)
            return unique_pages / max(total_pages, 1)
        
        elif feature_name == "bounce_rate":
            bounces = data.get("bounce_sessions", 0)
            total_sessions = data.get("total_sessions", 1)
            return bounces / max(total_sessions, 1)
        
        elif feature_name == "avg_time_between_clicks":
            click_times = data.get("click_timestamps", [])
            if len(click_times) > 1:
                diffs = np.diff(click_times)
                return min(np.mean(diffs), 1.0)
            return 0.5
        
        elif feature_name == "mouse_movement_speed":
            mouse_events = data.get("mouse_events", [])
            if mouse_events:
                distances = [e.get("distance", 0) for e in mouse_events]
                times = [e.get("time", 1) for e in mouse_events]
                speeds = [d/max(t, 0.001) for d, t in zip(distances, times)]
                return min(np.mean(speeds) / 1000, 1.0)  # Normalize
            return 0.5
        
        elif feature_name == "form_completion_rate":
            forms_started = data.get("forms_started", 0)
            forms_completed = data.get("forms_completed", 0)
            return forms_completed / max(forms_started, 1)
        
        elif feature_name == "search_frequency":
            searches = data.get("search_queries", 0)
            sessions = data.get("total_sessions", 1)
            return min(searches / max(sessions, 1), 1.0)
        
        elif feature_name == "content_diversity_index":
            categories = data.get("content_categories_viewed", [])
            total_categories = data.get("total_content_categories", 10)
            return len(set(categories)) / max(total_categories, 1)
        
        elif feature_name == "peak_activity_hour":
            return data.get("most_active_hour", 14)  # Default to 2 PM
        
        elif feature_name == "weekend_activity_ratio":
            weekend_sessions = data.get("weekend_sessions", 0)
            total_sessions = data.get("total_sessions", 1)
            return weekend_sessions / max(total_sessions, 1)
        
        elif feature_name == "mobile_usage_ratio":
            mobile_sessions = data.get("mobile_sessions", 0)
            total_sessions = data.get("total_sessions", 1)
            return mobile_sessions / max(total_sessions, 1)
        
        elif feature_name == "video_watch_completion":
            videos_completed = data.get("videos_completed", 0)
            videos_started = data.get("videos_started", 1)
            return videos_completed / max(videos_started, 1)
        
        elif feature_name == "comment_frequency":
            comments = data.get("comments_posted", 0)
            sessions = data.get("total_sessions", 1)
            return min(comments / max(sessions, 1), 1.0)
        
        elif feature_name == "share_frequency":
            shares = data.get("content_shared", 0)
            sessions = data.get("total_sessions", 1)
            return min(shares / max(sessions, 1), 1.0)
        
        # Default value
        return 0.5
    
    def extract_batch(
        self,
        behavior_data_list: List[Dict[str, Any]]
    ) -> np.ndarray:
        """
        Extract features for multiple users.
        
        Args:
            behavior_data_list: List of behavior data dictionaries
            
        Returns:
            Feature matrix (n_users, n_features)
        """
        n_samples = len(behavior_data_list)
        features = np.zeros((n_samples, len(self.FEATURE_NAMES)))
        
        for i, data in enumerate(behavior_data_list):
            features[i] = self.extract_features(data)
        
        return features
    
    def get_feature_names(self) -> List[str]:
        """Return list of feature names."""
        return self.FEATURE_NAMES.copy()
    
    def validate_features(self, features: np.ndarray) -> bool:
        """
        Validate extracted features.
        
        Args:
            features: Feature vector or matrix
            
        Returns:
            True if valid, raises exception otherwise
        """
        if features is None or len(features) == 0:
            raise ValueError("Features cannot be empty")
        
        if len(features.shape) == 1:
            if len(features) != len(self.FEATURE_NAMES):
                raise ValueError(
                    f"Expected {len(self.FEATURE_NAMES)} features, got {len(features)}"
                )
        else:
            if features.shape[1] != len(self.FEATURE_NAMES):
                raise ValueError(
                    f"Expected {len(self.FEATURE_NAMES)} features, got {features.shape[1]}"
                )
        
        if np.any(np.isnan(features)):
            raise ValueError("Features contain NaN values")
        
        if np.any(np.isinf(features)):
            raise ValueError("Features contain infinite values")
        
        return True
