"""
Synthetic Data Generator for Personality Trait Detection System.

This module generates realistic synthetic data for training and testing
the personality trait detection models. It simulates website user behavior
patterns that correlate with Big Five personality traits.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import logging
from datetime import datetime, timedelta
import uuid

logger = logging.getLogger(__name__)


@dataclass
class PersonalityProfile:
    """Represents a personality profile with Big Five traits."""
    openness: float
    conscientiousness: float
    extraversion: float
    agreeableness: float
    neuroticism: float
    
    def to_dict(self) -> Dict[str, float]:
        return {
            "openness": self.openness,
            "conscientiousness": self.conscientiousness,
            "extraversion": self.extraversion,
            "agreeableness": self.agreeableness,
            "neuroticism": self.neuroticism
        }
    
    def to_array(self) -> np.ndarray:
        return np.array([
            self.openness,
            self.conscientiousness,
            self.extraversion,
            self.agreeableness,
            self.neuroticism
        ])


class DataGenerator:
    """
    Generates synthetic user behavior data correlated with personality traits.
    
    The generator uses research-based correlations between personality traits
    and online behavior patterns to create realistic training data.
    """
    
    # Feature correlations with personality traits (based on research)
    # Positive values indicate positive correlation, negative values indicate negative correlation
    TRAIT_FEATURE_CORRELATIONS = {
        "openness": {
            "topic_diversity": 0.7,
            "search_query_complexity": 0.6,
            "content_type_diversity": 0.5,
            "navigation_path_complexity": 0.4,
            "video_watch_time": 0.3,
            "page_views_per_session": 0.4,
            "scroll_depth": 0.3
        },
        "conscientiousness": {
            "form_completion_rate": 0.7,
            "regularity_score": 0.6,
            "reading_depth": 0.5,
            "session_duration": 0.4,
            "breadcrumb_usage": 0.5,
            "return_visits": 0.4,
            "avg_time_per_page": 0.3
        },
        "extraversion": {
            "comment_frequency": 0.7,
            "share_frequency": 0.8,
            "click_frequency": 0.5,
            "social_engagement": 0.7,
            "visit_frequency": 0.4,
            "session_count": 0.3
        },
        "agreeableness": {
            "positive_interaction_ratio": 0.6,
            "help_seeking_behavior": 0.4,
            "cooperative_actions": 0.5,
            "polite_language_score": 0.5,
            "community_participation": 0.4
        },
        "neuroticism": {
            "bounce_rate": 0.5,
            "back_button_usage": 0.4,
            "session_abandonment": 0.5,
            "erratic_navigation": 0.4,
            "search_refinement_count": 0.3,
            "time_variability": 0.4
        }
    }
    
    def __init__(
        self,
        random_seed: Optional[int] = None,
        noise_level: float = 0.2
    ):
        """
        Initialize the data generator.
        
        Args:
            random_seed: Random seed for reproducibility
            noise_level: Amount of noise to add to generated data (0-1)
        """
        self.random_seed = random_seed
        self.noise_level = noise_level
        if random_seed is not None:
            np.random.seed(random_seed)
        
        logger.info(f"DataGenerator initialized with seed={random_seed}, noise={noise_level}")
    
    def generate_personality_profile(self) -> PersonalityProfile:
        """Generate a random personality profile with realistic distributions."""
        # Use beta distribution for more realistic trait distributions
        # Most people cluster around the middle, with fewer at extremes
        return PersonalityProfile(
            openness=np.random.beta(2, 2),
            conscientiousness=np.random.beta(2, 2),
            extraversion=np.random.beta(2, 2),
            agreeableness=np.random.beta(2.5, 2),  # Slightly skewed positive
            neuroticism=np.random.beta(2, 2.5)     # Slightly skewed lower
        )
    
    def _generate_correlated_feature(
        self,
        trait_value: float,
        correlation: float,
        base_mean: float = 0.5,
        base_std: float = 0.15
    ) -> float:
        """Generate a feature value correlated with a personality trait."""
        # Add correlation influence
        correlated_component = trait_value * correlation
        
        # Add random noise
        noise = np.random.normal(0, self.noise_level * base_std)
        
        # Combine with base distribution
        value = base_mean + (correlated_component - 0.5) * correlation + noise
        
        # Clip to valid range
        return np.clip(value, 0, 1)
    
    def generate_browsing_patterns(self, profile: PersonalityProfile) -> Dict[str, float]:
        """Generate browsing pattern features based on personality."""
        return {
            "page_views_per_session": max(1, np.random.poisson(5) + 
                int(profile.openness * 5) + int(profile.extraversion * 3)),
            "avg_time_per_page": max(5, np.random.exponential(30) + 
                profile.conscientiousness * 20 + profile.openness * 10),
            "scroll_depth": np.clip(
                np.random.beta(2, 2) * 100 + profile.conscientiousness * 20 + 
                profile.openness * 10 - profile.neuroticism * 15, 10, 100
            ),
            "bounce_rate": np.clip(
                np.random.beta(2, 5) * 100 + profile.neuroticism * 20 - 
                profile.conscientiousness * 15, 5, 80
            ),
            "return_visits": max(0, int(np.random.poisson(3) + 
                profile.conscientiousness * 5 + profile.agreeableness * 2))
        }
    
    def generate_interaction_behavior(self, profile: PersonalityProfile) -> Dict[str, float]:
        """Generate interaction behavior features based on personality."""
        return {
            "click_frequency": max(0.1, np.random.exponential(1.5) + 
                profile.extraversion * 1.5 + profile.openness * 0.5),
            "hover_duration": max(0.1, np.random.exponential(1) + 
                profile.conscientiousness * 0.5 - profile.neuroticism * 0.3),
            "form_completion_rate": np.clip(
                np.random.beta(3, 2) * 100 + profile.conscientiousness * 20 - 
                profile.neuroticism * 10, 20, 100
            ),
            "comment_frequency": max(0, np.random.exponential(0.3) + 
                profile.extraversion * 0.8 + profile.agreeableness * 0.3),
            "share_frequency": max(0, np.random.exponential(0.2) + 
                profile.extraversion * 0.6 + profile.openness * 0.2)
        }
    
    def generate_content_preferences(self, profile: PersonalityProfile) -> Dict[str, float]:
        """Generate content preference features based on personality."""
        # Content type preference based on traits
        content_probs = {
            "text": 0.25 + profile.conscientiousness * 0.2 + profile.openness * 0.1,
            "video": 0.25 + profile.extraversion * 0.15 - profile.conscientiousness * 0.05,
            "image": 0.25 + profile.openness * 0.1,
            "mixed": 0.25 + profile.openness * 0.15
        }
        total = sum(content_probs.values())
        content_probs = {k: v/total for k, v in content_probs.items()}
        content_type = np.random.choice(list(content_probs.keys()), p=list(content_probs.values()))
        
        return {
            "content_type_preference": content_type,
            "topic_diversity": np.clip(
                np.random.beta(2, 2) + profile.openness * 0.3 - 
                profile.conscientiousness * 0.1, 0, 1
            ),
            "reading_depth": np.clip(
                np.random.beta(2, 2) + profile.conscientiousness * 0.25 + 
                profile.openness * 0.15, 0, 1
            ),
            "video_watch_time": max(0, np.random.exponential(60) + 
                profile.extraversion * 30 + profile.openness * 20),
            "search_query_complexity": np.clip(
                np.random.beta(2, 2) + profile.openness * 0.3 + 
                profile.conscientiousness * 0.1, 0, 1
            )
        }
    
    def generate_temporal_patterns(self, profile: PersonalityProfile) -> Dict[str, any]:
        """Generate temporal pattern features based on personality."""
        # Time of day preference
        time_probs = {
            "morning": 0.25 + profile.conscientiousness * 0.15 - profile.neuroticism * 0.05,
            "afternoon": 0.25,
            "evening": 0.25 + profile.extraversion * 0.1,
            "night": 0.25 + profile.openness * 0.1 - profile.conscientiousness * 0.1
        }
        total = sum(time_probs.values())
        time_probs = {k: v/total for k, v in time_probs.items()}
        time_pref = np.random.choice(list(time_probs.keys()), p=list(time_probs.values()))
        
        # Day of week activity (more regular for conscientious, variable for neurotic)
        base_activity = np.random.beta(2, 2, 7)
        if profile.conscientiousness > 0.5:
            base_activity = np.clip(base_activity + 0.2, 0, 1)
        if profile.neuroticism > 0.5:
            base_activity = base_activity * np.random.uniform(0.5, 1.5, 7)
            base_activity = np.clip(base_activity, 0, 1)
        
        return {
            "time_of_day_preference": time_pref,
            "day_of_week_activity": base_activity.tolist(),
            "session_duration": max(1, np.random.exponential(10) + 
                profile.conscientiousness * 8 + profile.openness * 5 - 
                profile.neuroticism * 3),
            "visit_frequency": max(0.5, np.random.exponential(2) + 
                profile.extraversion * 1.5 + profile.conscientiousness * 1),
            "regularity_score": np.clip(
                np.random.beta(2, 2) + profile.conscientiousness * 0.3 - 
                profile.neuroticism * 0.2, 0, 1
            )
        }
    
    def generate_navigation_style(self, profile: PersonalityProfile) -> Dict[str, float]:
        """Generate navigation style features based on personality."""
        return {
            "navigation_path_complexity": np.clip(
                np.random.beta(2, 2) + profile.openness * 0.25 - 
                profile.conscientiousness * 0.1, 0, 1
            ),
            "breadcrumb_usage": np.clip(
                np.random.beta(2, 2) + profile.conscientiousness * 0.3, 0, 1
            ),
            "search_vs_browse_ratio": max(0, np.random.exponential(0.5) + 
                profile.conscientiousness * 0.3 - profile.openness * 0.1),
            "menu_interaction_depth": max(1, np.random.poisson(2) + 
                profile.openness * 1.5 + profile.conscientiousness * 0.5),
            "back_button_usage": max(0, np.random.exponential(1) + 
                profile.neuroticism * 1.5 - profile.conscientiousness * 0.5)
        }
    
    def generate_user_data(
        self,
        user_id: Optional[str] = None,
        profile: Optional[PersonalityProfile] = None
    ) -> Tuple[Dict, PersonalityProfile]:
        """
        Generate complete user behavior data with corresponding personality profile.
        
        Args:
            user_id: Optional user ID (auto-generated if not provided)
            profile: Optional personality profile (auto-generated if not provided)
        
        Returns:
            Tuple of (user_data_dict, personality_profile)
        """
        if user_id is None:
            user_id = f"user_{uuid.uuid4().hex[:12]}"
        
        if profile is None:
            profile = self.generate_personality_profile()
        
        user_data = {
            "user_id": user_id,
            "session_id": f"session_{uuid.uuid4().hex[:8]}",
            "timestamp": datetime.utcnow().isoformat(),
            "browsing_patterns": self.generate_browsing_patterns(profile),
            "interaction_behavior": self.generate_interaction_behavior(profile),
            "content_preferences": self.generate_content_preferences(profile),
            "temporal_patterns": self.generate_temporal_patterns(profile),
            "navigation_style": self.generate_navigation_style(profile),
            "device_type": np.random.choice(["desktop", "mobile", "tablet"], p=[0.5, 0.4, 0.1]),
            "browser": np.random.choice(["Chrome", "Firefox", "Safari", "Edge"], p=[0.6, 0.2, 0.15, 0.05])
        }
        
        return user_data, profile
    
    def generate_dataset(
        self,
        n_samples: int = 1000,
        include_labels: bool = True
    ) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
        """
        Generate a complete dataset for training/testing.
        
        Args:
            n_samples: Number of samples to generate
            include_labels: Whether to include personality trait labels
        
        Returns:
            Tuple of (features_df, labels_df) or (features_df, None)
        """
        logger.info(f"Generating dataset with {n_samples} samples...")
        
        features_list = []
        labels_list = []
        
        for i in range(n_samples):
            user_data, profile = self.generate_user_data(user_id=f"user_{i:06d}")
            
            # Flatten nested dict to feature vector
            features = self._flatten_user_data(user_data)
            features_list.append(features)
            
            if include_labels:
                labels_list.append(profile.to_dict())
            
            if (i + 1) % 500 == 0:
                logger.info(f"Generated {i + 1}/{n_samples} samples")
        
        features_df = pd.DataFrame(features_list)
        labels_df = pd.DataFrame(labels_list) if include_labels else None
        
        logger.info(f"Dataset generation complete: {len(features_df)} samples, {len(features_df.columns)} features")
        
        return features_df, labels_df
    
    def _flatten_user_data(self, user_data: Dict) -> Dict[str, float]:
        """Flatten nested user data dict to flat feature dict."""
        features = {}
        
        # Browsing patterns
        bp = user_data["browsing_patterns"]
        features["bp_page_views"] = bp["page_views_per_session"]
        features["bp_avg_time"] = bp["avg_time_per_page"]
        features["bp_scroll_depth"] = bp["scroll_depth"]
        features["bp_bounce_rate"] = bp["bounce_rate"]
        features["bp_return_visits"] = bp["return_visits"]
        
        # Interaction behavior
        ib = user_data["interaction_behavior"]
        features["ib_click_freq"] = ib["click_frequency"]
        features["ib_hover_dur"] = ib["hover_duration"]
        features["ib_form_completion"] = ib["form_completion_rate"]
        features["ib_comment_freq"] = ib["comment_frequency"]
        features["ib_share_freq"] = ib["share_frequency"]
        
        # Content preferences
        cp = user_data["content_preferences"]
        content_map = {"text": 0, "video": 1, "image": 2, "mixed": 3}
        features["cp_content_type"] = content_map.get(cp["content_type_preference"], 3)
        features["cp_topic_diversity"] = cp["topic_diversity"]
        features["cp_reading_depth"] = cp["reading_depth"]
        features["cp_video_watch_time"] = cp["video_watch_time"]
        features["cp_search_complexity"] = cp["search_query_complexity"]
        
        # Temporal patterns
        tp = user_data["temporal_patterns"]
        time_map = {"morning": 0, "afternoon": 1, "evening": 2, "night": 3}
        features["tp_time_pref"] = time_map.get(tp["time_of_day_preference"], 1)
        for i, activity in enumerate(tp["day_of_week_activity"]):
            features[f"tp_dow_{i}"] = activity
        features["tp_session_dur"] = tp["session_duration"]
        features["tp_visit_freq"] = tp["visit_frequency"]
        features["tp_regularity"] = tp["regularity_score"]
        
        # Navigation style
        ns = user_data["navigation_style"]
        features["ns_path_complexity"] = ns["navigation_path_complexity"]
        features["ns_breadcrumb"] = ns["breadcrumb_usage"]
        features["ns_search_browse"] = ns["search_vs_browse_ratio"]
        features["ns_menu_depth"] = ns["menu_interaction_depth"]
        features["ns_back_button"] = ns["back_button_usage"]
        
        # Device encoding
        device_map = {"desktop": 0, "mobile": 1, "tablet": 2}
        features["device_type"] = device_map.get(user_data.get("device_type", "desktop"), 0)
        
        return features
    
    def get_feature_names(self) -> List[str]:
        """Get list of feature names in order."""
        sample_data, _ = self.generate_user_data()
        features = self._flatten_user_data(sample_data)
        return list(features.keys())


if __name__ == "__main__":
    # Demo usage
    logging.basicConfig(level=logging.INFO)
    
    generator = DataGenerator(random_seed=42)
    
    # Generate single user
    user_data, profile = generator.generate_user_data()
    print("Sample User Data:")
    print(f"Profile: {profile.to_dict()}")
    print(f"Features: {generator._flatten_user_data(user_data)}")
    
    # Generate dataset
    features_df, labels_df = generator.generate_dataset(n_samples=100)
    print(f"\nDataset shape: {features_df.shape}")
    print(f"Labels shape: {labels_df.shape}")
    print(f"\nFeature columns: {list(features_df.columns)}")
    print(f"\nLabel statistics:\n{labels_df.describe()}")
