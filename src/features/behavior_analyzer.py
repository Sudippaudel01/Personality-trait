"""
Behavior Analyzer for Interpreting Personality Predictions
Provides human-readable insights from model predictions
"""

import logging
from typing import Dict, List, Any, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class TraitInsight:
    """Insight about a personality trait."""
    trait: str
    score: float
    level: str  # low, moderate, high
    description: str
    behavioral_indicators: List[str]
    recommendations: List[str]


class BehaviorAnalyzer:
    """
    Analyzes personality predictions and provides actionable insights.
    
    Translates numerical personality scores into human-readable
    descriptions and recommendations.
    """
    
    TRAIT_DESCRIPTIONS = {
        "openness": {
            "name": "Openness to Experience",
            "high": "Highly creative, curious, and open to new ideas. Enjoys exploring diverse content and trying new features.",
            "moderate": "Balanced between curiosity and familiarity. Appreciates both new experiences and familiar routines.",
            "low": "Prefers familiar patterns and practical content. Values consistency and straightforward navigation.",
        },
        "conscientiousness": {
            "name": "Conscientiousness",
            "high": "Highly organized and detail-oriented. Completes tasks thoroughly and prefers structured experiences.",
            "moderate": "Balanced approach to tasks and organization. Can be both spontaneous and methodical.",
            "low": "Flexible and adaptable. May prefer quick interactions over detailed processes.",
        },
        "extraversion": {
            "name": "Extraversion",
            "high": "Highly social and energetic. Enjoys interactive features, sharing, and community engagement.",
            "moderate": "Comfortable with both social and solitary activities. Engages selectively with social features.",
            "low": "Prefers focused, individual experiences. Values quality over quantity in interactions.",
        },
        "agreeableness": {
            "name": "Agreeableness",
            "high": "Cooperative and empathetic. Responds well to community features and positive messaging.",
            "moderate": "Balanced between cooperation and independence. Can be both supportive and assertive.",
            "low": "Independent and direct. Values efficiency and may prefer straightforward communication.",
        },
        "neuroticism": {
            "name": "Emotional Stability",
            "high": "May experience stress more intensely. Benefits from clear navigation and reassuring design.",
            "moderate": "Generally stable with occasional stress responses. Adapts to most experiences.",
            "low": "Emotionally stable and resilient. Comfortable with varied experiences and changes.",
        },
    }
    
    BEHAVIORAL_INDICATORS = {
        "openness": {
            "high": [
                "Explores diverse content categories",
                "Tries new features quickly",
                "High content diversity index",
                "Frequent searches for new topics",
            ],
            "low": [
                "Focuses on specific content areas",
                "Consistent navigation patterns",
                "Lower exploration tendency",
                "Prefers familiar page layouts",
            ],
        },
        "conscientiousness": {
            "high": [
                "High form completion rates",
                "Thorough content consumption",
                "Consistent return patterns",
                "Methodical navigation style",
            ],
            "low": [
                "Quick browsing sessions",
                "Multiple pages in short time",
                "Variable engagement patterns",
                "Spontaneous navigation",
            ],
        },
        "extraversion": {
            "high": [
                "High interaction frequency",
                "Frequent commenting and sharing",
                "Active during peak social hours",
                "Quick click-through rates",
            ],
            "low": [
                "Longer, focused sessions",
                "Less social feature usage",
                "Prefers content consumption",
                "Lower share frequency",
            ],
        },
        "agreeableness": {
            "high": [
                "Positive interaction patterns",
                "Community feature engagement",
                "High response to social cues",
                "Cooperative browsing behavior",
            ],
            "low": [
                "Independent browsing style",
                "Direct navigation paths",
                "Less influenced by social features",
                "Focused on personal goals",
            ],
        },
        "neuroticism": {
            "high": [
                "Variable session patterns",
                "May show hesitation in forms",
                "Responds to reassuring design",
                "Benefits from clear feedback",
            ],
            "low": [
                "Consistent behavior patterns",
                "Comfortable with new features",
                "Stable engagement metrics",
                "Adapts easily to changes",
            ],
        },
    }
    
    UX_RECOMMENDATIONS = {
        "openness": {
            "high": [
                "Offer diverse content recommendations",
                "Highlight new features prominently",
                "Provide exploration-focused navigation",
                "Include discovery features",
            ],
            "low": [
                "Maintain consistent layouts",
                "Provide clear category organization",
                "Offer practical, relevant content",
                "Use familiar design patterns",
            ],
        },
        "conscientiousness": {
            "high": [
                "Provide detailed information",
                "Offer progress tracking features",
                "Include save/bookmark functionality",
                "Support thorough completion paths",
            ],
            "low": [
                "Simplify processes where possible",
                "Offer quick-action features",
                "Provide scannable content",
                "Support flexible navigation",
            ],
        },
        "extraversion": {
            "high": [
                "Emphasize social sharing features",
                "Include community engagement options",
                "Provide interactive elements",
                "Offer quick feedback mechanisms",
            ],
            "low": [
                "Respect preference for privacy",
                "Offer focused content experiences",
                "Provide depth over breadth",
                "Allow uninterrupted reading",
            ],
        },
        "agreeableness": {
            "high": [
                "Include collaborative features",
                "Use warm, inclusive messaging",
                "Highlight community aspects",
                "Provide supportive feedback",
            ],
            "low": [
                "Focus on efficiency",
                "Provide direct communication",
                "Offer self-service options",
                "Respect independence",
            ],
        },
        "neuroticism": {
            "high": [
                "Ensure clear error handling",
                "Provide reassuring feedback",
                "Use calming design elements",
                "Offer help resources prominently",
            ],
            "low": [
                "Can handle complex features",
                "Open to experimental designs",
                "Comfortable with changes",
                "Flexible to navigation variations",
            ],
        },
    }
    
    def __init__(self):
        """Initialize analyzer."""
        pass
    
    def analyze(self, predictions: Dict[str, float]) -> Dict[str, Any]:
        """
        Analyze personality predictions and generate insights.
        
        Args:
            predictions: Dictionary mapping trait names to scores [0, 1]
            
        Returns:
            Comprehensive analysis with insights and recommendations
        """
        analysis = {
            "summary": self._generate_summary(predictions),
            "traits": {},
            "overall_profile": self._determine_profile_type(predictions),
            "ux_recommendations": [],
            "engagement_strategy": self._generate_engagement_strategy(predictions),
        }
        
        for trait, score in predictions.items():
            insight = self._analyze_trait(trait, score)
            analysis["traits"][trait] = {
                "score": score,
                "level": insight.level,
                "description": insight.description,
                "behavioral_indicators": insight.behavioral_indicators,
                "recommendations": insight.recommendations,
            }
            analysis["ux_recommendations"].extend(insight.recommendations[:2])
        
        # Deduplicate recommendations
        analysis["ux_recommendations"] = list(set(analysis["ux_recommendations"]))
        
        return analysis
    
    def _analyze_trait(self, trait: str, score: float) -> TraitInsight:
        """Analyze a single trait."""
        level = self._score_to_level(score)
        
        descriptions = self.TRAIT_DESCRIPTIONS.get(trait, {})
        indicators = self.BEHAVIORAL_INDICATORS.get(trait, {})
        recommendations = self.UX_RECOMMENDATIONS.get(trait, {})
        
        return TraitInsight(
            trait=trait,
            score=score,
            level=level,
            description=descriptions.get(level, ""),
            behavioral_indicators=indicators.get("high" if score > 0.5 else "low", []),
            recommendations=recommendations.get("high" if score > 0.5 else "low", []),
        )
    
    def _score_to_level(self, score: float) -> str:
        """Convert numeric score to level string."""
        if score >= 0.67:
            return "high"
        elif score >= 0.33:
            return "moderate"
        return "low"
    
    def _generate_summary(self, predictions: Dict[str, float]) -> str:
        """Generate a brief summary of the personality profile."""
        high_traits = [t for t, s in predictions.items() if s >= 0.67]
        low_traits = [t for t, s in predictions.items() if s < 0.33]
        
        summary_parts = []
        
        if high_traits:
            summary_parts.append(f"High in {', '.join(high_traits)}")
        if low_traits:
            summary_parts.append(f"Lower in {', '.join(low_traits)}")
        
        if not summary_parts:
            return "Balanced personality profile with moderate scores across all traits."
        
        return ". ".join(summary_parts) + "."
    
    def _determine_profile_type(self, predictions: Dict[str, float]) -> str:
        """Determine overall profile type."""
        o = predictions.get("openness", 0.5)
        c = predictions.get("conscientiousness", 0.5)
        e = predictions.get("extraversion", 0.5)
        a = predictions.get("agreeableness", 0.5)
        
        if o > 0.6 and e > 0.6:
            return "Explorer"
        elif c > 0.6 and a > 0.6:
            return "Achiever"
        elif e > 0.6 and a > 0.6:
            return "Socializer"
        elif c > 0.6 and o < 0.5:
            return "Organizer"
        elif e < 0.4 and c > 0.5:
            return "Analyzer"
        else:
            return "Balanced"
    
    def _generate_engagement_strategy(self, predictions: Dict[str, float]) -> Dict[str, Any]:
        """Generate engagement strategy based on personality."""
        strategy = {
            "content_type": "varied",
            "interaction_style": "balanced",
            "notification_frequency": "moderate",
            "personalization_level": "moderate",
        }
        
        if predictions.get("openness", 0.5) > 0.6:
            strategy["content_type"] = "diverse and novel"
            strategy["personalization_level"] = "high"
        
        if predictions.get("extraversion", 0.5) > 0.6:
            strategy["interaction_style"] = "social and interactive"
            strategy["notification_frequency"] = "higher"
        elif predictions.get("extraversion", 0.5) < 0.4:
            strategy["interaction_style"] = "focused and individual"
            strategy["notification_frequency"] = "minimal"
        
        if predictions.get("conscientiousness", 0.5) > 0.6:
            strategy["content_type"] = "detailed and structured"
        
        return strategy
    
    def get_trait_description(self, trait: str, level: str = "high") -> str:
        """Get description for a trait level."""
        return self.TRAIT_DESCRIPTIONS.get(trait, {}).get(level, "")
