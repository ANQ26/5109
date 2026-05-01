from enum import Enum
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, field
from datetime import datetime
import uuid
import numpy as np


class SocialRole(Enum):
    ORDINARY_CITIZEN = "ordinary_citizen"
    OPINION_LEADER = "opinion_leader"
    MEDIA = "media"
    EXPERT = "expert"
    ACTIVIST = "activist"
    SKEPTIC = "skeptic"


class Sentiment(Enum):
    STRONG_OPPOSE = -2
    OPPOSE = -1
    NEUTRAL = 0
    SUPPORT = 1
    STRONG_SUPPORT = 2


class EventCategory(Enum):
    POLICY = "policy"
    NEWS = "news"
    SOCIAL = "social"
    TECHNOLOGY = "technology"
    ECONOMY = "economy"


@dataclass
class PersonalityProfile:
    openness: float = 0.5
    conscientiousness: float = 0.5
    extraversion: float = 0.5
    agreeableness: float = 0.5
    neuroticism: float = 0.5
    
    risk_tolerance: float = 0.5
    trust_authority: float = 0.5
    trust_media: float = 0.5
    trust_social_media: float = 0.5
    
    @classmethod
    def random(cls) -> "PersonalityProfile":
        return cls(
            openness=np.random.beta(2, 2),
            conscientiousness=np.random.beta(2, 2),
            extraversion=np.random.beta(2, 2),
            agreeableness=np.random.beta(2, 2),
            neuroticism=np.random.beta(2, 2),
            risk_tolerance=np.random.beta(2, 2),
            trust_authority=np.random.beta(2, 2),
            trust_media=np.random.beta(2, 2),
            trust_social_media=np.random.beta(2, 2),
        )
    
    @classmethod
    def for_role(cls, role: SocialRole) -> "PersonalityProfile":
        base = cls.random()
        
        if role == SocialRole.OPINION_LEADER:
            base.extraversion = min(1.0, base.extraversion + 0.3)
            base.openness = min(1.0, base.openness + 0.2)
        elif role == SocialRole.MEDIA:
            base.extraversion = min(1.0, base.extraversion + 0.2)
            base.trust_media = min(1.0, base.trust_media + 0.3)
        elif role == SocialRole.EXPERT:
            base.openness = min(1.0, base.openness + 0.3)
            base.conscientiousness = min(1.0, base.conscientiousness + 0.2)
        elif role == SocialRole.ACTIVIST:
            base.extraversion = min(1.0, base.extraversion + 0.3)
            base.neuroticism = min(1.0, base.neuroticism + 0.2)
        elif role == SocialRole.SKEPTIC:
            base.trust_authority = max(0.0, base.trust_authority - 0.3)
            base.trust_media = max(0.0, base.trust_media - 0.3)
        
        return base


@dataclass
class Agent:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    name: str = ""
    role: SocialRole = SocialRole.ORDINARY_CITIZEN
    personality: PersonalityProfile = field(default_factory=PersonalityProfile)
    
    initial_opinion: Sentiment = Sentiment.NEUTRAL
    current_opinion: Sentiment = Sentiment.NEUTRAL
    opinion_strength: float = 0.5
    
    social_connections: List[str] = field(default_factory=list)
    influence_score: float = 0.5
    activity_level: float = 0.5
    
    opinion_history: Dict[int, Sentiment] = field(default_factory=dict)
    interaction_count: int = 0
    
    def get_influence_multiplier(self) -> float:
        base = 1.0
        if self.role == SocialRole.OPINION_LEADER:
            base *= 2.0
        elif self.role == SocialRole.MEDIA:
            base *= 1.5
        elif self.role == SocialRole.EXPERT:
            base *= 1.3
        elif self.role == SocialRole.ACTIVIST:
            base *= 1.2
        return base * self.influence_score
    
    def update_opinion(
        self,
        new_opinion: Sentiment,
        step: int,
        influence_source: Optional[str] = None
    ):
        if step not in self.opinion_history:
            self.opinion_history[step] = self.current_opinion
        
        old_value = self.current_opinion.value
        new_value = new_opinion.value
        
        openness_factor = 0.3 + self.personality.openness * 0.7
        trust_factor = 1.0
        
        if influence_source:
            if influence_source == "media":
                trust_factor = self.personality.trust_media
            elif influence_source == "authority":
                trust_factor = self.personality.trust_authority
            elif influence_source == "social":
                trust_factor = self.personality.trust_social_media
        
        weight = openness_factor * trust_factor
        if weight > 1.0:
            weight = 1.0
        
        updated_value = old_value * (1 - weight) + new_value * weight
        updated_value = round(updated_value)
        updated_value = max(-2, min(2, updated_value))
        
        self.current_opinion = Sentiment(updated_value)
        self.interaction_count += 1


@dataclass
class Event:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    title: str = ""
    description: str = ""
    category: EventCategory = EventCategory.NEWS
    sentiment_bias: Sentiment = Sentiment.NEUTRAL
    
    source: str = ""
    source_trust_score: float = 0.5
    
    occurrence_time: datetime = field(default_factory=datetime.now)
    publish_time: datetime = field(default_factory=datetime.now)
    
    reach_estimate: int = 0
    media_coverage: float = 0.5
    
    related_keywords: List[str] = field(default_factory=list)


@dataclass
class OpinionSnapshot:
    step: int
    time: datetime
    
    total_agents: int = 0
    strong_oppose: int = 0
    oppose: int = 0
    neutral: int = 0
    support: int = 0
    strong_support: int = 0
    
    average_opinion: float = 0.0
    opinion_polarization: float = 0.0
    
    engagement_rate: float = 0.0
    spread_rate: float = 0.0
    
    @property
    def sentiment_distribution(self) -> Dict[str, int]:
        return {
            "strong_oppose": self.strong_oppose,
            "oppose": self.oppose,
            "neutral": self.neutral,
            "support": self.support,
            "strong_support": self.strong_support,
        }


@dataclass
class TippingPoint:
    step: int
    time: datetime
    trigger_event: Optional[Event] = None
    description: str = ""
    
    opinion_shift_magnitude: float = 0.0
    affected_agent_count: int = 0
    contagion_score: float = 0.0
    
    confidence: float = 0.0


@dataclass
class SimulationState:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    name: str = ""
    
    start_time: datetime = field(default_factory=datetime.now)
    current_step: int = 0
    max_steps: int = 24
    
    agents: List[Agent] = field(default_factory=list)
    events: List[Event] = field(default_factory=list)
    
    snapshots: List[OpinionSnapshot] = field(default_factory=list)
    detected_tipping_points: List[TippingPoint] = field(default_factory=list)
    
    is_running: bool = False
    is_complete: bool = False
    
    def get_agents_by_role(self) -> Dict[SocialRole, List[Agent]]:
        result = {}
        for agent in self.agents:
            if agent.role not in result:
                result[agent.role] = []
            result[agent.role].append(agent)
        return result
    
    def get_current_sentiment_counts(self) -> Dict[Sentiment, int]:
        counts = {
            Sentiment.STRONG_OPPOSE: 0,
            Sentiment.OPPOSE: 0,
            Sentiment.NEUTRAL: 0,
            Sentiment.SUPPORT: 0,
            Sentiment.STRONG_SUPPORT: 0,
        }
        for agent in self.agents:
            counts[agent.current_opinion] += 1
        return counts
    
    def get_average_opinion(self) -> float:
        if not self.agents:
            return 0.0
        total = sum(agent.current_opinion.value for agent in self.agents)
        return total / len(self.agents)
    
    def get_polarization_score(self) -> float:
        if not self.agents:
            return 0.0
        
        opinions = [agent.current_opinion.value for agent in self.agents]
        extremes = sum(1 for o in opinions if abs(o) >= 1)
        return extremes / len(opinions) if opinions else 0.0
