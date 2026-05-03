from enum import Enum
from typing import Optional, List, Dict, Any, TYPE_CHECKING, Generator
from dataclasses import dataclass, field, fields
from datetime import datetime
from collections import OrderedDict
import uuid
import copy

from src.core import (
    TypeValidator,
    ValidationError,
    SeedManager,
    BaseFactory,
    logger,
    safe_execute,
    timed_execution,
)

if TYPE_CHECKING:
    from config import AgentConfig, NetworkConfig, TippingPointConfig


class SocialRole(Enum):
    ORDINARY_CITIZEN = "ordinary_citizen"
    OPINION_LEADER = "opinion_leader"
    MEDIA = "media"
    EXPERT = "expert"
    ACTIVIST = "activist"
    SKEPTIC = "skeptic"
    
    @classmethod
    def from_string(cls, value: str) -> "SocialRole":
        try:
            return cls(value.lower())
        except ValueError:
            logger.warning(f"Unknown social role: {value}, defaulting to ORDINARY_CITIZEN")
            return cls.ORDINARY_CITIZEN
    
    @property
    def display_name(self) -> str:
        names = {
            self.ORDINARY_CITIZEN: "普通市民",
            self.OPINION_LEADER: "意见领袖",
            self.MEDIA: "媒体",
            self.EXPERT: "专家",
            self.ACTIVIST: "活动家",
            self.SKEPTIC: "怀疑论者",
        }
        return names.get(self, self.value)


class Sentiment(Enum):
    STRONG_OPPOSE = -2
    OPPOSE = -1
    NEUTRAL = 0
    SUPPORT = 1
    STRONG_SUPPORT = 2
    
    @classmethod
    def from_value(cls, value: int) -> "Sentiment":
        clamped = max(-2, min(2, int(value)))
        for s in cls:
            if s.value == clamped:
                return s
        return cls.NEUTRAL
    
    @classmethod
    def from_string(cls, value: str) -> "Sentiment":
        mapping = {
            "strong_oppose": cls.STRONG_OPPOSE,
            "strong oppose": cls.STRONG_OPPOSE,
            "强烈反对": cls.STRONG_OPPOSE,
            "oppose": cls.OPPOSE,
            "反对": cls.OPPOSE,
            "neutral": cls.NEUTRAL,
            "中立": cls.NEUTRAL,
            "support": cls.SUPPORT,
            "支持": cls.SUPPORT,
            "strong_support": cls.STRONG_SUPPORT,
            "strong support": cls.STRONG_SUPPORT,
            "强烈支持": cls.STRONG_SUPPORT,
        }
        return mapping.get(value.lower(), cls.NEUTRAL)
    
    @property
    def display_name(self) -> str:
        names = {
            self.STRONG_OPPOSE: "强烈反对",
            self.OPPOSE: "反对",
            self.NEUTRAL: "中立",
            self.SUPPORT: "支持",
            self.STRONG_SUPPORT: "强烈支持",
        }
        return names.get(self, "未知")
    
    @property
    def color_hex(self) -> str:
        colors = {
            self.STRONG_OPPOSE: "#DC2626",
            self.OPPOSE: "#EF4444",
            self.NEUTRAL: "#9CA3AF",
            self.SUPPORT: "#22C55E",
            self.STRONG_SUPPORT: "#16A34A",
        }
        return colors.get(self, "#9CA3AF")


class EventCategory(Enum):
    POLICY = "policy"
    NEWS = "news"
    SOCIAL = "social"
    TECHNOLOGY = "technology"
    ECONOMY = "economy"
    
    @classmethod
    def from_string(cls, value: str) -> "EventCategory":
        try:
            return cls(value.lower())
        except ValueError:
            logger.warning(f"Unknown event category: {value}, defaulting to NEWS")
            return cls.NEWS
    
    @property
    def display_name(self) -> str:
        names = {
            self.POLICY: "政策",
            self.NEWS: "新闻",
            self.SOCIAL: "社会",
            self.TECHNOLOGY: "技术",
            self.ECONOMY: "经济",
        }
        return names.get(self, self.value)


class SizedDict(OrderedDict):
    def __init__(self, max_size: int = 100):
        super().__init__()
        self._max_size = TypeValidator.validate_int(
            max_size, min_val=1, field_name="max_size"
        )
    
    def __setitem__(self, key: Any, value: Any):
        if key in self:
            del self[key]
        elif len(self) >= self._max_size:
            self.popitem(last=False)
        super().__setitem__(key, value)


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
    
    def __post_init__(self):
        self.openness = TypeValidator.validate_float(
            self.openness, 0.0, 1.0, "openness"
        )
        self.conscientiousness = TypeValidator.validate_float(
            self.conscientiousness, 0.0, 1.0, "conscientiousness"
        )
        self.extraversion = TypeValidator.validate_float(
            self.extraversion, 0.0, 1.0, "extraversion"
        )
        self.agreeableness = TypeValidator.validate_float(
            self.agreeableness, 0.0, 1.0, "agreeableness"
        )
        self.neuroticism = TypeValidator.validate_float(
            self.neuroticism, 0.0, 1.0, "neuroticism"
        )
        self.risk_tolerance = TypeValidator.validate_float(
            self.risk_tolerance, 0.0, 1.0, "risk_tolerance"
        )
        self.trust_authority = TypeValidator.validate_float(
            self.trust_authority, 0.0, 1.0, "trust_authority"
        )
        self.trust_media = TypeValidator.validate_float(
            self.trust_media, 0.0, 1.0, "trust_media"
        )
        self.trust_social_media = TypeValidator.validate_float(
            self.trust_social_media, 0.0, 1.0, "trust_social_media"
        )
    
    @classmethod
    def random(cls, seed_manager: Optional[SeedManager] = None) -> "PersonalityProfile":
        seed = seed_manager or SeedManager.get_global()
        
        return cls(
            openness=seed.next_beta(2, 2),
            conscientiousness=seed.next_beta(2, 2),
            extraversion=seed.next_beta(2, 2),
            agreeableness=seed.next_beta(2, 2),
            neuroticism=seed.next_beta(2, 2),
            risk_tolerance=seed.next_beta(2, 2),
            trust_authority=seed.next_beta(2, 2),
            trust_media=seed.next_beta(2, 2),
            trust_social_media=seed.next_beta(2, 2),
        )
    
    @classmethod
    def for_role(
        cls,
        role: SocialRole,
        seed_manager: Optional[SeedManager] = None,
    ) -> "PersonalityProfile":
        base = cls.random(seed_manager)
        
        adjustments = {
            SocialRole.OPINION_LEADER: {
                "extraversion": 0.3,
                "openness": 0.2,
            },
            SocialRole.MEDIA: {
                "extraversion": 0.2,
                "trust_media": 0.3,
            },
            SocialRole.EXPERT: {
                "openness": 0.3,
                "conscientiousness": 0.2,
            },
            SocialRole.ACTIVIST: {
                "extraversion": 0.3,
                "neuroticism": 0.2,
            },
            SocialRole.SKEPTIC: {
                "trust_authority": -0.3,
                "trust_media": -0.3,
            },
        }
        
        if role in adjustments:
            for attr, delta in adjustments[role].items():
                current = getattr(base, attr)
                new_value = max(0.0, min(1.0, current + delta))
                setattr(base, attr, new_value)
        
        return base
    
    def to_dict(self) -> Dict[str, float]:
        return {
            "openness": self.openness,
            "conscientiousness": self.conscientiousness,
            "extraversion": self.extraversion,
            "agreeableness": self.agreeableness,
            "neuroticism": self.neuroticism,
            "risk_tolerance": self.risk_tolerance,
            "trust_authority": self.trust_authority,
            "trust_media": self.trust_media,
            "trust_social_media": self.trust_social_media,
        }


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
    
    opinion_history_max_length: int = 100
    
    _opinion_history: SizedDict = field(default_factory=lambda: SizedDict(100))
    interaction_count: int = 0
    
    def __post_init__(self):
        try:
            if isinstance(self.role, str):
                self.role = SocialRole.from_string(self.role)
            else:
                TypeValidator.validate_dict(
                    {k: getattr(self.role, k) for k in ["value"]},
                    required_keys=["value"],
                    field_name="role",
                )
        except Exception:
            raise ValidationError(f"Invalid role: {self.role}", "role")
        
        if isinstance(self.initial_opinion, (int, str)):
            if isinstance(self.initial_opinion, int):
                self.initial_opinion = Sentiment.from_value(self.initial_opinion)
            else:
                self.initial_opinion = Sentiment.from_string(self.initial_opinion)
        
        if isinstance(self.current_opinion, (int, str)):
            if isinstance(self.current_opinion, int):
                self.current_opinion = Sentiment.from_value(self.current_opinion)
            else:
                self.current_opinion = Sentiment.from_string(self.current_opinion)
        
        self.opinion_strength = TypeValidator.validate_float(
            self.opinion_strength, 0.0, 1.0, "opinion_strength"
        )
        self.influence_score = TypeValidator.validate_float(
            self.influence_score, 0.0, 1.0, "influence_score"
        )
        self.activity_level = TypeValidator.validate_float(
            self.activity_level, 0.0, 1.0, "activity_level"
        )
        
        self.social_connections = TypeValidator.validate_list(
            self.social_connections, item_type=str, field_name="social_connections"
        )
        
        self._opinion_history = SizedDict(self.opinion_history_max_length)
        
        self.name = TypeValidator.validate_string(
            self.name or f"Agent_{self.id[:8]}",
            min_length=1,
            field_name="name",
        )
    
    @property
    def opinion_history(self) -> Dict[int, Sentiment]:
        return dict(self._opinion_history)
    
    def get_influence_multiplier(self, config: Optional["AgentConfig"] = None) -> float:
        from config import config as global_config
        
        cfg = config or global_config.agent
        
        base_multipliers = {
            SocialRole.ORDINARY_CITIZEN: 1.0,
            SocialRole.OPINION_LEADER: 2.0,
            SocialRole.MEDIA: 1.5,
            SocialRole.EXPERT: 1.3,
            SocialRole.ACTIVIST: 1.2,
            SocialRole.SKEPTIC: 1.0,
        }
        
        base = base_multipliers.get(self.role, 1.0)
        multiplied = base * self.influence_score
        
        min_mult = cfg.min_influence_multiplier
        max_mult = cfg.max_influence_multiplier
        
        return max(min_mult, min(max_mult, multiplied))
    
    def update_opinion(
        self,
        new_opinion: Sentiment,
        step: int,
        influence_source: Optional[str] = None,
        config: Optional["AgentConfig"] = None,
    ) -> bool:
        from config import config as global_config
        
        cfg = config or global_config.agent
        
        valid_step = TypeValidator.validate_int(step, min_val=0, field_name="step")
        
        if isinstance(new_opinion, int):
            new_opinion = Sentiment.from_value(new_opinion)
        elif isinstance(new_opinion, str):
            new_opinion = Sentiment.from_string(new_opinion)
        
        if valid_step not in self._opinion_history:
            self._opinion_history[valid_step] = self.current_opinion
        
        old_value = self.current_opinion.value
        new_value = new_opinion.value
        
        if old_value == new_value:
            return False
        
        openness_base = cfg.opinion_openness_base
        openness_scale = cfg.opinion_openness_scale
        openness_factor = openness_base + self.personality.openness * openness_scale
        
        trust_factor = 1.0
        if influence_source:
            if influence_source == "media":
                trust_factor = self.personality.trust_media
            elif influence_source == "authority":
                trust_factor = self.personality.trust_authority
            elif influence_source == "social":
                trust_factor = self.personality.trust_social_media
        
        weight = openness_factor * trust_factor
        weight = max(0.0, min(1.0, weight))
        
        updated_value = old_value * (1 - weight) + new_value * weight
        updated_value = round(updated_value)
        updated_value = max(-2, min(2, updated_value))
        
        updated_sentiment = Sentiment(updated_value)
        
        if updated_sentiment != self.current_opinion:
            self.current_opinion = updated_sentiment
            self.interaction_count += 1
            return True
        
        return False
    
    def to_dict(self, include_history: bool = False) -> Dict[str, Any]:
        result = {
            "id": self.id,
            "name": self.name,
            "role": self.role.value,
            "role_display": self.role.display_name,
            "personality": self.personality.to_dict(),
            "initial_opinion": self.initial_opinion.value,
            "initial_opinion_display": self.initial_opinion.display_name,
            "current_opinion": self.current_opinion.value,
            "current_opinion_display": self.current_opinion.display_name,
            "opinion_strength": self.opinion_strength,
            "influence_score": self.influence_score,
            "activity_level": self.activity_level,
            "social_connections_count": len(self.social_connections),
            "interaction_count": self.interaction_count,
        }
        
        if include_history:
            result["opinion_history"] = {
                step: sentiment.value for step, sentiment in self._opinion_history.items()
            }
        
        return result
    
    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        state["_opinion_history"] = dict(self._opinion_history)
        return state
    
    def __setstate__(self, state: Dict[str, Any]):
        self.__dict__.update(state)
        if isinstance(self._opinion_history, dict):
            history_dict = self._opinion_history
            self._opinion_history = SizedDict(self.opinion_history_max_length)
            for k, v in sorted(history_dict.items()):
                self._opinion_history[k] = v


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
    
    def __post_init__(self):
        self.title = TypeValidator.validate_string(
            self.title, min_length=1, field_name="title"
        )
        self.description = TypeValidator.validate_string(
            self.description or "", field_name="description"
        )
        self.source = TypeValidator.validate_string(
            self.source or "Unknown", min_length=1, field_name="source"
        )
        
        if isinstance(self.category, str):
            self.category = EventCategory.from_string(self.category)
        
        if isinstance(self.sentiment_bias, (int, str)):
            if isinstance(self.sentiment_bias, int):
                self.sentiment_bias = Sentiment.from_value(self.sentiment_bias)
            else:
                self.sentiment_bias = Sentiment.from_string(self.sentiment_bias)
        
        self.source_trust_score = TypeValidator.validate_float(
            self.source_trust_score, 0.0, 1.0, "source_trust_score"
        )
        self.reach_estimate = TypeValidator.validate_int(
            self.reach_estimate, min_val=0, field_name="reach_estimate"
        )
        self.media_coverage = TypeValidator.validate_float(
            self.media_coverage, 0.0, 1.0, "media_coverage"
        )
        
        self.related_keywords = TypeValidator.validate_list(
            self.related_keywords, item_type=str, field_name="related_keywords"
        )
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "category": self.category.value,
            "category_display": self.category.display_name,
            "sentiment_bias": self.sentiment_bias.value,
            "sentiment_bias_display": self.sentiment_bias.display_name,
            "source": self.source,
            "source_trust_score": self.source_trust_score,
            "occurrence_time": self.occurrence_time.isoformat() if self.occurrence_time else None,
            "publish_time": self.publish_time.isoformat() if self.publish_time else None,
            "reach_estimate": self.reach_estimate,
            "media_coverage": self.media_coverage,
            "related_keywords": self.related_keywords,
        }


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
    
    def __post_init__(self):
        self.step = TypeValidator.validate_int(self.step, min_val=0, field_name="step")
        self.total_agents = TypeValidator.validate_int(
            self.total_agents, min_val=0, field_name="total_agents"
        )
        self.strong_oppose = TypeValidator.validate_int(
            self.strong_oppose, min_val=0, field_name="strong_oppose"
        )
        self.oppose = TypeValidator.validate_int(
            self.oppose, min_val=0, field_name="oppose"
        )
        self.neutral = TypeValidator.validate_int(
            self.neutral, min_val=0, field_name="neutral"
        )
        self.support = TypeValidator.validate_int(
            self.support, min_val=0, field_name="support"
        )
        self.strong_support = TypeValidator.validate_int(
            self.strong_support, min_val=0, field_name="strong_support"
        )
        
        self.average_opinion = TypeValidator.validate_float(
            self.average_opinion, -2.0, 2.0, "average_opinion"
        )
        self.opinion_polarization = TypeValidator.validate_float(
            self.opinion_polarization, 0.0, 1.0, "opinion_polarization"
        )
        self.engagement_rate = TypeValidator.validate_float(
            self.engagement_rate, 0.0, 1.0, "engagement_rate"
        )
        self.spread_rate = TypeValidator.validate_float(
            self.spread_rate, 0.0, 1.0, "spread_rate"
        )
    
    @property
    def sentiment_distribution(self) -> Dict[str, int]:
        return {
            "strong_oppose": self.strong_oppose,
            "oppose": self.oppose,
            "neutral": self.neutral,
            "support": self.support,
            "strong_support": self.strong_support,
        }
    
    @property
    def non_neutral_count(self) -> int:
        return self.strong_oppose + self.oppose + self.support + self.strong_support
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "time": self.time.isoformat() if self.time else None,
            "total_agents": self.total_agents,
            "sentiment_distribution": self.sentiment_distribution,
            "average_opinion": self.average_opinion,
            "opinion_polarization": self.opinion_polarization,
            "engagement_rate": self.engagement_rate,
            "spread_rate": self.spread_rate,
            "non_neutral_count": self.non_neutral_count,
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
    
    def __post_init__(self):
        self.step = TypeValidator.validate_int(self.step, min_val=0, field_name="step")
        self.description = TypeValidator.validate_string(
            self.description or "", field_name="description"
        )
        self.opinion_shift_magnitude = TypeValidator.validate_float(
            self.opinion_shift_magnitude, field_name="opinion_shift_magnitude"
        )
        self.affected_agent_count = TypeValidator.validate_int(
            self.affected_agent_count, min_val=0, field_name="affected_agent_count"
        )
        self.contagion_score = TypeValidator.validate_float(
            self.contagion_score, 0.0, 1.0, "contagion_score"
        )
        self.confidence = TypeValidator.validate_float(
            self.confidence, 0.0, 1.0, "confidence"
        )
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "time": self.time.isoformat() if self.time else None,
            "trigger_event_id": self.trigger_event.id if self.trigger_event else None,
            "trigger_event_title": self.trigger_event.title if self.trigger_event else None,
            "description": self.description,
            "opinion_shift_magnitude": self.opinion_shift_magnitude,
            "affected_agent_count": self.affected_agent_count,
            "contagion_score": self.contagion_score,
            "confidence": self.confidence,
        }


@dataclass
class SimulationState:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    name: str = ""
    
    start_time: datetime = field(default_factory=datetime.now)
    current_step: int = 0
    max_steps: int = 24
    
    _agents: List[Agent] = field(default_factory=list)
    _events: List[Event] = field(default_factory=list)
    
    _snapshots: List[OpinionSnapshot] = field(default_factory=list)
    _detected_tipping_points: List[TippingPoint] = field(default_factory=list)
    
    is_running: bool = False
    is_complete: bool = False
    
    _agent_id_map: Dict[str, Agent] = field(default_factory=dict)
    _role_cache: Dict[SocialRole, List[Agent]] = field(default_factory=dict)
    
    def __post_init__(self):
        self.max_steps = TypeValidator.validate_int(
            self.max_steps, min_val=1, field_name="max_steps"
        )
        self.current_step = TypeValidator.validate_int(
            self.current_step, min_val=0, field_name="current_step"
        )
        
        self._agents = TypeValidator.validate_list(
            self._agents, item_type=Agent, field_name="_agents"
        )
        self._events = TypeValidator.validate_list(
            self._events, item_type=Event, field_name="_events"
        )
        self._snapshots = TypeValidator.validate_list(
            self._snapshots, item_type=OpinionSnapshot, field_name="_snapshots"
        )
        self._detected_tipping_points = TypeValidator.validate_list(
            self._detected_tipping_points, item_type=TippingPoint, field_name="_detected_tipping_points"
        )
        
        self._rebuild_caches()
    
    @property
    def agents(self) -> List[Agent]:
        return self._agents
    
    @agents.setter
    def agents(self, value: List[Agent]):
        self._agents = TypeValidator.validate_list(
            value, item_type=Agent, field_name="agents"
        )
        self._rebuild_caches()
    
    @property
    def events(self) -> List[Event]:
        return self._events
    
    @events.setter
    def events(self, value: List[Event]):
        self._events = TypeValidator.validate_list(
            value, item_type=Event, field_name="events"
        )
    
    @property
    def snapshots(self) -> List[OpinionSnapshot]:
        return self._snapshots
    
    @property
    def detected_tipping_points(self) -> List[TippingPoint]:
        return self._detected_tipping_points
    
    def add_agent(self, agent: Agent):
        if not isinstance(agent, Agent):
            raise ValidationError(
                f"Expected Agent, got {type(agent).__name__}", "agent"
            )
        
        self._agents.append(agent)
        self._agent_id_map[agent.id] = agent
        
        if agent.role not in self._role_cache:
            self._role_cache[agent.role] = []
        self._role_cache[agent.role].append(agent)
    
    def add_event(self, event: Event):
        if not isinstance(event, Event):
            raise ValidationError(
                f"Expected Event, got {type(event).__name__}", "event"
            )
        self._events.append(event)
    
    def add_snapshot(self, snapshot: OpinionSnapshot):
        if not isinstance(snapshot, OpinionSnapshot):
            raise ValidationError(
                f"Expected OpinionSnapshot, got {type(snapshot).__name__}", "snapshot"
            )
        self._snapshots.append(snapshot)
    
    def add_tipping_point(self, tipping_point: TippingPoint):
        if not isinstance(tipping_point, TippingPoint):
            raise ValidationError(
                f"Expected TippingPoint, got {type(tipping_point).__name__}", "tipping_point"
            )
        self._detected_tipping_points.append(tipping_point)
    
    def get_agent_by_id(self, agent_id: str) -> Optional[Agent]:
        return self._agent_id_map.get(agent_id)
    
    def get_agents_by_role(self) -> Dict[SocialRole, List[Agent]]:
        return self._role_cache.copy()
    
    def get_agents_of_role(self, role: SocialRole) -> List[Agent]:
        return list(self._role_cache.get(role, []))
    
    def get_current_sentiment_counts(self) -> Dict[Sentiment, int]:
        counts = {
            Sentiment.STRONG_OPPOSE: 0,
            Sentiment.OPPOSE: 0,
            Sentiment.NEUTRAL: 0,
            Sentiment.SUPPORT: 0,
            Sentiment.STRONG_SUPPORT: 0,
        }
        for agent in self._agents:
            counts[agent.current_opinion] += 1
        return counts
    
    def get_average_opinion(self) -> float:
        if not self._agents:
            return 0.0
        total = sum(agent.current_opinion.value for agent in self._agents)
        return total / len(self._agents)
    
    def get_polarization_score(self) -> float:
        if not self._agents:
            return 0.0
        
        opinions = [agent.current_opinion.value for agent in self._agents]
        extremes = sum(1 for o in opinions if abs(o) >= 1)
        return extremes / len(opinions) if opinions else 0.0
    
    def _rebuild_caches(self):
        self._agent_id_map = {agent.id: agent for agent in self._agents}
        
        self._role_cache = {}
        for agent in self._agents:
            if agent.role not in self._role_cache:
                self._role_cache[agent.role] = []
            self._role_cache[agent.role].append(agent)
        
        logger.debug(f"Rebuilt caches for {len(self._agents)} agents")
    
    def to_dict(self, include_agents: bool = False) -> Dict[str, Any]:
        result = {
            "id": self.id,
            "name": self.name,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "current_step": self.current_step,
            "max_steps": self.max_steps,
            "agent_count": len(self._agents),
            "event_count": len(self._events),
            "snapshot_count": len(self._snapshots),
            "tipping_point_count": len(self._detected_tipping_points),
            "is_running": self.is_running,
            "is_complete": self.is_complete,
        }
        
        if include_agents:
            result["agents"] = [agent.to_dict() for agent in self._agents]
        
        return result
