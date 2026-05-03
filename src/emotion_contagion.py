from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import math

from src.models import Agent, Sentiment, SocialRole
from src.core import (
    SeedManager,
    TypeValidator,
    ValidationError,
    logger,
    safe_execute,
    timed_execution,
    SizedDict,
)
from config import config


class ContagionState(Enum):
    SUSCEPTIBLE = "S"
    EXPOSED = "E"
    INFECTED = "I"
    RECOVERED = "R"
    RESISTANT = "V"
    SILENT = "SILENT"


class PolarizationType(Enum):
    ASYMMETRIC = "asymmetric"
    SYMMETRIC = "symmetric"
    CENTER_PULL = "center_pull"


class OpinionCluster:
    def __init__(
        self,
        cluster_id: int,
        sentiment_range: Tuple[int, int],
        label: str = "",
    ):
        self.cluster_id = cluster_id
        self.sentiment_range = sentiment_range
        self.label = label
        self.members: List[str] = []
        self.size: int = 0
        self.avg_opinion_strength: float = 0.5
        self.influence_score: float = 0.0
        self.is_majority: bool = False
        self.is_minority: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "sentiment_range": self.sentiment_range,
            "label": self.label,
            "member_count": len(self.members),
            "size": self.size,
            "avg_opinion_strength": self.avg_opinion_strength,
            "influence_score": self.influence_score,
            "is_majority": self.is_majority,
            "is_minority": self.is_minority,
        }


@dataclass
class AgentContagionState:
    agent_id: str = ""
    state: ContagionState = ContagionState.SUSCEPTIBLE
    
    sentiment_before: Sentiment = Sentiment.NEUTRAL
    sentiment_after: Sentiment = Sentiment.NEUTRAL
    
    exposure_step: Optional[int] = None
    infection_step: Optional[int] = None
    recovery_step: Optional[int] = None
    silent_step: Optional[int] = None
    
    exposure_source: Optional[str] = None
    exposure_source_type: str = "unknown"
    
    infection_count: int = 0
    re_exposure_count: int = 0
    
    immune_strength: float = 0.0
    
    opinion_intensity: float = 0.5
    
    silent_duration: int = 0
    consecutive_silent_steps: int = 0
    
    last_public_opinion: Optional[Sentiment] = None
    true_opinion: Optional[Sentiment] = None
    
    social_pressure_score: float = 0.0
    fear_of_isolation: float = 0.3
    
    polarization_acceleration_factor: float = 1.0
    
    cluster_id: Optional[int] = None
    
    def __post_init__(self):
        if isinstance(self.state, str):
            self.state = ContagionState(self.state)
        if isinstance(self.sentiment_before, int):
            self.sentiment_before = Sentiment.from_value(self.sentiment_before)
        if isinstance(self.sentiment_after, int):
            self.sentiment_after = Sentiment.from_value(self.sentiment_after)
        if self.last_public_opinion and isinstance(self.last_public_opinion, int):
            self.last_public_opinion = Sentiment.from_value(self.last_public_opinion)
        if self.true_opinion and isinstance(self.true_opinion, int):
            self.true_opinion = Sentiment.from_value(self.true_opinion)
        
        self.immune_strength = TypeValidator.validate_float(
            self.immune_strength, 0.0, 1.0, "immune_strength"
        )
        self.opinion_intensity = TypeValidator.validate_float(
            self.opinion_intensity, 0.0, 1.0, "opinion_intensity"
        )
        self.infection_count = TypeValidator.validate_int(
            self.infection_count, min_val=0, field_name="infection_count"
        )
        self.fear_of_isolation = TypeValidator.validate_float(
            self.fear_of_isolation, 0.0, 1.0, "fear_of_isolation"
        )
        self.social_pressure_score = TypeValidator.validate_float(
            self.social_pressure_score, 0.0, 10.0, "social_pressure_score"
        )
        self.polarization_acceleration_factor = TypeValidator.validate_float(
            self.polarization_acceleration_factor, 0.1, 5.0, "polarization_acceleration_factor"
        )
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "state": self.state.value,
            "sentiment_before": self.sentiment_before.value,
            "sentiment_after": self.sentiment_after.value,
            "exposure_step": self.exposure_step,
            "infection_step": self.infection_step,
            "recovery_step": self.recovery_step,
            "silent_step": self.silent_step,
            "exposure_source": self.exposure_source,
            "exposure_source_type": self.exposure_source_type,
            "infection_count": self.infection_count,
            "re_exposure_count": self.re_exposure_count,
            "immune_strength": self.immune_strength,
            "opinion_intensity": self.opinion_intensity,
            "silent_duration": self.silent_duration,
            "consecutive_silent_steps": self.consecutive_silent_steps,
            "last_public_opinion": (
                self.last_public_opinion.value if self.last_public_opinion else None
            ),
            "true_opinion": self.true_opinion.value if self.true_opinion else None,
            "social_pressure_score": self.social_pressure_score,
            "fear_of_isolation": self.fear_of_isolation,
            "polarization_acceleration_factor": self.polarization_acceleration_factor,
            "cluster_id": self.cluster_id,
        }


@dataclass
class SpiralOfSilenceSnapshot:
    step: int = 0
    
    majority_cluster: Optional[OpinionCluster] = None
    minority_clusters: List[OpinionCluster] = field(default_factory=list)
    
    majority_ratio: float = 0.0
    minority_ratio: float = 0.0
    
    silent_agents_count: int = 0
    silent_ratio: float = 0.0
    
    avg_social_pressure: float = 0.0
    max_social_pressure: float = 0.0
    
    cluster_sizes: Dict[int, int] = field(default_factory=dict)
    
    created_at: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "majority_cluster": self.majority_cluster.to_dict() if self.majority_cluster else None,
            "minority_clusters": [c.to_dict() for c in self.minority_clusters],
            "majority_ratio": self.majority_ratio,
            "minority_ratio": self.minority_ratio,
            "silent_agents_count": self.silent_agents_count,
            "silent_ratio": self.silent_ratio,
            "avg_social_pressure": self.avg_social_pressure,
            "max_social_pressure": self.max_social_pressure,
            "cluster_sizes": self.cluster_sizes,
        }


@dataclass
class PolarizationSnapshot:
    step: int = 0
    
    polarization_index: float = 0.0
    polarization_type: Optional[PolarizationType] = None
    
    opinion_dispersion: float = 0.0
    avg_sentiment: float = 0.0
    
    extreme_positive_ratio: float = 0.0
    extreme_negative_ratio: float = 0.0
    neutral_ratio: float = 0.0
    
    acceleration_factor: float = 1.0
    acceleration_trend: str = "stable"
    
    cluster_count: int = 0
    gap_between_clusters: float = 0.0
    
    created_at: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "polarization_index": self.polarization_index,
            "polarization_type": self.polarization_type.value if self.polarization_type else None,
            "opinion_dispersion": self.opinion_dispersion,
            "avg_sentiment": self.avg_sentiment,
            "extreme_positive_ratio": self.extreme_positive_ratio,
            "extreme_negative_ratio": self.extreme_negative_ratio,
            "neutral_ratio": self.neutral_ratio,
            "acceleration_factor": self.acceleration_factor,
            "acceleration_trend": self.acceleration_trend,
            "cluster_count": self.cluster_count,
            "gap_between_clusters": self.gap_between_clusters,
        }


@dataclass
class ContagionVisualization:
    step: int = 0
    
    agent_nodes: List[Dict[str, Any]] = field(default_factory=list)
    transmission_links: List[Dict[str, Any]] = field(default_factory=list)
    
    cluster_groups: Dict[int, List[str]] = field(default_factory=dict)
    
    silent_agent_ids: List[str] = field(default_factory=list)
    infected_agent_ids: List[str] = field(default_factory=list)
    
    cluster_colors: Dict[int, str] = field(default_factory=dict)
    
    created_at: datetime = field(default_factory=datetime.now)


@dataclass
class ContagionSnapshot:
    step: int = 0
    
    state_counts: Dict[str, int] = field(default_factory=dict)
    sentiment_distribution: Dict[str, int] = field(default_factory=dict)
    
    infection_rate: float = 0.0
    recovery_rate: float = 0.0
    r_effective: float = 0.0
    
    polarization_index: float = 0.0
    polarization_type: Optional[PolarizationType] = None
    
    avg_sentiment: float = 0.0
    opinion_dispersion: float = 0.0
    
    infected_by_role: Dict[str, int] = field(default_factory=dict)
    
    new_exposures: int = 0
    new_infections: int = 0
    new_recoveries: int = 0
    
    silent_count: int = 0
    polarization_acceleration: float = 1.0
    
    created_at: datetime = field(default_factory=datetime.now)
    
    def __post_init__(self):
        if self.polarization_type and isinstance(self.polarization_type, str):
            self.polarization_type = PolarizationType(self.polarization_type)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "state_counts": self.state_counts,
            "sentiment_distribution": self.sentiment_distribution,
            "infection_rate": self.infection_rate,
            "recovery_rate": self.recovery_rate,
            "r_effective": self.r_effective,
            "polarization_index": self.polarization_index,
            "polarization_type": self.polarization_type.value if self.polarization_type else None,
            "avg_sentiment": self.avg_sentiment,
            "opinion_dispersion": self.opinion_dispersion,
            "infected_by_role": self.infected_by_role,
            "new_exposures": self.new_exposures,
            "new_infections": self.new_infections,
            "new_recoveries": self.new_recoveries,
            "silent_count": self.silent_count,
            "polarization_acceleration": self.polarization_acceleration,
        }


class SpiralOfSilenceEngine:
    def __init__(
        self,
        seed_manager: Optional[SeedManager] = None,
        silence_threshold: float = 0.7,
        social_pressure_weight: float = 0.5,
        fear_factor: float = 0.3,
    ):
        self._seed = seed_manager or SeedManager.get_global()
        
        self._silence_threshold = TypeValidator.validate_float(
            silence_threshold, 0.0, 1.0, "silence_threshold"
        )
        self._social_pressure_weight = TypeValidator.validate_float(
            social_pressure_weight, 0.0, 1.0, "social_pressure_weight"
        )
        self._fear_factor = TypeValidator.validate_float(
            fear_factor, 0.0, 1.0, "fear_factor"
        )
        
        self._snapshots: SizedDict = SizedDict(50)
        self._current_step: int = 0
        
        logger.info(
            f"SpiralOfSilenceEngine initialized: "
            f"silence_threshold={silence_threshold}, "
            f"social_pressure_weight={social_pressure_weight}"
        )
    
    def _identify_clusters(
        self,
        agent_states: Dict[str, AgentContagionState],
        agents: List[Agent],
    ) -> List[OpinionCluster]:
        clusters = [
            OpinionCluster(0, (-2, -1), "negative"),
            OpinionCluster(1, (0, 0), "neutral"),
            OpinionCluster(2, (1, 2), "positive"),
        ]
        
        agent_map = {a.id: a for a in agents}
        
        for agent_id, state in agent_states.items():
            agent = agent_map.get(agent_id)
            if not agent:
                continue
            
            sentiment = state.sentiment_after.value
            
            for cluster in clusters:
                if cluster.sentiment_range[0] <= sentiment <= cluster.sentiment_range[1]:
                    cluster.members.append(agent_id)
                    cluster.size += 1
                    cluster.avg_opinion_strength = (
                        (cluster.avg_opinion_strength * (cluster.size - 1) + agent.opinion_strength)
                        / cluster.size
                    )
                    cluster.influence_score = (
                        (cluster.influence_score * (cluster.size - 1) + agent.influence_score)
                        / cluster.size
                    )
                    break
        
        total_agents = sum(c.size for c in clusters)
        if total_agents > 0:
            for cluster in clusters:
                cluster_ratio = cluster.size / total_agents
                if cluster_ratio >= 0.5:
                    cluster.is_majority = True
                elif cluster_ratio <= 0.2 and cluster.size > 0:
                    cluster.is_minority = True
        
        return clusters
    
    def calculate_social_pressure(
        self,
        agent_state: AgentContagionState,
        clusters: List[OpinionCluster],
        agent_connections: List[str],
        all_states: Dict[str, AgentContagionState],
    ) -> float:
        if not agent_connections:
            return 0.0
        
        agent_sentiment = agent_state.sentiment_after.value
        
        cluster_id = -1
        for i, cluster in enumerate(clusters):
            if cluster.sentiment_range[0] <= agent_sentiment <= cluster.sentiment_range[1]:
                cluster_id = i
                break
        
        majority_cluster = None
        for cluster in clusters:
            if cluster.is_majority:
                majority_cluster = cluster
                break
        
        if majority_cluster is None:
            return 0.0
        
        in_majority = False
        if (majority_cluster.sentiment_range[0] <= agent_sentiment 
            <= majority_cluster.sentiment_range[1]):
            in_majority = True
        
        if in_majority:
            return 0.0
        
        connection_sentiments = []
        for conn_id in agent_connections:
            conn_state = all_states.get(conn_id)
            if conn_state:
                connection_sentiments.append(conn_state.sentiment_after.value)
        
        if not connection_sentiments:
            return 0.0
        
        majority_range = majority_cluster.sentiment_range
        majority_in_connections = sum(
            1 for s in connection_sentiments
            if majority_range[0] <= s <= majority_range[1]
        )
        majority_ratio_in_connections = majority_in_connections / len(connection_sentiments)
        
        base_pressure = majority_ratio_in_connections
        
        fear_modifier = 0.5 + agent_state.fear_of_isolation * 0.5
        
        opinion_strength_modifier = 0.5 + agent_state.opinion_intensity * 0.5
        
        final_pressure = (
            base_pressure
            * self._social_pressure_weight
            * fear_modifier
            * opinion_strength_modifier
        )
        
        return min(1.0, final_pressure)
    
    def should_become_silent(
        self,
        agent_state: AgentContagionState,
        social_pressure: float,
    ) -> bool:
        if agent_state.state == ContagionState.SILENT:
            return True
        
        if social_pressure >= self._silence_threshold:
            return True
        
        effective_threshold = self._silence_threshold * (1.0 - agent_state.fear_of_isolation * 0.3)
        if social_pressure >= effective_threshold:
            if self._seed.next_float() < agent_state.fear_of_isolation:
                return True
        
        return False
    
    def should_become_vocal(
        self,
        agent_state: AgentContagionState,
        social_pressure: float,
    ) -> bool:
        if agent_state.state != ContagionState.SILENT:
            return True
        
        if social_pressure < self._silence_threshold * 0.5:
            return True
        
        if agent_state.consecutive_silent_steps > 10:
            if self._seed.next_float() < 0.1:
                return True
        
        return False
    
    def process_step(
        self,
        step: int,
        agent_states: Dict[str, AgentContagionState],
        agents: List[Agent],
    ) -> SpiralOfSilenceSnapshot:
        self._current_step = step
        
        clusters = self._identify_clusters(agent_states, agents)
        
        agent_map = {a.id: a for a in agents}
        
        silent_count = 0
        social_pressures: List[float] = []
        
        for agent_id, state in agent_states.items():
            agent = agent_map.get(agent_id)
            if not agent:
                continue
            
            social_pressure = self.calculate_social_pressure(
                state, clusters, agent.social_connections, agent_states
            )
            state.social_pressure_score = social_pressure
            social_pressures.append(social_pressure)
            
            if state.state == ContagionState.SILENT:
                state.consecutive_silent_steps += 1
                state.silent_duration += 1
            else:
                state.consecutive_silent_steps = 0
            
            should_silence = self.should_become_silent(state, social_pressure)
            should_speak = self.should_become_vocal(state, social_pressure)
            
            if should_silence and state.state != ContagionState.SILENT:
                if state.true_opinion is None:
                    state.true_opinion = state.sentiment_after
                
                state.last_public_opinion = Sentiment.NEUTRAL
                state.silent_step = step
                state.state = ContagionState.SILENT
                silent_count += 1
                
                logger.debug(
                    f"Agent {agent.name} became silent at step {step}, "
                    f"pressure={social_pressure:.2f}"
                )
            
            elif not should_silence and state.state == ContagionState.SILENT:
                if should_speak:
                    state.state = ContagionState.RECOVERED
                    state.consecutive_silent_steps = 0
                    
                    logger.debug(
                        f"Agent {agent.name} became vocal again at step {step}"
                    )
        
        majority_cluster = None
        minority_clusters = []
        for cluster in clusters:
            if cluster.is_majority:
                majority_cluster = cluster
            elif cluster.is_minority:
                minority_clusters.append(cluster)
        
        total_agents = len(agent_states)
        silent_count = sum(
            1 for s in agent_states.values() 
            if s.state == ContagionState.SILENT
        )
        
        snapshot = SpiralOfSilenceSnapshot(
            step=step,
            majority_cluster=majority_cluster,
            minority_clusters=minority_clusters,
            majority_ratio=(
                majority_cluster.size / total_agents if majority_cluster else 0.0
            ),
            minority_ratio=(
                sum(c.size for c in minority_clusters) / total_agents 
                if minority_clusters else 0.0
            ),
            silent_agents_count=silent_count,
            silent_ratio=silent_count / max(1, total_agents),
            avg_social_pressure=(
                sum(social_pressures) / len(social_pressures) 
                if social_pressures else 0.0
            ),
            max_social_pressure=max(social_pressures) if social_pressures else 0.0,
            cluster_sizes={c.cluster_id: c.size for c in clusters},
        )
        
        self._snapshots[f"step_{step}"] = snapshot
        
        return snapshot
    
    def get_latest_snapshot(self) -> Optional[SpiralOfSilenceSnapshot]:
        if not self._snapshots:
            return None
        return list(self._snapshots.values())[-1]
    
    def get_all_snapshots(self) -> List[SpiralOfSilenceSnapshot]:
        return list(self._snapshots.values())
    
    def clear(self):
        self._snapshots.clear()
        self._current_step = 0


class PolarizationAccelerationEngine:
    def __init__(
        self,
        seed_manager: Optional[SeedManager] = None,
        base_acceleration: float = 1.0,
        max_acceleration: float = 5.0,
        threshold_for_acceleration: float = 0.3,
        reinforcement_factor: float = 0.15,
    ):
        self._seed = seed_manager or SeedManager.get_global()
        
        self._base_acceleration = TypeValidator.validate_float(
            base_acceleration, 0.5, 2.0, "base_acceleration"
        )
        self._max_acceleration = TypeValidator.validate_float(
            max_acceleration, 1.0, 10.0, "max_acceleration"
        )
        self._threshold_for_acceleration = TypeValidator.validate_float(
            threshold_for_acceleration, 0.1, 0.8, "threshold_for_acceleration"
        )
        self._reinforcement_factor = TypeValidator.validate_float(
            reinforcement_factor, 0.0, 0.5, "reinforcement_factor"
        )
        
        self._snapshots: SizedDict = SizedDict(50)
        self._current_step: int = 0
        self._polarization_history: List[float] = []
        self._acceleration_history: List[float] = []
        
        logger.info(
            f"PolarizationAccelerationEngine initialized: "
            f"max_acceleration={max_acceleration}, "
            f"threshold={threshold_for_acceleration}"
        )
    
    def _calculate_polarization_index(self, opinions: List[int]) -> float:
        if not opinions or len(opinions) < 2:
            return 0.0
        
        n = len(opinions)
        opinions_sorted = sorted(opinions)
        
        mid = n // 2
        lower_half = opinions_sorted[:mid]
        upper_half = opinions_sorted[mid:]
        
        avg_lower = sum(lower_half) / len(lower_half) if lower_half else 0
        avg_upper = sum(upper_half) / len(upper_half) if upper_half else 0
        
        range_diff = avg_upper - avg_lower
        max_possible = 4.0
        
        polarization = abs(range_diff) / max_possible
        
        return min(1.0, max(0.0, polarization))
    
    def _determine_polarization_type(
        self,
        opinions: List[int],
        avg_sentiment: float,
    ) -> Optional[PolarizationType]:
        if not opinions:
            return None
        
        count_neg = sum(1 for o in opinions if o < 0)
        count_zero = sum(1 for o in opinions if o == 0)
        count_pos = sum(1 for o in opinions if o > 0)
        
        total = len(opinions)
        
        if count_neg > total * 0.3 and count_pos > total * 0.3:
            ratio = min(count_neg, count_pos) / max(count_neg, count_pos)
            if ratio > 0.7:
                return PolarizationType.SYMMETRIC
            else:
                return PolarizationType.ASYMMETRIC
        
        if count_zero > total * 0.5:
            return PolarizationType.CENTER_PULL
        
        return None
    
    def _calculate_cluster_gap(
        self,
        opinions: List[int],
    ) -> float:
        if not opinions:
            return 0.0
        
        neg_opinions = [o for o in opinions if o < 0]
        pos_opinions = [o for o in opinions if o > 0]
        
        if not neg_opinions or not pos_opinions:
            return 0.0
        
        avg_neg = sum(neg_opinions) / len(neg_opinions)
        avg_pos = sum(pos_opinions) / len(pos_opinions)
        
        gap = avg_pos - avg_neg
        
        return abs(gap) / 4.0
    
    def calculate_acceleration_factor(
        self,
        polarization_index: float,
        history_window: int = 5,
    ) -> float:
        if polarization_index < self._threshold_for_acceleration:
            return self._base_acceleration
        
        acceleration = self._base_acceleration
        
        excess_polarization = polarization_index - self._threshold_for_acceleration
        acceleration += excess_polarization * 2.0
        
        if len(self._polarization_history) >= 2:
            recent = self._polarization_history[-history_window:]
            if len(recent) >= 2:
                trend = recent[-1] - recent[0]
                if trend > 0:
                    acceleration += trend * 3.0
        
        if len(self._polarization_history) >= 3:
            consecutive_increases = 0
            for i in range(1, min(5, len(self._polarization_history))):
                if self._polarization_history[-i] > self._polarization_history[-i-1]:
                    consecutive_increases += 1
                else:
                    break
            
            if consecutive_increases >= 2:
                acceleration += self._reinforcement_factor * consecutive_increases
        
        return min(self._max_acceleration, max(self._base_acceleration, acceleration))
    
    def _determine_acceleration_trend(self) -> str:
        if len(self._acceleration_history) < 3:
            return "stable"
        
        recent = self._acceleration_history[-5:]
        if len(recent) < 2:
            return "stable"
        
        avg_early = sum(recent[:2]) / 2
        avg_late = sum(recent[-2:]) / 2
        
        diff = avg_late - avg_early
        
        if diff > 0.2:
            return "accelerating"
        elif diff < -0.2:
            return "decelerating"
        else:
            return "stable"
    
    def apply_acceleration_to_transmission(
        self,
        base_probability: float,
        acceleration_factor: float,
        same_opinion: bool = False,
    ) -> float:
        if same_opinion:
            amplified_prob = base_probability * acceleration_factor
        else:
            amplified_prob = base_probability * (2.0 - acceleration_factor)
        
        return min(0.95, max(0.01, amplified_prob))
    
    def process_step(
        self,
        step: int,
        agents: List[Agent],
        agent_states: Dict[str, AgentContagionState],
    ) -> PolarizationSnapshot:
        self._current_step = step
        
        opinions = [a.current_opinion.value for a in agents]
        
        polarization_index = self._calculate_polarization_index(opinions)
        self._polarization_history.append(polarization_index)
        
        if len(self._polarization_history) > 100:
            self._polarization_history = self._polarization_history[-100:]
        
        acceleration_factor = self.calculate_acceleration_factor(polarization_index)
        self._acceleration_history.append(acceleration_factor)
        
        if len(self._acceleration_history) > 100:
            self._acceleration_history = self._acceleration_history[-100:]
        
        avg_sentiment = sum(opinions) / len(opinions) if opinions else 0.0
        
        variance = sum((o - avg_sentiment) ** 2 for o in opinions) / len(opinions) if opinions else 0.0
        std_dev = math.sqrt(variance)
        opinion_dispersion = std_dev / 2.0
        
        total = len(opinions)
        extreme_positive = sum(1 for o in opinions if o == 2)
        extreme_negative = sum(1 for o in opinions if o == -2)
        neutral = sum(1 for o in opinions if o == 0)
        
        cluster_gap = self._calculate_cluster_gap(opinions)
        
        acceleration_trend = self._determine_acceleration_trend()
        
        cluster_count = 0
        if any(o < 0 for o in opinions):
            cluster_count += 1
        if any(o == 0 for o in opinions):
            cluster_count += 1
        if any(o > 0 for o in opinions):
            cluster_count += 1
        
        snapshot = PolarizationSnapshot(
            step=step,
            polarization_index=polarization_index,
            polarization_type=self._determine_polarization_type(opinions, avg_sentiment),
            opinion_dispersion=opinion_dispersion,
            avg_sentiment=avg_sentiment,
            extreme_positive_ratio=extreme_positive / max(1, total),
            extreme_negative_ratio=extreme_negative / max(1, total),
            neutral_ratio=neutral / max(1, total),
            acceleration_factor=acceleration_factor,
            acceleration_trend=acceleration_trend,
            cluster_count=cluster_count,
            gap_between_clusters=cluster_gap,
        )
        
        self._snapshots[f"step_{step}"] = snapshot
        
        return snapshot
    
    def get_latest_snapshot(self) -> Optional[PolarizationSnapshot]:
        if not self._snapshots:
            return None
        return list(self._snapshots.values())[-1]
    
    def get_acceleration_trend(self) -> List[Tuple[int, float, float]]:
        trend = []
        for i, (pol, acc) in enumerate(zip(self._polarization_history, self._acceleration_history)):
            trend.append((i, pol, acc))
        return trend
    
    def clear(self):
        self._snapshots.clear()
        self._polarization_history.clear()
        self._acceleration_history.clear()
        self._current_step = 0


class EmotionContagionModel:
    def __init__(
        self,
        seed_manager: Optional[SeedManager] = None,
        
        base_infection_probability: float = 0.3,
        base_recovery_probability: float = 0.1,
        exposure_to_infection_delay: int = 1,
        infection_to_recovery_delay: int = 3,
        
        role_infectivity_modifiers: Optional[Dict[SocialRole, float]] = None,
        role_susceptibility_modifiers: Optional[Dict[SocialRole, float]] = None,
        
        opinion_strength_factor: float = 0.5,
        connection_density_factor: float = 0.3,
        
        polarization_sensitivity: float = 0.5,
        contagion_amplification_factor: float = 1.2,
        
        enable_spiral_of_silence: bool = True,
        enable_polarization_acceleration: bool = True,
        
        silence_threshold: float = 0.7,
        max_acceleration: float = 5.0,
    ):
        self._seed = seed_manager or SeedManager.get_global()
        
        self._base_infection_prob = TypeValidator.validate_float(
            base_infection_probability, 0.0, 1.0, "base_infection_probability"
        )
        self._base_recovery_prob = TypeValidator.validate_float(
            base_recovery_probability, 0.0, 1.0, "base_recovery_probability"
        )
        self._exposure_delay = TypeValidator.validate_int(
            exposure_to_infection_delay, min_val=0, field_name="exposure_to_infection_delay"
        )
        self._recovery_delay = TypeValidator.validate_int(
            infection_to_recovery_delay, min_val=0, field_name="infection_to_recovery_delay"
        )
        
        self._role_infectivity = role_infectivity_modifiers or self._default_role_infectivity()
        self._role_susceptibility = role_susceptibility_modifiers or self._default_role_susceptibility()
        
        self._opinion_strength_factor = TypeValidator.validate_float(
            opinion_strength_factor, 0.0, 1.0, "opinion_strength_factor"
        )
        self._connection_density_factor = TypeValidator.validate_float(
            connection_density_factor, 0.0, 1.0, "connection_density_factor"
        )
        
        self._polarization_sensitivity = TypeValidator.validate_float(
            polarization_sensitivity, 0.0, 1.0, "polarization_sensitivity"
        )
        self._contagion_amplification = TypeValidator.validate_float(
            contagion_amplification_factor, 0.5, 2.0, "contagion_amplification_factor"
        )
        
        self._enable_spiral_of_silence = enable_spiral_of_silence
        self._enable_polarization_acceleration = enable_polarization_acceleration
        
        if enable_spiral_of_silence:
            self._spiral_engine = SpiralOfSilenceEngine(
                seed_manager=seed_manager,
                silence_threshold=silence_threshold,
            )
        else:
            self._spiral_engine = None
        
        if enable_polarization_acceleration:
            self._polarization_engine = PolarizationAccelerationEngine(
                seed_manager=seed_manager,
                max_acceleration=max_acceleration,
            )
        else:
            self._polarization_engine = None
        
        self._agent_states: Dict[str, AgentContagionState] = {}
        self._snapshots: SizedDict = SizedDict(100)
        
        self._current_step: int = 0
        self._total_agents: int = 0
        
        self._transmission_events: SizedDict = SizedDict(5000)
        self._visualization_history: SizedDict = SizedDict(50)
        
        logger.info(
            f"EmotionContagionModel initialized: "
            f"base_infection={self._base_infection_prob}, "
            f"base_recovery={self._base_recovery_prob}, "
            f"spiral_of_silence={enable_spiral_of_silence}, "
            f"polarization_acceleration={enable_polarization_acceleration}"
        )
    
    def _default_role_infectivity(self) -> Dict[SocialRole, float]:
        return {
            SocialRole.ORDINARY_CITIZEN: 1.0,
            SocialRole.OPINION_LEADER: 2.0,
            SocialRole.MEDIA: 2.5,
            SocialRole.EXPERT: 1.5,
            SocialRole.ACTIVIST: 1.8,
            SocialRole.SKEPTIC: 0.5,
        }
    
    def _default_role_susceptibility(self) -> Dict[SocialRole, float]:
        return {
            SocialRole.ORDINARY_CITIZEN: 1.0,
            SocialRole.OPINION_LEADER: 0.7,
            SocialRole.MEDIA: 0.5,
            SocialRole.EXPERT: 0.6,
            SocialRole.ACTIVIST: 1.2,
            SocialRole.SKEPTIC: 0.3,
        }
    
    @timed_execution
    def initialize_agents(self, agents: List[Agent]):
        agents = TypeValidator.validate_list(
            agents, item_type=Agent, min_length=1, field_name="agents"
        )
        
        self._agent_states.clear()
        self._total_agents = len(agents)
        
        for agent in agents:
            fear_of_isolation = self._calculate_fear_of_isolation(agent)
            
            state = AgentContagionState(
                agent_id=agent.id,
                state=ContagionState.SUSCEPTIBLE,
                sentiment_before=agent.current_opinion,
                sentiment_after=agent.current_opinion,
                immune_strength=self._calculate_base_immunity(agent),
                opinion_intensity=agent.opinion_strength,
                fear_of_isolation=fear_of_isolation,
            )
            self._agent_states[agent.id] = state
        
        logger.info(f"Initialized {len(self._agent_states)} agent contagion states")
    
    def _calculate_fear_of_isolation(self, agent: Agent) -> float:
        role_fear = {
            SocialRole.ORDINARY_CITIZEN: 0.4,
            SocialRole.OPINION_LEADER: 0.2,
            SocialRole.MEDIA: 0.1,
            SocialRole.EXPERT: 0.3,
            SocialRole.ACTIVIST: 0.15,
            SocialRole.SKEPTIC: 0.1,
        }
        
        base_fear = role_fear.get(agent.role, 0.3)
        
        connection_modifier = min(1.0, len(agent.social_connections) * 0.01) * 0.3
        
        final_fear = base_fear + connection_modifier * (0.5 - base_fear)
        
        return min(0.9, max(0.0, final_fear))
    
    def _calculate_base_immunity(self, agent: Agent) -> float:
        role_immunity = {
            SocialRole.ORDINARY_CITIZEN: 0.1,
            SocialRole.OPINION_LEADER: 0.4,
            SocialRole.MEDIA: 0.5,
            SocialRole.EXPERT: 0.45,
            SocialRole.ACTIVIST: 0.2,
            SocialRole.SKEPTIC: 0.7,
        }
        
        base_immune = role_immunity.get(agent.role, 0.1)
        
        opinion_modifier = (1.0 - agent.opinion_strength) * 0.3
        connection_modifier = min(1.0, len(agent.social_connections) * 0.01) * 0.2
        
        final_immune = base_immune + opinion_modifier + connection_modifier
        
        return min(0.9, max(0.0, final_immune))
    
    def _get_acceleration_factor(self) -> float:
        if not self._enable_polarization_acceleration or not self._polarization_engine:
            return 1.0
        
        snapshot = self._polarization_engine.get_latest_snapshot()
        if snapshot:
            return snapshot.acceleration_factor
        
        return 1.0
    
    def _opinions_are_similar(
        self,
        speaker_opinion: Sentiment,
        listener_opinion: Sentiment,
        threshold: int = 1,
    ) -> bool:
        return abs(speaker_opinion.value - listener_opinion.value) <= threshold
    
    @timed_execution
    def process_interaction(
        self,
        speaker: Agent,
        listener: Agent,
        step: int,
        sentiment_shift: int = 0,
        influence_score: float = 0.5,
    ) -> bool:
        speaker_state = self._agent_states.get(speaker.id)
        listener_state = self._agent_states.get(listener.id)
        
        if not speaker_state or not listener_state:
            return False
        
        if speaker_state.state == ContagionState.SILENT:
            if speaker_state.true_opinion:
                effective_speaker_opinion = speaker_state.true_opinion
            else:
                effective_speaker_opinion = speaker_state.sentiment_after
        else:
            effective_speaker_opinion = speaker_state.sentiment_after
        
        if listener_state.state == ContagionState.SILENT:
            if listener_state.true_opinion:
                effective_listener_opinion = listener_state.true_opinion
            else:
                effective_listener_opinion = listener_state.sentiment_after
        else:
            effective_listener_opinion = listener_state.sentiment_after
        
        if sentiment_shift == 0:
            return False
        
        acceleration_factor = self._get_acceleration_factor()
        
        same_opinion = self._opinions_are_similar(
            effective_speaker_opinion,
            effective_listener_opinion,
        )
        
        became_infected = False
        
        if listener_state.state == ContagionState.SUSCEPTIBLE:
            base_prob = self._calculate_infection_probability(
                speaker, listener, speaker_state, influence_score, sentiment_shift
            )
            
            if self._enable_polarization_acceleration and self._polarization_engine:
                final_prob = self._polarization_engine.apply_acceleration_to_transmission(
                    base_prob, acceleration_factor, same_opinion
                )
            else:
                final_prob = base_prob
            
            if self._seed.next_float() < final_prob:
                listener_state.state = ContagionState.EXPOSED
                listener_state.exposure_step = step
                listener_state.exposure_source = speaker.id
                listener_state.exposure_source_type = "social"
                
                listener_state.sentiment_before = effective_listener_opinion
                listener_state.sentiment_after = Sentiment.from_value(
                    min(2, max(-2, effective_listener_opinion.value + sentiment_shift))
                )
                
                listener_state.polarization_acceleration_factor = acceleration_factor
                
                transmission = {
                    "step": step,
                    "from_agent": speaker.id,
                    "to_agent": listener.id,
                    "sentiment_shift": sentiment_shift,
                    "influence_score": influence_score,
                    "acceleration_factor": acceleration_factor,
                    "same_opinion": same_opinion,
                }
                self._transmission_events[f"{step}_{speaker.id}_{listener.id}"] = transmission
                
                logger.debug(
                    f"Agent {listener.name} exposed by {speaker.name} at step {step}, "
                    f"shift={sentiment_shift}, acceleration={acceleration_factor:.2f}"
                )
        
        elif listener_state.state == ContagionState.EXPOSED:
            if step >= listener_state.exposure_step + self._exposure_delay:
                listener_state.state = ContagionState.INFECTED
                listener_state.infection_step = step
                listener_state.infection_count += 1
                became_infected = True
                
                logger.debug(
                    f"Agent {listener.name} became infected at step {step}"
                )
        
        elif listener_state.state == ContagionState.INFECTED:
            if step >= listener_state.infection_step + self._recovery_delay:
                recovery_prob = self._calculate_recovery_probability(listener, listener_state)
                
                if self._seed.next_float() < recovery_prob:
                    listener_state.state = ContagionState.RECOVERED
                    listener_state.recovery_step = step
                    listener_state.immune_strength = min(0.9, listener_state.immune_strength + 0.2)
                    
                    logger.debug(
                        f"Agent {listener.name} recovered at step {step}"
                    )
        
        elif listener_state.state == ContagionState.RECOVERED:
            re_exposure_prob = self._calculate_re_exposure_probability(
                speaker, listener, listener_state, influence_score
            )
            
            if self._seed.next_float() < re_exposure_prob:
                listener_state.re_exposure_count += 1
                
                if self._seed.next_float() < (1.0 - listener_state.immune_strength) * 0.3:
                    listener_state.state = ContagionState.EXPOSED
                    listener_state.exposure_step = step
                    listener_state.exposure_source = speaker.id
                    
                    logger.debug(
                        f"Agent {listener.name} re-exposed at step {step}"
                    )
        
        return became_infected
    
    def _calculate_infection_probability(
        self,
        speaker: Agent,
        listener: Agent,
        speaker_state: AgentContagionState,
        influence_score: float,
        sentiment_shift: int,
    ) -> float:
        base_prob = self._base_infection_prob
        
        speaker_infectivity = self._role_infectivity.get(speaker.role, 1.0)
        listener_susceptibility = self._role_susceptibility.get(listener.role, 1.0)
        
        influence_modifier = 0.5 + influence_score * 0.5
        
        shift_modifier = abs(sentiment_shift) * 0.25
        
        speaker_intensity_modifier = 0.5 + speaker_state.opinion_intensity * 0.5
        
        connection_modifier = 0.7 + min(1.0, len(speaker.social_connections) * 0.02) * 0.3
        
        immune_modifier = 1.0 - speaker_state.immune_strength * 0.5
        
        final_prob = (
            base_prob
            * speaker_infectivity
            * listener_susceptibility
            * influence_modifier
            * (1.0 + shift_modifier)
            * speaker_intensity_modifier
            * connection_modifier
            * immune_modifier
            * self._contagion_amplification
        )
        
        return min(0.95, max(0.01, final_prob))
    
    def _calculate_recovery_probability(
        self,
        agent: Agent,
        state: AgentContagionState,
    ) -> float:
        base_prob = self._base_recovery_prob
        
        role_modifier = {
            SocialRole.ORDINARY_CITIZEN: 1.0,
            SocialRole.OPINION_LEADER: 0.6,
            SocialRole.MEDIA: 0.5,
            SocialRole.EXPERT: 0.7,
            SocialRole.ACTIVIST: 0.4,
            SocialRole.SKEPTIC: 1.5,
        }.get(agent.role, 1.0)
        
        intensity_modifier = 1.0 - state.opinion_intensity * 0.5
        
        final_prob = base_prob * role_modifier * intensity_modifier
        
        return min(0.9, max(0.01, final_prob))
    
    def _calculate_re_exposure_probability(
        self,
        speaker: Agent,
        listener: Agent,
        listener_state: AgentContagionState,
        influence_score: float,
    ) -> float:
        base_prob = self._base_infection_prob * 0.3
        
        immune_modifier = 1.0 - listener_state.immune_strength
        
        influence_modifier = 0.5 + influence_score * 0.5
        
        speaker_infectivity = self._role_infectivity.get(speaker.role, 1.0)
        
        final_prob = (
            base_prob
            * immune_modifier
            * influence_modifier
            * speaker_infectivity
        )
        
        return min(0.5, max(0.01, final_prob))
    
    @timed_execution
    def process_event_exposure(
        self,
        agent: Agent,
        step: int,
        event: Any,
        sentiment_shift: int = 0,
    ) -> bool:
        agent_state = self._agent_states.get(agent.id)
        
        if not agent_state or sentiment_shift == 0:
            return False
        
        if agent_state.state == ContagionState.SILENT:
            pass
        
        if agent_state.state == ContagionState.SUSCEPTIBLE:
            event_exposure_prob = self._base_infection_prob * 1.5
            
            event_modifier = {
                SocialRole.ORDINARY_CITIZEN: 1.2,
                SocialRole.OPINION_LEADER: 0.8,
                SocialRole.MEDIA: 0.6,
                SocialRole.EXPERT: 0.7,
                SocialRole.ACTIVIST: 1.3,
                SocialRole.SKEPTIC: 0.4,
            }.get(agent.role, 1.0)
            
            final_prob = event_exposure_prob * event_modifier * (1.0 - agent_state.immune_strength)
            
            if self._seed.next_float() < final_prob:
                agent_state.state = ContagionState.EXPOSED
                agent_state.exposure_step = step
                agent_state.exposure_source = event.id if hasattr(event, 'id') else "event"
                agent_state.exposure_source_type = "event"
                
                agent_state.sentiment_before = agent_state.sentiment_after
                agent_state.sentiment_after = Sentiment.from_value(
                    min(2, max(-2, agent_state.sentiment_after.value + sentiment_shift))
                )
                
                logger.debug(
                    f"Agent {agent.name} exposed to event at step {step}"
                )
        
        elif agent_state.state == ContagionState.EXPOSED:
            if step >= agent_state.exposure_step + self._exposure_delay:
                agent_state.state = ContagionState.INFECTED
                agent_state.infection_step = step
                agent_state.infection_count += 1
                return True
        
        return False
    
    @timed_execution
    def take_snapshot(self, step: int, agents: List[Agent]) -> ContagionSnapshot:
        if self._enable_spiral_of_silence and self._spiral_engine:
            self._spiral_engine.process_step(step, self._agent_states, agents)
        
        if self._enable_polarization_acceleration and self._polarization_engine:
            pol_snapshot = self._polarization_engine.process_step(
                step, agents, self._agent_states
            )
            polarization_index = pol_snapshot.polarization_index
            polarization_type = pol_snapshot.polarization_type
            acceleration_factor = pol_snapshot.acceleration_factor
        else:
            opinions = [a.current_opinion.value for a in agents]
            polarization_index = self._calculate_polarization_index(opinions)
            polarization_type = self._determine_polarization_type(
                opinions, sum(opinions) / len(opinions) if opinions else 0.0
            )
            acceleration_factor = 1.0
        
        state_counts = {s.value: 0 for s in ContagionState}
        sentiment_dist = {"-2": 0, "-1": 0, "0": 0, "1": 0, "2": 0}
        infected_by_role = {}
        
        opinions = []
        total_infected = 0
        new_exposures = 0
        new_infections = 0
        new_recoveries = 0
        silent_count = 0
        
        for agent in agents:
            state = self._agent_states.get(agent.id)
            if state:
                state_counts[state.state.value] += 1
                
                if state.state == ContagionState.SILENT:
                    silent_count += 1
                
                if state.state in [ContagionState.INFECTED, ContagionState.EXPOSED]:
                    total_infected += 1
                    role_name = agent.role.value
                    if role_name not in infected_by_role:
                        infected_by_role[role_name] = 0
                    infected_by_role[role_name] += 1
                
                if state.exposure_step == step:
                    new_exposures += 1
                if state.infection_step == step:
                    new_infections += 1
                if state.recovery_step == step:
                    new_recoveries += 1
            
            if state and state.state == ContagionState.SILENT and state.true_opinion:
                sentiment_key = str(state.true_opinion.value)
            elif state:
                sentiment_key = str(state.sentiment_after.value)
            else:
                sentiment_key = str(agent.current_opinion.value)
            
            if sentiment_key in sentiment_dist:
                sentiment_dist[sentiment_key] += 1
            
            if state and state.state == ContagionState.SILENT and state.true_opinion:
                opinions.append(state.true_opinion.value)
            elif state:
                opinions.append(state.sentiment_after.value)
            else:
                opinions.append(agent.current_opinion.value)
        
        total_agents = len(agents)
        infection_rate = total_infected / max(1, total_agents)
        
        avg_sentiment = sum(opinions) / len(opinions) if opinions else 0.0
        
        variance = sum((o - avg_sentiment) ** 2 for o in opinions) / len(opinions) if opinions else 0.0
        std_dev = math.sqrt(variance)
        opinion_dispersion = std_dev / 2.0
        
        active_transmissions = [
            t for t in self._transmission_events.values()
            if t["step"] >= step - 2
        ]
        r_effective = 0.0
        if total_infected > 0 and active_transmissions:
            recent_infectors = set(t["from_agent"] for t in active_transmissions)
            r_effective = len(active_transmissions) / max(1, len(recent_infectors))
        
        snapshot = ContagionSnapshot(
            step=step,
            state_counts=state_counts,
            sentiment_distribution=sentiment_dist,
            infection_rate=infection_rate,
            recovery_rate=state_counts.get(ContagionState.RECOVERED.value, 0) / max(1, total_agents),
            r_effective=r_effective,
            polarization_index=polarization_index,
            polarization_type=polarization_type,
            avg_sentiment=avg_sentiment,
            opinion_dispersion=opinion_dispersion,
            infected_by_role=infected_by_role,
            new_exposures=new_exposures,
            new_infections=new_infections,
            new_recoveries=new_recoveries,
            silent_count=silent_count,
            polarization_acceleration=acceleration_factor,
        )
        
        self._snapshots[f"step_{step}"] = snapshot
        self._current_step = step
        
        self._record_visualization(step, agents)
        
        logger.debug(
            f"Contagion snapshot step {step}: "
            f"infection_rate={infection_rate:.1%}, "
            f"polarization={polarization_index:.2f}, "
            f"acceleration={acceleration_factor:.2f}, "
            f"silent={silent_count}"
        )
        
        return snapshot
    
    def _record_visualization(self, step: int, agents: List[Agent]):
        agent_nodes = []
        transmission_links = []
        cluster_groups: Dict[int, List[str]] = {0: [], 1: [], 2: []}
        silent_agent_ids = []
        infected_agent_ids = []
        
        for agent in agents:
            state = self._agent_states.get(agent.id)
            if not state:
                continue
            
            sentiment = state.sentiment_after.value
            if sentiment < 0:
                cluster_id = 0
            elif sentiment == 0:
                cluster_id = 1
            else:
                cluster_id = 2
            
            node_info = {
                "id": agent.id,
                "name": agent.name,
                "role": agent.role.value,
                "role_display": agent.role.display_name,
                "sentiment": sentiment,
                "sentiment_display": state.sentiment_after.display_name,
                "opinion_strength": agent.opinion_strength,
                "influence_score": agent.influence_score,
                "state": state.state.value,
                "cluster_id": cluster_id,
                "social_pressure": state.social_pressure_score,
                "silent_duration": state.silent_duration,
            }
            agent_nodes.append(node_info)
            
            cluster_groups[cluster_id].append(agent.id)
            
            if state.state == ContagionState.SILENT:
                silent_agent_ids.append(agent.id)
            if state.state in [ContagionState.INFECTED, ContagionState.EXPOSED]:
                infected_agent_ids.append(agent.id)
        
        for key, event in list(self._transmission_events.items())[-100:]:
            if event["step"] >= step - 3:
                link_info = {
                    "source": event["from_agent"],
                    "target": event["to_agent"],
                    "value": event["influence_score"],
                    "step": event["step"],
                    "sentiment_shift": event["sentiment_shift"],
                    "acceleration_factor": event.get("acceleration_factor", 1.0),
                }
                transmission_links.append(link_info)
        
        viz = ContagionVisualization(
            step=step,
            agent_nodes=agent_nodes,
            transmission_links=transmission_links,
            cluster_groups=cluster_groups,
            silent_agent_ids=silent_agent_ids,
            infected_agent_ids=infected_agent_ids,
            cluster_colors={
                0: "#ef4444",
                1: "#6b7280",
                2: "#22c55e",
            },
        )
        
        self._visualization_history[f"step_{step}"] = viz
    
    def _calculate_polarization_index(self, opinions: List[int]) -> float:
        if not opinions or len(opinions) < 2:
            return 0.0
        
        n = len(opinions)
        opinions_sorted = sorted(opinions)
        
        mid = n // 2
        lower_half = opinions_sorted[:mid]
        upper_half = opinions_sorted[mid:]
        
        avg_lower = sum(lower_half) / len(lower_half) if lower_half else 0
        avg_upper = sum(upper_half) / len(upper_half) if upper_half else 0
        
        range_diff = avg_upper - avg_lower
        max_possible = 4.0
        
        polarization = abs(range_diff) / max_possible
        
        return min(1.0, max(0.0, polarization))
    
    def _determine_polarization_type(
        self,
        opinions: List[int],
        avg_sentiment: float,
    ) -> Optional[PolarizationType]:
        if not opinions:
            return None
        
        count_neg = sum(1 for o in opinions if o < 0)
        count_zero = sum(1 for o in opinions if o == 0)
        count_pos = sum(1 for o in opinions if o > 0)
        
        total = len(opinions)
        
        if count_neg > total * 0.3 and count_pos > total * 0.3:
            ratio = min(count_neg, count_pos) / max(count_neg, count_pos)
            if ratio > 0.7:
                return PolarizationType.SYMMETRIC
            else:
                return PolarizationType.ASYMMETRIC
        
        if count_zero > total * 0.5:
            return PolarizationType.CENTER_PULL
        
        return None
    
    def get_state_distribution(self) -> Dict[str, float]:
        state_counts = {s.value: 0 for s in ContagionState}
        for state in self._agent_states.values():
            state_counts[state.state.value] += 1
        
        total = max(1, len(self._agent_states))
        return {k: v / total for k, v in state_counts.items()}
    
    def get_contagion_statistics(self) -> Dict[str, Any]:
        state_dist = self.get_state_distribution()
        
        stats = {
            "state_distribution": state_dist,
            "total_agents": self._total_agents,
            "current_step": self._current_step,
            "snapshot_count": len(self._snapshots),
            "transmission_events": len(self._transmission_events),
            "average_infections_per_agent": (
                sum(s.infection_count for s in self._agent_states.values()) 
                / max(1, len(self._agent_states))
            ),
            "spiral_of_silence_enabled": self._enable_spiral_of_silence,
            "polarization_acceleration_enabled": self._enable_polarization_acceleration,
        }
        
        if self._spiral_engine:
            spiral_snapshot = self._spiral_engine.get_latest_snapshot()
            if spiral_snapshot:
                stats["spiral_of_silence"] = spiral_snapshot.to_dict()
        
        if self._polarization_engine:
            pol_snapshot = self._polarization_engine.get_latest_snapshot()
            if pol_snapshot:
                stats["polarization"] = pol_snapshot.to_dict()
        
        return stats
    
    def get_latest_snapshot(self) -> Optional[ContagionSnapshot]:
        if not self._snapshots:
            return None
        return list(self._snapshots.values())[-1]
    
    def get_all_snapshots(self) -> List[ContagionSnapshot]:
        return list(self._snapshots.values())
    
    def get_visualization_data(self, step: Optional[int] = None) -> Optional[ContagionVisualization]:
        if step is not None:
            return self._visualization_history.get(f"step_{step}")
        
        if self._visualization_history:
            return list(self._visualization_history.values())[-1]
        
        return None
    
    def get_combined_visualization(self) -> Dict[str, Any]:
        all_nodes: Dict[str, Dict] = {}
        all_links: List[Dict] = []
        
        for viz in self._visualization_history.values():
            for node in viz.agent_nodes:
                if node["id"] not in all_nodes:
                    all_nodes[node["id"]] = node
                else:
                    if node["state"] in ["I", "EXPOSED"]:
                        all_nodes[node["id"]] = node
            
            for link in viz.transmission_links:
                link_key = f"{link['source']}_{link['target']}_{link['step']}"
                all_links.append(link)
        
        all_links = all_links[-500:]
        
        silent_ids = set()
        infected_ids = set()
        for viz in self._visualization_history.values():
            silent_ids.update(viz.silent_agent_ids)
            infected_ids.update(viz.infected_agent_ids)
        
        return {
            "nodes": list(all_nodes.values()),
            "links": all_links,
            "silent_agent_ids": list(silent_ids),
            "infected_agent_ids": list(infected_ids),
            "total_viz_steps": len(self._visualization_history),
        }
    
    def get_polarization_trend(self) -> List[Tuple[int, float, Optional[str]]]:
        trend = []
        for snapshot in self._snapshots.values():
            trend.append((
                snapshot.step,
                snapshot.polarization_index,
                snapshot.polarization_type.value if snapshot.polarization_type else None,
            ))
        return trend
    
    def generate_contagion_report(self) -> Dict[str, Any]:
        latest = self.get_latest_snapshot()
        
        snapshots = self.get_all_snapshots()
        
        peak_infection = 0.0
        peak_step = 0
        for snap in snapshots:
            if snap.infection_rate > peak_infection:
                peak_infection = snap.infection_rate
                peak_step = snap.step
        
        peak_polarization = 0.0
        peak_pol_step = 0
        for snap in snapshots:
            if snap.polarization_index > peak_polarization:
                peak_polarization = snap.polarization_index
                peak_pol_step = snap.step
        
        final_state = self.get_state_distribution()
        
        polarization_trend = self.get_polarization_trend()
        
        report = {
            "contagion_model_parameters": {
                "base_infection_probability": self._base_infection_prob,
                "base_recovery_probability": self._base_recovery_prob,
                "contagion_amplification_factor": self._contagion_amplification,
                "spiral_of_silence_enabled": self._enable_spiral_of_silence,
                "polarization_acceleration_enabled": self._enable_polarization_acceleration,
            },
            "current_state": latest.to_dict() if latest else {},
            "peak_infection": {
                "rate": peak_infection,
                "step": peak_step,
            },
            "peak_polarization": {
                "index": peak_polarization,
                "step": peak_pol_step,
            },
            "final_state_distribution": final_state,
            "polarization_trend": [
                {"step": s[0], "index": s[1], "type": s[2]}
                for s in polarization_trend
            ],
            "statistics": self.get_contagion_statistics(),
            "visualization": self.get_combined_visualization(),
        }
        
        if self._spiral_engine:
            spiral_snapshots = self._spiral_engine.get_all_snapshots()
            report["spiral_of_silence_history"] = [
                s.to_dict() for s in spiral_snapshots
            ]
        
        if self._polarization_engine:
            report["polarization_acceleration_history"] = [
                {"step": t[0], "polarization": t[1], "acceleration": t[2]}
                for t in self._polarization_engine.get_acceleration_trend()
            ]
        
        return report
    
    def clear(self):
        self._agent_states.clear()
        self._snapshots.clear()
        self._transmission_events.clear()
        self._visualization_history.clear()
        self._current_step = 0
        self._total_agents = 0
        
        if self._spiral_engine:
            self._spiral_engine.clear()
        
        if self._polarization_engine:
            self._polarization_engine.clear()
        
        logger.info("EmotionContagionModel cleared")


_contagion_model_instance: Optional[EmotionContagionModel] = None
_contagion_lock = __import__('threading').Lock()


def get_emotion_contagion_model(
    seed_manager: Optional[SeedManager] = None,
    enable_spiral_of_silence: bool = True,
    enable_polarization_acceleration: bool = True,
    **kwargs,
) -> EmotionContagionModel:
    global _contagion_model_instance
    
    with _contagion_lock:
        if _contagion_model_instance is None:
            _contagion_model_instance = EmotionContagionModel(
                seed_manager=seed_manager,
                enable_spiral_of_silence=enable_spiral_of_silence,
                enable_polarization_acceleration=enable_polarization_acceleration,
                **kwargs,
            )
        
        return _contagion_model_instance


def reset_emotion_contagion_model():
    global _contagion_model_instance
    
    with _contagion_lock:
        if _contagion_model_instance:
            _contagion_model_instance.clear()
        _contagion_model_instance = None
    
    logger.info("EmotionContagionModel reset")
