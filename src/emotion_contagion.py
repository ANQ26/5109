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


class PolarizationType(Enum):
    ASYMMETRIC = "asymmetric"
    SYMMETRIC = "symmetric"
    CENTER_PULL = "center_pull"


@dataclass
class AgentContagionState:
    agent_id: str = ""
    state: ContagionState = ContagionState.SUSCEPTIBLE
    
    sentiment_before: Sentiment = Sentiment.NEUTRAL
    sentiment_after: Sentiment = Sentiment.NEUTRAL
    
    exposure_step: Optional[int] = None
    infection_step: Optional[int] = None
    recovery_step: Optional[int] = None
    
    exposure_source: Optional[str] = None
    exposure_source_type: str = "unknown"
    
    infection_count: int = 0
    re_exposure_count: int = 0
    
    immune_strength: float = 0.0
    
    opinion_intensity: float = 0.5
    
    def __post_init__(self):
        if isinstance(self.state, str):
            self.state = ContagionState(self.state)
        if isinstance(self.sentiment_before, int):
            self.sentiment_before = Sentiment.from_value(self.sentiment_before)
        if isinstance(self.sentiment_after, int):
            self.sentiment_after = Sentiment.from_value(self.sentiment_after)
        
        self.immune_strength = TypeValidator.validate_float(
            self.immune_strength, 0.0, 1.0, "immune_strength"
        )
        self.opinion_intensity = TypeValidator.validate_float(
            self.opinion_intensity, 0.0, 1.0, "opinion_intensity"
        )
        self.infection_count = TypeValidator.validate_int(
            self.infection_count, min_val=0, field_name="infection_count"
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
            "exposure_source": self.exposure_source,
            "exposure_source_type": self.exposure_source_type,
            "infection_count": self.infection_count,
            "re_exposure_count": self.re_exposure_count,
            "immune_strength": self.immune_strength,
            "opinion_intensity": self.opinion_intensity,
        }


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
        }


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
        
        self._agent_states: Dict[str, AgentContagionState] = {}
        self._snapshots: SizedDict = SizedDict(100)
        
        self._current_step: int = 0
        self._total_agents: int = 0
        
        self._transmission_events: SizedDict = SizedDict(5000)
        
        logger.info(
            f"EmotionContagionModel initialized: "
            f"base_infection={self._base_infection_prob}, "
            f"base_recovery={self._base_recovery_prob}"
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
            state = AgentContagionState(
                agent_id=agent.id,
                state=ContagionState.SUSCEPTIBLE,
                sentiment_before=agent.current_opinion,
                sentiment_after=agent.current_opinion,
                immune_strength=self._calculate_base_immunity(agent),
                opinion_intensity=agent.opinion_strength,
            )
            self._agent_states[agent.id] = state
        
        logger.info(f"Initialized {len(self._agent_states)} agent contagion states")
    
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
        
        if sentiment_shift == 0:
            return False
        
        became_infected = False
        
        if listener_state.state == ContagionState.SUSCEPTIBLE:
            infection_prob = self._calculate_infection_probability(
                speaker, listener, speaker_state, influence_score, sentiment_shift
            )
            
            if self._seed.next_float() < infection_prob:
                listener_state.state = ContagionState.EXPOSED
                listener_state.exposure_step = step
                listener_state.exposure_source = speaker.id
                listener_state.exposure_source_type = "social"
                
                listener_state.sentiment_before = listener.current_opinion
                listener_state.sentiment_after = Sentiment.from_value(
                    min(2, max(-2, listener.current_opinion.value + sentiment_shift))
                )
                
                transmission = {
                    "step": step,
                    "from_agent": speaker.id,
                    "to_agent": listener.id,
                    "sentiment_shift": sentiment_shift,
                    "influence_score": influence_score,
                }
                self._transmission_events[f"{step}_{speaker.id}_{listener.id}"] = transmission
                
                logger.debug(
                    f"Agent {listener.name} exposed by {speaker.name} at step {step}, "
                    f"shift={sentiment_shift}"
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
                
                agent_state.sentiment_before = agent.current_opinion
                agent_state.sentiment_after = Sentiment.from_value(
                    min(2, max(-2, agent.current_opinion.value + sentiment_shift))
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
        state_counts = {s.value: 0 for s in ContagionState}
        sentiment_dist = {"-2": 0, "-1": 0, "0": 0, "1": 0, "2": 0}
        infected_by_role = {}
        
        opinions = []
        total_infected = 0
        new_exposures = 0
        new_infections = 0
        new_recoveries = 0
        
        for agent in agents:
            state = self._agent_states.get(agent.id)
            if state:
                state_counts[state.state.value] += 1
                
                if state.state in [ContagionState.INFECTED, ContagionState.EXPOSED]:
                    total_infected += 1
                    role_key = state.agent_id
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
            
            sentiment_key = str(agent.current_opinion.value)
            if sentiment_key in sentiment_dist:
                sentiment_dist[sentiment_key] += 1
            
            opinions.append(agent.current_opinion.value)
        
        total_agents = len(agents)
        infection_rate = total_infected / max(1, total_agents)
        
        avg_sentiment = sum(opinions) / len(opinions) if opinions else 0.0
        
        variance = sum((o - avg_sentiment) ** 2 for o in opinions) / len(opinions) if opinions else 0.0
        std_dev = math.sqrt(variance)
        opinion_dispersion = std_dev / 2.0
        
        polarization_index = self._calculate_polarization_index(opinions)
        polarization_type = self._determine_polarization_type(opinions, avg_sentiment)
        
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
        )
        
        self._snapshots[f"step_{step}"] = snapshot
        self._current_step = step
        
        logger.debug(
            f"Contagion snapshot step {step}: "
            f"infection_rate={infection_rate:.1%}, "
            f"polarization={polarization_index:.2f}"
        )
        
        return snapshot
    
    def _calculate_polarization_index(self, opinions: List[int]) -> float:
        if not opinions:
            return 0.0
        
        n = len(opinions)
        if n < 2:
            return 0.0
        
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
        
        return {
            "state_distribution": state_dist,
            "total_agents": self._total_agents,
            "current_step": self._current_step,
            "snapshot_count": len(self._snapshots),
            "transmission_events": len(self._transmission_events),
            "average_infections_per_agent": (
                sum(s.infection_count for s in self._agent_states.values()) 
                / max(1, len(self._agent_states))
            ),
        }
    
    def get_latest_snapshot(self) -> Optional[ContagionSnapshot]:
        if not self._snapshots:
            return None
        return list(self._snapshots.values())[-1]
    
    def get_all_snapshots(self) -> List[ContagionSnapshot]:
        return list(self._snapshots.values())
    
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
        
        final_state = self.get_state_distribution()
        
        polarization_trend = self.get_polarization_trend()
        
        return {
            "contagion_model_parameters": {
                "base_infection_probability": self._base_infection_prob,
                "base_recovery_probability": self._base_recovery_prob,
                "contagion_amplification_factor": self._contagion_amplification,
            },
            "current_state": latest.to_dict() if latest else {},
            "peak_infection": {
                "rate": peak_infection,
                "step": peak_step,
            },
            "final_state_distribution": final_state,
            "polarization_trend": [
                {"step": s[0], "index": s[1], "type": s[2]}
                for s in polarization_trend
            ],
            "statistics": self.get_contagion_statistics(),
        }
    
    def clear(self):
        self._agent_states.clear()
        self._snapshots.clear()
        self._transmission_events.clear()
        self._current_step = 0
        self._total_agents = 0
        
        logger.info("EmotionContagionModel cleared")


_contagion_model_instance: Optional[EmotionContagionModel] = None
_contagion_lock = __import__('threading').Lock()


def get_emotion_contagion_model(
    seed_manager: Optional[SeedManager] = None,
    **kwargs,
) -> EmotionContagionModel:
    global _contagion_model_instance
    
    with _contagion_lock:
        if _contagion_model_instance is None:
            _contagion_model_instance = EmotionContagionModel(
                seed_manager=seed_manager,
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
