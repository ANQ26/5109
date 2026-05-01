from typing import List, Dict, Optional, Any, TYPE_CHECKING, Tuple
from dataclasses import dataclass, field
from datetime import datetime
import math
import statistics
import threading

import numpy as np
from scipy import stats

from src.models import (
    Agent,
    Event,
    Sentiment,
    OpinionSnapshot,
    TippingPoint,
    SimulationState,
)
from src.core import (
    TypeValidator,
    ValidationError,
    SeedManager,
    logger,
    safe_execute,
    timed_execution,
)
from config import config

if TYPE_CHECKING:
    from config import TippingPointConfig


class OpinionDynamicsEngine:
    def __init__(
        self,
        seed_manager: Optional[SeedManager] = None,
    ):
        self._seed = seed_manager or SeedManager.get_global()
        self._snapshot_cache: Dict[str, OpinionSnapshot] = {}
        
        logger.info("OpinionDynamicsEngine initialized")
    
    @timed_execution
    def create_snapshot(
        self,
        agents: List[Agent],
        step: int,
        engagement_rate: float = 0.0,
        spread_rate: float = 0.0,
    ) -> OpinionSnapshot:
        agents = TypeValidator.validate_list(
            agents, item_type=Agent, field_name="agents"
        )
        step = TypeValidator.validate_int(step, min_val=0, field_name="step")
        engagement_rate = TypeValidator.validate_float(
            engagement_rate, 0.0, 1.0, "engagement_rate"
        )
        spread_rate = TypeValidator.validate_float(
            spread_rate, 0.0, 1.0, "spread_rate"
        )
        
        sentiment_counts = {
            Sentiment.STRONG_OPPOSE: 0,
            Sentiment.OPPOSE: 0,
            Sentiment.NEUTRAL: 0,
            Sentiment.SUPPORT: 0,
            Sentiment.STRONG_SUPPORT: 0,
        }
        
        for agent in agents:
            sentiment_counts[agent.current_opinion] += 1
        
        total_agents = len(agents)
        
        if total_agents == 0:
            avg_opinion = 0.0
            polarization = 0.0
        else:
            opinion_values = [a.current_opinion.value for a in agents]
            avg_opinion = sum(opinion_values) / total_agents
            polarization = self._calculate_polarization(opinion_values)
        
        snapshot = OpinionSnapshot(
            step=step,
            time=datetime.now(),
            total_agents=total_agents,
            strong_oppose=sentiment_counts[Sentiment.STRONG_OPPOSE],
            oppose=sentiment_counts[Sentiment.OPPOSE],
            neutral=sentiment_counts[Sentiment.NEUTRAL],
            support=sentiment_counts[Sentiment.SUPPORT],
            strong_support=sentiment_counts[Sentiment.STRONG_SUPPORT],
            average_opinion=avg_opinion,
            opinion_polarization=polarization,
            engagement_rate=engagement_rate,
            spread_rate=spread_rate,
        )
        
        cache_key = f"snapshot_{step}_{total_agents}"
        self._snapshot_cache[cache_key] = snapshot
        
        logger.debug(
            f"Created snapshot for step {step}: "
            f"avg_opinion={avg_opinion:.2f}, "
            f"polarization={polarization:.2f}"
        )
        
        return snapshot
    
    def _calculate_polarization(self, opinion_values: List[int]) -> float:
        if len(opinion_values) < 2:
            return 0.0
        
        extreme_count = sum(1 for v in opinion_values if abs(v) >= 1)
        extreme_ratio = extreme_count / len(opinion_values)
        
        try:
            variance = np.var(opinion_values)
            max_variance = 4.0
            variance_ratio = variance / max_variance if max_variance > 0 else 0.0
        except Exception as e:
            logger.warning(f"Error calculating variance: {e}")
            variance_ratio = 0.0
        
        polarization = (extreme_ratio * 0.6 + variance_ratio * 0.4)
        return max(0.0, min(1.0, polarization))
    
    @timed_execution
    def calculate_opinion_shift(
        self,
        snapshot1: OpinionSnapshot,
        snapshot2: OpinionSnapshot,
    ) -> Dict[str, Any]:
        if not isinstance(snapshot1, OpinionSnapshot):
            raise ValidationError(
                f"Expected OpinionSnapshot, got {type(snapshot1).__name__}",
                "snapshot1"
            )
        if not isinstance(snapshot2, OpinionSnapshot):
            raise ValidationError(
                f"Expected OpinionSnapshot, got {type(snapshot2).__name__}",
                "snapshot2"
            )
        
        avg_shift = snapshot2.average_opinion - snapshot1.average_opinion
        polarization_shift = snapshot2.opinion_polarization - snapshot1.opinion_polarization
        
        dist1 = snapshot1.sentiment_distribution
        dist2 = snapshot2.sentiment_distribution
        
        chi_square, p_value = self._chi_square_test(dist1, dist2)
        
        dominant_sentiment_old = self._get_dominant_sentiment(dist1)
        dominant_sentiment_new = self._get_dominant_sentiment(dist2)
        
        sentiment_switch = dominant_sentiment_old != dominant_sentiment_new
        
        result = {
            "average_shift": avg_shift,
            "polarization_shift": polarization_shift,
            "chi_square_statistic": chi_square,
            "p_value": p_value,
            "dominant_sentiment_old": dominant_sentiment_old,
            "dominant_sentiment_new": dominant_sentiment_new,
            "sentiment_switch_occurred": sentiment_switch,
            "is_statistically_significant": p_value < config.tipping_point.significance_level,
        }
        
        logger.debug(
            f"Opinion shift calculated: avg_shift={avg_shift:.2f}, "
            f"p_value={p_value:.4f}, "
            f"significant={result['is_statistically_significant']}"
        )
        
        return result
    
    def _chi_square_test(
        self,
        dist1: Dict[str, int],
        dist2: Dict[str, int],
    ) -> Tuple[float, float]:
        observed = [dist2[k] for k in dist1.keys()]
        expected = [dist1[k] for k in dist1.keys()]
        
        total_observed = sum(observed)
        total_expected = sum(expected)
        
        if total_expected == 0:
            return 0.0, 1.0
        
        scale = total_observed / total_expected
        expected = [e * scale for e in expected]
        
        chi_square = 0.0
        for o, e in zip(observed, expected):
            if e > 0:
                chi_square += (o - e) ** 2 / e
        
        df = len(observed) - 1
        
        try:
            if df <= 0:
                return chi_square, 1.0
            p_value = 1 - stats.chi2.cdf(chi_square, df)
        except Exception as e:
            logger.warning(f"Error calculating chi-square p-value: {e}")
            p_value = 0.0
        
        return chi_square, p_value
    
    def _get_dominant_sentiment(self, distribution: Dict[str, int]) -> str:
        if not distribution:
            return "neutral"
        
        max_count = -1
        dominant = "neutral"
        
        for sentiment, count in distribution.items():
            if count > max_count:
                max_count = count
                dominant = sentiment
        
        return dominant


class InfluenceCalculator:
    def __init__(
        self,
        seed_manager: Optional[SeedManager] = None,
    ):
        self._seed = seed_manager or SeedManager.get_global()
        self._influence_cache: Dict[str, float] = {}
        
        logger.info("InfluenceCalculator initialized")
    
    def calculate_agent_influence(self, agent: Agent, all_agents: List[Agent]) -> float:
        if not isinstance(agent, Agent):
            raise ValidationError(
                f"Expected Agent, got {type(agent).__name__}", "agent"
            )
        
        all_agents = TypeValidator.validate_list(
            all_agents, item_type=Agent, field_name="all_agents"
        )
        
        cache_key = f"inf_{agent.id}_{len(all_agents)}"
        
        if cache_key in self._influence_cache:
            return self._influence_cache[cache_key]
        
        base_influence = agent.get_influence_multiplier()
        
        connection_count = len(agent.social_connections)
        max_possible_connections = len(all_agents) - 1
        
        if max_possible_connections > 0:
            network_factor = connection_count / max_possible_connections
        else:
            network_factor = 0.0
        
        opinion_strength_factor = agent.opinion_strength
        activity_factor = agent.activity_level
        
        combined_influence = (
            base_influence * 0.5
            + network_factor * 0.2
            + opinion_strength_factor * 0.15
            + activity_factor * 0.15
        )
        
        influence = max(0.0, min(1.0, combined_influence))
        self._influence_cache[cache_key] = influence
        
        return influence
    
    def calculate_group_influence(
        self,
        agents: List[Agent],
        all_agents: List[Agent],
    ) -> Dict[str, float]:
        agents = TypeValidator.validate_list(
            agents, item_type=Agent, field_name="agents"
        )
        
        influences = {}
        for agent in agents:
            influences[agent.id] = self.calculate_agent_influence(agent, all_agents)
        
        return influences
    
    def identify_key_influencers(
        self,
        agents: List[Agent],
        top_n: int = 10,
    ) -> List[Tuple[Agent, float]]:
        agents = TypeValidator.validate_list(
            agents, item_type=Agent, field_name="agents"
        )
        top_n = TypeValidator.validate_int(top_n, min_val=1, field_name="top_n")
        
        influences = []
        for agent in agents:
            influence = self.calculate_agent_influence(agent, agents)
            influences.append((agent, influence))
        
        influences.sort(key=lambda x: x[1], reverse=True)
        
        result = influences[:min(top_n, len(influences))]
        
        logger.info(
            f"Identified {len(result)} key influencers "
            f"(top {top_n} requested)"
        )
        
        return result
    
    def clear_cache(self):
        self._influence_cache.clear()
        logger.debug("InfluenceCalculator cache cleared")


class TippingPointDetector:
    def __init__(
        self,
        config: Optional["TippingPointConfig"] = None,
        seed_manager: Optional[SeedManager] = None,
    ):
        self._config = config or config.tipping_point
        self._seed = seed_manager or SeedManager.get_global()
        
        self._detection_cache: Dict[str, Any] = {}
        
        logger.info(
            f"TippingPointDetector initialized with thresholds: "
            f"shift={self._config.opinion_shift_threshold}, "
            f"polarization={self._config.polarization_threshold}"
        )
    
    @timed_execution
    def detect_tipping_point(
        self,
        current_snapshot: OpinionSnapshot,
        previous_snapshots: List[OpinionSnapshot],
        current_step: int,
        recent_events: List[Event] = None,
    ) -> Optional[TippingPoint]:
        if not isinstance(current_snapshot, OpinionSnapshot):
            raise ValidationError(
                f"Expected OpinionSnapshot, got {type(current_snapshot).__name__}",
                "current_snapshot"
            )
        
        previous_snapshots = TypeValidator.validate_list(
            previous_snapshots, item_type=OpinionSnapshot, field_name="previous_snapshots"
        )
        current_step = TypeValidator.validate_int(
            current_step, min_val=0, field_name="current_step"
        )
        
        if len(previous_snapshots) < self._config.minimum_lookback_steps:
            logger.debug(
                f"Not enough previous snapshots ({len(previous_snapshots)} < "
                f"{self._config.minimum_lookback_steps}), skipping detection"
            )
            return None
        
        last_snapshot = previous_snapshots[-1]
        
        opinion_dynamics = OpinionDynamicsEngine()
        shift_metrics = opinion_dynamics.calculate_opinion_shift(
            last_snapshot, current_snapshot
        )
        
        tipping_indicators = []
        
        if abs(shift_metrics["average_shift"]) >= self._config.opinion_shift_threshold:
            tipping_indicators.append({
                "type": "opinion_shift",
                "strength": abs(shift_metrics["average_shift"]),
                "description": f"平均观点发生显著变化: {shift_metrics['average_shift']:.2f}",
            })
        
        if shift_metrics["polarization_shift"] >= self._config.polarization_threshold:
            tipping_indicators.append({
                "type": "polarization_increase",
                "strength": shift_metrics["polarization_shift"],
                "description": f"观点极化显著增加: {shift_metrics['polarization_shift']:.2f}",
            })
        
        if shift_metrics["sentiment_switch_occurred"]:
            tipping_indicators.append({
                "type": "sentiment_switch",
                "strength": 1.0,
                "description": (
                    f"主导情绪发生切换: {shift_metrics['dominant_sentiment_old']} "
                    f"-> {shift_metrics['dominant_sentiment_new']}"
                ),
            })
        
        if self._config.enable_statistical_significance and shift_metrics["is_statistically_significant"]:
            tipping_indicators.append({
                "type": "statistical_significance",
                "strength": 0.8,
                "description": (
                    f"观点分布变化具有统计学显著性 "
                    f"(p={shift_metrics['p_value']:.4f})"
                ),
            })
        
        recent_trend = self._analyze_recent_trend(previous_snapshots, current_snapshot)
        if recent_trend.get("accelerating", False):
            tipping_indicators.append({
                "type": "acceleration",
                "strength": recent_trend.get("acceleration_strength", 0.5),
                "description": "观点传播速度正在加速",
            })
        
        if not tipping_indicators:
            logger.debug(f"No tipping point indicators detected at step {current_step}")
            return None
        
        total_strength = sum(ind["strength"] for ind in tipping_indicators)
        confidence = min(1.0, total_strength / len(tipping_indicators))
        
        combined_description = "; ".join(ind["description"] for ind in tipping_indicators)
        
        trigger_event = None
        if recent_events:
            trigger_event = recent_events[-1] if recent_events else None
        
        affected_count = self._estimate_affected_agents(
            current_snapshot,
            last_snapshot,
        )
        
        tipping_point = TippingPoint(
            step=current_step,
            time=datetime.now(),
            trigger_event=trigger_event,
            description=combined_description,
            opinion_shift_magnitude=shift_metrics["average_shift"],
            affected_agent_count=affected_count,
            contagion_score=confidence * 0.7,
            confidence=confidence,
        )
        
        logger.warning(
            f"Tipping point detected at step {current_step}: "
            f"confidence={confidence:.2f}, "
            f"indicators={len(tipping_indicators)}"
        )
        
        return tipping_point
    
    def _analyze_recent_trend(
        self,
        previous_snapshots: List[OpinionSnapshot],
        current_snapshot: OpinionSnapshot,
    ) -> Dict[str, Any]:
        lookback = self._config.trend_lookback_steps
        
        if len(previous_snapshots) < lookback:
            return {"accelerating": False}
        
        recent = previous_snapshots[-lookback:]
        all_snapshots = recent + [current_snapshot]
        
        shifts = []
        for i in range(len(all_snapshots) - 1):
            s1, s2 = all_snapshots[i], all_snapshots[i + 1]
            shift = abs(s2.average_opinion - s1.average_opinion)
            shifts.append(shift)
        
        if len(shifts) >= 3:
            mid_point = len(shifts) // 2
            first_half = shifts[:mid_point]
            second_half = shifts[mid_point:]
            
            avg_first = sum(first_half) / len(first_half) if first_half else 0
            avg_second = sum(second_half) / len(second_half) if second_half else 0
            
            multiplier = self._config.acceleration_threshold_multiplier
            min_acceleration = self._config.minimum_acceleration_magnitude
            
            if (
                avg_second > avg_first * multiplier
                and avg_second > min_acceleration
            ):
                return {
                    "accelerating": True,
                    "acceleration_strength": min(1.0, avg_second / max(0.1, avg_first)),
                }
        
        return {"accelerating": False}
    
    def _estimate_affected_agents(
        self,
        current: OpinionSnapshot,
        previous: OpinionSnapshot,
    ) -> int:
        current_dist = current.sentiment_distribution
        previous_dist = previous.sentiment_distribution
        
        total_change = 0
        for key in current_dist.keys():
            total_change += abs(current_dist[key] - previous_dist.get(key, 0))
        
        return total_change // 2
    
    def assess_tipping_point_risk(
        self,
        snapshots: List[OpinionSnapshot],
        lookback_steps: int = None,
    ) -> Dict[str, float]:
        snapshots = TypeValidator.validate_list(
            snapshots, item_type=OpinionSnapshot, field_name="snapshots"
        )
        
        if lookback_steps is None:
            lookback_steps = self._config.trend_lookback_steps
        
        if len(snapshots) < 2:
            return {
                "imminent_risk": 0.0,
                "short_term_risk": 0.0,
                "overall_risk_score": 0.0,
                "average_shift_magnitude": 0.0,
                "current_polarization": 0.0,
                "engagement_trend": 0.0,
            }
        
        recent = snapshots[-min(lookback_steps, len(snapshots)):]
        
        opinion_dynamics = OpinionDynamicsEngine()
        shifts = []
        for i in range(len(recent) - 1):
            shift = opinion_dynamics.calculate_opinion_shift(recent[i], recent[i + 1])
            shifts.append(shift)
        
        avg_shift_magnitude = (
            sum(abs(s["average_shift"]) for s in shifts) / len(shifts)
            if shifts else 0.0
        )
        
        latest_polarization = recent[-1].opinion_polarization if recent else 0
        
        engagement_trend = 0.0
        if len(recent) >= 2:
            first_engagement = recent[0].engagement_rate
            last_engagement = recent[-1].engagement_rate
            if first_engagement > 0:
                engagement_trend = (last_engagement - first_engagement) / first_engagement
        
        imminent_risk = min(1.0, avg_shift_magnitude * 2)
        short_term_risk = min(
            1.0,
            latest_polarization * 0.7 + max(0, engagement_trend) * 0.3
        )
        
        overall_risk = (imminent_risk * 0.6 + short_term_risk * 0.4)
        
        risk_assessment = {
            "imminent_risk": imminent_risk,
            "short_term_risk": short_term_risk,
            "overall_risk_score": overall_risk,
            "average_shift_magnitude": avg_shift_magnitude,
            "current_polarization": latest_polarization,
            "engagement_trend": engagement_trend,
        }
        
        logger.debug(f"Risk assessment: overall={overall_risk:.2f}")
        
        return risk_assessment


_opinion_dynamics_instance: Optional[OpinionDynamicsEngine] = None
_influence_calculator_instance: Optional[InfluenceCalculator] = None
_tipping_point_detector_instance: Optional[TippingPointDetector] = None
_instance_lock = threading.Lock()


def get_opinion_dynamics(
    seed_manager: Optional[SeedManager] = None,
) -> OpinionDynamicsEngine:
    global _opinion_dynamics_instance
    
    with _instance_lock:
        if _opinion_dynamics_instance is None:
            _opinion_dynamics_instance = OpinionDynamicsEngine(seed_manager=seed_manager)
        
        return _opinion_dynamics_instance


def get_influence_calculator(
    seed_manager: Optional[SeedManager] = None,
) -> InfluenceCalculator:
    global _influence_calculator_instance
    
    with _instance_lock:
        if _influence_calculator_instance is None:
            _influence_calculator_instance = InfluenceCalculator(seed_manager=seed_manager)
        
        return _influence_calculator_instance


def get_tipping_point_detector(
    config: Optional["TippingPointConfig"] = None,
    seed_manager: Optional[SeedManager] = None,
) -> TippingPointDetector:
    global _tipping_point_detector_instance
    
    with _instance_lock:
        if _tipping_point_detector_instance is None:
            _tipping_point_detector_instance = TippingPointDetector(
                config=config,
                seed_manager=seed_manager,
            )
        
        return _tipping_point_detector_instance


def reset_opinion_engine_caches():
    global _opinion_dynamics_instance, _influence_calculator_instance, _tipping_point_detector_instance
    
    with _instance_lock:
        _opinion_dynamics_instance = None
        _influence_calculator_instance = None
        _tipping_point_detector_instance = None
    
    logger.info("Opinion engine caches reset")


opinion_dynamics: Optional[OpinionDynamicsEngine] = None
influence_calculator: Optional[InfluenceCalculator] = None
tipping_point_detector: Optional[TippingPointDetector] = None
