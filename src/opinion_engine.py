from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
import math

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


class OpinionDynamicsEngine:
    def __init__(self, decay_rate: float = 0.05, contagion_rate: float = 0.15):
        self.decay_rate = decay_rate
        self.contagion_rate = contagion_rate
    
    def create_snapshot(
        self,
        agents: List[Agent],
        step: int,
        engagement_rate: float = 0.0,
        spread_rate: float = 0.0,
    ) -> OpinionSnapshot:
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
        
        return OpinionSnapshot(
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
    
    def _calculate_polarization(self, opinion_values: List[int]) -> float:
        if len(opinion_values) < 2:
            return 0.0
        
        extreme_count = sum(1 for v in opinion_values if abs(v) >= 1)
        extreme_ratio = extreme_count / len(opinion_values)
        
        variance = np.var(opinion_values)
        max_variance = 4.0
        
        variance_ratio = variance / max_variance
        
        polarization = (extreme_ratio * 0.6 + variance_ratio * 0.4)
        return min(1.0, max(0.0, polarization))
    
    def calculate_opinion_shift(
        self,
        snapshot1: OpinionSnapshot,
        snapshot2: OpinionSnapshot,
    ) -> Dict:
        avg_shift = snapshot2.average_opinion - snapshot1.average_opinion
        polarization_shift = snapshot2.opinion_polarization - snapshot1.opinion_polarization
        
        dist1 = snapshot1.sentiment_distribution
        dist2 = snapshot2.sentiment_distribution
        
        chi_square, p_value = self._chi_square_test(dist1, dist2)
        
        dominant_sentiment_old = self._get_dominant_sentiment(dist1)
        dominant_sentiment_new = self._get_dominant_sentiment(dist2)
        
        sentiment_switch = dominant_sentiment_old != dominant_sentiment_new
        
        return {
            "average_shift": avg_shift,
            "polarization_shift": polarization_shift,
            "chi_square_statistic": chi_square,
            "p_value": p_value,
            "dominant_sentiment_old": dominant_sentiment_old,
            "dominant_sentiment_new": dominant_sentiment_new,
            "sentiment_switch_occurred": sentiment_switch,
            "is_statistically_significant": p_value < 0.05,
        }
    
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
            p_value = 1 - stats.chi2.cdf(chi_square, df)
        except Exception:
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
    def __init__(self):
        pass
    
    def calculate_agent_influence(self, agent: Agent, all_agents: List[Agent]) -> float:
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
        
        return min(1.0, max(0.0, combined_influence))
    
    def calculate_group_influence(
        self,
        agents: List[Agent],
        all_agents: List[Agent],
    ) -> Dict[str, float]:
        influences = {}
        for agent in agents:
            influences[agent.id] = self.calculate_agent_influence(agent, all_agents)
        return influences
    
    def identify_key_influencers(
        self,
        agents: List[Agent],
        top_n: int = 10,
    ) -> List[Tuple[Agent, float]]:
        influences = []
        for agent in agents:
            influence = self.calculate_agent_influence(agent, agents)
            influences.append((agent, influence))
        
        influences.sort(key=lambda x: x[1], reverse=True)
        return influences[:min(top_n, len(influences))]


class TippingPointDetector:
    def __init__(
        self,
        shift_threshold: float = 0.5,
        polarization_threshold: float = 0.3,
        contagion_threshold: float = 0.4,
    ):
        self.shift_threshold = shift_threshold
        self.polarization_threshold = polarization_threshold
        self.contagion_threshold = contagion_threshold
    
    def detect_tipping_point(
        self,
        current_snapshot: OpinionSnapshot,
        previous_snapshots: List[OpinionSnapshot],
        current_step: int,
        recent_events: List[Event] = None,
    ) -> Optional[TippingPoint]:
        if len(previous_snapshots) < 2:
            return None
        
        last_snapshot = previous_snapshots[-1]
        
        opinion_dynamics = OpinionDynamicsEngine()
        shift_metrics = opinion_dynamics.calculate_opinion_shift(last_snapshot, current_snapshot)
        
        tipping_indicators = []
        
        if abs(shift_metrics["average_shift"]) >= self.shift_threshold:
            tipping_indicators.append({
                "type": "opinion_shift",
                "strength": abs(shift_metrics["average_shift"]),
                "description": f"平均观点发生显著变化: {shift_metrics['average_shift']:.2f}",
            })
        
        if shift_metrics["polarization_shift"] >= self.polarization_threshold:
            tipping_indicators.append({
                "type": "polarization_increase",
                "strength": shift_metrics["polarization_shift"],
                "description": f"观点极化显著增加: {shift_metrics['polarization_shift']:.2f}",
            })
        
        if shift_metrics["sentiment_switch_occurred"]:
            tipping_indicators.append({
                "type": "sentiment_switch",
                "strength": 1.0,
                "description": f"主导情绪发生切换: {shift_metrics['dominant_sentiment_old']} -> {shift_metrics['dominant_sentiment_new']}",
            })
        
        if shift_metrics["is_statistically_significant"]:
            tipping_indicators.append({
                "type": "statistical_significance",
                "strength": 0.8,
                "description": f"观点分布变化具有统计学显著性 (p={shift_metrics['p_value']:.4f})",
            })
        
        recent_trend = self._analyze_recent_trend(previous_snapshots, current_snapshot)
        if recent_trend.get("accelerating", False):
            tipping_indicators.append({
                "type": "acceleration",
                "strength": recent_trend.get("acceleration_strength", 0.5),
                "description": "观点传播速度正在加速",
            })
        
        if not tipping_indicators:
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
        
        return TippingPoint(
            step=current_step,
            time=datetime.now(),
            trigger_event=trigger_event,
            description=combined_description,
            opinion_shift_magnitude=shift_metrics["average_shift"],
            affected_agent_count=affected_count,
            contagion_score=confidence * 0.7,
            confidence=confidence,
        )
    
    def _analyze_recent_trend(
        self,
        previous_snapshots: List[OpinionSnapshot],
        current_snapshot: OpinionSnapshot,
    ) -> Dict:
        if len(previous_snapshots) < 3:
            return {"accelerating": False}
        
        recent = previous_snapshots[-3:]
        all_snapshots = recent + [current_snapshot]
        
        shifts = []
        for i in range(len(all_snapshots) - 1):
            s1, s2 = all_snapshots[i], all_snapshots[i + 1]
            shift = abs(s2.average_opinion - s1.average_opinion)
            shifts.append(shift)
        
        if len(shifts) >= 3:
            first_half = shifts[:len(shifts) // 2]
            second_half = shifts[len(shifts) // 2:]
            
            avg_first = sum(first_half) / len(first_half) if first_half else 0
            avg_second = sum(second_half) / len(second_half) if second_half else 0
            
            if avg_second > avg_first * 1.5 and avg_second > 0.1:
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
        lookback_steps: int = 5,
    ) -> Dict[str, float]:
        if len(snapshots) < 2:
            return {
                "imminent_risk": 0.0,
                "short_term_risk": 0.0,
                "overall_risk_score": 0.0,
            }
        
        recent = snapshots[-min(lookback_steps, len(snapshots)):]
        
        opinion_dynamics = OpinionDynamicsEngine()
        shifts = []
        for i in range(len(recent) - 1):
            shift = opinion_dynamics.calculate_opinion_shift(recent[i], recent[i + 1])
            shifts.append(shift)
        
        avg_shift_magnitude = sum(abs(s["average_shift"]) for s in shifts) / len(shifts) if shifts else 0
        
        latest_polarization = recent[-1].opinion_polarization if recent else 0
        
        engagement_trend = 0.0
        if len(recent) >= 2:
            first_engagement = recent[0].engagement_rate
            last_engagement = recent[-1].engagement_rate
            if first_engagement > 0:
                engagement_trend = (last_engagement - first_engagement) / first_engagement
        
        imminent_risk = min(1.0, avg_shift_magnitude * 2)
        short_term_risk = min(1.0, latest_polarization * 0.7 + max(0, engagement_trend) * 0.3)
        
        overall_risk = (imminent_risk * 0.6 + short_term_risk * 0.4)
        
        return {
            "imminent_risk": imminent_risk,
            "short_term_risk": short_term_risk,
            "overall_risk_score": overall_risk,
            "average_shift_magnitude": avg_shift_magnitude,
            "current_polarization": latest_polarization,
            "engagement_trend": engagement_trend,
        }


opinion_dynamics = OpinionDynamicsEngine()
influence_calculator = InfluenceCalculator()
tipping_point_detector = TippingPointDetector()
