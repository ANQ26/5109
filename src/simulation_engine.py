from typing import List, Dict, Optional, Generator, Any, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import copy

from src.models import (
    Agent,
    Event,
    SimulationState,
    OpinionSnapshot,
    TippingPoint,
    Sentiment,
)
from src.agent_system import (
    AgentFactory,
    SocialNetworkBuilder,
    AgentInteractionEngine,
)
from src.opinion_engine import (
    opinion_dynamics,
    influence_calculator,
    tipping_point_detector,
)
from src.data_collector import mock_event_generator
from src.llm_service import llm_service
from config import config


@dataclass
class SimulationResult:
    state: SimulationState
    snapshots: List[OpinionSnapshot]
    tipping_points: List[TippingPoint]
    interactions: List[Dict]
    key_influencers: List[Dict]
    final_summary: Dict


@dataclass
class SimulationStepResult:
    step: int
    snapshot: OpinionSnapshot
    events_processed: int
    interactions_count: int
    new_tipping_point: Optional[TippingPoint] = None
    engagement_rate: float = 0.0
    spread_rate: float = 0.0


class SimulationEngine:
    def __init__(
        self,
        num_agents: int = 30,
        max_steps: int = 24,
        time_step_minutes: int = 60,
    ):
        self.num_agents = num_agents
        self.max_steps = max_steps
        self.time_step_minutes = time_step_minutes
        
        self.state: Optional[SimulationState] = None
        self.agents: List[Agent] = []
        self.events: List[Event] = []
        
        self.interaction_engine: Optional[AgentInteractionEngine] = None
        
        self._step_results: List[SimulationStepResult] = []
        self._all_interactions: List[Dict] = []
        
        self._callback: Optional[Callable[[SimulationStepResult], None]] = None
        self._should_stop: bool = False
    
    def setup(
        self,
        initial_events: Optional[List[Event]] = None,
        custom_agents: Optional[List[Agent]] = None,
    ) -> SimulationState:
        if custom_agents:
            self.agents = copy.deepcopy(custom_agents)
        else:
            self.agents = AgentFactory.create_agents(count=self.num_agents)
        
        network_builder = SocialNetworkBuilder(self.agents)
        network_builder.build_network()
        
        if initial_events:
            self.events = copy.deepcopy(initial_events)
        else:
            self.events = mock_event_generator.generate_events(count=2)
        
        self.interaction_engine = AgentInteractionEngine(self.agents)
        
        self.state = SimulationState(
            name=f"Simulation_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            start_time=datetime.now(),
            current_step=0,
            max_steps=self.max_steps,
            agents=self.agents,
            events=self.events,
            snapshots=[],
            detected_tipping_points=[],
            is_running=True,
            is_complete=False,
        )
        
        initial_snapshot = opinion_dynamics.create_snapshot(
            self.agents,
            step=0,
            engagement_rate=0.0,
            spread_rate=0.0,
        )
        self.state.snapshots.append(initial_snapshot)
        
        return self.state
    
    def set_progress_callback(
        self,
        callback: Callable[[SimulationStepResult], None]
    ):
        self._callback = callback
    
    def run_step(self) -> SimulationStepResult:
        if self.state is None or not self.state.is_running:
            raise RuntimeError("Simulation not initialized or not running")
        
        self.state.current_step += 1
        step = self.state.current_step
        
        events_processed = 0
        if step <= len(self.events):
            event_index = step - 1
            if event_index < len(self.events):
                event = self.events[event_index]
                if self.interaction_engine:
                    exposed = self.interaction_engine.process_event_exposure(
                        event,
                        step,
                    )
                    events_processed = 1
        
        interactions = []
        if self.interaction_engine:
            interactions = self.interaction_engine.process_social_interactions(
                step=step,
                topic=self._get_current_topic(),
            )
            self._all_interactions.extend(interactions)
        
        engagement_rate = len(interactions) / max(1, len(self.agents))
        spread_rate = self._calculate_spread_rate(step)
        
        snapshot = opinion_dynamics.create_snapshot(
            self.agents,
            step=step,
            engagement_rate=engagement_rate,
            spread_rate=spread_rate,
        )
        self.state.snapshots.append(snapshot)
        
        new_tipping_point = None
        if step >= 2:
            new_tipping_point = tipping_point_detector.detect_tipping_point(
                current_snapshot=snapshot,
                previous_snapshots=self.state.snapshots[:-1],
                current_step=step,
                recent_events=self.events[:step] if step <= len(self.events) else self.events,
            )
            
            if new_tipping_point:
                self.state.detected_tipping_points.append(new_tipping_point)
        
        step_result = SimulationStepResult(
            step=step,
            snapshot=snapshot,
            events_processed=events_processed,
            interactions_count=len(interactions),
            new_tipping_point=new_tipping_point,
            engagement_rate=engagement_rate,
            spread_rate=spread_rate,
        )
        
        self._step_results.append(step_result)
        
        if step >= self.max_steps:
            self.state.is_running = False
            self.state.is_complete = True
        
        if self._callback:
            self._callback(step_result)
        
        return step_result
    
    def run(
        self,
        yield_steps: bool = False,
    ) -> Optional[Generator[SimulationStepResult, None, SimulationResult]]:
        if self.state is None:
            self.setup()
        
        if yield_steps:
            return self._run_generator()
        else:
            return self._run_to_completion()
    
    def _run_generator(self) -> Generator[SimulationStepResult, None, SimulationResult]:
        while self.state and self.state.is_running and not self._should_stop:
            yield self.run_step()
        
        return self.get_result()
    
    def _run_to_completion(self) -> SimulationResult:
        while self.state and self.state.is_running and not self._should_stop:
            self.run_step()
        
        return self.get_result()
    
    def stop(self):
        self._should_stop = True
        if self.state:
            self.state.is_running = False
    
    def add_event(self, event: Event):
        if event not in self.events:
            self.events.append(event)
            if self.state:
                self.state.events = self.events
    
    def get_result(self) -> SimulationResult:
        if self.state is None:
            raise RuntimeError("Simulation not run yet")
        
        key_influencers_raw = influence_calculator.identify_key_influencers(
            self.agents,
            top_n=10,
        )
        
        key_influencers = [
            {
                "agent_id": agent.id,
                "agent_name": agent.name,
                "role": agent.role.value,
                "influence_score": score,
                "current_opinion": agent.current_opinion.value,
                "connection_count": len(agent.social_connections),
            }
            for agent, score in key_influencers_raw
        ]
        
        final_snapshot = self.state.snapshots[-1] if self.state.snapshots else None
        
        risk_assessment = tipping_point_detector.assess_tipping_point_risk(
            self.state.snapshots,
        )
        
        final_summary = {
            "total_steps": self.state.current_step,
            "total_agents": len(self.agents),
            "total_events": len(self.events),
            "total_interactions": len(self._all_interactions),
            "detected_tipping_points": len(self.state.detected_tipping_points),
            "final_average_opinion": final_snapshot.average_opinion if final_snapshot else 0,
            "final_polarization": final_snapshot.opinion_polarization if final_snapshot else 0,
            "tipping_point_risk": risk_assessment,
            "sentiment_distribution": (
                final_snapshot.sentiment_distribution if final_snapshot else {}
            ),
        }
        
        return SimulationResult(
            state=self.state,
            snapshots=self.state.snapshots,
            tipping_points=self.state.detected_tipping_points,
            interactions=self._all_interactions,
            key_influencers=key_influencers,
            final_summary=final_summary,
        )
    
    def _get_current_topic(self) -> str:
        if self.events and len(self.events) > 0:
            step = self.state.current_step if self.state else 0
            event_index = min(step, len(self.events) - 1)
            return self.events[event_index].title
        return "current social issue"
    
    def _calculate_spread_rate(self, step: int) -> float:
        if step < 2 or self.state is None:
            return 0.0
        
        if len(self.state.snapshots) < 2:
            return 0.0
        
        prev = self.state.snapshots[-2]
        curr = self.state.snapshots[-1]
        
        prev_non_neutral = prev.total_agents - prev.neutral
        curr_non_neutral = curr.total_agents - curr.neutral
        
        if prev_non_neutral == 0:
            return 1.0 if curr_non_neutral > 0 else 0.0
        
        spread_rate = (curr_non_neutral - prev_non_neutral) / prev_non_neutral
        return max(0.0, min(1.0, spread_rate + 0.5))


def run_simulation(
    num_agents: int = 30,
    max_steps: int = 24,
    events: Optional[List[Event]] = None,
    progress_callback: Optional[Callable] = None,
) -> SimulationResult:
    engine = SimulationEngine(
        num_agents=num_agents,
        max_steps=max_steps,
    )
    
    engine.setup(initial_events=events)
    
    if progress_callback:
        engine.set_progress_callback(progress_callback)
    
    return engine._run_to_completion()
