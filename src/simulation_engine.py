from typing import List, Dict, Optional, Generator, Any, Callable, Tuple, TYPE_CHECKING
from dataclasses import dataclass, field
from datetime import datetime
import threading
import copy
import asyncio

from src.models import (
    Agent,
    Event,
    SimulationState,
    OpinionSnapshot,
    TippingPoint,
    Sentiment,
    SizedDict,
)
from src.core import (
    BaseFactory,
    SeedManager,
    TypeValidator,
    ValidationError,
    logger,
    safe_execute,
    timed_execution,
    SimulationContext,
)
from src.agent_system import (
    AgentFactory,
    SocialNetworkBuilder,
    AgentInteractionEngine,
)
from src.opinion_engine import (
    OpinionDynamicsEngine,
    InfluenceCalculator,
    TippingPointDetector,
)
from src.data_collector import mock_event_generator
from src.llm_service import get_llm_service, BaseLLMService
from src.propagation_tracker import (
    PropagationTracker,
    PropagatorType,
    get_propagation_tracker,
)
from src.event_coupling import (
    EventCouplingEngine,
    get_event_coupling_engine,
    CoupledEvent,
    EventPriority,
)
from src.emotion_contagion import (
    EmotionContagionModel,
    get_emotion_contagion_model,
    ContagionState,
)
from config import config

if TYPE_CHECKING:
    from config import SimulationConfig
    from src.propagation_tracker import PropagationPath
    from src.emotion_contagion import ContagionSnapshot


@dataclass
class EnhancedSimulationResult:
    base_result: SimulationResult
    
    propagation_paths: List["PropagationPath"] = field(default_factory=list)
    contagion_snapshots: List["ContagionSnapshot"] = field(default_factory=list)
    
    coupling_summary: Dict[str, Any] = field(default_factory=dict)
    
    tipping_point_traces: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    
    polarization_trend: List[Tuple[int, float, Optional[str]]] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        result = self.base_result.final_summary.copy()
        result["enhanced"] = {
            "propagation_path_count": len(self.propagation_paths),
            "contagion_snapshot_count": len(self.contagion_snapshots),
            "has_coupling_data": len(self.coupling_summary) > 0,
            "tipping_point_trace_count": len(self.tipping_point_traces),
            "polarization_trend_length": len(self.polarization_trend),
        }
        
        if self.polarization_trend:
            result["enhanced"]["final_polarization_index"] = self.polarization_trend[-1][1]
        
        return result


@dataclass
class SimulationResult:
    state: SimulationState
    snapshots: List[OpinionSnapshot]
    tipping_points: List[TippingPoint]
    interactions: List[Dict]
    key_influencers: List[Dict]
    final_summary: Dict
    seed_used: Optional[int] = None
    execution_time_seconds: float = 0.0
    
    enhanced_data: Optional[EnhancedSimulationResult] = None


@dataclass
class SimulationStepResult:
    step: int
    snapshot: OpinionSnapshot
    events_processed: int
    interactions_count: int
    new_tipping_point: Optional[TippingPoint] = None
    engagement_rate: float = 0.0
    spread_rate: float = 0.0
    step_duration_seconds: float = 0.0


class SimulationEngineFactory(BaseFactory):
    _instances: Dict[str, "SimulationEngine"] = {}
    
    def __init__(
        self,
        seed_manager: Optional[SeedManager] = None,
        context: Optional[SimulationContext] = None,
    ):
        super().__init__(seed_manager)
        self._context = context
        
        self._agent_factory: Optional[AgentFactory] = None
        self._opinion_dynamics: Optional[OpinionDynamicsEngine] = None
        self._influence_calculator: Optional[InfluenceCalculator] = None
        self._tipping_point_detector: Optional[TippingPointDetector] = None
        self._llm_service: Optional[BaseLLMService] = None
        
        logger.info("SimulationEngineFactory initialized")
    
    def create_engine(
        self,
        num_agents: Optional[int] = None,
        max_steps: Optional[int] = None,
        time_step_minutes: Optional[int] = None,
        agent_factory: Optional[AgentFactory] = None,
        opinion_dynamics: Optional[OpinionDynamicsEngine] = None,
        influence_calculator: Optional[InfluenceCalculator] = None,
        tipping_point_detector: Optional[TippingPointDetector] = None,
        llm_service: Optional[BaseLLMService] = None,
        
        propagation_tracker: Optional[PropagationTracker] = None,
        event_coupling_engine: Optional[EventCouplingEngine] = None,
        emotion_contagion_model: Optional[EmotionContagionModel] = None,
        
        enable_propagation_tracking: bool = True,
        enable_event_coupling: bool = False,
        enable_emotion_contagion: bool = True,
    ) -> "SimulationEngine":
        cfg = config.simulation
        
        num_agents = TypeValidator.validate_int(
            num_agents or cfg.default_count,
            min_val=cfg.min_count,
            max_val=cfg.max_count,
            field_name="num_agents",
        )
        
        max_steps = TypeValidator.validate_int(
            max_steps or cfg.max_steps,
            min_val=cfg.min_steps,
            field_name="max_steps",
        )
        
        time_step_minutes = TypeValidator.validate_int(
            time_step_minutes or cfg.time_step_minutes,
            min_val=1,
            field_name="time_step_minutes",
        )
        
        agent_factory = agent_factory or self._get_agent_factory()
        opinion_dynamics = opinion_dynamics or self._get_opinion_dynamics()
        influence_calculator = influence_calculator or self._get_influence_calculator()
        tipping_point_detector = tipping_point_detector or self._get_tipping_point_detector()
        llm_service = llm_service or self._get_llm_service()
        
        engine = SimulationEngine(
            num_agents=num_agents,
            max_steps=max_steps,
            time_step_minutes=time_step_minutes,
            seed_manager=self.seed,
            context=self._context,
            agent_factory=agent_factory,
            opinion_dynamics=opinion_dynamics,
            influence_calculator=influence_calculator,
            tipping_point_detector=tipping_point_detector,
            llm_service=llm_service,
            
            propagation_tracker=propagation_tracker,
            event_coupling_engine=event_coupling_engine,
            emotion_contagion_model=emotion_contagion_model,
            
            enable_propagation_tracking=enable_propagation_tracking,
            enable_event_coupling=enable_event_coupling,
            enable_emotion_contagion=enable_emotion_contagion,
        )
        
        logger.info(
            f"Created SimulationEngine: agents={num_agents}, "
            f"steps={max_steps}, seed={self.seed.get_seed()}, "
            f"propagation_tracking={enable_propagation_tracking}, "
            f"event_coupling={enable_event_coupling}, "
            f"emotion_contagion={enable_emotion_contagion}"
        )
        
        return engine
    
    def _get_agent_factory(self) -> AgentFactory:
        if self._agent_factory is None:
            self._agent_factory = AgentFactory(seed_manager=self.seed)
        return self._agent_factory
    
    def _get_opinion_dynamics(self) -> OpinionDynamicsEngine:
        if self._opinion_dynamics is None:
            self._opinion_dynamics = OpinionDynamicsEngine(seed_manager=self.seed)
        return self._opinion_dynamics
    
    def _get_influence_calculator(self) -> InfluenceCalculator:
        if self._influence_calculator is None:
            self._influence_calculator = InfluenceCalculator(seed_manager=self.seed)
        return self._influence_calculator
    
    def _get_tipping_point_detector(self) -> TippingPointDetector:
        if self._tipping_point_detector is None:
            self._tipping_point_detector = TippingPointDetector(
                config=config.tipping_point,
                seed_manager=self.seed,
            )
        return self._tipping_point_detector
    
    def _get_llm_service(self) -> BaseLLMService:
        if self._llm_service is None:
            self._llm_service = get_llm_service()
        return self._llm_service
    
    def reset_caches(self):
        self._agent_factory = None
        self._opinion_dynamics = None
        self._influence_calculator = None
        self._tipping_point_detector = None
        self._llm_service = None
        super().clear_cache()
        logger.info("SimulationEngineFactory caches reset")


class SimulationEngine:
    def __init__(
        self,
        num_agents: int = 30,
        max_steps: int = 24,
        time_step_minutes: int = 60,
        seed_manager: Optional[SeedManager] = None,
        context: Optional[SimulationContext] = None,
        agent_factory: Optional[AgentFactory] = None,
        opinion_dynamics: Optional[OpinionDynamicsEngine] = None,
        influence_calculator: Optional[InfluenceCalculator] = None,
        tipping_point_detector: Optional[TippingPointDetector] = None,
        llm_service: Optional[BaseLLMService] = None,
        
        propagation_tracker: Optional[PropagationTracker] = None,
        event_coupling_engine: Optional[EventCouplingEngine] = None,
        emotion_contagion_model: Optional[EmotionContagionModel] = None,
        
        enable_propagation_tracking: bool = True,
        enable_event_coupling: bool = False,
        enable_emotion_contagion: bool = True,
    ):
        self._num_agents = TypeValidator.validate_int(
            num_agents, min_val=1, field_name="num_agents"
        )
        self._max_steps = TypeValidator.validate_int(
            max_steps, min_val=1, field_name="max_steps"
        )
        self._time_step_minutes = TypeValidator.validate_int(
            time_step_minutes, min_val=1, field_name="time_step_minutes"
        )
        
        self._seed = seed_manager or SeedManager.get_global()
        self._context = context
        self._seed_used = self._seed.get_seed()
        
        self._agent_factory = agent_factory
        self._opinion_dynamics = opinion_dynamics or OpinionDynamicsEngine(seed_manager=self._seed)
        self._influence_calculator = influence_calculator or InfluenceCalculator(seed_manager=self._seed)
        self._tipping_point_detector = tipping_point_detector or TippingPointDetector(
            config=config.tipping_point, seed_manager=self._seed
        )
        self._llm_service = llm_service or get_llm_service()
        
        self._enable_propagation_tracking = enable_propagation_tracking
        self._enable_event_coupling = enable_event_coupling
        self._enable_emotion_contagion = enable_emotion_contagion
        
        self._propagation_tracker = propagation_tracker
        self._event_coupling_engine = event_coupling_engine
        self._emotion_contagion_model = emotion_contagion_model
        
        self._state: Optional[SimulationState] = None
        self._agents: List[Agent] = []
        self._events: List[Event] = []
        
        self._network_builder: Optional[SocialNetworkBuilder] = None
        self._interaction_engine: Optional[AgentInteractionEngine] = None
        
        self._step_results: List[SimulationStepResult] = []
        self._all_interactions: List[Dict] = []
        
        self._interaction_cache: SizedDict = SizedDict(config.network.cache_max_size)
        
        self._callback: Optional[Callable[[SimulationStepResult], None]] = None
        self._should_stop: bool = False
        self._is_running: bool = False
        self._lock = threading.Lock()
        
        self._start_time: Optional[datetime] = None
        self._execution_time: float = 0.0
        
        self._agent_opinion_history: Dict[str, List[Tuple[int, Sentiment]]] = {}
        
        logger.info(
            f"SimulationEngine initialized: agents={self._num_agents}, "
            f"max_steps={self._max_steps}, seed={self._seed_used}, "
            f"propagation_tracking={enable_propagation_tracking}, "
            f"event_coupling={enable_event_coupling}, "
            f"emotion_contagion={enable_emotion_contagion}"
        )
    
    @property
    def state(self) -> Optional[SimulationState]:
        return self._state
    
    @property
    def agents(self) -> List[Agent]:
        return self._agents.copy()
    
    @property
    def events(self) -> List[Event]:
        return self._events.copy()
    
    @property
    def seed_used(self) -> int:
        return self._seed_used
    
    @property
    def is_running(self) -> bool:
        return self._is_running
    
    @timed_execution
    def setup(
        self,
        initial_events: Optional[List[Event]] = None,
        custom_agents: Optional[List[Agent]] = None,
    ) -> SimulationState:
        import time
        
        setup_start = time.perf_counter()
        
        if custom_agents:
            TypeValidator.validate_list(
                custom_agents, item_type=Agent, min_length=1, field_name="custom_agents"
            )
            self._agents = copy.deepcopy(custom_agents)
            logger.info(f"Using {len(self._agents)} custom agents")
        else:
            if self._agent_factory is None:
                self._agent_factory = AgentFactory(seed_manager=self._seed)
            self._agents = self._agent_factory.create_agents(count=self._num_agents)
        
        self._agent_opinion_history.clear()
        for agent in self._agents:
            self._agent_opinion_history[agent.id] = [(0, agent.current_opinion)]
        
        self._network_builder = SocialNetworkBuilder(
            self._agents, seed_manager=self._seed
        )
        self._network_builder.build_network()
        
        if initial_events:
            TypeValidator.validate_list(
                initial_events, item_type=Event, field_name="initial_events"
            )
            self._events = copy.deepcopy(initial_events)
        else:
            self._events = mock_event_generator.generate_events(count=2)
        
        if self._enable_event_coupling and self._event_coupling_engine is None:
            self._event_coupling_engine = EventCouplingEngine(
                seed_manager=self._seed,
                max_events=len(self._events) + 10,
            )
            for i, event in enumerate(self._events):
                self._event_coupling_engine.add_event(
                    event,
                    scheduled_step=i,
                    priority=EventPriority.HIGH if i == 0 else EventPriority.MEDIUM,
                )
            logger.info(f"Event coupling engine initialized with {len(self._events)} events")
        
        if self._enable_emotion_contagion and self._emotion_contagion_model is None:
            self._emotion_contagion_model = EmotionContagionModel(
                seed_manager=self._seed,
            )
            self._emotion_contagion_model.initialize_agents(self._agents)
            logger.info("Emotion contagion model initialized")
        
        if self._enable_propagation_tracking and self._propagation_tracker is None:
            self._propagation_tracker = PropagationTracker(
                seed_manager=self._seed,
            )
            logger.info("Propagation tracker initialized")
        
        self._interaction_engine = AgentInteractionEngine(
            self._agents,
            seed_manager=self._seed,
            llm_service=self._llm_service,
        )
        
        self._state = SimulationState(
            name=f"Simulation_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            start_time=datetime.now(),
            current_step=0,
            max_steps=self._max_steps,
            _agents=self._agents,
            _events=self._events,
            _snapshots=[],
            _detected_tipping_points=[],
            is_running=True,
            is_complete=False,
        )
        
        initial_snapshot = self._opinion_dynamics.create_snapshot(
            self._agents,
            step=0,
            engagement_rate=0.0,
            spread_rate=0.0,
        )
        self._state.add_snapshot(initial_snapshot)
        
        if self._enable_emotion_contagion and self._emotion_contagion_model:
            self._emotion_contagion_model.take_snapshot(0, self._agents)
        
        setup_duration = time.perf_counter() - setup_start
        logger.info(
            f"Simulation setup completed in {setup_duration:.4f}s: "
            f"{len(self._agents)} agents, {len(self._events)} events"
        )
        
        return self._state
    
    def set_progress_callback(
        self,
        callback: Callable[[SimulationStepResult], None]
    ):
        self._callback = callback
        logger.debug("Progress callback set")
    
    @timed_execution
    def run_step(self) -> SimulationStepResult:
        import time
        
        if self._state is None or not self._state.is_running:
            raise RuntimeError("Simulation not initialized or not running")
        
        step_start = time.perf_counter()
        
        with self._lock:
            self._state.current_step += 1
            step = self._state.current_step
        
        events_processed = 0
        events_to_process = []
        
        if self._enable_event_coupling and self._event_coupling_engine:
            context = self._build_context_for_coupling(step)
            events_to_process = self._event_coupling_engine.get_events_for_step(
                step, context
            )
            for event in events_to_process:
                if self._interaction_engine:
                    exposed = safe_execute(
                        self._interaction_engine.process_event_exposure,
                        event,
                        step,
                        default_return=0,
                        log_error=True,
                    )
                    events_processed += 1
                    
                    if self._enable_propagation_tracking and self._propagation_tracker:
                        self._track_event_propagation(event, step)
        else:
            if step <= len(self._events):
                event_index = step - 1
                if event_index < len(self._events):
                    event = self._events[event_index]
                    if self._interaction_engine:
                        exposed = safe_execute(
                            self._interaction_engine.process_event_exposure,
                            event,
                            step,
                            default_return=0,
                            log_error=True,
                        )
                        events_processed = 1
                        
                        if self._enable_propagation_tracking and self._propagation_tracker:
                            self._track_event_propagation(event, step)
        
        interactions = []
        if self._interaction_engine:
            interactions = safe_execute(
                self._interaction_engine.process_social_interactions,
                step=step,
                topic=self._get_current_topic(),
                default_return=[],
                log_error=True,
            )
            self._all_interactions.extend(interactions)
            
            for interaction in interactions:
                self._process_interaction_for_enhanced_features(interaction, step)
        
        for agent in self._agents:
            history = self._agent_opinion_history.get(agent.id, [])
            if not history or history[-1][1] != agent.current_opinion:
                if agent.id not in self._agent_opinion_history:
                    self._agent_opinion_history[agent.id] = []
                self._agent_opinion_history[agent.id].append((step, agent.current_opinion))
        
        if self._enable_emotion_contagion and self._emotion_contagion_model:
            for interaction in interactions:
                speaker = self._find_agent_by_id(interaction.get("speaker_id", ""))
                listener = self._find_agent_by_id(interaction.get("listener_id", ""))
                
                if speaker and listener:
                    shift = interaction.get("shift_magnitude", 0)
                    influence_score = interaction.get("influence_score", 0.5)
                    
                    safe_execute(
                        self._emotion_contagion_model.process_interaction,
                        speaker,
                        listener,
                        step,
                        shift,
                        influence_score,
                        default_return=False,
                        log_error=False,
                    )
            
            self._emotion_contagion_model.take_snapshot(step, self._agents)
        
        engagement_rate = len(interactions) / max(1, len(self._agents))
        spread_rate = self._calculate_spread_rate(step)
        
        snapshot = self._opinion_dynamics.create_snapshot(
            self._agents,
            step=step,
            engagement_rate=engagement_rate,
            spread_rate=spread_rate,
        )
        
        if self._state:
            self._state.add_snapshot(snapshot)
        
        new_tipping_point = None
        if step >= config.tipping_point.minimum_lookback_steps and self._state:
            new_tipping_point = safe_execute(
                self._tipping_point_detector.detect_tipping_point,
                current_snapshot=snapshot,
                previous_snapshots=self._state.snapshots[:-1],
                current_step=step,
                recent_events=self._events[:step] if step <= len(self._events) else self._events,
                default_return=None,
                log_error=True,
            )
            
            if new_tipping_point and self._state:
                self._state.add_tipping_point(new_tipping_point)
                
                if self._enable_propagation_tracking and self._propagation_tracker:
                    self._start_tipping_point_tracing(new_tipping_point, step)
        
        step_duration = time.perf_counter() - step_start
        
        step_result = SimulationStepResult(
            step=step,
            snapshot=snapshot,
            events_processed=events_processed,
            interactions_count=len(interactions),
            new_tipping_point=new_tipping_point,
            engagement_rate=engagement_rate,
            spread_rate=spread_rate,
            step_duration_seconds=step_duration,
        )
        
        self._step_results.append(step_result)
        
        if step >= self._max_steps:
            self._complete_simulation()
        
        if self._callback:
            safe_execute(
                self._callback,
                step_result,
                default_return=None,
                log_error=True,
            )
        
        logger.debug(
            f"Step {step} completed: interactions={len(interactions)}, "
            f"events={events_processed}, "
            f"duration={step_duration:.4f}s, "
            f"tipping_point={'detected' if new_tipping_point else 'none'}"
        )
        
        return step_result
    
    async def run_step_async(self) -> SimulationStepResult:
        import time
        
        if self._state is None or not self._state.is_running:
            raise RuntimeError("Simulation not initialized or not running")
        
        step_start = time.perf_counter()
        
        with self._lock:
            self._state.current_step += 1
            step = self._state.current_step
        
        events_processed = 0
        if step <= len(self._events):
            event_index = step - 1
            if event_index < len(self._events):
                event = self._events[event_index]
                if self._interaction_engine:
                    loop = asyncio.get_event_loop()
                    exposed = await loop.run_in_executor(
                        None,
                        lambda: safe_execute(
                            self._interaction_engine.process_event_exposure,
                            event,
                            step,
                            default_return=0,
                            log_error=True,
                        )
                    )
                    events_processed = 1
        
        interactions = []
        if self._interaction_engine:
            loop = asyncio.get_event_loop()
            interactions = await loop.run_in_executor(
                None,
                lambda: safe_execute(
                    self._interaction_engine.process_social_interactions,
                    step=step,
                    topic=self._get_current_topic(),
                    default_return=[],
                    log_error=True,
                )
            )
            self._all_interactions.extend(interactions)
        
        engagement_rate = len(interactions) / max(1, len(self._agents))
        spread_rate = self._calculate_spread_rate(step)
        
        snapshot = self._opinion_dynamics.create_snapshot(
            self._agents,
            step=step,
            engagement_rate=engagement_rate,
            spread_rate=spread_rate,
        )
        
        if self._state:
            self._state.add_snapshot(snapshot)
        
        new_tipping_point = None
        if step >= config.tipping_point.minimum_lookback_steps and self._state:
            loop = asyncio.get_event_loop()
            new_tipping_point = await loop.run_in_executor(
                None,
                lambda: safe_execute(
                    self._tipping_point_detector.detect_tipping_point,
                    current_snapshot=snapshot,
                    previous_snapshots=self._state.snapshots[:-1],
                    current_step=step,
                    recent_events=self._events[:step] if step <= len(self._events) else self._events,
                    default_return=None,
                    log_error=True,
                )
            )
            
            if new_tipping_point and self._state:
                self._state.add_tipping_point(new_tipping_point)
        
        step_duration = time.perf_counter() - step_start
        
        step_result = SimulationStepResult(
            step=step,
            snapshot=snapshot,
            events_processed=events_processed,
            interactions_count=len(interactions),
            new_tipping_point=new_tipping_point,
            engagement_rate=engagement_rate,
            spread_rate=spread_rate,
            step_duration_seconds=step_duration,
        )
        
        self._step_results.append(step_result)
        
        if step >= self._max_steps:
            self._complete_simulation()
        
        if self._callback:
            safe_execute(
                self._callback,
                step_result,
                default_return=None,
                log_error=True,
            )
        
        logger.debug(
            f"Async step {step} completed: interactions={len(interactions)}, "
            f"duration={step_duration:.4f}s"
        )
        
        return step_result
    
    def run(
        self,
        yield_steps: bool = False,
    ) -> Optional[Generator[SimulationStepResult, None, SimulationResult]]:
        if self._state is None:
            self.setup()
        
        self._is_running = True
        self._start_time = datetime.now()
        
        if yield_steps:
            return self._run_generator()
        else:
            return self._run_to_completion()
    
    def _run_generator(self) -> Generator[SimulationStepResult, None, SimulationResult]:
        while self._state and self._state.is_running and not self._should_stop:
            yield self.run_step()
        
        return self.get_result()
    
    def _run_to_completion(self) -> SimulationResult:
        import time
        
        start_perf = time.perf_counter()
        
        while self._state and self._state.is_running and not self._should_stop:
            self.run_step()
        
        self._execution_time = time.perf_counter() - start_perf
        
        return self.get_result()
    
    async def run_async(self) -> SimulationResult:
        import time
        
        if self._state is None:
            self.setup()
        
        self._is_running = True
        self._start_time = datetime.now()
        
        start_perf = time.perf_counter()
        
        while self._state and self._state.is_running and not self._should_stop:
            await self.run_step_async()
        
        self._execution_time = time.perf_counter() - start_perf
        
        return self.get_result()
    
    def stop(self):
        self._should_stop = True
        self._is_running = False
        
        if self._state:
            self._state.is_running = False
        
        logger.info("Simulation stopped")
    
    def add_event(self, event: Event):
        if not isinstance(event, Event):
            raise ValidationError(
                f"Expected Event, got {type(event).__name__}", "event"
            )
        
        if event not in self._events:
            self._events.append(event)
            if self._state:
                self._state.events = self._events
            logger.info(f"Added event: {event.title}")
    
    def get_result(self) -> SimulationResult:
        if self._state is None:
            raise RuntimeError("Simulation not run yet")
        
        key_influencers_raw = self._influence_calculator.identify_key_influencers(
            self._agents,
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
        
        final_snapshot = self._state.snapshots[-1] if self._state.snapshots else None
        
        risk_assessment = self._tipping_point_detector.assess_tipping_point_risk(
            self._state.snapshots,
        )
        
        final_summary = {
            "total_steps": self._state.current_step,
            "total_agents": len(self._agents),
            "total_events": len(self._events),
            "total_interactions": len(self._all_interactions),
            "detected_tipping_points": len(self._state.detected_tipping_points),
            "final_average_opinion": final_snapshot.average_opinion if final_snapshot else 0,
            "final_polarization": final_snapshot.opinion_polarization if final_snapshot else 0,
            "tipping_point_risk": risk_assessment,
            "sentiment_distribution": (
                final_snapshot.sentiment_distribution if final_snapshot else {}
            ),
            "execution_time_seconds": self._execution_time,
            "seed_used": self._seed_used,
        }
        
        result = SimulationResult(
            state=self._state,
            snapshots=self._state.snapshots,
            tipping_points=self._state.detected_tipping_points,
            interactions=self._all_interactions,
            key_influencers=key_influencers,
            final_summary=final_summary,
            seed_used=self._seed_used,
            execution_time_seconds=self._execution_time,
        )
        
        enhanced_data = self._collect_enhanced_data()
        if enhanced_data:
            result.enhanced_data = enhanced_data
        
        logger.info(
            f"Simulation result: steps={self._state.current_step}, "
            f"tipping_points={len(self._state.detected_tipping_points)}, "
            f"avg_opinion={final_summary['final_average_opinion']:.2f}"
        )
        
        return result
    
    def _collect_enhanced_data(self) -> Optional[EnhancedSimulationResult]:
        propagation_paths = []
        contagion_snapshots = []
        coupling_summary = {}
        tipping_point_traces = {}
        polarization_trend = []
        
        if self._enable_propagation_tracking and self._propagation_tracker:
            propagation_paths = self._propagation_tracker.get_all_paths()
            
            for i, tp in enumerate(self._state.detected_tipping_points):
                trace_report = safe_execute(
                    self._propagation_tracker.generate_traceback_report,
                    default_return={},
                    log_error=False,
                )
                if trace_report and "error" not in trace_report:
                    tipping_point_traces[tp.step] = trace_report
        
        if self._enable_emotion_contagion and self._emotion_contagion_model:
            contagion_snapshots = self._emotion_contagion_model.get_all_snapshots()
            polarization_trend = self._emotion_contagion_model.get_polarization_trend()
        
        if self._enable_event_coupling and self._event_coupling_engine:
            coupling_summary = self._event_coupling_engine.get_coupling_summary()
        
        if not propagation_paths and not contagion_snapshots and not coupling_summary:
            return None
        
        enhanced = EnhancedSimulationResult(
            base_result=None,
            propagation_paths=propagation_paths,
            contagion_snapshots=contagion_snapshots,
            coupling_summary=coupling_summary,
            tipping_point_traces=tipping_point_traces,
            polarization_trend=polarization_trend,
        )
        
        return enhanced
    
    def _build_context_for_coupling(self, step: int) -> Dict[str, Any]:
        context = {
            "step": step,
            "opinion_shift": 0.0,
            "engagement_rate": 0.0,
            "polarization": 0.0,
        }
        
        if self._state and self._state.snapshots:
            if len(self._state.snapshots) >= 2:
                prev_snap = self._state.snapshots[-2]
                curr_snap = self._state.snapshots[-1]
                context["opinion_shift"] = curr_snap.average_opinion - prev_snap.average_opinion
                context["polarization"] = curr_snap.opinion_polarization
                context["engagement_rate"] = curr_snap.engagement_rate
            elif len(self._state.snapshots) >= 1:
                curr_snap = self._state.snapshots[-1]
                context["polarization"] = curr_snap.opinion_polarization
                context["engagement_rate"] = curr_snap.engagement_rate
        
        return context
    
    def _track_event_propagation(self, event: Event, step: int):
        if not self._enable_propagation_tracking or not self._propagation_tracker:
            return
        
        if len(self._state.detected_tipping_points) == 0:
            self._propagation_tracker.start_tracking(
                tipping_point_step=step,
                source_type=PropagatorType.EVENT,
                source_id=event.id,
                source_name=event.title,
            )
    
    def _process_interaction_for_enhanced_features(
        self,
        interaction: Dict,
        step: int,
    ):
        if not interaction:
            return
        
        shift_magnitude = interaction.get("shift_magnitude", 0)
        if shift_magnitude == 0:
            return
        
        if self._enable_propagation_tracking and self._propagation_tracker:
            speaker = self._find_agent_by_id(interaction.get("speaker_id", ""))
            listener = self._find_agent_by_id(interaction.get("listener_id", ""))
            
            if speaker and listener:
                old_opinion_val = interaction.get("old_opinion", 0)
                new_opinion_val = interaction.get("new_opinion", 0)
                
                old_opinion = Sentiment.from_value(old_opinion_val)
                new_opinion = Sentiment.from_value(new_opinion_val)
                
                safe_execute(
                    self._propagation_tracker.track_propagation,
                    listener,
                    step,
                    old_opinion,
                    new_opinion,
                    speaker,
                    "social",
                    default_return=None,
                    log_error=False,
                )
    
    def _start_tipping_point_tracing(
        self,
        tipping_point: TippingPoint,
        step: int,
    ):
        if not self._enable_propagation_tracking or not self._propagation_tracker:
            return
        
        if tipping_point.trigger_event:
            source_type = PropagatorType.EVENT
            source_id = tipping_point.trigger_event.id
            source_name = tipping_point.trigger_event.title
        else:
            source_type = PropagatorType.AGENT
            source_id = "social_spread"
            source_name = "Social Spread"
        
        self._propagation_tracker.start_tracking(
            tipping_point_step=step,
            source_type=source_type,
            source_id=source_id,
            source_name=source_name,
        )
        
        logger.info(
            f"Started tipping point tracing at step {step}, "
            f"source: {source_name}"
        )
    
    def _find_agent_by_id(self, agent_id: str) -> Optional[Agent]:
        if not agent_id:
            return None
        
        for agent in self._agents:
            if agent.id == agent_id:
                return agent
        
        return None
    
    def _complete_simulation(self):
        if self._state:
            self._state.is_running = False
            self._state.is_complete = True
        
        self._is_running = False
        
        logger.info(
            f"Simulation completed: steps={self._state.current_step if self._state else 0}, "
            f"seed={self._seed_used}"
        )
    
    def _get_current_topic(self) -> str:
        if self._events and len(self._events) > 0:
            step = self._state.current_step if self._state else 0
            event_index = min(step, len(self._events) - 1)
            return self._events[event_index].title
        return "current social issue"
    
    def _calculate_spread_rate(self, step: int) -> float:
        if step < 2 or self._state is None:
            return 0.0
        
        if len(self._state.snapshots) < 2:
            return 0.0
        
        prev = self._state.snapshots[-2]
        curr = self._state.snapshots[-1]
        
        prev_non_neutral = prev.non_neutral_count
        curr_non_neutral = curr.non_neutral_count
        
        if prev_non_neutral == 0:
            return 1.0 if curr_non_neutral > 0 else 0.0
        
        spread_rate = (curr_non_neutral - prev_non_neutral) / prev_non_neutral
        return max(0.0, min(1.0, spread_rate + 0.5))
    
    def reset(self, seed: Optional[int] = None):
        self._state = None
        self._agents = []
        self._events = []
        self._network_builder = None
        self._interaction_engine = None
        self._step_results.clear()
        self._all_interactions.clear()
        self._interaction_cache.clear()
        self._should_stop = False
        self._is_running = False
        
        if seed is not None:
            self._seed = SeedManager(seed)
            self._seed_used = seed
        
        self._opinion_dynamics = OpinionDynamicsEngine(seed_manager=self._seed)
        self._influence_calculator = InfluenceCalculator(seed_manager=self._seed)
        self._tipping_point_detector = TippingPointDetector(
            config=config.tipping_point,
            seed_manager=self._seed,
        )
        
        logger.info(f"SimulationEngine reset, new seed: {self._seed_used}")
    
    def get_statistics(self) -> Dict[str, Any]:
        return {
            "seed_used": self._seed_used,
            "total_agents": len(self._agents),
            "total_events": len(self._events),
            "total_steps": len(self._step_results),
            "total_interactions": len(self._all_interactions),
            "is_running": self._is_running,
            "is_complete": self._state.is_complete if self._state else False,
            "execution_time_seconds": self._execution_time,
        }


_simulation_engine_factory: Optional[SimulationEngineFactory] = None
_factory_lock = threading.Lock()


def get_simulation_engine_factory(
    seed: Optional[int] = None,
    context: Optional[SimulationContext] = None,
) -> SimulationEngineFactory:
    global _simulation_engine_factory
    
    with _factory_lock:
        if _simulation_engine_factory is None:
            seed_manager = None
            if seed is not None:
                seed_manager = SeedManager(seed)
            _simulation_engine_factory = SimulationEngineFactory(
                seed_manager=seed_manager,
                context=context,
            )
        
        return _simulation_engine_factory


def create_simulation_engine(
    num_agents: Optional[int] = None,
    max_steps: Optional[int] = None,
    seed: Optional[int] = None,
    context: Optional[SimulationContext] = None,
    
    propagation_tracker: Optional[PropagationTracker] = None,
    event_coupling_engine: Optional[EventCouplingEngine] = None,
    emotion_contagion_model: Optional[EmotionContagionModel] = None,
    
    enable_propagation_tracking: bool = True,
    enable_event_coupling: bool = False,
    enable_emotion_contagion: bool = True,
) -> SimulationEngine:
    if seed is not None:
        SeedManager.reset_global(seed)
    
    factory = get_simulation_engine_factory(seed=seed, context=context)
    return factory.create_engine(
        num_agents=num_agents,
        max_steps=max_steps,
        
        propagation_tracker=propagation_tracker,
        event_coupling_engine=event_coupling_engine,
        emotion_contagion_model=emotion_contagion_model,
        
        enable_propagation_tracking=enable_propagation_tracking,
        enable_event_coupling=enable_event_coupling,
        enable_emotion_contagion=enable_emotion_contagion,
    )


def run_simulation(
    num_agents: int = 30,
    max_steps: int = 24,
    events: Optional[List[Event]] = None,
    progress_callback: Optional[Callable] = None,
    seed: Optional[int] = None,
    
    enable_propagation_tracking: bool = True,
    enable_event_coupling: bool = False,
    enable_emotion_contagion: bool = True,
) -> SimulationResult:
    engine = create_simulation_engine(
        num_agents=num_agents,
        max_steps=max_steps,
        seed=seed,
        
        enable_propagation_tracking=enable_propagation_tracking,
        enable_event_coupling=enable_event_coupling,
        enable_emotion_contagion=enable_emotion_contagion,
    )
    
    engine.setup(initial_events=events)
    
    if progress_callback:
        engine.set_progress_callback(progress_callback)
    
    return engine._run_to_completion()


async def run_simulation_async(
    num_agents: int = 30,
    max_steps: int = 24,
    events: Optional[List[Event]] = None,
    progress_callback: Optional[Callable] = None,
    seed: Optional[int] = None,
    
    enable_propagation_tracking: bool = True,
    enable_event_coupling: bool = False,
    enable_emotion_contagion: bool = True,
) -> SimulationResult:
    engine = create_simulation_engine(
        num_agents=num_agents,
        max_steps=max_steps,
        seed=seed,
        
        enable_propagation_tracking=enable_propagation_tracking,
        enable_event_coupling=enable_event_coupling,
        enable_emotion_contagion=enable_emotion_contagion,
    )
    
    engine.setup(initial_events=events)
    
    if progress_callback:
        engine.set_progress_callback(progress_callback)
    
    return await engine.run_async()
