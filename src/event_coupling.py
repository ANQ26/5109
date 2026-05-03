from typing import List, Dict, Optional, Any, Tuple, Callable, Set
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import uuid
import heapq
import math

from src.models import Event, Sentiment, EventCategory, Agent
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


class EventRelationType(Enum):
    CAUSE_EFFECT = "cause_effect"
    RELATED_TOPIC = "related_topic"
    CONTRASTING = "contrasting"
    SEQUEL = "sequel"
    SYNERGISTIC = "synergistic"
    COMPETING = "competing"
    AMPLIFYING = "amplifying"


class EventPriority(Enum):
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4


class EventTriggerCondition:
    def __init__(
        self,
        condition_type: str,
        threshold: float,
        condition_func: Optional[Callable[[Dict[str, Any]], bool]] = None,
        min_sustained_steps: int = 1,
    ):
        self.condition_type = condition_type
        self.threshold = threshold
        self.condition_func = condition_func
        self.min_sustained_steps = min_sustained_steps
        self._sustained_count: int = 0
        self._last_value: Optional[float] = None
    
    def evaluate(self, context: Dict[str, Any]) -> bool:
        if self.condition_func:
            result = self.condition_func(context)
            if result:
                self._sustained_count += 1
            else:
                self._sustained_count = 0
            return self._sustained_count >= self.min_sustained_steps
        
        current_value = 0.0
        
        if self.condition_type == "opinion_shift":
            current_value = context.get("opinion_shift", 0.0)
            result = abs(current_value) >= self.threshold
        
        elif self.condition_type == "engagement_rate":
            current_value = context.get("engagement_rate", 0.0)
            result = current_value >= self.threshold
        
        elif self.condition_type == "polarization":
            current_value = context.get("polarization", 0.0)
            result = current_value >= self.threshold
        
        elif self.condition_type == "step_count":
            current_value = context.get("step", 0)
            result = current_value >= int(self.threshold)
        
        elif self.condition_type == "infection_rate":
            current_value = context.get("infection_rate", 0.0)
            result = current_value >= self.threshold
        
        elif self.condition_type == "active_events":
            current_value = context.get("active_event_count", 0)
            result = current_value >= int(self.threshold)
        
        else:
            result = False
        
        if result and (self._last_value is None or abs(current_value - self._last_value) < self.threshold * 0.3):
            self._sustained_count += 1
        else:
            self._sustained_count = 0
        
        self._last_value = current_value
        
        return self._sustained_count >= self.min_sustained_steps
    
    def reset(self):
        self._sustained_count = 0
        self._last_value = None


@dataclass
class EventRelation:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    
    source_event_id: str = ""
    target_event_id: str = ""
    
    relation_type: EventRelationType = EventRelationType.RELATED_TOPIC
    
    coupling_strength: float = 0.5
    
    delay_steps: int = 0
    delay_variable: bool = False
    max_delay_steps: int = 10
    
    trigger_condition: Optional[EventTriggerCondition] = None
    
    priority_bonus: int = 0
    
    intensity_weight: float = 1.0
    
    def __post_init__(self):
        if isinstance(self.relation_type, str):
            self.relation_type = EventRelationType(self.relation_type)
        
        self.coupling_strength = TypeValidator.validate_float(
            self.coupling_strength, 0.0, 1.0, "coupling_strength"
        )
        self.delay_steps = TypeValidator.validate_int(
            self.delay_steps, min_val=0, field_name="delay_steps"
        )
        self.max_delay_steps = TypeValidator.validate_int(
            self.max_delay_steps, min_val=self.delay_steps, field_name="max_delay_steps"
        )
        self.intensity_weight = TypeValidator.validate_float(
            self.intensity_weight, 0.1, 5.0, "intensity_weight"
        )
        self.priority_bonus = TypeValidator.validate_int(
            self.priority_bonus, min_val=0, max_val=3, field_name="priority_bonus"
        )
    
    def get_coupling_factor(self, source_intensity: float = 1.0) -> float:
        base_factor = self.coupling_strength * self.intensity_weight
        
        if self.relation_type == EventRelationType.SYNERGISTIC:
            base_factor *= 1.5
        elif self.relation_type == EventRelationType.AMPLIFYING:
            base_factor *= 2.0
        elif self.relation_type == EventRelationType.COMPETING:
            base_factor *= -0.5
        elif self.relation_type == EventRelationType.CONTRASTING:
            base_factor *= 0.8
        
        return base_factor * source_intensity
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "source_event_id": self.source_event_id,
            "target_event_id": self.target_event_id,
            "relation_type": self.relation_type.value,
            "coupling_strength": self.coupling_strength,
            "delay_steps": self.delay_steps,
            "delay_variable": self.delay_variable,
            "max_delay_steps": self.max_delay_steps,
            "has_trigger_condition": self.trigger_condition is not None,
            "priority_bonus": self.priority_bonus,
            "intensity_weight": self.intensity_weight,
        }


@dataclass
class EventIntensityHistory:
    step: int = 0
    intensity: float = 0.0
    coverage_modifier: float = 1.0
    active_agents_count: int = 0
    opinion_shift_magnitude: float = 0.0


@dataclass
class CoupledEvent:
    event: Event
    priority: EventPriority = EventPriority.MEDIUM
    
    scheduled_step: int = 0
    actual_step: Optional[int] = None
    
    is_active: bool = False
    is_complete: bool = False
    
    linked_event_ids: List[str] = field(default_factory=list)
    
    activation_context: Dict[str, Any] = field(default_factory=dict)
    
    effective_media_coverage: float = 1.0
    effective_sentiment_bias: Optional[Sentiment] = None
    
    base_intensity: float = 1.0
    current_intensity: float = 1.0
    intensity_decay_rate: float = 0.1
    intensity_history: List[EventIntensityHistory] = field(default_factory=list)
    
    stackable: bool = True
    stack_count: int = 0
    max_stacks: int = 5
    stack_multiplier: float = 0.25
    
    influenced_by_events: List[str] = field(default_factory=list)
    influenced_events: List[str] = field(default_factory=list)
    
    activation_trigger: Optional[str] = None
    activation_delay_used: int = 0
    
    def __post_init__(self):
        if not isinstance(self.event, Event):
            raise ValidationError(
                f"Expected Event, got {type(self.event).__name__}", "event"
            )
        
        if isinstance(self.priority, int):
            self.priority = EventPriority(self.priority)
        elif isinstance(self.priority, str):
            self.priority = EventPriority[self.priority.upper()]
        
        self.scheduled_step = TypeValidator.validate_int(
            self.scheduled_step, min_val=0, field_name="scheduled_step"
        )
        
        if self.effective_sentiment_bias is not None:
            if isinstance(self.effective_sentiment_bias, int):
                self.effective_sentiment_bias = Sentiment.from_value(self.effective_sentiment_bias)
        
        self.effective_media_coverage = TypeValidator.validate_float(
            self.effective_media_coverage, 0.0, 3.0, "effective_media_coverage"
        )
        
        self.base_intensity = TypeValidator.validate_float(
            self.base_intensity, 0.1, 5.0, "base_intensity"
        )
        self.current_intensity = self.base_intensity
        
        self.intensity_decay_rate = TypeValidator.validate_float(
            self.intensity_decay_rate, 0.0, 0.5, "intensity_decay_rate"
        )
        
        self.max_stacks = TypeValidator.validate_int(
            self.max_stacks, min_val=1, max_val=10, field_name="max_stacks"
        )
        self.stack_multiplier = TypeValidator.validate_float(
            self.stack_multiplier, 0.0, 1.0, "stack_multiplier"
        )
    
    def get_effective_event(self) -> Event:
        from copy import deepcopy
        effective_event = deepcopy(self.event)
        
        if self.effective_sentiment_bias is not None:
            effective_event.sentiment_bias = self.effective_sentiment_bias
        
        effective_event.media_coverage = min(
            1.0,
            self.event.media_coverage * self.effective_media_coverage
        )
        
        return effective_event
    
    def update_intensity(
        self,
        step: int,
        active_agents: int = 0,
        opinion_shift: float = 0.0,
        is_stacked: bool = False,
    ) -> float:
        if not self.is_active:
            return 0.0
        
        if is_stacked and self.stackable and self.stack_count < self.max_stacks:
            self.stack_count += 1
            self.current_intensity = self.base_intensity * (
                1.0 + self.stack_count * self.stack_multiplier
            )
        
        decay_factor = 1.0 - self.intensity_decay_rate
        if active_agents > 0:
            activity_modifier = min(1.5, 1.0 + active_agents * 0.01)
            decay_factor *= activity_modifier
        
        if abs(opinion_shift) > 0.1:
            shift_modifier = 1.0 + abs(opinion_shift) * 0.2
            decay_factor *= shift_modifier
        
        self.current_intensity *= decay_factor
        self.current_intensity = max(0.1, min(5.0, self.current_intensity))
        
        history = EventIntensityHistory(
            step=step,
            intensity=self.current_intensity,
            coverage_modifier=self.effective_media_coverage,
            active_agents_count=active_agents,
            opinion_shift_magnitude=opinion_shift,
        )
        self.intensity_history.append(history)
        
        if len(self.intensity_history) > 100:
            self.intensity_history = self.intensity_history[-100:]
        
        return self.current_intensity
    
    def get_intensity_trend(self, window: int = 10) -> float:
        if len(self.intensity_history) < 2:
            return 0.0
        
        recent = self.intensity_history[-window:]
        if len(recent) < 2:
            return 0.0
        
        values = [h.intensity for h in recent]
        avg_change = (values[-1] - values[0]) / max(1, len(values) - 1)
        
        return avg_change
    
    def should_deactivate(self, intensity_threshold: float = 0.15) -> bool:
        if not self.is_active:
            return True
        
        if self.current_intensity < intensity_threshold:
            return True
        
        if len(self.intensity_history) >= 5:
            trend = self.get_intensity_trend(window=5)
            if trend < -0.05:
                return True
        
        return False
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_id": self.event.id,
            "event_title": self.event.title,
            "priority": self.priority.name,
            "scheduled_step": self.scheduled_step,
            "actual_step": self.actual_step,
            "is_active": self.is_active,
            "is_complete": self.is_complete,
            "linked_events_count": len(self.linked_event_ids),
            "effective_media_coverage": self.effective_media_coverage,
            "effective_sentiment_bias": (
                self.effective_sentiment_bias.value 
                if self.effective_sentiment_bias else None
            ),
            "base_intensity": self.base_intensity,
            "current_intensity": self.current_intensity,
            "stack_count": self.stack_count,
            "max_stacks": self.max_stacks,
            "influenced_by_count": len(self.influenced_by_events),
            "influenced_count": len(self.influenced_events),
            "activation_trigger": self.activation_trigger,
        }


@dataclass
class CouplingVisualization:
    step: int = 0
    
    event_nodes: List[Dict[str, Any]] = field(default_factory=list)
    relation_links: List[Dict[str, Any]] = field(default_factory=list)
    
    active_event_ids: List[str] = field(default_factory=list)
    stacked_events: List[str] = field(default_factory=list)
    
    total_coverage: float = 0.0
    avg_intensity: float = 0.0


@dataclass
class CouplingSnapshot:
    step: int = 0
    active_events: List[str] = field(default_factory=list)
    pending_events: List[str] = field(default_factory=list)
    completed_events: List[str] = field(default_factory=list)
    
    active_relations: List[Dict] = field(default_factory=list)
    
    total_interactions_from_events: int = 0
    total_opinion_shifts: int = 0
    
    event_intensities: Dict[str, float] = field(default_factory=dict)
    
    created_at: datetime = field(default_factory=datetime.now)


class DynamicStackManager:
    def __init__(
        self,
        max_stacks_per_event: int = 5,
        stack_multiplier: float = 0.25,
        max_total_intensity: float = 10.0,
    ):
        self._max_stacks_per_event = max_stacks_per_event
        self._stack_multiplier = stack_multiplier
        self._max_total_intensity = max_total_intensity
        
        self._stack_history: Dict[str, List[int]] = {}
        self._total_stacked_intensity: float = 0.0
    
    def calculate_stack_effect(
        self,
        event_id: str,
        base_intensity: float,
        relation: Optional[EventRelation] = None,
    ) -> Tuple[float, bool]:
        if event_id not in self._stack_history:
            self._stack_history[event_id] = []
        
        current_stacks = len(self._stack_history[event_id])
        if current_stacks >= self._max_stacks_per_event:
            return 0.0, False
        
        stack_bonus = base_intensity * self._stack_multiplier
        
        if relation:
            if relation.relation_type == EventRelationType.SYNERGISTIC:
                stack_bonus *= 1.5
            elif relation.relation_type == EventRelationType.AMPLIFYING:
                stack_bonus *= 2.0
        
        if self._total_stacked_intensity + stack_bonus > self._max_total_intensity:
            return 0.0, False
        
        self._total_stacked_intensity += stack_bonus
        
        return stack_bonus, True
    
    def record_stack(self, event_id: str, step: int):
        if event_id not in self._stack_history:
            self._stack_history[event_id] = []
        self._stack_history[event_id].append(step)
    
    def get_stack_count(self, event_id: str) -> int:
        return len(self._stack_history.get(event_id, []))
    
    def clear(self):
        self._stack_history.clear()
        self._total_stacked_intensity = 0.0


class EventCouplingEngine:
    def __init__(
        self,
        seed_manager: Optional[SeedManager] = None,
        max_events: int = 20,
        max_stacks_per_event: int = 5,
        stack_multiplier: float = 0.25,
        max_total_intensity: float = 10.0,
        intensity_decay_base: float = 0.1,
    ):
        self._seed = seed_manager or SeedManager.get_global()
        
        self._max_events = TypeValidator.validate_int(
            max_events, min_val=1, field_name="max_events"
        )
        
        self._event_queue: Dict[str, CoupledEvent] = {}
        self._event_relations: Dict[str, EventRelation] = {}
        
        self._active_events: List[str] = []
        self._pending_events: List[str] = []
        self._completed_events: List[str] = []
        
        self._stack_manager = DynamicStackManager(
            max_stacks_per_event=max_stacks_per_event,
            stack_multiplier=stack_multiplier,
            max_total_intensity=max_total_intensity,
        )
        
        self._intensity_decay_base = TypeValidator.validate_float(
            intensity_decay_base, 0.0, 0.5, "intensity_decay_base"
        )
        
        self._snapshots: SizedDict = SizedDict(100)
        self._visualization_history: SizedDict = SizedDict(50)
        
        self._current_step: int = 0
        
        self._relation_type_modifiers: Dict[EventRelationType, float] = {
            EventRelationType.CAUSE_EFFECT: 1.2,
            EventRelationType.RELATED_TOPIC: 1.0,
            EventRelationType.CONTRASTING: 0.8,
            EventRelationType.SEQUEL: 0.9,
            EventRelationType.SYNERGISTIC: 1.5,
            EventRelationType.COMPETING: -0.5,
            EventRelationType.AMPLIFYING: 2.0,
        }
        
        logger.info(
            f"EventCouplingEngine initialized: max_events={self._max_events}, "
            f"stack_multiplier={stack_multiplier}"
        )
    
    @timed_execution
    def add_event(
        self,
        event: Event,
        scheduled_step: int = 0,
        priority: EventPriority = EventPriority.MEDIUM,
        linked_events: List[str] = None,
        base_intensity: float = 1.0,
        intensity_decay_rate: Optional[float] = None,
        stackable: bool = True,
    ) -> CoupledEvent:
        if len(self._event_queue) >= self._max_events:
            logger.warning(
                f"Event queue full ({self._max_events}), "
                f"cannot add new event: {event.title}"
            )
            return None
        
        coupled_event = CoupledEvent(
            event=event,
            priority=priority,
            scheduled_step=scheduled_step,
            linked_event_ids=linked_events or [],
            base_intensity=base_intensity,
            intensity_decay_rate=intensity_decay_rate or self._intensity_decay_base,
            stackable=stackable,
        )
        
        self._event_queue[event.id] = coupled_event
        
        if scheduled_step <= self._current_step:
            self._pending_events.append(event.id)
        else:
            self._pending_events.insert(0, event.id)
        
        logger.info(
            f"Added event to queue: {event.title}, "
            f"scheduled_step={scheduled_step}, priority={priority.name}, "
            f"intensity={base_intensity}"
        )
        
        return coupled_event
    
    @timed_execution
    def add_relation(
        self,
        source_event_id: str,
        target_event_id: str,
        relation_type: EventRelationType = EventRelationType.RELATED_TOPIC,
        coupling_strength: float = 0.5,
        delay_steps: int = 0,
        delay_variable: bool = False,
        max_delay_steps: int = 10,
        trigger_condition: Optional[EventTriggerCondition] = None,
        priority_bonus: int = 0,
        intensity_weight: float = 1.0,
    ) -> Optional[EventRelation]:
        if source_event_id not in self._event_queue:
            logger.warning(f"Source event not found: {source_event_id}")
            return None
        
        if target_event_id not in self._event_queue:
            logger.warning(f"Target event not found: {target_event_id}")
            return None
        
        relation = EventRelation(
            source_event_id=source_event_id,
            target_event_id=target_event_id,
            relation_type=relation_type,
            coupling_strength=coupling_strength,
            delay_steps=delay_steps,
            delay_variable=delay_variable,
            max_delay_steps=max_delay_steps,
            trigger_condition=trigger_condition,
            priority_bonus=priority_bonus,
            intensity_weight=intensity_weight,
        )
        
        relation_id = f"{source_event_id}_{target_event_id}"
        self._event_relations[relation_id] = relation
        
        source_coupled = self._event_queue.get(source_event_id)
        if source_coupled and target_event_id not in source_coupled.linked_event_ids:
            source_coupled.linked_event_ids.append(target_event_id)
            if target_event_id not in source_coupled.influenced_events:
                source_coupled.influenced_events.append(target_event_id)
        
        target_coupled = self._event_queue.get(target_event_id)
        if target_coupled and source_event_id not in target_coupled.influenced_by_events:
            target_coupled.influenced_by_events.append(source_event_id)
        
        logger.info(
            f"Added event relation: {source_event_id} -> {target_event_id}, "
            f"type={relation_type.value}, strength={coupling_strength}, "
            f"delay={delay_steps}"
        )
        
        return relation
    
    @timed_execution
    def get_events_for_step(
        self,
        step: int,
        context: Dict[str, Any] = None,
    ) -> List[Event]:
        self._current_step = step
        context = context or {}
        
        self._update_active_events_intensity(step, context)
        
        events_to_process: List[Event] = []
        activated_events: List[str] = []
        
        for event_id, coupled_event in self._event_queue.items():
            if coupled_event.is_active or coupled_event.is_complete:
                continue
            
            if coupled_event.scheduled_step <= step:
                should_activate, trigger_reason, delay_used = self._should_activate_event(
                    coupled_event, step, context
                )
                
                if should_activate:
                    stacked = self._check_for_stacking(coupled_event, context)
                    
                    self._activate_event(
                        coupled_event, step, context, trigger_reason, delay_used, stacked
                    )
                    events_to_process.append(coupled_event.get_effective_event())
                    activated_events.append(event_id)
        
        for event_id in activated_events:
            self._propagate_relation_effects(event_id, context)
        
        self._check_for_deactivation(step)
        
        self._take_snapshot(events_to_process, context)
        self._record_visualization(step)
        
        logger.info(
            f"Step {step}: Activated {len(events_to_process)} events, "
            f"active={len(self._active_events)}, pending={len(self._pending_events)}, "
            f"completed={len(self._completed_events)}"
        )
        
        return events_to_process
    
    def _should_activate_event(
        self,
        coupled_event: CoupledEvent,
        step: int,
        context: Dict[str, Any],
    ) -> Tuple[bool, Optional[str], int]:
        incoming_relations = self._get_incoming_relations(coupled_event.event.id)
        
        if not incoming_relations:
            return True, "scheduled", 0
        
        trigger_reason = None
        actual_delay = 0
        
        for relation in incoming_relations:
            source_coupled = self._event_queue.get(relation.source_event_id)
            if not source_coupled:
                continue
            
            if relation.trigger_condition:
                if not source_coupled.is_complete:
                    if not source_coupled.is_active:
                        continue
                
                if relation.trigger_condition.evaluate(context):
                    trigger_reason = "condition_met"
                else:
                    return False, None, 0
            else:
                if not source_coupled.is_active and not source_coupled.is_complete:
                    return False, None, 0
            
            if relation.delay_steps > 0:
                if source_coupled.actual_step is None:
                    return False, None, 0
                
                if relation.delay_variable:
                    source_intensity = source_coupled.current_intensity
                    variable_delay = int(
                        relation.delay_steps * (2.0 - min(1.5, source_intensity))
                    )
                    actual_delay = min(relation.max_delay_steps, variable_delay)
                else:
                    actual_delay = relation.delay_steps
                
                required_activation_step = source_coupled.actual_step + actual_delay
                
                if step < required_activation_step:
                    return False, None, 0
                
                trigger_reason = f"delay_elapsed_{actual_delay}"
        
        return True, trigger_reason or "scheduled", actual_delay
    
    def _check_for_stacking(
        self,
        coupled_event: CoupledEvent,
        context: Dict[str, Any],
    ) -> bool:
        if not coupled_event.stackable:
            return False
        
        incoming_relations = self._get_incoming_relations(coupled_event.event.id)
        active_sources = [
            r for r in incoming_relations
            if self._event_queue.get(r.source_event_id)
            and self._event_queue[r.source_event_id].is_active
        ]
        
        if not active_sources:
            return False
        
        stacked = False
        for relation in active_sources:
            source_coupled = self._event_queue[relation.source_event_id]
            stack_bonus, success = self._stack_manager.calculate_stack_effect(
                coupled_event.event.id,
                source_coupled.current_intensity,
                relation,
            )
            
            if success:
                coupled_event.current_intensity += stack_bonus
                coupled_event.stack_count = self._stack_manager.get_stack_count(coupled_event.event.id)
                self._stack_manager.record_stack(coupled_event.event.id, self._current_step)
                stacked = True
                
                logger.debug(
                    f"Event {coupled_event.event.title} stacked with {relation.source_event_id}, "
                    f"new intensity={coupled_event.current_intensity}"
                )
        
        return stacked
    
    def _activate_event(
        self,
        coupled_event: CoupledEvent,
        step: int,
        context: Dict[str, Any],
        trigger_reason: Optional[str],
        delay_used: int,
        is_stacked: bool,
    ):
        coupled_event.is_active = True
        coupled_event.actual_step = step
        coupled_event.activation_context = dict(context)
        coupled_event.activation_trigger = trigger_reason
        coupled_event.activation_delay_used = delay_used
        
        incoming_relations = self._get_incoming_relations(coupled_event.event.id)
        
        for relation in incoming_relations:
            if relation.coupling_strength > 0:
                source_coupled = self._event_queue.get(relation.source_event_id)
                if not source_coupled:
                    continue
                
                coupling_factor = relation.get_coupling_factor(
                    source_coupled.current_intensity
                )
                
                base_coverage = coupled_event.effective_media_coverage
                
                if relation.relation_type == EventRelationType.COMPETING:
                    coupled_event.effective_media_coverage = max(
                        0.1,
                        base_coverage - abs(coupling_factor) * 0.5
                    )
                else:
                    coupled_event.effective_media_coverage = min(
                        3.0,
                        base_coverage + coupling_factor * 0.5
                    )
                
                if relation.relation_type == EventRelationType.SYNERGISTIC:
                    coupled_event.effective_media_coverage = min(
                        3.0,
                        coupled_event.effective_media_coverage * 1.3
                    )
                elif relation.relation_type == EventRelationType.AMPLIFYING:
                    coupled_event.effective_media_coverage = min(
                        3.0,
                        coupled_event.effective_media_coverage * 1.5
                    )
                
                source_bias = source_coupled.event.sentiment_bias.value
                target_bias = coupled_event.event.sentiment_bias.value
                
                if relation.relation_type == EventRelationType.RELATED_TOPIC:
                    avg_bias = (source_bias * 0.7 + target_bias * 0.3)
                    coupled_event.effective_sentiment_bias = Sentiment.from_value(
                        int(max(-2, min(2, round(avg_bias))))
                    )
                
                elif relation.relation_type == EventRelationType.CONTRASTING:
                    if source_bias != 0:
                        coupled_event.effective_sentiment_bias = Sentiment.from_value(
                            -source_bias
                        )
                
                elif relation.relation_type == EventRelationType.AMPLIFYING:
                    amplified_bias = target_bias * (1.0 + coupling_factor * 0.5)
                    coupled_event.effective_sentiment_bias = Sentiment.from_value(
                        int(max(-2, min(2, round(amplified_bias))))
                    )
                
                if relation.priority_bonus > 0:
                    current_priority_value = coupled_event.priority.value
                    new_priority_value = min(
                        EventPriority.CRITICAL.value,
                        current_priority_value + relation.priority_bonus
                    )
                    coupled_event.priority = EventPriority(new_priority_value)
        
        event_id = coupled_event.event.id
        
        if event_id in self._pending_events:
            self._pending_events.remove(event_id)
        
        if event_id not in self._active_events:
            self._active_events.append(event_id)
        
        initial_history = EventIntensityHistory(
            step=step,
            intensity=coupled_event.current_intensity,
            coverage_modifier=coupled_event.effective_media_coverage,
            active_agents_count=context.get("active_agents", 0),
            opinion_shift_magnitude=context.get("opinion_shift", 0.0),
        )
        coupled_event.intensity_history.append(initial_history)
        
        logger.info(
            f"Event activated: {coupled_event.event.title} at step {step}, "
            f"trigger={trigger_reason}, stacked={is_stacked}, "
            f"coverage={coupled_event.effective_media_coverage:.2f}, "
            f"intensity={coupled_event.current_intensity:.2f}"
        )
    
    def _update_active_events_intensity(self, step: int, context: Dict[str, Any]):
        for event_id in self._active_events:
            coupled_event = self._event_queue.get(event_id)
            if not coupled_event or not coupled_event.is_active:
                continue
            
            active_agents = context.get("active_agents", 0)
            opinion_shift = context.get("opinion_shift", 0.0)
            
            coupled_event.update_intensity(
                step=step,
                active_agents=active_agents,
                opinion_shift=opinion_shift,
            )
    
    def _propagate_relation_effects(
        self,
        source_event_id: str,
        context: Dict[str, Any],
    ):
        source_coupled = self._event_queue.get(source_event_id)
        if not source_coupled:
            return
        
        outgoing_relations = self._get_outgoing_relations(source_event_id)
        
        for relation in outgoing_relations:
            target_coupled = self._event_queue.get(relation.target_event_id)
            if not target_coupled:
                continue
            
            if target_coupled.is_active:
                if target_coupled.stackable:
                    stack_bonus, success = self._stack_manager.calculate_stack_effect(
                        target_coupled.event.id,
                        source_coupled.current_intensity,
                        relation,
                    )
                    
                    if success:
                        target_coupled.current_intensity += stack_bonus
                        target_coupled.stack_count = self._stack_manager.get_stack_count(
                            target_coupled.event.id
                        )
                        self._stack_manager.record_stack(
                            target_coupled.event.id, self._current_step
                        )
                        
                        logger.info(
                            f"Active event {target_coupled.event.title} "
                            f"stacked with {source_event_id}, "
                            f"new intensity={target_coupled.current_intensity:.2f}"
                        )
                continue
            
            if relation.trigger_condition:
                if relation.trigger_condition.evaluate(context):
                    if relation.delay_variable:
                        source_intensity = source_coupled.current_intensity
                        variable_delay = int(
                            relation.delay_steps * (2.0 - min(1.5, source_intensity))
                        )
                        actual_delay = min(relation.max_delay_steps, variable_delay)
                    else:
                        actual_delay = relation.delay_steps
                    
                    if actual_delay == 0:
                        target_coupled.scheduled_step = self._current_step
                    else:
                        target_coupled.scheduled_step = self._current_step + actual_delay
                    
                    if relation.relation_type == EventRelationType.CAUSE_EFFECT:
                        new_priority = min(
                            EventPriority.CRITICAL.value,
                            target_coupled.priority.value + 1
                        )
                        target_coupled.priority = EventPriority(new_priority)
                    
                    if target_coupled.event.id not in self._pending_events:
                        self._pending_events.append(target_coupled.event.id)
                    
                    logger.info(
                        f"Event {source_event_id} triggered {relation.target_event_id} "
                        f"for step {target_coupled.scheduled_step}, delay={actual_delay}"
                    )
    
    def _check_for_deactivation(self, step: int):
        events_to_deactivate = []
        
        for event_id in self._active_events:
            coupled_event = self._event_queue.get(event_id)
            if not coupled_event:
                continue
            
            if coupled_event.should_deactivate():
                events_to_deactivate.append(event_id)
        
        for event_id in events_to_deactivate:
            self.mark_event_complete(event_id)
    
    def _get_incoming_relations(self, event_id: str) -> List[EventRelation]:
        return [
            r for r in self._event_relations.values()
            if r.target_event_id == event_id
        ]
    
    def _get_outgoing_relations(self, event_id: str) -> List[EventRelation]:
        return [
            r for r in self._event_relations.values()
            if r.source_event_id == event_id
        ]
    
    def _take_snapshot(
        self,
        events_processed: List[Event],
        context: Dict[str, Any],
    ):
        event_intensities = {}
        for event_id in self._active_events:
            coupled = self._event_queue.get(event_id)
            if coupled:
                event_intensities[event_id] = coupled.current_intensity
        
        snapshot = CouplingSnapshot(
            step=self._current_step,
            active_events=self._active_events.copy(),
            pending_events=self._pending_events.copy(),
            completed_events=self._completed_events.copy(),
            active_relations=[r.to_dict() for r in self._event_relations.values()],
            total_interactions_from_events=context.get("total_interactions", 0),
            total_opinion_shifts=context.get("opinion_shifts", 0),
            event_intensities=event_intensities,
        )
        
        self._snapshots[f"step_{self._current_step}"] = snapshot
    
    def _record_visualization(self, step: int):
        event_nodes = []
        relation_links = []
        
        for event_id, coupled in self._event_queue.items():
            node_info = {
                "id": event_id,
                "name": coupled.event.title,
                "status": "active" if coupled.is_active else (
                    "completed" if coupled.is_complete else "pending"
                ),
                "priority": coupled.priority.name,
                "intensity": coupled.current_intensity,
                "coverage": coupled.effective_media_coverage,
                "stack_count": coupled.stack_count,
                "scheduled_step": coupled.scheduled_step,
                "actual_step": coupled.actual_step,
            }
            event_nodes.append(node_info)
        
        for rel in self._event_relations.values():
            link_info = {
                "source": rel.source_event_id,
                "target": rel.target_event_id,
                "type": rel.relation_type.value,
                "strength": rel.coupling_strength,
                "delay": rel.delay_steps,
                "weight": rel.intensity_weight,
            }
            relation_links.append(link_info)
        
        stacked_events = [
            eid for eid, coupled in self._event_queue.items()
            if coupled.stack_count > 0
        ]
        
        total_coverage = sum(
            coupled.effective_media_coverage
            for coupled in self._event_queue.values()
            if coupled.is_active
        )
        
        active_intensities = [
            coupled.current_intensity
            for coupled in self._event_queue.values()
            if coupled.is_active
        ]
        avg_intensity = sum(active_intensities) / max(1, len(active_intensities))
        
        viz = CouplingVisualization(
            step=step,
            event_nodes=event_nodes,
            relation_links=relation_links,
            active_event_ids=self._active_events.copy(),
            stacked_events=stacked_events,
            total_coverage=total_coverage,
            avg_intensity=avg_intensity,
        )
        
        self._visualization_history[f"step_{step}"] = viz
    
    def mark_event_complete(self, event_id: str):
        coupled_event = self._event_queue.get(event_id)
        if coupled_event:
            coupled_event.is_active = False
            coupled_event.is_complete = True
            
            if event_id in self._active_events:
                self._active_events.remove(event_id)
            if event_id not in self._completed_events:
                self._completed_events.append(event_id)
            
            logger.info(
                f"Event marked complete: {coupled_event.event.title}, "
                f"final_intensity={coupled_event.current_intensity:.2f}, "
                f"stacks={coupled_event.stack_count}"
            )
    
    def get_active_events(self) -> List[CoupledEvent]:
        return [
            self._event_queue[eid] 
            for eid in self._active_events
            if eid in self._event_queue
        ]
    
    def get_pending_events(self) -> List[CoupledEvent]:
        return [
            self._event_queue[eid] 
            for eid in self._pending_events
            if eid in self._event_queue
        ]
    
    def get_completed_events(self) -> List[CoupledEvent]:
        return [
            self._event_queue[eid] 
            for eid in self._completed_events
            if eid in self._event_queue
        ]
    
    def get_event_relations(self) -> List[EventRelation]:
        return list(self._event_relations.values())
    
    def get_visualization_data(self, step: Optional[int] = None) -> Optional[CouplingVisualization]:
        if step is not None:
            return self._visualization_history.get(f"step_{step}")
        
        if self._visualization_history:
            return list(self._visualization_history.values())[-1]
        
        return None
    
    def get_combined_visualization(self) -> Dict[str, Any]:
        all_nodes: Dict[str, Dict] = {}
        all_links: List[Dict] = []
        
        for viz in self._visualization_history.values():
            for node in viz.event_nodes:
                if node["id"] not in all_nodes:
                    all_nodes[node["id"]] = node
                else:
                    if node["status"] == "active":
                        all_nodes[node["id"]] = node
            
            for link in viz.relation_links:
                link_key = f"{link['source']}_{link['target']}"
                if not any(
                    f"{l['source']}_{l['target']}" == link_key
                    for l in all_links
                ):
                    all_links.append(link)
        
        active_ids = set()
        for viz in self._visualization_history.values():
            active_ids.update(viz.active_event_ids)
        
        return {
            "nodes": list(all_nodes.values()),
            "links": all_links,
            "all_active_event_ids": list(active_ids),
            "total_viz_steps": len(self._visualization_history),
        }
    
    def get_coupling_summary(self) -> Dict[str, Any]:
        active_intensities = [
            c.current_intensity for c in self.get_active_events()
        ]
        
        return {
            "current_step": self._current_step,
            "total_events": len(self._event_queue),
            "active_events": len(self._active_events),
            "pending_events": len(self._pending_events),
            "completed_events": len(self._completed_events),
            "total_relations": len(self._event_relations),
            "snapshot_count": len(self._snapshots),
            "avg_active_intensity": (
                sum(active_intensities) / max(1, len(active_intensities))
            ) if active_intensities else 0.0,
            "max_active_intensity": max(active_intensities) if active_intensities else 0.0,
            "stacked_events_count": sum(
                1 for c in self._event_queue.values() if c.stack_count > 0
            ),
        }
    
    def generate_scenario_report(self) -> Dict[str, Any]:
        events_by_step: Dict[int, List[str]] = {}
        for event_id, coupled in self._event_queue.items():
            step = coupled.actual_step or coupled.scheduled_step
            if step not in events_by_step:
                events_by_step[step] = []
            events_by_step[step].append(coupled.event.title)
        
        timeline = []
        for step in sorted(events_by_step.keys()):
            timeline.append({
                "step": step,
                "events": events_by_step[step],
            })
        
        relations = []
        for rel in self._event_relations.values():
            source = self._event_queue.get(rel.source_event_id)
            target = self._event_queue.get(rel.target_event_id)
            relations.append({
                "source": source.event.title if source else rel.source_event_id,
                "target": target.event.title if target else rel.target_event_id,
                "type": rel.relation_type.value,
                "strength": rel.coupling_strength,
                "delay": rel.delay_steps,
                "variable_delay": rel.delay_variable,
                "intensity_weight": rel.intensity_weight,
            })
        
        intensity_trends = {}
        for event_id, coupled in self._event_queue.items():
            if coupled.intensity_history:
                intensity_trends[event_id] = {
                    "title": coupled.event.title,
                    "trend": [
                        {"step": h.step, "intensity": h.intensity}
                        for h in coupled.intensity_history
                    ],
                    "final_intensity": coupled.current_intensity,
                    "peak_intensity": max(
                        h.intensity for h in coupled.intensity_history
                    ) if coupled.intensity_history else 0.0,
                }
        
        return {
            "summary": self.get_coupling_summary(),
            "timeline": timeline,
            "event_relations": relations,
            "events": [
                coupled.to_dict() 
                for coupled in self._event_queue.values()
            ],
            "intensity_trends": intensity_trends,
            "visualization": self.get_combined_visualization(),
        }
    
    def clear(self):
        self._event_queue.clear()
        self._event_relations.clear()
        self._active_events.clear()
        self._pending_events.clear()
        self._completed_events.clear()
        self._snapshots.clear()
        self._visualization_history.clear()
        self._stack_manager.clear()
        self._current_step = 0
        
        logger.info("EventCouplingEngine cleared")


_coupling_engine_instance: Optional[EventCouplingEngine] = None
_coupling_lock = __import__('threading').Lock()


def get_event_coupling_engine(
    seed_manager: Optional[SeedManager] = None,
    max_events: int = 20,
    max_stacks_per_event: int = 5,
    stack_multiplier: float = 0.25,
) -> EventCouplingEngine:
    global _coupling_engine_instance
    
    with _coupling_lock:
        if _coupling_engine_instance is None:
            _coupling_engine_instance = EventCouplingEngine(
                seed_manager=seed_manager,
                max_events=max_events,
                max_stacks_per_event=max_stacks_per_event,
                stack_multiplier=stack_multiplier,
            )
        
        return _coupling_engine_instance


def reset_event_coupling_engine():
    global _coupling_engine_instance
    
    with _coupling_lock:
        if _coupling_engine_instance:
            _coupling_engine_instance.clear()
        _coupling_engine_instance = None
    
    logger.info("EventCouplingEngine reset")
