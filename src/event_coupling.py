from typing import List, Dict, Optional, Any, Tuple, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import uuid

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
    ):
        self.condition_type = condition_type
        self.threshold = threshold
        self.condition_func = condition_func
    
    def evaluate(self, context: Dict[str, Any]) -> bool:
        if self.condition_func:
            return self.condition_func(context)
        
        if self.condition_type == "opinion_shift":
            shift = context.get("opinion_shift", 0.0)
            return abs(shift) >= self.threshold
        
        elif self.condition_type == "engagement_rate":
            engagement = context.get("engagement_rate", 0.0)
            return engagement >= self.threshold
        
        elif self.condition_type == "polarization":
            polarization = context.get("polarization", 0.0)
            return polarization >= self.threshold
        
        elif self.condition_type == "step_count":
            step = context.get("step", 0)
            return step >= int(self.threshold)
        
        return False


@dataclass
class EventRelation:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    
    source_event_id: str = ""
    target_event_id: str = ""
    
    relation_type: EventRelationType = EventRelationType.RELATED_TOPIC
    
    coupling_strength: float = 0.5
    
    delay_steps: int = 0
    
    trigger_condition: Optional[EventTriggerCondition] = None
    
    def __post_init__(self):
        if isinstance(self.relation_type, str):
            self.relation_type = EventRelationType(self.relation_type)
        
        self.coupling_strength = TypeValidator.validate_float(
            self.coupling_strength, 0.0, 1.0, "coupling_strength"
        )
        self.delay_steps = TypeValidator.validate_int(
            self.delay_steps, min_val=0, field_name="delay_steps"
        )
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "source_event_id": self.source_event_id,
            "target_event_id": self.target_event_id,
            "relation_type": self.relation_type.value,
            "coupling_strength": self.coupling_strength,
            "delay_steps": self.delay_steps,
            "has_trigger_condition": self.trigger_condition is not None,
        }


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
            self.effective_media_coverage, 0.0, 2.0, "effective_media_coverage"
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
        }


@dataclass
class CouplingSnapshot:
    step: int = 0
    active_events: List[str] = field(default_factory=list)
    pending_events: List[str] = field(default_factory=list)
    completed_events: List[str] = field(default_factory=list)
    
    active_relations: List[Dict] = field(default_factory=list)
    
    total_interactions_from_events: int = 0
    total_opinion_shifts: int = 0
    
    created_at: datetime = field(default_factory=datetime.now)


class EventCouplingEngine:
    def __init__(
        self,
        seed_manager: Optional[SeedManager] = None,
        max_events: int = 20,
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
        
        self._snapshots: SizedDict = SizedDict(100)
        
        self._current_step: int = 0
        
        logger.info(
            f"EventCouplingEngine initialized: max_events={self._max_events}"
        )
    
    @timed_execution
    def add_event(
        self,
        event: Event,
        scheduled_step: int = 0,
        priority: EventPriority = EventPriority.MEDIUM,
        linked_events: List[str] = None,
        coupling_strength: float = 0.5,
        delay_steps: int = 0,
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
        )
        
        self._event_queue[event.id] = coupled_event
        
        if scheduled_step <= self._current_step:
            self._pending_events.append(event.id)
        else:
            self._pending_events.insert(0, event.id)
        
        logger.info(
            f"Added event to queue: {event.title}, "
            f"scheduled_step={scheduled_step}, priority={priority.name}"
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
        trigger_condition: Optional[EventTriggerCondition] = None,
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
            trigger_condition=trigger_condition,
        )
        
        relation_id = f"{source_event_id}_{target_event_id}"
        self._event_relations[relation_id] = relation
        
        source_coupled = self._event_queue.get(source_event_id)
        if source_coupled and target_event_id not in source_coupled.linked_event_ids:
            source_coupled.linked_event_ids.append(target_event_id)
        
        logger.info(
            f"Added event relation: {source_event_id} -> {target_event_id}, "
            f"type={relation_type.value}, strength={coupling_strength}"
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
        
        events_to_process: List[Event] = []
        activated_events: List[str] = []
        
        for event_id, coupled_event in self._event_queue.items():
            if coupled_event.is_active or coupled_event.is_complete:
                continue
            
            if coupled_event.scheduled_step <= step:
                should_activate = True
                
                relations = self._get_incoming_relations(event_id)
                for relation in relations:
                    if relation.trigger_condition:
                        source_coupled = self._event_queue.get(relation.source_event_id)
                        if source_coupled and not source_coupled.is_complete:
                            continue
                        
                        if not relation.trigger_condition.evaluate(context):
                            should_activate = False
                            break
                    
                    if relation.delay_steps > 0:
                        source_coupled = self._event_queue.get(relation.source_event_id)
                        if source_coupled and source_coupled.actual_step:
                            if step < source_coupled.actual_step + relation.delay_steps:
                                should_activate = False
                                break
                
                if should_activate:
                    self._activate_event(coupled_event, step, context, relations)
                    events_to_process.append(coupled_event.get_effective_event())
                    activated_events.append(event_id)
        
        for event_id in activated_events:
            self._propagate_relation_effects(event_id, context)
        
        self._take_snapshot(events_to_process, context)
        
        logger.info(
            f"Step {step}: Activated {len(events_to_process)} events, "
            f"pending={len(self._pending_events)}"
        )
        
        return events_to_process
    
    def _activate_event(
        self,
        coupled_event: CoupledEvent,
        step: int,
        context: Dict[str, Any],
        incoming_relations: List[EventRelation],
    ):
        coupled_event.is_active = True
        coupled_event.actual_step = step
        coupled_event.activation_context = dict(context)
        
        for relation in incoming_relations:
            if relation.coupling_strength > 0:
                base_coverage = coupled_event.effective_media_coverage
                coupled_event.effective_media_coverage = min(
                    2.0,
                    base_coverage + relation.coupling_strength * 0.5
                )
                
                if relation.relation_type == EventRelationType.SYNERGISTIC:
                    coupled_event.effective_media_coverage = min(
                        2.0,
                        coupled_event.effective_media_coverage * 1.5
                    )
                
                source_coupled = self._event_queue.get(relation.source_event_id)
                if source_coupled:
                    source_bias = source_coupled.event.sentiment_bias.value
                    target_bias = coupled_event.event.sentiment_bias.value
                    
                    if relation.relation_type == EventRelationType.RELATED_TOPIC:
                        avg_bias = (source_bias + target_bias) / 2
                        coupled_event.effective_sentiment_bias = Sentiment.from_value(int(avg_bias))
                    
                    elif relation.relation_type == EventRelationType.CONTRASTING:
                        if source_bias != 0:
                            coupled_event.effective_sentiment_bias = Sentiment.from_value(-source_bias)
        
        if coupled_event.event.id in self._pending_events:
            self._pending_events.remove(coupled_event.event.id)
        
        if coupled_event.event.id not in self._active_events:
            self._active_events.append(coupled_event.event.id)
    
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
            if not target_coupled or target_coupled.is_active:
                continue
            
            if relation.trigger_condition:
                if relation.trigger_condition.evaluate(context):
                    if relation.delay_steps == 0:
                        target_coupled.scheduled_step = self._current_step
                    else:
                        target_coupled.scheduled_step = self._current_step + relation.delay_steps
                    
                    if relation.relation_type == EventRelationType.CAUSE_EFFECT:
                        target_coupled.priority = EventPriority.HIGH
                    
                    logger.info(
                        f"Event {source_event_id} triggered {relation.target_event_id} "
                        f"for step {target_coupled.scheduled_step}"
                    )
    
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
        snapshot = CouplingSnapshot(
            step=self._current_step,
            active_events=self._active_events.copy(),
            pending_events=self._pending_events.copy(),
            completed_events=self._completed_events.copy(),
            active_relations=[r.to_dict() for r in self._event_relations.values()],
            total_interactions_from_events=context.get("total_interactions", 0),
            total_opinion_shifts=context.get("opinion_shifts", 0),
        )
        
        self._snapshots[f"step_{self._current_step}"] = snapshot
    
    def mark_event_complete(self, event_id: str):
        coupled_event = self._event_queue.get(event_id)
        if coupled_event:
            coupled_event.is_active = False
            coupled_event.is_complete = True
            
            if event_id in self._active_events:
                self._active_events.remove(event_id)
            if event_id not in self._completed_events:
                self._completed_events.append(event_id)
            
            logger.info(f"Event marked complete: {event_id}")
    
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
    
    def get_coupling_summary(self) -> Dict[str, Any]:
        return {
            "current_step": self._current_step,
            "total_events": len(self._event_queue),
            "active_events": len(self._active_events),
            "pending_events": len(self._pending_events),
            "completed_events": len(self._completed_events),
            "total_relations": len(self._event_relations),
            "snapshot_count": len(self._snapshots),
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
            })
        
        return {
            "summary": self.get_coupling_summary(),
            "timeline": timeline,
            "event_relations": relations,
            "events": [
                coupled.to_dict() 
                for coupled in self._event_queue.values()
            ],
        }
    
    def clear(self):
        self._event_queue.clear()
        self._event_relations.clear()
        self._active_events.clear()
        self._pending_events.clear()
        self._completed_events.clear()
        self._snapshots.clear()
        self._current_step = 0
        
        logger.info("EventCouplingEngine cleared")


_coupling_engine_instance: Optional[EventCouplingEngine] = None
_coupling_lock = __import__('threading').Lock()


def get_event_coupling_engine(
    seed_manager: Optional[SeedManager] = None,
    max_events: int = 20,
) -> EventCouplingEngine:
    global _coupling_engine_instance
    
    with _coupling_lock:
        if _coupling_engine_instance is None:
            _coupling_engine_instance = EventCouplingEngine(
                seed_manager=seed_manager,
                max_events=max_events,
            )
        
        return _coupling_engine_instance


def reset_event_coupling_engine():
    global _coupling_engine_instance
    
    with _coupling_lock:
        if _coupling_engine_instance:
            _coupling_engine_instance.clear()
        _coupling_engine_instance = None
    
    logger.info("EventCouplingEngine reset")
