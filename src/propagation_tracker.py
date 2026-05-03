from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from collections import OrderedDict
import uuid

from src.models import Agent, Sentiment, Event, SocialRole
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


class PropagatorType(Enum):
    EVENT = "event"
    AGENT = "agent"
    MEDIA = "media"
    OPINION_LEADER = "opinion_leader"


class PropagationStatus(Enum):
    SUSCEPTIBLE = "susceptible"
    EXPOSED = "exposed"
    INFECTED = "infected"
    RECOVERED = "recovered"


@dataclass
class KeyStatement:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    step: int = 0
    agent_id: str = ""
    agent_name: str = ""
    agent_role: SocialRole = SocialRole.ORDINARY_CITIZEN
    
    statement_type: str = "opinion"
    content: str = ""
    
    sentiment_before: Sentiment = Sentiment.NEUTRAL
    sentiment_after: Sentiment = Sentiment.NEUTRAL
    sentiment_shift: int = 0
    
    influence_source_type: str = ""
    influence_source_id: str = ""
    influence_source_name: str = ""
    
    impact_score: float = 0.0
    reach_count: int = 0
    
    created_at: datetime = field(default_factory=datetime.now)
    
    def __post_init__(self):
        if isinstance(self.agent_role, str):
            self.agent_role = SocialRole.from_string(self.agent_role)
        if isinstance(self.sentiment_before, int):
            self.sentiment_before = Sentiment.from_value(self.sentiment_before)
        if isinstance(self.sentiment_after, int):
            self.sentiment_after = Sentiment.from_value(self.sentiment_after)
        
        self.impact_score = TypeValidator.validate_float(
            self.impact_score, 0.0, 1.0, "impact_score"
        )
        self.reach_count = TypeValidator.validate_int(
            self.reach_count, min_val=0, field_name="reach_count"
        )
        self.step = TypeValidator.validate_int(
            self.step, min_val=0, field_name="step"
        )
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "step": self.step,
            "agent_id": self.agent_id,
            "agent_name": self.agent_name,
            "agent_role": self.agent_role.value,
            "agent_role_display": self.agent_role.display_name,
            "statement_type": self.statement_type,
            "content": self.content,
            "sentiment_before": self.sentiment_before.value,
            "sentiment_before_display": self.sentiment_before.display_name,
            "sentiment_after": self.sentiment_after.value,
            "sentiment_after_display": self.sentiment_after.display_name,
            "sentiment_shift": self.sentiment_shift,
            "influence_source_type": self.influence_source_type,
            "influence_source_id": self.influence_source_id,
            "influence_source_name": self.influence_source_name,
            "impact_score": self.impact_score,
            "reach_count": self.reach_count,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


@dataclass
class PropagationNode:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    step: int = 0
    
    agent_id: str = ""
    agent_name: str = ""
    agent_role: SocialRole = SocialRole.ORDINARY_CITIZEN
    
    sentiment: Sentiment = Sentiment.NEUTRAL
    opinion_strength: float = 0.5
    
    parent_id: Optional[str] = None
    parent_name: Optional[str] = None
    influence_type: str = ""
    
    child_ids: List[str] = field(default_factory=list)
    
    propagation_depth: int = 0
    influence_score: float = 0.0
    reach_count: int = 0
    
    status: PropagationStatus = PropagationStatus.SUSCEPTIBLE
    
    def __post_init__(self):
        if isinstance(self.agent_role, str):
            self.agent_role = SocialRole.from_string(self.agent_role)
        if isinstance(self.sentiment, int):
            self.sentiment = Sentiment.from_value(self.sentiment)
        if isinstance(self.status, str):
            self.status = PropagationStatus(self.status)
        
        self.propagation_depth = TypeValidator.validate_int(
            self.propagation_depth, min_val=0, field_name="propagation_depth"
        )
        self.influence_score = TypeValidator.validate_float(
            self.influence_score, 0.0, 1.0, "influence_score"
        )
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "step": self.step,
            "agent_id": self.agent_id,
            "agent_name": self.agent_name,
            "agent_role": self.agent_role.value,
            "agent_role_display": self.agent_role.display_name,
            "sentiment": self.sentiment.value,
            "sentiment_display": self.sentiment.display_name,
            "opinion_strength": self.opinion_strength,
            "parent_id": self.parent_id,
            "parent_name": self.parent_name,
            "influence_type": self.influence_type,
            "child_count": len(self.child_ids),
            "propagation_depth": self.propagation_depth,
            "influence_score": self.influence_score,
            "reach_count": self.reach_count,
            "status": self.status.value,
        }


@dataclass
class PropagationPath:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    tipping_point_step: int = 0
    
    source_type: PropagatorType = PropagatorType.EVENT
    source_id: str = ""
    source_name: str = ""
    
    nodes: Dict[str, PropagationNode] = field(default_factory=dict)
    root_nodes: List[str] = field(default_factory=list)
    
    key_statements: List[KeyStatement] = field(default_factory=list)
    
    total_propagation_depth: int = 0
    total_affected_agents: int = 0
    total_interactions: int = 0
    
    created_at: datetime = field(default_factory=datetime.now)
    
    def __post_init__(self):
        if isinstance(self.source_type, str):
            self.source_type = PropagatorType(self.source_type)
        
        self.tipping_point_step = TypeValidator.validate_int(
            self.tipping_point_step, min_val=0, field_name="tipping_point_step"
        )
    
    def add_node(self, node: PropagationNode) -> str:
        if not isinstance(node, PropagationNode):
            raise ValidationError(
                f"Expected PropagationNode, got {type(node).__name__}", "node"
            )
        
        self.nodes[node.id] = node
        
        if node.parent_id is None:
            if node.id not in self.root_nodes:
                self.root_nodes.append(node.id)
        else:
            parent = self.nodes.get(node.parent_id)
            if parent and node.id not in parent.child_ids:
                parent.child_ids.append(node.id)
        
        if node.propagation_depth > self.total_propagation_depth:
            self.total_propagation_depth = node.propagation_depth
        
        if node.status == PropagationStatus.INFECTED:
            unique_agents = set(n.agent_id for n in self.nodes.values() 
                               if n.status == PropagationStatus.INFECTED)
            self.total_affected_agents = len(unique_agents)
        
        return node.id
    
    def add_key_statement(self, statement: KeyStatement):
        if not isinstance(statement, KeyStatement):
            raise ValidationError(
                f"Expected KeyStatement, got {type(statement).__name__}", "statement"
            )
        self.key_statements.append(statement)
    
    def get_path_from_node(self, node_id: str) -> List[PropagationNode]:
        if node_id not in self.nodes:
            return []
        
        path = []
        current_id = node_id
        
        while current_id is not None:
            node = self.nodes.get(current_id)
            if node:
                path.insert(0, node)
                current_id = node.parent_id
            else:
                break
        
        return path
    
    def get_critical_paths(self) -> List[List[PropagationNode]]:
        if not self.root_nodes:
            return []
        
        paths = []
        
        def dfs(node_id: str, current_path: List[PropagationNode]):
            node = self.nodes.get(node_id)
            if not node:
                return
            
            current_path.append(node)
            
            if not node.child_ids:
                paths.append(list(current_path))
            else:
                for child_id in node.child_ids:
                    dfs(child_id, current_path)
            
            current_path.pop()
        
        for root_id in self.root_nodes:
            dfs(root_id, [])
        
        paths.sort(key=lambda p: len(p), reverse=True)
        return paths
    
    def get_top_influencers(self, top_n: int = 10) -> List[Tuple[PropagationNode, float]]:
        influencers = []
        for node in self.nodes.values():
            score = node.influence_score + node.reach_count * 0.01
            influencers.append((node, score))
        
        influencers.sort(key=lambda x: x[1], reverse=True)
        return influencers[:min(top_n, len(influencers))]
    
    def to_dict(self, include_nodes: bool = True) -> Dict[str, Any]:
        result = {
            "id": self.id,
            "tipping_point_step": self.tipping_point_step,
            "source_type": self.source_type.value,
            "source_id": self.source_id,
            "source_name": self.source_name,
            "root_node_count": len(self.root_nodes),
            "total_nodes": len(self.nodes),
            "total_propagation_depth": self.total_propagation_depth,
            "total_affected_agents": self.total_affected_agents,
            "total_interactions": self.total_interactions,
            "key_statement_count": len(self.key_statements),
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
        
        if include_nodes:
            result["nodes"] = {k: v.to_dict() for k, v in self.nodes.items()}
            result["key_statements"] = [s.to_dict() for s in self.key_statements]
            result["critical_paths"] = [
                [n.to_dict() for n in path] 
                for path in self.get_critical_paths()[:5]
            ]
        
        return result


class PropagationTracker:
    def __init__(
        self,
        seed_manager: Optional[SeedManager] = None,
        max_paths: int = 50,
        max_statements: int = 1000,
    ):
        self._seed = seed_manager or SeedManager.get_global()
        
        self._max_paths = TypeValidator.validate_int(
            max_paths, min_val=1, field_name="max_paths"
        )
        self._max_statements = TypeValidator.validate_int(
            max_statements, min_val=1, field_name="max_statements"
        )
        
        self._propagation_paths: SizedDict = SizedDict(self._max_paths)
        self._key_statements: SizedDict = SizedDict(self._max_statements)
        
        self._node_lookup: Dict[str, PropagationNode] = {}
        self._agent_to_node: Dict[str, List[str]] = {}
        
        self._current_path: Optional[PropagationPath] = None
        
        logger.info(
            f"PropagationTracker initialized: max_paths={self._max_paths}, "
            f"max_statements={self._max_statements}"
        )
    
    @timed_execution
    def start_tracking(
        self,
        tipping_point_step: int,
        source_type: PropagatorType,
        source_id: str,
        source_name: str = "",
    ) -> PropagationPath:
        path = PropagationPath(
            tipping_point_step=tipping_point_step,
            source_type=source_type,
            source_id=source_id,
            source_name=source_name or source_id,
        )
        
        self._current_path = path
        self._propagation_paths[path.id] = path
        
        logger.info(
            f"Started tracking propagation for tipping point at step {tipping_point_step}, "
            f"source: {source_type.value} - {source_name}"
        )
        
        return path
    
    @timed_execution
    def track_propagation(
        self,
        agent: Agent,
        step: int,
        sentiment_before: Sentiment,
        sentiment_after: Sentiment,
        parent_agent: Optional[Agent] = None,
        influence_type: str = "social",
        event: Optional[Event] = None,
        statement_content: str = "",
    ) -> Optional[PropagationNode]:
        if self._current_path is None:
            return None
        
        TypeValidator.validate_int(step, min_val=0, field_name="step")
        
        if sentiment_before == sentiment_after:
            return None
        
        node = PropagationNode(
            step=step,
            agent_id=agent.id,
            agent_name=agent.name,
            agent_role=agent.role,
            sentiment=sentiment_after,
            opinion_strength=agent.opinion_strength,
            parent_id=None,
            parent_name=None,
            influence_type=influence_type,
            propagation_depth=0,
            influence_score=agent.influence_score,
            status=PropagationStatus.INFECTED,
        )
        
        if parent_agent:
            parent_nodes = self._agent_to_node.get(parent_agent.id, [])
            if parent_nodes:
                parent_node_id = parent_nodes[-1]
                parent_node = self._node_lookup.get(parent_node_id)
                if parent_node:
                    node.parent_id = parent_node_id
                    node.parent_name = parent_agent.name
                    node.propagation_depth = parent_node.propagation_depth + 1
        elif event:
            node.influence_type = "event"
        
        node_id = self._current_path.add_node(node)
        
        self._node_lookup[node_id] = node
        
        if agent.id not in self._agent_to_node:
            self._agent_to_node[agent.id] = []
        self._agent_to_node[agent.id].append(node_id)
        
        if sentiment_after != sentiment_before:
            shift = sentiment_after.value - sentiment_before.value
            statement = KeyStatement(
                step=step,
                agent_id=agent.id,
                agent_name=agent.name,
                agent_role=agent.role,
                statement_type="opinion_shift",
                content=statement_content,
                sentiment_before=sentiment_before,
                sentiment_after=sentiment_after,
                sentiment_shift=shift,
                influence_source_type=influence_type,
                influence_source_id=parent_agent.id if parent_agent else (event.id if event else ""),
                influence_source_name=parent_agent.name if parent_agent else (event.title if event else ""),
                impact_score=abs(shift) * agent.opinion_strength / 4.0,
            )
            self._current_path.add_key_statement(statement)
            self._key_statements[statement.id] = statement
        
        return node
    
    @timed_execution
    def end_tracking(self) -> Optional[PropagationPath]:
        if self._current_path is None:
            return None
        
        path = self._current_path
        self._current_path = None
        
        logger.info(
            f"Ended propagation tracking: {len(path.nodes)} nodes, "
            f"{len(path.key_statements)} key statements, "
            f"depth={path.total_propagation_depth}"
        )
        
        return path
    
    def get_current_path(self) -> Optional[PropagationPath]:
        return self._current_path
    
    def get_path(self, path_id: str) -> Optional[PropagationPath]:
        return self._propagation_paths.get(path_id)
    
    def get_all_paths(self) -> List[PropagationPath]:
        return list(self._propagation_paths.values())
    
    def get_latest_path(self) -> Optional[PropagationPath]:
        if not self._propagation_paths:
            return None
        return list(self._propagation_paths.values())[-1]
    
    def get_statements_by_agent(self, agent_id: str) -> List[KeyStatement]:
        return [
            s for s in self._key_statements.values()
            if s.agent_id == agent_id
        ]
    
    def get_statements_by_step(self, step: int) -> List[KeyStatement]:
        return [
            s for s in self._key_statements.values()
            if s.step == step
        ]
    
    def get_critical_statements(self, top_n: int = 20) -> List[KeyStatement]:
        statements = sorted(
            self._key_statements.values(),
            key=lambda s: (s.impact_score, abs(s.sentiment_shift)),
            reverse=True
        )
        return statements[:min(top_n, len(statements))]
    
    def generate_traceback_report(
        self,
        path_id: Optional[str] = None,
        include_details: bool = True,
    ) -> Dict[str, Any]:
        if path_id:
            path = self.get_path(path_id)
        else:
            path = self.get_latest_path()
        
        if path is None:
            return {"error": "No propagation path found"}
        
        report = {
            "path_summary": {
                "id": path.id,
                "tipping_point_step": path.tipping_point_step,
                "source_type": path.source_type.value,
                "source_name": path.source_name,
                "total_nodes": len(path.nodes),
                "total_affected": path.total_affected_agents,
                "max_depth": path.total_propagation_depth,
            }
        }
        
        if include_details:
            critical_paths = path.get_critical_paths()
            report["critical_paths"] = [
                {
                    "length": len(p),
                    "nodes": [
                        {
                            "step": n.step,
                            "agent": n.agent_name,
                            "role": n.agent_role.display_name,
                            "sentiment": n.sentiment.display_name,
                            "influence_from": n.parent_name or "source",
                        }
                        for n in p
                    ]
                }
                for p in critical_paths[:5]
            ]
            
            top_influencers = path.get_top_influencers(top_n=10)
            report["top_influencers"] = [
                {
                    "rank": i + 1,
                    "agent_name": node.agent_name,
                    "role": node.agent_role.display_name,
                    "influence_score": score,
                    "reach_count": node.reach_count,
                    "sentiment": node.sentiment.display_name,
                }
                for i, (node, score) in enumerate(top_influencers)
            ]
            
            critical_statements = path.key_statements
            critical_statements.sort(key=lambda s: s.impact_score, reverse=True)
            report["key_statements"] = [
                {
                    "step": s.step,
                    "agent": s.agent_name,
                    "role": s.agent_role.display_name,
                    "sentiment_before": s.sentiment_before.display_name,
                    "sentiment_after": s.sentiment_after.display_name,
                    "shift": s.sentiment_shift,
                    "impact_score": s.impact_score,
                    "influenced_by": s.influence_source_name,
                }
                for s in critical_statements[:20]
            ]
        
        return report
    
    def clear(self):
        self._propagation_paths.clear()
        self._key_statements.clear()
        self._node_lookup.clear()
        self._agent_to_node.clear()
        self._current_path = None
        
        logger.info("PropagationTracker cleared")


_propagation_tracker_instance: Optional[PropagationTracker] = None
_tracker_lock = __import__('threading').Lock()


def get_propagation_tracker(
    seed_manager: Optional[SeedManager] = None,
    max_paths: int = 50,
    max_statements: int = 1000,
) -> PropagationTracker:
    global _propagation_tracker_instance
    
    with _tracker_lock:
        if _propagation_tracker_instance is None:
            _propagation_tracker_instance = PropagationTracker(
                seed_manager=seed_manager,
                max_paths=max_paths,
                max_statements=max_statements,
            )
        
        return _propagation_tracker_instance


def reset_propagation_tracker():
    global _propagation_tracker_instance
    
    with _tracker_lock:
        if _propagation_tracker_instance:
            _propagation_tracker_instance.clear()
        _propagation_tracker_instance = None
    
    logger.info("PropagationTracker reset")
