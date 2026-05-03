from typing import List, Dict, Optional, Any, Tuple, Set
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from collections import OrderedDict, deque
import uuid
import math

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


class CriticalityLevel(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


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
    propagation_depth: int = 0
    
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
            "propagation_depth": self.propagation_depth,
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
    
    criticality: CriticalityLevel = CriticalityLevel.LOW
    is_key_influencer: bool = False
    amplification_factor: float = 1.0
    
    def __post_init__(self):
        if isinstance(self.agent_role, str):
            self.agent_role = SocialRole.from_string(self.agent_role)
        if isinstance(self.sentiment, int):
            self.sentiment = Sentiment.from_value(self.sentiment)
        if isinstance(self.status, str):
            self.status = PropagationStatus(self.status)
        if isinstance(self.criticality, str):
            self.criticality = CriticalityLevel(self.criticality)
        
        self.propagation_depth = TypeValidator.validate_int(
            self.propagation_depth, min_val=0, field_name="propagation_depth"
        )
        self.influence_score = TypeValidator.validate_float(
            self.influence_score, 0.0, 1.0, "influence_score"
        )
        self.amplification_factor = TypeValidator.validate_float(
            self.amplification_factor, 0.1, 10.0, "amplification_factor"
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
            "criticality": self.criticality.value,
            "is_key_influencer": self.is_key_influencer,
            "amplification_factor": self.amplification_factor,
        }


@dataclass
class PropagationChain:
    chain_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    source_type: PropagatorType = PropagatorType.EVENT
    source_id: str = ""
    source_name: str = ""
    
    nodes: List[PropagationNode] = field(default_factory=list)
    chain_length: int = 0
    max_depth: int = 0
    
    total_influence: float = 0.0
    criticality: CriticalityLevel = CriticalityLevel.LOW
    
    statements: List[KeyStatement] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "chain_id": self.chain_id,
            "source_type": self.source_type.value,
            "source_id": self.source_id,
            "source_name": self.source_name,
            "node_count": len(self.nodes),
            "chain_length": self.chain_length,
            "max_depth": self.max_depth,
            "total_influence": self.total_influence,
            "criticality": self.criticality.value,
            "nodes": [n.to_dict() for n in self.nodes],
            "statements_count": len(self.statements),
        }


@dataclass
class VisualizationLink:
    source: str = ""
    target: str = ""
    value: float = 1.0
    step: int = 0
    influence_type: str = ""
    sentiment_shift: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "value": self.value,
            "step": self.step,
            "influence_type": self.influence_type,
            "sentiment_shift": self.sentiment_shift,
        }


@dataclass
class VisualizationNode:
    id: str = ""
    name: str = ""
    role: str = ""
    sentiment: int = 0
    step: int = 0
    is_key_influencer: bool = False
    group: int = 0
    size: float = 10.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "role": self.role,
            "sentiment": self.sentiment,
            "step": self.step,
            "is_key_influencer": self.is_key_influencer,
            "group": self.group,
            "size": self.size,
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
    
    _chain_cache: List[PropagationChain] = field(default_factory=list)
    _link_cache: List[VisualizationLink] = field(default_factory=list)
    _node_cache: List[VisualizationNode] = field(default_factory=list)
    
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
        
        self._chain_cache.clear()
        self._link_cache.clear()
        self._node_cache.clear()
        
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
    
    def get_critical_paths(self, top_n: int = 10) -> List[List[PropagationNode]]:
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
        
        paths.sort(key=lambda p: (
            len(p),
            sum(n.influence_score for n in p),
            sum(1 for n in p if n.is_key_influencer),
        ), reverse=True)
        
        return paths[:min(top_n, len(paths))]
    
    def get_propagation_chains(self) -> List[PropagationChain]:
        if self._chain_cache:
            return self._chain_cache
        
        all_chains = []
        
        for root_id in self.root_nodes:
            root_node = self.nodes.get(root_id)
            if not root_node:
                continue
            
            visited = set()
            queue = deque([(root_id, [root_node])])
            
            while queue:
                current_id, current_chain = queue.popleft()
                
                if current_id in visited:
                    continue
                visited.add(current_id)
                
                current_node = self.nodes.get(current_id)
                if not current_node:
                    continue
                
                if len(current_chain) >= 2:
                    chain = PropagationChain(
                        source_type=self.source_type,
                        source_id=root_node.agent_id,
                        source_name=root_node.agent_name,
                        nodes=list(current_chain),
                        chain_length=len(current_chain),
                        max_depth=current_node.propagation_depth,
                        total_influence=sum(n.influence_score for n in current_chain),
                    )
                    
                    if chain.total_influence > 0.5 or chain.chain_length >= 3:
                        if chain.total_influence > 2.0:
                            chain.criticality = CriticalityLevel.CRITICAL
                        elif chain.total_influence > 1.0:
                            chain.criticality = CriticalityLevel.HIGH
                        elif chain.chain_length >= 4:
                            chain.criticality = CriticalityLevel.MEDIUM
                        
                        all_chains.append(chain)
                
                for child_id in current_node.child_ids:
                    child_node = self.nodes.get(child_id)
                    if child_node and child_id not in visited:
                        new_chain = list(current_chain)
                        new_chain.append(child_node)
                        queue.append((child_id, new_chain))
        
        all_chains.sort(key=lambda c: (
            c.criticality.value if hasattr(c.criticality, 'value') else str(c.criticality),
            c.total_influence,
            c.chain_length,
        ), reverse=True)
        
        self._chain_cache = all_chains
        return all_chains
    
    def get_top_influencers(self, top_n: int = 10) -> List[Tuple[PropagationNode, float]]:
        influencers = []
        for node in self.nodes.values():
            score = (
                node.influence_score * node.amplification_factor
                + node.reach_count * 0.01
                + (1.0 if node.is_key_influencer else 0.0)
            )
            influencers.append((node, score))
        
        influencers.sort(key=lambda x: x[1], reverse=True)
        return influencers[:min(top_n, len(influencers))]
    
    def get_visualization_data(self) -> Dict[str, Any]:
        if self._link_cache and self._node_cache:
            return {
                "links": [l.to_dict() for l in self._link_cache],
                "nodes": [n.to_dict() for n in self._node_cache],
            }
        
        links: List[VisualizationLink] = []
        viz_nodes: List[VisualizationNode] = []
        role_group_map: Dict[str, int] = {}
        next_group = 0
        
        for node in self.nodes.values():
            role_key = node.agent_role.value
            if role_key not in role_group_map:
                role_group_map[role_key] = next_group
                next_group += 1
            
            size = 10.0 + node.influence_score * 30.0
            if node.is_key_influencer:
                size *= 1.5
            
            viz_node = VisualizationNode(
                id=node.agent_id,
                name=node.agent_name,
                role=node.agent_role.display_name,
                sentiment=node.sentiment.value,
                step=node.step,
                is_key_influencer=node.is_key_influencer,
                group=role_group_map.get(role_key, 0),
                size=size,
            )
            viz_nodes.append(viz_node)
            
            if node.parent_id:
                parent_node = self.nodes.get(node.parent_id)
                if parent_node:
                    link = VisualizationLink(
                        source=parent_node.agent_id,
                        target=node.agent_id,
                        value=node.influence_score * node.amplification_factor,
                        step=node.step,
                        influence_type=node.influence_type,
                        sentiment_shift=0,
                    )
                    links.append(link)
        
        self._link_cache = links
        self._node_cache = viz_nodes
        
        return {
            "links": [l.to_dict() for l in links],
            "nodes": [n.to_dict() for n in viz_nodes],
            "groups": {v: k for k, v in role_group_map.items()},
        }
    
    def get_traceback_summary(self) -> Dict[str, Any]:
        critical_paths = self.get_critical_paths(top_n=5)
        chains = self.get_propagation_chains()
        top_influencers = self.get_top_influencers(top_n=10)
        
        critical_chains = [c for c in chains if c.criticality in [CriticalityLevel.HIGH, CriticalityLevel.CRITICAL]]
        
        return {
            "path_summary": {
                "total_nodes": len(self.nodes),
                "total_affected": self.total_affected_agents,
                "max_depth": self.total_propagation_depth,
                "source_type": self.source_type.value,
                "source_name": self.source_name,
                "tipping_point_step": self.tipping_point_step,
            },
            "critical_paths": [
                {
                    "length": len(p),
                    "nodes": [
                        {
                            "step": n.step,
                            "agent": n.agent_name,
                            "role": n.agent_role.display_name,
                            "sentiment": n.sentiment.display_name,
                            "influence_score": n.influence_score,
                            "is_key_influencer": n.is_key_influencer,
                        }
                        for n in p
                    ]
                }
                for p in critical_paths
            ],
            "critical_chains": [
                {
                    "source": c.source_name,
                    "length": c.chain_length,
                    "max_depth": c.max_depth,
                    "total_influence": c.total_influence,
                    "criticality": c.criticality.value,
                }
                for c in critical_chains[:10]
            ],
            "top_influencers": [
                {
                    "rank": i + 1,
                    "agent_name": node.agent_name,
                    "agent_id": node.agent_id,
                    "role": node.agent_role.display_name,
                    "influence_score": score,
                    "amplification_factor": node.amplification_factor,
                    "is_key_influencer": node.is_key_influencer,
                    "sentiment": node.sentiment.display_name,
                    "propagation_depth": node.propagation_depth,
                }
                for i, (node, score) in enumerate(top_influencers)
            ],
            "key_statements": [
                {
                    "step": s.step,
                    "agent": s.agent_name,
                    "role": s.agent_role.display_name,
                    "sentiment_before": s.sentiment_before.display_name,
                    "sentiment_after": s.sentiment_after.display_name,
                    "shift": s.sentiment_shift,
                    "impact_score": s.impact_score,
                    "influenced_by": s.influence_source_name,
                    "influence_type": s.influence_source_type,
                }
                for s in sorted(
                    self.key_statements,
                    key=lambda x: (x.impact_score, abs(x.sentiment_shift)),
                    reverse=True
                )[:20]
            ],
        }
    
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
            result["visualization"] = self.get_visualization_data()
        
        return result


class PropagationTracker:
    def __init__(
        self,
        seed_manager: Optional[SeedManager] = None,
        max_paths: int = 50,
        max_statements: int = 1000,
        max_links: int = 5000,
    ):
        self._seed = seed_manager or SeedManager.get_global()
        
        self._max_paths = TypeValidator.validate_int(
            max_paths, min_val=1, field_name="max_paths"
        )
        self._max_statements = TypeValidator.validate_int(
            max_statements, min_val=1, field_name="max_statements"
        )
        self._max_links = TypeValidator.validate_int(
            max_links, min_val=100, field_name="max_links"
        )
        
        self._propagation_paths: SizedDict = SizedDict(self._max_paths)
        self._key_statements: SizedDict = SizedDict(self._max_statements)
        
        self._node_lookup: Dict[str, PropagationNode] = {}
        self._agent_to_node: Dict[str, List[str]] = {}
        
        self._current_path: Optional[PropagationPath] = None
        
        self._role_amplification_factors: Dict[SocialRole, float] = {
            SocialRole.ORDINARY_CITIZEN: 1.0,
            SocialRole.OPINION_LEADER: 2.5,
            SocialRole.MEDIA: 3.0,
            SocialRole.EXPERT: 1.8,
            SocialRole.ACTIVIST: 2.0,
            SocialRole.SKEPTIC: 0.5,
        }
        
        self._critical_sentiment_threshold: float = 0.7
        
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
        
        shift_magnitude = abs(sentiment_after.value - sentiment_before.value)
        
        amplification_factor = self._role_amplification_factors.get(agent.role, 1.0)
        
        is_key_influencer = (
            agent.role in [SocialRole.OPINION_LEADER, SocialRole.MEDIA]
            or agent.influence_score >= 0.8
            or (agent.opinion_strength >= 0.8 and shift_magnitude >= 2)
        )
        
        impact_score = (
            shift_magnitude / 4.0
            * agent.opinion_strength
            * amplification_factor
        )
        
        criticality = CriticalityLevel.LOW
        if impact_score >= 0.6:
            criticality = CriticalityLevel.CRITICAL
        elif impact_score >= 0.4:
            criticality = CriticalityLevel.HIGH
        elif impact_score >= 0.2:
            criticality = CriticalityLevel.MEDIUM
        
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
            criticality=criticality,
            is_key_influencer=is_key_influencer,
            amplification_factor=amplification_factor,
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
                    
                    if parent_node.is_key_influencer:
                        node.amplification_factor *= 1.5
        elif event:
            node.influence_type = "event"
        
        node_id = self._current_path.add_node(node)
        
        self._node_lookup[node_id] = node
        
        if agent.id not in self._agent_to_node:
            self._agent_to_node[agent.id] = []
        self._agent_to_node[agent.id].append(node_id)
        
        if sentiment_after != sentiment_before:
            shift = sentiment_after.value - sentiment_before.value
            
            reach_count = self._calculate_reach_count(node)
            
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
                impact_score=impact_score,
                reach_count=reach_count,
                propagation_depth=node.propagation_depth,
            )
            self._current_path.add_key_statement(statement)
            self._key_statements[statement.id] = statement
        
        logger.debug(
            f"Tracked propagation: {agent.name} at step {step}, "
            f"shift={shift_magnitude}, criticality={criticality.value}, "
            f"key_influencer={is_key_influencer}"
        )
        
        return node
    
    def _calculate_reach_count(self, node: PropagationNode) -> int:
        reach_count = 1
        
        if node.parent_id:
            parent = self._node_lookup.get(node.parent_id)
            if parent:
                reach_count += parent.reach_count
        
        return reach_count
    
    @timed_execution
    def end_tracking(self) -> Optional[PropagationPath]:
        if self._current_path is None:
            return None
        
        path = self._current_path
        
        self._calculate_key_influencer_status(path)
        
        self._current_path = None
        
        logger.info(
            f"Ended propagation tracking: {len(path.nodes)} nodes, "
            f"{len(path.key_statements)} key statements, "
            f"depth={path.total_propagation_depth}, "
            f"affected={path.total_affected_agents}"
        )
        
        return path
    
    def _calculate_key_influencer_status(self, path: PropagationPath):
        for node in path.nodes.values():
            if not node.is_key_influencer:
                child_count = len(node.child_ids)
                influence_total = sum(
                    self._node_lookup.get(c, node).influence_score 
                    for c in node.child_ids
                )
                
                if child_count >= 3 and influence_total >= 0.5:
                    node.is_key_influencer = True
    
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
            key=lambda s: (s.impact_score, abs(s.sentiment_shift), s.propagation_depth),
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
        
        report = path.get_traceback_summary()
        
        if include_details:
            report["visualization_data"] = path.get_visualization_data()
        
        return report
    
    def generate_combined_visualization(self) -> Dict[str, Any]:
        all_nodes: List[VisualizationNode] = []
        all_links: List[VisualizationLink] = []
        
        seen_agent_ids: Set[str] = set()
        
        for path in self._propagation_paths.values():
            viz_data = path.get_visualization_data()
            
            for node_dict in viz_data.get("nodes", []):
                if node_dict["id"] not in seen_agent_ids:
                    seen_agent_ids.add(node_dict["id"])
                    node = VisualizationNode(
                        id=node_dict["id"],
                        name=node_dict["name"],
                        role=node_dict["role"],
                        sentiment=node_dict["sentiment"],
                        step=node_dict["step"],
                        is_key_influencer=node_dict["is_key_influencer"],
                        group=node_dict["group"],
                        size=node_dict["size"],
                    )
                    all_nodes.append(node)
            
            for link_dict in viz_data.get("links", []):
                link = VisualizationLink(
                    source=link_dict["source"],
                    target=link_dict["target"],
                    value=link_dict["value"],
                    step=link_dict["step"],
                    influence_type=link_dict["influence_type"],
                    sentiment_shift=link_dict.get("sentiment_shift", 0),
                )
                all_links.append(link)
        
        all_links = all_links[:self._max_links]
        
        return {
            "nodes": [n.to_dict() for n in all_nodes],
            "links": [l.to_dict() for l in all_links],
            "total_paths": len(self._propagation_paths),
        }
    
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
