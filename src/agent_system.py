from typing import List, Dict, Optional, Tuple, Any, Generator
from dataclasses import dataclass, field
from datetime import datetime
import threading
import copy

from src.models import (
    Agent,
    Event,
    SocialRole,
    Sentiment,
    PersonalityProfile,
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
)
from src.llm_service import get_llm_service, BaseLLMService
from config import config


class AgentFactory(BaseFactory):
    ROLE_NAMES = {
        SocialRole.ORDINARY_CITIZEN: [
            "张三", "李四", "王五", "赵六", "陈七", "刘八", "周九", "吴十",
            "小明", "小红", "小华", "小丽", "小强", "小芳", "小军", "小燕",
        ],
        SocialRole.OPINION_LEADER: [
            "KOL_老王", "微博大V_李", "知乎答主_张", "B站UP主_王",
            "抖音博主_陈", "小红书达人_刘",
        ],
        SocialRole.MEDIA: [
            "新闻周刊", "环球时报", "澎湃新闻", "界面新闻",
            "财新网", "虎嗅网", "36氪", "钛媒体",
        ],
        SocialRole.EXPERT: [
            "李教授", "王研究员", "张博士", "陈院士",
            "经济学家_刘", "社会学家_周", "心理学家_吴",
        ],
        SocialRole.ACTIVIST: [
            "环保志愿者_阿明", "动物保护者_小丽", "社区组织者_老王",
            "工会代表_张", "民权倡导者_李",
        ],
        SocialRole.SKEPTIC: [
            "独立思考者_老王", "阴谋论爱好者_张", "反主流媒体_李",
            "真相探寻者_陈",
        ],
    }
    
    def __init__(
        self,
        seed_manager: Optional[SeedManager] = None,
        role_distribution: Optional[Dict[SocialRole, float]] = None,
    ):
        super().__init__(seed_manager)
        
        if role_distribution is None:
            role_distribution = self._get_default_role_distribution()
        
        self._role_distribution = role_distribution
        self._validate_role_distribution()
        
        self._agent_name_counters: Dict[str, int] = {}
    
    def _get_default_role_distribution(self) -> Dict[SocialRole, float]:
        cfg_dist = config.agent.role_distribution
        return {
            SocialRole.from_string(k): v for k, v in cfg_dist.items()
        }
    
    def _validate_role_distribution(self):
        if not self._role_distribution:
            raise ValidationError("Role distribution cannot be empty", "role_distribution")
        
        total = sum(self._role_distribution.values())
        if abs(total - 1.0) > 0.001:
            logger.warning(
                f"Role distribution sums to {total}, normalizing to 1.0"
            )
            normalized = {
                k: v / total for k, v in self._role_distribution.items()
            }
            self._role_distribution = normalized
    
    @property
    def role_distribution(self) -> Dict[SocialRole, float]:
        return self._role_distribution.copy()
    
    def create_agent(
        self,
        role: Optional[SocialRole] = None,
        name: Optional[str] = None,
        initial_opinion: Optional[Sentiment] = None,
    ) -> Agent:
        if role is None:
            role = self._select_role()
        
        if name is None:
            name = self._generate_name(role)
        
        if initial_opinion is None:
            initial_opinion = self._generate_initial_opinion()
        
        personality = PersonalityProfile.for_role(role, self.seed)
        
        influence_score = self._calculate_influence_score(role, personality)
        activity_level = self._calculate_activity_level(role, personality)
        
        agent = Agent(
            name=name,
            role=role,
            personality=personality,
            initial_opinion=initial_opinion,
            current_opinion=initial_opinion,
            opinion_strength=self.seed.next_uniform(0.3, 0.9),
            influence_score=influence_score,
            activity_level=activity_level,
            opinion_history_max_length=config.simulation.agent_opinion_history_max_length,
        )
        
        logger.debug(f"Created agent: {agent.name} (role: {role.value})")
        return agent
    
    def create_agents(
        self,
        count: int,
        role_distribution: Optional[Dict[SocialRole, float]] = None,
    ) -> List[Agent]:
        count = TypeValidator.validate_int(count, min_val=1, field_name="count")
        
        if role_distribution is None:
            role_distribution = self._role_distribution
        
        total = sum(role_distribution.values())
        if abs(total - 1.0) > 0.001:
            role_distribution = {k: v / total for k, v in role_distribution.items()}
        
        agents: List[Agent] = []
        remaining = count
        
        roles = list(role_distribution.keys())
        for i, role in enumerate(roles):
            if i == len(roles) - 1:
                role_count = remaining
            else:
                role_count = int(count * role_distribution[role])
            
            for _ in range(role_count):
                agents.append(self.create_agent(role=role))
                remaining -= 1
        
        while remaining > 0:
            role = self.seed.next_choice(roles)
            agents.append(self.create_agent(role=role))
            remaining -= 1
        
        shuffled = self.seed.shuffle(agents)
        
        logger.info(f"Created {len(shuffled)} agents with role distribution: {role_distribution}")
        return shuffled
    
    def _select_role(self) -> SocialRole:
        roles = list(self._role_distribution.keys())
        weights = list(self._role_distribution.values())
        return self.seed.next_choice(roles, weights=weights, k=1)
    
    def _generate_name(self, role: SocialRole) -> str:
        names = self.ROLE_NAMES.get(role, self.ROLE_NAMES[SocialRole.ORDINARY_CITIZEN])
        base_name = self.seed.next_choice(names, k=1)
        
        role_key = role.value
        if role_key not in self._agent_name_counters:
            self._agent_name_counters[role_key] = 1
        
        counter = self._agent_name_counters[role_key]
        self._agent_name_counters[role_key] += 1
        
        if role == SocialRole.ORDINARY_CITIZEN:
            return f"{base_name}_{counter}"
        else:
            return base_name
    
    def _generate_initial_opinion(self) -> Sentiment:
        values = [-2, -1, 0, 1, 2]
        weights = [0.1, 0.2, 0.4, 0.2, 0.1]
        value = self.seed.next_choice(values, weights=weights, k=1)
        return Sentiment.from_value(value)
    
    def _calculate_influence_score(
        self,
        role: SocialRole,
        personality: PersonalityProfile,
    ) -> float:
        base_scores = {
            SocialRole.ORDINARY_CITIZEN: 0.2,
            SocialRole.OPINION_LEADER: 0.8,
            SocialRole.MEDIA: 0.7,
            SocialRole.EXPERT: 0.6,
            SocialRole.ACTIVIST: 0.5,
            SocialRole.SKEPTIC: 0.3,
        }
        
        base = base_scores.get(role, 0.3)
        personality_factor = (
            personality.extraversion * 0.3
            + personality.openness * 0.2
            + personality.agreeableness * 0.2
            + 0.3
        )
        
        score = base * 0.7 + personality_factor * 0.3
        return max(0.0, min(1.0, score))
    
    def _calculate_activity_level(
        self,
        role: SocialRole,
        personality: PersonalityProfile,
    ) -> float:
        cfg = config.agent
        
        base_activity = {
            SocialRole.ORDINARY_CITIZEN: 0.3,
            SocialRole.OPINION_LEADER: 0.9,
            SocialRole.MEDIA: 0.8,
            SocialRole.EXPERT: 0.5,
            SocialRole.ACTIVIST: 0.85,
            SocialRole.SKEPTIC: 0.6,
        }
        
        base = base_activity.get(role, 0.4)
        extraversion_factor = personality.extraversion * 0.4 + 0.3
        
        activity = base * cfg.activity_level_base + extraversion_factor * cfg.activity_level_scale
        return max(0.0, min(1.0, activity))


class SocialNetworkBuilder:
    def __init__(
        self,
        agents: List[Agent],
        seed_manager: Optional[SeedManager] = None,
    ):
        self._agents = TypeValidator.validate_list(
            agents, item_type=Agent, min_length=2, field_name="agents"
        )
        self._seed = seed_manager or SeedManager.get_global()
        self._agent_id_map: Dict[str, Agent] = {a.id: a for a in agents}
        
        self._connections_cache: SizedDict = SizedDict(config.network.cache_max_size)
        
        self._role_groups: Dict[SocialRole, List[Agent]] = {}
        for agent in agents:
            if agent.role not in self._role_groups:
                self._role_groups[agent.role] = []
            self._role_groups[agent.role].append(agent)
        
        logger.info(f"SocialNetworkBuilder initialized with {len(agents)} agents")
    
    @timed_execution
    def build_network(self) -> Dict[str, List[str]]:
        cfg = config.network
        
        cache_key = self._get_cache_key()
        cached = self._get_from_cache(cache_key)
        if cached is not None:
            logger.info("Using cached social network")
            return cached
        
        connections = {agent.id: [] for agent in self._agents}
        
        if cfg.enable_role_affinity:
            self._connect_by_role_affinity(connections)
        
        if cfg.enable_opinion_leader_network:
            self._connect_opinion_leaders(connections)
        
        if cfg.enable_media_broadcast:
            self._connect_media_to_all(connections)
        
        if cfg.enable_random_connections:
            self._add_random_connections(connections)
        
        for agent_id, connected_ids in connections.items():
            agent = self._agent_id_map.get(agent_id)
            if agent:
                agent.social_connections = list(set(connected_ids))
        
        self._set_to_cache(cache_key, connections)
        
        total_connections = sum(len(conns) for conns in connections.values()) // 2
        logger.info(f"Built social network with {total_connections} unique connections")
        
        return connections
    
    def _get_cache_key(self) -> str:
        agent_ids = sorted(a.id for a in self._agents)
        return f"network_{len(self._agents)}_{'_'.join(agent_ids[:5])}"
    
    def _connect_by_role_affinity(self, connections: Dict[str, List[str]]):
        cfg = config.network
        affinity_strength = cfg.role_affinity_strength
        
        for role, agents_in_role in self._role_groups.items():
            if len(agents_in_role) < 2:
                continue
            
            avg_connections = self._get_role_connection_count(role)
            
            for agent in agents_in_role:
                possible_connections = [
                    a for a in agents_in_role
                    if a.id != agent.id and a.id not in connections[agent.id]
                ]
                if not possible_connections:
                    continue
                
                base_count = int(avg_connections * agent.activity_level)
                adjusted_count = int(base_count * affinity_strength)
                num_connections = max(1, min(adjusted_count, len(possible_connections)))
                
                if num_connections <= 0:
                    continue
                
                selected = self._seed.next_choice(
                    possible_connections,
                    k=num_connections,
                )
                if not isinstance(selected, list):
                    selected = [selected]
                
                for other in selected:
                    if other.id not in connections[agent.id]:
                        connections[agent.id].append(other.id)
                    if agent.id not in connections[other.id]:
                        connections[other.id].append(agent.id)
    
    def _connect_opinion_leaders(self, connections: Dict[str, List[str]]):
        cfg = config.network
        
        opinion_leaders = [
            agent for agent in self._agents
            if agent.role in (SocialRole.OPINION_LEADER, SocialRole.EXPERT)
        ]
        
        if not opinion_leaders:
            return
        
        citizens = self._role_groups.get(SocialRole.ORDINARY_CITIZEN, [])
        if not citizens:
            citizens = [
                a for a in self._agents
                if a.role not in (SocialRole.OPINION_LEADER, SocialRole.EXPERT, SocialRole.MEDIA)
            ]
        
        if not citizens:
            return
        
        follower_ratio = cfg.opinion_leader_follower_ratio
        
        for leader in opinion_leaders:
            follower_count = int(len(citizens) * follower_ratio * leader.influence_score)
            follower_count = max(1, min(follower_count, len(citizens)))
            
            followers = self._seed.next_choice(
                citizens,
                k=min(follower_count, len(citizens)),
            )
            if not isinstance(followers, list):
                followers = [followers]
            
            for follower in followers:
                if leader.id not in connections[follower.id]:
                    connections[follower.id].append(leader.id)
    
    def _connect_media_to_all(self, connections: Dict[str, List[str]]):
        cfg = config.network
        
        media_agents = self._role_groups.get(SocialRole.MEDIA, [])
        
        if not media_agents:
            return
        
        num_media_per_agent = cfg.media_connections_per_agent
        
        for agent in self._agents:
            if agent.role == SocialRole.MEDIA:
                continue
            
            available_media = [
                m for m in media_agents
                if m.id not in connections[agent.id]
            ]
            
            if not available_media:
                continue
            
            num_connect = min(num_media_per_agent, len(available_media))
            
            selected_media = self._seed.next_choice(
                available_media,
                k=num_connect,
            )
            if not isinstance(selected_media, list):
                selected_media = [selected_media]
            
            for media in selected_media:
                if media.id not in connections[agent.id]:
                    connections[agent.id].append(media.id)
    
    def _add_random_connections(self, connections: Dict[str, List[str]]):
        cfg = config.network
        density = cfg.random_connection_density
        
        total_possible = len(self._agents) * (len(self._agents) - 1) // 2
        if total_possible <= 0:
            return
        
        target_connections = int(total_possible * density)
        
        existing_connections = 0
        for conn_list in connections.values():
            existing_connections += len(conn_list) // 2
        
        additional_needed = max(0, target_connections - existing_connections)
        
        if additional_needed <= 0:
            return
        
        agent_list = list(self._agents)
        
        for _ in range(additional_needed):
            agent1, agent2 = self._seed.next_choice(agent_list, k=2)
            
            if agent1.id == agent2.id:
                continue
            
            if agent2.id not in connections[agent1.id]:
                connections[agent1.id].append(agent2.id)
                connections[agent2.id].append(agent1.id)
    
    def _get_role_connection_count(self, role: SocialRole) -> float:
        cfg = config.agent
        return cfg.connection_count_per_role.get(role.value, 3.0)
    
    def get_agent_connections(self, agent: Agent) -> List[Agent]:
        return [
            self._agent_id_map[conn_id]
            for conn_id in agent.social_connections
            if conn_id in self._agent_id_map
        ]


class AgentInteractionEngine:
    def __init__(
        self,
        agents: List[Agent],
        seed_manager: Optional[SeedManager] = None,
        llm_service: Optional[BaseLLMService] = None,
    ):
        self._agents = TypeValidator.validate_list(
            agents, item_type=Agent, field_name="agents"
        )
        self._seed = seed_manager or SeedManager.get_global()
        self._llm = llm_service or get_llm_service()
        self._agent_id_map: Dict[str, Agent] = {a.id: a for a in agents}
        
        self._exposure_cache: SizedDict = SizedDict(1000)
        self._interaction_cache: SizedDict = SizedDict(5000)
        
        self._lock = threading.Lock()
        
        logger.info(f"AgentInteractionEngine initialized with {len(agents)} agents")
    
    @timed_execution
    def process_event_exposure(
        self,
        event: Event,
        step: int,
    ) -> int:
        if not isinstance(event, Event):
            raise ValidationError(
                f"Expected Event, got {type(event).__name__}", "event"
            )
        
        step = TypeValidator.validate_int(step, min_val=0, field_name="step")
        
        cfg = config.interaction
        exposed_count = 0
        
        for agent in self._agents:
            exposure_probability = self._calculate_exposure_probability(agent, event)
            
            if self._seed.next_float() < exposure_probability:
                cache_key = f"{agent.id}_{event.id}_{step}"
                
                new_opinion = safe_execute(
                    self._llm.generate_opinion,
                    agent,
                    event,
                    default_return=agent.current_opinion,
                    log_error=True,
                )
                
                updated = agent.update_opinion(
                    new_opinion,
                    step,
                    influence_source=self._get_influence_source(event),
                )
                
                if updated:
                    exposed_count += 1
                
                self._exposure_cache[cache_key] = {
                    "agent_id": agent.id,
                    "event_id": event.id,
                    "step": step,
                    "exposed": True,
                    "opinion_changed": updated,
                }
        
        logger.info(f"Event exposure processed: {exposed_count}/{len(self._agents)} agents exposed")
        return exposed_count
    
    @timed_execution
    def process_social_interactions(
        self,
        step: int,
        topic: Optional[str] = None,
    ) -> List[Dict]:
        step = TypeValidator.validate_int(step, min_val=0, field_name="step")
        
        cfg = config.interaction
        interactions: List[Dict] = []
        
        active_agents = [
            agent for agent in self._agents
            if self._seed.next_float() < agent.activity_level * 0.5
        ]
        
        max_interactions = cfg.max_interactions_per_step
        processed_count = 0
        
        for speaker in active_agents:
            if processed_count >= max_interactions:
                break
            
            connected_agents = [
                self._agent_id_map[conn_id]
                for conn_id in speaker.social_connections
                if conn_id in self._agent_id_map
            ]
            
            if not connected_agents:
                continue
            
            num_listeners = max(
                1,
                int(len(connected_agents) * speaker.activity_level)
            )
            num_listeners = min(num_listeners, len(connected_agents))
            
            listeners = self._seed.next_choice(
                connected_agents,
                k=num_listeners,
            )
            if not isinstance(listeners, list):
                listeners = [listeners]
            
            interaction_topic = topic or "current social issue"
            
            for listener in listeners:
                if listener.id == speaker.id:
                    continue
                
                if processed_count >= max_interactions:
                    break
                
                cache_key = f"{speaker.id}_{listener.id}_{step}"
                
                result = safe_execute(
                    self._llm.simulate_interaction,
                    speaker,
                    listener,
                    interaction_topic,
                    default_return={
                        "interaction_occurred": False,
                        "listener_new_opinion": listener.current_opinion,
                        "influence_score": speaker.get_influence_multiplier(),
                        "shift_magnitude": 0,
                    },
                    log_error=True,
                )
                
                if result.get("interaction_occurred", False):
                    old_opinion = listener.current_opinion
                    
                    listener.update_opinion(
                        result["listener_new_opinion"],
                        step,
                        influence_source="social",
                    )
                    
                    interaction = {
                        "step": step,
                        "speaker_id": speaker.id,
                        "speaker_name": speaker.name,
                        "speaker_role": speaker.role.value,
                        "listener_id": listener.id,
                        "listener_name": listener.name,
                        "listener_role": listener.role.value,
                        "shift_magnitude": result.get("shift_magnitude", 0),
                        "influence_score": result.get("influence_score", 0.5),
                        "old_opinion": old_opinion.value,
                        "new_opinion": result["listener_new_opinion"].value,
                    }
                    
                    interactions.append(interaction)
                    self._interaction_cache[cache_key] = interaction
                    processed_count += 1
        
        logger.info(f"Social interactions processed: {len(interactions)} interactions")
        return interactions
    
    def _calculate_exposure_probability(self, agent: Agent, event: Event) -> float:
        cfg = config.interaction
        
        base_probability = cfg.event_exposure_base_probability
        media_factor = cfg.event_exposure_media_factor
        
        base = base_probability + event.media_coverage * media_factor
        
        role_modifiers = {
            SocialRole.ORDINARY_CITIZEN: 0.6,
            SocialRole.OPINION_LEADER: 0.95,
            SocialRole.MEDIA: 1.0,
            SocialRole.EXPERT: 0.85,
            SocialRole.ACTIVIST: 0.9,
            SocialRole.SKEPTIC: 0.5,
        }
        
        role_modifier = role_modifiers.get(agent.role, 0.6)
        activity_modifier = agent.activity_level * 0.4 + 0.6
        
        final_probability = base * role_modifier * activity_modifier
        return min(0.99, max(0.01, final_probability))
    
    def _get_influence_source(self, event: Event) -> str:
        source_lower = event.source.lower()
        
        if "official" in source_lower or "government" in source_lower or "部" in event.source:
            return "authority"
        elif "news" in source_lower or "media" in source_lower or "报" in event.source or "新闻" in event.source:
            return "media"
        else:
            return "social"
    
    def get_exposure_statistics(self) -> Dict[str, Any]:
        return {
            "cache_size": len(self._exposure_cache),
            "total_agents": len(self._agents),
        }
    
    def get_interaction_statistics(self) -> Dict[str, Any]:
        return {
            "cache_size": len(self._interaction_cache),
            "total_agents": len(self._agents),
        }


_agent_factory_instance: Optional[AgentFactory] = None
_factory_lock = threading.Lock()


def get_agent_factory(
    seed_manager: Optional[SeedManager] = None,
    role_distribution: Optional[Dict[SocialRole, float]] = None,
) -> AgentFactory:
    global _agent_factory_instance
    
    with _factory_lock:
        if _agent_factory_instance is None:
            _agent_factory_instance = AgentFactory(
                seed_manager=seed_manager,
                role_distribution=role_distribution,
            )
        
        return _agent_factory_instance


def reset_agent_factory():
    global _agent_factory_instance
    
    with _factory_lock:
        _agent_factory_instance = None
    
    logger.info("Agent factory reset")


agent_factory: Optional[AgentFactory] = None
