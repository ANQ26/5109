import random
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
import numpy as np

from src.models import (
    Agent,
    Event,
    SocialRole,
    Sentiment,
    PersonalityProfile,
)
from src.llm_service import llm_service
from config import config


class AgentFactory:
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
    
    ROLE_DISTRIBUTION = {
        SocialRole.ORDINARY_CITIZEN: 0.65,
        SocialRole.OPINION_LEADER: 0.05,
        SocialRole.MEDIA: 0.08,
        SocialRole.EXPERT: 0.07,
        SocialRole.ACTIVIST: 0.08,
        SocialRole.SKEPTIC: 0.07,
    }
    
    @classmethod
    def create_agent(
        cls,
        role: Optional[SocialRole] = None,
        name: Optional[str] = None,
        initial_opinion: Optional[Sentiment] = None,
    ) -> Agent:
        if role is None:
            role = cls._random_role()
        
        if name is None:
            name = cls._generate_name(role)
        
        if initial_opinion is None:
            initial_opinion = cls._random_initial_opinion()
        
        personality = PersonalityProfile.for_role(role)
        
        influence_score = cls._calculate_influence_score(role, personality)
        activity_level = cls._calculate_activity_level(role, personality)
        
        return Agent(
            name=name,
            role=role,
            personality=personality,
            initial_opinion=initial_opinion,
            current_opinion=initial_opinion,
            opinion_strength=random.uniform(0.3, 0.9),
            influence_score=influence_score,
            activity_level=activity_level,
        )
    
    @classmethod
    def create_agents(
        cls,
        count: int,
        role_distribution: Optional[Dict[SocialRole, float]] = None,
    ) -> List[Agent]:
        if role_distribution is None:
            role_distribution = cls.ROLE_DISTRIBUTION
        
        total = sum(role_distribution.values())
        if abs(total - 1.0) > 0.001:
            normalized = {k: v / total for k, v in role_distribution.items()}
        else:
            normalized = role_distribution
        
        agents = []
        remaining = count
        
        roles = list(normalized.keys())
        for i, role in enumerate(roles):
            if i == len(roles) - 1:
                role_count = remaining
            else:
                role_count = int(count * normalized[role])
            
            for _ in range(role_count):
                agents.append(cls.create_agent(role=role))
                remaining -= 1
        
        while remaining > 0:
            role = random.choice(roles)
            agents.append(cls.create_agent(role=role))
            remaining -= 1
        
        random.shuffle(agents)
        return agents
    
    @classmethod
    def _random_role(cls) -> SocialRole:
        roles = list(cls.ROLE_DISTRIBUTION.keys())
        weights = list(cls.ROLE_DISTRIBUTION.values())
        return random.choices(roles, weights=weights, k=1)[0]
    
    @classmethod
    def _generate_name(cls, role: SocialRole) -> str:
        names = cls.ROLE_NAMES.get(role, cls.ROLE_NAMES[SocialRole.ORDINARY_CITIZEN])
        base_name = random.choice(names)
        
        if role == SocialRole.ORDINARY_CITIZEN:
            return f"{base_name}_{random.randint(1, 1000)}"
        else:
            return base_name
    
    @classmethod
    def _random_initial_opinion(cls) -> Sentiment:
        values = [-2, -1, 0, 1, 2]
        weights = [0.1, 0.2, 0.4, 0.2, 0.1]
        value = random.choices(values, weights=weights, k=1)[0]
        return Sentiment(value)
    
    @classmethod
    def _calculate_influence_score(cls, role: SocialRole, personality: PersonalityProfile) -> float:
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
    
    @classmethod
    def _calculate_activity_level(cls, role: SocialRole, personality: PersonalityProfile) -> float:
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
        
        activity = base * 0.6 + extraversion_factor * 0.4
        return max(0.0, min(1.0, activity))


class SocialNetworkBuilder:
    def __init__(self, agents: List[Agent]):
        self.agents = agents
        self.agent_id_map = {agent.id: agent for agent in agents}
    
    def build_network(self) -> Dict[str, List[str]]:
        connections = {agent.id: [] for agent in self.agents}
        
        self._connect_by_role_affinity(connections)
        self._connect_opinion_leaders(connections)
        self._connect_media_to_all(connections)
        self._add_random_connections(connections)
        
        for agent_id, connected_ids in connections.items():
            self.agent_id_map[agent_id].social_connections = list(set(connected_ids))
        
        return connections
    
    def _connect_by_role_affinity(self, connections: Dict[str, List[str]]):
        role_groups = {}
        for agent in self.agents:
            if agent.role not in role_groups:
                role_groups[agent.role] = []
            role_groups[agent.role].append(agent)
        
        for role, agents_in_role in role_groups.items():
            if len(agents_in_role) < 2:
                continue
            
            avg_connections = self._get_role_connection_count(role)
            
            for agent in agents_in_role:
                possible_connections = [a for a in agents_in_role if a.id != agent.id]
                if not possible_connections:
                    continue
                
                num_connections = min(
                    int(avg_connections * agent.activity_level),
                    len(possible_connections)
                )
                
                selected = random.sample(possible_connections, num_connections)
                for other in selected:
                    if other.id not in connections[agent.id]:
                        connections[agent.id].append(other.id)
                    if agent.id not in connections[other.id]:
                        connections[other.id].append(agent.id)
    
    def _connect_opinion_leaders(self, connections: Dict[str, List[str]]):
        opinion_leaders = [
            agent for agent in self.agents
            if agent.role in (SocialRole.OPINION_LEADER, SocialRole.EXPERT)
        ]
        
        if not opinion_leaders:
            return
        
        citizens = [
            agent for agent in self.agents
            if agent.role == SocialRole.ORDINARY_CITIZEN
        ]
        
        for leader in opinion_leaders:
            follower_count = int(len(citizens) * 0.1 * leader.influence_score)
            follower_count = max(1, min(follower_count, len(citizens)))
            
            followers = random.sample(citizens, min(follower_count, len(citizens)))
            
            for follower in followers:
                if leader.id not in connections[follower.id]:
                    connections[follower.id].append(leader.id)
    
    def _connect_media_to_all(self, connections: Dict[str, List[str]]):
        media_agents = [agent for agent in self.agents if agent.role == SocialRole.MEDIA]
        
        if not media_agents:
            return
        
        for agent in self.agents:
            if agent.role == SocialRole.MEDIA:
                continue
            
            num_media = max(1, min(len(media_agents), 3))
            connected_media = random.sample(media_agents, num_media)
            
            for media in connected_media:
                if media.id not in connections[agent.id]:
                    connections[agent.id].append(media.id)
    
    def _add_random_connections(self, connections: Dict[str, List[str]]):
        total_possible = len(self.agents) * (len(self.agents) - 1) // 2
        target_connections = int(total_possible * 0.02)
        
        existing_connections = 0
        for conn_list in connections.values():
            existing_connections += len(conn_list) // 2
        
        additional_needed = max(0, target_connections - existing_connections)
        
        for _ in range(additional_needed):
            agent1, agent2 = random.sample(self.agents, 2)
            if agent2.id not in connections[agent1.id]:
                connections[agent1.id].append(agent2.id)
                connections[agent2.id].append(agent1.id)
    
    def _get_role_connection_count(self, role: SocialRole) -> float:
        connection_counts = {
            SocialRole.ORDINARY_CITIZEN: 3.0,
            SocialRole.OPINION_LEADER: 8.0,
            SocialRole.MEDIA: 6.0,
            SocialRole.EXPERT: 4.0,
            SocialRole.ACTIVIST: 5.0,
            SocialRole.SKEPTIC: 2.0,
        }
        return connection_counts.get(role, 3.0)


class AgentInteractionEngine:
    def __init__(self, agents: List[Agent]):
        self.agents = agents
        self.agent_id_map = {agent.id: agent for agent in agents}
    
    def process_event_exposure(
        self,
        event: Event,
        step: int,
    ) -> int:
        exposed_count = 0
        
        for agent in self.agents:
            exposure_probability = self._calculate_exposure_probability(agent, event)
            
            if random.random() < exposure_probability:
                new_opinion = llm_service.generate_opinion(agent, event)
                agent.update_opinion(new_opinion, step, influence_source=self._get_influence_source(event))
                exposed_count += 1
        
        return exposed_count
    
    def process_social_interactions(
        self,
        step: int,
        topic: Optional[str] = None,
    ) -> List[Dict]:
        interactions = []
        
        active_agents = [
            agent for agent in self.agents
            if random.random() < agent.activity_level * 0.5
        ]
        
        for speaker in active_agents:
            connected_agents = [
                self.agent_id_map[conn_id]
                for conn_id in speaker.social_connections
                if conn_id in self.agent_id_map
            ]
            
            if not connected_agents:
                continue
            
            num_listeners = max(1, int(len(connected_agents) * speaker.activity_level))
            num_listeners = min(num_listeners, len(connected_agents))
            
            listeners = random.sample(connected_agents, num_listeners)
            
            for listener in listeners:
                if listener.id == speaker.id:
                    continue
                
                interaction_topic = topic or "current social issue"
                
                result = llm_service.simulate_interaction(speaker, listener, interaction_topic)
                
                if result["interaction_occurred"]:
                    listener.update_opinion(
                        result["listener_new_opinion"],
                        step,
                        influence_source="social"
                    )
                    
                    interactions.append({
                        "step": step,
                        "speaker_id": speaker.id,
                        "speaker_name": speaker.name,
                        "speaker_role": speaker.role.value,
                        "listener_id": listener.id,
                        "listener_name": listener.name,
                        "listener_role": listener.role.value,
                        "shift_magnitude": result["shift_magnitude"],
                        "influence_score": result["influence_score"],
                        "old_opinion": result.get("old_opinion", listener.current_opinion),
                        "new_opinion": result["listener_new_opinion"],
                    })
        
        return interactions
    
    def _calculate_exposure_probability(self, agent: Agent, event: Event) -> float:
        base_probability = event.media_coverage * 0.8
        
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
        
        final_probability = base_probability * role_modifier * activity_modifier
        return min(0.99, max(0.01, final_probability))
    
    def _get_influence_source(self, event: Event) -> str:
        if "official" in event.source.lower() or "government" in event.source.lower():
            return "authority"
        elif "news" in event.source.lower() or "media" in event.source.lower():
            return "media"
        else:
            return "social"


agent_factory = AgentFactory()
