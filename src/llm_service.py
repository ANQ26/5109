import json
import re
from typing import Optional, Dict, Any
from abc import ABC, abstractmethod

try:
    from openai import OpenAI, APIError, APIConnectionError, RateLimitError
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False

from config import config
from src.models import Agent, Event, Sentiment, SocialRole


class BaseLLMService(ABC):
    @abstractmethod
    def generate_opinion(
        self,
        agent: Agent,
        event: Event,
        context: Optional[str] = None
    ) -> Sentiment:
        pass
    
    @abstractmethod
    def simulate_interaction(
        self,
        speaker: Agent,
        listener: Agent,
        topic: str
    ) -> Dict[str, Any]:
        pass
    
    @abstractmethod
    def analyze_event_impact(
        self,
        event: Event
    ) -> Dict[str, Any]:
        pass


class MockLLMService(BaseLLMService):
    def __init__(self):
        self.opinion_weights = {
            SocialRole.ORDINARY_CITIZEN: {
                "support": 0.3,
                "neutral": 0.4,
                "oppose": 0.3,
            },
            SocialRole.OPINION_LEADER: {
                "support": 0.25,
                "neutral": 0.2,
                "oppose": 0.55,
            },
            SocialRole.MEDIA: {
                "support": 0.35,
                "neutral": 0.4,
                "oppose": 0.25,
            },
            SocialRole.EXPERT: {
                "support": 0.3,
                "neutral": 0.5,
                "oppose": 0.2,
            },
            SocialRole.ACTIVIST: {
                "support": 0.1,
                "neutral": 0.1,
                "oppose": 0.8,
            },
            SocialRole.SKEPTIC: {
                "support": 0.15,
                "neutral": 0.3,
                "oppose": 0.55,
            },
        }
    
    def generate_opinion(
        self,
        agent: Agent,
        event: Event,
        context: Optional[str] = None
    ) -> Sentiment:
        import numpy as np
        
        base_weights = self.opinion_weights.get(agent.role, self.opinion_weights[SocialRole.ORDINARY_CITIZEN])
        
        event_bias = event.sentiment_bias.value
        trust_factor = agent.personality.trust_media
        
        adjusted_weights = base_weights.copy()
        
        if event_bias > 0:
            adjusted_weights["support"] *= (1 + event_bias * 0.2 * trust_factor)
            adjusted_weights["oppose"] *= (1 - event_bias * 0.1 * trust_factor)
        elif event_bias < 0:
            adjusted_weights["support"] *= (1 - abs(event_bias) * 0.1 * trust_factor)
            adjusted_weights["oppose"] *= (1 + abs(event_bias) * 0.2 * trust_factor)
        
        total = sum(adjusted_weights.values())
        normalized = {k: v / total for k, v in adjusted_weights.items()}
        
        rand = np.random.random()
        cumulative = 0
        
        for sentiment_str, weight in normalized.items():
            cumulative += weight
            if rand <= cumulative:
                if sentiment_str == "support":
                    return Sentiment.SUPPORT if np.random.random() < 0.7 else Sentiment.STRONG_SUPPORT
                elif sentiment_str == "oppose":
                    return Sentiment.OPPOSE if np.random.random() < 0.7 else Sentiment.STRONG_OPPOSE
                else:
                    return Sentiment.NEUTRAL
        
        return Sentiment.NEUTRAL
    
    def simulate_interaction(
        self,
        speaker: Agent,
        listener: Agent,
        topic: str
    ) -> Dict[str, Any]:
        import numpy as np
        
        speaker_influence = speaker.get_influence_multiplier()
        listener_openness = listener.personality.openness
        
        influence_prob = min(0.9, speaker_influence * listener_openness * 0.3)
        
        if np.random.random() < influence_prob:
            opinion_shift = speaker.current_opinion.value - listener.current_opinion.value
            shift_magnitude = min(1, abs(opinion_shift) // 2)
            
            if opinion_shift > 0:
                new_opinion_value = min(2, listener.current_opinion.value + shift_magnitude)
            elif opinion_shift < 0:
                new_opinion_value = max(-2, listener.current_opinion.value - shift_magnitude)
            else:
                new_opinion_value = listener.current_opinion.value
            
            return {
                "interaction_occurred": True,
                "listener_new_opinion": Sentiment(new_opinion_value),
                "influence_score": speaker_influence,
                "shift_magnitude": shift_magnitude,
            }
        
        return {
            "interaction_occurred": False,
            "listener_new_opinion": listener.current_opinion,
            "influence_score": speaker_influence,
            "shift_magnitude": 0,
        }
    
    def analyze_event_impact(
        self,
        event: Event
    ) -> Dict[str, Any]:
        base_reach = event.reach_estimate or 1000
        media_coverage = event.media_coverage
        
        estimated_reach = int(base_reach * (0.5 + media_coverage * 0.5))
        
        contagion_potential = min(1.0, media_coverage * 0.7 + 0.3)
        
        sentiment_bias = event.sentiment_bias.value
        if sentiment_bias > 0:
            dominant_sentiment = "support"
        elif sentiment_bias < 0:
            dominant_sentiment = "oppose"
        else:
            dominant_sentiment = "neutral"
        
        return {
            "estimated_reach": estimated_reach,
            "contagion_potential": contagion_potential,
            "dominant_sentiment": dominant_sentiment,
            "sentiment_bias": sentiment_bias,
            "tipping_point_risk": contagion_potential * 0.5,
        }


class OpenAILLMService(BaseLLMService):
    def __init__(self):
        if not HAS_OPENAI:
            raise ImportError("OpenAI package not installed. Install with: pip install openai")
        
        self.client = OpenAI(
            api_key=config.openai.api_key,
            base_url=config.openai.api_base,
        )
        self.model = config.openai.model
    
    def _build_opinion_prompt(
        self,
        agent: Agent,
        event: Event,
        context: Optional[str]
    ) -> str:
        role_desc = {
            SocialRole.ORDINARY_CITIZEN: "一位普通市民，关注日常生活和社会事件，有自己的判断但也容易受到外界影响",
            SocialRole.OPINION_LEADER: "一位社交媒体或社区中的意见领袖，有较多粉丝，发言有一定影响力",
            SocialRole.MEDIA: "一位媒体从业者或官方媒体账号，相对客观但可能带有立场倾向",
            SocialRole.EXPERT: "一位相关领域的专家，会基于专业知识和数据发表观点",
            SocialRole.ACTIVIST: "一位社会活动家，对社会问题比较敏感，倾向于采取行动",
            SocialRole.SKEPTIC: "一位怀疑论者，对官方信息和主流媒体持怀疑态度",
        }
        
        sentiment_desc = {
            Sentiment.STRONG_OPPOSE: "强烈反对",
            Sentiment.OPPOSE: "反对",
            Sentiment.NEUTRAL: "中立",
            Sentiment.SUPPORT: "支持",
            Sentiment.STRONG_SUPPORT: "强烈支持",
        }
        
        prompt = f"""你现在需要模拟以下社会角色的思考过程：

角色：{role_desc.get(agent.role, role_desc[SocialRole.ORDINARY_CITIZEN])}

人格特征：
- 开放性：{agent.personality.openness:.2f} (0-1，越高越愿意接受新观点)
- 尽责性：{agent.personality.conscientiousness:.2f} (0-1，越高越谨慎理性)
- 外向性：{agent.personality.extraversion:.2f} (0-1，越高越愿意表达和互动)
- 亲和性：{agent.personality.agreeableness:.2f} (0-1，越高越容易接受他人观点)
- 神经质：{agent.personality.neuroticism:.2f} (0-1，越高越容易情绪化)

信任倾向：
- 对权威的信任：{agent.personality.trust_authority:.2f}
- 对媒体的信任：{agent.personality.trust_media:.2f}
- 对社交媒体的信任：{agent.personality.trust_social_media:.2f}

当前面对的事件：
标题：{event.title}
描述：{event.description}
事件类型：{event.category.value}
事件来源：{event.source}
来源可信度评分：{event.source_trust_score:.2f}
事件自带的情感倾向：{sentiment_desc.get(event.sentiment_bias, '未知')}

你当前的初始观点：{sentiment_desc.get(agent.initial_opinion, '未知')}
"""
        
        if context:
            prompt += f"\n\n相关背景信息：{context}\n"
        
        prompt += """

请基于以上信息，模拟这个角色的思考过程，然后给出对这个事件的最终态度。

输出格式要求（必须严格遵循）：
1. 先给出一段思考过程（2-3句话）
2. 然后输出：最终态度: [态度值]
   其中态度值只能是以下之一：-2, -1, 0, 1, 2
   -2 = 强烈反对
   -1 = 反对
   0 = 中立
   1 = 支持
   2 = 强烈支持

示例：
思考过程：作为一个普通市民，我觉得这项政策对我的生活影响不大，但我也看到了一些潜在的问题。我需要更多信息才能做出明确判断。
最终态度: 0
"""
        return prompt
    
    def _build_interaction_prompt(
        self,
        speaker: Agent,
        listener: Agent,
        topic: str
    ) -> str:
        sentiment_desc = {
            Sentiment.STRONG_OPPOSE: "强烈反对",
            Sentiment.OPPOSE: "反对",
            Sentiment.NEUTRAL: "中立",
            Sentiment.SUPPORT: "支持",
            Sentiment.STRONG_SUPPORT: "强烈支持",
        }
        
        prompt = f"""模拟一次社交媒体或日常生活中的对话互动。

发言者信息：
- 角色：{speaker.role.value}
- 影响力得分：{speaker.influence_score:.2f}
- 对话题"{topic}"的观点：{sentiment_desc.get(speaker.current_opinion, '未知')}

听者信息：
- 角色：{listener.role.value}
- 开放性：{listener.personality.openness:.2f} (越高越容易接受新观点)
- 对话题"{topic}"的当前观点：{sentiment_desc.get(listener.current_opinion, '未知')}

请模拟这次互动后，听者的观点变化。

输出格式要求（必须严格遵循）：
1. 先给出互动过程的简要描述（1-2句话）
2. 然后输出：听者新观点: [观点值]
   其中观点值只能是以下之一：-2, -1, 0, 1, 2
3. 然后输出：互动是否有效: [是/否]
   （互动有效指听者的观点确实受到了发言者的影响，发生了变化或进一步确认）

示例：
互动过程：意见领袖在社交媒体上发表了自己的观点，被这位普通市民看到并认真阅读。
听者新观点: 1
互动是否有效: 是
"""
        return prompt
    
    def _parse_sentiment_response(self, response: str) -> Sentiment:
        patterns = [
            r"最终态度\s*:\s*(-?[0-2])",
            r"态度\s*[：:]\s*(-?[0-2])",
            r"最终态度[：:]\s*([-+]?[0-2])",
            r"最终态度\s*[-+]?([0-2])",
        ]
        
        for pattern in patterns:
            match = re.search(pattern, response)
            if match:
                try:
                    value = int(match.group(1))
                    if -2 <= value <= 2:
                        return Sentiment(value)
                except (ValueError, TypeError):
                    continue
        
        if "强烈反对" in response or "strong oppose" in response.lower():
            return Sentiment.STRONG_OPPOSE
        elif "反对" in response or "oppose" in response.lower():
            return Sentiment.OPPOSE
        elif "支持" in response or "support" in response.lower() and "强烈" not in response:
            return Sentiment.SUPPORT
        elif "强烈支持" in response:
            return Sentiment.STRONG_SUPPORT
        elif "中立" in response or "neutral" in response.lower():
            return Sentiment.NEUTRAL
        
        return Sentiment.NEUTRAL
    
    def _parse_interaction_response(self, response: str, listener: Agent) -> Dict[str, Any]:
        result = {
            "interaction_occurred": False,
            "listener_new_opinion": listener.current_opinion,
            "influence_score": 0.5,
            "shift_magnitude": 0,
        }
        
        opinion_patterns = [
            r"听者新观点\s*:\s*(-?[0-2])",
            r"新观点[：:]\s*(-?[0-2])",
        ]
        
        for pattern in opinion_patterns:
            match = re.search(pattern, response)
            if match:
                try:
                    value = int(match.group(1))
                    if -2 <= value <= 2:
                        result["listener_new_opinion"] = Sentiment(value)
                except (ValueError, TypeError):
                    continue
        
        effective_patterns = [
            r"互动是否有效\s*:\s*(是)",
            r"有效\s*[：:]\s*(是)",
        ]
        
        for pattern in effective_patterns:
            if re.search(pattern, response):
                result["interaction_occurred"] = True
                break
        
        if "是" in response and "有效" in response:
            result["interaction_occurred"] = True
        
        old_value = listener.current_opinion.value
        new_value = result["listener_new_opinion"].value
        result["shift_magnitude"] = abs(new_value - old_value)
        
        return result
    
    def generate_opinion(
        self,
        agent: Agent,
        event: Event,
        context: Optional[str] = None
    ) -> Sentiment:
        prompt = self._build_opinion_prompt(agent, event, context)
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "你是一个社会行为模拟专家，擅长模拟不同社会角色在面对各种事件时的思考和反应。请严格按照要求的格式输出。",
                    },
                    {
                        "role": "user",
                        "content": prompt,
                    },
                ],
                temperature=0.7,
                max_tokens=300,
            )
            
            assistant_message = response.choices[0].message.content
            return self._parse_sentiment_response(assistant_message)
        
        except (APIError, APIConnectionError, RateLimitError) as e:
            print(f"OpenAI API error: {e}, falling back to mock service")
            mock = MockLLMService()
            return mock.generate_opinion(agent, event, context)
        except Exception as e:
            print(f"Unexpected error: {e}, falling back to mock service")
            mock = MockLLMService()
            return mock.generate_opinion(agent, event, context)
    
    def simulate_interaction(
        self,
        speaker: Agent,
        listener: Agent,
        topic: str
    ) -> Dict[str, Any]:
        prompt = self._build_interaction_prompt(speaker, listener, topic)
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "你是一个社会互动模拟专家，擅长模拟不同角色之间的观点传播和影响过程。请严格按照要求的格式输出。",
                    },
                    {
                        "role": "user",
                        "content": prompt,
                    },
                ],
                temperature=0.8,
                max_tokens=200,
            )
            
            assistant_message = response.choices[0].message.content
            result = self._parse_interaction_response(assistant_message, listener)
            result["influence_score"] = speaker.get_influence_multiplier()
            return result
        
        except (APIError, APIConnectionError, RateLimitError) as e:
            print(f"OpenAI API error: {e}, falling back to mock service")
            mock = MockLLMService()
            return mock.simulate_interaction(speaker, listener, topic)
        except Exception as e:
            print(f"Unexpected error: {e}, falling back to mock service")
            mock = MockLLMService()
            return mock.simulate_interaction(speaker, listener, topic)
    
    def analyze_event_impact(
        self,
        event: Event
    ) -> Dict[str, Any]:
        mock = MockLLMService()
        return mock.analyze_event_impact(event)


def get_llm_service() -> BaseLLMService:
    if config.openai.api_key and HAS_OPENAI:
        try:
            return OpenAILLMService()
        except Exception as e:
            print(f"Could not initialize OpenAI service: {e}, using mock service")
            return MockLLMService()
    else:
        print("Using mock LLM service (no OpenAI API key configured)")
        return MockLLMService()


llm_service = get_llm_service()
