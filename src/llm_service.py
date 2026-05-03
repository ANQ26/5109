import re
import time
import asyncio
import threading
from typing import Optional, List, Dict, Any, Tuple, Awaitable
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from collections import deque
from datetime import datetime

try:
    from openai import OpenAI, APIError, APIConnectionError, RateLimitError
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False

from src.models import Agent, Event, Sentiment, SocialRole
from src.core import (
    TypeValidator,
    ValidationError,
    logger,
    safe_execute,
    timed_execution,
)
from config import config


@dataclass
class RateLimitState:
    max_per_minute: int = 60
    max_per_day: int = 10000
    
    requests_this_minute: int = 0
    requests_today: int = 0
    minute_start_time: float = field(default_factory=time.time)
    day_start_time: float = field(default_factory=time.time)
    
    request_history: deque = field(default_factory=lambda: deque(maxlen=1000))
    
    _lock: threading.Lock = field(default_factory=threading.Lock)
    
    def can_make_request(self) -> bool:
        with self._lock:
            now = time.time()
            
            minute_elapsed = now - self.minute_start_time
            if minute_elapsed >= 60:
                self.requests_this_minute = 0
                self.minute_start_time = now
            
            day_elapsed = now - self.day_start_time
            if day_elapsed >= 86400:
                self.requests_today = 0
                self.day_start_time = now
            
            if self.requests_this_minute >= self.max_per_minute:
                return False
            
            if self.requests_today >= self.max_per_day:
                return False
            
            return True
    
    def record_request(self, success: bool = True):
        with self._lock:
            now = time.time()
            self.requests_this_minute += 1
            self.requests_today += 1
            self.request_history.append({
                "time": now,
                "success": success,
            })
    
    def get_wait_time_seconds(self) -> float:
        with self._lock:
            if self.requests_this_minute < self.max_per_minute:
                return 0
            
            minute_elapsed = time.time() - self.minute_start_time
            if minute_elapsed < 60:
                return 60 - minute_elapsed
            
            return 1.0
    
    def get_statistics(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "max_per_minute": self.max_per_minute,
                "max_per_day": self.max_per_day,
                "requests_this_minute": self.requests_this_minute,
                "requests_today": self.requests_today,
                "minute_remaining": max(0, 60 - (time.time() - self.minute_start_time)),
                "history_count": len(self.request_history),
            }


@dataclass
class RetryConfig:
    max_retries: int = 3
    initial_delay: float = 1.0
    max_delay: float = 30.0
    backoff_factor: float = 2.0
    jitter: bool = True
    
    retryable_exceptions: Tuple[type, ...] = field(
        default_factory=lambda: (APIError, APIConnectionError, RateLimitError)
    )


class BaseLLMService(ABC):
    def __init__(
        self,
        rate_limit_state: Optional[RateLimitState] = None,
        retry_config: Optional[RetryConfig] = None,
    ):
        self._rate_limit = rate_limit_state or RateLimitState(
            max_per_minute=config.openai.rate_limit_per_minute,
            max_per_day=config.openai.rate_limit_per_day,
        )
        self._retry_config = retry_config or RetryConfig(
            max_retries=config.openai.max_retries,
            initial_delay=config.openai.retry_delay,
        )
        
        self._request_counter = 0
        self._error_counter = 0
        self._lock = threading.Lock()
    
    @abstractmethod
    def generate_opinion(
        self,
        agent: Agent,
        event: Event,
        context: Optional[str] = None,
    ) -> Sentiment:
        pass
    
    @abstractmethod
    async def generate_opinion_async(
        self,
        agent: Agent,
        event: Event,
        context: Optional[str] = None,
    ) -> Sentiment:
        pass
    
    @abstractmethod
    def simulate_interaction(
        self,
        speaker: Agent,
        listener: Agent,
        topic: str,
    ) -> Dict[str, Any]:
        pass
    
    @abstractmethod
    async def simulate_interaction_async(
        self,
        speaker: Agent,
        listener: Agent,
        topic: str,
    ) -> Dict[str, Any]:
        pass
    
    @abstractmethod
    def analyze_event_impact(
        self,
        event: Event,
    ) -> Dict[str, Any]:
        pass
    
    def _wait_for_rate_limit(self):
        if not config.openai.enable_rate_limiting:
            return
        
        wait_attempts = 0
        max_wait_attempts = 10
        
        while not self._rate_limit.can_make_request() and wait_attempts < max_wait_attempts:
            wait_time = self._rate_limit.get_wait_time_seconds()
            logger.warning(
                f"Rate limit reached. Waiting {wait_time:.1f} seconds. "
                f"Stats: {self._rate_limit.get_statistics()}"
            )
            time.sleep(min(wait_time + 0.1, 5.0))
            wait_attempts += 1
        
        if wait_attempts >= max_wait_attempts:
            logger.error("Rate limit wait timeout exceeded")
    
    def _execute_with_retry(
        self,
        func,
        *args,
        **kwargs,
    ) -> Any:
        retries = 0
        last_exception = None
        
        while retries <= self._retry_config.max_retries:
            try:
                self._wait_for_rate_limit()
                
                with self._lock:
                    self._request_counter += 1
                
                result = func(*args, **kwargs)
                
                self._rate_limit.record_request(success=True)
                return result
                
            except self._retry_config.retryable_exceptions as e:
                last_exception = e
                retries += 1
                
                with self._lock:
                    self._error_counter += 1
                
                if retries > self._retry_config.max_retries:
                    logger.error(
                        f"Max retries ({self._retry_config.max_retries}) exceeded. "
                        f"Last error: {str(e)}"
                    )
                    raise
                
                delay = self._calculate_retry_delay(retries)
                
                logger.warning(
                    f"Request failed (attempt {retries}/{self._retry_config.max_retries}). "
                    f"Retrying in {delay:.2f}s. Error: {str(e)}"
                )
                
                time.sleep(delay)
            
            except Exception as e:
                with self._lock:
                    self._error_counter += 1
                logger.error(f"Non-retryable error: {str(e)}", exc_info=True)
                raise
        
        raise last_exception or RuntimeError("Retry loop completed without result")
    
    async def _execute_with_retry_async(
        self,
        func: Awaitable,
        *args,
        **kwargs,
    ) -> Any:
        retries = 0
        last_exception = None
        
        while retries <= self._retry_config.max_retries:
            try:
                while not self._rate_limit.can_make_request():
                    wait_time = self._rate_limit.get_wait_time_seconds()
                    logger.warning(
                        f"Rate limit reached. Waiting {wait_time:.1f} seconds (async)."
                    )
                    await asyncio.sleep(min(wait_time + 0.1, 5.0))
                
                with self._lock:
                    self._request_counter += 1
                
                result = await func(*args, **kwargs)
                
                self._rate_limit.record_request(success=True)
                return result
                
            except self._retry_config.retryable_exceptions as e:
                last_exception = e
                retries += 1
                
                with self._lock:
                    self._error_counter += 1
                
                if retries > self._retry_config.max_retries:
                    logger.error(
                        f"Max retries ({self._retry_config.max_retries}) exceeded (async). "
                        f"Last error: {str(e)}"
                    )
                    raise
                
                delay = self._calculate_retry_delay(retries)
                
                logger.warning(
                    f"Async request failed (attempt {retries}/{self._retry_config.max_retries}). "
                    f"Retrying in {delay:.2f}s. Error: {str(e)}"
                )
                
                await asyncio.sleep(delay)
            
            except Exception as e:
                with self._lock:
                    self._error_counter += 1
                logger.error(f"Non-retryable async error: {str(e)}", exc_info=True)
                raise
        
        raise last_exception or RuntimeError("Async retry loop completed without result")
    
    def _calculate_retry_delay(self, attempt: int) -> float:
        cfg = self._retry_config
        
        delay = cfg.initial_delay * (cfg.backoff_factor ** (attempt - 1))
        delay = min(delay, cfg.max_delay)
        
        if cfg.jitter:
            import random
            delay = delay * (0.5 + random.random())
        
        return delay
    
    def get_statistics(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "total_requests": self._request_counter,
                "total_errors": self._error_counter,
                "error_rate": (
                    self._error_counter / self._request_counter
                    if self._request_counter > 0 else 0.0
                ),
                "rate_limit": self._rate_limit.get_statistics(),
            }


class MockLLMService(BaseLLMService):
    def __init__(
        self,
        rate_limit_state: Optional[RateLimitState] = None,
        retry_config: Optional[RetryConfig] = None,
    ):
        super().__init__(rate_limit_state, retry_config)
        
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
        
        self._rng_seed = int(time.time() * 1000) % (2**31 - 1)
        logger.info("MockLLMService initialized (no API key required)")
    
    def _get_random(self) -> float:
        self._rng_seed = (self._rng_seed * 1103515245 + 12345) & 0x7FFFFFFF
        return self._rng_seed / 0x7FFFFFFF
    
    def _get_choice(self, population: list, weights: Optional[list] = None):
        if weights:
            total = sum(weights)
            r = self._get_random() * total
            
            cumulative = 0
            for i, w in enumerate(weights):
                cumulative += w
                if cumulative >= r:
                    return population[i]
            
            return population[-1]
        else:
            idx = int(self._get_random() * len(population))
            return population[idx]
    
    def generate_opinion(
        self,
        agent: Agent,
        event: Event,
        context: Optional[str] = None,
    ) -> Sentiment:
        def _generate():
            base_weights = self.opinion_weights.get(
                agent.role,
                self.opinion_weights[SocialRole.ORDINARY_CITIZEN],
            )
            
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
            
            rand = self._get_random()
            cumulative = 0
            
            for sentiment_str, weight in normalized.items():
                cumulative += weight
                if rand <= cumulative:
                    if sentiment_str == "support":
                        return Sentiment.SUPPORT if self._get_random() < 0.7 else Sentiment.STRONG_SUPPORT
                    elif sentiment_str == "oppose":
                        return Sentiment.OPPOSE if self._get_random() < 0.7 else Sentiment.STRONG_OPPOSE
                    else:
                        return Sentiment.NEUTRAL
            
            return Sentiment.NEUTRAL
        
        return self._execute_with_retry(_generate)
    
    async def generate_opinion_async(
        self,
        agent: Agent,
        event: Event,
        context: Optional[str] = None,
    ) -> Sentiment:
        await asyncio.sleep(0)
        return self.generate_opinion(agent, event, context)
    
    def simulate_interaction(
        self,
        speaker: Agent,
        listener: Agent,
        topic: str,
    ) -> Dict[str, Any]:
        def _simulate():
            speaker_influence = speaker.get_influence_multiplier()
            listener_openness = listener.personality.openness
            
            influence_prob = min(0.9, speaker_influence * listener_openness * 0.3)
            
            if self._get_random() < influence_prob:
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
        
        return self._execute_with_retry(_simulate)
    
    async def simulate_interaction_async(
        self,
        speaker: Agent,
        listener: Agent,
        topic: str,
    ) -> Dict[str, Any]:
        await asyncio.sleep(0)
        return self.simulate_interaction(speaker, listener, topic)
    
    def analyze_event_impact(
        self,
        event: Event,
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
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        api_base: Optional[str] = None,
        rate_limit_state: Optional[RateLimitState] = None,
        retry_config: Optional[RetryConfig] = None,
    ):
        super().__init__(rate_limit_state, retry_config)
        
        if not HAS_OPENAI:
            raise ImportError("OpenAI package not installed. Install with: pip install openai")
        
        self._api_key = api_key or config.openai.api_key
        self._model = model or config.openai.model
        self._api_base = api_base or config.openai.api_base
        
        if not self._api_key:
            raise ValueError("OpenAI API key is required")
        
        self._client = OpenAI(
            api_key=self._api_key,
            base_url=self._api_base,
            timeout=config.openai.request_timeout,
        )
        
        self._async_client: Optional[Any] = None
        
        try:
            from openai import AsyncOpenAI
            self._async_client = AsyncOpenAI(
                api_key=self._api_key,
                base_url=self._api_base,
                timeout=config.openai.request_timeout,
            )
        except ImportError:
            logger.warning("AsyncOpenAI not available, async calls will use sync wrapper")
        
        logger.info(f"OpenAILLMService initialized with model: {self._model}")
    
    def _build_opinion_prompt(
        self,
        agent: Agent,
        event: Event,
        context: Optional[str],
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
        topic: str,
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
        context: Optional[str] = None,
    ) -> Sentiment:
        prompt = self._build_opinion_prompt(agent, event, context)
        
        def _call_api():
            response = self._client.chat.completions.create(
                model=self._model,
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
                temperature=config.openai.temperature,
                max_tokens=config.openai.max_tokens,
            )
            
            assistant_message = response.choices[0].message.content
            return self._parse_sentiment_response(assistant_message)
        
        try:
            return self._execute_with_retry(_call_api)
        except Exception as e:
            logger.error(f"OpenAI generate_opinion failed, falling back to mock: {e}")
            mock = MockLLMService()
            return mock.generate_opinion(agent, event, context)
    
    async def generate_opinion_async(
        self,
        agent: Agent,
        event: Event,
        context: Optional[str] = None,
    ) -> Sentiment:
        if self._async_client is None:
            return self.generate_opinion(agent, event, context)
        
        prompt = self._build_opinion_prompt(agent, event, context)
        
        async def _call_api():
            response = await self._async_client.chat.completions.create(
                model=self._model,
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
                temperature=config.openai.temperature,
                max_tokens=config.openai.max_tokens,
            )
            
            assistant_message = response.choices[0].message.content
            return self._parse_sentiment_response(assistant_message)
        
        try:
            return await self._execute_with_retry_async(_call_api)
        except Exception as e:
            logger.error(f"OpenAI generate_opinion_async failed, falling back to mock: {e}")
            mock = MockLLMService()
            return await mock.generate_opinion_async(agent, event, context)
    
    def simulate_interaction(
        self,
        speaker: Agent,
        listener: Agent,
        topic: str,
    ) -> Dict[str, Any]:
        prompt = self._build_interaction_prompt(speaker, listener, topic)
        
        def _call_api():
            response = self._client.chat.completions.create(
                model=self._model,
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
        
        try:
            return self._execute_with_retry(_call_api)
        except Exception as e:
            logger.error(f"OpenAI simulate_interaction failed, falling back to mock: {e}")
            mock = MockLLMService()
            return mock.simulate_interaction(speaker, listener, topic)
    
    async def simulate_interaction_async(
        self,
        speaker: Agent,
        listener: Agent,
        topic: str,
    ) -> Dict[str, Any]:
        if self._async_client is None:
            return self.simulate_interaction(speaker, listener, topic)
        
        prompt = self._build_interaction_prompt(speaker, listener, topic)
        
        async def _call_api():
            response = await self._async_client.chat.completions.create(
                model=self._model,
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
        
        try:
            return await self._execute_with_retry_async(_call_api)
        except Exception as e:
            logger.error(f"OpenAI simulate_interaction_async failed, falling back to mock: {e}")
            mock = MockLLMService()
            return await mock.simulate_interaction_async(speaker, listener, topic)
    
    def analyze_event_impact(
        self,
        event: Event,
    ) -> Dict[str, Any]:
        mock = MockLLMService()
        return mock.analyze_event_impact(event)


_llm_instance: Optional[BaseLLMService] = None
_llm_lock = threading.Lock()


def get_llm_service() -> BaseLLMService:
    global _llm_instance
    
    with _llm_lock:
        if _llm_instance is not None:
            return _llm_instance
        
        if config.openai.api_key and HAS_OPENAI:
            try:
                _llm_instance = OpenAILLMService()
                logger.info("Initialized OpenAI LLM service")
                return _llm_instance
            except Exception as e:
                logger.warning(f"Could not initialize OpenAI service: {e}, using mock service")
        
        _llm_instance = MockLLMService()
        logger.info("Initialized Mock LLM service (no API key required)")
        return _llm_instance


def reset_llm_service():
    global _llm_instance
    with _llm_lock:
        _llm_instance = None
        logger.info("LLM service reset")


def create_llm_service(
    use_openai: bool = True,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
) -> BaseLLMService:
    if use_openai and (api_key or config.openai.api_key):
        try:
            return OpenAILLMService(api_key=api_key, model=model)
        except Exception as e:
            logger.warning(f"Could not create OpenAI service: {e}")
    
    return MockLLMService()
