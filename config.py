import os
from typing import Optional, Dict, Any
from dataclasses import dataclass, field
from dotenv import load_dotenv

from src.core import TypeValidator, ValidationError, logger

load_dotenv()


def _get_env_int(key: str, default: int) -> int:
    value = os.getenv(key)
    if value is None:
        return default
    try:
        return TypeValidator.validate_int(int(value), field_name=key)
    except ValidationError as e:
        logger.warning(f"Invalid config value for {key}: {e}, using default {default}")
        return default


def _get_env_float(key: str, default: float) -> float:
    value = os.getenv(key)
    if value is None:
        return default
    try:
        return TypeValidator.validate_float(float(value), field_name=key)
    except ValidationError as e:
        logger.warning(f"Invalid config value for {key}: {e}, using default {default}")
        return default


def _get_env_bool(key: str, default: bool) -> bool:
    value = os.getenv(key)
    if value is None:
        return default
    return value.lower() in ("true", "1", "yes", "on")


def _get_env_str(key: str, default: str) -> str:
    value = os.getenv(key)
    if value is None:
        return default
    return TypeValidator.validate_string(value, field_name=key)


@dataclass
class OpenAIConfig:
    api_key: str = ""
    model: str = "gpt-4"
    api_base: Optional[str] = None
    
    max_tokens: int = 500
    temperature: float = 0.7
    request_timeout: float = 30.0
    max_retries: int = 3
    retry_delay: float = 1.0
    
    rate_limit_per_minute: int = 60
    rate_limit_per_day: int = 10000
    enable_rate_limiting: bool = True


@dataclass
class AgentConfig:
    default_count: int = 30
    min_count: int = 5
    max_count: int = 1000
    
    role_distribution: Dict[str, float] = field(default_factory=lambda: {
        "ordinary_citizen": 0.65,
        "opinion_leader": 0.05,
        "media": 0.08,
        "expert": 0.07,
        "activist": 0.08,
        "skeptic": 0.07,
    })
    
    opinion_decay_rate: float = 0.05
    influence_threshold: float = 0.3
    contagion_rate: float = 0.15
    
    opinion_openness_base: float = 0.3
    opinion_openness_scale: float = 0.7
    
    min_influence_multiplier: float = 0.5
    max_influence_multiplier: float = 3.0
    
    activity_level_base: float = 0.3
    activity_level_scale: float = 0.4
    
    connection_count_per_role: Dict[str, float] = field(default_factory=lambda: {
        "ordinary_citizen": 3.0,
        "opinion_leader": 8.0,
        "media": 6.0,
        "expert": 4.0,
        "activist": 5.0,
        "skeptic": 2.0,
    })


@dataclass
class NetworkConfig:
    enable_role_affinity: bool = True
    role_affinity_strength: float = 0.6
    
    enable_opinion_leader_network: bool = True
    opinion_leader_follower_ratio: float = 0.1
    
    enable_media_broadcast: bool = True
    media_connections_per_agent: int = 2
    
    enable_random_connections: bool = True
    random_connection_density: float = 0.02
    
    enable_cache: bool = True
    cache_max_size: int = 100


@dataclass
class InteractionConfig:
    enable_llm_interactions: bool = True
    max_parallel_llm_calls: int = 10
    llm_call_timeout: float = 60.0
    
    event_exposure_base_probability: float = 0.48
    event_exposure_media_factor: float = 0.8
    
    social_interaction_probability: float = 0.25
    max_interactions_per_step: int = 500
    
    influence_decay_per_step: float = 0.05
    
    enable_async_processing: bool = True
    async_batch_size: int = 20


@dataclass
class TippingPointConfig:
    opinion_shift_threshold: float = 0.5
    polarization_threshold: float = 0.3
    contagion_threshold: float = 0.4
    
    minimum_lookback_steps: int = 2
    trend_lookback_steps: int = 5
    
    acceleration_threshold_multiplier: float = 1.5
    minimum_acceleration_magnitude: float = 0.1
    
    enable_statistical_significance: bool = True
    significance_level: float = 0.05


@dataclass
class SimulationConfig:
    max_steps: int = 24
    min_steps: int = 1
    time_step_minutes: int = 60
    
    enable_snapshots: bool = True
    snapshot_interval: int = 1
    
    enable_history_tracking: bool = True
    max_history_length: int = 1000
    
    enable_progress_callback: bool = True
    progress_update_interval: float = 0.1
    
    enable_memory_optimization: bool = True
    agent_opinion_history_max_length: int = 100
    
    seed: Optional[int] = None
    enable_deterministic_mode: bool = True


@dataclass
class NewsConfig:
    api_key: Optional[str] = None
    enabled: bool = False
    
    default_country: str = "cn"
    default_page_size: int = 10
    max_page_size: int = 100
    
    cache_ttl_seconds: int = 300
    enable_cache: bool = True


@dataclass
class LoggingConfig:
    log_level: str = "INFO"
    enable_console_output: bool = True
    enable_file_output: bool = False
    log_file_path: Optional[str] = None
    
    enable_debug_logging: bool = False
    enable_performance_metrics: bool = True


@dataclass
class Config:
    openai: OpenAIConfig
    agent: AgentConfig
    network: NetworkConfig
    interaction: InteractionConfig
    tipping_point: TippingPointConfig
    simulation: SimulationConfig
    news: NewsConfig
    logging: LoggingConfig
    
    _instance: Optional["Config"] = None
    
    @classmethod
    def get_instance(cls) -> "Config":
        if cls._instance is None:
            cls._instance = load_config()
        return cls._instance
    
    @classmethod
    def reset_instance(cls):
        cls._instance = None


def load_config() -> Config:
    openai_config = OpenAIConfig(
        api_key=_get_env_str("OPENAI_API_KEY", ""),
        model=_get_env_str("OPENAI_MODEL", "gpt-4"),
        api_base=os.getenv("OPENAI_API_BASE"),
        max_tokens=_get_env_int("OPENAI_MAX_TOKENS", 500),
        temperature=_get_env_float("OPENAI_TEMPERATURE", 0.7),
        request_timeout=_get_env_float("OPENAI_REQUEST_TIMEOUT", 30.0),
        max_retries=_get_env_int("OPENAI_MAX_RETRIES", 3),
        retry_delay=_get_env_float("OPENAI_RETRY_DELAY", 1.0),
        rate_limit_per_minute=_get_env_int("OPENAI_RATE_LIMIT_PER_MINUTE", 60),
        rate_limit_per_day=_get_env_int("OPENAI_RATE_LIMIT_PER_DAY", 10000),
        enable_rate_limiting=_get_env_bool("OPENAI_ENABLE_RATE_LIMITING", True),
    )
    
    agent_config = AgentConfig(
        default_count=_get_env_int("SIMULATION_MAX_AGENTS", 30),
        max_count=_get_env_int("AGENT_MAX_COUNT", 1000),
        opinion_decay_rate=_get_env_float("OPINION_DECAY_RATE", 0.05),
        influence_threshold=_get_env_float("INFLUENCE_THRESHOLD", 0.3),
        contagion_rate=_get_env_float("CONTAGION_RATE", 0.15),
    )
    
    network_config = NetworkConfig(
        enable_role_affinity=_get_env_bool("NETWORK_ENABLE_ROLE_AFFINITY", True),
        role_affinity_strength=_get_env_float("NETWORK_ROLE_AFFINITY_STRENGTH", 0.6),
        enable_opinion_leader_network=_get_env_bool("NETWORK_ENABLE_LEADER_NETWORK", True),
        opinion_leader_follower_ratio=_get_env_float("NETWORK_LEADER_FOLLOWER_RATIO", 0.1),
        enable_media_broadcast=_get_env_bool("NETWORK_ENABLE_MEDIA_BROADCAST", True),
        media_connections_per_agent=_get_env_int("NETWORK_MEDIA_CONNECTIONS", 2),
        enable_random_connections=_get_env_bool("NETWORK_ENABLE_RANDOM", True),
        random_connection_density=_get_env_float("NETWORK_RANDOM_DENSITY", 0.02),
        enable_cache=_get_env_bool("NETWORK_ENABLE_CACHE", True),
        cache_max_size=_get_env_int("NETWORK_CACHE_MAX_SIZE", 100),
    )
    
    interaction_config = InteractionConfig(
        enable_llm_interactions=_get_env_bool("INTERACTION_ENABLE_LLM", True),
        max_parallel_llm_calls=_get_env_int("INTERACTION_MAX_PARALLEL", 10),
        llm_call_timeout=_get_env_float("INTERACTION_LLM_TIMEOUT", 60.0),
        event_exposure_base_probability=_get_env_float("INTERACTION_EXPOSURE_BASE", 0.48),
        social_interaction_probability=_get_env_float("INTERACTION_SOCIAL_PROB", 0.25),
        max_interactions_per_step=_get_env_int("INTERACTION_MAX_PER_STEP", 500),
        influence_decay_per_step=_get_env_float("INTERACTION_DECAY_RATE", 0.05),
        enable_async_processing=_get_env_bool("INTERACTION_ENABLE_ASYNC", True),
        async_batch_size=_get_env_int("INTERACTION_ASYNC_BATCH", 20),
    )
    
    tipping_point_config = TippingPointConfig(
        opinion_shift_threshold=_get_env_float("TIPPING_SHIFT_THRESHOLD", 0.5),
        polarization_threshold=_get_env_float("TIPPING_POLARIZATION_THRESHOLD", 0.3),
        contagion_threshold=_get_env_float("TIPPING_CONTAGION_THRESHOLD", 0.4),
        minimum_lookback_steps=_get_env_int("TIPPING_MIN_LOOKBACK", 2),
        trend_lookback_steps=_get_env_int("TIPPING_TREND_LOOKBACK", 5),
        acceleration_threshold_multiplier=_get_env_float("TIPPING_ACCELERATION_MULTIPLIER", 1.5),
        minimum_acceleration_magnitude=_get_env_float("TIPPING_MIN_ACCELERATION", 0.1),
        enable_statistical_significance=_get_env_bool("TIPPING_ENABLE_STAT_TEST", True),
        significance_level=_get_env_float("TIPPING_SIGNIFICANCE_LEVEL", 0.05),
    )
    
    seed_str = os.getenv("SIMULATION_SEED")
    seed = int(seed_str) if seed_str and seed_str.strip() else None
    
    simulation_config = SimulationConfig(
        max_steps=_get_env_int("SIMULATION_DEFAULT_STEPS", 24),
        min_steps=_get_env_int("SIMULATION_MIN_STEPS", 1),
        time_step_minutes=_get_env_int("SIMULATION_TIME_STEP_MINUTES", 60),
        enable_snapshots=_get_env_bool("SIMULATION_ENABLE_SNAPSHOTS", True),
        snapshot_interval=_get_env_int("SIMULATION_SNAPSHOT_INTERVAL", 1),
        enable_history_tracking=_get_env_bool("SIMULATION_ENABLE_HISTORY", True),
        max_history_length=_get_env_int("SIMULATION_MAX_HISTORY", 1000),
        enable_progress_callback=_get_env_bool("SIMULATION_ENABLE_PROGRESS", True),
        progress_update_interval=_get_env_float("SIMULATION_PROGRESS_INTERVAL", 0.1),
        enable_memory_optimization=_get_env_bool("SIMULATION_ENABLE_MEMORY_OPT", True),
        agent_opinion_history_max_length=_get_env_int("SIMULATION_HISTORY_MAX_LEN", 100),
        seed=seed,
        enable_deterministic_mode=_get_env_bool("SIMULATION_DETERMINISTIC", True),
    )
    
    news_config = NewsConfig(
        api_key=os.getenv("NEWS_API_KEY"),
        enabled=_get_env_bool("NEWS_API_ENABLED", False),
        default_country=_get_env_str("NEWS_DEFAULT_COUNTRY", "cn"),
        default_page_size=_get_env_int("NEWS_PAGE_SIZE", 10),
        max_page_size=_get_env_int("NEWS_MAX_PAGE_SIZE", 100),
        cache_ttl_seconds=_get_env_int("NEWS_CACHE_TTL", 300),
        enable_cache=_get_env_bool("NEWS_ENABLE_CACHE", True),
    )
    
    logging_config = LoggingConfig(
        log_level=_get_env_str("LOG_LEVEL", "INFO"),
        enable_console_output=_get_env_bool("LOG_ENABLE_CONSOLE", True),
        enable_file_output=_get_env_bool("LOG_ENABLE_FILE", False),
        log_file_path=os.getenv("LOG_FILE_PATH"),
        enable_debug_logging=_get_env_bool("LOG_ENABLE_DEBUG", False),
        enable_performance_metrics=_get_env_bool("LOG_ENABLE_METRICS", True),
    )
    
    config = Config(
        openai=openai_config,
        agent=agent_config,
        network=network_config,
        interaction=interaction_config,
        tipping_point=tipping_point_config,
        simulation=simulation_config,
        news=news_config,
        logging=logging_config,
    )
    
    Config._instance = config
    
    logger.info("Configuration loaded successfully")
    
    return config


config = load_config()
