import os
from typing import Optional
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass
class OpenAIConfig:
    api_key: str
    model: str
    api_base: Optional[str] = None


@dataclass
class SimulationConfig:
    max_agents: int = 50
    default_steps: int = 24
    time_step_minutes: int = 60
    opinion_decay_rate: float = 0.05
    influence_threshold: float = 0.3
    contagion_rate: float = 0.15


@dataclass
class NewsConfig:
    api_key: Optional[str] = None
    enabled: bool = False


@dataclass
class Config:
    openai: OpenAIConfig
    simulation: SimulationConfig
    news: NewsConfig
    log_level: str = "INFO"


def load_config() -> Config:
    openai_config = OpenAIConfig(
        api_key=os.getenv("OPENAI_API_KEY", ""),
        model=os.getenv("OPENAI_MODEL", "gpt-4"),
        api_base=os.getenv("OPENAI_API_BASE"),
    )

    simulation_config = SimulationConfig(
        max_agents=int(os.getenv("SIMULATION_MAX_AGENTS", "50")),
        default_steps=int(os.getenv("SIMULATION_DEFAULT_STEPS", "24")),
        time_step_minutes=int(os.getenv("SIMULATION_TIME_STEP_MINUTES", "60")),
    )

    news_config = NewsConfig(
        api_key=os.getenv("NEWS_API_KEY"),
        enabled=os.getenv("NEWS_API_ENABLED", "false").lower() == "true",
    )

    return Config(
        openai=openai_config,
        simulation=simulation_config,
        news=news_config,
        log_level=os.getenv("LOG_LEVEL", "INFO"),
    )


config = load_config()
