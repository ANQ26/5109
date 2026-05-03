import logging
import sys
from typing import Optional, Dict, Any, TypeVar, Type
from dataclasses import dataclass, field, fields
from datetime import datetime
from pathlib import Path
import threading


T = TypeVar("T")


class LogLevel:
    DEBUG = logging.DEBUG
    INFO = logging.INFO
    WARNING = logging.WARNING
    ERROR = logging.ERROR
    CRITICAL = logging.CRITICAL


class LoggerManager:
    _instances: Dict[str, "LoggerManager"] = {}
    _lock = threading.Lock()
    _root_logger_initialized = False
    
    def __new__(cls, name: str = "opinion_simulation"):
        with cls._lock:
            if name not in cls._instances:
                instance = super().__new__(cls)
                instance._initialized = False
                cls._instances[name] = instance
            return cls._instances[name]
    
    def __init__(self, name: str = "opinion_simulation"):
        if self._initialized:
            return
        
        self._name = name
        self._logger: Optional[logging.Logger] = None
        self._initialized = True
        
        self._init_logger()
    
    def _init_logger(self):
        if LoggerManager._root_logger_initialized:
            self._logger = logging.getLogger(self._name)
            return
        
        root_logger = logging.getLogger()
        root_logger.setLevel(logging.INFO)
        
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        
        log_format = (
            "%(asctime)s | %(levelname)-8s | "
            "%(name)s:%(lineno)d | %(message)s"
        )
        formatter = logging.Formatter(log_format, datefmt="%Y-%m-%d %H:%M:%S")
        console_handler.setFormatter(formatter)
        
        root_logger.addHandler(console_handler)
        
        LoggerManager._root_logger_initialized = True
        
        self._logger = logging.getLogger(self._name)
        self._logger.setLevel(logging.INFO)
    
    @property
    def logger(self) -> logging.Logger:
        if self._logger is None:
            self._init_logger()
        return self._logger
    
    def set_level(self, level: int):
        if self._logger:
            self._logger.setLevel(level)
    
    def debug(self, msg: str, *args, **kwargs):
        self.logger.debug(msg, *args, **kwargs)
    
    def info(self, msg: str, *args, **kwargs):
        self.logger.info(msg, *args, **kwargs)
    
    def warning(self, msg: str, *args, **kwargs):
        self.logger.warning(msg, *args, **kwargs)
    
    def error(self, msg: str, *args, exc_info: bool = False, **kwargs):
        self.logger.error(msg, *args, exc_info=exc_info, **kwargs)
    
    def critical(self, msg: str, *args, exc_info: bool = True, **kwargs):
        self.logger.critical(msg, *args, exc_info=exc_info, **kwargs)


logger = LoggerManager()


class ValidationError(Exception):
    def __init__(self, message: str, field: Optional[str] = None):
        super().__init__(message)
        self.message = message
        self.field = field
    
    def __str__(self):
        if self.field:
            return f"Validation failed for field '{self.field}': {self.message}"
        return f"Validation failed: {self.message}"


class TypeValidator:
    @staticmethod
    def validate_int(
        value: Any,
        min_val: Optional[int] = None,
        max_val: Optional[int] = None,
        field_name: str = "value",
    ) -> int:
        if not isinstance(value, (int, float)):
            raise ValidationError(
                f"Expected int or float, got {type(value).__name__}",
                field_name,
            )
        
        int_value = int(value)
        if min_val is not None and int_value < min_val:
            raise ValidationError(
                f"Value {int_value} is less than minimum {min_val}",
                field_name,
            )
        if max_val is not None and int_value > max_val:
            raise ValidationError(
                f"Value {int_value} is greater than maximum {max_val}",
                field_name,
            )
        
        return int_value
    
    @staticmethod
    def validate_float(
        value: Any,
        min_val: Optional[float] = None,
        max_val: Optional[float] = None,
        field_name: str = "value",
    ) -> float:
        if not isinstance(value, (int, float)):
            raise ValidationError(
                f"Expected int or float, got {type(value).__name__}",
                field_name,
            )
        
        float_value = float(value)
        if min_val is not None and float_value < min_val:
            raise ValidationError(
                f"Value {float_value} is less than minimum {min_val}",
                field_name,
            )
        if max_val is not None and float_value > max_val:
            raise ValidationError(
                f"Value {float_value} is greater than maximum {max_val}",
                field_name,
            )
        
        return float_value
    
    @staticmethod
    def validate_string(
        value: Any,
        min_length: int = 0,
        max_length: Optional[int] = None,
        allow_empty: bool = True,
        field_name: str = "value",
    ) -> str:
        if not isinstance(value, str):
            raise ValidationError(
                f"Expected string, got {type(value).__name__}",
                field_name,
            )
        
        if not allow_empty and len(value.strip()) == 0:
            raise ValidationError("String cannot be empty", field_name)
        
        if min_length > 0 and len(value) < min_length:
            raise ValidationError(
                f"String length {len(value)} is less than minimum {min_length}",
                field_name,
            )
        
        if max_length is not None and len(value) > max_length:
            raise ValidationError(
                f"String length {len(value)} exceeds maximum {max_length}",
                field_name,
            )
        
        return value
    
    @staticmethod
    def validate_list(
        value: Any,
        item_type: Optional[Type] = None,
        min_length: int = 0,
        max_length: Optional[int] = None,
        field_name: str = "value",
    ) -> list:
        if not isinstance(value, list):
            raise ValidationError(
                f"Expected list, got {type(value).__name__}",
                field_name,
            )
        
        if min_length > 0 and len(value) < min_length:
            raise ValidationError(
                f"List length {len(value)} is less than minimum {min_length}",
                field_name,
            )
        
        if max_length is not None and len(value) > max_length:
            raise ValidationError(
                f"List length {len(value)} exceeds maximum {max_length}",
                field_name,
            )
        
        if item_type is not None:
            for i, item in enumerate(value):
                if not isinstance(item, item_type):
                    raise ValidationError(
                        f"Item {i} has type {type(item).__name__}, expected {item_type.__name__}",
                        f"{field_name}[{i}]",
                    )
        
        return value
    
    @staticmethod
    def validate_dict(
        value: Any,
        required_keys: Optional[list] = None,
        field_name: str = "value",
    ) -> dict:
        if not isinstance(value, dict):
            raise ValidationError(
                f"Expected dict, got {type(value).__name__}",
                field_name,
            )
        
        if required_keys:
            for key in required_keys:
                if key not in value:
                    raise ValidationError(
                        f"Missing required key: {key}",
                        f"{field_name}.{key}",
                    )
        
        return value


import random
import numpy as np


class SeedManager:
    _global_instance: Optional["SeedManager"] = None
    _lock = threading.Lock()
    
    def __init__(self, seed: Optional[int] = None):
        if seed is None:
            seed = self._generate_random_seed()
        
        self._master_seed = seed
        self._seed_sequence = random.Random(seed)
        self._counter = 0
        
        self._numpy_generator: Optional[np.random.Generator] = None
        self._python_random: Optional[random.Random] = None
        
        self._init_generators()
        
        logger.info(f"SeedManager initialized with master seed: {seed}")
    
    @staticmethod
    def _generate_random_seed() -> int:
        import time
        import hashlib
        
        timestamp = str(time.time_ns()).encode()
        process_id = str(id(object())).encode()
        
        combined = timestamp + process_id
        hash_obj = hashlib.sha256(combined)
        seed = int.from_bytes(hash_obj.digest()[:4], byteorder="big")
        
        return seed % (2**31 - 1)
    
    def _init_generators(self):
        self._python_random = random.Random(self._master_seed)
        
        np_seed = self._seed_sequence.randint(0, 2**32 - 1)
        self._numpy_generator = np.random.Generator(np.random.PCG64(np_seed))
    
    @classmethod
    def get_global(cls, seed: Optional[int] = None) -> "SeedManager":
        with cls._lock:
            if cls._global_instance is None:
                cls._global_instance = cls(seed)
            return cls._global_instance
    
    @classmethod
    def reset_global(cls, seed: Optional[int] = None):
        with cls._lock:
            cls._global_instance = cls(seed)
    
    def get_seed(self) -> int:
        return self._master_seed
    
    def next_int(self, low: int = 0, high: int = 2**31 - 1) -> int:
        self._counter += 1
        return self._python_random.randint(low, high)
    
    def next_float(self) -> float:
        self._counter += 1
        return self._python_random.random()
    
    def next_uniform(self, low: float = 0.0, high: float = 1.0) -> float:
        self._counter += 1
        return self._python_random.uniform(low, high)
    
    def next_beta(self, alpha: float, beta: float) -> float:
        self._counter += 1
        return self._numpy_generator.beta(alpha, beta)
    
    def next_choice(self, population: list, weights: Optional[list] = None, k: int = 1):
        self._counter += 1
        if weights:
            total = sum(weights)
            norm_weights = [w / total for w in weights]
            result = self._numpy_generator.choice(
                population,
                size=k,
                p=norm_weights,
                replace=False if k <= len(population) else True,
            )
        else:
            result = self._numpy_generator.choice(
                population,
                size=k,
                replace=False if k <= len(population) else True,
            )
        
        if k == 1:
            return result[0]
        return list(result)
    
    def shuffle(self, sequence: list) -> list:
        self._counter += 1
        shuffled = list(sequence)
        self._python_random.shuffle(shuffled)
        return shuffled
    
    def get_child_seed(self) -> int:
        self._counter += 1
        return self._seed_sequence.randint(0, 2**32 - 1)
    
    def create_child_manager(self) -> "SeedManager":
        child_seed = self.get_child_seed()
        return SeedManager(child_seed)
    
    @property
    def call_count(self) -> int:
        return self._counter


seed_manager = SeedManager()


class BaseFactory:
    def __init__(self, seed_manager: Optional[SeedManager] = None):
        self._seed_manager = seed_manager or SeedManager.get_global()
        self._cache: Dict[str, Any] = {}
        self._cache_enabled = True
    
    @property
    def seed(self) -> SeedManager:
        return self._seed_manager
    
    def enable_cache(self, enabled: bool = True):
        self._cache_enabled = enabled
    
    def clear_cache(self):
        self._cache.clear()
        logger.debug(f"Cache cleared for {self.__class__.__name__}")
    
    def _get_cache_key(self, *args, **kwargs) -> str:
        key_parts = [str(arg) for arg in args]
        key_parts.extend(f"{k}={v}" for k, v in sorted(kwargs.items()))
        return "|".join(key_parts)
    
    def _get_from_cache(self, key: str) -> Optional[Any]:
        if not self._cache_enabled:
            return None
        return self._cache.get(key)
    
    def _set_to_cache(self, key: str, value: Any):
        if self._cache_enabled:
            self._cache[key] = value


class SimulationContext:
    _instances: Dict[str, "SimulationContext"] = {}
    
    def __init__(
        self,
        context_id: Optional[str] = None,
        seed: Optional[int] = None,
    ):
        import uuid
        
        self._context_id = context_id or str(uuid.uuid4())
        self._seed_manager = SeedManager(seed)
        
        self._components: Dict[str, Any] = {}
        self._config: Dict[str, Any] = {}
        self._created_at = datetime.now()
        
        logger.info(f"SimulationContext created: {self._context_id}")
    
    @classmethod
    def get_or_create(cls, context_id: str, seed: Optional[int] = None) -> "SimulationContext":
        if context_id not in cls._instances:
            cls._instances[context_id] = cls(context_id, seed)
        return cls._instances[context_id]
    
    @classmethod
    def remove(cls, context_id: str):
        if context_id in cls._instances:
            del cls._instances[context_id]
            logger.info(f"SimulationContext removed: {context_id}")
    
    @property
    def context_id(self) -> str:
        return self._context_id
    
    @property
    def seed_manager(self) -> SeedManager:
        return self._seed_manager
    
    @property
    def created_at(self) -> datetime:
        return self._created_at
    
    def get_component(self, key: str, default: Any = None) -> Any:
        return self._components.get(key, default)
    
    def set_component(self, key: str, component: Any):
        self._components[key] = component
        logger.debug(f"Component registered in context: {key}")
    
    def get_config(self, key: str, default: Any = None) -> Any:
        return self._config.get(key, default)
    
    def set_config(self, key: str, value: Any):
        self._config[key] = value
    
    def update_config(self, config_dict: Dict[str, Any]):
        self._config.update(config_dict)
    
    def reset(self, seed: Optional[int] = None):
        self._components.clear()
        self._config.clear()
        self._seed_manager = SeedManager(seed)
        logger.info(f"SimulationContext reset: {self._context_id}")


def safe_execute(
    func,
    *args,
    default_return: Any = None,
    log_error: bool = True,
    reraise: bool = False,
    **kwargs,
) -> Any:
    try:
        return func(*args, **kwargs)
    except ValidationError:
        raise
    except Exception as e:
        if log_error:
            logger.error(
                f"Error executing {func.__name__}: {str(e)}",
                exc_info=True,
            )
        
        if reraise:
            raise
        
        return default_return


def timed_execution(func):
    import time
    
    def wrapper(*args, **kwargs):
        start_time = time.perf_counter()
        try:
            result = func(*args, **kwargs)
            return result
        finally:
            elapsed = time.perf_counter() - start_time
            logger.debug(f"{func.__name__} executed in {elapsed:.4f} seconds")
    
    return wrapper
