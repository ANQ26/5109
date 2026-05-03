from typing import List, Dict, Optional, Any, Tuple, Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import uuid
import copy

from src.models import Agent, Event, OpinionSnapshot, TippingPoint
from src.simulation_engine import SimulationResult, SimulationStepResult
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


class ExperimentStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ComparisonMetricType(Enum):
    AVERAGE_OPINION = "average_opinion"
    POLARIZATION_INDEX = "polarization_index"
    TIPPING_POINT_COUNT = "tipping_point_count"
    INFECTION_RATE = "infection_rate"
    ENGAGEMENT_RATE = "engagement_rate"
    SPREAD_RATE = "spread_rate"
    INTERACTION_COUNT = "interaction_count"
    EXECUTION_TIME = "execution_time"


@dataclass
class SimulationConfigSet:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    name: str = "未命名配置"
    description: str = ""
    
    num_agents: int = 30
    max_steps: int = 24
    
    role_distribution: Dict[str, float] = field(default_factory=dict)
    
    event_titles: List[str] = field(default_factory=list)
    custom_events: List[Dict] = field(default_factory=list)
    
    interaction_params: Dict[str, Any] = field(default_factory=dict)
    contagion_params: Dict[str, Any] = field(default_factory=dict)
    network_params: Dict[str, Any] = field(default_factory=dict)
    
    seed: Optional[int] = None
    
    tags: List[str] = field(default_factory=list)
    
    created_at: datetime = field(default_factory=datetime.now)
    
    def __post_init__(self):
        self.num_agents = TypeValidator.validate_int(
            self.num_agents, min_val=1, max_val=1000, field_name="num_agents"
        )
        self.max_steps = TypeValidator.validate_int(
            self.max_steps, min_val=1, max_val=100, field_name="max_steps"
        )
        
        if not self.role_distribution:
            self.role_distribution = {
                "ordinary_citizen": 0.65,
                "opinion_leader": 0.05,
                "media": 0.08,
                "expert": 0.07,
                "activist": 0.08,
                "skeptic": 0.07,
            }
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "num_agents": self.num_agents,
            "max_steps": self.max_steps,
            "role_distribution": self.role_distribution,
            "event_titles": self.event_titles,
            "custom_events_count": len(self.custom_events),
            "seed": self.seed,
            "tags": self.tags,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


@dataclass
class ExperimentRun:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    config_id: str = ""
    config_name: str = ""
    
    status: ExperimentStatus = ExperimentStatus.PENDING
    
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    execution_time_seconds: float = 0.0
    
    result: Optional[SimulationResult] = None
    error_message: Optional[str] = None
    
    metrics: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        if isinstance(self.status, str):
            self.status = ExperimentStatus(self.status)
    
    def to_dict(self, include_result: bool = False) -> Dict[str, Any]:
        result = {
            "id": self.id,
            "config_id": self.config_id,
            "config_name": self.config_name,
            "status": self.status.value,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "execution_time_seconds": self.execution_time_seconds,
            "error_message": self.error_message,
            "metrics": self.metrics,
        }
        
        if include_result and self.result:
            result["result_summary"] = {
                "final_summary": self.result.final_summary,
                "snapshot_count": len(self.result.snapshots),
                "tipping_point_count": len(self.result.tipping_points),
            }
        
        return result


@dataclass
class ComparisonReport:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    experiment_id: str = ""
    experiment_name: str = ""
    
    configs_compared: List[str] = field(default_factory=list)
    
    metric_comparisons: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    
    snapshot_comparison: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    
    tipping_point_analysis: Dict[str, Any] = field(default_factory=dict)
    
    recommendations: List[Dict[str, Any]] = field(default_factory=list)
    
    generated_at: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "experiment_id": self.experiment_id,
            "experiment_name": self.experiment_name,
            "configs_compared": self.configs_compared,
            "metric_comparisons": self.metric_comparisons,
            "snapshot_comparison": {
                str(k): v for k, v in self.snapshot_comparison.items()
            },
            "tipping_point_analysis": self.tipping_point_analysis,
            "recommendations": self.recommendations,
            "generated_at": self.generated_at.isoformat() if self.generated_at else None,
        }


class ComparisonExperiment:
    def __init__(
        self,
        name: str = "未命名实验",
        description: str = "",
        seed_manager: Optional[SeedManager] = None,
        max_runs: int = 10,
    ):
        self._name = name
        self._description = description
        self._seed = seed_manager or SeedManager.get_global()
        
        self._max_runs = TypeValidator.validate_int(
            max_runs, min_val=2, max_val=50, field_name="max_runs"
        )
        
        self._configs: Dict[str, SimulationConfigSet] = {}
        self._runs: Dict[str, ExperimentRun] = {}
        
        self._status: ExperimentStatus = ExperimentStatus.PENDING
        
        self._reports: SizedDict = SizedDict(10)
        
        self._should_stop = False
        
        logger.info(
            f"ComparisonExperiment created: {name}, max_runs={max_runs}"
        )
    
    @property
    def name(self) -> str:
        return self._name
    
    @property
    def status(self) -> ExperimentStatus:
        return self._status
    
    def add_config(
        self,
        config: SimulationConfigSet,
    ) -> str:
        if not isinstance(config, SimulationConfigSet):
            raise ValidationError(
                f"Expected SimulationConfigSet, got {type(config).__name__}", "config"
            )
        
        if len(self._configs) >= self._max_runs:
            raise ValueError(
                f"Maximum configs ({self._max_runs}) reached for this experiment"
            )
        
        self._configs[config.id] = config
        
        run = ExperimentRun(
            config_id=config.id,
            config_name=config.name,
            status=ExperimentStatus.PENDING,
        )
        self._runs[run.id] = run
        
        logger.info(
            f"Added config to experiment: {config.name} (id={config.id})"
        )
        
        return config.id
    
    def add_baseline_config(
        self,
        name: str = "基线配置",
        num_agents: int = 30,
        max_steps: int = 24,
        seed: int = 42,
    ) -> str:
        config = SimulationConfigSet(
            name=name,
            description="实验基线配置，使用默认参数",
            num_agents=num_agents,
            max_steps=max_steps,
            seed=seed,
            tags=["baseline", "reference"],
        )
        return self.add_config(config)
    
    def create_variation_config(
        self,
        base_config_id: str,
        name: str,
        description: str = "",
        **variations,
    ) -> Optional[str]:
        base_config = self._configs.get(base_config_id)
        if not base_config:
            logger.warning(f"Base config not found: {base_config_id}")
            return None
        
        new_config = copy.deepcopy(base_config)
        new_config.id = str(uuid.uuid4())
        new_config.name = name
        new_config.description = description
        new_config.created_at = datetime.now()
        new_config.tags = [*base_config.tags, "variation"]
        
        for key, value in variations.items():
            if hasattr(new_config, key):
                setattr(new_config, key, value)
        
        return self.add_config(new_config)
    
    def get_configs(self) -> List[SimulationConfigSet]:
        return list(self._configs.values())
    
    def get_runs(self) -> List[ExperimentRun]:
        return list(self._runs.values())
    
    @timed_execution
    def run_all(
        self,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> Dict[str, ExperimentRun]:
        if self._status == ExperimentStatus.RUNNING:
            logger.warning("Experiment already running")
            return self._runs
        
        self._status = ExperimentStatus.RUNNING
        self._should_stop = False
        
        total_configs = len(self._configs)
        completed = 0
        
        for config_id, config in self._configs.items():
            if self._should_stop:
                break
            
            run = next(
                (r for r in self._runs.values() if r.config_id == config_id),
                None,
            )
            
            if not run:
                continue
            
            if progress_callback:
                progress_callback(completed, total_configs, f"运行: {config.name}")
            
            try:
                result = self._run_single_config(config, run)
                completed += 1
                
                logger.info(
                    f"Config {config.name} completed in "
                    f"{run.execution_time_seconds:.2f}s"
                )
            
            except Exception as e:
                run.status = ExperimentStatus.FAILED
                run.error_message = str(e)
                logger.error(f"Config {config.name} failed: {e}")
                
                if progress_callback:
                    progress_callback(completed, total_configs, f"失败: {config.name}")
        
        all_completed = all(
            r.status in [ExperimentStatus.COMPLETED, ExperimentStatus.FAILED]
            for r in self._runs.values()
        )
        
        if self._should_stop:
            self._status = ExperimentStatus.CANCELLED
        elif all_completed:
            self._status = ExperimentStatus.COMPLETED
        
        logger.info(
            f"Experiment {self._name} finished: "
            f"status={self._status.value}, "
            f"completed={sum(1 for r in self._runs.values() if r.status == ExperimentStatus.COMPLETED)}"
        )
        
        return self._runs
    
    def _run_single_config(
        self,
        config: SimulationConfigSet,
        run: ExperimentRun,
    ) -> Optional[SimulationResult]:
        import time
        
        run.status = ExperimentStatus.RUNNING
        run.start_time = datetime.now()
        start_perf = time.perf_counter()
        
        try:
            from src.simulation_engine import create_simulation_engine
            from src.data_collector import mock_event_generator
            from src.models import Event, EventCategory, Sentiment
            
            engine = create_simulation_engine(
                num_agents=config.num_agents,
                max_steps=config.max_steps,
                seed=config.seed,
            )
            
            events = []
            if config.event_titles:
                for title in config.event_titles:
                    for preset in mock_event_generator.PRESET_EVENTS:
                        if preset["title"] == title:
                            event = Event(
                                title=preset["title"],
                                description=preset["description"],
                                category=EventCategory(preset["category"]),
                                sentiment_bias=Sentiment(preset["sentiment_bias"]),
                                source=preset["source"],
                                source_trust_score=preset["source_trust_score"],
                                reach_estimate=preset["reach_estimate"],
                                media_coverage=preset["media_coverage"],
                                related_keywords=preset.get("keywords", []),
                            )
                            events.append(event)
                            break
            
            if not events:
                events = mock_event_generator.generate_events(count=2)
            
            engine.setup(initial_events=events)
            
            result = engine._run_to_completion()
            
            run.execution_time_seconds = time.perf_counter() - start_perf
            run.end_time = datetime.now()
            run.result = result
            run.status = ExperimentStatus.COMPLETED
            
            run.metrics = self._extract_metrics(result)
            
            return result
        
        except Exception as e:
            run.execution_time_seconds = time.perf_counter() - start_perf
            run.end_time = datetime.now()
            run.status = ExperimentStatus.FAILED
            run.error_message = str(e)
            raise
    
    def _extract_metrics(self, result: SimulationResult) -> Dict[str, Any]:
        if not result or not result.snapshots:
            return {}
        
        final_snapshot = result.snapshots[-1] if result.snapshots else None
        
        metrics = {
            "total_steps": result.final_summary.get("total_steps", 0),
            "total_agents": result.final_summary.get("total_agents", 0),
            "total_interactions": result.final_summary.get("total_interactions", 0),
            "tipping_point_count": len(result.tipping_points),
            "execution_time_seconds": result.execution_time_seconds,
            "seed_used": result.seed_used,
        }
        
        if final_snapshot:
            metrics.update({
                "final_average_opinion": final_snapshot.average_opinion,
                "final_polarization": final_snapshot.opinion_polarization,
                "final_engagement_rate": final_snapshot.engagement_rate,
                "final_spread_rate": final_snapshot.spread_rate,
            })
            
            if final_snapshot.sentiment_distribution:
                metrics["sentiment_distribution"] = dict(final_snapshot.sentiment_distribution)
        
        if result.tipping_points:
            first_tipping_step = min(tp.step for tp in result.tipping_points)
            metrics["first_tipping_point_step"] = first_tipping_step
        
        return metrics
    
    def stop(self):
        self._should_stop = True
        logger.info(f"Experiment {self._name} stopped")
    
    @timed_execution
    def generate_comparison_report(
        self,
        include_snapshots: bool = True,
        include_tipping_points: bool = True,
    ) -> ComparisonReport:
        completed_runs = [
            r for r in self._runs.values()
            if r.status == ExperimentStatus.COMPLETED and r.result
        ]
        
        if not completed_runs:
            raise ValueError("No completed runs to generate report from")
        
        report = ComparisonReport(
            experiment_name=self._name,
            configs_compared=[r.config_name for r in completed_runs],
        )
        
        metric_comparisons = {}
        for metric_type in ComparisonMetricType:
            metric_data = {}
            for run in completed_runs:
                if run.metrics:
                    metric_key = metric_type.value
                    if metric_key in run.metrics:
                        metric_data[run.config_name] = run.metrics[metric_key]
                    elif metric_key == "average_opinion" and "final_average_opinion" in run.metrics:
                        metric_data[run.config_name] = run.metrics["final_average_opinion"]
                    elif metric_key == "polarization_index" and "final_polarization" in run.metrics:
                        metric_data[run.config_name] = run.metrics["final_polarization"]
                    elif metric_key == "tipping_point_count":
                        metric_data[run.config_name] = run.metrics.get("tipping_point_count", 0)
                    elif metric_key == "execution_time":
                        metric_data[run.config_name] = run.metrics.get("execution_time_seconds", 0)
            
            if metric_data:
                values = list(metric_data.values())
                baseline_value = values[0] if values else 0
                max_value = max(values) if values else 0
                min_value = min(values) if values else 0
                
                metric_comparisons[metric_type.value] = {
                    "values": metric_data,
                    "baseline_value": baseline_value,
                    "max_value": max_value,
                    "min_value": min_value,
                    "range": max_value - min_value if values else 0,
                }
        
        report.metric_comparisons = metric_comparisons
        
        if include_snapshots:
            snapshot_comparison = {}
            max_steps = max(
                len(r.result.snapshots) 
                for r in completed_runs 
                if r.result and r.result.snapshots
            )
            
            for step in range(1, max_steps + 1):
                step_data = {}
                for run in completed_runs:
                    if run.result and run.result.snapshots:
                        idx = step - 1
                        if idx < len(run.result.snapshots):
                            snap = run.result.snapshots[idx]
                            step_data[run.config_name] = {
                                "average_opinion": snap.average_opinion,
                                "polarization": snap.opinion_polarization,
                                "engagement_rate": snap.engagement_rate,
                                "spread_rate": snap.spread_rate,
                            }
                
                if step_data:
                    snapshot_comparison[step] = step_data
            
            report.snapshot_comparison = snapshot_comparison
        
        if include_tipping_points:
            tipping_analysis = {}
            
            all_tipping_points = []
            for run in completed_runs:
                if run.result and run.result.tipping_points:
                    for tp in run.result.tipping_points:
                        all_tipping_points.append({
                            "config": run.config_name,
                            "step": tp.step,
                            "description": tp.description,
                            "confidence": tp.confidence,
                            "opinion_shift": tp.opinion_shift_magnitude,
                        })
            
            tipping_analysis["all_tipping_points"] = all_tipping_points
            
            for run in completed_runs:
                if run.result and run.result.tipping_points:
                    earliest = min(tp.step for tp in run.result.tipping_points)
                    tipping_analysis.setdefault("earliest_tipping_point", {})[run.config_name] = earliest
                    
                    total_confidence = sum(tp.confidence for tp in run.result.tipping_points)
                    tipping_analysis.setdefault("total_confidence", {})[run.config_name] = total_confidence
            
            report.tipping_point_analysis = tipping_analysis
        
        report.recommendations = self._generate_recommendations(completed_runs)
        
        self._reports[report.id] = report
        
        logger.info(
            f"Generated comparison report: {len(completed_runs)} configs compared, "
            f"{len(report.recommendations)} recommendations"
        )
        
        return report
    
    def _generate_recommendations(
        self,
        completed_runs: List[ExperimentRun],
    ) -> List[Dict[str, Any]]:
        recommendations = []
        
        if len(completed_runs) < 2:
            return recommendations
        
        baseline_run = completed_runs[0]
        comparison_runs = completed_runs[1:]
        
        for run in comparison_runs:
            if not baseline_run.metrics or not run.metrics:
                continue
            
            baseline_opinion = baseline_run.metrics.get("final_average_opinion", 0)
            run_opinion = run.metrics.get("final_average_opinion", 0)
            opinion_diff = run_opinion - baseline_opinion
            
            baseline_polarization = baseline_run.metrics.get("final_polarization", 0)
            run_polarization = run.metrics.get("final_polarization", 0)
            polarization_diff = run_polarization - baseline_polarization
            
            baseline_tipping = baseline_run.metrics.get("tipping_point_count", 0)
            run_tipping = run.metrics.get("tipping_point_count", 0)
            
            if abs(opinion_diff) > 0.3:
                direction = "正向" if opinion_diff > 0 else "负向"
                recommendations.append({
                    "type": "opinion_shift",
                    "config": run.config_name,
                    "title": f"观点发生{direction}偏移",
                    "description": (
                        f"与基线相比，'{run.config_name}'配置下平均观点"
                        f"{'增加' if opinion_diff > 0 else '降低'}了{abs(opinion_diff):.2f}点"
                    ),
                    "impact": "high" if abs(opinion_diff) > 0.6 else "medium",
                    "metric": "average_opinion",
                    "baseline_value": baseline_opinion,
                    "comparison_value": run_opinion,
                    "difference": opinion_diff,
                })
            
            if abs(polarization_diff) > 0.1:
                recommendations.append({
                    "type": "polarization_change",
                    "config": run.config_name,
                    "title": f"观点极化{'加剧' if polarization_diff > 0 else '缓解'}",
                    "description": (
                        f"与基线相比，'{run.config_name}'配置下观点极化指数"
                        f"{'上升' if polarization_diff > 0 else '下降'}了{abs(polarization_diff):.2%}"
                    ),
                    "impact": "high" if abs(polarization_diff) > 0.2 else "medium",
                    "metric": "polarization_index",
                    "baseline_value": baseline_polarization,
                    "comparison_value": run_polarization,
                    "difference": polarization_diff,
                })
            
            if run_tipping != baseline_tipping:
                count_diff = run_tipping - baseline_tipping
                recommendations.append({
                    "type": "tipping_point_difference",
                    "config": run.config_name,
                    "title": f"引爆点数量{'增加' if count_diff > 0 else '减少'}",
                    "description": (
                        f"与基线({baseline_tipping}个)相比，'{run.config_name}'配置下"
                        f"{'多' if count_diff > 0 else '少'}检测到{abs(count_diff)}个引爆点"
                    ),
                    "impact": "medium",
                    "metric": "tipping_point_count",
                    "baseline_value": baseline_tipping,
                    "comparison_value": run_tipping,
                    "difference": count_diff,
                })
        
        recommendations.sort(key=lambda x: {
            "high": 3, "medium": 2, "low": 1
        }.get(x.get("impact", "low"), 1), reverse=True)
        
        return recommendations
    
    def get_reports(self) -> List[ComparisonReport]:
        return list(self._reports.values())
    
    def get_latest_report(self) -> Optional[ComparisonReport]:
        if not self._reports:
            return None
        return list(self._reports.values())[-1]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self._name,
            "description": self._description,
            "status": self._status.value,
            "config_count": len(self._configs),
            "run_count": len(self._runs),
            "completed_runs": sum(
                1 for r in self._runs.values()
                if r.status == ExperimentStatus.COMPLETED
            ),
            "configs": [c.to_dict() for c in self._configs.values()],
            "runs": [r.to_dict() for r in self._runs.values()],
        }
    
    def clear(self):
        self._configs.clear()
        self._runs.clear()
        self._reports.clear()
        self._status = ExperimentStatus.PENDING
        self._should_stop = False
        
        logger.info(f"Experiment {self._name} cleared")


class ExperimentManager:
    def __init__(self, max_experiments: int = 20):
        self._max_experiments = max_experiments
        self._experiments: Dict[str, ComparisonExperiment] = {}
        self._active_experiment: Optional[ComparisonExperiment] = None
        
        logger.info(f"ExperimentManager initialized: max_experiments={max_experiments}")
    
    def create_experiment(
        self,
        name: str,
        description: str = "",
        max_runs: int = 10,
    ) -> ComparisonExperiment:
        if len(self._experiments) >= self._max_experiments:
            oldest_key = next(iter(self._experiments.keys()))
            del self._experiments[oldest_key]
            logger.info("Removed oldest experiment to make space")
        
        experiment = ComparisonExperiment(
            name=name,
            description=description,
            max_runs=max_runs,
        )
        
        self._experiments[experiment._name] = experiment
        self._active_experiment = experiment
        
        logger.info(f"Created experiment: {name}")
        
        return experiment
    
    def get_experiment(self, name: str) -> Optional[ComparisonExperiment]:
        return self._experiments.get(name)
    
    def set_active_experiment(self, name: str) -> bool:
        if name in self._experiments:
            self._active_experiment = self._experiments[name]
            return True
        return False
    
    def get_active_experiment(self) -> Optional[ComparisonExperiment]:
        return self._active_experiment
    
    def list_experiments(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": exp._name,
                "description": exp._description,
                "status": exp.status.value,
                "config_count": len(exp._configs),
                "run_count": len(exp._runs),
            }
            for exp in self._experiments.values()
        ]
    
    def delete_experiment(self, name: str) -> bool:
        if name in self._experiments:
            if self._active_experiment and self._active_experiment._name == name:
                self._active_experiment = None
            del self._experiments[name]
            logger.info(f"Deleted experiment: {name}")
            return True
        return False


_experiment_manager_instance: Optional[ExperimentManager] = None
_manager_lock = __import__('threading').Lock()


def get_experiment_manager(
    max_experiments: int = 20,
) -> ExperimentManager:
    global _experiment_manager_instance
    
    with _manager_lock:
        if _experiment_manager_instance is None:
            _experiment_manager_instance = ExperimentManager(max_experiments=max_experiments)
        
        return _experiment_manager_instance


def reset_experiment_manager():
    global _experiment_manager_instance
    
    with _manager_lock:
        _experiment_manager_instance = None
    
    logger.info("ExperimentManager reset")
