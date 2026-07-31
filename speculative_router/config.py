import os
import yaml
from pathlib import Path
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field


class BackendConfig(BaseModel):
    name: str
    url: str
    model: str
    timeout_seconds: float = 30.0
    tps_capacity: float = 50.0
    cost_per_1k_tokens: float = 0.001


class RoutingConfig(BaseModel):
    strategy: str = "adaptive"
    complexity_threshold: float = 0.55
    max_draft_tokens: int = 128
    fallback_on_error: bool = True


class ProxyConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8080
    dashboard_enabled: bool = True
    mock_simulation_fallback: bool = True


class HeuristicsConfig(BaseModel):
    code_keywords: List[str] = Field(default_factory=list)
    math_keywords: List[str] = Field(default_factory=list)
    reasoning_keywords: List[str] = Field(default_factory=list)
    length_weight: float = 0.35
    intent_weight: float = 0.45
    entropy_weight: float = 0.20


class AppConfig(BaseModel):
    proxy: ProxyConfig = Field(default_factory=ProxyConfig)
    routing: RoutingConfig = Field(default_factory=RoutingConfig)
    backends: Dict[str, BackendConfig] = Field(default_factory=dict)
    heuristics: HeuristicsConfig = Field(default_factory=HeuristicsConfig)


def load_config(config_path: Optional[str] = None) -> AppConfig:
    """Loads YAML configuration file or returns default settings."""
    if config_path is None:
        # Check standard locations
        candidates = [
            Path.cwd() / "config.yaml",
            Path(__file__).parent.parent / "config.yaml",
        ]
        for p in candidates:
            if p.exists():
                config_path = str(p)
                break

    if config_path and Path(config_path).exists():
        with open(config_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
            return AppConfig(**data)
    
    # Return default initialized config
    return AppConfig(
        backends={
            "draft": BackendConfig(name="qwen-draft", url="http://localhost:11434/v1", model="qwen2.5:1.5b"),
            "target": BackendConfig(name="llama-target", url="http://localhost:11434/v1", model="llama3.3:70b")
        }
    )
