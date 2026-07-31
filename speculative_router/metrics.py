import time
from collections import deque
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field


class RequestLogEntry(BaseModel):
    id: str
    timestamp: float
    model_routed: str  # "draft" or "target"
    model_name: str
    prompt_snippet: str
    complexity_score: float
    intents: List[str]
    ttft_ms: float
    tps: float
    total_tokens: int
    duration_ms: float
    status: str = "success"


class MetricsSummary(BaseModel):
    total_requests: int = 0
    draft_count: int = 0
    target_count: int = 0
    draft_percentage: float = 0.0
    avg_ttft_ms: float = 0.0
    avg_tps: float = 0.0
    total_tokens_generated: int = 0
    estimated_cost_saved_usd: float = 0.0
    estimated_latency_saved_ms: float = 0.0
    recent_requests: List[RequestLogEntry] = Field(default_factory=list)


class MetricsCollector:
    """In-memory telemetry collector for proxy requests."""

    def __init__(self, max_recent_logs: int = 100):
        self.max_recent_logs = max_recent_logs
        self.recent_logs: deque[RequestLogEntry] = deque(maxlen=max_recent_logs)
        self.total_requests: int = 0
        self.draft_count: int = 0
        self.target_count: int = 0
        self.total_ttft_sum: float = 0.0
        self.total_tps_sum: float = 0.0
        self.total_tokens: int = 0
        self.cost_saved_usd: float = 0.0
        self.latency_saved_ms: float = 0.0

    def record_request(
        self,
        req_id: str,
        model_routed: str,
        model_name: str,
        prompt_snippet: str,
        complexity_score: float,
        intents: List[str],
        ttft_ms: float,
        tps: float,
        total_tokens: int,
        duration_ms: float,
        status: str = "success"
    ) -> RequestLogEntry:
        """Records a completed LLM inference request."""
        entry = RequestLogEntry(
            id=req_id,
            timestamp=time.time(),
            model_routed=model_routed,
            model_name=model_name,
            prompt_snippet=prompt_snippet,
            complexity_score=complexity_score,
            intents=intents,
            ttft_ms=round(ttft_ms, 2),
            tps=round(tps, 2),
            total_tokens=total_tokens,
            duration_ms=round(duration_ms, 2),
            status=status
        )

        self.recent_logs.appendleft(entry)
        self.total_requests += 1

        if model_routed == "draft":
            self.draft_count += 1
            # Estimate savings: Target model is typically ~4x slower & ~20x more expensive
            self.cost_saved_usd += (total_tokens / 1000.0) * 0.0019
            self.latency_saved_ms += duration_ms * 1.5
        else:
            self.target_count += 1

        self.total_ttft_sum += ttft_ms
        self.total_tps_sum += tps
        self.total_tokens += total_tokens

        return entry

    def get_summary(self) -> MetricsSummary:
        """Returns consolidated metrics summary object."""
        avg_ttft = (self.total_ttft_sum / self.total_requests) if self.total_requests > 0 else 0.0
        avg_tps = (self.total_tps_sum / self.total_requests) if self.total_requests > 0 else 0.0
        draft_pct = (self.draft_count / self.total_requests * 100.0) if self.total_requests > 0 else 0.0

        return MetricsSummary(
            total_requests=self.total_requests,
            draft_count=self.draft_count,
            target_count=self.target_count,
            draft_percentage=round(draft_pct, 1),
            avg_ttft_ms=round(avg_ttft, 2),
            avg_tps=round(avg_tps, 2),
            total_tokens_generated=self.total_tokens,
            estimated_cost_saved_usd=round(self.cost_saved_usd, 4),
            estimated_latency_saved_ms=round(self.latency_saved_ms, 2),
            recent_requests=list(self.recent_logs)[:15]
        )
