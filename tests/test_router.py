import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from speculative_router.config import load_config

from speculative_router.analyzer import PromptAnalyzer
from speculative_router.metrics import MetricsCollector
from speculative_router.router import RoutingEngine


def test_analyzer_complexity_scoring():
    cfg = load_config()
    analyzer = PromptAnalyzer(cfg.heuristics)

    # Low complexity conversational prompt
    simple_analysis = analyzer.analyze("Hello! How are you doing today?")
    assert simple_analysis.suggested_route == "draft"
    assert simple_analysis.complexity_score < 0.50
    assert "conversational" in simple_analysis.detected_intents

    # High complexity code/math prompt
    complex_text = (
        "Write a Python function `def quicksort(arr):` to sort numbers efficiently. "
        "Also calculate the matrix determinant for a 3x3 matrix and solve the integral equations step by step."
    )
    complex_analysis = analyzer.analyze(complex_text)
    assert complex_analysis.suggested_route == "target"
    assert complex_analysis.complexity_score >= 0.50
    assert "code" in complex_analysis.detected_intents or "math" in complex_analysis.detected_intents


def test_metrics_collector():
    metrics = MetricsCollector()
    metrics.record_request(
        req_id="test-1",
        model_routed="draft",
        model_name="qwen-draft",
        prompt_snippet="Hi",
        complexity_score=0.2,
        intents=["conversational"],
        ttft_ms=120.0,
        tps=80.0,
        total_tokens=40,
        duration_ms=500.0
    )

    summary = metrics.get_summary()
    assert summary.total_requests == 1
    assert summary.draft_count == 1
    assert summary.target_count == 0
    assert summary.draft_percentage == 100.0
    assert summary.avg_ttft_ms == 120.0


@pytest.mark.asyncio
async def test_router_execution():
    cfg = load_config()
    metrics = MetricsCollector()
    router = RoutingEngine(cfg, metrics)

    resp = await router.execute_request(
        messages=[{"role": "user", "content": "Explain quantum computing briefly."}],
        stream=False
    )

    assert "choices" in resp
    assert len(resp["choices"]) > 0
    assert "speculative_router" in resp
    assert metrics.get_summary().total_requests == 1
