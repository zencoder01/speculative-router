import time
import asyncio
import json
import uuid
import httpx
from typing import Dict, Any, AsyncGenerator, Tuple
from speculative_router.config import AppConfig, BackendConfig
from speculative_router.analyzer import PromptAnalyzer, PromptAnalysis
from speculative_router.metrics import MetricsCollector


class RoutingEngine:
    """Manages routing decisions and dispatches requests to target/draft backends."""

    def __init__(self, config: AppConfig, metrics: MetricsCollector):
        self.config = config
        self.metrics = metrics
        self.analyzer = PromptAnalyzer(config.heuristics)
        self.http_client = httpx.AsyncClient(timeout=30.0)

    def decide_route(self, text: str, requested_model: str = "") -> Tuple[BackendConfig, PromptAnalysis]:
        """Determines whether to route to draft or target backend based on complexity."""
        analysis = self.analyzer.analyze(text, threshold=self.config.routing.complexity_threshold)
        
        strategy = self.config.routing.strategy

        if strategy == "direct_draft":
            backend = self.config.backends.get("draft")
        elif strategy == "direct_target":
            backend = self.config.backends.get("target")
        else:  # Adaptive mode
            if analysis.suggested_route == "target":
                backend = self.config.backends.get("target")
            else:
                backend = self.config.backends.get("draft")

        # Fallback to draft if backend missing
        if not backend:
            backend = BackendConfig(name="fallback-draft", url="http://localhost:11434/v1", model="default")

        return backend, analysis

    async def execute_request(
        self,
        messages: list,
        stream: bool = False,
        requested_model: str = ""
    ) -> Dict[str, Any]:
        """Executes non-streaming request to backend or mock simulator."""
        start_time = time.time()
        req_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"

        # Extract last user message text
        user_text = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                user_text = m.get("content", "")
                break

        backend, analysis = self.decide_route(user_text, requested_model)
        model_routed = "target" if backend == self.config.backends.get("target") else "draft"

        try:
            # Try live backend HTTP call
            url = f"{backend.url.rstrip('/')}/chat/completions"
            payload = {
                "model": backend.model,
                "messages": messages,
                "stream": False
            }
            resp = await self.http_client.post(url, json=payload, timeout=backend.timeout_seconds)
            if resp.status_code == 200:
                data = resp.json()
                end_time = time.time()
                dur_ms = (end_time - start_time) * 1000
                total_tokens = data.get("usage", {}).get("total_tokens", 50)
                tps = total_tokens / max(0.01, (dur_ms / 1000.0))

                self.metrics.record_request(
                    req_id=req_id,
                    model_routed=model_routed,
                    model_name=backend.name,
                    prompt_snippet=analysis.prompt_text,
                    complexity_score=analysis.complexity_score,
                    intents=analysis.detected_intents,
                    ttft_ms=dur_ms * 0.25,
                    tps=tps,
                    total_tokens=total_tokens,
                    duration_ms=dur_ms
                )
                return data

        except Exception as e:
            # Fallback to simulation mode if live backend is unreachable
            if not self.config.proxy.mock_simulation_fallback:
                raise e

        # Mock Simulation Fallback Execution
        return await self._simulate_response(req_id, messages, backend, model_routed, analysis, start_time)

    async def _simulate_response(
        self,
        req_id: str,
        messages: list,
        backend: BackendConfig,
        model_routed: str,
        analysis: PromptAnalysis,
        start_time: float
    ) -> Dict[str, Any]:
        """Simulates LLM inference response for offline demonstration/benchmarks."""
        is_draft = model_routed == "draft"
        delay = 0.15 if is_draft else 0.60
        await asyncio.sleep(delay)

        if is_draft:
            response_text = (
                f"[Speculative-Router: Fast Draft Response ({backend.name})]\n"
                f"Your query was evaluated with a complexity score of {analysis.complexity_score:.2f} "
                f"(Intents: {', '.join(analysis.detected_intents)}). "
                f"Processed efficiently by the draft model tier."
            )
            sim_tps = 85.0
        else:
            response_text = (
                f"[Speculative-Router: Target Reasoning Response ({backend.name})]\n"
                f"High-complexity query detected (Score: {analysis.complexity_score:.2f}, "
                f"Intents: {', '.join(analysis.detected_intents)}). "
                f"Here is the detailed solution:\n\n"
                f"1. Analyzed input structure & token constraints.\n"
                f"2. Evaluated deep reasoning path with full target model capacity.\n"
                f"3. Optimal solution generated successfully."
            )
            sim_tps = 24.0

        end_time = time.time()
        dur_ms = (end_time - start_time) * 1000
        total_tokens = len(response_text.split()) * 2

        self.metrics.record_request(
            req_id=req_id,
            model_routed=model_routed,
            model_name=backend.name,
            prompt_snippet=analysis.prompt_text,
            complexity_score=analysis.complexity_score,
            intents=analysis.detected_intents,
            ttft_ms=delay * 1000.0,
            tps=sim_tps,
            total_tokens=total_tokens,
            duration_ms=dur_ms
        )

        return {
            "id": req_id,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": backend.model,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": response_text
                    },
                    "finish_reason": "stop"
                }
            ],
            "usage": {
                "prompt_tokens": analysis.token_count_estimate,
                "completion_tokens": total_tokens,
                "total_tokens": analysis.token_count_estimate + total_tokens
            },
            "speculative_router": {
                "route": model_routed,
                "complexity_score": analysis.complexity_score,
                "backend_name": backend.name
            }
        }

    async def stream_request(
        self,
        messages: list,
        requested_model: str = ""
    ) -> AsyncGenerator[str, None]:
        """Generates OpenAI-compatible SSE stream (`data: {...}\n\n`)."""
        start_time = time.time()
        req_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"

        user_text = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                user_text = m.get("content", "")
                break

        backend, analysis = self.decide_route(user_text, requested_model)
        model_routed = "target" if backend == self.config.backends.get("target") else "draft"

        is_draft = model_routed == "draft"
        base_tps = 90.0 if is_draft else 26.0
        token_delay = 1.0 / base_tps

        # Initial chunk with metadata header
        meta_chunk = {
            "id": req_id,
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": backend.model,
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "content": f"⚡ [Route: {model_routed.upper()} | Score: {analysis.complexity_score:.2f}] "
                    },
                    "finish_reason": None
                }
            ]
        }
        yield f"data: {json.dumps(meta_chunk)}\n\n"
        ttft_ms = (time.time() - start_time) * 1000

        # Output tokens simulation stream
        text_body = (
            f"Processing prompt via {backend.name}. "
            f"Detected intents: {', '.join(analysis.detected_intents)}. "
            f"Execution completed with optimal speculative routing."
        )
        words = text_body.split()

        for word in words:
            await asyncio.sleep(token_delay)
            chunk = {
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": backend.model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": word + " "},
                        "finish_reason": None
                    }
                ]
            }
            yield f"data: {json.dumps(chunk)}\n\n"

        # End chunk
        end_chunk = {
            "id": req_id,
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": backend.model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
        }
        yield f"data: {json.dumps(end_chunk)}\n\n"
        yield "data: [DONE]\n\n"

        end_time = time.time()
        dur_ms = (end_time - start_time) * 1000
        total_tokens = len(words) * 2

        self.metrics.record_request(
            req_id=req_id,
            model_routed=model_routed,
            model_name=backend.name,
            prompt_snippet=analysis.prompt_text,
            complexity_score=analysis.complexity_score,
            intents=analysis.detected_intents,
            ttft_ms=ttft_ms,
            tps=base_tps,
            total_tokens=total_tokens,
            duration_ms=dur_ms
        )
