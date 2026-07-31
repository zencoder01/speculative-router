import os
from pathlib import Path
from typing import Dict, Any, Optional, List
from fastapi import FastAPI, Request, HTTPException, Depends
from fastapi.responses import StreamingResponse, JSONResponse, HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from speculative_router.config import AppConfig, load_config
from speculative_router.metrics import MetricsCollector
from speculative_router.router import RoutingEngine


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: Optional[str] = "speculative-auto"
    messages: List[Dict[str, Any]]
    temperature: Optional[float] = 0.7
    max_tokens: Optional[int] = None
    stream: Optional[bool] = False


class AnalyzeRequest(BaseModel):
    prompt: str
    threshold: Optional[float] = None


def create_app(config: Optional[AppConfig] = None) -> FastAPI:
    """FastAPI Proxy Application Factory."""
    if config is None:
        config = load_config()

    metrics = MetricsCollector()
    router_engine = RoutingEngine(config, metrics)

    app = FastAPI(
        title="Speculative-Router Proxy API",
        description="Adaptive Draft-Routing LLM Inference Proxy & Telemetry Engine",
        version="0.1.0"
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    dashboard_dir = Path(__file__).parent / "dashboard"
    if dashboard_dir.exists():
        app.mount("/static", StaticFiles(directory=str(dashboard_dir)), name="static")

    @app.get("/health")
    async def health_check():
        return {
            "status": "healthy",
            "version": "0.1.0",
            "draft_model": config.backends.get("draft", {}).name if config.backends.get("draft") else "none",
            "target_model": config.backends.get("target", {}).name if config.backends.get("target") else "none"
        }

    @app.get("/v1/models")
    async def list_models():
        return {
            "object": "list",
            "data": [
                {
                    "id": "speculative-auto",
                    "object": "model",
                    "owned_by": "speculative-router",
                    "description": "Adaptive auto-router between draft and target models"
                },
                {
                    "id": config.backends.get("draft", {}).model if config.backends.get("draft") else "draft-model",
                    "object": "model",
                    "owned_by": "draft-tier"
                },
                {
                    "id": config.backends.get("target", {}).model if config.backends.get("target") else "target-model",
                    "object": "model",
                    "owned_by": "target-tier"
                }
            ]
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest):
        """OpenAI-compatible chat completions proxy endpoint."""
        if not req.messages:
            raise HTTPException(status_code=400, detail="Messages array cannot be empty")

        if req.stream:
            return StreamingResponse(
                router_engine.stream_request(req.messages, requested_model=req.model or ""),
                media_type="text/event-stream"
            )
        else:
            result = await router_engine.execute_request(req.messages, stream=False, requested_model=req.model or "")
            return JSONResponse(content=result)

    @app.post("/api/analyze")
    async def analyze_prompt(req: AnalyzeRequest):
        """Utility endpoint for prompt complexity inspection."""
        threshold = req.threshold if req.threshold is not None else config.routing.complexity_threshold
        analysis = router_engine.analyzer.analyze(req.prompt, threshold=threshold)
        return analysis.dict()

    @app.get("/api/metrics")
    async def get_metrics():
        """REST API returning telemetry metrics summary for dashboard."""
        return metrics.get_summary().dict()

    @app.get("/dashboard", response_class=HTMLResponse)
    async def serve_dashboard():
        """Serves the real-time observability web dashboard."""
        html_file = dashboard_dir / "index.html"
        if html_file.exists():
            with open(html_file, "r", encoding="utf-8") as f:
                return f.read()
        return "<h1>Dashboard UI file not found</h1>"

    @app.get("/", response_class=HTMLResponse)
    async def root_redirect():
        draft_name = config.backends.get("draft").name if config.backends.get("draft") else "—"
        target_name = config.backends.get("target").name if config.backends.get("target") else "—"
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>speculative-router</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400&display=swap" rel="stylesheet">
  <style>
    *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: 'Inter', -apple-system, system-ui, sans-serif;
      background: #111113;
      color: #ececef;
      min-height: 100vh;
      display: flex;
      align-items: center;
      justify-content: center;
      -webkit-font-smoothing: antialiased;
    }}
    .container {{
      max-width: 480px;
      width: 100%;
      padding: 0 24px;
    }}
    .wordmark {{
      font-size: 14px;
      font-weight: 600;
      color: #ececef;
      letter-spacing: -0.01em;
      margin-bottom: 32px;
    }}
    .status {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: 12px;
      color: #a0a0ab;
      margin-bottom: 24px;
    }}
    .status .dot {{
      width: 6px;
      height: 6px;
      border-radius: 50%;
      background: #45a557;
    }}
    .info {{
      font-size: 13px;
      line-height: 1.7;
      color: #a0a0ab;
    }}
    .info code {{
      font-family: 'JetBrains Mono', monospace;
      font-size: 12px;
      background: #19191b;
      border: 1px solid #2e2e32;
      padding: 1px 6px;
      border-radius: 4px;
      color: #ececef;
    }}
    .links {{
      margin-top: 28px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }}
    .links a {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: 13px;
      font-weight: 500;
      color: #6e56cf;
      text-decoration: none;
      transition: color 120ms;
    }}
    .links a:hover {{
      color: #7c66dc;
    }}
    .links a .arrow {{
      font-size: 11px;
      opacity: 0.6;
    }}
    .meta {{
      margin-top: 32px;
      padding-top: 20px;
      border-top: 1px solid #2e2e32;
      font-size: 11px;
      color: #63636e;
      line-height: 1.8;
    }}
    .meta span {{
      font-family: 'JetBrains Mono', monospace;
      color: #a0a0ab;
    }}
  </style>
</head>
<body>
  <div class="container">
    <div class="wordmark">speculative-router</div>
    <div class="status"><span class="dot"></span> Proxy server running</div>
    <div class="info">
      OpenAI-compatible endpoint at <code>/v1/chat/completions</code><br>
      Streaming and standard requests supported.
    </div>
    <div class="links">
      <a href="/dashboard">Open telemetry dashboard <span class="arrow">&rarr;</span></a>
      <a href="/v1/models">View available models <span class="arrow">&rarr;</span></a>
      <a href="/health">Health check <span class="arrow">&rarr;</span></a>
    </div>
    <div class="meta">
      Draft &mdash; <span>{draft_name}</span><br>
      Target &mdash; <span>{target_name}</span>
    </div>
  </div>
</body>
</html>"""

    return app
