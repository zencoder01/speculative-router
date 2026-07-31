# Speculative-Router

[![Python Version](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688.svg)](https://fastapi.tiangolo.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![OpenAI Compatible](https://img.shields.io/badge/OpenAI%20API-Compatible-412991.svg)](https://platform.openai.com)

**Speculative-Router** is an open-source, high-performance API proxy and real-time observability suite for local and cloud LLM inference engines (vLLM, Ollama, LM Studio, OpenAI).

It dynamically inspects incoming prompt complexity, intent signals, and syntax features in real time to route requests between fast **Draft Models** (e.g., Qwen-1.5B, Llama-3.2-1B) and heavy **Target Models** (e.g., Llama-3.3-70B, Qwen-2.5-72B, DeepSeek-R1). This maximizes token throughput (TPS) while maintaining high response quality.

---

## Key Features

- **OpenAI API Drop-in Proxy**: Replaces standard `/v1/chat/completions` endpoints seamlessly. Supports streaming (`stream=true`) and non-streaming responses.
- **Adaptive Prompt Complexity Classifier**: Multi-feature scoring engine combining token volume heuristics, keyword intent matching (code/math/reasoning), and character Shannon entropy.
- **Real-Time Observability Web UI**: A clean, data-dense dashboard providing live analytics for Time To First Token (TTFT), Tokens Per Second (TPS), routing split ratios, and estimated cost savings.
- **Interactive Prompt Playground**: Built-in visual prompt testing tool to inspect routing decisions before sending requests to production backends.
- **Developer-First CLI**: Clean command-line utility (`speculative-router start`, `bench`, `status`, `config`).
- **Declarative YAML Configuration**: Easy threshold tuning and model endpoint mapping via `config.yaml`.

---

## Architecture

```mermaid
flowchart TD
    Client[Client App / SDK] -->|POST /v1/chat/completions| Proxy(Speculative-Router Proxy)
    
    subgraph Proxy Engine
        Proxy --> Analyzer{Prompt Complexity Classifier}
        Analyzer -->|Complexity < Threshold| DraftRoute
        Analyzer -->|Complexity >= Threshold| TargetRoute
    end
    
    DraftRoute --> DraftModel[(Draft Model\ne.g., Qwen-1.5B)]
    TargetRoute --> TargetModel[(Target Model\ne.g., Llama-70B)]
```

---

## Quick Start

### 1. Installation

Clone the repository and install dependencies:

```bash
git clone https://github.com/user/speculative-router.git
cd speculative-router
pip install -e .
```

### 2. Launch the Proxy & Observability Dashboard

```bash
speculative-router start --port 8080
```

Access points:
- **OpenAI API Proxy**: `http://localhost:8080/v1`
- **Observability Web Dashboard**: `http://localhost:8080/dashboard`

---

## Usage Example

### Python (OpenAI SDK)

```python
from openai import OpenAI

# Connect to Speculative-Router proxy
client = OpenAI(
    base_url="http://localhost:8080/v1",
    api_key="not-needed"
)

# 1. Simple query -> Routed automatically to Fast Draft Model
response = client.chat.completions.create(
    model="speculative-auto",
    messages=[{"role": "user", "content": "What is the capital of France?"}]
)
print(response.choices[0].message.content)

# 2. Complex query -> Routed automatically to Heavy Target Model
response = client.chat.completions.create(
    model="speculative-auto",
    messages=[{"role": "user", "content": "Write a Python async function to implement quicksort with type hints."}]
)
print(response.choices[0].message.content)
```

### cURL

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "speculative-auto",
    "messages": [{"role": "user", "content": "Explain quantum superposition in simple terms."}]
  }'
```

---

## Configuration (`config.yaml`)

```yaml
proxy:
  host: "0.0.0.0"
  port: 8080
  dashboard_enabled: true

routing:
  strategy: "adaptive"  # Options: adaptive, direct_draft, direct_target
  complexity_threshold: 0.55  # Scores >= 0.55 route to Target Model

backends:
  draft:
    name: "qwen2.5-1.5b-draft"
    url: "http://localhost:11434/v1"  # Ollama / vLLM endpoint
    model: "qwen2.5:1.5b"
  
  target:
    name: "llama3.3-70b-target"
    url: "http://localhost:11434/v1"
    model: "llama3.3:70b"
```

---

## Benchmark & CLI Tools

Run automated benchmarks to evaluate throughput gains:

```bash
speculative-router bench --requests 10
```

Check live telemetry status from terminal:

```bash
speculative-router status
```

Run test suite:

```bash
pytest tests/
```

---

## License

Distributed under the MIT License. See [LICENSE](LICENSE) for details.
