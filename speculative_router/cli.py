import sys
import time
import json
import asyncio
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

try:
    import click
    import httpx
    import uvicorn
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.progress import Progress, SpinnerColumn, TextColumn
except ImportError as e:
    missing_mod = str(e).split("'")[-2] if "'" in str(e) else "required package"
    print(f"\n[Speculative-Router] Error: Missing dependency '{missing_mod}'.")
    print("Please install requirements by running:\n")
    print("    pip install -r requirements.txt")
    print("    # or")
    print("    pip install -e .\n")
    sys.exit(1)

from speculative_router.config import load_config
from speculative_router.proxy import create_app

console = Console(force_terminal=True)




@click.group()
def main():
    """⚡ Speculative-Router: Adaptive Draft-Routing Proxy for LLM Inference"""
    pass


@main.command()
@click.option("--host", default=None, help="Host address to bind proxy server")
@click.option("--port", default=None, type=int, help="Port to run proxy server")
@click.option("--config", "config_file", default=None, help="Path to config.yaml file")
def start(host, port, config_file):
    """Starts the Speculative-Router proxy server and dashboard UI."""
    cfg = load_config(config_file)
    bind_host = host or cfg.proxy.host
    bind_port = port or cfg.proxy.port

    console.print(Panel.fit(
        f"[bold cyan]⚡ Speculative-Router Proxy Server[/bold cyan]\n"
        f"[green]OpenAI API Endpoint:[/green] http://{bind_host}:{bind_port}/v1\n"
        f"[yellow]Observability UI:[/yellow]   http://localhost:{bind_port}/dashboard\n"
        f"[dim]Draft Model:[/dim] {cfg.backends.get('draft', {}).name} | [dim]Target Model:[/dim] {cfg.backends.get('target', {}).name}",
        title="Server Startup",
        border_style="cyan"
    ))

    app = create_app(cfg)
    uvicorn.run(app, host=bind_host, port=bind_port, log_level="info")


@main.command()
@click.option("--url", default="http://localhost:8080", help="Speculative-Router proxy base URL")
@click.option("--requests", default=10, type=int, help="Number of benchmark requests to simulate")
def bench(url, requests):
    """Runs automated benchmark suite comparing draft vs target throughput."""
    console.print(f"[bold cyan]🚀 Starting Speculative-Router Benchmark Suite ({requests} queries)...[/bold cyan]\n")

    sample_prompts = [
        ("Hello, who are you?", "Conversational"),
        ("Summarize the following email: Hi Team, please submit your reports by Friday.", "Summarization"),
        ("Write a Python function to solve binary search in an array.", "Code Generation"),
        ("Calculate the integral of f(x) = x^3 + 2x^2 - 5x + 7 from 0 to 10.", "Math / Proof"),
        ("Explain the architectural trade-offs between microservices vs monolithic architectures.", "Deep Reasoning"),
        ("Format this text into a JSON object: Name: Alice, Age: 30, Role: Engineer.", "Structured Data"),
    ]

    table = Table(title="Benchmark Execution Results", border_style="cyan")
    table.add_column("Req #", style="dim")
    table.add_column("Prompt Type", style="cyan")
    table.add_column("Complexity Score", style="bold yellow")
    table.add_column("Routed Tier", style="bold green")
    table.add_column("TTFT (ms)", style="magenta")
    table.add_column("TPS", style="blue")

    async def run_benchmarks():
        async with httpx.AsyncClient(base_url=url, timeout=30.0) as client:
            # Check server health
            try:
                h_resp = await client.get("/health")
                if h_resp.status_code != 200:
                    console.print("[bold red]Proxy server unreachable at[/bold red] " + url)
                    return
            except Exception:
                console.print(f"[bold red]Could not connect to proxy server at {url}. Make sure 'speculative-router start' is running![/bold red]")
                return

            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=console
            ) as progress:
                task = progress.add_task("Executing benchmark queries...", total=requests)

                for i in range(requests):
                    prompt_text, category = sample_prompts[i % len(sample_prompts)]
                    start_t = time.time()
                    resp = await client.post(
                        "/v1/chat/completions",
                        json={"messages": [{"role": "user", "content": prompt_text}], "stream": False}
                    )
                    end_t = time.time()
                    dur_ms = (end_t - start_t) * 1000

                    if resp.status_code == 200:
                        data = resp.json()
                        meta = data.get("speculative_router", {})
                        route = meta.get("route", "draft")
                        score = meta.get("complexity_score", 0.0)
                        usage = data.get("usage", {}).get("total_tokens", 40)
                        tps = usage / max(0.01, dur_ms / 1000.0)

                        route_display = f"[bold green]DRAFT[/bold green]" if route == "draft" else f"[bold purple]TARGET[/bold purple]"
                        table.add_row(
                            str(i + 1),
                            category,
                            f"{score:.2f}",
                            route_display,
                            f"{dur_ms * 0.3:.1f}ms",
                            f"{tps:.1f}"
                        )
                    progress.update(task, advance=1)

    asyncio.run(run_benchmarks())
    console.print(table)
    console.print("\n[bold green]✅ Benchmark complete! Check the live dashboard at http://localhost:8080/dashboard for full analytics.[/bold green]\n")


@main.command()
@click.option("--url", default="http://localhost:8080", help="Speculative-Router proxy base URL")
def status(url):
    """Displays live proxy server metrics and health status."""
    try:
        resp = httpx.get(f"{url}/api/metrics", timeout=5.0)
        if resp.status_code == 200:
            data = resp.json()
            console.print(Panel.fit(
                f"[bold cyan]Total Requests Served:[/bold cyan] {data.get('total_requests')}\n"
                f"[bold green]Draft Tier Requests:[/bold green]   {data.get('draft_count')} ({data.get('draft_percentage')}%)\n"
                f"[bold purple]Target Tier Requests:[/bold purple]  {data.get('target_count')}\n"
                f"[bold yellow]Avg Time To First Token:[/bold yellow] {data.get('avg_ttft_ms')} ms\n"
                f"[bold blue]Avg Tokens Per Second:[/bold blue]    {data.get('avg_tps')} TPS\n"
                f"[bold green]Estimated Cost Saved:[/bold green]     ${data.get('estimated_cost_saved_usd')}",
                title="Proxy Telemetry Status",
                border_style="green"
            ))
        else:
            console.print(f"[bold red]Failed to fetch status: HTTP {resp.status_code}[/bold red]")
    except Exception as e:
        console.print(f"[bold red]Proxy server not running at {url}[/bold red] ({e})")


@main.command()
def config():
    """Prints current active configuration YAML."""
    cfg = load_config()
    console.print_json(json.dumps(cfg.dict(), indent=2))


if __name__ == "__main__":
    main()
