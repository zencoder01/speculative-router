import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import time
import asyncio
from rich.console import Console
from rich.table import Table

from speculative_router.config import load_config
from speculative_router.metrics import MetricsCollector
from speculative_router.router import RoutingEngine

console = Console()


async def run_standalone_benchmark():
    console.print("[bold cyan]⚡ Running Speculative-Router Standalone Performance Benchmark...[/bold cyan]\n")
    cfg = load_config()
    metrics = MetricsCollector()
    router = RoutingEngine(cfg, metrics)

    benchmark_dataset = [
        ("Hi! What is the weather like today?", "Simple Greeting"),
        ("Summarize this meeting note into 3 bullet points.", "Summarization"),
        ("Write a Rust function using async/await and channels to process a queue.", "Complex Coding"),
        ("Derive the backpropagation gradient formulas for matrix multiplication in a Transformer layer.", "Deep Math / AI"),
        ("What is 2 + 2?", "Basic Arithmetic"),
        ("Compare the CAP theorem trade-offs between Cassandra, PostgreSQL, and DynamoDB.", "System Architecture"),
    ]

    table = Table(title="Benchmark Execution Results", border_style="cyan")
    table.add_column("#", style="dim")
    table.add_column("Category", style="cyan")
    table.add_column("Score", style="yellow")
    table.add_column("Route", style="bold green")
    table.add_column("Model Backend", style="blue")

    start_all = time.time()

    for i, (prompt, category) in enumerate(benchmark_dataset):
        resp = await router.execute_request(
            messages=[{"role": "user", "content": prompt}],
            stream=False
        )
        meta = resp.get("speculative_router", {})
        route = meta.get("route", "draft")
        score = meta.get("complexity_score", 0.0)
        backend_name = meta.get("backend_name", "")

        table.add_row(
            str(i + 1),
            category,
            f"{score:.2f}",
            route.upper(),
            backend_name
        )

    total_duration = time.time() - start_all
    summary = metrics.get_summary()

    console.print(table)
    console.print("\n[bold cyan]==================================================[/bold cyan]")
    console.print("[bold green]📊 BENCHMARK SUMMARY REPORT[/bold green]")
    console.print("[bold cyan]==================================================[/bold cyan]")
    console.print(f"Total Requests Executed:     [bold]{summary.total_requests}[/bold]")
    console.print(f"Draft Tier Requests:         [bold green]{summary.draft_count} ({summary.draft_percentage}%)[/bold green]")
    console.print(f"Target Tier Requests:        [bold purple]{summary.target_count}[/bold purple]")
    console.print(f"Average Time To First Token: [bold yellow]{summary.avg_ttft_ms:.1f} ms[/bold yellow]")
    console.print(f"Average Tokens / Sec (TPS):  [bold blue]{summary.avg_tps:.1f} TPS[/bold blue]")
    console.print(f"Estimated Cost Saved:        [bold green]${summary.estimated_cost_saved_usd:.4f}[/bold green]")
    console.print(f"Total Duration:              {total_duration:.2f} seconds")
    console.print("[bold cyan]==================================================[/bold cyan]\n")


if __name__ == "__main__":
    asyncio.run(run_standalone_benchmark())
