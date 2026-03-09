#!/usr/bin/env python3
"""
modelbench — benchmark speed and throughput of your local Ollama models.

Usage:
    python modelbench.py run [--models m1,m2] [--context small,medium,large]
    python modelbench.py list
    python modelbench.py run --save
"""

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import requests
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn
from rich.table import Table
from rich import box

OLLAMA_BASE = "http://localhost:11434"
console = Console()


# ---------------------------------------------------------------------------
# Benchmark prompts — different context sizes
# ---------------------------------------------------------------------------

PROMPTS = {
    "small": {
        "label": "Small (~50 tokens)",
        "system": "",
        "prompt": "Explain what a hash table is in three sentences.",
        "max_tokens": 150,
    },
    "medium": {
        "label": "Medium (~200 tokens)",
        "system": "You are a technical writer creating documentation.",
        "prompt": (
            "Write a guide explaining how to set up a Python virtual environment. "
            "Cover creating the environment, activating it on macOS and Linux, "
            "installing packages, and deactivating it. Be concise but complete."
        ),
        "max_tokens": 500,
    },
    "large": {
        "label": "Large (~500 tokens)",
        "system": "You are an expert software architect writing detailed technical analysis.",
        "prompt": (
            "Compare microservices architecture versus monolithic architecture for "
            "a new SaaS product. Cover the following dimensions in detail: "
            "1) Development velocity and team coordination, "
            "2) Deployment and scaling strategies, "
            "3) Data management and consistency, "
            "4) Operational complexity and monitoring, "
            "5) When to choose each approach. "
            "Provide specific examples and trade-offs for each dimension."
        ),
        "max_tokens": 1200,
    },
}


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class BenchResult:
    model: str
    context: str
    context_label: str
    ttft: float  # time to first token (seconds)
    total_time: float  # total generation time (seconds)
    prompt_tokens: int
    gen_tokens: int
    gen_tok_per_sec: float  # generation tokens/sec
    prompt_tok_per_sec: float  # prompt eval tokens/sec
    total_tok_per_sec: float  # overall tokens/sec


# ---------------------------------------------------------------------------
# Ollama helpers
# ---------------------------------------------------------------------------

def list_models() -> list[str]:
    try:
        r = requests.get(f"{OLLAMA_BASE}/api/tags", timeout=5)
        r.raise_for_status()
        models = r.json().get("models", [])
        local = [m["name"] for m in models if m.get("size", 0) > 1_000_000]
        return local or [m["name"] for m in models]
    except Exception as e:
        console.print(f"[red]Cannot reach Ollama at {OLLAMA_BASE}: {e}[/red]")
        sys.exit(1)


def get_model_info(name: str) -> dict:
    """Get model details from Ollama."""
    try:
        r = requests.post(f"{OLLAMA_BASE}/api/show", json={"name": name}, timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception:
        return {}


def benchmark_model(model: str, prompt_cfg: dict) -> BenchResult | None:
    """Run a single benchmark: stream a response and measure timing."""
    payload = {
        "model": model,
        "prompt": prompt_cfg["prompt"],
        "stream": True,
        "options": {
            "num_predict": prompt_cfg["max_tokens"],
        },
    }
    if prompt_cfg["system"]:
        payload["system"] = prompt_cfg["system"]

    try:
        r = requests.post(
            f"{OLLAMA_BASE}/api/generate",
            json=payload,
            stream=True,
            timeout=300,
        )
        r.raise_for_status()
    except Exception as e:
        console.print(f"  [red]Error calling {model}: {e}[/red]")
        return None

    first_token_time = None
    start_time = time.perf_counter()
    gen_tokens = 0
    prompt_tokens = 0
    prompt_eval_duration = 0
    eval_duration = 0

    for line in r.iter_lines():
        if not line:
            continue
        try:
            chunk = json.loads(line)
        except json.JSONDecodeError:
            continue

        # Only count non-empty response tokens for TTFT
        if chunk.get("response", "").strip() and first_token_time is None:
            first_token_time = time.perf_counter()
        # Fallback: use prompt_eval_duration for TTFT if available in done chunk
        if chunk.get("done") and first_token_time is None:
            # No tokens were generated; TTFT = total time
            first_token_time = time.perf_counter()

        if chunk.get("done"):
            # Extract timing from Ollama's response
            prompt_tokens = chunk.get("prompt_eval_count", 0)
            gen_tokens = chunk.get("eval_count", 0)
            prompt_eval_duration = chunk.get("prompt_eval_duration", 0)  # nanoseconds
            eval_duration = chunk.get("eval_duration", 0)  # nanoseconds
            break

    end_time = time.perf_counter()
    total_time = end_time - start_time
    # Use Ollama's prompt_eval_duration as TTFT (time spent processing prompt before generation)
    if prompt_eval_duration > 0:
        ttft = prompt_eval_duration / 1e9
    elif first_token_time:
        ttft = first_token_time - start_time
    else:
        ttft = total_time

    # Calculate tokens/sec from Ollama's native timing (more accurate)
    gen_tok_per_sec = (gen_tokens / (eval_duration / 1e9)) if eval_duration > 0 else 0
    prompt_tok_per_sec = (prompt_tokens / (prompt_eval_duration / 1e9)) if prompt_eval_duration > 0 else 0
    total_tok_per_sec = ((prompt_tokens + gen_tokens) / total_time) if total_time > 0 else 0

    return BenchResult(
        model=model,
        context=prompt_cfg.get("_key", ""),
        context_label=prompt_cfg["label"],
        ttft=ttft,
        total_time=total_time,
        prompt_tokens=prompt_tokens,
        gen_tokens=gen_tokens,
        gen_tok_per_sec=gen_tok_per_sec,
        prompt_tok_per_sec=prompt_tok_per_sec,
        total_tok_per_sec=total_tok_per_sec,
    )


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

def display_results(results: list[BenchResult], models: list[str]):
    """Display benchmark results as Rich tables."""

    # Group results by context size
    contexts_seen = []
    for r in results:
        if r.context not in contexts_seen:
            contexts_seen.append(r.context)

    for ctx in contexts_seen:
        ctx_results = [r for r in results if r.context == ctx]
        if not ctx_results:
            continue

        label = ctx_results[0].context_label

        table = Table(
            title=f"Benchmark: {label}",
            box=box.ROUNDED,
            show_lines=True,
            title_style="bold cyan",
        )
        table.add_column("Model", style="bold white", min_width=20)
        table.add_column("TTFT", justify="right", style="yellow")
        table.add_column("Gen tok/s", justify="right", style="green")
        table.add_column("Prompt tok/s", justify="right", style="blue")
        table.add_column("Gen tokens", justify="right")
        table.add_column("Total time", justify="right", style="magenta")

        # Sort by gen_tok_per_sec descending
        ctx_results.sort(key=lambda r: r.gen_tok_per_sec, reverse=True)

        for r in ctx_results:
            table.add_row(
                r.model,
                f"{r.ttft:.2f}s",
                f"{r.gen_tok_per_sec:.1f}",
                f"{r.prompt_tok_per_sec:.1f}",
                str(r.gen_tokens),
                f"{r.total_time:.2f}s",
            )

        console.print()
        console.print(table)

    # Summary table: average across all contexts
    if len(contexts_seen) > 1:
        console.print()
        summary = Table(
            title="Overall Summary (averaged)",
            box=box.ROUNDED,
            show_lines=True,
            title_style="bold cyan",
        )
        summary.add_column("Model", style="bold white", min_width=20)
        summary.add_column("Avg Gen tok/s", justify="right", style="green")
        summary.add_column("Avg Prompt tok/s", justify="right", style="blue")
        summary.add_column("Avg TTFT", justify="right", style="yellow")
        summary.add_column("Avg Total", justify="right", style="magenta")

        model_stats = []
        for m in models:
            m_results = [r for r in results if r.model == m]
            if not m_results:
                continue
            avg_gen = sum(r.gen_tok_per_sec for r in m_results) / len(m_results)
            avg_prompt = sum(r.prompt_tok_per_sec for r in m_results) / len(m_results)
            avg_ttft = sum(r.ttft for r in m_results) / len(m_results)
            avg_total = sum(r.total_time for r in m_results) / len(m_results)
            model_stats.append((m, avg_gen, avg_prompt, avg_ttft, avg_total))

        model_stats.sort(key=lambda x: x[1], reverse=True)

        for m, avg_gen, avg_prompt, avg_ttft, avg_total in model_stats:
            summary.add_row(
                m,
                f"{avg_gen:.1f}",
                f"{avg_prompt:.1f}",
                f"{avg_ttft:.2f}s",
                f"{avg_total:.2f}s",
            )

        console.print(summary)


def save_report(results: list[BenchResult], models: list[str]) -> Path:
    """Save benchmark results as a markdown report."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = Path(f"modelbench_{ts}.md")

    lines = [
        f"# modelbench report — {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        f"**Models**: {', '.join(models)}",
        "",
    ]

    # Group by context
    contexts_seen = []
    for r in results:
        if r.context not in contexts_seen:
            contexts_seen.append(r.context)

    for ctx in contexts_seen:
        ctx_results = sorted(
            [r for r in results if r.context == ctx],
            key=lambda r: r.gen_tok_per_sec,
            reverse=True,
        )
        if not ctx_results:
            continue

        label = ctx_results[0].context_label
        lines.append(f"## {label}")
        lines.append("")
        lines.append("| Model | TTFT | Gen tok/s | Prompt tok/s | Gen tokens | Total time |")
        lines.append("|-------|------|-----------|-------------|------------|------------|")

        for r in ctx_results:
            lines.append(
                f"| {r.model} | {r.ttft:.2f}s | {r.gen_tok_per_sec:.1f} | "
                f"{r.prompt_tok_per_sec:.1f} | {r.gen_tokens} | {r.total_time:.2f}s |"
            )
        lines.append("")

    # Summary
    if len(contexts_seen) > 1:
        lines.append("## Overall Summary (averaged)")
        lines.append("")
        lines.append("| Model | Avg Gen tok/s | Avg Prompt tok/s | Avg TTFT | Avg Total |")
        lines.append("|-------|--------------|-----------------|----------|-----------|")

        model_stats = []
        for m in models:
            m_results = [r for r in results if r.model == m]
            if not m_results:
                continue
            avg_gen = sum(r.gen_tok_per_sec for r in m_results) / len(m_results)
            avg_prompt = sum(r.prompt_tok_per_sec for r in m_results) / len(m_results)
            avg_ttft = sum(r.ttft for r in m_results) / len(m_results)
            avg_total = sum(r.total_time for r in m_results) / len(m_results)
            model_stats.append((m, avg_gen, avg_prompt, avg_ttft, avg_total))

        model_stats.sort(key=lambda x: x[1], reverse=True)

        for m, avg_gen, avg_prompt, avg_ttft, avg_total in model_stats:
            lines.append(
                f"| {m} | {avg_gen:.1f} | {avg_prompt:.1f} | "
                f"{avg_ttft:.2f}s | {avg_total:.2f}s |"
            )
        lines.append("")

    lines.append("---")
    lines.append("*Generated by [modelbench](https://github.com/braisrevalderia/modelbench)*")

    path.write_text("\n".join(lines))
    return path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def cmd_list(_args):
    """List available Ollama models."""
    models = list_models()
    table = Table(title="Available Ollama Models", box=box.ROUNDED)
    table.add_column("#", justify="right", style="dim")
    table.add_column("Model", style="bold")

    for i, m in enumerate(models, 1):
        table.add_row(str(i), m)

    console.print(table)


def cmd_run(args):
    """Run benchmarks."""
    # Resolve models
    if args.models:
        models = [m.strip() for m in args.models.split(",")]
    else:
        models = list_models()
        if not models:
            console.print("[red]No models found. Pull a model first: ollama pull <model>[/red]")
            return

    # Resolve context sizes
    if args.context:
        contexts = [c.strip() for c in args.context.split(",")]
    else:
        contexts = list(PROMPTS.keys())

    # Validate contexts
    for c in contexts:
        if c not in PROMPTS:
            console.print(f"[red]Unknown context size: {c}. Choose from: {', '.join(PROMPTS.keys())}[/red]")
            return

    total_runs = len(models) * len(contexts)

    console.print(
        Panel(
            f"[bold]modelbench[/bold] — Ollama speed profiler\n\n"
            f"Models: [cyan]{', '.join(models)}[/cyan]\n"
            f"Contexts: [cyan]{', '.join(contexts)}[/cyan]\n"
            f"Total benchmarks: [yellow]{total_runs}[/yellow]",
            border_style="blue",
        )
    )

    results: list[BenchResult] = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Benchmarking...", total=total_runs)

        for model in models:
            for ctx_key in contexts:
                prompt_cfg = {**PROMPTS[ctx_key], "_key": ctx_key}
                progress.update(
                    task,
                    description=f"[cyan]{model}[/cyan] @ {prompt_cfg['label']}",
                )

                result = benchmark_model(model, prompt_cfg)
                if result:
                    results.append(result)

                progress.advance(task)

    if not results:
        console.print("[red]No results collected. Check that Ollama is running and models are available.[/red]")
        return

    display_results(results, models)

    if args.save:
        report_path = save_report(results, models)
        console.print(f"\n[green]Report saved to {report_path}[/green]")


def main():
    parser = argparse.ArgumentParser(
        prog="modelbench",
        description="Benchmark speed and throughput of your local Ollama models.",
    )
    sub = parser.add_subparsers(dest="command")

    # list
    sub.add_parser("list", help="List available Ollama models")

    # run
    run_p = sub.add_parser("run", help="Run benchmarks")
    run_p.add_argument("--models", "-m", help="Comma-separated model names (default: all local)")
    run_p.add_argument("--context", "-c", help="Comma-separated context sizes: small,medium,large (default: all)")
    run_p.add_argument("--save", "-s", action="store_true", help="Save markdown report")

    args = parser.parse_args()

    if args.command == "list":
        cmd_list(args)
    elif args.command == "run":
        cmd_run(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
