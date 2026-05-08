"""
scripts/validate_phase2.py
==========================
Argus Phase 2 starter gate checks for feature engineering.
Depends on: tests/test_phase2.py and features package modules.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from rich import box
from rich.console import Console
from rich.table import Table

console = Console()
results: list[tuple[str, str, str]] = []


def record(name: str, status: str, detail: str = "") -> None:
    results.append((name, status, detail))
    color = {"PASS": "green", "FAIL": "red", "SKIP": "yellow", "WARN": "yellow"}.get(status, "white")
    icon = {"PASS": "✓", "FAIL": "✗", "SKIP": "–", "WARN": "!"}.get(status, "?")
    console.print(f"  [{color}]{icon} {status:4s}[/{color}]  {name}" + (f" — {detail}" if detail else ""))


def check_feature_modules_importable() -> None:
    console.rule("[bold]1. Feature Module Imports[/bold]")
    try:
        from features import FeatureStoreBuilder, FinBERTSentimentPipeline, TechnicalFeaturePipeline

        _ = (FeatureStoreBuilder, FinBERTSentimentPipeline, TechnicalFeaturePipeline)
        record("features package imports", "PASS")
    except Exception as exc:
        record("features package imports", "FAIL", str(exc))


def check_phase2_tests() -> None:
    console.rule("[bold]2. Phase 2 Unit Tests[/bold]")
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_phase2.py", "-v", "--tb=short", "-q", "--no-header"],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    output_lines = (result.stdout + result.stderr).strip().split("\n")
    summary = next((line for line in reversed(output_lines) if "passed" in line or "failed" in line), "")
    if result.returncode == 0:
        record("pytest tests/test_phase2.py", "PASS", summary)
        return
    record("pytest tests/test_phase2.py", "FAIL", summary)
    for line in output_lines[-12:]:
        if line.strip():
            console.print(f"  [dim]{line}[/dim]")


def print_summary() -> None:
    console.rule("[bold]Phase 2 Gate Summary[/bold]")
    table = Table(box=box.SIMPLE, show_header=True, header_style="bold")
    table.add_column("Check")
    table.add_column("Status", justify="center")
    table.add_column("Detail", style="dim")
    counts = {"PASS": 0, "FAIL": 0, "SKIP": 0, "WARN": 0}
    for name, status, detail in results:
        color = {"PASS": "green", "FAIL": "red", "SKIP": "yellow", "WARN": "yellow"}.get(status, "white")
        table.add_row(name, f"[{color}]{status}[/{color}]", detail[:100])
        counts[status] = counts.get(status, 0) + 1
    console.print(table)
    console.print(
        f"\n  Results: [green]{counts['PASS']} PASS[/green]  "
        f"[red]{counts['FAIL']} FAIL[/red]  "
        f"[yellow]{counts['SKIP']} SKIP[/yellow]  "
        f"[yellow]{counts['WARN']} WARN[/yellow]\n"
    )
    if counts["FAIL"] > 0:
        sys.exit(1)


if __name__ == "__main__":
    console.print("\n[bold cyan]Argus — Phase 2 Starter Validation[/bold cyan]\n")
    check_feature_modules_importable()
    check_phase2_tests()
    print_summary()
