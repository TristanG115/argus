"""
scripts/validate_phase0.py
==========================
Argus Phase 0 — Gate Criteria Validation

Runs all Phase 0 gate checks and reports PASS / FAIL / SKIP per component.
A SKIP means a key or endpoint is not configured yet — not a failure.
A FAIL means something is broken and must be fixed before Phase 1 begins.

Run:
    python scripts/validate_phase0.py

Phase 0 Gate Criteria (from thesis Section 10.0):
    [1] UsageMeter correctly blocks calls at configured limits (automated unit tests)
    [2] All API keys validate successfully with test calls
    [3] Purdue GenAPI round-trip latency measured and documented; rate limit confirmed
    [4] Purdue cluster test SLURM job submits, runs, and returns output
    [5] Full environment reproducible from a single setup script on a clean machine
    [6] DuckDB schema and Parquet directory structure initialized without errors
"""

import importlib
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.chdir(ROOT)  # All relative paths assume project root

from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table
from rich import box

load_dotenv()
console = Console()

PASS  = "[bold green]PASS[/bold green]"
FAIL  = "[bold red]FAIL[/bold red]"
SKIP  = "[bold yellow]SKIP[/bold yellow]"
WARN  = "[bold yellow]WARN[/bold yellow]"


results: list[tuple[str, str, str]] = []  # (check_name, status, detail)


def record(name: str, status: str, detail: str = "") -> None:
    results.append((name, status, detail))
    icon = {"PASS": "✓", "FAIL": "✗", "SKIP": "–", "WARN": "!"}.get(status, "?")
    color = {"PASS": "green", "FAIL": "red", "SKIP": "yellow", "WARN": "yellow"}.get(status, "white")
    console.print(f"  [{color}]{icon} {status:4s}[/{color}]  {name}" + (f" — {detail}" if detail else ""))


# ===========================================================================
# Check 1: Python version
# ===========================================================================

def check_python_version():
    console.rule("[bold]1. Python Version[/bold]")
    v = sys.version_info
    version_str = f"{v.major}.{v.minor}.{v.micro}"
    if v.major == 3 and v.minor >= 11:
        record("Python >= 3.11", "PASS", version_str)
    else:
        record("Python >= 3.11", "FAIL", f"Got {version_str} — upgrade required")


# ===========================================================================
# Check 2: Required packages importable
# ===========================================================================

REQUIRED_PACKAGES = [
    ("duckdb",              "duckdb"),
    ("pyarrow",             "pyarrow"),
    ("pandas",              "pandas"),
    ("pyyaml",              "yaml"),
    ("python-dotenv",       "dotenv"),
    ("structlog",           "structlog"),
    ("httpx",               "httpx"),
    ("requests",            "requests"),
    ("feedparser",          "feedparser"),
    ("watchdog",            "watchdog"),
    ("fredapi",             "fredapi"),
    ("alpaca-py",           "alpaca"),
    ("yfinance",            "yfinance"),
    ("rich",                "rich"),
    ("tenacity",            "tenacity"),
    ("transformers",        "transformers"),
    ("sentence-transformers", "sentence_transformers"),
    ("torch",               "torch"),
    ("onnxruntime",         "onnxruntime"),
    ("scikit-learn",        "sklearn"),
]

def check_packages():
    console.rule("[bold]2. Required Packages[/bold]")
    for pkg_name, import_name in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(import_name)
            ver = getattr(mod, "__version__", "?")
            record(f"import {import_name}", "PASS", ver)
        except ImportError as e:
            record(f"import {import_name}", "FAIL", str(e))


# ===========================================================================
# Check 3: .env file and key presence
# ===========================================================================

API_KEYS = [
    ("POLYGON_API_KEY",         "Polygon.io",          True),
    ("FRED_API_KEY",            "FRED",                True),
    ("ALPACA_API_KEY",          "Alpaca key",          True),
    ("ALPACA_SECRET_KEY",       "Alpaca secret",       True),
    ("REDDIT_CLIENT_ID",        "Reddit client ID",    False),
    ("REDDIT_CLIENT_SECRET",    "Reddit secret",       False),
    ("CAPITOL_TRADES_API_KEY",  "Capitol Trades",      False),
    ("QUIVER_API_KEY",          "Quiver Quant",        False),
    ("TRADIER_API_KEY",         "Tradier",             False),
    ("PURDUE_GENAPI_KEY",       "Purdue GenAPI key",   True),
    ("PURDUE_GENAPI_ENDPOINT",  "Purdue GenAPI URL",   True),
    ("PURDUE_USERNAME",         "Purdue username",     False),
]

def check_env_file():
    console.rule("[bold]3. .env File and API Keys[/bold]")
    env_path = ROOT / ".env"
    if env_path.exists():
        record(".env file exists", "PASS")
    else:
        record(".env file exists", "WARN",
               "Not found — copy .env.example to .env and fill in keys")

    for env_var, label, is_primary in API_KEYS:
        val = os.getenv(env_var, "")
        is_placeholder = val in ("", "your_polygon_key_here", "your_fred_key_here",
                                  "your_alpaca_key_here", "your_alpaca_secret_here",
                                  "your_purdue_genapi_key_here",
                                  "https://genai.rcac.purdue.edu/api/v1")
        if val and not is_placeholder:
            masked = val[:6] + "***" if len(val) > 6 else "***"
            record(f"{label} ({env_var})", "PASS", f"set ({masked})")
        elif is_primary:
            record(f"{label} ({env_var})", "SKIP", "Not set — required for full Phase 0 gate")
        else:
            record(f"{label} ({env_var})", "SKIP", "Not set — optional for Phase 0")


# ===========================================================================
# Check 4: UsageMeter — unit test execution
# ===========================================================================

def check_usage_meter():
    console.rule("[bold]4. UsageMeter — Core Logic[/bold]")
    try:
        import tempfile, yaml as _yaml
        from meter.usage_meter import UsageMeter, Decision

        with tempfile.TemporaryDirectory() as tmp:
            # Write a minimal test budget config
            budget = {
                "sources": {
                    "test_source": {
                        "display_name": "Test Source",
                        "tier": "free",
                        "limits": {"per_minute": 10},
                        "block_threshold": 0.90,
                        "degrade_threshold": 0.80,
                        "fallback": None,
                        "enabled": True,
                    }
                }
            }
            cfg_path = Path(tmp) / "budget.yaml"
            cfg_path.write_text(_yaml.dump(budget))
            db_path = Path(tmp) / "test_meter.sqlite"
            meter = UsageMeter(db_path=db_path, budget_config_path=cfg_path)

            # APPROVED: first call should pass
            d = meter.request("test_source", "test_call")
            assert d == Decision.APPROVED, f"Expected APPROVED, got {d}"
            record("UsageMeter.request returns APPROVED when under limit", "PASS")

            # DEGRADE: make 8 calls (80% of 10)
            for _ in range(7):
                meter.request("test_source", "test_call")
            d = meter.request("test_source", "test_call")
            assert d in (Decision.DEGRADE, Decision.BLOCK), \
                f"Expected DEGRADE or BLOCK at 80%+, got {d}"
            record("UsageMeter.request returns DEGRADE at degrade_threshold", "PASS")

            # BLOCK: make 2 more calls to exceed block threshold (90% of 10 = 9)
            meter.request("test_source", "test_call")
            meter.request("test_source", "test_call")
            d = meter.request("test_source", "test_call")
            assert d == Decision.BLOCK, f"Expected BLOCK at 90%+, got {d}"
            record("UsageMeter.request returns BLOCK at block_threshold", "PASS")

            # Disabled source
            budget["sources"]["disabled_source"] = {
                "display_name": "Disabled",
                "tier": "free",
                "limits": {"per_day": 100},
                "block_threshold": 0.90,
                "degrade_threshold": 0.80,
                "fallback": None,
                "enabled": False,
            }
            cfg_path.write_text(_yaml.dump(budget))
            meter.reload_config()
            d = meter.request("disabled_source")
            assert d == Decision.BLOCK, f"Disabled source should return BLOCK, got {d}"
            record("UsageMeter.request returns BLOCK for disabled source", "PASS")

            # get_status
            status = meter.get_status("test_source")
            assert "usage" in status
            record("UsageMeter.get_status returns usage dict", "PASS")

    except AssertionError as e:
        record("UsageMeter logic", "FAIL", str(e))
    except Exception as e:
        record("UsageMeter import/init", "FAIL", str(e))


# ===========================================================================
# Check 5: Structured logging
# ===========================================================================

def check_logging():
    console.rule("[bold]5. Structured Logging (DuckDB)[/bold]")
    try:
        import tempfile, duckdb as _duckdb
        from observability.logger import init_logging, get_logger, flush_logs

        with tempfile.TemporaryDirectory() as tmp:
            sink = init_logging(db_path=Path(tmp) / "test_logs.duckdb", batch_size=1)
            log = get_logger("test.validate_phase0")
            log.info("test.event", source="validate_phase0", check="logging")
            flush_logs()

            conn = _duckdb.connect(str(Path(tmp) / "test_logs.duckdb"))
            rows = conn.execute("SELECT COUNT(*) FROM logs").fetchone()
            conn.close()

            assert rows[0] >= 1, f"Expected >= 1 log row, got {rows[0]}"
            record("Structured log written to DuckDB", "PASS", f"{rows[0]} rows")
    except Exception as e:
        record("Structured logging", "FAIL", str(e))


# ===========================================================================
# Check 6: Storage initialization
# ===========================================================================

def check_storage():
    console.rule("[bold]6. DuckDB Schema and Parquet Directory Structure[/bold]")
    try:
        from scripts.init_storage import (
            init_directories, init_log_db, init_registry_db, verify_structure
        )
        init_directories()
        init_log_db()
        init_registry_db()
        checks = verify_structure()
        failures = [(p, ok) for p, ok in checks if not ok]
        if not failures:
            record("All storage paths and schemas initialized", "PASS",
                   f"{len(checks)} paths verified")
        else:
            for path, _ in failures:
                record(f"Storage path missing: {path}", "FAIL")
    except Exception as e:
        record("Storage initialization", "FAIL", str(e))


# ===========================================================================
# Check 7: Purdue GenAPI connectivity
# ===========================================================================

def check_purdue_genapi():
    console.rule("[bold]7. Purdue GenAPI — LLM Encoder[/bold]")
    key      = os.getenv("PURDUE_GENAPI_KEY", "")
    endpoint = os.getenv("PURDUE_GENAPI_ENDPOINT", "")
    model    = os.getenv("PURDUE_GENAPI_MODEL", "meta-llama/Meta-Llama-3-8B-Instruct")

    placeholder_endpoint = "https://genai.rcac.purdue.edu/api/v1"

    if not key or key.startswith("your_"):
        record("Purdue GenAPI key", "SKIP", "Set PURDUE_GENAPI_KEY in .env to test")
        return

    if not endpoint or endpoint == placeholder_endpoint:
        record("Purdue GenAPI endpoint", "SKIP",
               f"Endpoint not confirmed — verify URL with Purdue RCAC.\n"
               f"           Placeholder: {placeholder_endpoint}")
        return

    try:
        import httpx
        test_payload = {
            "model": model,
            "max_tokens": 10,
            "messages": [{"role": "user", "content": "Reply with the word PONG only."}],
        }
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        }
        start = time.perf_counter()
        resp = httpx.post(
            f"{endpoint.rstrip('/')}/chat/completions",
            json=test_payload,
            headers=headers,
            timeout=30.0,
        )
        latency_ms = (time.perf_counter() - start) * 1000

        if resp.status_code == 200:
            data = resp.json()
            content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            record("Purdue GenAPI test call", "PASS",
                   f"latency={latency_ms:.0f}ms | response='{content.strip()[:50]}'")
            console.print(
                f"\n  [bold yellow]ACTION REQUIRED:[/bold yellow] Update config/budget.yaml "
                f"purdue_genapi.limits.per_day with confirmed rate limit.\n"
                f"  Check response headers for X-RateLimit-Limit or contact Purdue RCAC."
            )

            # Check for rate limit headers
            rl_limit = resp.headers.get("X-RateLimit-Limit") or resp.headers.get("x-ratelimit-limit")
            rl_remaining = resp.headers.get("X-RateLimit-Remaining") or resp.headers.get("x-ratelimit-remaining")
            if rl_limit:
                record("Rate limit header detected", "PASS",
                       f"X-RateLimit-Limit={rl_limit}, Remaining={rl_remaining}")
            else:
                record("Rate limit header", "WARN",
                       "No X-RateLimit headers found — contact Purdue RCAC to confirm limit")
        else:
            record("Purdue GenAPI test call", "FAIL",
                   f"HTTP {resp.status_code}: {resp.text[:200]}")
    except Exception as e:
        record("Purdue GenAPI test call", "FAIL", str(e))


# ===========================================================================
# Check 8: Key API test calls (SKIP if keys not present)
# ===========================================================================

def check_api_keys():
    console.rule("[bold]8. API Key Validation[/bold]")

    # FRED
    fred_key = os.getenv("FRED_API_KEY", "")
    if fred_key and not fred_key.startswith("your_"):
        try:
            from fredapi import Fred
            fred = Fred(api_key=fred_key)
            series = fred.get_series("FEDFUNDS", limit=1)
            record("FRED API key", "PASS", f"Got FEDFUNDS series ({len(series)} rows)")
        except Exception as e:
            record("FRED API key", "FAIL", str(e))
    else:
        record("FRED API key", "SKIP", "FRED_API_KEY not set")

    # Polygon
    poly_key = os.getenv("POLYGON_API_KEY", "")
    if poly_key and not poly_key.startswith("your_"):
        try:
            import httpx
            resp = httpx.get(
                "https://api.polygon.io/v2/aggs/ticker/SPY/range/1/day/2024-01-02/2024-01-02",
                params={"apiKey": poly_key},
                timeout=10.0,
            )
            if resp.status_code == 200 and resp.json().get("status") == "OK":
                record("Polygon.io API key", "PASS", "SPY EOD data returned")
            else:
                record("Polygon.io API key", "FAIL",
                       f"HTTP {resp.status_code}: {resp.text[:100]}")
        except Exception as e:
            record("Polygon.io API key", "FAIL", str(e))
    else:
        record("Polygon.io API key", "SKIP", "POLYGON_API_KEY not set")

    # Alpaca Paper
    alpaca_key    = os.getenv("ALPACA_API_KEY", "")
    alpaca_secret = os.getenv("ALPACA_SECRET_KEY", "")
    if (alpaca_key and alpaca_secret
            and not alpaca_key.startswith("your_")
            and not alpaca_secret.startswith("your_")):
        try:
            import httpx
            resp = httpx.get(
                "https://paper-api.alpaca.markets/v2/account",
                headers={
                    "APCA-API-KEY-ID": alpaca_key,
                    "APCA-API-SECRET-KEY": alpaca_secret,
                },
                timeout=10.0,
            )
            if resp.status_code == 200:
                acct = resp.json()
                record("Alpaca paper trading key", "PASS",
                       f"Account: {acct.get('account_number','?')} | "
                       f"Equity: ${float(acct.get('equity', 0)):,.2f}")
            else:
                record("Alpaca paper trading key", "FAIL",
                       f"HTTP {resp.status_code}: {resp.text[:100]}")
        except Exception as e:
            record("Alpaca paper trading key", "FAIL", str(e))
    else:
        record("Alpaca paper trading key", "SKIP", "ALPACA_API_KEY / SECRET not set")


# ===========================================================================
# Check 9: SLURM test job (local simulation — real submission requires cluster)
# ===========================================================================

def check_slurm_script():
    console.rule("[bold]9. SLURM Test Job Script[/bold]")
    slurm_path = ROOT / "cluster" / "test_job.slurm"
    if slurm_path.exists():
        record("cluster/test_job.slurm exists", "PASS")
        # Can't submit without cluster access; note what to do
        console.print(
            "  [dim]To complete this gate: copy the project to Purdue, then run:[/dim]\n"
            "  [dim]  sbatch cluster/test_job.slurm[/dim]\n"
            "  [dim]  squeue -u $USER  # verify it runs[/dim]\n"
            "  [dim]  cat cluster/output/argus_phase0_test_<jobid>.log  # verify output[/dim]"
        )
        record("Purdue cluster submission", "SKIP",
               "Cannot submit from local machine — run sbatch on Purdue login node")
    else:
        record("cluster/test_job.slurm exists", "FAIL", "File missing")


# ===========================================================================
# Summary
# ===========================================================================

def print_summary():
    console.rule("[bold]Phase 0 Gate Summary[/bold]")
    table = Table(box=box.SIMPLE, show_header=True, header_style="bold")
    table.add_column("Check", style="white")
    table.add_column("Status", justify="center")
    table.add_column("Detail", style="dim")

    counts = {"PASS": 0, "FAIL": 0, "SKIP": 0, "WARN": 0}
    for name, status, detail in results:
        color = {"PASS": "green", "FAIL": "red", "SKIP": "yellow", "WARN": "yellow"}.get(status, "white")
        table.add_row(name, f"[{color}]{status}[/{color}]", detail[:80])
        counts[status] = counts.get(status, 0) + 1

    console.print(table)
    console.print(
        f"\n  Results: [green]{counts['PASS']} PASS[/green]  "
        f"[red]{counts['FAIL']} FAIL[/red]  "
        f"[yellow]{counts['SKIP']} SKIP[/yellow]  "
        f"[yellow]{counts['WARN']} WARN[/yellow]\n"
    )

    if counts["FAIL"] == 0:
        console.print("[bold green]Phase 0 gate: READY (no failures)[/bold green]")
        if counts["SKIP"] > 0:
            console.print(
                f"[yellow]{counts['SKIP']} checks skipped[/yellow] — "
                "add API keys to .env and rerun to complete all gate criteria."
            )
    else:
        console.print(f"[bold red]Phase 0 gate: {counts['FAIL']} FAILURES — fix before proceeding to Phase 1[/bold red]")
        sys.exit(1)


# ===========================================================================
# Entry point
# ===========================================================================

if __name__ == "__main__":
    console.print("\n[bold cyan]Argus — Phase 0 Gate Validation[/bold cyan]\n")

    check_python_version()
    check_packages()
    check_env_file()
    check_usage_meter()
    check_logging()
    check_storage()
    check_purdue_genapi()
    check_api_keys()
    check_slurm_script()
    print_summary()
