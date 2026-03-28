"""
scripts/init_storage.py
=======================
Argus Phase 0 — Storage Initialization

Creates the complete DuckDB schema and Parquet directory structure.
Safe to run multiple times (idempotent).

Run:
    python scripts/init_storage.py

What it creates:
    logs.duckdb             Structured log database
    meter.sqlite            UsageMeter call history
    registry/registry.duckdb  Model Registry metadata
    data/raw/cold/          Historical Parquet files (by ticker/year/month)
    data/raw/hot/           Rolling 60-day hot store
    data/features/store/    Pre-computed feature vectors
    data/impact_vectors/    LLM-encoded structured impact vectors
    registry/artifacts/     Live model artifacts (per model type)
    registry/archive/       Cold-archived model artifacts
"""

import sys
from pathlib import Path

# Allow running from project root or scripts/ directory
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import duckdb
from rich.console import Console
from rich.table import Table

console = Console()


# ---------------------------------------------------------------------------
# Directory structure
# ---------------------------------------------------------------------------

DIRECTORIES = [
    # Raw data (Parquet partitioned by ticker/year/month)
    "data/raw/cold",
    "data/raw/hot",
    # Feature store
    "data/features/store",
    # LLM impact vectors (partitioned by date/source)
    "data/impact_vectors",
    # Model artifacts
    "registry/artifacts/tft_core",
    "registry/artifacts/expert_calls",
    "registry/artifacts/expert_puts",
    "registry/artifacts/expert_long_equity",
    "registry/artifacts/expert_short_sell",
    "registry/artifacts/meta_ensemble",
    # Cold archive for old model versions
    "registry/archive",
    # SLURM output logs
    "cluster/output",
]


# ---------------------------------------------------------------------------
# DuckDB schemas
# ---------------------------------------------------------------------------

LOG_DB_SCHEMA = """
CREATE TABLE IF NOT EXISTS logs (
    id          BIGINT PRIMARY KEY,
    timestamp   TIMESTAMP NOT NULL,
    level       VARCHAR   NOT NULL,
    module      VARCHAR   NOT NULL,
    event       VARCHAR   NOT NULL,
    trace_id    VARCHAR,
    phase       INTEGER,
    vix_regime  VARCHAR,
    config_hash VARCHAR,
    payload     JSON      NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_logs_event     ON logs (event);
CREATE INDEX IF NOT EXISTS idx_logs_timestamp ON logs (timestamp);
CREATE INDEX IF NOT EXISTS idx_logs_trace_id  ON logs (trace_id);
CREATE INDEX IF NOT EXISTS idx_logs_module    ON logs (module);
"""


def init_directories() -> list[tuple[str, str]]:
    """Create all required directories. Returns list of (path, status) tuples."""
    results = []
    for d in DIRECTORIES:
        p = ROOT / d
        existed = p.exists()
        p.mkdir(parents=True, exist_ok=True)
        status = "exists" if existed else "created"
        results.append((d, status))
        # Create a .gitkeep so git tracks empty dirs
        gitkeep = p / ".gitkeep"
        if not gitkeep.exists():
            gitkeep.touch()
    return results


def init_log_db() -> tuple[str, str]:
    """Initialize logs.duckdb with schema."""
    db_path = ROOT / "logs.duckdb"
    existed = db_path.exists()
    conn = duckdb.connect(str(db_path))
    conn.execute(LOG_DB_SCHEMA)
    conn.close()
    return str(db_path), "exists" if existed else "created"


def init_registry_db() -> tuple[str, str]:
    """Initialize registry/registry.duckdb (ModelRegistry schema created by ModelRegistry class)."""
    db_path = ROOT / "registry" / "registry.duckdb"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    existed = db_path.exists()

    # Import and instantiate to trigger schema creation
    from registry.model_registry import ModelRegistry
    ModelRegistry(
        db_path=db_path,
        artifacts_path=ROOT / "registry" / "artifacts",
        archive_path=ROOT / "registry" / "archive",
    )
    return str(db_path), "exists" if existed else "created"


def verify_structure() -> list[tuple[str, bool]]:
    """Verify all expected paths exist after initialization."""
    checks = []
    for d in DIRECTORIES:
        p = ROOT / d
        checks.append((d, p.is_dir()))
    for db in ["logs.duckdb", "registry/registry.duckdb"]:
        p = ROOT / db
        checks.append((db, p.is_file()))
    return checks


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    console.print("\n[bold cyan]Argus — Storage Initialization[/bold cyan]")
    console.print(f"Project root: {ROOT}\n")

    # 1. Directories
    console.print("[bold]1. Creating directory structure...[/bold]")
    dir_results = init_directories()
    dir_table = Table("Path", "Status", show_header=True)
    for path, status in dir_results:
        color = "green" if status == "created" else "dim"
        dir_table.add_row(path, f"[{color}]{status}[/{color}]")
    console.print(dir_table)

    # 2. Log DB
    console.print("\n[bold]2. Initializing logs.duckdb...[/bold]")
    try:
        path, status = init_log_db()
        console.print(f"  [{('green' if status == 'created' else 'dim')}]{status}[/] {path}")
    except Exception as exc:
        console.print(f"  [red]FAILED: {exc}[/red]")
        sys.exit(1)

    # 3. Registry DB
    console.print("\n[bold]3. Initializing registry/registry.duckdb...[/bold]")
    try:
        path, status = init_registry_db()
        console.print(f"  [{('green' if status == 'created' else 'dim')}]{status}[/] {path}")
    except Exception as exc:
        console.print(f"  [red]FAILED: {exc}[/red]")
        sys.exit(1)

    # 4. Verify
    console.print("\n[bold]4. Verification...[/bold]")
    checks = verify_structure()
    all_ok = all(ok for _, ok in checks)
    for path, ok in checks:
        icon = "✓" if ok else "✗"
        color = "green" if ok else "red"
        console.print(f"  [{color}]{icon}[/{color}] {path}")

    if all_ok:
        console.print("\n[bold green]Storage initialization complete. All paths verified.[/bold green]")
    else:
        console.print("\n[bold red]Some paths are missing. Check errors above.[/bold red]")
        sys.exit(1)


if __name__ == "__main__":
    main()
