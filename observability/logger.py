"""
observability/logger.py
=======================
Argus Phase 0 — Structured Logging Framework

All Argus modules use this logger. Plain-text logging is prohibited system-wide.
Every significant decision emits a structured JSON log entry queryable by DuckDB.

Log entries include:
    - timestamp       ISO 8601 UTC
    - trace_id        Links all events from one prediction cycle
    - module          Emitting module name
    - event           Event type string (e.g., "prediction.generated")
    - level           DEBUG | INFO | WARNING | ERROR
    - phase           Current system phase (0-5)
    - vix_regime      low | medium | high | crisis | unknown
    - config_hash     Hash of active config state at time of event
    - **kwargs        Any additional structured fields from the calling module

Usage:
    from observability.logger import get_logger
    log = get_logger(__name__)
    log.info("prediction.generated", ticker="AAPL", direction="long", confidence=0.82)

DuckDB Query Example:
    import duckdb
    conn = duckdb.connect("logs.duckdb")
    conn.execute("SELECT * FROM logs WHERE event = 'usage_meter.block' ORDER BY timestamp DESC LIMIT 20")
"""

import hashlib
import json
import logging
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import duckdb
import structlog
import yaml


# ---------------------------------------------------------------------------
# DuckDB sink for structured logs
# ---------------------------------------------------------------------------

class DuckDBLogSink:
    """
    structlog processor that writes structured log entries to DuckDB.
    Thread-safe via threading.Lock.
    Writes are batched: flush every N entries or every T seconds.
    """

    SCHEMA = """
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
        payload     JSON      NOT NULL   -- Full structured log entry
    );

    CREATE INDEX IF NOT EXISTS idx_logs_event     ON logs (event);
    CREATE INDEX IF NOT EXISTS idx_logs_timestamp ON logs (timestamp);
    CREATE INDEX IF NOT EXISTS idx_logs_trace_id  ON logs (trace_id);
    CREATE INDEX IF NOT EXISTS idx_logs_module    ON logs (module);
    """

    def __init__(self, db_path: str | Path = "logs.duckdb", batch_size: int = 50):
        self.db_path = str(db_path)
        self.batch_size = batch_size
        self._lock = threading.Lock()
        self._buffer: list[dict] = []
        self._counter = 0
        self._init_db()

    def __call__(self, logger, method, event_dict: dict) -> str:
        """Called by structlog as a processor. Writes to DuckDB and returns JSON."""
        with self._lock:
            self._buffer.append(dict(event_dict))
            if len(self._buffer) >= self.batch_size:
                self._flush()
        return json.dumps(event_dict, default=str)

    def flush(self) -> None:
        """Explicit flush — call on shutdown."""
        with self._lock:
            self._flush()

    def _flush(self) -> None:
        if not self._buffer:
            return
        rows = []
        for entry in self._buffer:
            self._counter += 1
            ts = entry.get("timestamp", datetime.now(timezone.utc).isoformat())
            rows.append({
                "id":          self._counter,
                "timestamp":   ts,
                "level":       entry.get("level", "info").upper(),
                "module":      entry.get("logger", entry.get("module", "unknown")),
                "event":       entry.get("event", ""),
                "trace_id":    entry.get("trace_id"),
                "phase":       entry.get("phase"),
                "vix_regime":  entry.get("vix_regime"),
                "config_hash": entry.get("config_hash"),
                "payload":     json.dumps(entry, default=str),
            })
        self._buffer.clear()
        try:
            conn = duckdb.connect(self.db_path)
            conn.executemany(
                """
                INSERT OR IGNORE INTO logs
                    (id, timestamp, level, module, event, trace_id, phase,
                     vix_regime, config_hash, payload)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (r["id"], r["timestamp"], r["level"], r["module"], r["event"],
                     r["trace_id"], r["phase"], r["vix_regime"], r["config_hash"],
                     r["payload"])
                    for r in rows
                ],
            )
            conn.close()
        except Exception as exc:
            # Never let logging errors crash the main pipeline
            print(f"[ARGUS LOG ERROR] DuckDB write failed: {exc}")

    def _init_db(self) -> None:
        conn = duckdb.connect(self.db_path)
        conn.execute(self.SCHEMA)
        conn.close()


# ---------------------------------------------------------------------------
# Config state hasher
# ---------------------------------------------------------------------------

def hash_config(config_path: str | Path = "config/live_config.yaml") -> str:
    """Returns a short SHA-256 hash of the current live config file contents."""
    try:
        content = Path(config_path).read_bytes()
        return hashlib.sha256(content).hexdigest()[:12]
    except FileNotFoundError:
        return "no_config"


# ---------------------------------------------------------------------------
# Trace ID context
# ---------------------------------------------------------------------------

# Thread-local trace ID so every log call within one prediction cycle
# shares the same trace_id without passing it explicitly.
_trace_context = threading.local()


def set_trace_id(trace_id: Optional[str] = None) -> str:
    """Set a trace ID for the current thread. Returns the ID."""
    _trace_context.trace_id = trace_id or str(uuid.uuid4())[:8]
    return _trace_context.trace_id


def get_trace_id() -> Optional[str]:
    return getattr(_trace_context, "trace_id", None)


# ---------------------------------------------------------------------------
# structlog processors
# ---------------------------------------------------------------------------

def _add_argus_context(logger, method, event_dict: dict) -> dict:
    """Injects Argus-specific context fields into every log entry."""
    event_dict["timestamp"] = datetime.now(timezone.utc).isoformat()
    if trace_id := get_trace_id():
        event_dict["trace_id"] = trace_id
    event_dict["level"] = method
    return event_dict


def _add_config_hash(logger, method, event_dict: dict) -> dict:
    event_dict["config_hash"] = hash_config()
    return event_dict


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------

_sink: Optional[DuckDBLogSink] = None
_initialized = False


def init_logging(
    db_path: str | Path = "logs.duckdb",
    log_level: str = "DEBUG",
    batch_size: int = 50,
) -> DuckDBLogSink:
    """
    Initialize the Argus structured logging system.
    Call once at application startup before any module creates a logger.

    Returns the DuckDBLogSink so the caller can flush on shutdown.
    """
    global _sink, _initialized

    sink = DuckDBLogSink(db_path=db_path, batch_size=batch_size)
    _sink = sink

    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.DEBUG),
        format="%(message)s",
    )

    structlog.configure(
        processors=[
            structlog.stdlib.add_logger_name,
            structlog.stdlib.add_log_level,
            _add_argus_context,
            _add_config_hash,
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            sink,  # Terminal processor: writes to DuckDB, returns JSON string
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )

    _initialized = True
    logger = structlog.get_logger("observability.logger")
    logger.info(
        "logging.initialized",
        db=str(db_path),
        level=log_level,
        batch_size=batch_size,
    )
    return sink


def get_logger(name: str):
    """
    Get a structlog logger bound to a module name.
    Call init_logging() once at startup before using this.
    """
    if not _initialized:
        # Auto-initialize with defaults if called before explicit init
        # This is safe for tests and scripts that don't call init_logging()
        init_logging()
    return structlog.get_logger(name)


def flush_logs() -> None:
    """Flush pending log buffer to DuckDB. Call on graceful shutdown."""
    if _sink:
        _sink.flush()
