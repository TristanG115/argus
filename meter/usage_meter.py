"""
meter/usage_meter.py
====================
Argus Phase 0 — Core Deliverable

The UsageMeter is a first-class infrastructure module, not an afterthought.
EVERY external API call in Argus must pass through UsageMeter.request()
before executing. This is the single enforcement point for all budget limits.

Architecture:
    - SQLite backend (meter.sqlite) for persistent call history
    - Budget config loaded from config/budget.yaml
    - Returns Decision enum: APPROVED | DEGRADE | BLOCK
    - Thread-safe via threading.Lock for concurrent ingestion workers
    - Hot-reloadable: call reload_config() to pick up budget.yaml changes

Usage:
    meter = UsageMeter()
    decision = meter.request("polygon_eod", "ohlcv_daily")
    if decision == Decision.APPROVED:
        # make the API call
        result = polygon_client.get_daily(ticker)
        meter.record_result("polygon_eod", "ohlcv_daily", success=True)
    elif decision == Decision.DEGRADE:
        # use the configured fallback source
        result = yfinance_client.get_daily(ticker)
    elif decision == Decision.BLOCK:
        # budget exhausted — skip this call entirely, log the block
        logger.warning("polygon_eod budget exhausted, skipping call")
"""

import sqlite3
import threading
import time
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Optional

import structlog
import yaml

log = structlog.get_logger(__name__)


class Decision(str, Enum):
    APPROVED = "APPROVED"   # Proceed with the API call
    DEGRADE  = "DEGRADE"    # Use the configured fallback source
    BLOCK    = "BLOCK"      # Budget exhausted; skip this call entirely


class UsageMeter:
    """
    Pre-call budget enforcement for all external API sources.

    Parameters
    ----------
    db_path : str | Path
        Path to the SQLite database file.
    budget_config_path : str | Path
        Path to config/budget.yaml.
    """

    SCHEMA = """
    CREATE TABLE IF NOT EXISTS api_calls (
        id            INTEGER PRIMARY KEY AUTOINCREMENT,
        source        TEXT    NOT NULL,
        call_type     TEXT    NOT NULL,
        timestamp     TEXT    NOT NULL,  -- ISO 8601 UTC
        period_second TEXT    NOT NULL,  -- YYYY-MM-DDTHH:MM:SS (for per-second limits)
        period_minute TEXT    NOT NULL,  -- YYYY-MM-DDTHH:MM
        period_hour   TEXT    NOT NULL,  -- YYYY-MM-DDTHH
        period_day    TEXT    NOT NULL,  -- YYYY-MM-DD
        decision      TEXT    NOT NULL,  -- APPROVED | DEGRADE | BLOCK
        success       INTEGER,           -- 1=success, 0=failure, NULL=pending
        latency_ms    REAL               -- Filled in by record_result()
    );

    CREATE TABLE IF NOT EXISTS budget_events (
        id            INTEGER PRIMARY KEY AUTOINCREMENT,
        source        TEXT    NOT NULL,
        event_type    TEXT    NOT NULL,  -- DEGRADE | BLOCK
        timestamp     TEXT    NOT NULL,
        calls_used    INTEGER NOT NULL,
        calls_limit   INTEGER NOT NULL,
        period_type   TEXT    NOT NULL,  -- per_second | per_minute | per_hour | per_day
        threshold_pct REAL    NOT NULL
    );

    CREATE INDEX IF NOT EXISTS idx_calls_source_day
        ON api_calls (source, period_day);
    CREATE INDEX IF NOT EXISTS idx_calls_source_minute
        ON api_calls (source, period_minute);
    CREATE INDEX IF NOT EXISTS idx_calls_source_second
        ON api_calls (source, period_second);
    """

    def __init__(
        self,
        db_path: str | Path = "meter.sqlite",
        budget_config_path: str | Path = "config/budget.yaml",
    ):
        self.db_path = Path(db_path)
        self.budget_config_path = Path(budget_config_path)
        self._lock = threading.Lock()
        self._config: dict = {}

        self._init_db()
        self.reload_config()
        log.info("usage_meter.initialized", db=str(self.db_path))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def request(self, source: str, call_type: str = "generic") -> Decision:
        """
        Must be called before every external API call.

        Checks current usage against configured limits and thresholds.
        Records the pending call with the resulting decision.

        Returns
        -------
        Decision
            APPROVED  — proceed with the call
            DEGRADE   — use the fallback source instead
            BLOCK     — skip entirely; budget exhausted
        """
        with self._lock:
            source_cfg = self._config.get(source)
            if source_cfg is None:
                log.warning(
                    "usage_meter.unknown_source",
                    source=source,
                    action="approving by default — add source to budget.yaml",
                )
                decision = Decision.APPROVED
                self._record_call(source, call_type, decision)
                return decision

            if not source_cfg.get("enabled", True):
                log.debug("usage_meter.source_disabled", source=source)
                return Decision.BLOCK

            decision = self._evaluate(source, source_cfg)
            self._record_call(source, call_type, decision)

            if decision in (Decision.DEGRADE, Decision.BLOCK):
                self._record_budget_event(source, decision, source_cfg)

            return decision

    def record_result(
        self,
        source: str,
        call_type: str,
        success: bool,
        latency_ms: Optional[float] = None,
    ) -> None:
        """
        Call after the API call completes to record success/failure and latency.
        Updates the most recent pending call for this source/call_type.
        """
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    UPDATE api_calls
                    SET success = ?, latency_ms = ?
                    WHERE id = (
                        SELECT id FROM api_calls
                        WHERE source = ? AND call_type = ? AND success IS NULL
                        ORDER BY id DESC LIMIT 1
                    )
                    """,
                    (int(success), latency_ms, source, call_type),
                )

    def get_status(self, source: str) -> dict:
        """
        Returns current usage statistics for a source.
        Used by the ModelOps API Usage dashboard panel.
        """
        now = datetime.now(timezone.utc)
        periods = self._periods(now)
        source_cfg = self._config.get(source, {})
        limits = source_cfg.get("limits", {})

        with self._connect() as conn:
            def _count(period_col: str, period_val: str) -> int:
                row = conn.execute(
                    f"SELECT COUNT(*) FROM api_calls WHERE source=? AND {period_col}=? "
                    f"AND decision IN ('APPROVED', 'DEGRADE')",
                    (source, period_val),
                ).fetchone()
                return row[0] if row else 0

            counts = {
                "per_second": _count("period_second", periods["second"]),
                "per_minute": _count("period_minute", periods["minute"]),
                "per_hour":   _count("period_hour",   periods["hour"]),
                "per_day":    _count("period_day",    periods["day"]),
            }

        result = {
            "source": source,
            "display_name": source_cfg.get("display_name", source),
            "enabled": source_cfg.get("enabled", True),
            "tier": source_cfg.get("tier", "unknown"),
            "fallback": source_cfg.get("fallback"),
            "usage": {},
        }

        for period, count in counts.items():
            limit = limits.get(period)
            if limit is not None:
                block_at = int(limit * source_cfg.get("block_threshold", 0.90))
                degrade_at = int(limit * source_cfg.get("degrade_threshold", 0.80))
                result["usage"][period] = {
                    "count": count,
                    "limit": limit,
                    "block_at": block_at,
                    "degrade_at": degrade_at,
                    "pct_used": round(count / limit, 4) if limit > 0 else 0,
                    "status": self._status_label(count, block_at, degrade_at),
                }

        return result

    def get_all_statuses(self) -> list[dict]:
        """Returns status for all configured sources."""
        return [self.get_status(s) for s in self._config]

    def reload_config(self) -> None:
        """
        Reloads budget.yaml without restarting.
        Called by the config watcher and at initialization.
        """
        with self._lock:
            with open(self.budget_config_path) as f:
                raw = yaml.safe_load(f)
            self._config = raw.get("sources", {})
            log.info("usage_meter.config_reloaded", sources=list(self._config.keys()))

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _evaluate(self, source: str, cfg: dict) -> Decision:
        """Core decision logic: check all limit windows and thresholds."""
        now = datetime.now(timezone.utc)
        periods = self._periods(now)
        limits = cfg.get("limits", {})
        block_t = cfg.get("block_threshold", 0.90)
        degrade_t = cfg.get("degrade_threshold", 0.80)

        window_map = {
            "per_second": ("period_second", periods["second"]),
            "per_minute": ("period_minute", periods["minute"]),
            "per_hour":   ("period_hour",   periods["hour"]),
            "per_day":    ("period_day",    periods["day"]),
        }

        worst = Decision.APPROVED

        with self._connect() as conn:
            for period_key, (col, val) in window_map.items():
                limit = limits.get(period_key)
                if limit is None:
                    continue

                row = conn.execute(
                    f"SELECT COUNT(*) FROM api_calls WHERE source=? AND {col}=? "
                    f"AND decision IN ('APPROVED', 'DEGRADE')",
                    (source, val),
                ).fetchone()
                count = row[0] if row else 0

                block_at   = limit * block_t
                degrade_at = limit * degrade_t

                if count >= block_at:
                    log.warning(
                        "usage_meter.block",
                        source=source,
                        period=period_key,
                        count=count,
                        limit=limit,
                    )
                    return Decision.BLOCK  # Short-circuit — any block wins

                if count >= degrade_at:
                    log.info(
                        "usage_meter.degrade",
                        source=source,
                        period=period_key,
                        count=count,
                        limit=limit,
                    )
                    worst = Decision.DEGRADE  # Continue checking other windows

        return worst

    def _record_call(self, source: str, call_type: str, decision: Decision) -> None:
        now = datetime.now(timezone.utc)
        periods = self._periods(now)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO api_calls
                    (source, call_type, timestamp, period_second, period_minute,
                     period_hour, period_day, decision)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    source, call_type,
                    now.isoformat(),
                    periods["second"],
                    periods["minute"],
                    periods["hour"],
                    periods["day"],
                    decision.value,
                ),
            )

    def _record_budget_event(
        self, source: str, decision: Decision, cfg: dict
    ) -> None:
        limits = cfg.get("limits", {})
        # Record against the most restrictive binding limit
        for period_key in ("per_second", "per_minute", "per_hour", "per_day"):
            limit = limits.get(period_key)
            if limit is not None:
                now = datetime.now(timezone.utc)
                periods = self._periods(now)
                col = {"per_second": "period_second", "per_minute": "period_minute",
                       "per_hour": "period_hour", "per_day": "period_day"}[period_key]

                with self._connect() as conn:
                    row = conn.execute(
                        f"SELECT COUNT(*) FROM api_calls WHERE source=? AND {col}=? "
                        f"AND decision IN ('APPROVED', 'DEGRADE')",
                        (source, periods[period_key.replace("per_", "")]),
                    ).fetchone()
                    count = row[0] if row else 0

                    threshold = cfg.get(
                        "block_threshold" if decision == Decision.BLOCK
                        else "degrade_threshold", 0.90
                    )
                    conn.execute(
                        """
                        INSERT INTO budget_events
                            (source, event_type, timestamp, calls_used, calls_limit,
                             period_type, threshold_pct)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (source, decision.value, now.isoformat(),
                         count, limit, period_key, threshold),
                    )
                break  # Only record against the first limit found

    def _init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(self.SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    @staticmethod
    def _periods(now: datetime) -> dict:
        return {
            "second": now.strftime("%Y-%m-%dT%H:%M:%S"),
            "minute": now.strftime("%Y-%m-%dT%H:%M"),
            "hour":   now.strftime("%Y-%m-%dT%H"),
            "day":    now.strftime("%Y-%m-%d"),
        }

    @staticmethod
    def _status_label(count: int, block_at: int, degrade_at: int) -> str:
        if count >= block_at:
            return "BLOCKED"
        if count >= degrade_at:
            return "DEGRADED"
        return "OK"
