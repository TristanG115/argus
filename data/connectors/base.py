"""
data/connectors/base.py
=======================
Argus Phase 1 — Base Connector

Every data connector inherits from BaseConnector.
This enforces the UsageMeter gate pattern at the class level:
    - No subclass can call an external API without going through _request()
    - _request() calls UsageMeter.request() before every fetch
    - Retry logic with tenacity is built in at this layer
    - Structured logging is pre-wired
    - Point-in-time timestamps (event_time, available_time) are standardized

Architecture rule from thesis Section 2.1:
    "Every component is independently deployable, testable, and disableable
     without restarting the system."

All connectors must:
    1. Call self._request(source_name, call_type) before any external call
    2. Return DataRecords with both event_time and available_time set correctly
    3. Write to storage via the repository interface (never raw DuckDB)
    4. Raise ConnectorDisabledError if the source is disabled in live_config
"""

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

import httpx
import structlog
from tenacity import (
    RetryError,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from meter.usage_meter import Decision, UsageMeter

log = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Data record schema — returned by all connectors
# ---------------------------------------------------------------------------

@dataclass
class DataRecord:
    """
    The standard unit of data returned by all Argus connectors.

    Point-in-time correctness requires BOTH timestamps:
        event_time:     When the underlying event occurred
        available_time: When a market participant could actually know this

    All feature queries must filter on available_time, NEVER event_time.
    See thesis Section 3.5.
    """
    source: str                          # Which connector produced this
    record_type: str                     # e.g. "ohlcv", "news_article", "form4"
    ticker: Optional[str]                # Primary ticker, if applicable
    event_time: datetime                 # When the event occurred
    available_time: datetime             # When data was available to market participants
    payload: dict[str, Any] = field(default_factory=dict)  # Source-specific fields
    raw_id: Optional[str] = None         # Source's own record identifier
    ingest_time: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    def __post_init__(self):
        # Enforce timezone-awareness
        for attr in ("event_time", "available_time", "ingest_time"):
            val = getattr(self, attr)
            if val.tzinfo is None:
                raise ValueError(f"DataRecord.{attr} must be timezone-aware (UTC)")
        # Core point-in-time invariant
        if self.available_time < self.event_time:
            raise ValueError(
                f"available_time ({self.available_time}) cannot precede "
                f"event_time ({self.event_time}) — this would be look-ahead leakage."
            )

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "record_type": self.record_type,
            "ticker": self.ticker,
            "event_time": self.event_time.isoformat(),
            "available_time": self.available_time.isoformat(),
            "ingest_time": self.ingest_time.isoformat(),
            "raw_id": self.raw_id,
            **self.payload,
        }


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class ConnectorError(Exception):
    """Base exception for all connector failures."""

class ConnectorDisabledError(ConnectorError):
    """Raised when a connector's source is disabled in live_config.yaml."""

class BudgetBlockedError(ConnectorError):
    """Raised when UsageMeter returns BLOCK and no fallback is available."""

class ConnectorRateLimitError(ConnectorError):
    """Raised on HTTP 429 — signals tenacity to retry with backoff."""


# ---------------------------------------------------------------------------
# Base connector
# ---------------------------------------------------------------------------

class BaseConnector(ABC):
    """
    Abstract base for all Argus data connectors.

    Subclasses implement fetch() to return a list of DataRecords.
    All external HTTP calls must go through self._request().

    Parameters
    ----------
    meter : UsageMeter
        Shared UsageMeter instance (one per process).
    source_name : str
        Must match a key in config/budget.yaml sources.
    enabled : bool
        Overrideable by live_config.yaml at runtime.
    """

    SOURCE_NAME: str = ""  # Override in subclass — must match budget.yaml key

    def __init__(self, meter: UsageMeter, enabled: bool = True):
        if not self.SOURCE_NAME:
            raise NotImplementedError("Subclass must set SOURCE_NAME class attribute")
        self.meter = meter
        self.enabled = enabled
        self.log = structlog.get_logger(self.__class__.__name__)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    @abstractmethod
    def fetch(self, **kwargs) -> list[DataRecord]:
        """
        Fetch data from the source and return DataRecords.
        Subclasses implement the actual data retrieval logic here.
        Always call self._request() for each HTTP call.
        """
        ...

    def fetch_safe(self, **kwargs) -> list[DataRecord]:
        """
        Wrapper around fetch() that catches all errors and returns empty list
        on non-fatal failures. Use this in production ingestion loops.
        """
        if not self.enabled:
            raise ConnectorDisabledError(
                f"{self.SOURCE_NAME} is disabled in live_config"
            )
        try:
            records = self.fetch(**kwargs)
            self.log.info(
                "connector.fetch_complete",
                source=self.SOURCE_NAME,
                records=len(records),
            )
            return records
        except ConnectorDisabledError:
            raise
        except BudgetBlockedError as e:
            self.log.warning("connector.budget_blocked", source=self.SOURCE_NAME, error=str(e))
            return []
        except ConnectorError as e:
            self.log.error("connector.error", source=self.SOURCE_NAME, error=str(e))
            return []
        except Exception as e:
            self.log.error(
                "connector.unexpected_error",
                source=self.SOURCE_NAME,
                error=str(e),
                exc_info=True,
            )
            return []

    # ------------------------------------------------------------------
    # Protected HTTP helper — all external calls go through here
    # ------------------------------------------------------------------

    def _request(
        self,
        url: str,
        method: str = "GET",
        call_type: str = "generic",
        params: Optional[dict] = None,
        headers: Optional[dict] = None,
        json_body: Optional[dict] = None,
        timeout: float = 15.0,
    ) -> httpx.Response:
        """
        Make a metered HTTP request.

        1. Calls UsageMeter.request() — may return APPROVED / DEGRADE / BLOCK
        2. On BLOCK with no fallback → raises BudgetBlockedError
        3. On DEGRADE → raises ConnectorError with fallback info (caller handles)
        4. On APPROVED → makes the HTTP call with retry logic
        5. Records result (success/failure + latency) via UsageMeter.record_result()
        """
        decision = self.meter.request(self.SOURCE_NAME, call_type)

        if decision == Decision.BLOCK:
            raise BudgetBlockedError(
                f"{self.SOURCE_NAME} budget exhausted — call blocked"
            )

        if decision == Decision.DEGRADE:
            cfg = self.meter._config.get(self.SOURCE_NAME, {})
            fallback = cfg.get("fallback")
            raise ConnectorError(
                f"{self.SOURCE_NAME} degraded — use fallback: {fallback}"
            )

        # APPROVED — make the call
        start = time.perf_counter()
        try:
            response = self._http_call(url, method, params, headers, json_body, timeout)
            latency_ms = (time.perf_counter() - start) * 1000
            self.meter.record_result(self.SOURCE_NAME, call_type, success=True, latency_ms=latency_ms)
            return response
        except Exception as exc:
            latency_ms = (time.perf_counter() - start) * 1000
            self.meter.record_result(self.SOURCE_NAME, call_type, success=False, latency_ms=latency_ms)
            raise

    @retry(
        retry=retry_if_exception_type((httpx.TimeoutException, ConnectorRateLimitError)),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    def _http_call(
        self,
        url: str,
        method: str,
        params: Optional[dict],
        headers: Optional[dict],
        json_body: Optional[dict],
        timeout: float,
    ) -> httpx.Response:
        """Inner HTTP call with retry. Raises ConnectorRateLimitError on 429."""
        with httpx.Client(timeout=timeout) as client:
            resp = client.request(
                method,
                url,
                params=params,
                headers=headers or {},
                json=json_body,
            )
        if resp.status_code == 429:
            self.log.warning(
                "connector.rate_limited",
                source=self.SOURCE_NAME,
                url=url,
                retry_after=resp.headers.get("Retry-After"),
            )
            raise ConnectorRateLimitError(f"429 from {url}")
        if resp.status_code >= 500:
            raise ConnectorError(f"Server error {resp.status_code} from {url}: {resp.text[:200]}")
        return resp

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    @staticmethod
    def utcnow() -> datetime:
        return datetime.now(timezone.utc)

    @staticmethod
    def ensure_utc(dt: datetime) -> datetime:
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
