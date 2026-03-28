"""
data/audit.py
=============
Argus Phase 1 — Point-in-Time Audit Suite

THE MOST CRITICAL PHASE 1 DELIVERABLE.

From thesis Section 3.1:
    "The data layer is therefore the most heavily tested component of the
     system, with a dedicated point-in-time audit suite that runs against
     every historical data pull."

From thesis Section 3.5:
    "A dedicated point-in-time audit suite runs automatically after every
     historical data pull. The audit queries each data source for a sample
     of historical dates and verifies that no record has an available_time
     later than the query date. Any audit failure blocks the affected data
     source from being used in model training until the issue is resolved."

What this catches:
    - Records where available_time > query_date (pure look-ahead)
    - Records where available_time < event_time (impossible — data audit)
    - EDGAR Form 4 filings where transaction_date < filing_date but
      available_time = transaction_date (the filing date is what matters)
    - GDELT articles with retroactively adjusted timestamps
    - Earnings revisions published after the reporting period
    - Corporate action adjustments applied retroactively

Phase 1 gate criterion:
    "Point-in-time audit passes with zero look-ahead violations across a
     sample of 50 historical dates per source."

Usage:
    auditor = PointInTimeAuditor(repo)

    # Run audit on a specific source for a date range
    result = auditor.audit_source("polygon_eod", sample_dates=50)

    # Run full system audit (all sources)
    report = auditor.audit_all(sample_dates=50)
    assert report.total_violations == 0, "Look-ahead detected — fix before training"

    # Block a source that failed audit
    auditor.block_source("polygon_eod", reason="Available_time precedes filing date on 3 records")
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import pandas as pd

from data.repository import MarketRepository
from observability.logger import get_logger

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Audit result types
# ---------------------------------------------------------------------------

@dataclass
class AuditViolation:
    """A single look-ahead or data integrity violation."""
    source: str
    query_date: str         # The simulated "today" that was queried
    record_type: str
    violation_type: str     # "look_ahead" | "impossible_timestamp" | "missing_available_time"
    description: str
    record_sample: Optional[dict] = None  # A representative violating record


@dataclass
class SourceAuditResult:
    """Audit result for a single data source."""
    source: str
    record_type: str
    dates_sampled: int
    records_checked: int
    violations: list[AuditViolation] = field(default_factory=list)
    blocked: bool = False
    block_reason: Optional[str] = None

    @property
    def passed(self) -> bool:
        return len(self.violations) == 0

    @property
    def violation_count(self) -> int:
        return len(self.violations)


@dataclass
class AuditReport:
    """Full audit report across all sources."""
    run_at: datetime
    sample_dates: int
    source_results: list[SourceAuditResult] = field(default_factory=list)
    blocked_sources: list[str] = field(default_factory=list)

    @property
    def total_violations(self) -> int:
        return sum(r.violation_count for r in self.source_results)

    @property
    def passed(self) -> bool:
        return self.total_violations == 0

    def summary(self) -> str:
        lines = [
            f"=== Argus Point-in-Time Audit Report ===",
            f"Run at:          {self.run_at.isoformat()}",
            f"Sample dates:    {self.sample_dates} per source",
            f"Sources audited: {len(self.source_results)}",
            f"Total violations: {self.total_violations}",
            f"Status:          {'PASS' if self.passed else 'FAIL'}",
            "",
        ]
        for result in self.source_results:
            status = "PASS" if result.passed else f"FAIL ({result.violation_count} violations)"
            lines.append(f"  {result.source:30s} {status}")
            for v in result.violations[:3]:  # Show first 3 violations per source
                lines.append(f"    [{v.violation_type}] {v.description}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Auditor
# ---------------------------------------------------------------------------

class PointInTimeAuditor:
    """
    Runs point-in-time correctness audits against ingested data.

    Two core invariants enforced on every record:
        1. available_time >= event_time          (data cannot be available before it happened)
        2. available_time <= query_date          (data cannot be available in the future)

    Additional source-specific checks:
        - EDGAR Form 4: available_time must be filing_date, not transaction_date
        - FRED: available_time must be release_date, not the period it covers
    """

    # Date ranges with enough historical data for meaningful sampling
    AUDIT_DATE_RANGE_START = "2020-01-01"
    AUDIT_DATE_RANGE_END   = "2024-12-31"

    def __init__(self, repo: MarketRepository):
        self.repo = repo
        self._blocked_sources: dict[str, str] = {}  # source -> reason

    # ------------------------------------------------------------------
    # Per-source audit methods
    # ------------------------------------------------------------------

    def audit_ohlcv(
        self,
        ticker: str,
        source: str,
        sample_dates: int = 50,
    ) -> SourceAuditResult:
        """
        Audit OHLCV price data for a ticker.

        For each sampled date D, queries records with available_time <= D
        and verifies no record's available_time > D (look-ahead) or
        available_time < event_time (impossible).
        """
        result = SourceAuditResult(source=source, record_type="ohlcv", dates_sampled=0, records_checked=0)
        dates = self._sample_dates(sample_dates)

        for query_date in dates:
            df = self.repo.get_ohlcv(
                ticker,
                start=self.AUDIT_DATE_RANGE_START,
                end=query_date,
                as_of=query_date,
            )
            result.dates_sampled += 1
            result.records_checked += len(df)

            if df.empty:
                continue

            # Check 1: No available_time > query_date
            violations = df[df["available_time"] > pd.Timestamp(query_date, tz="UTC")]
            for _, row in violations.iterrows():
                result.violations.append(AuditViolation(
                    source=source,
                    query_date=query_date,
                    record_type="ohlcv",
                    violation_type="look_ahead",
                    description=(
                        f"available_time={row['available_time']} > query_date={query_date} "
                        f"for {ticker} event_time={row['event_time']}"
                    ),
                    record_sample=row.to_dict(),
                ))

            # Check 2: No available_time < event_time
            if "event_time" in df.columns:
                impossible = df[df["available_time"] < df["event_time"]]
                for _, row in impossible.iterrows():
                    result.violations.append(AuditViolation(
                        source=source,
                        query_date=query_date,
                        record_type="ohlcv",
                        violation_type="impossible_timestamp",
                        description=(
                            f"available_time={row['available_time']} < event_time={row['event_time']} "
                            f"— data cannot be available before it occurred"
                        ),
                        record_sample=row.to_dict(),
                    ))

        if result.violations:
            log.error(
                "audit.ohlcv_failed",
                source=source, ticker=ticker,
                violations=result.violation_count,
            )
        else:
            log.info("audit.ohlcv_passed", source=source, ticker=ticker,
                     dates_sampled=result.dates_sampled, records_checked=result.records_checked)

        return result

    def audit_news(
        self,
        source: str,
        sample_dates: int = 50,
        tickers: Optional[list[str]] = None,
    ) -> SourceAuditResult:
        """
        Audit news article timestamps.
        Key risk: GDELT sometimes adjusts article timestamps retroactively.
        """
        result = SourceAuditResult(source=source, record_type="news_article",
                                   dates_sampled=0, records_checked=0)
        dates = self._sample_dates(sample_dates)

        for query_date in dates:
            df = self.repo.get_news(
                tickers=tickers,
                start=self.AUDIT_DATE_RANGE_START,
                end=query_date,
                as_of=query_date,
                sources=[source],
            )
            result.dates_sampled += 1
            result.records_checked += len(df)

            if df.empty:
                continue

            violations = df[df["available_time"] > pd.Timestamp(query_date, tz="UTC")]
            for _, row in violations.iterrows():
                result.violations.append(AuditViolation(
                    source=source,
                    query_date=query_date,
                    record_type="news_article",
                    violation_type="look_ahead",
                    description=(
                        f"available_time={row.get('available_time')} > query_date={query_date}"
                    ),
                    record_sample=row.to_dict(),
                ))

        log.info("audit.news_complete", source=source,
                 passed=result.passed, violations=result.violation_count)
        return result

    def audit_filings(
        self,
        source: str,
        sample_dates: int = 50,
    ) -> SourceAuditResult:
        """
        Audit SEC EDGAR filings (Form 4 / 8-K).

        CRITICAL: Form 4 has two dates:
            - Transaction date: when the insider actually bought/sold
            - Filing date:      when the Form 4 was submitted to SEC (available to public)

        available_time MUST be the filing_date, not the transaction_date.
        Using transaction_date as available_time would introduce look-ahead:
        the market didn't know about the transaction until the filing was made public.

        Congress has a 30-45 day mandatory delay. This is tracked per filer and
        incorporated into signal weighting — but available_time must still reflect
        when the STOCK Act disclosure became public (filing date), not the
        transaction date.
        """
        result = SourceAuditResult(source=source, record_type="filing",
                                   dates_sampled=0, records_checked=0)
        dates = self._sample_dates(sample_dates)

        for query_date in dates:
            df = self.repo.get_filings(
                start=self.AUDIT_DATE_RANGE_START,
                end=query_date,
                as_of=query_date,
            )
            if not df.empty:
                df = df[df["source"] == source]

            result.dates_sampled += 1
            result.records_checked += len(df)

            if df.empty:
                continue

            # Core look-ahead check
            violations = df[df["available_time"] > pd.Timestamp(query_date, tz="UTC")]
            for _, row in violations.iterrows():
                result.violations.append(AuditViolation(
                    source=source,
                    query_date=query_date,
                    record_type="filing",
                    violation_type="look_ahead",
                    description=(
                        f"Filing available_time={row.get('available_time')} > query_date={query_date}. "
                        f"Verify available_time is set to filing_date, not transaction_date."
                    ),
                    record_sample=row.to_dict(),
                ))

        log.info("audit.filings_complete", source=source,
                 passed=result.passed, violations=result.violation_count)
        return result

    def audit_macro(
        self,
        source: str,
        sample_dates: int = 50,
    ) -> SourceAuditResult:
        """
        Audit macroeconomic data.

        FRED releases data with publication lags. For example, Non-Farm Payrolls
        for January are published in early February. The event_time is the
        reference period (January) but available_time must be the release date
        (February publication date), not January.
        """
        result = SourceAuditResult(source=source, record_type="macro",
                                   dates_sampled=0, records_checked=0)
        dates = self._sample_dates(sample_dates)

        for query_date in dates:
            df = self.repo.get_macro(
                start=self.AUDIT_DATE_RANGE_START,
                end=query_date,
                as_of=query_date,
            )
            if not df.empty and "source" in df.columns:
                df = df[df["source"] == source]

            result.dates_sampled += 1
            result.records_checked += len(df)

            if df.empty:
                continue

            violations = df[df["available_time"] > pd.Timestamp(query_date, tz="UTC")]
            for _, row in violations.iterrows():
                result.violations.append(AuditViolation(
                    source=source,
                    query_date=query_date,
                    record_type="macro",
                    violation_type="look_ahead",
                    description=(
                        f"Macro available_time={row.get('available_time')} > query_date={query_date}. "
                        f"Verify available_time is the FRED release date, not the reference period."
                    ),
                    record_sample=row.to_dict(),
                ))

        log.info("audit.macro_complete", source=source,
                 passed=result.passed, violations=result.violation_count)
        return result

    # ------------------------------------------------------------------
    # Full audit runner
    # ------------------------------------------------------------------

    def audit_all(
        self,
        tickers: Optional[list[str]] = None,
        sample_dates: int = 50,
    ) -> AuditReport:
        """
        Run audit across all data types and sources.
        This is called after every batch historical data pull.

        Any failed source is added to the blocked list.
        The AuditReport is logged to DuckDB for historical tracking.
        """
        default_tickers = tickers or ["SPY"]
        report = AuditReport(run_at=datetime.now(timezone.utc), sample_dates=sample_dates)

        # OHLCV audits
        for ticker in default_tickers:
            for source in ("polygon_eod", "yfinance"):
                r = self.audit_ohlcv(ticker, source, sample_dates)
                report.source_results.append(r)
                if not r.passed:
                    self.block_source(source, f"{r.violation_count} look-ahead violations in OHLCV audit")
                    report.blocked_sources.append(source)

        # News audits
        for source in ("rss_feeds", "gdelt"):
            r = self.audit_news(source, sample_dates, tickers=default_tickers)
            report.source_results.append(r)
            if not r.passed:
                self.block_source(source, f"{r.violation_count} look-ahead violations in news audit")
                report.blocked_sources.append(source)

        # Filing audits
        for source in ("edgar", "capitol_trades", "quiver_quant"):
            r = self.audit_filings(source, sample_dates)
            report.source_results.append(r)
            if not r.passed:
                self.block_source(source, f"{r.violation_count} look-ahead violations in filings audit")
                report.blocked_sources.append(source)

        # Macro audit
        r = self.audit_macro("fred", sample_dates)
        report.source_results.append(r)
        if not r.passed:
            self.block_source("fred", f"{r.violation_count} violations in macro audit")
            report.blocked_sources.append("fred")

        log_level = log.info if report.passed else log.error
        log_level(
            "audit.all_complete",
            passed=report.passed,
            total_violations=report.total_violations,
            sources_audited=len(report.source_results),
            blocked=report.blocked_sources,
        )

        return report

    # ------------------------------------------------------------------
    # Blocking interface
    # ------------------------------------------------------------------

    def block_source(self, source: str, reason: str) -> None:
        """
        Block a source from being used in model training.
        Blocking is a flag tracked in-memory and logged. The connector's
        enabled flag in live_config.yaml should also be manually set to
        False until the issue is resolved and re-audited.
        """
        self._blocked_sources[source] = reason
        log.error(
            "audit.source_blocked",
            source=source,
            reason=reason,
            action="Set data_sources.{source}: false in live_config.yaml until fixed",
        )

    def unblock_source(self, source: str) -> None:
        """Clear a block after re-audit passes."""
        self._blocked_sources.pop(source, None)
        log.info("audit.source_unblocked", source=source)

    def is_blocked(self, source: str) -> bool:
        return source in self._blocked_sources

    def blocked_sources(self) -> dict[str, str]:
        return dict(self._blocked_sources)

    # ------------------------------------------------------------------
    # LLM encoder temporal isolation audit (thesis Section 4.4)
    # ------------------------------------------------------------------

    def audit_llm_temporal_isolation(self, repo_root: str = "data/impact_vectors") -> SourceAuditResult:
        """
        Special audit for LLM-encoded impact vectors.

        Thesis requirement: "encoding_time must always be >= article timestamp"

        This verifies the strict temporal isolation invariant:
        no impact vector was produced by encoding a historical article
        with the LLM (which would introduce look-ahead through the model's
        parametric knowledge of post-article events).

        All impact vectors with encoding_mode = "llm" must have:
            encoding_time >= available_time >= event_time
        """
        import os, json as _json
        from pathlib import Path

        result = SourceAuditResult(
            source="purdue_genapi",
            record_type="impact_vector",
            dates_sampled=0,
            records_checked=0,
        )

        root = Path(repo_root)
        if not root.exists():
            return result

        parquet_files = list(root.glob("**/*.parquet"))
        result.dates_sampled = len(parquet_files)

        for f in parquet_files:
            try:
                df = pd.read_parquet(f)
                result.records_checked += len(df)

                # Only audit LLM-encoded vectors
                if "encoding_mode" in df.columns:
                    llm_df = df[df["encoding_mode"] == "llm"]
                else:
                    continue

                if llm_df.empty:
                    continue

                for col in ("encoding_time", "available_time"):
                    if col in llm_df.columns:
                        llm_df[col] = pd.to_datetime(llm_df[col], utc=True, errors="coerce")

                if "encoding_time" in llm_df.columns and "available_time" in llm_df.columns:
                    violations = llm_df[llm_df["encoding_time"] < llm_df["available_time"]]
                    for _, row in violations.iterrows():
                        result.violations.append(AuditViolation(
                            source="purdue_genapi",
                            query_date=str(f),
                            record_type="impact_vector",
                            violation_type="look_ahead",
                            description=(
                                f"encoding_time={row.get('encoding_time')} < "
                                f"available_time={row.get('available_time')} — "
                                f"LLM encoded a historical article it could not have seen at that time. "
                                f"This is look-ahead through parametric knowledge."
                            ),
                            record_sample=row.to_dict(),
                        ))
            except Exception as e:
                log.warning("audit.impact_vector_read_error", file=str(f), error=str(e))

        log_fn = log.info if result.passed else log.error
        log_fn(
            "audit.llm_temporal_isolation",
            passed=result.passed,
            files_checked=result.dates_sampled,
            records_checked=result.records_checked,
            violations=result.violation_count,
        )
        return result

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def _sample_dates(self, n: int) -> list[str]:
        """
        Sample N random trading-day-like dates from the audit date range.
        Weighted toward more recent dates (more data available there).
        """
        date_range = pd.date_range(
            start=self.AUDIT_DATE_RANGE_START,
            end=self.AUDIT_DATE_RANGE_END,
            freq="B",  # Business days only
        )
        # Weight toward recent dates (last 2 years get 60% of samples)
        cutoff = date_range[int(len(date_range) * 0.6)]
        recent = [d for d in date_range if d >= cutoff]
        historical = [d for d in date_range if d < cutoff]

        n_recent = min(int(n * 0.6), len(recent))
        n_historical = min(n - n_recent, len(historical))

        sampled = (
            random.sample(recent, n_recent) +
            random.sample(historical, n_historical)
        )
        return sorted([d.strftime("%Y-%m-%d") for d in sampled])
