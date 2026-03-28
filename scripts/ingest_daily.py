"""
scripts/ingest_daily.py
=======================
Argus Phase 1 — Daily Ingestion Orchestrator

Runs the full daily ingestion cycle in the correct order:
    1. Price data (Polygon EOD, yfinance fallback)
    2. News (RSS feeds, GDELT)
    3. Macro (FRED — batch weekly, not daily, but check for updates)
    4. Filings (EDGAR Form 4 and 8-K)
    5. Social (StockTwits, Reddit)
    6. Congressional (Capitol Trades, Quiver Quant)
    7. Alternative (USASpending, Google Trends)

After ingestion, runs the point-in-time audit on the newly ingested data.
Any audit failure logs an error and blocks the affected source.

Run (typically scheduled after market close):
    python scripts/ingest_daily.py
    python scripts/ingest_daily.py --tickers SPY AAPL NVDA MSFT  --since 2024-01-01
    python scripts/ingest_daily.py --dry-run  # Log what would run, don't fetch

Usage:
    python scripts/ingest_daily.py [--tickers T1 T2 ...] [--since YYYY-MM-DD] [--dry-run]
"""

import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from dotenv import load_dotenv
load_dotenv()

from meter.usage_meter import UsageMeter
from data.repository import MarketRepository
from data.audit import PointInTimeAuditor
from data.connectors import (
    PolygonEODConnector, YFinanceFallbackConnector,
    FREDConnector, EDGARConnector, RSSFeedConnector,
    GDELTConnector, StockTwitsConnector, RedditConnector,
    CapitolTradesConnector, QuiverQuantConnector,
    USASpendingConnector, GoogleTrendsConnector,
)
from observability.logger import init_logging, get_logger, set_trace_id, flush_logs

log = get_logger(__name__)


def build_connectors(meter: UsageMeter, config: dict) -> dict:
    """Instantiate all connectors, reading enabled state from config."""
    ds = config.get("data_sources", {})
    return {
        "polygon":        PolygonEODConnector(meter, enabled=ds.get("polygon_eod", False)),
        "yfinance":       YFinanceFallbackConnector(meter, enabled=ds.get("yfinance", False)),
        "fred":           FREDConnector(meter, enabled=ds.get("fred", False)),
        "edgar":          EDGARConnector(meter, enabled=ds.get("edgar", False)),
        "rss":            RSSFeedConnector(meter, enabled=ds.get("rss_feeds", False)),
        "gdelt":          GDELTConnector(meter, enabled=ds.get("gdelt", False)),
        "stocktwits":     StockTwitsConnector(meter, enabled=ds.get("stocktwits", False)),
        "reddit":         RedditConnector(meter, enabled=ds.get("reddit", False)),
        "capitol_trades": CapitolTradesConnector(meter, enabled=ds.get("capitol_trades", False)),
        "quiver":         QuiverQuantConnector(meter, enabled=ds.get("quiver_quant", False)),
        "usaspending":    USASpendingConnector(meter, enabled=ds.get("usaspending", False)),
        "google_trends":  GoogleTrendsConnector(meter, enabled=ds.get("google_trends", False)),
    }


def load_live_config() -> dict:
    import yaml
    cfg_path = ROOT / "config" / "live_config.yaml"
    if cfg_path.exists():
        with open(cfg_path) as f:
            return yaml.safe_load(f) or {}
    return {}


def run_ingestion(
    tickers: list[str],
    since: str,
    end: str,
    dry_run: bool = False,
) -> dict:
    """
    Execute a full ingestion cycle.

    Returns a summary dict with record counts per source and any audit failures.
    """
    trace_id = set_trace_id()
    log.info("ingestion.started", trace_id=trace_id, tickers=tickers, since=since, dry_run=dry_run)

    config = load_live_config()
    meter = UsageMeter()
    repo  = MarketRepository()
    connectors = build_connectors(meter, config)
    summary: dict = {"records_by_source": {}, "audit_violations": [], "errors": []}

    if dry_run:
        log.info("ingestion.dry_run", enabled_sources=[
            k for k, v in connectors.items() if v.enabled
        ])
        return summary

    # ---------------------------------------------------------------
    # 1. Price data
    # ---------------------------------------------------------------
    for ticker in tickers:
        for name, connector in [("polygon", connectors["polygon"]), ("yfinance", connectors["yfinance"])]:
            if not connector.enabled:
                continue
            try:
                records = connector.fetch_safe(ticker=ticker, start=since, end=end)
                if records:
                    repo.write_records(records)
                    summary["records_by_source"][name] = (
                        summary["records_by_source"].get(name, 0) + len(records)
                    )
                    break  # Got price data; don't use fallback if primary succeeded
            except Exception as e:
                summary["errors"].append({"source": name, "ticker": ticker, "error": str(e)})

    # ---------------------------------------------------------------
    # 2. News
    # ---------------------------------------------------------------
    if connectors["rss"].enabled:
        records = connectors["rss"].fetch_safe()
        if records:
            repo.write_records(records)
            summary["records_by_source"]["rss"] = len(records)

    if connectors["gdelt"].enabled:
        records = connectors["gdelt"].fetch_safe()
        if records:
            repo.write_records(records)
            summary["records_by_source"]["gdelt"] = len(records)

    # ---------------------------------------------------------------
    # 3. Macro (FRED)
    # ---------------------------------------------------------------
    if connectors["fred"].enabled:
        records = connectors["fred"].fetch_safe(start=since, end=end)
        if records:
            repo.write_records(records)
            summary["records_by_source"]["fred"] = len(records)

    # ---------------------------------------------------------------
    # 4. SEC Filings
    # ---------------------------------------------------------------
    if connectors["edgar"].enabled:
        for ticker in tickers:
            for form_type in ("4", "8-K"):
                records = connectors["edgar"].fetch_safe(
                    ticker=ticker, form_type=form_type, start=since, end=end
                )
                if records:
                    repo.write_records(records)
                    summary["records_by_source"]["edgar"] = (
                        summary["records_by_source"].get("edgar", 0) + len(records)
                    )

    # ---------------------------------------------------------------
    # 5. Social
    # ---------------------------------------------------------------
    if connectors["stocktwits"].enabled:
        records = connectors["stocktwits"].fetch_safe(
            tickers=tickers  # Type issue intentional — fetch_watchlist_sentiment
        )
        if records:
            repo.write_records(records)
            summary["records_by_source"]["stocktwits"] = len(records)

    if connectors["reddit"].enabled:
        for sub in ["wallstreetbets", "stocks", "investing"]:
            records = connectors["reddit"].fetch_safe(
                subreddit=sub, ticker_filter=tickers
            )
            if records:
                repo.write_records(records)
                summary["records_by_source"]["reddit"] = (
                    summary["records_by_source"].get("reddit", 0) + len(records)
                )

    # ---------------------------------------------------------------
    # 6. Congressional / Insider
    # ---------------------------------------------------------------
    for ticker in tickers:
        if connectors["capitol_trades"].enabled:
            records = connectors["capitol_trades"].fetch_safe(
                ticker=ticker, start=since, end=end
            )
            if records:
                repo.write_records(records)
                summary["records_by_source"]["capitol_trades"] = (
                    summary["records_by_source"].get("capitol_trades", 0) + len(records)
                )

        if connectors["quiver"].enabled:
            records = connectors["quiver"].fetch_safe(ticker=ticker)
            if records:
                repo.write_records(records)
                summary["records_by_source"]["quiver"] = (
                    summary["records_by_source"].get("quiver", 0) + len(records)
                )

    # ---------------------------------------------------------------
    # 7. Alternative
    # ---------------------------------------------------------------
    if connectors["google_trends"].enabled:
        records = connectors["google_trends"].fetch_safe(keywords=tickers)
        if records:
            repo.write_records(records)
            summary["records_by_source"]["google_trends"] = len(records)

    # ---------------------------------------------------------------
    # Point-in-time audit on freshly ingested data
    # ---------------------------------------------------------------
    log.info("ingestion.running_audit")
    auditor = PointInTimeAuditor(repo)
    audit_report = auditor.audit_all(tickers=tickers, sample_dates=10)

    if not audit_report.passed:
        log.error(
            "ingestion.audit_failed",
            violations=audit_report.total_violations,
            blocked=audit_report.blocked_sources,
        )
        summary["audit_violations"] = [
            {"source": r.source, "violations": r.violation_count}
            for r in audit_report.source_results if not r.passed
        ]
    else:
        log.info("ingestion.audit_passed", sources_checked=len(audit_report.source_results))

    total = sum(summary["records_by_source"].values())
    log.info(
        "ingestion.complete",
        total_records=total,
        by_source=summary["records_by_source"],
        errors=len(summary["errors"]),
        audit_passed=audit_report.passed,
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description="Argus daily ingestion runner")
    parser.add_argument("--tickers", nargs="+", default=["SPY"],
                        help="Ticker symbols to ingest")
    parser.add_argument("--since", default=None,
                        help="Start date YYYY-MM-DD (defaults to 60 days ago)")
    parser.add_argument("--end", default=None,
                        help="End date YYYY-MM-DD (defaults to today)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would run without fetching data")
    args = parser.parse_args()

    sink = init_logging()

    from datetime import timedelta
    today = datetime.now(timezone.utc)
    since = args.since or (today - timedelta(days=60)).strftime("%Y-%m-%d")
    end   = args.end   or today.strftime("%Y-%m-%d")

    try:
        summary = run_ingestion(
            tickers=args.tickers,
            since=since,
            end=end,
            dry_run=args.dry_run,
        )
        print("\nIngestion Summary:")
        for source, count in summary["records_by_source"].items():
            print(f"  {source:20s}: {count:,} records")
        if summary["audit_violations"]:
            print("\nAudit Violations:")
            for v in summary["audit_violations"]:
                print(f"  {v['source']}: {v['violations']} violations")
        if summary["errors"]:
            print(f"\nErrors: {len(summary['errors'])}")
    finally:
        flush_logs()


if __name__ == "__main__":
    main()
