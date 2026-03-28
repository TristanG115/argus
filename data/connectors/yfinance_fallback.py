"""
data/connectors/yfinance_fallback.py
=====================================
Argus Phase 1 — yfinance Fallback Connector

TRAINING DATA ONLY. NEVER USE FOR LIVE INFERENCE.

yfinance is an unofficial Yahoo Finance scraper with no published rate limit
and known reliability issues. It is used ONLY as a fallback for historical
price data when Polygon.io is unavailable or budget-exhausted.

The UsageMeter degrades to this source automatically when polygon_eod
hits its degrade_threshold. The fallback routing is declared in budget.yaml:
    polygon_eod.fallback: yfinance

Available_time note:
    Same logic as Polygon: next business day midnight UTC.
    yfinance returns historical EOD data — it was never available intraday.
"""

import os
from datetime import datetime, timezone
from typing import Optional

import pandas as pd

from data.connectors.base import BaseConnector, ConnectorError, DataRecord


class YFinanceFallbackConnector(BaseConnector):
    """
    yfinance fallback for historical OHLCV data.

    IMPORTANT: Only use for model training historical data pulls.
               Never call this for live inference or Sentinel signals.
    """

    SOURCE_NAME = "yfinance"

    def __init__(self, meter, enabled: bool = True):
        super().__init__(meter, enabled)

    def fetch(
        self,
        ticker: str,
        start: str,
        end: str,
        interval: str = "1d",
    ) -> list[DataRecord]:
        """
        Fetch OHLCV data via yfinance.

        Note: We call _request() with a synthetic URL to trigger the UsageMeter
        gate. The actual yfinance call is made separately since yfinance uses
        its own HTTP session, not httpx. The meter records the intent.
        """
        try:
            import yfinance as yf
        except ImportError:
            raise ConnectorError("yfinance not installed — pip install yfinance")

        # Trigger UsageMeter gate before calling yfinance
        from meter.usage_meter import Decision
        decision = self.meter.request(self.SOURCE_NAME, "ohlcv_daily")
        if decision.value == "BLOCK":
            raise ConnectorError("yfinance budget exhausted")
        if decision.value == "DEGRADE":
            raise ConnectorError("yfinance degraded — no further fallback available")

        import time
        start_time = time.perf_counter()
        try:
            ticker_obj = yf.Ticker(ticker)
            df_raw = ticker_obj.history(
                start=start,
                end=end,
                interval=interval,
                auto_adjust=True,
                back_adjust=False,
            )
            latency_ms = (time.perf_counter() - start_time) * 1000
            self.meter.record_result(self.SOURCE_NAME, "ohlcv_daily", success=True, latency_ms=latency_ms)
        except Exception as e:
            latency_ms = (time.perf_counter() - start_time) * 1000
            self.meter.record_result(self.SOURCE_NAME, "ohlcv_daily", success=False, latency_ms=latency_ms)
            raise ConnectorError(f"yfinance fetch failed for {ticker}: {e}")

        if df_raw.empty:
            self.log.warning("yfinance.empty_response", ticker=ticker, start=start, end=end)
            return []

        records = []
        for ts, row in df_raw.iterrows():
            event_dt = pd.Timestamp(ts).to_pydatetime()
            if event_dt.tzinfo is None:
                event_dt = event_dt.replace(tzinfo=timezone.utc)
            else:
                event_dt = event_dt.astimezone(timezone.utc)

            avail_dt = self._next_business_day_midnight(event_dt)

            records.append(DataRecord(
                source=self.SOURCE_NAME,
                record_type="ohlcv",
                ticker=ticker,
                event_time=event_dt,
                available_time=avail_dt,
                raw_id=f"yfinance_{ticker}_{event_dt.date()}",
                payload={
                    "open":           float(row.get("Open", 0)),
                    "high":           float(row.get("High", 0)),
                    "low":            float(row.get("Low", 0)),
                    "close":          float(row.get("Close", 0)),
                    "volume":         float(row.get("Volume", 0)),
                    "vwap":           None,
                    "adjusted_close": float(row.get("Close", 0)),  # auto_adjust=True
                    "trade_count":    None,
                },
            ))

        self.log.info(
            "yfinance.fetch_complete",
            ticker=ticker, start=start, end=end,
            records=len(records),
            warning="TRAINING DATA ONLY",
        )
        return records

    @staticmethod
    def _next_business_day_midnight(dt: datetime) -> datetime:
        next_day = pd.Timestamp(dt) + pd.offsets.BDay(1)
        return next_day.normalize().to_pydatetime().replace(tzinfo=timezone.utc)
