"""
data/connectors/polygon.py
==========================
Argus Phase 1 — Polygon.io Connector (EOD Free Tier)

Free tier: 5 req/min, EOD data only, no WebSocket, no options chain.
Optional Starter ($29/mo): real-time WebSocket for Sentinel live mode.

All calls are metered through UsageMeter source "polygon_eod".
Fallback source: yfinance (for training data only).

Available_time note:
    Polygon EOD data is published after market close (~6-8pm ET).
    We set available_time = event_date + 1 business day at 00:00 UTC,
    which is conservative and safe. This ensures the model never uses
    "today's" close to predict "today's" intraday price.
"""

import os
from datetime import date, datetime, timezone
from typing import Optional

import pandas as pd

from data.connectors.base import BaseConnector, ConnectorError, DataRecord

POLYGON_BASE = "https://api.polygon.io"


class PolygonEODConnector(BaseConnector):
    """
    Fetches end-of-day OHLCV data from Polygon.io free tier.

    Parameters
    ----------
    meter : UsageMeter
    api_key : str, optional
        Falls back to POLYGON_API_KEY env var.
    """

    SOURCE_NAME = "polygon_eod"

    def __init__(self, meter, api_key: Optional[str] = None, enabled: bool = True):
        super().__init__(meter, enabled)
        self.api_key = api_key or os.getenv("POLYGON_API_KEY", "")
        if not self.api_key:
            self.log.warning(
                "polygon.no_api_key",
                msg="POLYGON_API_KEY not set — connector will fail on actual calls",
            )

    def fetch(
        self,
        ticker: str,
        start: str,
        end: str,
        timespan: str = "day",
        adjusted: bool = True,
    ) -> list[DataRecord]:
        """
        Fetch aggregate OHLCV bars for a ticker.

        Parameters
        ----------
        ticker : str   e.g. "SPY"
        start  : str   YYYY-MM-DD
        end    : str   YYYY-MM-DD
        """
        if not self.api_key:
            raise ConnectorError("POLYGON_API_KEY not configured")

        url = (
            f"{POLYGON_BASE}/v2/aggs/ticker/{ticker}/range/1/{timespan}/{start}/{end}"
        )
        params = {
            "adjusted": str(adjusted).lower(),
            "sort": "asc",
            "limit": 50000,
            "apiKey": self.api_key,
        }

        resp = self._request(url, call_type="ohlcv_daily", params=params)

        if resp.status_code == 403:
            raise ConnectorError(
                f"Polygon.io 403 — check API key or tier. "
                f"Options/real-time requires Starter tier."
            )
        if resp.status_code != 200:
            raise ConnectorError(f"Polygon.io {resp.status_code}: {resp.text[:200]}")

        data = resp.json()
        if data.get("status") not in ("OK", "DELAYED"):
            raise ConnectorError(f"Polygon.io non-OK status: {data.get('status')}")

        results = data.get("results", [])
        records = []

        for bar in results:
            # t is epoch milliseconds in Polygon API
            event_dt = datetime.fromtimestamp(bar["t"] / 1000, tz=timezone.utc)

            # available_time: next business day midnight UTC (conservative)
            # Polygon EOD data is available after market close, not intraday.
            avail_dt = self._next_business_day_midnight(event_dt)

            records.append(DataRecord(
                source=self.SOURCE_NAME,
                record_type="ohlcv",
                ticker=ticker,
                event_time=event_dt,
                available_time=avail_dt,
                raw_id=f"polygon_eod_{ticker}_{event_dt.date()}",
                payload={
                    "open":           bar.get("o"),
                    "high":           bar.get("h"),
                    "low":            bar.get("l"),
                    "close":          bar.get("c"),
                    "volume":         bar.get("v"),
                    "vwap":           bar.get("vw"),
                    "adjusted_close": bar.get("c"),  # Already adjusted if adjusted=True
                    "trade_count":    bar.get("n"),
                },
            ))

        self.log.info(
            "polygon.fetch_complete",
            ticker=ticker, start=start, end=end,
            records=len(records),
        )
        return records

    def fetch_ticker_details(self, ticker: str) -> dict:
        """Fetch ticker metadata (sector, market cap, etc.) for static entity features."""
        url = f"{POLYGON_BASE}/v3/reference/tickers/{ticker}"
        params = {"apiKey": self.api_key}
        resp = self._request(url, call_type="ticker_details", params=params)
        if resp.status_code != 200:
            raise ConnectorError(f"Polygon ticker details {resp.status_code}: {resp.text[:200]}")
        return resp.json().get("results", {})

    @staticmethod
    def _next_business_day_midnight(dt: datetime) -> datetime:
        """
        Returns midnight UTC of the next business day after dt.
        Used to set conservative available_time for EOD data.
        """
        next_day = pd.Timestamp(dt) + pd.offsets.BDay(1)
        return next_day.normalize().to_pydatetime().replace(tzinfo=timezone.utc)
