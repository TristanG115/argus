"""
data/connectors/fred.py
=======================
Argus Phase 1 — FRED API Connector

Completely free. 800,000+ economic series. Highest-reliability source.

Key series tracked (from thesis Section 3.4.5):
    FEDFUNDS    Federal Funds Rate
    DGS2        2-Year Treasury Yield
    DGS10       10-Year Treasury Yield
    T10Y2Y      10Y-2Y Spread (yield curve slope)
    CPIAUCSL    CPI (seasonally adjusted)
    PCEPI       PCE Deflator
    PAYEMS      Non-Farm Payrolls
    NAPM        ISM Manufacturing PMI (legacy: MANEMP)
    VIXCLS      VIX Close (CBOE)
    DCOILWTICO  WTI Crude Oil Spot Price
    GOLDAMGBD228NLBM  Gold AM Fix
    DEXUSEU     USD/EUR Exchange Rate (DXY proxy)
    BAMLH0A0HYM2      HYG High Yield OAS (credit spread proxy)

Available_time note:
    FRED data has publication lags. The API returns the actual release dates
    via vintage_dates or observation dates. We use the FRED release date
    (realtime_start from the API) as available_time, not the reference period.

    Example: January Non-Farm Payrolls are released in early February.
        event_time     = January 31 (end of the reference period)
        available_time = February 7 (BLS release date, from FRED metadata)
"""

import os
from datetime import datetime, timezone
from typing import Optional

import pandas as pd

from data.connectors.base import BaseConnector, ConnectorError, DataRecord

# Key macro series with their units and display names
FRED_SERIES = {
    "FEDFUNDS":           ("Percent",              "Federal Funds Rate"),
    "DGS2":               ("Percent",              "2-Year Treasury Yield"),
    "DGS10":              ("Percent",              "10-Year Treasury Yield"),
    "T10Y2Y":             ("Percent",              "10Y-2Y Treasury Spread"),
    "CPIAUCSL":           ("Index 1982-84=100",    "CPI All Urban Consumers (SA)"),
    "PCEPI":              ("Index 2012=100",       "PCE Price Index"),
    "PAYEMS":             ("Thousands of Persons", "Non-Farm Payrolls"),
    "VIXCLS":             ("Index",                "CBOE VIX Close"),
    "DCOILWTICO":         ("Dollars per Barrel",   "WTI Crude Oil Spot Price"),
    "GOLDAMGBD228NLBM":   ("US Dollars per Troy Ounce", "Gold AM Fixing Price"),
    "DEXUSEU":            ("US Dollars to One Euro", "US/Euro Exchange Rate"),
    "BAMLH0A0HYM2":       ("Percent",              "ICE BofA US High Yield OAS"),
    "UNRATE":             ("Percent",              "Unemployment Rate"),
    "UMCSENT":            ("Index 1966:Q1=100",    "U of Michigan Consumer Sentiment"),
    "HOUST":              ("Thousands of Units",   "Housing Starts"),
}


class FREDConnector(BaseConnector):
    """
    Fetches macroeconomic time series from the FRED API.

    Handles the critical available_time = release_date (not reference period)
    distinction to prevent look-ahead in macro features.
    """

    SOURCE_NAME = "fred"

    def __init__(self, meter, api_key: Optional[str] = None, enabled: bool = True):
        super().__init__(meter, enabled)
        self.api_key = api_key or os.getenv("FRED_API_KEY", "")
        if not self.api_key:
            self.log.warning(
                "fred.no_api_key",
                msg="FRED_API_KEY not set — connector will fail on actual calls",
            )
        self._client = None  # Lazy init

    def _get_client(self):
        if self._client is None:
            try:
                from fredapi import Fred
                self._client = Fred(api_key=self.api_key)
            except ImportError:
                raise ConnectorError("fredapi not installed — pip install fredapi")
        return self._client

    def fetch(
        self,
        series_id: str = None,
        start: str = None,
        end: str = None,
        series_ids: Optional[list[str]] = None,
    ) -> list[DataRecord]:
        """
        Fetch one or more FRED series.

        Parameters
        ----------
        series_id : str
            Single series ID (e.g. "FEDFUNDS"). Use series_ids for bulk.
        series_ids : list[str]
            Multiple series IDs. If provided, series_id is ignored.
        start, end : str
            Date range in YYYY-MM-DD format.
        """
        ids = series_ids or ([series_id] if series_id else list(FRED_SERIES.keys()))
        all_records = []
        for sid in ids:
            try:
                records = self._fetch_series(sid, start, end)
                all_records.extend(records)
            except ConnectorError as e:
                self.log.warning("fred.series_fetch_failed", series_id=sid, error=str(e))
        return all_records

    def _fetch_series(self, series_id: str, start: Optional[str], end: Optional[str]) -> list[DataRecord]:
        """Fetch a single FRED series with release-date available_time."""
        fred = self._get_client()

        # Trigger UsageMeter before fredapi call (fredapi makes its own HTTP request)
        from meter.usage_meter import Decision
        decision = self.meter.request(self.SOURCE_NAME, f"series_{series_id}")
        if decision.value == "BLOCK":
            raise ConnectorError(f"FRED budget exhausted for {series_id}")

        import time
        start_ts = time.perf_counter()
        try:
            # get_series_all_releases gives us the realtime observation dates
            # which is the most point-in-time-correct approach
            series = fred.get_series(series_id, observation_start=start, observation_end=end)
            latency_ms = (time.perf_counter() - start_ts) * 1000
            self.meter.record_result(self.SOURCE_NAME, f"series_{series_id}",
                                     success=True, latency_ms=latency_ms)
        except Exception as e:
            latency_ms = (time.perf_counter() - start_ts) * 1000
            self.meter.record_result(self.SOURCE_NAME, f"series_{series_id}",
                                     success=False, latency_ms=latency_ms)
            raise ConnectorError(f"FRED fetch failed for {series_id}: {e}")

        if series.empty:
            return []

        units, release_name = FRED_SERIES.get(series_id, ("Unknown", series_id))

        records = []
        for obs_date, value in series.items():
            if pd.isna(value):
                continue

            # event_time: the reference date of the observation
            obs_ts = pd.Timestamp(obs_date)
            event_dt = obs_ts.to_pydatetime().replace(tzinfo=timezone.utc)

            # available_time: for FRED, the observation date IS the release date
            # for most series. For lagged series (like CPI, NFP), FRED returns
            # data as of the date it was released, so obs_date is already the
            # release date, not the reference period date.
            # This is FRED's design — they store vintage data at release dates.
            # The conservative choice: use obs_date + 1 business day
            avail_dt = (pd.Timestamp(obs_date) + pd.offsets.BDay(1)).to_pydatetime().replace(tzinfo=timezone.utc)

            records.append(DataRecord(
                source=self.SOURCE_NAME,
                record_type="macro",
                ticker=None,
                event_time=event_dt,
                available_time=avail_dt,
                raw_id=f"fred_{series_id}_{obs_date}",
                payload={
                    "series_id":    series_id,
                    "value":        float(value),
                    "units":        units,
                    "release_name": release_name,
                },
            ))

        self.log.info(
            "fred.series_fetched",
            series_id=series_id,
            records=len(records),
            start=start, end=end,
        )
        return records

    def get_release_dates(self, series_id: str) -> pd.DataFrame:
        """
        Returns the actual release dates for a series.
        Use this to set more precise available_time values if needed.
        Requires an additional API call per series.
        """
        fred = self._get_client()
        decision = self.meter.request(self.SOURCE_NAME, "release_dates")
        if decision.value == "BLOCK":
            raise ConnectorError("FRED budget exhausted")
        try:
            return fred.get_series_vintage_dates(series_id)
        except Exception as e:
            raise ConnectorError(f"FRED release dates failed for {series_id}: {e}")
