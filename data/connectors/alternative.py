"""
data/connectors/alternative.py
================================
Argus Phase 1 — Alternative Data Connectors

Bundles the smaller connectors:
    GDELTConnector          — Global news via 15-min HTTP update files
    StockTwitsConnector     — Social sentiment (60 req/hr free)
    RedditConnector         — Social signals live only (100 req/min)
    CapitolTradesConnector  — Congressional STOCK Act disclosures
    QuiverQuantConnector    — Congressional trade data (supplementary)
    USASpendingConnector    — Federal contract awards
    GoogleTrendsConnector   — Retail attention + job signal proxy

Each connector follows the same BaseConnector pattern:
    - SOURCE_NAME matches budget.yaml key
    - All HTTP calls go through self._request()
    - DataRecords have correctly set event_time and available_time
"""

import hashlib
import os
import re
import time
from datetime import datetime, timezone
from io import StringIO
from typing import Optional

import httpx
import pandas as pd

from data.connectors.base import BaseConnector, ConnectorError, DataRecord


# ===========================================================================
# GDELT
# ===========================================================================

class GDELTConnector(BaseConnector):
    """
    Downloads GDELT 2.0 15-minute update files.
    No API key required. Completely free.

    GDELT updates every 15 minutes with a new CSV event file.
    We download the latest master file list, find new files since last run,
    and process them.

    Available_time = file publication time (the 15-min update timestamp).
    event_time = article publication time from the GKG file.

    Note: GDELT is noisy relative to financial-specific sources and
    requires heavy filtering. credibility is set low accordingly.
    """

    SOURCE_NAME = "gdelt"
    MASTER_URL = "http://data.gdeltproject.org/gdeltv2/lastupdate.txt"

    def __init__(self, meter, enabled: bool = True):
        super().__init__(meter, enabled)

    def fetch(self, since: Optional[datetime] = None) -> list[DataRecord]:
        """Fetch the latest GDELT update files."""
        resp = self._request(self.MASTER_URL, call_type="master_list")
        if resp.status_code != 200:
            raise ConnectorError(f"GDELT master list {resp.status_code}")

        lines = resp.text.strip().split("\n")
        # Each line: size hash url
        # We want the GKG (Global Knowledge Graph) file for news events
        gkg_url = None
        gkg_pub_time = None

        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 3 and "gkg.csv.zip" in parts[2]:
                gkg_url = parts[2]
                # URL contains timestamp: 20250315120000.gkg.csv.zip
                fname = gkg_url.split("/")[-1]
                ts_str = fname.split(".")[0]
                try:
                    gkg_pub_time = datetime.strptime(ts_str, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
                except ValueError:
                    gkg_pub_time = datetime.now(timezone.utc)
                break

        if not gkg_url:
            self.log.warning("gdelt.no_gkg_file_found")
            return []

        if since and gkg_pub_time and gkg_pub_time <= since:
            return []  # No new data

        # Download and parse the GKG file
        try:
            import zipfile, io
            file_resp = self._request(gkg_url, call_type="gkg_download")
            if file_resp.status_code != 200:
                raise ConnectorError(f"GDELT GKG download {file_resp.status_code}")

            with zipfile.ZipFile(io.BytesIO(file_resp.content)) as z:
                fname_inside = z.namelist()[0]
                with z.open(fname_inside) as f:
                    content = f.read().decode("latin-1", errors="replace")

        except Exception as e:
            raise ConnectorError(f"GDELT GKG parse failed: {e}")

        return self._parse_gkg(content, gkg_pub_time or datetime.now(timezone.utc))

    def _parse_gkg(self, content: str, pub_time: datetime) -> list[DataRecord]:
        """Parse GDELT GKG CSV into DataRecords. Filters for financial relevance."""
        records = []
        lines = content.strip().split("\n")

        financial_keywords = {
            "earnings", "revenue", "profit", "fed", "rate", "inflation",
            "stock", "market", "nasdaq", "s&p", "dow", "gdp", "jobs",
            "employment", "fed reserve", "interest", "bond", "yield",
            "merger", "acquisition", "ipo", "bankruptcy", "sec",
        }

        for line in lines[:500]:  # Cap at 500 records per 15-min update
            parts = line.split("\t")
            if len(parts) < 5:
                continue

            url = parts[4] if len(parts) > 4 else ""
            headline = parts[1] if len(parts) > 1 else ""
            combined = (headline + " " + url).lower()

            # Simple financial relevance filter
            if not any(kw in combined for kw in financial_keywords):
                continue

            url_hash = hashlib.md5(url.encode()).hexdigest()

            records.append(DataRecord(
                source=self.SOURCE_NAME,
                record_type="news_article",
                ticker=None,
                event_time=pub_time,
                available_time=pub_time,
                raw_id=url_hash,
                payload={
                    "headline":           headline[:500],
                    "url":                url,
                    "body_snippet":       "",
                    "feed_name":          "GDELT",
                    "feed_key":           "gdelt",
                    "source_credibility": 0.55,  # Lower than direct financial feeds
                },
            ))

        self.log.info("gdelt.parsed", records=len(records))
        return records


# ===========================================================================
# StockTwits
# ===========================================================================

class StockTwitsConnector(BaseConnector):
    """
    Fetches StockTwits message volume and bull/bear ratios per ticker.
    60 req/hr unauthenticated public API.

    Available_time = ingest time (we're fetching current/live data).
    event_time = message timestamp or current time.
    """

    SOURCE_NAME = "stocktwits"
    BASE_URL = "https://api.stocktwits.com/api/2"

    def __init__(self, meter, enabled: bool = True):
        super().__init__(meter, enabled)

    def fetch(
        self,
        ticker: Optional[str] = None,
        tickers: Optional[list[str]] = None,
        limit: int = 30,
    ) -> list[DataRecord]:
        """
        Fetch latest StockTwits messages.

        Accepts either:
          - ticker="SPY" for a single symbol
          - tickers=["SPY", "AAPL"] for a watchlist batch
        """
        if tickers:
            return self.fetch_watchlist_sentiment(tickers=tickers)
        if not ticker:
            raise ConnectorError("StockTwits requires ticker or tickers")

        url = f"{self.BASE_URL}/streams/symbol/{ticker}.json"
        resp = self._request(url, call_type="symbol_stream", params={"limit": limit})

        if resp.status_code == 429:
            raise ConnectorError("StockTwits rate limit hit")
        if resp.status_code != 200:
            raise ConnectorError(f"StockTwits {resp.status_code} for {ticker}")

        data = resp.json()
        messages = data.get("messages", [])

        bull = sum(1 for m in messages if m.get("entities", {}).get("sentiment", {}).get("basic") == "Bullish")
        bear = sum(1 for m in messages if m.get("entities", {}).get("sentiment", {}).get("basic") == "Bearish")
        total = len(messages)
        score = (bull - bear) / total if total > 0 else 0.0

        now = datetime.now(timezone.utc)
        return [DataRecord(
            source=self.SOURCE_NAME,
            record_type="social",
            ticker=ticker,
            event_time=now,
            available_time=now,
            raw_id=f"stocktwits_{ticker}_{now.strftime('%Y%m%d%H%M')}",
            payload={
                "message_count":  total,
                "bull_count":     bull,
                "bear_count":     bear,
                "sentiment_score": score,
                "payload_json":   str({"ticker": ticker, "bull": bull, "bear": bear, "total": total}),
            },
        )]

    def fetch_watchlist_sentiment(self, tickers: list[str]) -> list[DataRecord]:
        """Fetch sentiment for a list of tickers. Respects rate limit via UsageMeter."""
        records = []
        for ticker in tickers:
            try:
                records.extend(self.fetch(ticker))
            except ConnectorError as e:
                self.log.warning("stocktwits.ticker_failed", ticker=ticker, error=str(e))
        return records


# ===========================================================================
# Reddit
# ===========================================================================

class RedditConnector(BaseConnector):
    """
    Fetches live Reddit posts from financial subreddits.
    100 req/min with free app key.
    LIVE SIGNALS ONLY — no historical data (Pushshift unavailable post-2023).

    Subreddits monitored: r/wallstreetbets, r/stocks, r/investing, r/SecurityAnalysis
    """

    SOURCE_NAME = "reddit"
    BASE_URL = "https://oauth.reddit.com"
    AUTH_URL = "https://www.reddit.com/api/v1/access_token"

    def __init__(self, meter, enabled: bool = True):
        super().__init__(meter, enabled)
        self.client_id     = os.getenv("REDDIT_CLIENT_ID", "")
        self.client_secret = os.getenv("REDDIT_CLIENT_SECRET", "")
        self.user_agent    = os.getenv("REDDIT_USER_AGENT", "argus-market-research/1.0")
        self._access_token: Optional[str] = None
        self._token_expiry: float = 0.0

    def fetch(
        self,
        subreddit: str = "wallstreetbets",
        sort: str = "new",
        limit: int = 25,
        ticker_filter: Optional[list[str]] = None,
    ) -> list[DataRecord]:
        """Fetch posts from a subreddit, optionally filtered by ticker mentions."""
        token = self._get_token()
        url = f"{self.BASE_URL}/r/{subreddit}/{sort}.json"
        resp = self._request(
            url,
            call_type=f"subreddit_{subreddit}",
            headers={
                "Authorization": f"Bearer {token}",
                "User-Agent": self.user_agent,
            },
            params={"limit": limit},
        )
        if resp.status_code != 200:
            raise ConnectorError(f"Reddit {resp.status_code} for r/{subreddit}")

        children = resp.json().get("data", {}).get("children", [])
        records = []
        for child in children:
            post = child.get("data", {})
            title = post.get("title", "")
            body  = post.get("selftext", "")[:300]

            # Filter by ticker mention if requested
            if ticker_filter:
                mentioned = [t for t in ticker_filter if
                             re.search(r'\b' + re.escape(t) + r'\b', title + body, re.IGNORECASE)]
                if not mentioned:
                    continue
                ticker = mentioned[0] if mentioned else None
            else:
                ticker = None

            created_utc = post.get("created_utc", time.time())
            post_time = datetime.fromtimestamp(created_utc, tz=timezone.utc)
            now = datetime.now(timezone.utc)

            records.append(DataRecord(
                source=self.SOURCE_NAME,
                record_type="social",
                ticker=ticker,
                event_time=post_time,
                available_time=post_time,
                raw_id=post.get("id"),
                payload={
                    "message_count":   1,
                    "bull_count":      0,  # Reddit doesn't have explicit bull/bear
                    "bear_count":      0,
                    "sentiment_score": 0.0,  # Computed by FinBERT in feature layer
                    "subreddit":       subreddit,
                    "score":           post.get("score", 0),
                    "num_comments":    post.get("num_comments", 0),
                    "headline":        title[:500],
                    "url":             f"https://reddit.com{post.get('permalink', '')}",
                    "payload_json":    str({"title": title, "score": post.get("score", 0)}),
                },
            ))
        return records

    def _get_token(self) -> str:
        if self._access_token and time.time() < self._token_expiry - 60:
            return self._access_token
        if not self.client_id or not self.client_secret:
            raise ConnectorError("Reddit client_id/client_secret not configured")
        with httpx.Client(timeout=10.0) as client:
            resp = client.post(
                self.AUTH_URL,
                data={"grant_type": "client_credentials"},
                auth=(self.client_id, self.client_secret),
                headers={"User-Agent": self.user_agent},
            )
        if resp.status_code != 200:
            raise ConnectorError(f"Reddit OAuth failed: {resp.status_code}")
        token_data = resp.json()
        self._access_token = token_data["access_token"]
        self._token_expiry = time.time() + token_data.get("expires_in", 3600)
        return self._access_token


# ===========================================================================
# Capitol Trades
# ===========================================================================

class CapitolTradesConnector(BaseConnector):
    """
    Fetches congressional STOCK Act disclosures from Capitol Trades API.
    100 req/day free tier.

    CRITICAL: All signals are confirming only.
    Congressional disclosures have a mandatory 30-45 day filing delay.
    available_time = disclosure_date (when filing became public), NOT transaction_date.
    The delay is tracked per filer for signal weighting.
    """

    SOURCE_NAME = "capitol_trades"
    BASE_URL = "https://api.capitoltrades.com/v1"

    def __init__(self, meter, enabled: bool = True):
        super().__init__(meter, enabled)
        self.api_key = os.getenv("CAPITOL_TRADES_API_KEY", "")

    def fetch(
        self,
        ticker: Optional[str] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
        limit: int = 50,
    ) -> list[DataRecord]:
        """Fetch congressional trade disclosures."""
        if not self.api_key:
            raise ConnectorError("CAPITOL_TRADES_API_KEY not configured")

        params: dict = {"limit": limit}
        if ticker:
            params["ticker"] = ticker
        if start:
            params["from"] = start
        if end:
            params["to"] = end

        resp = self._request(
            f"{self.BASE_URL}/trades",
            call_type="trades",
            params=params,
            headers={"Authorization": f"Bearer {self.api_key}"},
        )
        if resp.status_code != 200:
            raise ConnectorError(f"Capitol Trades {resp.status_code}: {resp.text[:200]}")

        trades = resp.json().get("data", [])
        records = []

        for trade in trades:
            tx_date_str  = trade.get("transactionDate") or trade.get("tradeDate", "")
            pub_date_str = trade.get("disclosureDate") or trade.get("publishedDate", "")

            if not tx_date_str:
                continue

            tx_dt  = datetime.fromisoformat(tx_date_str.split("T")[0]).replace(tzinfo=timezone.utc)
            pub_dt = (
                datetime.fromisoformat(pub_date_str.split("T")[0]).replace(tzinfo=timezone.utc)
                if pub_date_str else tx_dt
            )

            # CRITICAL: available_time = disclosure date, not transaction date
            records.append(DataRecord(
                source=self.SOURCE_NAME,
                record_type="form4",
                ticker=trade.get("ticker"),
                event_time=tx_dt,       # When the transaction happened
                available_time=pub_dt,  # When STOCK Act filing became public
                raw_id=str(trade.get("id", "")),
                payload={
                    "form_type":         "STOCK Act",
                    "filer_name":        trade.get("politician", {}).get("name", ""),
                    "chamber":           trade.get("politician", {}).get("chamber", ""),
                    "transaction_type":  trade.get("type", ""),
                    "shares":            None,
                    "price_per_share":   None,
                    "amount_range":      trade.get("amount", ""),
                    "filing_delay_days": (pub_dt - tx_dt).days,
                    "payload_json":      str(trade),
                },
            ))

        self.log.info("capitol_trades.fetch_complete", ticker=ticker, records=len(records))
        return records


# ===========================================================================
# Quiver Quantitative
# ===========================================================================

class QuiverQuantConnector(BaseConnector):
    """Supplementary congressional trade data from Quiver Quantitative."""

    SOURCE_NAME = "quiver_quant"
    BASE_URL = "https://api.quiverquant.com/beta"

    def __init__(self, meter, enabled: bool = True):
        super().__init__(meter, enabled)
        self.api_key = os.getenv("QUIVER_API_KEY", "")

    def fetch(self, ticker: str) -> list[DataRecord]:
        if not self.api_key:
            raise ConnectorError("QUIVER_API_KEY not configured")

        resp = self._request(
            f"{self.BASE_URL}/live/congresstrading/{ticker}",
            call_type="congress_trading",
            headers={"X-CSRFToken": self.api_key, "Cookie": f"csrftoken={self.api_key}"},
        )
        if resp.status_code != 200:
            raise ConnectorError(f"Quiver {resp.status_code}: {resp.text[:200]}")

        trades = resp.json() if isinstance(resp.json(), list) else []
        records = []
        for trade in trades:
            tx_date_str  = trade.get("TransactionDate", "")
            pub_date_str = trade.get("ReportDate", "") or tx_date_str
            if not tx_date_str:
                continue
            tx_dt  = datetime.fromisoformat(tx_date_str).replace(tzinfo=timezone.utc)
            pub_dt = datetime.fromisoformat(pub_date_str).replace(tzinfo=timezone.utc)

            records.append(DataRecord(
                source=self.SOURCE_NAME,
                record_type="form4",
                ticker=ticker,
                event_time=tx_dt,
                available_time=pub_dt,
                raw_id=f"quiver_{ticker}_{tx_date_str}_{trade.get('Representative','')}",
                payload={
                    "form_type":        "STOCK Act",
                    "filer_name":       trade.get("Representative", ""),
                    "transaction_type": trade.get("Transaction", ""),
                    "shares":           None,
                    "price_per_share":  None,
                    "amount_range":     trade.get("Range", ""),
                    "payload_json":     str(trade),
                },
            ))
        return records


# ===========================================================================
# USASpending.gov
# ===========================================================================

class USASpendingConnector(BaseConnector):
    """
    Fetches federal contract award data from USASpending.gov.
    Completely free, no API key required, no stated rate limits.

    Provides contract signals for defense, aerospace, and government tech contractors.
    Available_time = award date (contracts are public on award date).
    """

    SOURCE_NAME = "usaspending"
    BASE_URL = "https://api.usaspending.gov/api/v2"

    def __init__(self, meter, enabled: bool = True):
        super().__init__(meter, enabled)

    def fetch(
        self,
        recipient_name: str = None,
        ticker: str = None,
        start: str = None,
        end: str = None,
        limit: int = 50,
    ) -> list[DataRecord]:
        """
        Search for federal contract awards by recipient company name or ticker.

        Parameters
        ----------
        recipient_name : str
            Company name to search for (e.g. "Lockheed Martin")
        ticker : str
            Ticker symbol — used as a search tag in the payload, not for API lookup.
        """
        if not recipient_name:
            self.log.warning("usaspending.no_recipient", msg="recipient_name required")
            return []

        payload = {
            "filters": {
                "recipient_search_text": [recipient_name],
                "time_period": [],
            },
            "fields": ["Award ID", "Recipient Name", "Award Amount",
                       "Awarding Agency", "Description", "Period of Performance Start Date",
                       "Last Modified Date"],
            "page": 1,
            "limit": limit,
            "sort": "Last Modified Date",
            "order": "desc",
        }
        if start:
            payload["filters"]["time_period"].append({"start_date": start, "end_date": end or "2099-12-31"})

        resp = self._request(
            f"{self.BASE_URL}/search/spending_by_award/",
            method="POST",
            call_type="contract_search",
            json_body=payload,
        )
        if resp.status_code != 200:
            raise ConnectorError(f"USASpending {resp.status_code}: {resp.text[:200]}")

        results = resp.json().get("results", [])
        records = []

        for award in results:
            award_date_str = (award.get("Period of Performance Start Date") or
                              award.get("Last Modified Date") or "")
            if not award_date_str:
                continue

            try:
                award_dt = datetime.fromisoformat(award_date_str.split("T")[0]).replace(tzinfo=timezone.utc)
            except ValueError:
                continue

            amount = award.get("Award Amount")
            records.append(DataRecord(
                source=self.SOURCE_NAME,
                record_type="contract",
                ticker=ticker,
                event_time=award_dt,
                available_time=award_dt,  # Awards are public on award date
                raw_id=str(award.get("Award ID", "")),
                payload={
                    "award_amount": float(amount) if amount else None,
                    "agency":       award.get("Awarding Agency", ""),
                    "description":  (award.get("Description") or "")[:500],
                    "recipient":    award.get("Recipient Name", ""),
                    "payload_json": str(award),
                },
            ))

        self.log.info("usaspending.fetch_complete", recipient=recipient_name, records=len(records))
        return records


# ===========================================================================
# Google Trends
# ===========================================================================

class GoogleTrendsConnector(BaseConnector):
    """
    Fetches Google Trends search volume via pytrends.
    Unofficial scraper — approximately 100 req/day before throttling.
    Used as retail attention proxy and job-signal proxy.

    Available_time = end of the trend period (data is available after the period ends).
    """

    SOURCE_NAME = "google_trends"

    def __init__(self, meter, enabled: bool = True):
        super().__init__(meter, enabled)

    def fetch(
        self,
        keywords: list[str],
        timeframe: str = "today 3-m",
        geo: str = "US",
    ) -> list[DataRecord]:
        """
        Fetch Google Trends interest over time.

        Parameters
        ----------
        keywords : list[str]
            Up to 5 keywords (pytrends limit). Use company names or ticker symbols.
        timeframe : str
            pytrends timeframe string. "today 3-m" = last 3 months.
        """
        try:
            from pytrends.request import TrendReq
        except ImportError:
            raise ConnectorError("pytrends not installed — pip install pytrends")

        # Trigger UsageMeter
        from meter.usage_meter import Decision
        decision = self.meter.request(self.SOURCE_NAME, "interest_over_time")
        if decision.value == "BLOCK":
            raise ConnectorError("Google Trends budget exhausted")
        if decision.value == "DEGRADE":
            raise ConnectorError("Google Trends degraded — no fallback")

        import time as _time
        start_ts = _time.perf_counter()
        try:
            pytrends = TrendReq(hl="en-US", tz=0, timeout=(10, 25), retries=2, backoff_factor=0.5)
            # pytrends allows max 5 keywords per request
            kw_batch = keywords[:5]
            pytrends.build_payload(kw_batch, cat=0, timeframe=timeframe, geo=geo)
            df = pytrends.interest_over_time()
            latency_ms = (_time.perf_counter() - start_ts) * 1000
            self.meter.record_result(self.SOURCE_NAME, "interest_over_time",
                                     success=True, latency_ms=latency_ms)
        except Exception as e:
            latency_ms = (_time.perf_counter() - start_ts) * 1000
            self.meter.record_result(self.SOURCE_NAME, "interest_over_time",
                                     success=False, latency_ms=latency_ms)
            raise ConnectorError(f"Google Trends fetch failed: {e}")

        if df.empty:
            return []

        records = []
        for ts, row in df.iterrows():
            period_end = pd.Timestamp(ts).to_pydatetime().replace(tzinfo=timezone.utc)
            # Available after the period ends
            avail_dt = period_end + pd.Timedelta(days=1)

            for kw in kw_batch:
                if kw not in row:
                    continue
                records.append(DataRecord(
                    source=self.SOURCE_NAME,
                    record_type="social",
                    ticker=None,
                    event_time=period_end,
                    available_time=avail_dt,
                    raw_id=f"gtrends_{kw}_{period_end.strftime('%Y%m%d')}",
                    payload={
                        "message_count":   0,
                        "bull_count":      0,
                        "bear_count":      0,
                        "sentiment_score": float(row[kw]) / 100.0,  # Normalize 0-100 to 0-1
                        "keyword":         kw,
                        "geo":             geo,
                        "payload_json":    str({"kw": kw, "score": float(row[kw])}),
                    },
                ))

        self.log.info("google_trends.fetch_complete", keywords=kw_batch, records=len(records))
        return records
