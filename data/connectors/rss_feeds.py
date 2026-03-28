"""
data/connectors/rss_feeds.py
============================
Argus Phase 1 — RSS Feed Aggregation Pipeline

Zero API cost. Near-real-time. The primary news ingestion mechanism.

Sources (from thesis Section 3.4.2):
    Reuters, AP, CNBC, MarketWatch, Seeking Alpha, Yahoo Finance News,
    Bloomberg public feed

RSS is the intended consumption method for these sources, carries no
terms-of-service risk, and provides near-real-time headline delivery.

Available_time note:
    RSS pubDate is treated as available_time directly — that IS when
    the article was published and available to readers.
    event_time = pubDate (articles describe current/recent events).
    If pubDate is missing, available_time = ingest_time (conservative).
"""

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Optional
from urllib.parse import urlparse
import hashlib

import feedparser

from data.connectors.base import BaseConnector, ConnectorError, DataRecord

# All configured RSS feeds
# Add/remove feeds here without touching any other code
RSS_FEEDS = {
    "reuters_business": {
        "url": "https://feeds.reuters.com/reuters/businessNews",
        "feed_name": "Reuters Business",
        "credibility": 0.95,
    },
    "reuters_markets": {
        "url": "https://feeds.reuters.com/reuters/marketsNews",
        "feed_name": "Reuters Markets",
        "credibility": 0.95,
    },
    "ap_business": {
        "url": "https://feeds.apnews.com/apnews/business",
        "feed_name": "AP Business",
        "credibility": 0.93,
    },
    "cnbc_top": {
        "url": "https://feeds.nbcnews.com/cnbc/public/news",
        "feed_name": "CNBC Top News",
        "credibility": 0.85,
    },
    "marketwatch_top": {
        "url": "https://feeds.marketwatch.com/marketwatch/topstories/",
        "feed_name": "MarketWatch Top Stories",
        "credibility": 0.82,
    },
    "seekingalpha_market": {
        "url": "https://seekingalpha.com/market_currents.xml",
        "feed_name": "Seeking Alpha Market Currents",
        "credibility": 0.72,
    },
    "yahoo_finance_news": {
        "url": "https://finance.yahoo.com/news/rssindex",
        "feed_name": "Yahoo Finance News",
        "credibility": 0.75,
    },
    "wsj_markets": {
        "url": "https://feeds.wsj.com/xml/rss/3_7014.xml",
        "feed_name": "WSJ Markets",
        "credibility": 0.90,
    },
    "ft_markets": {
        "url": "https://www.ft.com/markets?format=rss",
        "feed_name": "Financial Times Markets",
        "credibility": 0.92,
    },
    "barrons": {
        "url": "https://www.barrons.com/xml/rss/3_7514.xml",
        "feed_name": "Barron's",
        "credibility": 0.85,
    },
}


class RSSFeedConnector(BaseConnector):
    """
    Polls configured RSS feeds and returns news article DataRecords.

    Each article is deduplicated by URL hash. If the same article appears
    across multiple feeds, only the first is kept.

    Credibility scores are stored in the payload for use by the LLM encoder's
    tiered encoding policy (high-credibility sources get GenAPI priority).
    """

    SOURCE_NAME = "rss_feeds"

    def __init__(self, meter, enabled: bool = True, feeds: Optional[dict] = None):
        super().__init__(meter, enabled)
        self.feeds = feeds or RSS_FEEDS
        self._seen_urls: set[str] = set()  # In-memory dedup within a session

    def fetch(
        self,
        feed_keys: Optional[list[str]] = None,
        since: Optional[datetime] = None,
    ) -> list[DataRecord]:
        """
        Poll all (or specified) RSS feeds and return new articles.

        Parameters
        ----------
        feed_keys : list[str], optional
            Subset of RSS_FEEDS keys to poll. Polls all if not specified.
        since : datetime, optional
            Only return articles published after this time.
            Used for incremental polling (pass last_run_time).
        """
        keys = feed_keys or list(self.feeds.keys())
        all_records: list[DataRecord] = []
        seen_this_run: set[str] = set()

        for key in keys:
            if key not in self.feeds:
                self.log.warning("rss.unknown_feed_key", key=key)
                continue

            feed_cfg = self.feeds[key]
            try:
                records = self._fetch_feed(key, feed_cfg, since, seen_this_run)
                all_records.extend(records)
            except Exception as e:
                self.log.warning(
                    "rss.feed_error",
                    feed_key=key,
                    feed_name=feed_cfg.get("feed_name", key),
                    error=str(e),
                )

        self.log.info(
            "rss.fetch_complete",
            feeds_polled=len(keys),
            new_articles=len(all_records),
        )
        return all_records

    def _fetch_feed(
        self,
        key: str,
        cfg: dict,
        since: Optional[datetime],
        seen: set,
    ) -> list[DataRecord]:
        """Fetch and parse a single RSS feed."""
        url = cfg["url"]

        # Trigger UsageMeter — RSS is very low cost, but we still meter it
        resp = self._request(url, call_type=f"rss_{key}")

        if resp.status_code != 200:
            raise ConnectorError(f"RSS {resp.status_code} for {url}")

        # feedparser handles the actual XML parsing
        feed = feedparser.parse(resp.text)

        records = []
        for entry in feed.entries:
            article_url = entry.get("link", "")
            url_hash = hashlib.md5(article_url.encode()).hexdigest()

            # Dedup by URL
            if url_hash in seen or url_hash in self._seen_urls:
                continue
            seen.add(url_hash)
            self._seen_urls.add(url_hash)

            # Parse publish time
            pub_dt = self._parse_pub_date(entry)

            # Filter by since
            if since and pub_dt and pub_dt < since:
                continue

            if pub_dt is None:
                pub_dt = datetime.now(timezone.utc)  # Fallback: ingest time

            # For RSS, available_time = published time (article is public when published)
            # event_time = same (the article describes what happened right now)
            records.append(DataRecord(
                source=self.SOURCE_NAME,
                record_type="news_article",
                ticker=None,  # Tickers extracted in LLM encoder / FinBERT pipeline
                event_time=pub_dt,
                available_time=pub_dt,
                raw_id=url_hash,
                payload={
                    "headline":       entry.get("title", "")[:500],
                    "url":            article_url,
                    "body_snippet":   self._extract_snippet(entry),
                    "feed_name":      cfg["feed_name"],
                    "feed_key":       key,
                    "source_credibility": cfg.get("credibility", 0.75),
                    "author":         entry.get("author", ""),
                    "tags":           [t.get("term", "") for t in entry.get("tags", [])],
                },
            ))

        return records

    @staticmethod
    def _parse_pub_date(entry) -> Optional[datetime]:
        """Parse RSS pubDate / published / updated fields into UTC datetime."""
        for attr in ("published", "updated", "created"):
            val = entry.get(attr)
            if val:
                try:
                    return parsedate_to_datetime(val).astimezone(timezone.utc)
                except Exception:
                    pass
        # Try feedparser's parsed time tuple
        for attr in ("published_parsed", "updated_parsed"):
            val = entry.get(attr)
            if val:
                try:
                    from calendar import timegm
                    return datetime.utcfromtimestamp(timegm(val)).replace(tzinfo=timezone.utc)
                except Exception:
                    pass
        return None

    @staticmethod
    def _extract_snippet(entry, max_len: int = 500) -> str:
        """Extract the best available body text snippet from an RSS entry."""
        for attr in ("summary", "content", "description"):
            val = entry.get(attr)
            if val:
                if isinstance(val, list):
                    val = val[0].get("value", "") if val else ""
                # Strip HTML tags simply
                import re
                clean = re.sub(r"<[^>]+>", " ", str(val)).strip()
                clean = re.sub(r"\s+", " ", clean)
                return clean[:max_len]
        return ""
