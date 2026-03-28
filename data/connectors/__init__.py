"""
data/connectors/__init__.py
All Argus data connectors — import from here.
"""

from .base import BaseConnector, BudgetBlockedError, ConnectorDisabledError, ConnectorError, DataRecord
from .polygon import PolygonEODConnector
from .yfinance_fallback import YFinanceFallbackConnector
from .fred import FREDConnector, FRED_SERIES
from .edgar import EDGARConnector
from .rss_feeds import RSSFeedConnector, RSS_FEEDS
from .alternative import (
    GDELTConnector,
    StockTwitsConnector,
    RedditConnector,
    CapitolTradesConnector,
    QuiverQuantConnector,
    USASpendingConnector,
    GoogleTrendsConnector,
)

__all__ = [
    "BaseConnector", "DataRecord", "ConnectorError",
    "ConnectorDisabledError", "BudgetBlockedError",
    "PolygonEODConnector",
    "YFinanceFallbackConnector",
    "FREDConnector", "FRED_SERIES",
    "EDGARConnector",
    "RSSFeedConnector", "RSS_FEEDS",
    "GDELTConnector",
    "StockTwitsConnector",
    "RedditConnector",
    "CapitolTradesConnector",
    "QuiverQuantConnector",
    "USASpendingConnector",
    "GoogleTrendsConnector",
]
