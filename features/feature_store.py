"""
features/feature_store.py
=========================
Builds and persists daily feature vectors from repository-backed point-in-time data.
Depends on: data.repository.MarketRepository, features.technical, features.finbert_pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from data.repository import MarketRepository
from features.finbert_pipeline import FinBERTSentimentPipeline
from features.technical import TechnicalFeaturePipeline


@dataclass
class FeatureBuildResult:
    ticker: str
    as_of_date: str
    rows_written: int
    success: bool


class FeatureStoreBuilder:
    """Phase 2 starter builder for deterministic daily feature snapshots."""

    def __init__(
        self,
        repository: MarketRepository,
        technical_pipeline: TechnicalFeaturePipeline | None = None,
        sentiment_pipeline: FinBERTSentimentPipeline | None = None,
    ):
        self.repository = repository
        self.technical_pipeline = technical_pipeline or TechnicalFeaturePipeline()
        self.sentiment_pipeline = sentiment_pipeline or FinBERTSentimentPipeline()

    def build_for_ticker_date(self, ticker: str, as_of_date: str, lookback_days: int = 120) -> FeatureBuildResult:
        start = (pd.Timestamp(as_of_date) - pd.Timedelta(days=lookback_days)).strftime("%Y-%m-%d")
        prices = self.repository.get_ohlcv(ticker=ticker, start=start, end=as_of_date, as_of=as_of_date)
        technical = self.technical_pipeline.compute(prices)
        if technical.empty:
            return FeatureBuildResult(ticker=ticker, as_of_date=as_of_date, rows_written=0, success=False)

        latest = technical.tail(1).copy()
        news = self.repository.get_news(tickers=[ticker], start=start, end=as_of_date, as_of=as_of_date)
        sentiment = self.sentiment_pipeline.aggregate_daily(news)
        latest["news_article_count"] = sentiment.article_count
        latest["finbert_sentiment_mean"] = sentiment.sentiment_mean
        latest["ticker"] = ticker
        latest["as_of_date"] = as_of_date
        self.repository.write_features(ticker=ticker, as_of_date=as_of_date, df=latest)
        return FeatureBuildResult(ticker=ticker, as_of_date=as_of_date, rows_written=len(latest), success=True)
