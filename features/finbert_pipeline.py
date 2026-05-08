"""
features/finbert_pipeline.py
============================
Builds historical-news sentiment aggregates for Phase 2 using a FinBERT boundary.
Depends on: data.repository.MarketRepository and pandas.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class SentimentAggregate:
    """Daily sentiment summary used by the feature store builder."""

    article_count: int
    sentiment_mean: float


class FinBERTSentimentPipeline:
    """
    Phase 2 historical sentiment boundary.

    This starter implementation keeps a deterministic shape without invoking
    heavyweight model inference in environments where model weights are absent.
    """

    def aggregate_daily(self, news_df: pd.DataFrame) -> SentimentAggregate:
        if news_df.empty:
            return SentimentAggregate(article_count=0, sentiment_mean=0.0)

        # If upstream already provides sentiment, use it; otherwise neutral stub.
        if "sentiment_score" in news_df.columns:
            sentiment_mean = float(news_df["sentiment_score"].fillna(0.0).mean())
        else:
            sentiment_mean = 0.0
        return SentimentAggregate(article_count=len(news_df), sentiment_mean=sentiment_mean)
