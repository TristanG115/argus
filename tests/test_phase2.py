"""
tests/test_phase2.py
====================
Phase 2 starter tests for feature generation and persistence.
Depends on: data.repository and features package modules.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd

from data.connectors.base import DataRecord
from data.repository import MarketRepository
from features.feature_store import FeatureStoreBuilder
from features.technical import TechnicalFeaturePipeline


class TestTechnicalFeaturePipeline:
    def test_compute_expected_columns(self):
        base = datetime(2024, 1, 1, tzinfo=timezone.utc)
        price_df = pd.DataFrame(
            {
                "event_time": [base + timedelta(days=i) for i in range(40)],
                "close": [100.0 + i for i in range(40)],
            }
        )
        features = TechnicalFeaturePipeline().compute(price_df)
        assert "rsi_14" in features.columns
        assert "ema_spread" in features.columns
        assert len(features) == 40


class TestFeatureStoreBuilder:
    def test_build_for_ticker_date_writes_feature_vector(self, tmp_path):
        repository = MarketRepository(
            cold_root=tmp_path / "cold",
            hot_root=tmp_path / "hot",
            feature_root=tmp_path / "features",
            impact_root=tmp_path / "impact",
        )
        base = datetime(2024, 1, 1, tzinfo=timezone.utc)
        records = []
        for i in range(80):
            event_dt = base + timedelta(days=i)
            records.append(
                DataRecord(
                    source="polygon_eod",
                    record_type="ohlcv",
                    ticker="SPY",
                    event_time=event_dt,
                    available_time=event_dt + timedelta(days=1),
                    payload={
                        "open": 100.0 + i,
                        "high": 101.0 + i,
                        "low": 99.0 + i,
                        "close": 100.5 + i,
                        "volume": 1000000.0 + i,
                        "vwap": 100.2 + i,
                        "adjusted_close": 100.5 + i,
                    },
                )
            )
        repository.write_records(records)

        builder = FeatureStoreBuilder(repository=repository)
        result = builder.build_for_ticker_date("SPY", "2024-03-20", lookback_days=70)
        assert result.success
        stored = repository.get_features("SPY", "2024-03-20")
        assert stored is not None
        assert "finbert_sentiment_mean" in stored.columns
        assert "volatility_20d" in stored.columns
