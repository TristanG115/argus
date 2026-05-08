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
        macro_records = []
        for i in range(4):
            event_dt = base + timedelta(days=60 + i)
            macro_records.extend(
                [
                    DataRecord(
                        source="fred",
                        record_type="macro",
                        ticker=None,
                        event_time=event_dt,
                        available_time=event_dt + timedelta(days=1),
                        payload={"series_id": "FEDFUNDS", "value": 5.0 + i * 0.1},
                    ),
                    DataRecord(
                        source="fred",
                        record_type="macro",
                        ticker=None,
                        event_time=event_dt,
                        available_time=event_dt + timedelta(days=1),
                        payload={"series_id": "DGS10", "value": 4.3 + i * 0.05},
                    ),
                    DataRecord(
                        source="fred",
                        record_type="macro",
                        ticker=None,
                        event_time=event_dt,
                        available_time=event_dt + timedelta(days=1),
                        payload={"series_id": "DGS2", "value": 4.8 + i * 0.04},
                    ),
                ]
            )
        repository.write_records(macro_records)
        filing_records = [
            DataRecord(
                source="edgar",
                record_type="form4",
                ticker="SPY",
                event_time=base + timedelta(days=65),
                available_time=base + timedelta(days=66),
                payload={"form_type": "4", "transaction_type": "buy", "payload_json": "{}"},
            ),
            DataRecord(
                source="edgar",
                record_type="form4",
                ticker="SPY",
                event_time=base + timedelta(days=66),
                available_time=base + timedelta(days=67),
                payload={"form_type": "4", "transaction_type": "sell", "payload_json": "{}"},
            ),
            DataRecord(
                source="capitol_trades",
                record_type="form4",
                ticker="SPY",
                event_time=base + timedelta(days=40),
                available_time=base + timedelta(days=75),
                payload={
                    "form_type": "STOCK Act",
                    "transaction_type": "buy",
                    "filing_delay_days": 35,
                    "payload_json": "{}",
                },
            ),
        ]
        repository.write_records(filing_records)

        builder = FeatureStoreBuilder(repository=repository)
        result = builder.build_for_ticker_date("SPY", "2024-03-20", lookback_days=70)
        assert result.success
        stored = repository.get_features("SPY", "2024-03-20")
        assert stored is not None
        assert "finbert_sentiment_mean" in stored.columns
        assert "volatility_20d" in stored.columns
        assert "macro_fedfunds" in stored.columns
        assert "macro_yield_curve_spread" in stored.columns
        assert "insider_total_filings" in stored.columns
        assert "insider_net_buy_ratio" in stored.columns
        assert "congressional_avg_delay_days" in stored.columns
