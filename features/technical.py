"""
features/technical.py
=====================
Computes point-in-time-safe technical indicators from repository OHLCV data.
Depends on: data.repository.MarketRepository and pandas.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class TechnicalFeaturePipeline:
    """Small Phase 2 starter set of deterministic technical indicators."""

    rsi_window: int = 14
    ema_fast: int = 12
    ema_slow: int = 26
    volatility_window: int = 20

    def compute(self, price_df: pd.DataFrame) -> pd.DataFrame:
        """Return indicator columns aligned with the input index."""
        if price_df.empty:
            return pd.DataFrame()
        frame = price_df.sort_values("event_time").copy()
        frame["returns_1d"] = frame["close"].pct_change()
        frame["ema_fast"] = frame["close"].ewm(span=self.ema_fast, adjust=False).mean()
        frame["ema_slow"] = frame["close"].ewm(span=self.ema_slow, adjust=False).mean()
        frame["ema_spread"] = frame["ema_fast"] - frame["ema_slow"]
        frame["volatility_20d"] = frame["returns_1d"].rolling(self.volatility_window).std()
        frame["rsi_14"] = self._compute_rsi(frame["close"], self.rsi_window)
        return frame[
            [
                "event_time",
                "returns_1d",
                "ema_fast",
                "ema_slow",
                "ema_spread",
                "volatility_20d",
                "rsi_14",
            ]
        ]

    @staticmethod
    def _compute_rsi(close: pd.Series, window: int) -> pd.Series:
        delta = close.diff()
        gains = delta.clip(lower=0.0)
        losses = -delta.clip(upper=0.0)
        avg_gain = gains.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
        avg_loss = losses.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0, pd.NA)
        return 100 - (100 / (1 + rs))
