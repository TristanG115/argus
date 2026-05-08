"""
features/macro_features.py
==========================
Computes daily macro aggregates from repository macro series for Phase 2.
Depends on: data.repository.MarketRepository and pandas.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class MacroFeaturePipeline:
    """
    Phase 2 starter macro aggregator.

    Produces deterministic, point-in-time-safe macro features from the latest
    available macro observations at or before the as-of date.
    """

    tracked_series: tuple[str, ...] = ("FEDFUNDS", "VIXCLS", "DGS10", "DGS2")

    def compute_latest(self, macro_df: pd.DataFrame) -> dict[str, float]:
        if macro_df.empty:
            return self._default_features()

        frame = macro_df.copy()
        frame["event_time"] = pd.to_datetime(frame["event_time"], utc=True, errors="coerce")
        frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
        frame = frame.dropna(subset=["series_id", "event_time", "value"])
        if frame.empty:
            return self._default_features()

        out = self._default_features()
        for series_id in self.tracked_series:
            subset = frame[frame["series_id"] == series_id].sort_values("event_time")
            if subset.empty:
                continue
            out[f"macro_{series_id.lower()}"] = float(subset.iloc[-1]["value"])

        if out["macro_dgs10"] != 0.0 and out["macro_dgs2"] != 0.0:
            out["macro_yield_curve_spread"] = out["macro_dgs10"] - out["macro_dgs2"]
        return out

    def _default_features(self) -> dict[str, float]:
        defaults = {f"macro_{series_id.lower()}": 0.0 for series_id in self.tracked_series}
        defaults["macro_yield_curve_spread"] = 0.0
        return defaults
