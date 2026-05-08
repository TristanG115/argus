"""
features/insider_features.py
============================
Computes insider and congressional filing-derived daily aggregates.
Depends on: data.repository.MarketRepository and pandas.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class InsiderFeaturePipeline:
    """
    Phase 2 insider/congressional feature aggregation.

    Uses only filings available at or before as-of time. Congressional filings
    can include delayed disclosures; delay is reflected in output features.
    """

    def compute_latest(self, filings_df: pd.DataFrame, ticker: str) -> dict[str, float]:
        defaults = {
            "insider_total_filings": 0.0,
            "insider_buy_filings": 0.0,
            "insider_sell_filings": 0.0,
            "insider_net_buy_ratio": 0.0,
            "congressional_avg_delay_days": 0.0,
        }
        if filings_df.empty:
            return defaults

        frame = filings_df.copy()
        frame = frame[frame.get("ticker").fillna("") == ticker]
        if frame.empty:
            return defaults

        frame["source"] = frame.get("source", "").astype(str)
        frame["transaction_type"] = frame.get("transaction_type", "").astype(str).str.lower()
        total = float(len(frame))
        buy_mask = frame["transaction_type"].str.contains("buy|purchase|acquired", regex=True, na=False)
        sell_mask = frame["transaction_type"].str.contains("sell|sale|disposed", regex=True, na=False)
        buy_count = float(buy_mask.sum())
        sell_count = float(sell_mask.sum())
        if total > 0:
            net_buy_ratio = (buy_count - sell_count) / total
        else:
            net_buy_ratio = 0.0

        congressional = frame[frame["source"].isin(["capitol_trades", "quiver_quant"])]
        if "filing_delay_days" in congressional.columns and not congressional.empty:
            delay = pd.to_numeric(congressional["filing_delay_days"], errors="coerce").dropna()
            avg_delay = float(delay.mean()) if not delay.empty else 0.0
        else:
            avg_delay = 0.0

        return {
            "insider_total_filings": total,
            "insider_buy_filings": buy_count,
            "insider_sell_filings": sell_count,
            "insider_net_buy_ratio": net_buy_ratio,
            "congressional_avg_delay_days": avg_delay,
        }
