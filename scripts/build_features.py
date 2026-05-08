"""
scripts/build_features.py
=========================
Runs the Phase 2 starter feature pipeline and writes daily vectors to feature store.
Depends on: data.repository.MarketRepository and features.feature_store.FeatureStoreBuilder.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from data.repository import MarketRepository
from features.feature_store import FeatureStoreBuilder


def _default_as_of() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def main() -> None:
    parser = argparse.ArgumentParser(description="Argus Phase 2 starter feature builder")
    parser.add_argument("--tickers", nargs="+", default=["SPY"], help="Tickers to build")
    parser.add_argument("--as-of-date", default=_default_as_of(), help="As-of date (YYYY-MM-DD)")
    parser.add_argument("--lookback-days", type=int, default=120, help="Lookback window length")
    args = parser.parse_args()

    repository = MarketRepository()
    builder = FeatureStoreBuilder(repository=repository)
    for ticker in args.tickers:
        result = builder.build_for_ticker_date(
            ticker=ticker,
            as_of_date=args.as_of_date,
            lookback_days=args.lookback_days,
        )
        status = "OK" if result.success else "SKIP"
        print(f"{ticker}: {status} rows={result.rows_written} as_of={result.as_of_date}")


if __name__ == "__main__":
    main()
