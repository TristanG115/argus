# Argus — Multi-Modal Market Prediction System

> *Named for the hundred-eyed giant of Greek mythology — an entity that never slept and watched everything simultaneously.*

A locally-deployed, research-grade, modular market prediction system fusing price/volume data, options signals, news sentiment, macroeconomic indicators, SEC filings, congressional disclosures, and social signals into a unified ML pipeline. Built on a **free-first design philosophy** using institutional compute (Purdue University cluster) at zero personal cost.

**Research target:** Sharpe > 1.0 in live Alpaca paper trading, validated walk-forward only, beating a simple momentum baseline.

---

## Table of Contents

1. [For Claude (Future Session Context)](#for-claude-future-session-context)
2. [Project Status](#project-status)
3. [Architecture Overview](#architecture-overview)
4. [Phase 0: What Was Built](#phase-0-what-was-built)
5. [Setup Instructions](#setup-instructions)
6. [Running the Phase 0 Validation](#running-the-phase-0-validation)
7. [Directory Structure](#directory-structure)
8. [Key Design Decisions](#key-design-decisions)
9. [Technology Stack](#technology-stack)
10. [Phase Gate Criteria](#phase-gate-criteria)
11. [Data Sources](#data-sources)
12. [Known Risks](#known-risks)

---

## For Claude (Future Session Context)

> **READ THIS FIRST if you are Claude picking up this project in a new session.**

### What Argus Is

A full-stack quantitative trading research system. The thesis (`Argus_Thesis_v4_Final.md`) is the authoritative spec. Always refer to it if something is unclear. The thesis defines all architecture, data sources, model types, phase gates, and validation methodology.

### Current Phase: **Phase 1 active** → **Phase 2 starter in progress**

Phase 0 is complete. Phase 1 data infrastructure is implemented and Phase 2 starter feature engineering has begun. Everything below is what exists:

| File/Module | What It Does | Phase Built |
|---|---|---|
| `meter/usage_meter.py` | Pre-call API budget enforcement — every external call goes through this | 0 |
| `config/budget.yaml` | Per-source rate limits and thresholds for all 15+ data sources | 0 |
| `config/live_config.yaml` | Hot-reloadable system runtime config (all modules currently disabled) | 0 |
| `observability/logger.py` | Structured JSON logging with DuckDB sink | 0 |
| `registry/model_registry.py` | Model versioning, champion/challenger gate, cold archival | 0 |
| `scripts/init_storage.py` | Creates all DuckDB schemas and Parquet directory structure | 0 |
| `scripts/validate_phase0.py` | Runs all Phase 0 gate checks, reports PASS/FAIL/SKIP | 0 |
| `data/connectors/*` | Data connectors for Polygon/yfinance/FRED/EDGAR/RSS + alternative sources | 1 |
| `data/repository.py` + `data/audit.py` | Repository interface + point-in-time audit suite | 1 |
| `scripts/validate_phase1.py` + `tests/test_phase1.py` | Phase 1 validation and tests | 1 |
| `features/*` + `scripts/build_features.py` | Phase 2 starter technical + macro + insider/congressional + FinBERT-boundary feature flow | 2 |
| `cluster/test_job.slurm` | SLURM job for Purdue cluster gate validation | 0 |
| `tests/test_usage_meter.py` | Unit tests for all UsageMeter decision paths | 0 |

### Critical Decisions Made (Do Not Reverse Without Asking)

1. **LLM encoder is live-only.** The `purdue_genapi` source encodes only NEW articles at ingestion time. ALL historical training features use FinBERT. This is a thesis-level research validity requirement — changing it corrupts every backtest.

2. **Model archival: configurable max + cold archive.** The thesis said "never delete." We amended this: `config/live_config.yaml → model_registry.max_live_versions` controls how many live artifact sets to keep (default 12 = ~1 year). Older versions move to `registry/archive/` — metadata is always kept forever, only artifact files move.

3. **UsageMeter blocks before every external call, no exceptions.** The pattern is: `decision = meter.request(source)` → check decision → make call → `meter.record_result(...)`. No module bypasses this.

4. **Walk-forward only. No random splits.** This is enforced architecturally — the backtester and training pipeline will be built to only accept expanding-window walk-forward configurations.

5. **yfinance is fallback for training only.** It is never used for live inference. `enabled: true` in budget.yaml but it's the fallback for `polygon_eod` during historical data pulls.

### API Keys Status (at Phase 0 completion)

| Key | Status |
|---|---|
| Polygon.io | ⬜ Not yet obtained |
| FRED | ⬜ Not yet obtained |
| Alpaca (paper) | ⬜ Not yet obtained |
| Reddit | ⬜ Not yet obtained |
| Capitol Trades | ⬜ Not yet obtained |
| Quiver Quant | ⬜ Not yet obtained |
| Tradier | ⬜ Not yet obtained |
| Purdue GenAPI | 🔑 Key exists — endpoint URL needs confirmation |
| Purdue cluster | ⬜ SLURM test job not yet submitted |

> Update this table as keys are obtained. Check the validate_phase0.py output for current status.

### Purdue GenAPI — Action Required

The user has the GenAPI key but needs to confirm the endpoint URL and rate limit:
- Likely endpoint: `https://genai.rcac.purdue.edu/api/v1`
- Confirm by contacting Purdue RCAC or checking the GenAI portal
- After confirming, update `config/budget.yaml → purdue_genapi.limits.per_day` with the actual limit
- Run `validate_phase0.py` to measure round-trip latency (Phase 0 gate requirement)

### Phase 1 Starting Point

Phase 1 builds the data infrastructure. Priority order:
1. Get API keys (FRED and Alpaca are highest priority — free and easy)
2. Write `data/connectors/` — one file per source
3. Build the point-in-time audit suite (most critical deliverable of Phase 1)
4. Implement hot/cold Parquet storage and repository interface layer
5. All connectors wire through `UsageMeter.request()` before any external call

### What NOT to Build Yet

- Feature engineering (Phase 2)
- Any model code (Phase 3+)
- Dashboard frontend (Phase 5)
- Live/real money trading (never in this project scope)

---

## Project Status

| Phase | Name | Status | Duration |
|---|---|---|---|
| **0** | Environment & Cost Infrastructure | ✅ **COMPLETE** | ~1-2 weeks |
| **1** | Data Infrastructure | 🟡 In progress (major components implemented) | 3-5 weeks |
| **2** | Feature Engineering | 🟡 Started (starter slice implemented) | 3-4 weeks |
| **3** | Baseline Models, TFT, MVP | 🔲 Not started | 4-6 weeks |
| **4** | Backtesting Engine | 🔲 Not started | 2-3 weeks |
| **5** | Full Application & Continuous Operation | 🔲 Not started | 3-4 weeks |

**Total estimated:** 16-24 weeks at 10-15 hours/week student pace.

---

## Architecture Overview

### Six-Layer Design

```
Layer 0 — Cost & Environment    UsageMeter, budget config, API registry        [BUILT]
Layer 1 — Data Infrastructure   Ingestion connectors, Parquet storage, DuckDB   [Phase 1]
Layer 2 — Feature Engineering   Technical indicators, FinBERT, LLM encoder      [Phase 2]
Layer 3 — Model Layer           TFT, 4 expert models, meta-ensemble, Registry   [Phase 3]
Layer 4 — Execution             Alpaca paper trading, position manager           [Phase 4]
Layer 5 — Observability         Structured logs, ModelOps dashboard, config      [Phase 5]
```

### Compute Split

- **Local machine** (RTX 3060 12GB, 32GB RAM, NVMe): live inference, Sentinel, dashboard, data ingestion
- **Purdue cluster** (SLURM): all model training, hyperparameter search, walk-forward retraining

### The Four Expert Models

The core TFT is augmented by a Mixture of Experts layer:

| Expert | Predicts | Key Features |
|---|---|---|
| Calls Expert | P(>2% upside in 5 days) | Momentum, low IVR, catalyst proximity |
| Puts Expert | P(>2% downside in 5 days) | Deteriorating sentiment, high IVR vs realized vol |
| Long Equity Expert | Risk-adjusted 20-day return (long) | Macro regime, earnings revision trend |
| Short/Sell Expert | Risk-adjusted 20-day return (short) | Crowding metrics, overbought z-score |

Meta-ensemble combines all five (4 experts + core TFT) with regime-conditional weighting based on VIX bucket.

---

## Phase 0: What Was Built

### `meter/usage_meter.py` — UsageMeter

The single most critical Phase 0 deliverable. **Every external API call in Argus must call `UsageMeter.request()` before executing.**

```python
from meter import UsageMeter, Decision

meter = UsageMeter()  # Loads config/budget.yaml, opens meter.sqlite

# Before every external call:
decision = meter.request("polygon_eod", "ohlcv_daily")

if decision == Decision.APPROVED:
    result = polygon_client.get_daily(ticker)
    meter.record_result("polygon_eod", "ohlcv_daily", success=True, latency_ms=142.3)
elif decision == Decision.DEGRADE:
    result = yfinance_client.get_daily(ticker)  # Use configured fallback
elif decision == Decision.BLOCK:
    # Budget exhausted — skip this call, log it, move on
    pass
```

**Decision thresholds (from budget.yaml):**
- `block_threshold`: fraction of limit at which calls are BLOCKED (default 0.90, GenAPI 0.80)
- `degrade_threshold`: fraction at which calls DEGRADE to fallback (default 0.80, GenAPI 0.50)

**Special GenAPI rules** (thesis Section 9.4):
- Block at **80%** of daily limit (to preserve headroom for high-priority Sentinel events)
- Degrade to FinBERT at **50%** of daily limit (lower-priority sources routed to local model)

### `config/budget.yaml` — Budget Configuration

Defines rate limits and thresholds for all 15 data sources. After confirming the Purdue GenAPI rate limit in Phase 0, update:
```yaml
purdue_genapi:
  limits:
    per_day: <ACTUAL_LIMIT>  # Replace 1000 placeholder with confirmed value
```

### `config/live_config.yaml` — System Runtime Config

Hot-reloadable (watchdog monitors it; changes take effect in <100ms). Currently all modules are disabled — they get enabled as phases complete. Key sections:
- `modules:` — per-module on/off switches
- `data_sources:` — per-source on/off switches  
- `sentinel:` — trigger thresholds (adjustable in real-time)
- `risk:` — position sizing limits
- `model_registry:` — max_live_versions (12 = ~1 year of monthly retraining)
- `vix_regimes:` — regime boundaries used by meta-ensemble

### `observability/logger.py` — Structured Logging

```python
from observability import init_logging, get_logger, set_trace_id

# At application startup:
sink = init_logging(db_path="logs.duckdb")

# In any module:
log = get_logger(__name__)
log.info("prediction.generated", ticker="AAPL", direction="long", confidence=0.82)

# Group a prediction cycle under one trace_id:
set_trace_id()  # generates and stores in thread-local
log.info("cycle.started")
# ... all subsequent log calls on this thread get the same trace_id

# On shutdown:
from observability import flush_logs
flush_logs()
```

**Query logs with DuckDB:**
```python
import duckdb
conn = duckdb.connect("logs.duckdb")
# Find all budget blocks today
conn.execute("SELECT * FROM logs WHERE event LIKE 'usage_meter.block%' AND timestamp::DATE = current_date").df()
# Replay a prediction cycle
conn.execute("SELECT * FROM logs WHERE trace_id = '3a7f9b' ORDER BY timestamp").df()
```

### `registry/model_registry.py` — Model Registry

Scaffolded now, first populated in Phase 3. Key operations:

```python
from registry import ModelRegistry

registry = ModelRegistry()

# Phase 3: Register a training run (called when cluster job completes)
run_id = registry.register_run(
    model_type="tft_core",             # One of MODEL_TYPES
    artifact_dir=Path("..."),          # Where cluster wrote the artifacts
    metrics={"sharpe_overall": 1.15, "sharpe_vix_low": 1.31, ...},
    config={"training_start": "2022-01-01", "training_end": "2025-03-01"},
    slurm_job_id="12345678",
    tag="tft_core_v1_20250315_sharpe1.15",
)

# Run the champion/challenger gate
promoted = registry.promote_champion(challenger_id=run_id)

# Emergency rollback
registry.rollback(run_id="run_20250201_abc123")
```

**Archival logic:** When live versions exceed `max_live_versions` (default 12), oldest non-champion versions have their artifact files moved to `registry/archive/`. The metadata row in `registry.duckdb` is never deleted — you can always roll back to any version. The champion is never archived while it's champion.

---

## Setup Instructions

### 1. Clone and create virtual environment

```bash
git clone <your-repo-url> argus
cd argus
python3.11 -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows
```

### 2. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **TA-Lib note:** Requires C library first.
> Ubuntu: `sudo apt-get install ta-lib`
> macOS: `brew install ta-lib`
> Then: `pip install TA-Lib==0.4.32`

> **PyTorch with CUDA (optional for local GPU):**
> `pip install torch==2.5.1+cu121 --index-url https://download.pytorch.org/whl/cu121`

### 3. Configure API keys

```bash
cp .env.example .env
# Edit .env with your actual keys
```

### 4. Initialize storage

```bash
python scripts/init_storage.py
```

### 5. Run Phase 0 validation

```bash
python scripts/validate_phase0.py
```

### 6. Run unit tests

```bash
pytest tests/test_usage_meter.py -v
pytest tests/test_usage_meter.py -v --cov=meter --cov-report=term-missing
```

### 7. Purdue cluster gate (do this on Purdue login node)

```bash
# Copy project to Purdue (example using scp)
scp -r . username@anvil.rcac.purdue.edu:~/argus/

# On Purdue login node:
cd ~/argus
sbatch cluster/test_job.slurm
squeue -u $USER
cat cluster/output/argus_phase0_test_<JOBID>.log
```

---

## Running the Phase 0 Validation

```bash
python scripts/validate_phase0.py
```

The script runs 9 check groups and reports `PASS / FAIL / SKIP` per check:

| # | Check | PASS means |
|---|---|---|
| 1 | Python version | Python 3.11+ installed |
| 2 | Required packages | All dependencies importable |
| 3 | .env + API keys | Keys present (SKIP if not yet obtained) |
| 4 | UsageMeter logic | APPROVED/DEGRADE/BLOCK fire correctly |
| 5 | Structured logging | DuckDB log write succeeds |
| 6 | Storage initialization | All dirs and schemas exist |
| 7 | Purdue GenAPI | Test call succeeds, latency measured |
| 8 | API key validation | Each key makes a successful test call |
| 9 | SLURM script | Script exists; submission instructions printed |

**SKIP is not a failure** — it means a key isn't set yet. Fix FAIL items before proceeding to Phase 1.

---

## Directory Structure

```
argus/
├── .env                        # API keys — NEVER committed
├── .env.example                # Key template — committed
├── .gitignore
├── requirements.txt            # All dependencies, pinned
├── README.md                   # This file
│
├── config/
│   ├── budget.yaml             # API rate limits and thresholds (hot-reloadable)
│   └── live_config.yaml        # System runtime configuration (hot-reloadable)
│
├── meter/                      # [Phase 0] UsageMeter — cost enforcement
│   ├── __init__.py
│   └── usage_meter.py
│
├── observability/              # [Phase 0] Structured logging
│   ├── __init__.py
│   └── logger.py
│
├── registry/                   # [Phase 0 scaffold, Phase 3 populated]
│   ├── __init__.py
│   ├── model_registry.py       # Champion/challenger framework
│   ├── registry.duckdb         # Metadata (not committed)
│   ├── artifacts/              # Live model artifacts (not committed)
│   │   ├── tft_core/
│   │   ├── expert_calls/
│   │   ├── expert_puts/
│   │   ├── expert_long_equity/
│   │   ├── expert_short_sell/
│   │   └── meta_ensemble/
│   └── archive/                # Cold-archived model artifacts (not committed)
│
├── data/                       # [Phase 1] Market data (not committed)
│   ├── raw/
│   │   ├── cold/               # Historical Parquet: {ticker}/{year}/{month}.parquet
│   │   └── hot/                # Rolling 60-day: {ticker}/latest.parquet
│   ├── features/
│   │   └── store/              # Pre-computed feature vectors: {ticker}/{date}.parquet
│   └── impact_vectors/         # LLM-encoded vectors: {date}/{source}.parquet
│
├── data/
│   ├── __init__.py
│   ├── audit.py                # Point-in-time audit suite
│   ├── repository.py           # Required repository interface layer
│   └── connectors/
│       ├── __init__.py
│       ├── base.py
│       ├── polygon.py
│       ├── yfinance_fallback.py
│       ├── fred.py
│       ├── edgar.py
│       ├── rss_feeds.py
│       └── alternative.py
│
├── features/                   # [Phase 2 starter]
│   ├── __init__.py
│   ├── technical.py            # Technical indicators from OHLCV
│   ├── finbert_pipeline.py     # Historical sentiment aggregation boundary
│   ├── macro_features.py       # Latest available macro series feature aggregation
│   ├── insider_features.py     # Insider and congressional filing-derived features
│   └── feature_store.py        # Point-in-time-safe daily feature writer
│
├── models/                     # [Phase 3] Model implementations
│   ├── baselines.py            # Buy-and-hold SPY + simple momentum
│   ├── tft_core.py             # Temporal Fusion Transformer (cluster training)
│   ├── expert_calls.py
│   ├── expert_puts.py
│   ├── expert_long_equity.py
│   ├── expert_short_sell.py
│   └── meta_ensemble.py        # Regime-conditional expert weighting
│
├── sentinel/                   # [Phase 3] Reactive monitoring
│   └── sentinel.py
│
├── retraining/                 # [Phase 5] Continuous learning pipeline
│   ├── scheduler.py
│   ├── drift_detector.py
│   └── walk_forward.py
│
├── backtest/                   # [Phase 4] Vectorized backtester
│   └── backtester.py
│
├── execution/                  # [Phase 3] Alpaca paper trading integration
│   ├── alpaca_client.py
│   ├── position_manager.py
│   └── risk_engine.py
│
├── cluster/                    # SLURM job scripts (committed)
│   ├── test_job.slurm          # Phase 0 gate validation
│   ├── train_tft.slurm         # [Phase 3]
│   ├── train_experts.slurm     # [Phase 3]
│   ├── train_meta.slurm        # [Phase 3]
│   └── output/                 # SLURM output logs (not committed)
│
├── scripts/
│   ├── init_storage.py         # Initialize DuckDB schemas and Parquet dirs
│   ├── ingest_daily.py         # Phase 1 ingestion orchestrator
│   ├── validate_phase0.py      # Phase 0 gate validation runner
│   ├── validate_phase1.py      # Phase 1 gate validation runner
│   ├── build_features.py       # Phase 2 starter feature builder
│   └── validate_phase2.py      # Phase 2 starter validation runner
│
├── tests/
│   ├── test_usage_meter.py     # Phase 0 — UsageMeter unit tests
│   ├── test_phase1.py          # Phase 1 data infrastructure tests
│   └── test_phase2.py          # Phase 2 starter feature tests
│
├── logs.duckdb                 # Structured log database (not committed)
└── meter.sqlite                # UsageMeter call history (not committed)
```

---

## Key Design Decisions

### LLM Temporal Isolation (Thesis Section 4.4)

The LLM encoder has parametric knowledge of events after its training cutoff. If you use it to re-encode historical articles for training features, the model "knows" what happened after the article was published — this silently inflates every backtest metric. **Argus solution:** LLM encoder runs only on articles arriving today. All historical features use FinBERT (a deterministic function of text content with no parametric future knowledge). The boundary is `system.live_start_date` in live_config.yaml.

### Point-in-Time Correctness (Thesis Section 3.5)

Every data record carries two timestamps:
- `event_time`: when the underlying event occurred
- `available_time`: when a market participant could actually have known this

All feature queries filter on `available_time`, never `event_time`. This prevents look-ahead from earnings revisions, late-filed Form 4s, and retroactive GDELT timestamp adjustments.

### Walk-Forward Only (Thesis Section 8.1)

Random train/test splits are architecturally prohibited. The minimum training window is 252 trading days. Each successive model benefits from a longer training history (expanding window). Survivorship bias is addressed by including delisted tickers.

### Free-First Design

Every data source operates on its free tier by default. The only optional paid tier is Polygon.io Starter ($29/mo) for Sentinel live mode and real-time options. All other capabilities work at full capacity on free tiers.

### Model Archival (Phase 0 Amendment)

The thesis said "model artifacts are never deleted." We amended this to: artifacts are cold-archived (not deleted) when live version count exceeds `max_live_versions`. Metadata is truly never deleted. Default is 12 live versions (~1 year of monthly retraining). Rollback to any archived version is a single command.

---

## Technology Stack

| Category | Technology | Notes |
|---|---|---|
| Language | Python 3.11+ | |
| Deep Learning | PyTorch + PyTorch Forecasting | TFT implementation |
| Inference | ONNX Runtime | 3-5x speedup over PyTorch for local inference |
| NLP (historical) | FinBERT (ProsusAI/finbert) | Deterministic; no future parametric knowledge |
| NLP (live only) | Purdue GenAPI → FinBERT fallback | Cross-asset reasoning for live data only |
| Budget Tracking | UsageMeter (custom) + SQLite | Phase 0 — built first |
| Training Compute | Purdue Cluster (SLURM) | Free institutional access |
| Cold Storage | Apache Parquet + DuckDB | Columnar; cluster-readable |
| Hot Storage | DuckDB in-memory | <100ms feature queries during market hours |
| API Budget DB | SQLite (meter.sqlite) | Call history for all sources |
| Log DB | DuckDB (logs.duckdb) | Queryable structured JSON logs |
| Model Registry | DuckDB (registry.duckdb) | Version metadata, promotion history |
| Scraping (static) | httpx + BeautifulSoup | |
| Scraping (dynamic) | Playwright (headless Chromium) | JS-rendered SEC/gov pages |
| RSS Ingestion | feedparser | Zero cost; near-real-time news |
| Price Data | Polygon.io free / yfinance fallback | |
| Macro Data | FRED API | Free; 800k+ series |
| Paper Trading | Alpaca Markets API | Free; realistic fills |
| Config Management | YAML + watchdog | Hot-reload <100ms |
| Logging | structlog + DuckDB sink | |
| Backend API | FastAPI | Phase 5 |
| Frontend | React + Recharts | Phase 5 |

---

## Phase Gate Criteria

### Phase 0 — Environment & Cost Infrastructure ✅

- [ ] UsageMeter correctly blocks at configured limits (automated unit tests pass)
- [ ] All API keys validate with test calls (SKIP acceptable for Phase 1)
- [ ] Purdue GenAPI latency measured and documented; rate limit confirmed
- [ ] Purdue cluster test SLURM job submits, runs, returns output
- [ ] Full environment reproducible from single setup script on clean machine
- [ ] DuckDB schema and Parquet directory structure initialized without errors

### Phase 1 — Data Infrastructure

- [ ] All data sources ingesting without errors for 5 consecutive days
- [ ] Point-in-time audit passes with zero look-ahead violations across 50 historical dates per source
- [ ] UsageMeter DEGRADE events fire correctly during real ingestion
- [ ] Repository interface layer: 100% coverage on all query methods
- [ ] Hot store query latency < 100ms on 60-day window for single ticker
- [ ] No raw DuckDB queries outside the repository interface layer

### Phase 2 — Feature Engineering

- [ ] Feature completeness > 99% (< 1% of ticker-days missing any required feature)
- [ ] LLM encoder ticker hallucination rate < 2% on 200-item validation set
- [ ] LLM encoder schema validation pass rate > 98%
- [ ] Temporal isolation confirmed: encoding_time >= article timestamp for every stored vector
- [ ] All features pass point-in-time audit with zero future data contamination
- [ ] Feature store precomputation completes < 10 minutes for full ticker universe at market open
- [ ] GenAPI usage per 1000 articles within expected budget projections

### Phase 3 — Baseline Models, TFT, MVP

- [ ] Baseline 1 (buy-and-hold SPY) and Baseline 2 (momentum) fully recorded before TFT training
- [ ] TFT walk-forward Sharpe > 0.8 on held-out evaluation period
- [ ] TFT shows positive alpha over Baseline 2 in at least 2 of 4 VIX regimes
- [ ] All four expert models pass individual Sharpe gates before meta-ensemble training
- [ ] Model Registry initialized with at least one champion per model type
- [ ] ONNX inference latency < 50ms per prediction on local machine
- [ ] MVP single-ticker paper trading running continuously for 3+ trading days
- [ ] Paper trade log showing 10+ completed prediction cycles with full feature attribution

### Phase 4 — Backtesting Engine

- [ ] Full-system backtest Sharpe > 1.0 on held-out evaluation period
- [ ] All VIX regimes documented with >= 30 days regime coverage each
- [ ] All expert models show positive Sharpe contribution to meta-ensemble
- [ ] Sentinel effectiveness measured; positive PnL delta confirmed
- [ ] Transaction costs modeled; backtest Sharpe > 0.8 net of costs
- [ ] Performance exceeds Baseline 2 by >= 0.3 Sharpe units net of costs

### Phase 5 — Full Application & Continuous Operation

- [ ] System runs 72 consecutive hours without manual intervention or unhandled errors
- [ ] ModelOps dashboard shows accurate real-time data for all panels including API Usage
- [ ] Alpaca paper trading active, producing daily signals across full ticker universe
- [ ] Live config change propagates to all modules within 100ms without process restart
- [ ] First scheduled retraining SLURM job completes, produces valid challenger artifact
- [ ] Champion/challenger promotion gate executes automatically, logged to Model Registry
- [ ] Drift detection monitoring active with >= 1 full 5-day window completed
- [ ] API Usage panel showing all sources within budget; no BLOCK events in 72-hour run

---

## Data Sources

| Source | Tier | Per-day Limit | What It Provides | Phase |
|---|---|---|---|---|
| Polygon.io (EOD) | Free | 5 req/min | OHLCV price/volume | 1 |
| yfinance | Unofficial | ~500/day self-limit | Historical price fallback | 1 |
| FRED API | Free | Unlimited | 800k+ macro series | 1 |
| SEC EDGAR | Free | 10 req/sec max | Form 4, 8-K filings | 1 |
| Alpaca Paper | Free | 200 req/min | Paper trading execution | 3 |
| RSS Feeds | Free | Self-limited | Reuters, AP, CNBC, etc. | 1 |
| GDELT | Free | Self-limited | Global news events | 1 |
| StockTwits | Free | 60 req/hr | Social sentiment | 1 |
| Reddit API | Free | 100 req/min | Social signals (live only) | 1 |
| Google Trends | Unofficial | ~100/day | Retail attention proxy | 1 |
| Capitol Trades | Free | 100 req/day | Congressional disclosures | 1 |
| Quiver Quant | Free | Unconfirmed | Congressional trade data | 1 |
| Tradier | Free (account req.) | Unconfirmed | Options chain | 1 |
| USASpending.gov | Free | None stated | Federal contracts | 1 |
| Purdue GenAPI | Institutional | TBD (confirm Phase 0) | LLM encoding (live only) | 2 |

---

## Known Risks

| Risk | Mitigation |
|---|---|
| LLM look-ahead leakage | LLM encoder is strictly live-only; FinBERT-only for all historical features; temporal isolation audit |
| Survivorship bias | Include delisted tickers in historical universe |
| Data layer look-ahead | available_time enforcement on all feature queries; point-in-time audit suite |
| TFT fails to beat momentum | Hard gate in Phase 3; architecture reviewed if gate fails |
| GenAPI rate limit unknown | Rate limit confirmed in Phase 0 gate; tiered fallback always available |
| Purdue cluster queue delays | Weekend submissions; fine-tuning fallback on local GPU if >2 weeks delayed |
| Congressional filing delay | Confirming signal only; 30-45 day delay tracked per filer |
| Crisis regime sample scarcity | Falls back to high-VIX weights; confidence levels documented in dashboard |
| Model artifact storage growth | Configurable max_live_versions (default 12) with automatic cold archival |
| API cost overrun | UsageMeter hard blocks at 80-95% of limits; GenAPI degrades to FinBERT at 50% |

---

*Argus thesis: `Argus_Thesis_v4_Final.md` — always the authoritative spec for architecture decisions.*
