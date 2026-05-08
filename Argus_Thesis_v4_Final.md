**ARGUS**

_Multi-Modal Market Prediction System_

A Modular, Explainable, and Regime-Aware Ensemble Architecture

_A Research Thesis_

Quantitative Finance and Machine Learning Systems

**2025 - Version 4.0 (Final Draft)**

_github.com/argus_

_Free-First Design | Institutional Compute | Fully Reproducible_

# Abstract

This thesis presents the complete design, architecture, and implementation plan for Argus - a locally-deployed, research-grade multi-modal market prediction system. Argus fuses price and volume data, options market signals, structured news sentiment, macroeconomic indicators, SEC insider filings, congressional financial disclosures, and social signals into a unified, modular machine learning pipeline. Every component is independently deployable, independently disableable via hot-reloadable configuration, and fully observable through structured JSON logging.

The system is governed by a free-first design philosophy: every data source is selected for its free-tier viability, a dedicated UsageMeter module enforces API budget limits in real time before any external call is made, and model training is performed on Purdue University's data cluster infrastructure at no personal cost. The design is fully reproducible by any researcher with access to free data sources and institutional or free-tier LLM API keys.

The core prediction engine employs a Temporal Fusion Transformer (TFT) architecture augmented by a Mixture of Experts (MoE) layer comprising four specialist sub-models: calls expert, puts expert, long equity expert, and short/sell expert. A large language model encoder pipeline converts incoming unstructured news into structured impact vectors with cross-asset, time-horizon, and confidence dimensions. Critically, the LLM encoder is applied only to new data at ingestion time - not to historical data - to prevent look-ahead leakage through the model's post-training world knowledge. All historical training features use FinBERT-only encoding, which is a deterministic function of text content with no parametric knowledge of future events.

A continuous learning architecture governs the full model lifecycle: new market data is ingested daily, models are retrained on a scheduled walk-forward cadence using Purdue cluster compute, and a Model Registry enforces champion/challenger promotion gates before any retrained model reaches production. Drift detection triggers unscheduled retraining when live performance degrades. This ensures Argus adapts to evolving market regimes without human intervention.

All live validation is conducted via Alpaca paper trading. Every phase of development has explicit, measurable gate criteria that must pass before the next phase begins. The primary research target is a risk-adjusted return exceeding Sharpe 1.0 in live paper trading simulation, validated against a simple momentum baseline and buy-and-hold SPY benchmark.

# 1\. Introduction

## 1.1 Motivation and Project Name

Argus is named for the hundred-eyed giant of Greek mythology - an entity that never slept and watched everything simultaneously. The name captures the core design philosophy: continuous, multi-directional observation of heterogeneous market signals, fused into coherent predictive intelligence.

Modern financial markets generate an extraordinary volume and variety of signal types simultaneously. Price and volume data, news articles, regulatory filings, macroeconomic releases, social media discussions, options market activity, insider transactions, and congressional disclosures all carry information relevant to asset valuation. The vast majority of retail and semi-professional trading systems rely on a narrow subset of these signals. Argus is motivated by the hypothesis that fusing these heterogeneous modalities, reasoning about their interactions, and dynamically weighting their contributions based on prevailing market regime will produce measurable alpha over single-modal baselines.

Argus is primarily a learning and research platform. It is an exploration of what is possible when modern machine learning, open data infrastructure, and institutional compute are combined by a solo researcher operating on a zero personal budget. Every architectural decision is made with reproducibility in mind: if you have a university affiliation providing cluster access and LLM API keys, you should be able to build this system entirely for free.

## 1.2 Research Objectives

Argus pursues the following primary research objectives:

- Design and implement a modular, extensible multi-modal market prediction pipeline capable of near-real-time heterogeneous data ingestion with documented free-tier operation at every layer.
- Build a UsageMeter cost-monitoring infrastructure layer before any data ingestion code is written, ensuring zero unintended API costs throughout development and operation.
- Develop an LLM-based structured impact encoder for live incoming data only, with FinBERT as the sole historical training feature pipeline, eliminating LLM look-ahead leakage from all backtests.
- Establish simple momentum and buy-and-hold baselines before any advanced model training, so that each architectural addition is evaluated against a meaningful benchmark.
- Train and evaluate four specialist expert models within a Mixture of Experts architecture using Purdue cluster compute, each independently tunable and disableable.
- Implement a continuous learning pipeline: scheduled walk-forward retraining, drift-triggered unscheduled retraining, and automated champion/challenger model promotion.
- Implement a Model Registry with champion/challenger comparison to prevent silent model degradation across retraining cycles.
- Deploy a Sentinel reactive monitoring module for event-driven position management independent of the scheduled prediction cycle.
- Validate all predictions against live market data using Alpaca paper trading with walk-forward validation enforced exclusively.
- Define and enforce measurable phase gate criteria so that each development stage produces a verified deliverable before the next begins.
- Achieve Sharpe greater than 1.0 in live paper trading simulation, demonstrating improvement over the momentum baseline.
- Deliver production-grade observability including real-time API usage dashboards, structured JSON logging, hot-reloadable configuration, and a ModelOps dashboard.

## 1.3 Scope and Limitations

Argus is scoped as a research and simulation platform targeting U.S. equity and options markets. Live trading with real capital is an explicit out-of-scope objective for Phases 0 through 5. Sub-second high-frequency trading is out of scope; the minimum prediction horizon is one trading day.

Known limitations: congressional filing delays of 30 to 45 days reduce insider and congressional signals to confirming-only signals with limited predictive value; partial alpha decay in social sentiment signals since 2021; potential regime distribution mismatch between historical training data and future market conditions; and Polygon.io free tier constraints that limit the Sentinel module to end-of-day evaluation mode unless the optional paid Starter tier is activated.

LinkedIn and Indeed job-posting scraping are out of scope due to terms-of-service risk and scraper fragility. Job signal is approximated via Google Trends company name search volume and StockTwits message velocity. Reddit historical data via Pushshift is treated as unavailable post-2023 and social signals in training features are replaced with FinBERT news sentiment. Social media signals from the Reddit and StockTwits live APIs are used for current inference only.

# 2\. System Architecture Overview

## 2.1 Architectural Principles

Argus is built on five core architectural principles. First, modularity: every component is independently deployable, testable, and disableable without restarting the system. Second, observability: every decision at every layer emits a structured JSON log entry queryable by DuckDB. Third, hot-reconfigurability: a YAML live config file controls all runtime behavior and reloads without process restart. Fourth, performance by design: storage, inference, and data access patterns are designed for long-term scalability with clean abstraction layers that allow component replacement as the system grows. Fifth, cost sovereignty: no external API call is made without first passing through the UsageMeter budget enforcement layer, and every component has a documented free-tier operating mode.

## 2.2 Compute Architecture

Argus operates across two compute environments with clearly separated responsibilities.

The local machine (minimum RTX 3060 12GB GPU, 32 GB RAM, NVMe SSD) handles: live data ingestion during market hours, real-time feature computation and LLM encoding of incoming news, Sentinel reactive monitoring, ONNX inference for live predictions, the ModelOps dashboard, and the Alpaca paper trading interface. The local machine never runs full model training.

The Purdue data cluster handles: all full model training runs for the TFT, all four expert models, and the meta-ensemble; walk-forward retraining cycles; large-scale historical data processing; and hyperparameter search. Trained model artifacts (ONNX exports and PyTorch checkpoints) are transferred back to the local machine for inference. Cluster jobs are submitted via standard SLURM job scripts stored in the repository under cluster/ and are designed to complete within a single job allocation window.

This separation ensures that local inference latency is never impacted by a training job, and that training is never bottlenecked by local GPU memory. It also means that anyone with Purdue cluster access can reproduce every training result from the published SLURM scripts and data pipeline.

## 2.3 High-Level Layer Architecture

The system is organized into six horizontal layers. Layer 0 is built first and underpins every other layer.

| **Layer**                | **Components**                                                                                                                                | **Primary Technology**                           | **Compute**                            |
| ------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------ | -------------------------------------- |
| 0\. Cost and Environment | UsageMeter, budget config, API registry, fallback router, environment setup                                                                   | Python, YAML, SQLite                             | Local                                  |
| 1\. Data Infrastructure  | Ingestion connectors, storage engine, point-in-time audit, hot/cold separation, repository interface                                          | httpx, Playwright, feedparser, DuckDB, Parquet   | Local                                  |
| 2\. Feature Engineering  | Technical indicators, FinBERT pipeline (historical), LLM encoder (live only), options features, insider signal, macro features, feature store | pandas, TA-Lib, sentence-transformers, FinBERT   | Local / Cluster                        |
| 3\. Model Layer          | Baseline models, core TFT, four expert models, meta-ensemble, Model Registry, continuous learning pipeline, Sentinel                          | PyTorch, PyTorch Forecasting, ONNX, scikit-learn | Cluster (training) / Local (inference) |
| 4\. Execution Layer      | Alpaca paper trading, position manager, risk controls, order router                                                                           | Alpaca API, custom risk engine                   | Local                                  |
| 5\. Observability Layer  | Structured logging, hot-reload config watcher, ModelOps dashboard, API usage dashboard, log query engine                                      | structlog, watchdog, FastAPI, React, Recharts    | Local                                  |

## 2.4 Data Flow

Raw data is ingested by Layer 1 connectors, which request budget clearance from the UsageMeter before making any external call. Approved calls write to partitioned Parquet files. The Feature Engineering layer reads from Parquet via DuckDB, computes the full feature vector per ticker using FinBERT for all historical text data, and writes results to a feature store. New live data arriving from today's ingestion cycle passes through the LLM encoder for richer impact vectors, which are stored with their encoding timestamp for audit purposes.

The Model Layer reads from the feature store and produces prediction distributions via ONNX inference on locally cached model artifacts. The Meta-Ensemble routes signals to the Execution Layer, which submits recommendations to Alpaca. The Sentinel module runs as a parallel process consuming tick data and injecting reactive signals into the execution queue independently of the scheduled prediction cycle. The continuous learning pipeline runs on the Purdue cluster on a scheduled cadence and on drift-triggered unscheduled runs, producing new model artifacts that pass through the Model Registry before replacing the production champion.

## 2.5 Repository Structure

argus/ cluster/ # SLURM job scripts for Purdue cluster training runs config/ # Live YAML config files (hot-reloadable) data/ # Ingestion connectors per source features/ # Feature engineering pipeline models/ # TFT, expert models, meta-ensemble registry/ # Model Registry and champion/challenger framework retraining/ # Continuous learning pipeline, drift detection, scheduler sentinel/ # Reactive monitoring module backtest/ # Vectorized walk-forward backtester execution/ # Alpaca integration, position manager observability/ # Logging, config watcher, dashboard API frontend/ # React ModelOps dashboard scripts/ # Data download, training, eval utilities tests/ # Per-module test suites meter/ # UsageMeter module and budget configuration

# 3\. Data Infrastructure

## 3.1 Design Philosophy

The data infrastructure is the most critical layer of Argus. Errors introduced here - survivorship bias, look-ahead leakage, timezone misalignment, split-adjustment errors - corrupt every downstream model regardless of architectural sophistication. The data layer is therefore the most heavily tested component of the system, with a dedicated point-in-time audit suite that runs against every historical data pull.

All data is stored as partitioned Apache Parquet files on local disk, queryable via DuckDB. Data access is abstracted behind a repository interface layer - no raw DuckDB queries appear in feature engineering or model code. This ensures the storage backend can be migrated without touching any downstream code.

## 3.2 Free-First Data Source Policy

Every data source in Argus operates on its free tier by default. The following table documents every source, its free tier constraints, what functionality is lost on the free tier, and the optional paid upgrade path. The UsageMeter enforces these limits automatically.

| **Source**               | **Free Tier Limits**                                                              | **Free Tier Loss**                                    | **Optional Paid Upgrade**      |
| ------------------------ | --------------------------------------------------------------------------------- | ----------------------------------------------------- | ------------------------------ |
| Polygon.io               | 5 REST req/min; EOD data only; no WebSocket; no options chain                     | Real-time Sentinel, live options data                 | \$29/month Starter             |
| yfinance                 | Unofficial Yahoo scraper; no published rate limit; unreliable for production      | Reliability - training use only, never live inference | Use Polygon paid tier          |
| FRED API                 | Unlimited; completely free with API key registration                              | Nothing                                               | Not applicable                 |
| EDGAR (SEC)              | Free government resource; 10 req/sec maximum per SEC policy                       | Nothing within policy limits                          | Not applicable                 |
| Alpaca Paper Trading     | Free; 200 req/min                                                                 | Nothing for simulation purposes                       | Not applicable                 |
| Reddit API               | 100 req/min with free application key; historical Pushshift unavailable post-2023 | Historical social training data - not used            | Not recommended                |
| StockTwits               | 60 req/hour unauthenticated public API                                            | Higher volume polling                                 | API partner tier               |
| Google Trends (pytrends) | Unofficial scraper; approximately 100 req/day before throttling                   | Scale                                                 | Not available                  |
| Capitol Trades API       | 100 req/day free tier                                                             | Higher frequency polling                              | Paid plans available           |
| Quiver Quantitative      | Free endpoints for congressional trade data                                       | Breadth of data coverage                              | Paid plan                      |
| Tradier Brokerage        | Free options chain API upon opening a free brokerage account                      | Nothing for options chain access                      | Not applicable                 |
| USASpending.gov          | Completely free government API; no stated rate limits                             | Nothing                                               | Not applicable                 |
| GDELT                    | Completely free; 15-minute update file HTTP downloads                             | Nothing                                               | Not applicable                 |
| Purdue GenAPI            | Free with institutional access; rate limit confirmed during Phase 0               | Scale of LLM encoding calls                           | Not applicable - institutional |
| Purdue Data Cluster      | Free with institutional access; governed by allocation policy                     | Training compute scale beyond allocation              | Not applicable - institutional |

The Sentinel live mode requires Polygon.io Starter tier at \$29 per month for WebSocket access. In free-tier mode, Sentinel evaluates positions at end of day using delayed EOD data. All other system features operate at full capability on the free tier. The config flag sentinel.mode toggles between live and eod behavior.

## 3.3 Hot vs Cold Storage Separation

The data store is split into two tiers. Cold storage contains historical training data organized by ticker and year, written once and read occasionally during training runs on the cluster. Hot storage contains the most recent 60 days of data for all live tickers and is kept partially in memory during market hours on the local machine. The partition strategy for Parquet files is: ticker / year / month.parquet. DuckDB's columnar predicate pushdown eliminates unnecessary I/O on filtered queries.

## 3.4 Data Sources and Ingestion Methods

### 3.4.1 Price and Volume Data

Polygon.io serves as the primary price and volume data source. The free tier provides end-of-day OHLCV data sufficient for model training. The optional Starter tier provides real-time WebSocket data required for Sentinel live mode. yfinance is a fallback for historical training data only and is never used for live inference. All price data calls route through the UsageMeter before execution.

### 3.4.2 News Data

News ingestion uses a multi-source pipeline designed to maximize coverage without relying on expensive commercial news APIs. The primary mechanism is RSS feed aggregation using feedparser, consuming feeds from Reuters, AP, CNBC, MarketWatch, Seeking Alpha, Yahoo Finance News, and Bloomberg's public feed. RSS is the intended consumption method for these sources, carries no terms-of-service risk, and provides near-real-time headline delivery at zero API cost.

GDELT supplements RSS with broader global coverage via 15-minute HTTP update file downloads at no cost. GDELT is noisy relative to financial-specific sources and requires heavier filtering, but provides valuable coverage of geopolitical and macroeconomic events. For targeted scraping of high-value public pages such as SEC announcement pages and government contract award databases, Playwright handles JavaScript-rendered content with respectful rate limiting of one to two seconds between requests.

### 3.4.3 Social Sentiment Data

StockTwits provides the primary social sentiment signal via free public API endpoints exposing message volume and bull/bear ratios per ticker. The Reddit API provides live social signals within the free rate limit of 100 requests per minute. Reddit historical data is not used in training features due to Pushshift unavailability. Google Trends search volume is accessed via pytrends at conservative request rates and serves as both a retail attention proxy and a proxy for job-posting signal. Social signals are supplementary to the primary alpha from the TFT cross-modal fusion.

### 3.4.4 Options Market Data

Options chain data is sourced from Polygon.io Starter tier or Tradier, which provides free options chain access upon opening a free brokerage account. Key derived signals include implied volatility rank, put/call volume ratio, put/call open interest ratio, gamma exposure at key strikes, delta-adjusted open interest, and max pain per expiration. Options features are disabled when operating in free-tier mode without Tradier or Polygon Starter access.

### 3.4.5 Macroeconomic Data

The Federal Reserve Economic Data API is the primary macroeconomic source and the highest-reliability data source in the system. It is completely free, covers over 800,000 economic time series, and has no meaningful rate limit. Key series include: Federal Funds Rate, 2-year and 10-year Treasury yields and their spread, CPI and PCE versus consensus estimate, Non-Farm Payrolls, ISM Manufacturing and Services PMI, VIX and VIX term structure, HYG/LQD credit spread proxy, DXY dollar index, WTI crude oil, and gold spot price. BLS.gov and Census Bureau APIs supplement FRED at no cost.

### 3.4.6 Congressional and Insider Trade Data

SEC Form 4 insider transaction filings are ingested via the EDGAR REST API within the 10 requests per second policy limit. Congressional STOCK Act disclosures are sourced from Capitol Trades free tier and Quiver Quantitative free endpoints. All signals from these sources are treating as confirming inputs only due to the mandatory 30 to 45 day filing delay, which is tracked per filer and incorporated into signal weighting.

### 3.4.7 Alternative Data

USASpending.gov provides federal contract award data via a completely free API, representing a materially underused signal for defense, aerospace, and government technology contractors. FDA PDUFA dates are publicly available and represent high-impact known-date catalysts for biotech positions. Google Trends search volume provides the job-signal proxy that replaces the LinkedIn and Indeed scraping removed from scope.

## 3.5 Point-in-Time Correctness

Every record stored in Argus carries two timestamps: event_time (when the underlying event occurred) and available_time (when the data was actually available to a market participant). Queries for feature computation always filter on available_time, never event_time. This distinction prevents look-ahead leakage from: earnings revisions published after the reporting period, Form 4 filings with transaction dates earlier than filing dates, GDELT articles with adjusted timestamps, and corporate action adjustments applied retroactively.

A dedicated point-in-time audit suite runs automatically after every historical data pull. The audit queries each data source for a sample of historical dates and verifies that no record has an available_time later than the query date. Any audit failure blocks the affected data source from being used in model training until the issue is resolved and re-audited.

# 4\. Feature Engineering

## 4.1 Feature Categories and Pipeline Design

The feature engineering layer transforms raw ingested data into numerical representations consumed by the model layer. Features are organized into eight categories. All feature computation uses a point-in-time-safe pipeline with walk-forward enforcement - no feature uses data that would not have been available at prediction time. The feature store pre-computes and caches the full feature vector per ticker at market open each day; Sentinel's reactive queries hit this cache rather than recomputing from raw Parquet.

## 4.2 Price and Microstructure Features

Technical indicators cover four signal families: trend indicators including EMA and SMA crossovers, ADX, and Ichimoku cloud components; momentum indicators including RSI, MACD histogram, Stochastic %K/%D, Rate of Change, and Williams %R; volume indicators including OBV, VWAP deviation, Money Flow Index, and Accumulation/Distribution Line; and volatility indicators including Bollinger Band width and position, ATR normalized by price, Keltner Channel deviation, and Donchian Channel breakout flag. Mean reversion features include rolling z-score of price versus 20, 50, and 200-day mean and the Hurst exponent, which classifies trending versus mean-reverting regime per ticker. Market microstructure features include bid-ask spread proxy, short interest as percentage of float, and days-to-cover.

## 4.3 Options-Derived Features

Options market signals provide some of the highest-quality forward-looking information available in public data. Implied volatility rank measures current IV against its 52-week range. The IV versus realized volatility spread flags when the options market is pricing in significantly more or less movement than recent history justifies. Put/call volume ratio and put/call open interest ratio capture aggregate directional sentiment. Gamma exposure at key strikes reveals where market maker hedging flows create natural support and resistance levels. Max pain per expiration is the strike price at which the maximum number of option contracts expire worthless, serving as a gravitational signal near expiration. These features are gated by a configuration flag and disabled in free-tier mode without options data access.

## 4.4 LLM-Based Structured Impact Encoder - Temporal Isolation Architecture

**The Core Problem: LLM Look-Ahead Leakage**

Any approach that uses a modern LLM to encode historical news articles for training feature generation introduces a critical research validity problem. A language model prompted with a news article from March 2022 has been trained on data that includes post-2022 events and market outcomes. Its 'impact assessment' of that article is contaminated by post-event parametric knowledge. This is look-ahead leakage through the model's weights rather than its context window, and it cannot be fixed by filtering the prompt. It would silently inflate every backtest metric.

**The Argus Solution: Strict Temporal Isolation**

The LLM encoder in Argus is applied exclusively to new data at ingestion time - articles and filings that arrive today, from today's ingestion run. The LLM encodes these items as they arrive, with no future knowledge available at that moment. The encoded impact vectors are stored in the feature store with their available_time timestamp. All historical data used to build the training feature set uses FinBERT-only sentiment scoring, which is a deterministic function of text content with no parametric world knowledge of subsequent events.

This design preserves the LLM's cross-asset reasoning value for live inference while producing a historically clean training dataset. The model learns from FinBERT-derived features during training and receives LLM-enhanced features only at live prediction time. The transition point between FinBERT-only history and LLM-enhanced live data is the date Argus first goes live, stored in the system config as system.live_start_date.

Each LLM-encoded item produces a structured JSON impact vector:

{ "affected_tickers": \["NVDA", "AMD"\], "affected_sectors": \["semiconductors", "AI_infrastructure"\], "impact_direction": "positive", "confidence": 0.82, "time_horizon": "short", "magnitude": 0.65, "event_type": "regulatory", "contrarian_risk": 0.18, "related_macro_series": \["PCE", "FEDFUNDS"\], "source_credibility": 0.91, "reasoning_summary": "Export restriction lifted on H100 GPUs...", "timestamp": "2025-03-15T09:32:00Z", "encoder_model": "purdue-genapi-llama3", "encoding_time": "2025-03-15T09:32:05Z", "encoding_mode": "llm" }

The encoder_model field documents which LLM performed the encoding, enabling future reproducibility audits. The encoding_time confirms the temporal isolation: it must always be greater than or equal to the article timestamp. The encoding_mode field distinguishes LLM-encoded items from FinBERT-fallback items in analytical queries.

Purdue GenAPI is the designated LLM source. The UsageMeter tracks GenAPI call counts against the confirmed institutional rate limit established during Phase 0. When GenAPI budget falls below 50 percent of the daily limit, the tiered encoding policy automatically routes lower-priority sources to FinBERT-only encoding. High-credibility, high-impact sources such as SEC filings, Reuters, and AP always receive LLM encoding priority.

## 4.5 Sentiment Velocity Features

Sentiment velocity features capture the rate of change of aggregate sentiment across 1-hour, 4-hour, 1-day, and 3-day windows. Sentiment divergence - where news sentiment and social sentiment move in opposite directions - is flagged as a binary feature. Analyst revision momentum tracks the direction and acceleration of consensus EPS and revenue estimate changes.

## 4.6 Macro and Cross-Asset Features

Macroeconomic features include yield curve slope, VIX level and term structure slope, credit spread proxy, DXY, WTI crude, gold, and the Fed Funds rate. Each macro release generates an economic surprise feature: actual minus consensus estimate, normalized by historical standard deviation of surprises for that series. Earnings season calendar position is included as a known future covariate.

Cross-asset correlation features track rolling 20-day and 60-day correlations between each ticker and SPY, QQQ, its sector ETF, and its three closest peers. Correlation breakdown detection flags when a ticker's rolling correlation to its sector ETF drops below historical norms, often signaling that company-specific information is driving the stock independently of sector forces.

## 4.7 Congressional and Insider Behavior Features

Clustered insider buying - multiple insiders at the same company purchasing shares within a 30-day window - is the most predictive insider behavior feature and is treated as a strong positive confirming signal. C-suite departures are flagged as negative signals. Activist investor 13D/13G filings are encoded as known catalyst events. Each tracked congressional filer maintains a rolling performance ledger; their historical 5, 20, and 60-day predictive accuracy determines their signal weight in the meta-ensemble. Due to the mandatory 30 to 45 day filing delay, all signals from this module are confirming inputs only.

## 4.8 Alternative Data Features

Federal contract award data from USASpending.gov generates ticker-level signals for defense and government technology companies. FDA PDUFA date proximity generates a time-to-event feature for biotech positions. Google Trends search volume serves as both a retail attention proxy and a job-signal proxy.

# 5\. Model Layer: Mixture of Experts Architecture

## 5.1 Baseline Models - Required Before TFT Training

Two baseline models must be implemented and evaluated before any TFT or expert model training begins. These baselines define the floor against which every subsequent model is measured. If a more complex model does not clearly beat the baseline, the added complexity is not justified.

Baseline 1 - Buy-and-Hold SPY: A passive long position in SPY held for the entire walk-forward evaluation period. Metrics recorded: annualized Sharpe, maximum drawdown, and Calmar ratio. This is the minimum floor.

Baseline 2 - Simple Momentum: A rule-based strategy that goes long the top quintile of 30-day price momentum stocks from the ticker universe and short the bottom quintile, rebalanced weekly. Transaction costs are modeled at a realistic spread assumption per liquidity tier. This is the benchmark that machine learning must meaningfully exceed to justify its complexity.

Gate criterion: The TFT may not proceed to meta-ensemble training unless it demonstrates positive risk-adjusted alpha over Baseline 2 in at least two of four VIX regimes during walk-forward validation. If the TFT fails this gate, the feature set and architecture are reviewed before additional expert model complexity is added.

## 5.2 Core TFT Architecture

The Temporal Fusion Transformer is selected as the primary prediction architecture for three reasons: its native handling of heterogeneous input types including static entity metadata, known future covariates, and unknown past time-series; its multi-horizon quantile output capability; and its attention-based variable importance mechanism, which provides interpretable feature attribution at inference time. The TFT is implemented via PyTorch Forecasting and trained on the Purdue cluster.

Static entity features include sector classification, market cap bucket, index membership, and options market liquidity tier. Known future covariates include earnings date proximity, FOMC meeting date proximity, option expiration date proximity, and FDA PDUFA dates for biotech tickers. Unknown past inputs comprise the full feature vector from the feature engineering layer. The model predicts direction class and a quantile-conditional risk-adjusted return distribution for 1-day, 5-day, and 20-day horizons. Raw price prediction is explicitly excluded.

Training on the Purdue cluster enables full retraining from scratch at each walk-forward step rather than being constrained to incremental fine-tuning. This produces cleaner walk-forward validation results because each fold's model is trained without any weight inheritance from prior folds. Cluster job scripts are parameterized for fold index, ticker universe, and feature version, and are committed to the repository under cluster/.

## 5.3 Specialist Expert Sub-Models

Four specialist expert models are trained on the same feature universe as the core TFT but with different target definitions, loss function weightings, and training data subsets optimized for their respective trade types. Each expert is trained as a separate cluster job and evaluated independently before meta-ensemble training begins.

| **Expert**         | **Target Definition**               | **Primary Feature Groups**                                                                    | **Key Evaluation Metric**       |
| ------------------ | ----------------------------------- | --------------------------------------------------------------------------------------------- | ------------------------------- |
| Calls Expert       | P(>2% upside within 5 days)         | Momentum, low IVR, catalyst proximity, positive LLM impact, low contrarian_risk               | Precision at confidence > 0.70  |
| Puts Expert        | P(>2% downside within 5 days)       | Deteriorating sentiment velocity, high IVR vs realized vol, Form 4 sells, negative LLM impact | Precision at confidence > 0.70  |
| Long Equity Expert | Risk-adjusted 20-day return (long)  | Fundamental momentum, macro regime, earnings revision trend, clustered insider buying         | Sharpe contribution to ensemble |
| Short/Sell Expert  | Risk-adjusted 20-day return (short) | Crowding metrics, overbought z-score, negative earnings revision, correlation breakdown       | Sharpe contribution to ensemble |

## 5.4 Meta-Ensemble and Regime-Conditional Weighting

A learned meta-ensemble model receives the output distributions of all four expert models plus the core TFT and produces final trade recommendations. The meta-ensemble is conditioned on the current VIX regime - low below 15, medium 15 to 25, high 25 to 35, and crisis above 35 - and learns regime-specific expert weights from walk-forward historical performance. An expert that underperforms in a given regime is automatically down-weighted.

Signal agreement across experts is explicitly tracked. High disagreement, defined as cross-expert output variance above a configurable threshold, reduces meta-ensemble position sizing confidence and is exposed as a real-time metric in the ModelOps dashboard. The crisis regime bucket has very few historical samples, limited primarily to 2008, 2020, and brief periods in 2022. Crisis-regime weights are treated as low-confidence and fall back to high-VIX weights when insufficient samples exist to produce reliable regime-specific estimates.

## 5.5 Sentinel Module - Reactive Monitoring

The Sentinel module runs as a parallel process providing event-driven reactive position management independent of the scheduled prediction cycle. It monitors all open positions and watchlist tickers continuously and fires evaluation requests to the meta-ensemble when configurable trigger conditions are met.

| **Trigger**            | **Condition**                                             | **Action**                                        |
| ---------------------- | --------------------------------------------------------- | ------------------------------------------------- |
| Rapid decline          | Position drops X% in Y minutes (configurable)             | Fire stop-loss evaluation; reduce size or close   |
| Rapid rise (watchlist) | Watchlist ticker rises X% in Y minutes                    | Flag to calls/long expert for opportunistic entry |
| Volume spike           | Volume greater than 3x 20-day average with price movement | Route to LLM encoder; re-evaluate position        |
| IV spike               | IV expands greater than Z% intraday                       | Flag to puts expert; potential pre-news signal    |
| Pre-market gap         | Gap up or down greater than threshold at open             | Immediate re-evaluation before market open        |
| News flash             | High-credibility RSS item mentions held ticker            | Route to LLM encoder; re-evaluate position        |
| Correlation break      | Ticker decouples from sector ETF intraday                 | Flag as potential company-specific event          |

Sentinel operates in two modes: Live Mode requires Polygon.io Starter tier WebSocket access; EOD Mode operates on the free tier and evaluates at end of each trading day. The config flag sentinel.mode controls the active mode. All Sentinel trigger events and resulting actions are logged with full context, and Sentinel thresholds are adjustable in real-time via the live config without restarting the process.

# 6\. Continuous Learning and Retraining Architecture

## 6.1 Philosophy

A model trained once and left in production will degrade. Market regimes shift, new signal relationships emerge, and the underlying data distribution evolves. Argus treats model retraining not as an occasional maintenance task but as a core, automated pipeline that runs on a defined cadence and responds dynamically to detected performance drift. The Purdue cluster makes full retraining economically feasible - there is no reason to cut corners with fine-tuning-only updates when a full retrain is available at no cost.

## 6.2 The Walk-Forward Training Window

Argus uses an expanding walk-forward training window. The first training run covers the minimum window of 252 trading days. Each subsequent scheduled retraining run expands the window to include all data up to the new training cutoff date, with the evaluation period advancing forward by the retraining interval. The training window never shrinks - all historical data is retained and used. This means each successive model benefits from a longer training history, which is particularly valuable for capturing rare regime data such as high-VIX and crisis periods.

The training cutoff date, evaluation period start and end, and all other window parameters are stored in the Model Registry record for every training run, making the exact training data range auditable and reproducible for any historical model version.

## 6.3 Scheduled Retraining Cadence

Scheduled retraining runs on a monthly cadence for the full model stack (TFT, all four experts, and meta-ensemble). Each monthly run is submitted as a SLURM job batch to the Purdue cluster on the first weekend of each month, when cluster utilization is typically lower. The batch produces a complete set of challenger models that pass through the Model Registry champion/challenger gate before any of them reach production.

The monthly cadence is the default and is configurable. During periods of elevated market volatility, the cadence may be temporarily increased to bi-weekly via the live config. During stable low-volatility periods, the cadence may be relaxed to quarterly to conserve cluster allocation. The current cadence is always visible in the ModelOps dashboard.

## 6.4 Drift Detection and Unscheduled Retraining

Scheduled retraining is not always sufficient. A significant regime shift can cause rapid model degradation that makes waiting for the next scheduled run unacceptable. The drift detection system monitors the following signals and triggers an unscheduled retraining job when predefined thresholds are crossed.

| **Drift Signal**             | **Detection Method**                                                                                      | **Threshold for Trigger**                                                           |
| ---------------------------- | --------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| Live Sharpe degradation      | Rolling 20-day paper trading Sharpe vs registry expected Sharpe for current VIX regime                    | Falls more than 1 standard deviation below expected for 5 consecutive trading days  |
| VIX regime transition        | VIX crosses regime boundary and stays there for 3 consecutive days                                        | Regime change confirmed after 3-day persistence                                     |
| Feature distribution shift   | Population Stability Index (PSI) computed daily on all input features vs training distribution            | PSI greater than 0.25 on any top-10 importance feature                              |
| Prediction calibration drift | Reliability diagram computed on rolling 63-day window; expected vs actual frequency per confidence bucket | Calibration error exceeds 0.10 on any confidence bucket                             |
| Expert disagreement surge    | Rolling 5-day average cross-expert output variance vs historical norm                                     | Variance exceeds 2 standard deviations above historical mean for 3 consecutive days |

When any drift threshold is crossed, an alert is logged to the observability database, the ModelOps dashboard displays a drift warning with the triggering signal highlighted, and a retraining job is automatically submitted to the Purdue cluster queue. The drift event, its triggering metrics, and the resulting retraining job ID are all stored in the Model Registry log for retrospective analysis.

## 6.5 New Data Integration

New market data is ingested daily during and after market hours by the Layer 1 connectors. This data follows two paths depending on its intended use.

For live inference, new data is processed by the feature engineering pipeline immediately upon ingestion and written to the hot store. LLM encoding of high-priority news items occurs within minutes of ingestion. The live prediction cycle at market open uses the most current available feature vectors, including any high-priority news items encoded since the prior day's close.

For training data, new data is written to the cold store in its raw partitioned Parquet form. The cluster training jobs read directly from this cold store. Because the cold store uses the same partition structure as the hot store and is accessed through the same repository interface layer, training jobs automatically benefit from any new data that has been ingested since the last training run without any additional pipeline steps. The training window configuration in the SLURM job script determines how far back each job reads.

There is no manual step required to include new data in the next training run. The pipeline is designed so that daily ingestion automatically feeds the next scheduled retraining with no human intervention beyond submitting the monthly SLURM job.

## 6.6 Model Versioning and Rollback

Every training run produces a complete, independently executable model artifact that is stored permanently in the Model Registry. Model artifacts are never deleted. This means rollback to any prior champion is always available within the time it takes to transfer the ONNX artifact from the registry to the local inference cache, typically under one minute.

If a newly promoted champion degrades in live paper trading in the days following promotion, the regression monitor will detect it and alert. Manual rollback is a single command that swaps the production artifact pointer in the registry. Automatic rollback is a future extension flagged in Section 13.

# 7\. Model Registry and Champion/Challenger Framework

## 7.1 Rationale

A naive retraining schedule - periodically retrain and replace - risks deploying a worse model than the one it replaces without detection. The Model Registry versions every training run and enforces a promotion gate before any model reaches production.

## 7.2 Training Run Artifacts

Every training run produces and saves: full model weights and optimizer state as a PyTorch checkpoint; ONNX export of the model for fast inference serving; complete feature set specification and normalization parameters; hyperparameter configuration and random seed; walk-forward validation metrics including Sharpe, max drawdown, Calmar, hit rate, and Precision at confidence 0.7; per-regime metrics in each VIX regime; feature importance rankings from TFT attention weights; training data range including start date, end date, and tickers covered; config snapshot active at training time; SLURM job ID and cluster node information for reproducibility; human-readable tag such as calls_expert_v4_2025-03-15_sharpe1.31; and timestamp and training duration.

## 7.3 Champion/Challenger Promotion Protocol

When a new model is trained as a challenger, it does not automatically replace the current production champion. Both champion and challenger are evaluated on the same held-out recent period of the most recent 63 trading days not included in either model's training data. The challenger must exceed the champion on overall walk-forward Sharpe and must not be worse than the champion in any VIX regime by more than a configurable degradation threshold defaulting to 0.1 Sharpe units. The promotion decision and full comparison metrics are written to the Model Registry log.

## 7.4 Regression Detection

A continuous regression monitor compares live paper trading Sharpe on a rolling 20-day basis against the registry's expected Sharpe for the current champion in the current VIX regime. If live performance falls more than one standard deviation below the expected range for five consecutive trading days, an alert is generated, the ModelOps dashboard displays a regression warning, and a drift-triggered retraining job is submitted to the cluster.

# 8\. Validation Methodology and Simulation

## 8.1 Walk-Forward Validation Protocol

Random train/test splits are prohibited throughout Argus. All model training and evaluation uses exclusively walk-forward validation. The model is trained on all data up to time T and evaluated on data from T+1 forward, with the training window expanded incrementally. The minimum training window is 252 trading days. Survivorship bias is addressed by including delisted tickers in the historical universe.

## 8.2 Alpaca Paper Trading Simulation

Live simulation runs exclusively via the Alpaca Markets paper trading API, providing realistic order execution simulation including slippage, fill rates, partial fills, and position tracking against real-time market data. The paper trading environment runs continuously during market hours. All paper trades are logged with full reasoning traces, feature attribution snapshots, and config state hashes.

## 8.3 Performance Metrics

| **Metric**                  | **Description**                                                       | **Target**                      |
| --------------------------- | --------------------------------------------------------------------- | ------------------------------- |
| Sharpe vs Momentum Baseline | Annualized risk-adjusted return delta over Baseline 2                 | Greater than 0.3 above baseline |
| Sharpe (absolute)           | Annualized risk-adjusted return in paper trading                      | Greater than 1.0                |
| Maximum Drawdown            | Largest peak-to-trough loss in simulation                             | Less than 15%                   |
| Calmar Ratio                | Annualized return divided by maximum drawdown                         | Greater than 0.5                |
| Hit Rate                    | Percentage of directionally correct predictions                       | Greater than 55%                |
| Precision at 0.7            | Hit rate on confidence greater than 0.70 predictions only             | Greater than 65%                |
| Low-VIX Sharpe              | Sharpe in VIX below 15 environments                                   | Tracked                         |
| High-VIX Sharpe             | Sharpe in VIX above 25 environments                                   | Tracked                         |
| Crisis Sharpe               | Sharpe in VIX above 35 environments                                   | Tracked; low confidence regime  |
| Expert Alpha                | Per-expert Sharpe contribution to meta-ensemble                       | All greater than 0              |
| Sentinel Effectiveness      | PnL delta attributable to Sentinel interventions                      | Tracked                         |
| Promotion Accuracy          | Percentage of promoted challengers that beat champion in live trading | Tracked                         |

# 9\. Observability, Logging, and Live Configuration

## 9.1 Structured JSON Logging

Every module in Argus emits structured JSON log entries at every significant decision point. Plain-text logging is prohibited system-wide. All logs are written to a DuckDB database separate from the market data store. The standard log entry schema includes: timestamp, trace_id linking all events from one prediction cycle, module name, event type, input feature snapshot, output prediction or action, config state hash, VIX regime at time of decision, and reasoning trace for LLM-involved decisions.

## 9.2 Hot-Reloadable Configuration

System behavior is controlled by a YAML live config file monitored by the watchdog library's filesystem watcher. Config changes take effect within one polling interval under 100 milliseconds without any process restart. The config controls: per-module enabled/disabled state, per-expert confidence thresholds, Sentinel trigger thresholds and mode, position sizing limits and maximum exposure per ticker and sector, LLM encoder GenAPI call throttle, paper versus live mode flag, VIX regime override for testing, data source enable/disable toggles, retraining cadence, and drift detection thresholds. Every config change is versioned, timestamped, and snapshotted into the log database.

## 9.3 ModelOps Dashboard

The ModelOps dashboard is served by a FastAPI backend and rendered in a React frontend with Recharts for financial chart components. It runs as a separate process with zero impact on prediction pipeline latency. Dashboard panels include: real-time PnL tracking (aggregate and per-expert), expert signal agreement heatmap for current open positions, feature attribution panel showing top inputs driving the last N predictions per expert, VIX regime indicator with historical transition probabilities, trade log with full reasoning replay, Model Registry panel showing current champion metrics and challenger history, Sentinel activity feed, config state panel with change history, per-module health monitor showing last heartbeat and error rate, retraining schedule panel showing next scheduled run and any drift alerts, and the API Usage panel described below.

## 9.4 API Usage Monitor (UsageMeter)

The UsageMeter is a first-class module built in Phase 0. It maintains a SQLite database of all external API call history. Before any external API call, the calling module invokes UsageMeter.request(source, call_type), which checks the source's configured budget, logs the pending call, and returns one of three decisions: APPROVED to proceed, DEGRADE to use the fallback data source, or BLOCK if the budget is exhausted for the current period.

The UsageMeter enforces hard blocks for most sources at 90 to 95 percent of the daily limit. The Purdue GenAPI is blocked at 80 percent to preserve headroom for high-priority Sentinel events. When GenAPI budget falls below 50 percent of the daily limit, the tiered encoding policy routes lower-priority news items to FinBERT-only encoding automatically.

The API Usage panel in the ModelOps dashboard shows calls used versus limit per source for today and this hour, budget burn rate, estimated time until limit exhaustion at the current rate, and a log of all DEGRADE and BLOCK events. This panel makes it immediately visible when any source is approaching its limit, allowing manual intervention before budget exhaustion affects live inference.

# 10\. Implementation Phases, Gate Criteria, and Validation Goals

## 10.0 Phase 0 - Environment and Cost Infrastructure

Estimated duration: 1 to 2 weeks. This phase must complete before any data ingestion code is written. Its deliverables are the foundation that makes every subsequent phase reproducible and cost-safe.

Deliverables: Python virtual environment with pinned requirements.txt; API key management via .env file (never committed to version control); UsageMeter module with SQLite backend and full budget configuration YAML; budget enforcement unit tests verifying that DEGRADE and BLOCK fire correctly at configured thresholds; Purdue GenAPI key integration with a test call confirming model availability and measuring round-trip latency; Purdue cluster access validation with a test SLURM job submission and retrieval; DuckDB schema initialization scripts; Parquet directory structure creation; structured logging framework initialization; and a single reproducibility script that runs all of the above in sequence and reports PASS or FAIL per component.

| **Phase 0 - Gate Criteria**                                                                                     |
| --------------------------------------------------------------------------------------------------------------- |
| UsageMeter correctly blocks calls at configured limits in all test scenarios - verified by automated unit tests |
| All API keys validate successfully with test calls returning expected responses                                 |
| Purdue GenAPI round-trip latency measured and documented; rate limit confirmed                                  |
| Purdue cluster test SLURM job submits, runs, and returns output successfully                                    |
| Full environment reproducible from a single setup script on a clean machine                                     |
| DuckDB schema and Parquet directory structure initialized without errors                                        |

## 10.1 Phase 1 - Data Infrastructure

Estimated duration: 3 to 5 weeks. Phase 1 establishes the data foundation. The point-in-time audit suite is the most critical deliverable. All connectors are wired through the UsageMeter before making any external calls. The hot/cold storage separation and repository interface layer are implemented before any feature code is written.

Deliverables: RSS feed aggregation pipeline consuming all configured sources; EDGAR connector for Form 4 and 8-K filings; FRED connector for all macroeconomic series; Polygon.io connector in EOD mode; yfinance fallback connector; StockTwits connector; Reddit API connector for live data; GDELT downloader; USASpending.gov connector; Capitol Trades and Quiver Quant connectors; point-in-time audit suite; hot/cold Parquet storage with partition structure; repository interface layer; and DuckDB query wrappers for all data types.

| **Phase 1 - Gate Criteria**                                                                                  |
| ------------------------------------------------------------------------------------------------------------ |
| All data sources ingesting without errors for a consecutive 5-day period                                     |
| Point-in-time audit passes with zero look-ahead violations across a sample of 50 historical dates per source |
| UsageMeter DEGRADE events fire correctly when free-tier limits are approached during real ingestion          |
| Repository interface layer tested with 100% coverage on all query methods                                    |
| Hot store query latency under 100 milliseconds on a 60-day window for a single ticker                        |
| No raw DuckDB queries present in any file outside the repository interface layer                             |

## 10.2 Phase 2 - Feature Engineering

Estimated duration: 3 to 4 weeks. The LLM encoder is prototyped and validated with ticker hallucination rate, schema validation pass rate, and encoding latency benchmarked and tuned before integration. The FinBERT pipeline is built for all historical feature generation. All features are tested for point-in-time correctness using the audit suite before being added to the feature store.

Deliverables: Full technical indicator suite via TA-Lib; FinBERT sentiment pipeline for historical news; LLM encoder with temporal isolation enforcement and GenAPI integration; options feature pipeline (gated by config flag); macro feature pipeline reading from FRED; insider and congressional behavior feature processor; alternative data feature pipeline; sentiment velocity and divergence features; cross-asset correlation feature pipeline; feature store with pre-computation and caching; and a feature completeness report showing coverage per ticker per day.

| **Phase 2 - Gate Criteria**                                                                                                              |
| ---------------------------------------------------------------------------------------------------------------------------------------- |
| Feature completeness greater than 99% - fewer than 1% of ticker-days missing any required feature                                        |
| LLM encoder ticker hallucination rate less than 2% on a 200-item validation set                                                          |
| LLM encoder schema validation pass rate greater than 98% on the same validation set                                                      |
| Temporal isolation confirmed by audit: encoding_time is always greater than or equal to article timestamp for every stored impact vector |
| All features pass point-in-time correctness audit with zero future data contamination                                                    |
| Feature store cache precomputation completes in under 10 minutes for the full ticker universe at market open                             |
| GenAPI usage per 1000 articles tracked and within expected budget projections                                                            |

## 10.3 Phase 3 - Baseline Models, TFT Training, and MVP

Estimated duration: 4 to 6 weeks. This phase has two distinct steps with a hard gate between them. Baseline models are built and evaluated first. The TFT is trained on the Purdue cluster only after baselines are recorded.

Step 1 - Baseline evaluation: Implement and evaluate Baseline 1 (buy-and-hold SPY) and Baseline 2 (simple momentum) on the walk-forward evaluation period. Record and document all baseline metrics.

Step 2 - TFT and expert training: Train the core TFT on the cluster. Evaluate against baselines. If the gate passes, train the four expert models sequentially. Initialize the Model Registry with first training runs as baseline champions. Activate Alpaca paper trading for the single-ticker MVP.

MVP Milestone: A working end-to-end pipeline producing daily directional predictions for a single ticker (SPY), logged to DuckDB, with FinBERT news features, macro features, and Alpaca paper trading active. This validates the complete data-to-prediction-to-execution pipeline before the full multi-ticker, multi-expert stack is built.

| **Phase 3 - Gate Criteria**                                                                                       |
| ----------------------------------------------------------------------------------------------------------------- |
| Baseline 1 and Baseline 2 metrics fully recorded and documented before TFT training begins                        |
| TFT walk-forward Sharpe greater than 0.8 on the held-out evaluation period                                        |
| TFT demonstrates positive alpha over Baseline 2 in at least 2 of 4 VIX regimes                                    |
| All four expert models pass their individual Sharpe gates before meta-ensemble training begins                    |
| Model Registry initialized with at least one champion per model type                                              |
| ONNX inference latency under 50 milliseconds per prediction on the local machine                                  |
| MVP single-ticker paper trading pipeline running continuously for at least 3 trading days without errors          |
| Paper trade log in DuckDB showing at least 10 completed prediction cycles with full feature attribution snapshots |

## 10.4 Phase 4 - Backtesting Engine

Estimated duration: 2 to 3 weeks. The vectorized backtester simulates the full system including Sentinel reactive triggers against historical data. Transaction cost modeling uses realistic spread assumptions per liquidity tier. Regime attribution analysis produces the first complete per-VIX-regime performance breakdown.

Deliverables: Vectorized backtester with full system simulation; Sentinel backtesting mode replaying historical trigger conditions; transaction cost model per liquidity tier; per-expert Sharpe decomposition; regime attribution report; drawdown analysis with drawdown duration histograms; and first complete ModelOps dashboard integration reading from backtest results.

| **Phase 4 - Gate Criteria**                                                                             |
| ------------------------------------------------------------------------------------------------------- |
| Full-system backtest Sharpe greater than 1.0 on the held-out evaluation period                          |
| All VIX regimes have documented Sharpe values with at least 30 days of regime coverage each             |
| All expert models show positive Sharpe contribution to the meta-ensemble                                |
| Sentinel effectiveness measured and positive PnL delta attributable to Sentinel interventions confirmed |
| Transaction costs modeled and backtest Sharpe remains above 0.8 net of transaction costs                |
| Performance exceeds Baseline 2 by at least 0.3 Sharpe units net of transaction costs                    |

## 10.5 Phase 5 - Full Application Layer and Continuous Operation

Estimated duration: 3 to 4 weeks. Phase 5 integrates all components into the fully running application with the complete ModelOps dashboard, live configuration, Sentinel, and the continuous learning pipeline active. The first scheduled retraining run on the cluster is submitted and successfully produces a challenger model.

Deliverables: FastAPI backend serving all dashboard data; React ModelOps dashboard with all panels active including API Usage and retraining schedule; Sentinel deployed in the configured mode; live configuration watcher active and verified with a test config change during operation; continuous learning pipeline with scheduled monthly cluster job configuration; drift detection monitoring active on all configured signals; first post-MVP retraining run successfully producing a challenger and passing or failing the promotion gate; and a 72-hour supervised run verifying stable operation.

| **Phase 5 - Gate Criteria**                                                                          |
| ---------------------------------------------------------------------------------------------------- |
| System runs for 72 consecutive hours without manual intervention or unhandled errors                 |
| ModelOps dashboard shows accurate real-time data for all panels including API Usage                  |
| Alpaca paper trading active and producing daily signals across full ticker universe                  |
| Live config change propagates to all modules within 100 milliseconds without process restart         |
| First scheduled retraining SLURM job completes successfully and produces a valid challenger artifact |
| Champion/challenger promotion gate executes automatically and decision is logged to Model Registry   |
| Drift detection monitoring active with at least one full 5-day monitoring window completed           |
| API Usage panel showing all sources within budget with no BLOCK events in the 72-hour run            |

Total estimated timeline: 16 to 24 weeks of active development at a student pace of 10 to 15 hours per week. The data infrastructure and feature engineering phases are the longest because data quality work is unglamorous and time-consuming. Phase 3 is the highest-risk phase because model performance is unknown until walk-forward results arrive on the cluster.

# 11\. Technology Stack

| **Category**               | **Technology**                                                      | **Rationale**                                                                      |
| -------------------------- | ------------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| Language                   | Python 3.11+                                                        | Dominant ML and data ecosystem                                                     |
| Deep Learning              | PyTorch + PyTorch Forecasting                                       | TFT native support; full research flexibility on cluster                           |
| Inference Serving          | ONNX Runtime                                                        | 3 to 5x inference speedup over PyTorch for local production                        |
| NLP Sentiment (historical) | FinBERT (ProsusAI/finbert)                                          | Domain-specific; deterministic; no parametric future knowledge                     |
| NLP Embeddings             | sentence-transformers                                               | Efficient semantic similarity for news deduplication and clustering                |
| LLM Encoder (live only)    | Purdue GenAPI (primary); FinBERT (fallback)                         | Free institutional access; cross-asset reasoning for live data                     |
| API Budget Tracking        | UsageMeter (custom module) + SQLite                                 | Zero-cost enforcement; reproducibility guarantee; real-time dashboard              |
| Training Compute           | Purdue Data Cluster (SLURM)                                         | Free institutional access; enables full retraining at each walk-forward step       |
| Storage (cold)             | Apache Parquet + DuckDB                                             | Columnar analytics; no infrastructure overhead; cluster-readable                   |
| Storage (hot)              | DuckDB in-memory                                                    | Sub-100ms feature queries during market hours on local machine                     |
| Web Scraping (static)      | httpx + BeautifulSoup                                               | Lightweight and fast for static pages                                              |
| Web Scraping (dynamic)     | Playwright (headless Chromium)                                      | Handles JavaScript-rendered pages for SEC and government sources                   |
| RSS Ingestion              | feedparser                                                          | Zero cost; near-real-time news pipeline from all major financial RSS feeds         |
| Price Data                 | Polygon.io (free EOD / optional paid real-time) + yfinance fallback | Documented free tier with clear paid upgrade path                                  |
| Macro Data                 | FRED API                                                            | Free; 800,000+ series; highest reliability of any source in the system             |
| Options Data               | Tradier (free account) + Polygon.io Starter (optional)              | Strike-level OI, IV, and Greeks at zero or minimal cost                            |
| Congressional Data         | Capitol Trades + Quiver Quantitative                                | Cleaned STOCK Act data; free tiers available for both                              |
| Paper Trading              | Alpaca Markets API                                                  | Free; realistic order fills; real-time market data                                 |
| Config Management          | YAML + watchdog                                                     | Hot-reload without process restart; versioned snapshots                            |
| Logging                    | structlog + DuckDB sink                                             | Queryable structured JSON logs; analytical queries without external infrastructure |
| Backend API                | FastAPI                                                             | High-performance async Python; minimal overhead                                    |
| Frontend                   | React + Recharts                                                    | Component-based dashboard; financial-grade charting library                        |
| Local Hardware (minimum)   | RTX 3060 12GB, 32 GB RAM, NVMe SSD                                  | Sufficient for ONNX inference, feature computation, and dashboard serving          |

# 12\. Known Risks and Mitigations

| **Risk**                         | **Description**                                                                                                     | **Mitigation**                                                                                                                                                                     |
| -------------------------------- | ------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Survivorship Bias                | Historical universe excludes delisted companies, inflating backtest returns                                         | Include delisted tickers in historical universe; use survivorship-free data sources                                                                                                |
| Look-Ahead Leakage (data layer)  | Future data contaminates training features through incorrect timestamp handling                                     | Point-in-time audit suite; available_time enforcement on all feature queries                                                                                                       |
| Look-Ahead Leakage (LLM encoder) | Re-encoding historical news through a current LLM introduces post-event parametric knowledge into training features | LLM encoder is strictly live-only; FinBERT-only for all historical training features; temporal isolation audit on all stored impact vectors                                        |
| Baseline Failure                 | TFT fails to beat simple momentum baseline, making the added complexity unjustified                                 | Hard gate in Phase 3: TFT must beat Baseline 2 before expert model training proceeds; architecture reviewed if gate fails                                                          |
| Model Overfitting                | Model memorizes backtest noise rather than generalizing                                                             | Walk-forward only; out-of-sample paper trading as primary validation; no random splits anywhere in the system                                                                      |
| LLM Hallucination                | Encoder generates incorrect tickers or implausible impact assessments                                               | Ticker whitelist validation against canonical registry; JSON schema enforcement; FinBERT fallback for all malformed outputs                                                        |
| Silent Model Degradation         | Retrained model performs worse without detection                                                                    | Model Registry champion/challenger gate; continuous live regression monitor; drift-triggered retraining                                                                            |
| API Cost Overrun                 | LLM or data API usage exceeds free tier or institutional key limits                                                 | UsageMeter hard blocks at 80 to 95% of limits; tiered encoding policy degrades to FinBERT when GenAPI budget falls below 50%                                                       |
| Purdue GenAPI Rate Limit         | Institutional key rate limit is unknown until tested and may be restrictive                                         | Rate limit confirmed and documented during Phase 0 before any production dependency; tiered fallback always available                                                              |
| Purdue Cluster Availability      | Cluster queue times or allocation limits may delay scheduled retraining                                             | Monthly retraining jobs submitted on weekends for lower queue contention; fallback to fine-tuning on local GPU if cluster is unavailable for more than 2 weeks past scheduled date |
| Congressional Filing Delay       | STOCK Act filings arrive 30 to 45 days after the reported transactions                                              | Confirming signal only; per-filer delay tracking and discounting built into signal weighting                                                                                       |
| Alpha Decay in Social Signals    | Social sentiment signals are partially arbitraged and have lower predictive value since 2021                        | Supplementary live signal only; removed from historical training feature generation; primary alpha from TFT cross-modal fusion                                                     |
| Regime Shift                     | Training distribution does not represent future market regimes                                                      | VIX regime segmentation in meta-ensemble; drift detection triggering unscheduled retraining; expanding training window captures more regime history over time                      |
| Crisis Regime Sample Scarcity    | VIX above 35 has very few historical samples, making crisis-regime expert weights unreliable                        | Crisis regime falls back to high-VIX weights when sample count is insufficient; confidence levels documented and displayed in dashboard                                            |
| Polygon.io Free Tier Constraints | Free tier (5 req/min, EOD only) is insufficient for real-time Sentinel and options data                             | Explicit free-tier mode with EOD Sentinel and disabled options features; Starter tier documented as optional \$29/month upgrade                                                    |
| Reddit Historical Data Loss      | Pushshift is unavailable post-2023, eliminating historical social training data                                     | Social signals are live-only from system start date; not used in training feature generation; no historical Reddit dependency                                                      |
| Complexity Creep                 | System becomes too complex to debug and attribute performance changes                                               | Strict phase sequencing; module isolation with per-module health monitoring; MVP milestone at end of Phase 3 before full stack is built                                            |

# 13\. Future Work and Extensions

The following extensions are out of scope for Phases 0 through 5 but represent natural evolution paths for the system:

- Live trading: Transition from Alpaca paper trading to live capital, subject to risk management review and regulatory compliance considerations.
- Options execution: Expand the calls and puts experts to recommend specific contracts by strike, expiration, and spread structure rather than directional signals only.
- Automatic rollback: Implement a regression-triggered automatic rollback that reverts to the prior champion without human intervention when sustained underperformance is detected in live trading.
- Autonomous retraining: Automate the SLURM job submission for scheduled and drift-triggered retraining without requiring manual cluster access, using the Purdue cluster's API if available.
- Multi-asset expansion: Extend the pipeline to fixed income, foreign exchange, and cryptocurrency markets with asset-class-specific feature engineering modules.
- Alternative data expansion: Integrate satellite imagery analysis for parking lot occupancy as a retail traffic proxy, and credit card transaction aggregate data for consumer sector signals.
- TimescaleDB migration: Replace DuckDB hot store with TimescaleDB for high-throughput tick-level writes in a live trading phase requiring sub-second data freshness.
- Triton inference: Move ONNX serving to NVIDIA Triton Inference Server for GPU-accelerated multi-model serving when the ticker universe scales beyond the capacity of CPU-based ONNX runtime.
- Cross-instance benchmarking: Enable multiple independent Argus deployments to share Model Registry performance metrics (not weights) for cross-instance performance comparison.

# References

Lim, B., Arik, S., Loeff, N., & Pfister, T. (2021). Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting. International Journal of Forecasting, 37(4), 1748-1764.

Araci, D. (2019). FinBERT: Financial Sentiment Analysis with Pre-trained Language Models. arXiv:1908.10063.

Jacobs, R. A., Jordan, M. I., Nowlan, S. J., & Hinton, G. E. (1991). Adaptive Mixtures of Local Experts. Neural Computation, 3(1), 79-87.

Lopez de Prado, M. (2018). Advances in Financial Machine Learning. John Wiley & Sons.

Jegadeesh, N., & Titman, S. (1993). Returns to Buying Winners and Selling Losers. Journal of Finance, 48(1), 65-91.

Hendershott, T., Jones, C. M., & Menkveld, A. J. (2011). Does Algorithmic Trading Improve Liquidity? Journal of Finance, 66(1), 1-33.

U.S. Securities and Exchange Commission. EDGAR Full-Text Search and REST API. <https://efts.sec.gov/LATEST/search-index>

Federal Reserve Bank of St. Louis. FRED Economic Data API. <https://fred.stlouisfed.org/docs/api/fred/>

Alpaca Markets. Trading API Documentation. <https://alpaca.markets/docs/api-documentation/>

Polygon.io. Market Data API Documentation. <https://polygon.io/docs/>

GDELT Project. GDELT 2.0 Event Database. <https://www.gdeltproject.org/data.html>

Purdue University. Anvil Cluster and Research Computing Resources. <https://www.rcac.purdue.edu/compute/anvil>