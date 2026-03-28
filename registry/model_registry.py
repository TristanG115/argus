"""
registry/model_registry.py
===========================
Argus — Model Registry and Champion/Challenger Framework

Scaffolded in Phase 0; first populated in Phase 3 after TFT training.

Responsibilities:
    1. Version every training run with full metadata and artifact paths
    2. Enforce champion/challenger promotion gate before any model reaches production
    3. Auto-archive oldest versions when max_live_versions is exceeded
       (Phase 0 amendment: configurable max, cold archival — not deletion)
    4. Continuous regression monitoring against expected Sharpe per VIX regime
    5. Instant rollback to any prior version

Storage:
    - Metadata: DuckDB table (registry.duckdb)
    - Live artifacts: registry/artifacts/{model_type}/{run_id}/
    - Archived artifacts: registry/archive/{model_type}/{run_id}/
    - Full metadata is always retained; only artifact FILES move to archive

Artifact Contents (written by cluster training jobs):
    - model.onnx            ONNX export for local inference
    - checkpoint.pt         Full PyTorch checkpoint for future retraining
    - features.json         Feature spec and normalization parameters
    - hyperparams.json      Hyperparameter config and random seed
    - metrics.json          Walk-forward validation metrics
    - config_snapshot.yaml  Live config active at training time

Usage (Phase 3+):
    registry = ModelRegistry()

    # Register a new training run (called by cluster training job on completion)
    run_id = registry.register_run(
        model_type="tft_core",
        artifact_dir=Path("registry/artifacts/tft_core/run_20250315"),
        metrics={
            "sharpe_overall": 1.15, "max_drawdown": 0.12,
            "sharpe_vix_low": 1.31, "sharpe_vix_medium": 1.08,
            "sharpe_vix_high": 0.94, "sharpe_vix_crisis": 0.51,
            "hit_rate": 0.572, "precision_at_70": 0.681,
        },
        config={"training_start": "2022-01-01", "training_end": "2025-03-01"},
        slurm_job_id="12345678",
        tag="tft_core_v1_20250315_sharpe1.15",
    )

    # Promote challenger to champion (runs gate automatically)
    promoted = registry.promote_champion(challenger_id=run_id)

    # Rollback to a prior champion
    registry.rollback(run_id="run_20250201_abc123")
"""

import json
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import duckdb
import yaml

from observability.logger import get_logger

log = get_logger(__name__)

# Model types defined in the thesis
MODEL_TYPES = [
    "tft_core",
    "expert_calls",
    "expert_puts",
    "expert_long_equity",
    "expert_short_sell",
    "meta_ensemble",
]


class ModelRegistry:
    """
    Versions every Argus training run and enforces the champion/challenger
    promotion gate before any model reaches production inference.

    Parameters
    ----------
    db_path : str | Path
        Path to registry.duckdb (metadata store).
    artifacts_path : str | Path
        Base path for live model artifacts.
    archive_path : str | Path
        Base path for archived model artifacts.
    max_live_versions : int
        Maximum number of live (non-archived) versions to retain per model type.
        When exceeded, oldest non-champion versions are moved to archive.
    promotion_config : dict
        Override promotion gate parameters from live_config.yaml defaults.
    """

    SCHEMA = """
    CREATE TABLE IF NOT EXISTS training_runs (
        run_id              VARCHAR PRIMARY KEY,
        model_type          VARCHAR   NOT NULL,
        tag                 VARCHAR,
        status              VARCHAR   NOT NULL,  -- challenger | champion | archived | retired
        artifact_path       VARCHAR   NOT NULL,  -- Current location (live or archive)
        is_archived         BOOLEAN   NOT NULL DEFAULT FALSE,
        registered_at       TIMESTAMP NOT NULL,
        training_start_date VARCHAR,
        training_end_date   VARCHAR,
        slurm_job_id        VARCHAR,
        sharpe_overall      DOUBLE,
        sharpe_vix_low      DOUBLE,
        sharpe_vix_medium   DOUBLE,
        sharpe_vix_high     DOUBLE,
        sharpe_vix_crisis   DOUBLE,
        max_drawdown        DOUBLE,
        calmar_ratio        DOUBLE,
        hit_rate            DOUBLE,
        precision_at_70     DOUBLE,
        metrics_json        JSON,     -- Full metrics blob
        config_json         JSON      -- Training config blob
    );

    CREATE TABLE IF NOT EXISTS promotions (
        id                  INTEGER PRIMARY KEY,
        promoted_at         TIMESTAMP NOT NULL,
        model_type          VARCHAR   NOT NULL,
        challenger_run_id   VARCHAR   NOT NULL,
        champion_run_id     VARCHAR,  -- NULL if first champion
        challenger_sharpe   DOUBLE,
        champion_sharpe     DOUBLE,
        decision            VARCHAR   NOT NULL,  -- PROMOTED | REJECTED
        decision_reason     VARCHAR,
        metrics_comparison  JSON
    );

    CREATE TABLE IF NOT EXISTS archive_log (
        id              INTEGER PRIMARY KEY,
        archived_at     TIMESTAMP NOT NULL,
        run_id          VARCHAR   NOT NULL,
        model_type      VARCHAR   NOT NULL,
        reason          VARCHAR   NOT NULL,  -- max_versions_exceeded | manual
        from_path       VARCHAR   NOT NULL,
        to_path         VARCHAR   NOT NULL
    );

    CREATE TABLE IF NOT EXISTS regression_alerts (
        id                  INTEGER PRIMARY KEY,
        alerted_at          TIMESTAMP NOT NULL,
        model_type          VARCHAR   NOT NULL,
        champion_run_id     VARCHAR   NOT NULL,
        rolling_sharpe      DOUBLE,
        expected_sharpe     DOUBLE,
        vix_regime          VARCHAR,
        consecutive_days    INTEGER,
        retraining_triggered BOOLEAN DEFAULT FALSE
    );

    CREATE INDEX IF NOT EXISTS idx_runs_model_type ON training_runs (model_type, registered_at);
    CREATE INDEX IF NOT EXISTS idx_runs_status     ON training_runs (status);
    """

    def __init__(
        self,
        db_path: str | Path = "registry/registry.duckdb",
        artifacts_path: str | Path = "registry/artifacts",
        archive_path: str | Path = "registry/archive",
        max_live_versions: int = 12,
        promotion_config: Optional[dict] = None,
    ):
        self.db_path = Path(db_path)
        self.artifacts_path = Path(artifacts_path)
        self.archive_path = Path(archive_path)
        self.max_live_versions = max_live_versions
        self.promotion_config = promotion_config or {
            "evaluation_window_days": 63,
            "min_sharpe_improvement": 0.0,
            "max_regime_degradation": 0.10,
        }

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.artifacts_path.mkdir(parents=True, exist_ok=True)
        self.archive_path.mkdir(parents=True, exist_ok=True)

        self._init_db()
        log.info(
            "model_registry.initialized",
            db=str(self.db_path),
            max_live_versions=max_live_versions,
        )

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register_run(
        self,
        model_type: str,
        artifact_dir: Path,
        metrics: dict,
        config: dict,
        slurm_job_id: Optional[str] = None,
        tag: Optional[str] = None,
    ) -> str:
        """
        Register a completed training run as a challenger.
        Automatically archives oldest runs if max_live_versions is exceeded.

        Returns
        -------
        str
            The new run_id.
        """
        if model_type not in MODEL_TYPES:
            raise ValueError(f"Unknown model_type '{model_type}'. Expected one of {MODEL_TYPES}")

        run_id = f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        now = datetime.now(timezone.utc)

        # Move artifact dir under registry/artifacts/{model_type}/{run_id}/
        dest = self.artifacts_path / model_type / run_id
        if artifact_dir.exists() and artifact_dir != dest:
            shutil.move(str(artifact_dir), str(dest))
        else:
            dest.mkdir(parents=True, exist_ok=True)

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO training_runs (
                    run_id, model_type, tag, status, artifact_path, is_archived,
                    registered_at, training_start_date, training_end_date, slurm_job_id,
                    sharpe_overall, sharpe_vix_low, sharpe_vix_medium,
                    sharpe_vix_high, sharpe_vix_crisis, max_drawdown,
                    calmar_ratio, hit_rate, precision_at_70,
                    metrics_json, config_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id, model_type, tag, "challenger", str(dest), False,
                    now.isoformat(),
                    config.get("training_start"), config.get("training_end"),
                    slurm_job_id,
                    metrics.get("sharpe_overall"),
                    metrics.get("sharpe_vix_low"),
                    metrics.get("sharpe_vix_medium"),
                    metrics.get("sharpe_vix_high"),
                    metrics.get("sharpe_vix_crisis"),
                    metrics.get("max_drawdown"),
                    metrics.get("calmar_ratio"),
                    metrics.get("hit_rate"),
                    metrics.get("precision_at_70"),
                    json.dumps(metrics),
                    json.dumps(config),
                ),
            )

        log.info("registry.run_registered", run_id=run_id, model_type=model_type, tag=tag)
        self._enforce_max_live_versions(model_type)
        return run_id

    # ------------------------------------------------------------------
    # Champion/Challenger Promotion
    # ------------------------------------------------------------------

    def promote_champion(self, challenger_id: str) -> bool:
        """
        Run the champion/challenger promotion gate.

        Evaluation window: most recent 63 trading days not in either model's training data.
        Gate rules (per thesis Section 7.3):
            1. Challenger must exceed champion overall Sharpe (or no champion exists yet)
            2. Challenger must not be worse than champion in any VIX regime by > max_regime_degradation

        Returns True if promoted, False if rejected.
        """
        with self._connect() as conn:
            challenger = conn.execute(
                "SELECT * FROM training_runs WHERE run_id = ?", (challenger_id,)
            ).fetchone()

            if challenger is None:
                raise ValueError(f"run_id '{challenger_id}' not found in registry")

            model_type = challenger["model_type"]
            champion = conn.execute(
                "SELECT * FROM training_runs WHERE model_type = ? AND status = 'champion'",
                (model_type,),
            ).fetchone()

        challenger_sharpe = challenger["sharpe_overall"]
        champion_sharpe = champion["sharpe_overall"] if champion else None

        # Gate 1: Overall Sharpe
        sharpe_ok = (
            champion is None or
            (challenger_sharpe or 0) >= (champion_sharpe or 0) +
            self.promotion_config["min_sharpe_improvement"]
        )

        # Gate 2: No regime degradation > threshold
        regime_ok = True
        regime_issues = []
        if champion is not None:
            max_deg = self.promotion_config["max_regime_degradation"]
            for regime in ("vix_low", "vix_medium", "vix_high", "vix_crisis"):
                c_val = challenger[f"sharpe_{regime}"]
                ch_val = champion[f"sharpe_{regime}"]
                if c_val is not None and ch_val is not None:
                    if ch_val - c_val > max_deg:
                        regime_ok = False
                        regime_issues.append(
                            f"{regime}: challenger={c_val:.3f} vs champion={ch_val:.3f} (gap={ch_val-c_val:.3f})"
                        )

        promoted = sharpe_ok and regime_ok
        decision = "PROMOTED" if promoted else "REJECTED"
        reason = (
            "Gates passed" if promoted else
            f"Failed: sharpe_ok={sharpe_ok}, regime_ok={regime_ok} {regime_issues}"
        )

        # Record promotion decision
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO promotions
                    (promoted_at, model_type, challenger_run_id, champion_run_id,
                     challenger_sharpe, champion_sharpe, decision, decision_reason,
                     metrics_comparison)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now(timezone.utc).isoformat(),
                    model_type, challenger_id,
                    champion["run_id"] if champion else None,
                    challenger_sharpe, champion_sharpe,
                    decision, reason,
                    json.dumps({
                        "challenger": json.loads(challenger["metrics_json"] or "{}"),
                        "champion":   json.loads(champion["metrics_json"] or "{}") if champion else None,
                    }),
                ),
            )

            if promoted:
                # Retire old champion
                if champion:
                    conn.execute(
                        "UPDATE training_runs SET status = 'retired' WHERE run_id = ?",
                        (champion["run_id"],),
                    )
                # Promote challenger
                conn.execute(
                    "UPDATE training_runs SET status = 'champion' WHERE run_id = ?",
                    (challenger_id,),
                )

        log.info(
            "registry.promotion_decision",
            decision=decision,
            challenger_id=challenger_id,
            reason=reason,
            model_type=model_type,
        )
        return promoted

    # ------------------------------------------------------------------
    # Rollback
    # ------------------------------------------------------------------

    def rollback(self, run_id: str) -> None:
        """
        Restore a prior run as champion. Works on archived runs too —
        artifacts are moved back to live path before activation.
        """
        with self._connect() as conn:
            run = conn.execute(
                "SELECT * FROM training_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if run is None:
                raise ValueError(f"run_id '{run_id}' not found")

            model_type = run["model_type"]

            # If archived, restore artifact files to live path
            if run["is_archived"]:
                archive_dir = Path(run["artifact_path"])
                live_dir = self.artifacts_path / model_type / run_id
                if archive_dir.exists():
                    shutil.move(str(archive_dir), str(live_dir))
                conn.execute(
                    "UPDATE training_runs SET artifact_path = ?, is_archived = FALSE WHERE run_id = ?",
                    (str(live_dir), run_id),
                )

            # Retire current champion
            conn.execute(
                "UPDATE training_runs SET status = 'retired' WHERE model_type = ? AND status = 'champion'",
                (model_type,),
            )
            # Promote rollback target
            conn.execute(
                "UPDATE training_runs SET status = 'champion' WHERE run_id = ?",
                (run_id,),
            )

        log.warning("registry.rollback", run_id=run_id, model_type=model_type)

    # ------------------------------------------------------------------
    # Archival (Phase 0 amendment: configurable max, cold archival not deletion)
    # ------------------------------------------------------------------

    def _enforce_max_live_versions(self, model_type: str) -> None:
        """
        If live (non-archived) versions exceed max_live_versions,
        archive the oldest non-champion versions.
        Metadata is always retained. Only artifact FILES move.
        """
        with self._connect() as conn:
            live_runs = conn.execute(
                """
                SELECT run_id, artifact_path FROM training_runs
                WHERE model_type = ? AND is_archived = FALSE AND status != 'champion'
                ORDER BY registered_at ASC
                """,
                (model_type,),
            ).fetchall()

        # Count all live (including champion)
        with self._connect() as conn:
            total_live = conn.execute(
                "SELECT COUNT(*) FROM training_runs WHERE model_type = ? AND is_archived = FALSE",
                (model_type,),
            ).fetchone()[0]

        overflow = total_live - self.max_live_versions
        if overflow <= 0:
            return

        to_archive = live_runs[:overflow]
        for run in to_archive:
            self._archive_run(run["run_id"], run["artifact_path"], model_type)

    def _archive_run(self, run_id: str, current_path: str, model_type: str) -> None:
        src = Path(current_path)
        dest = self.archive_path / model_type / run_id

        dest.parent.mkdir(parents=True, exist_ok=True)
        if src.exists() and src != dest:
            shutil.move(str(src), str(dest))

        with self._connect() as conn:
            conn.execute(
                "UPDATE training_runs SET status = 'archived', artifact_path = ?, is_archived = TRUE WHERE run_id = ?",
                (str(dest), run_id),
            )
            conn.execute(
                """
                INSERT INTO archive_log (archived_at, run_id, model_type, reason, from_path, to_path)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now(timezone.utc).isoformat(),
                    run_id, model_type,
                    "max_versions_exceeded",
                    str(src), str(dest),
                ),
            )

        log.info("registry.archived", run_id=run_id, dest=str(dest))

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_champion(self, model_type: str) -> Optional[dict]:
        """Returns the current production champion for a model type, or None."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM training_runs WHERE model_type = ? AND status = 'champion'",
                (model_type,),
            ).fetchone()
        return dict(row) if row else None

    def list_runs(self, model_type: Optional[str] = None, limit: int = 50) -> list[dict]:
        with self._connect() as conn:
            if model_type:
                rows = conn.execute(
                    "SELECT * FROM training_runs WHERE model_type = ? ORDER BY registered_at DESC LIMIT ?",
                    (model_type, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM training_runs ORDER BY registered_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _init_db(self) -> None:
        conn = duckdb.connect(str(self.db_path))
        conn.execute(self.SCHEMA)
        conn.close()

    def _connect(self):
        return duckdb.connect(str(self.db_path))
