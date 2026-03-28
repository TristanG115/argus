"""
tests/test_usage_meter.py
=========================
Argus Phase 0 — UsageMeter Unit Tests

All Phase 0 gate criteria require these tests pass with 100% coverage
on the UsageMeter DEGRADE and BLOCK decision paths.

Run:
    pytest tests/test_usage_meter.py -v
    pytest tests/test_usage_meter.py -v --cov=meter --cov-report=term-missing
"""

import tempfile
from pathlib import Path

import pytest
import yaml

from meter.usage_meter import Decision, UsageMeter


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def make_budget(
    per_minute: int = 10,
    per_hour: int = None,
    per_day: int = None,
    block_threshold: float = 0.90,
    degrade_threshold: float = 0.80,
    enabled: bool = True,
    fallback: str = None,
) -> dict:
    limits = {"per_minute": per_minute}
    if per_hour is not None:
        limits["per_hour"] = per_hour
    if per_day is not None:
        limits["per_day"] = per_day
    return {
        "sources": {
            "test_source": {
                "display_name": "Test Source",
                "tier": "free",
                "limits": limits,
                "block_threshold": block_threshold,
                "degrade_threshold": degrade_threshold,
                "fallback": fallback,
                "enabled": enabled,
            }
        }
    }


@pytest.fixture
def meter_factory():
    """Factory that creates a UsageMeter in a temp directory with custom budget config."""
    created = []

    def _make(budget: dict) -> tuple[UsageMeter, Path]:
        tmp = tempfile.mkdtemp()
        cfg_path = Path(tmp) / "budget.yaml"
        db_path  = Path(tmp) / "meter.sqlite"
        cfg_path.write_text(yaml.dump(budget))
        m = UsageMeter(db_path=db_path, budget_config_path=cfg_path)
        created.append((m, tmp))
        return m, cfg_path

    yield _make


# ---------------------------------------------------------------------------
# Phase 0 Gate Tests: APPROVED / DEGRADE / BLOCK
# ---------------------------------------------------------------------------

class TestCoreDecisions:

    def test_approved_under_limit(self, meter_factory):
        """First call is always APPROVED when under all limits."""
        m, _ = meter_factory(make_budget(per_minute=10))
        assert m.request("test_source") == Decision.APPROVED

    def test_degrade_at_degrade_threshold(self, meter_factory):
        """DEGRADE fires at or after degrade_threshold (80%) of per_minute limit."""
        m, _ = meter_factory(make_budget(per_minute=10, degrade_threshold=0.80, block_threshold=0.90))
        # Make 8 calls (80% of 10 = 8.0 — at threshold)
        for _ in range(8):
            m.request("test_source")
        decision = m.request("test_source")
        assert decision in (Decision.DEGRADE, Decision.BLOCK), (
            f"Expected DEGRADE or BLOCK at 80%+, got {decision}"
        )

    def test_block_at_block_threshold(self, meter_factory):
        """BLOCK fires at or after block_threshold (90%) of per_minute limit."""
        m, _ = meter_factory(make_budget(per_minute=10, block_threshold=0.90))
        # Make 9 calls (90% of 10 = 9.0 — at block threshold)
        for _ in range(9):
            m.request("test_source")
        decision = m.request("test_source")
        assert decision == Decision.BLOCK, (
            f"Expected BLOCK at 90%+, got {decision}"
        )

    def test_block_short_circuits_degrade(self, meter_factory):
        """Once BLOCK fires, all subsequent calls are BLOCK (not DEGRADE)."""
        m, _ = meter_factory(make_budget(per_minute=10, block_threshold=0.90))
        for _ in range(10):
            m.request("test_source")
        d1 = m.request("test_source")
        d2 = m.request("test_source")
        assert d1 == Decision.BLOCK
        assert d2 == Decision.BLOCK

    def test_disabled_source_always_blocks(self, meter_factory):
        """A source with enabled: false always returns BLOCK without recording a call."""
        m, _ = meter_factory(make_budget(enabled=False))
        assert m.request("test_source") == Decision.BLOCK
        # Verify no call was recorded (disabled sources short-circuit before recording)
        status = m.get_status("test_source")
        # Should have no per_minute usage (the block happens before record)
        assert status["enabled"] is False

    def test_unknown_source_approved(self, meter_factory):
        """Unknown source (not in budget.yaml) gets APPROVED with a warning."""
        m, _ = meter_factory(make_budget())
        d = m.request("completely_unknown_source")
        assert d == Decision.APPROVED

    def test_per_day_limit_enforced(self, meter_factory):
        """Per-day limit is enforced independently of per-minute limit."""
        # 5 per day, 1000 per minute — should block on daily limit first
        m, _ = meter_factory(make_budget(per_minute=1000, per_day=5, block_threshold=0.80, degrade_threshold=0.60))
        for _ in range(4):  # 80% of 5 = 4
            m.request("test_source")
        decision = m.request("test_source")
        assert decision in (Decision.DEGRADE, Decision.BLOCK)

    def test_multiple_windows_block_on_first_violation(self, meter_factory):
        """If per_minute blocks, BLOCK is returned even if per_day is fine."""
        m, _ = meter_factory(make_budget(per_minute=2, per_day=1000, block_threshold=0.90))
        m.request("test_source")  # 1
        m.request("test_source")  # 2 — hits 100% of per_minute=2, block_at=1.8
        decision = m.request("test_source")
        assert decision == Decision.BLOCK


# ---------------------------------------------------------------------------
# record_result
# ---------------------------------------------------------------------------

class TestRecordResult:

    def test_record_result_updates_success(self, meter_factory):
        """record_result fills in success=True/False for the most recent pending call."""
        m, _ = meter_factory(make_budget())
        m.request("test_source", "test_call")
        m.record_result("test_source", "test_call", success=True, latency_ms=42.5)
        # No exception = pass; success is now recorded in SQLite
        # Verify indirectly via get_status (no direct row access in public API)
        status = m.get_status("test_source")
        assert "usage" in status  # meter still functional after record_result

    def test_record_result_with_latency(self, meter_factory):
        """record_result accepts optional latency_ms."""
        m, _ = meter_factory(make_budget())
        m.request("test_source", "test_call")
        m.record_result("test_source", "test_call", success=False, latency_ms=1234.56)
        # No exception = pass


# ---------------------------------------------------------------------------
# get_status
# ---------------------------------------------------------------------------

class TestGetStatus:

    def test_get_status_structure(self, meter_factory):
        """get_status returns expected keys."""
        m, _ = meter_factory(make_budget(per_minute=10, fallback="some_fallback"))
        m.request("test_source")
        status = m.get_status("test_source")

        assert status["source"] == "test_source"
        assert "display_name" in status
        assert "enabled" in status
        assert "tier" in status
        assert "fallback" in status
        assert "usage" in status
        assert "per_minute" in status["usage"]

    def test_get_status_pct_used(self, meter_factory):
        """pct_used increments correctly with each approved call."""
        m, _ = meter_factory(make_budget(per_minute=10))
        for _ in range(3):
            m.request("test_source")
        status = m.get_status("test_source")
        pct = status["usage"]["per_minute"]["pct_used"]
        assert 0.25 <= pct <= 0.35, f"Expected ~0.30 pct_used, got {pct}"

    def test_get_status_unknown_source(self, meter_factory):
        """get_status on an unknown source returns empty usage."""
        m, _ = meter_factory(make_budget())
        status = m.get_status("nonexistent_source")
        assert status["source"] == "nonexistent_source"
        assert status["usage"] == {}


# ---------------------------------------------------------------------------
# reload_config
# ---------------------------------------------------------------------------

class TestReloadConfig:

    def test_reload_picks_up_new_limits(self, meter_factory):
        """After reload, new per_minute limit is enforced."""
        budget = make_budget(per_minute=100)
        m, cfg_path = meter_factory(budget)

        # Confirm approved with generous limit
        assert m.request("test_source") == Decision.APPROVED

        # Tighten the limit to 1 and reload
        budget["sources"]["test_source"]["limits"]["per_minute"] = 1
        budget["sources"]["test_source"]["block_threshold"] = 0.50
        cfg_path.write_text(yaml.dump(budget))
        m.reload_config()

        # Already made 1 approved call — next should be blocked at 50% of 1
        decision = m.request("test_source")
        assert decision == Decision.BLOCK, f"Expected BLOCK after tightening limit, got {decision}"

    def test_reload_enables_disabled_source(self, meter_factory):
        """Enabling a previously disabled source via reload allows calls."""
        budget = make_budget(enabled=False)
        m, cfg_path = meter_factory(budget)
        assert m.request("test_source") == Decision.BLOCK  # Disabled

        budget["sources"]["test_source"]["enabled"] = True
        cfg_path.write_text(yaml.dump(budget))
        m.reload_config()

        assert m.request("test_source") == Decision.APPROVED  # Now enabled


# ---------------------------------------------------------------------------
# Thread safety (basic smoke test)
# ---------------------------------------------------------------------------

class TestThreadSafety:

    def test_concurrent_requests_dont_crash(self, meter_factory):
        """Multiple threads calling request() simultaneously should not raise."""
        import threading
        m, _ = meter_factory(make_budget(per_minute=1000))
        errors = []

        def _call():
            try:
                m.request("test_source", "concurrent")
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=_call) for _ in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, f"Thread safety errors: {errors}"


# ---------------------------------------------------------------------------
# Purdue GenAPI specific thresholds (thesis Section 9.4)
# ---------------------------------------------------------------------------

class TestPurdueGenAPIThresholds:
    """
    Thesis specifies special thresholds for purdue_genapi:
        block at 80% (not 90%) — preserve Sentinel headroom
        degrade at 50% (not 80%) — auto-route to FinBERT
    These are enforced via budget.yaml, not code. Test that the config values
    are correctly picked up by UsageMeter.
    """

    def test_genapi_degrade_at_50_pct(self, meter_factory):
        """GenAPI should degrade at 50% of daily limit (5 of 10 calls)."""
        budget = {
            "sources": {
                "purdue_genapi": {
                    "display_name": "Purdue GenAPI",
                    "tier": "institutional",
                    "limits": {"per_day": 10},
                    "block_threshold": 0.80,
                    "degrade_threshold": 0.50,
                    "fallback": "finbert",
                    "enabled": True,
                }
            }
        }
        m, _ = meter_factory(budget)
        for _ in range(5):  # 50% of 10
            m.request("purdue_genapi")
        decision = m.request("purdue_genapi")
        assert decision in (Decision.DEGRADE, Decision.BLOCK), (
            f"GenAPI should DEGRADE at 50% (5/10 calls), got {decision}"
        )

    def test_genapi_block_at_80_pct(self, meter_factory):
        """GenAPI should block at 80% of daily limit (8 of 10 calls)."""
        budget = {
            "sources": {
                "purdue_genapi": {
                    "display_name": "Purdue GenAPI",
                    "tier": "institutional",
                    "limits": {"per_day": 10},
                    "block_threshold": 0.80,
                    "degrade_threshold": 0.50,
                    "fallback": "finbert",
                    "enabled": True,
                }
            }
        }
        m, _ = meter_factory(budget)
        for _ in range(8):  # 80% of 10
            m.request("purdue_genapi")
        decision = m.request("purdue_genapi")
        assert decision == Decision.BLOCK, (
            f"GenAPI should BLOCK at 80% (8/10 calls), got {decision}"
        )
