"""Off-web precompute pass: orchestration, freshness, combos.

Pure unit tests: dashboard_services.precompute_job and
dashboard_services.player_precompute are stdlib-only, so no flask /
pandas / numpy importorskip guards are needed here.
"""
from datetime import datetime, timedelta, timezone

from dashboard_services import player_precompute as pc
from dashboard_services import precompute_job as job
from dashboard_services.portfolio_summary import ContextPending


def _ts(dt):
    return dt.timestamp()


def _fresh_summary(age_s=60):
    gen = datetime.now(timezone.utc) - timedelta(seconds=age_s)
    return {"state": "ready", "generated_at": gen.isoformat()}


# ── summary_is_fresh ─────────────────────────────────────────────────

def test_summary_fresh_within_ttl():
    assert job.summary_is_fresh(_fresh_summary(60), 3600) is True


def test_summary_stale_beyond_ttl():
    assert job.summary_is_fresh(_fresh_summary(7200), 3600) is False


def test_summary_postseason_unknown_never_fresh():
    cached = _fresh_summary(10)
    cached["postseason_unknown"] = True
    assert job.summary_is_fresh(cached, 3600) is False


def test_summary_malformed_is_miss():
    assert job.summary_is_fresh(None, 3600) is False
    assert job.summary_is_fresh({}, 3600) is False
    assert job.summary_is_fresh({"generated_at": "junk"}, 3600) is False


# ── rostered_player_ids ──────────────────────────────────────────────

def test_rostered_ids_dedupes_in_order():
    ctx = {"rosters": [
        {"players": ["1", "2", "3"]},
        {"players": ["3", "4"]},
        {},
    ]}
    assert job.rostered_player_ids(ctx) == ["1", "2", "3", "4"]
    assert job.rostered_player_ids(None) == []
    assert job.rostered_player_ids({}) == []


# ── run_portfolio_pass ───────────────────────────────────────────────

def _pass_deps(cached=None, build=None):
    calls = {"built": []}

    def _build(account_id, membership, loader):
        calls["built"].append(membership["league_id"])
        # Exercise the loader the way build_league_summary does.
        loader(membership["platform"], membership["league_id"],
               membership["season"])
        return build(membership) if build else {"state": "ready"}

    deps = dict(
        account_ids=[7],
        leagues_for_account=lambda aid: [
            {"platform": "sleeper", "league_id": "L1", "season": 2026},
            {"platform": "espn", "league_id": "L2", "season": 2026},
        ],
        cached_summary=lambda *a: cached,
        build_summary=_build,
        context_loader=lambda p, lid, yr: {
            "rosters": [{"players": ["p1", "p2"]}]},
    )
    return deps, calls


def test_pass_builds_missing_summaries_and_harvests_rostered():
    deps, calls = _pass_deps(cached=None)
    stats = job.run_portfolio_pass(2026, **deps)
    assert stats["built"] == 2
    assert stats["failed"] == 0
    assert calls["built"] == ["L1", "L2"]
    assert stats["rostered_ids"] == ["p1", "p2"]


def test_pass_skips_fresh_summaries():
    deps, calls = _pass_deps(cached=_fresh_summary(60))
    stats = job.run_portfolio_pass(2026, **deps)
    assert stats["built"] == 0
    assert stats["skipped_fresh"] == 2
    assert calls["built"] == []


def test_pass_force_rebuilds_fresh_summaries():
    deps, calls = _pass_deps(cached=_fresh_summary(60))
    stats = job.run_portfolio_pass(2026, force=True, **deps)
    assert stats["built"] == 2


def test_pass_fail_soft_per_league():
    def build(membership):
        if membership["league_id"] == "L1":
            raise RuntimeError("provider down")
        return {"state": "ready"}

    deps, _calls = _pass_deps(cached=None, build=build)
    stats = job.run_portfolio_pass(2026, **deps)
    assert stats["failed"] == 1
    assert stats["built"] == 1


def test_pass_context_pending_counts_pending_not_failed():
    def build(membership):
        raise ContextPending("warming")

    deps, _calls = _pass_deps(cached=None, build=build)
    stats = job.run_portfolio_pass(2026, **deps)
    assert stats["pending"] == 2
    assert stats["failed"] == 0


def test_pass_max_leagues_bounds_work():
    deps, calls = _pass_deps(cached=None)
    stats = job.run_portfolio_pass(2026, max_leagues=1, **deps)
    assert stats["leagues"] == 1
    assert calls["built"] == ["L1"]


def test_pass_skips_wrong_season_memberships():
    deps, _calls = _pass_deps(cached=None)
    deps["leagues_for_account"] = lambda aid: [
        {"platform": "sleeper", "league_id": "OLD", "season": 2025}]
    stats = job.run_portfolio_pass(2026, **deps)
    assert stats["skipped_season"] == 1
    assert stats["built"] == 0


# ── player precompute combos ─────────────────────────────────────────

def test_default_combos_cover_sizes_8_10_12_14_both_types():
    sizes = {(lt, ls) for lt, ls in pc.DEFAULT_COMBOS}
    assert sizes == {("1qb", 8), ("sf", 8), ("1qb", 10), ("sf", 10),
                     ("1qb", 12), ("sf", 12), ("1qb", 14), ("sf", 14)}
