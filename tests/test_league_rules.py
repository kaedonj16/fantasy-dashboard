"""League rules record (Wave 1): precedence, overlay, confirmation.

The record is the league's ground truth for playoff format / waiver
system / keepers, resolved user_confirmed > feed > derived >
default_unverified and applied to ctxs as a serve-time overlay. Storage
is stubbed at the module's fetch/store seams so these tests pin the
resolution logic without a database; the DB paths fail soft by design.
"""
import pytest

from utils import league_rules as lr


@pytest.fixture()
def store(monkeypatch):
    holder = {"stored": None, "saved": []}

    def fake_fetch(platform, league_id, season):
        return holder["stored"]

    def fake_store(record):
        holder["saved"].append(dict(record))
        holder["stored"] = dict(record)
        return True

    monkeypatch.setattr(lr, "_fetch_record", fake_fetch)
    monkeypatch.setattr(lr, "_store_record", fake_store)
    lr._DERIVE_ATTEMPTED.clear()
    return holder


def _record(**kw):
    rec = lr._blank_record("fleaflicker", "92916", 2026)
    rec.update(kw)
    return rec


# ── Precedence ──────────────────────────────────────────────────────────

def test_user_confirmed_beats_feed(store):
    store["stored"] = _record(
        source=lr.SOURCE_USER_CONFIRMED, playoff_teams=8,
        playoff_week_start=15,
    )
    out = lr.resolve_league_rules(
        "sleeper", "92916", 2026,
        provider_settings={"playoff_teams": 6, "playoff_week_start": 14},
        total_rosters=12,
    )
    assert out["source"] == lr.SOURCE_USER_CONFIRMED
    assert out["playoff_teams"] == 8
    assert store["saved"] == []


def test_feed_beats_derived_and_default(store):
    deriver_calls = []

    def deriver(platform, league_id, season):
        deriver_calls.append(1)
        return {"playoff_teams": 4, "playoff_week_start": 15}

    out = lr.resolve_league_rules(
        "sleeper", "abc", 2026,
        provider_settings={"playoff_teams": 8, "playoff_week_start": 15},
        total_rosters=12, deriver=deriver,
    )
    assert out["source"] == lr.SOURCE_FEED
    assert out["playoff_teams"] == 8
    assert deriver_calls == []


def test_derived_beats_default(store):
    out = lr.resolve_league_rules(
        "fleaflicker", "92916", 2026,
        provider_settings={"playoff_teams": 6, "playoff_week_start": 15},
        total_rosters=12,
        deriver=lambda p, l, s: {"playoff_teams": 8,
                                 "playoff_week_start": 15},
    )
    assert out["source"] == lr.SOURCE_DERIVED
    assert out["playoff_teams"] == 8


def test_fresh_default_record_skips_deriver(store):
    # Durable negative marker (2026-12-22): a default_unverified record
    # stored moments ago means some worker already paid the deriver's
    # live provider fan-out and it fail-closed. A fresh process (empty
    # _DERIVE_ATTEMPTED, as the fixture leaves it) must NOT pay it
    # again on a request thread.
    from datetime import datetime, timezone
    store["stored"] = _record(
        source=lr.SOURCE_DEFAULT, playoff_teams=6, playoff_week_start=15,
        updated_at=datetime.now(timezone.utc).isoformat(),
    )
    calls = []
    out = lr.resolve_league_rules(
        "fleaflicker", "92916", 2026,
        provider_settings={"playoff_teams": 6, "playoff_week_start": 15},
        total_rosters=12,
        deriver=lambda p, l, s: calls.append(1) or None,
    )
    assert calls == []
    assert out["source"] == lr.SOURCE_DEFAULT
    assert store["saved"] == []


def test_stale_default_record_retries_deriver_and_bumps_marker(store):
    # Past the 24h retry window the deriver runs again; when it fails
    # closed once more, the existing default record is re-stored
    # unchanged so its updated_at (the durable marker) advances and
    # sibling workers skip their own attempt for the next window.
    from datetime import datetime, timedelta, timezone
    stale = (datetime.now(timezone.utc)
             - timedelta(hours=25)).isoformat()
    store["stored"] = _record(
        source=lr.SOURCE_DEFAULT, playoff_teams=6, playoff_week_start=15,
        updated_at=stale,
    )
    calls = []
    out = lr.resolve_league_rules(
        "fleaflicker", "92916", 2026,
        provider_settings={"playoff_teams": 6, "playoff_week_start": 15},
        total_rosters=12,
        deriver=lambda p, l, s: calls.append(1) or None,
    )
    assert calls == [1]
    assert out["source"] == lr.SOURCE_DEFAULT
    assert len(store["saved"]) == 1
    assert store["saved"][0]["source"] == lr.SOURCE_DEFAULT
    assert store["saved"][0]["playoff_teams"] == 6


def test_stale_default_record_can_still_derive(store):
    # The retry window delays re-derivation, it does not disable it:
    # once stale, a deriver that now succeeds lands exactly as before.
    from datetime import datetime, timedelta, timezone
    stale = (datetime.now(timezone.utc)
             - timedelta(hours=25)).isoformat()
    store["stored"] = _record(
        source=lr.SOURCE_DEFAULT, playoff_teams=6, playoff_week_start=15,
        updated_at=stale,
    )
    out = lr.resolve_league_rules(
        "fleaflicker", "92916", 2026,
        provider_settings={"playoff_teams": 6, "playoff_week_start": 15},
        total_rosters=12,
        deriver=lambda p, l, s: {"playoff_teams": 8,
                                 "playoff_week_start": 15},
    )
    assert out["source"] == lr.SOURCE_DERIVED
    assert out["playoff_teams"] == 8


def test_stored_derived_full_league_field_is_poison_and_reresolved(store):
    # 92916 regression: the scoreboard-count deriver stored 12 of 12
    # (consolation games counted as playoff matches) for a true 8-team
    # field, and the overlay stamped 100% odds / all-clinched. A stored
    # DERIVED record at league size must be treated as absent.
    store["stored"] = _record(
        source=lr.SOURCE_DERIVED, playoff_teams=12, playoff_week_start=15,
    )
    out = lr.resolve_league_rules(
        "fleaflicker", "92916", 2026,
        provider_settings={"playoff_teams": 6, "playoff_week_start": 15},
        total_rosters=12, deriver=lambda p, l, s: None,
    )
    assert out["source"] == lr.SOURCE_DEFAULT
    assert out["playoff_teams"] == 6
    # The default store overwrites the poisoned row.
    assert store["saved"][-1]["source"] == lr.SOURCE_DEFAULT


def test_fresh_derivation_at_league_size_is_never_stored(store):
    out = lr.resolve_league_rules(
        "fleaflicker", "92916", 2026,
        provider_settings={"playoff_teams": 6, "playoff_week_start": 15},
        total_rosters=12,
        deriver=lambda p, l, s: {"playoff_teams": 12,
                                 "playoff_week_start": 15},
    )
    assert out["source"] == lr.SOURCE_DEFAULT
    assert all(s["source"] != lr.SOURCE_DERIVED for s in store["saved"])


def test_stored_derived_sane_field_still_wins(store):
    store["stored"] = _record(
        source=lr.SOURCE_DERIVED, playoff_teams=8, playoff_week_start=15,
    )
    out = lr.resolve_league_rules(
        "fleaflicker", "92916", 2026,
        provider_settings={"playoff_teams": 6, "playoff_week_start": 15},
        total_rosters=12, deriver=lambda p, l, s: None,
    )
    assert out["source"] == lr.SOURCE_DERIVED
    assert out["playoff_teams"] == 8


def test_user_confirmed_full_league_field_is_untouched(store):
    # A confirmed 12-of-12 is the user's call, not deriver poison.
    store["stored"] = _record(
        source=lr.SOURCE_USER_CONFIRMED, playoff_teams=12,
        playoff_week_start=15,
    )
    out = lr.resolve_league_rules(
        "fleaflicker", "92916", 2026,
        provider_settings={"playoff_teams": 6, "playoff_week_start": 15},
        total_rosters=12, deriver=lambda p, l, s: None,
    )
    assert out["source"] == lr.SOURCE_USER_CONFIRMED
    assert out["playoff_teams"] == 12
    assert store["saved"] == []


def test_default_unverified_when_nothing_better(store):
    out = lr.resolve_league_rules(
        "fleaflicker", "92916", 2026,
        provider_settings={"playoff_teams": 6, "playoff_week_start": 15},
        total_rosters=12, deriver=lambda p, l, s: None,
    )
    assert out["source"] == lr.SOURCE_DEFAULT
    # The provider's silent defaults are carried, but labelled.
    assert out["playoff_teams"] == 6
    assert out["playoff_week_start"] == 15


def test_stored_feed_survives_a_settings_blip(store):
    store["stored"] = _record(
        platform="sleeper", league_id="abc",
        source=lr.SOURCE_FEED, playoff_teams=10, playoff_week_start=14,
    )
    out = lr.resolve_league_rules(
        "sleeper", "abc", 2026, provider_settings={}, total_rosters=12,
        deriver=lambda p, l, s: {"playoff_teams": 4},
    )
    assert out["source"] == lr.SOURCE_FEED
    assert out["playoff_teams"] == 10


def test_fleaflicker_settings_are_never_feed(store):
    out = lr.resolve_league_rules(
        "fleaflicker", "92916", 2026,
        provider_settings={"playoff_teams": 8, "playoff_week_start": 15},
        total_rosters=12, deriver=lambda p, l, s: None,
    )
    assert out["source"] == lr.SOURCE_DEFAULT


def test_mfl_counts_as_feed_only_with_payload_flag(store):
    no_flag = lr.resolve_league_rules(
        "mfl", "123", 2026,
        provider_settings={"playoff_teams": 8, "playoff_week_start": 15},
        total_rosters=12, deriver=lambda p, l, s: None,
    )
    assert no_flag["source"] == lr.SOURCE_DEFAULT
    store["stored"] = None
    lr._DERIVE_ATTEMPTED.clear()
    flagged = lr.resolve_league_rules(
        "mfl", "123", 2026,
        provider_settings={
            "playoff_teams": 8, "playoff_week_start": 15,
            "playoff_teams_from_feed": True,
        },
        total_rosters=12, deriver=lambda p, l, s: None,
    )
    assert flagged["source"] == lr.SOURCE_FEED
    assert flagged["playoff_teams"] == 8


def test_playoff_teams_clamped_to_league_size(store):
    out = lr.resolve_league_rules(
        "sleeper", "abc", 2026,
        provider_settings={"playoff_teams": 20, "playoff_week_start": 15},
        total_rosters=12,
    )
    assert out["playoff_teams"] == 12


def test_resolution_is_fail_soft_without_a_database(monkeypatch):
    monkeypatch.setattr(lr, "_ensure_table", lambda: False)
    lr._MEMO.clear()
    lr._DERIVE_ATTEMPTED.clear()
    out = lr.resolve_league_rules(
        "fleaflicker", "92916", 2026,
        provider_settings={"playoff_teams": 6, "playoff_week_start": 15},
        total_rosters=12,
    )
    assert out["source"] == lr.SOURCE_DEFAULT
    assert out["playoff_teams"] == 6


# ── Confirmation ────────────────────────────────────────────────────────

def test_confirm_validates_range(store):
    with pytest.raises(ValueError):
        lr.confirm_league_rules(
            "fleaflicker", "92916", 2026, playoff_teams=16,
            playoff_week_start=15, total_rosters=12,
        )
    with pytest.raises(ValueError):
        lr.confirm_league_rules(
            "fleaflicker", "92916", 2026, playoff_teams=8,
            playoff_week_start=15, waiver_type="sideways",
            total_rosters=12,
        )


def test_confirm_stores_user_confirmed_record(store):
    out = lr.confirm_league_rules(
        "fleaflicker", "92916", 2026, playoff_teams=8,
        playoff_week_start=15, waiver_type="rolling",
        waiver_process_time="03:00", waiver_process_days="daily",
        account_id=42, total_rosters=12,
    )
    assert out["source"] == lr.SOURCE_USER_CONFIRMED
    assert out["playoff_teams"] == 8
    assert out["waiver_type"] == "rolling"
    assert out["waiver_process_time"] == "03:00"
    assert out["confirmed_by"] == 42


# ── Overlay ─────────────────────────────────────────────────────────────

def _ctx(settings):
    return {
        "platform": "fleaflicker", "league_id": "92916", "season": 2026,
        "league_settings": dict(settings),
        "rosters": [{"roster_id": i} for i in range(1, 13)],
    }


def test_overlay_applies_derived_values_but_not_verification():
    # A Redis-hydrated ctx carries the provider's defaulted settings;
    # the overlay must correct them at serve time.
    ctx = _ctx({"playoff_teams": 6, "playoff_week_start": 15})
    record = _record(
        source=lr.SOURCE_DERIVED, playoff_teams=8, playoff_week_start=15,
        updated_at="2026-11-04T00:00:00+00:00",
    )
    lr.apply_rules_overlay(ctx, record=record)
    assert ctx["league_settings"]["playoff_teams"] == 8
    # Derived is enough for odds/picture/bracket, never for the
    # championship-odds verification flag.
    assert ctx["league_settings"]["playoff_format_verified"] is False
    assert ctx["_league_rules"]["source"] == lr.SOURCE_DERIVED


def test_overlay_user_confirmed_verifies_format():
    ctx = _ctx({"playoff_teams": 6, "playoff_week_start": 15})
    record = _record(
        source=lr.SOURCE_USER_CONFIRMED, playoff_teams=8,
        playoff_week_start=15, updated_at="2026-11-04T00:00:00+00:00",
    )
    lr.apply_rules_overlay(ctx, record=record)
    assert ctx["league_settings"]["playoff_teams"] == 8
    assert ctx["league_settings"]["playoff_format_verified"] is True


def test_overlay_keeps_provider_value_when_record_field_missing():
    ctx = _ctx({"playoff_teams": 6, "playoff_week_start": 15})
    record = _record(source=lr.SOURCE_FEED, playoff_teams=8,
                     playoff_week_start=None)
    lr.apply_rules_overlay(ctx, record=record)
    assert ctx["league_settings"]["playoff_teams"] == 8
    assert ctx["league_settings"]["playoff_week_start"] == 15
    assert ctx["league_settings"]["playoff_format_verified"] is True


# ── Fingerprint ─────────────────────────────────────────────────────────

# ── Keeper legality (PR 2) ──────────────────────────────────────────

def test_keeper_map_from_ctx_rosters():
    ctx = {"rosters": [
        {"roster_id": 1, "players": ["a", "b"], "keepers": ["a"]},
        {"roster_id": 2, "players": ["c"], "keepers": ["c", "d"]},
        {"roster_id": 3, "players": ["e"]},
    ]}
    by_roster = lr.keeper_locked_by_roster(ctx)
    assert by_roster == {"1": frozenset({"a"}), "2": frozenset({"c", "d"})}
    assert lr.keeper_locked_ids(ctx) == frozenset({"a", "c", "d"})
    assert lr.keeper_locked_ids(ctx, [2]) == frozenset({"c", "d"})
    assert lr.keeper_locked_ids(ctx, ["3"]) == frozenset()


def test_keeper_map_unknown_league_is_empty(store):
    ctx = {"platform": "fleaflicker", "league_id": "999", "season": 2026,
           "rosters": [{"roster_id": 1, "players": ["a"]}]}
    assert lr.keeper_locked_by_roster(ctx) == {}
    assert lr.keeper_locked_ids(ctx) == frozenset()


def test_keeper_map_falls_back_to_the_record(store):
    store["stored"] = _record(
        source=lr.SOURCE_FEED, designated_keepers={"7": ["x", "y"]},
        keepers_known=True)
    ctx = {"platform": "fleaflicker", "league_id": "92916", "season": 2026,
           "rosters": [{"roster_id": 7, "players": ["x", "y", "z"]}]}
    assert lr.keeper_locked_by_roster(ctx) == {"7": frozenset({"x", "y"})}


def test_keeper_map_record_without_known_flag_is_empty(store):
    store["stored"] = _record(
        source=lr.SOURCE_FEED, designated_keepers={"7": ["x"]},
        keepers_known=False)
    ctx = {"platform": "fleaflicker", "league_id": "92916", "season": 2026,
           "rosters": [{"roster_id": 7, "players": ["x"]}]}
    assert lr.keeper_locked_by_roster(ctx) == {}


def test_update_designated_keepers_writes_only_changes(store, monkeypatch):
    writes = []
    monkeypatch.setattr(
        lr, "_store_keepers",
        lambda p, l, s, m: writes.append(dict(m)) or True)
    rosters = [
        {"roster_id": 1, "keepers": ["b", "a"]},
        {"roster_id": 2, "players": ["c"]},  # no data: not in the map
    ]
    assert lr.update_designated_keepers("fleaflicker", "92916", 2026,
                                        rosters) is True
    assert writes == [{"1": ["a", "b"]}]
    # Same designations already stored: no second write.
    store["stored"] = _record(
        designated_keepers={"1": ["a", "b"]}, keepers_known=True)
    assert lr.update_designated_keepers("fleaflicker", "92916", 2026,
                                        rosters) is True
    assert len(writes) == 1
    # No roster carries designation data: nothing to persist.
    assert lr.update_designated_keepers(
        "fleaflicker", "92916", 2026,
        [{"roster_id": 9, "players": ["z"]}]) is False
    assert len(writes) == 1


def test_fingerprint_changes_with_the_record():
    a = _record(playoff_teams=6, playoff_week_start=15,
                updated_at="2026-11-01T00:00:00+00:00")
    b = _record(playoff_teams=8, playoff_week_start=15,
                updated_at="2026-11-01T00:00:00+00:00")
    c = _record(playoff_teams=8, playoff_week_start=15,
                updated_at="2026-11-04T00:00:00+00:00")
    assert lr.rules_fingerprint(a) != lr.rules_fingerprint(b)
    assert lr.rules_fingerprint(b) != lr.rules_fingerprint(c)
    assert lr.ctx_rules_fingerprint({}) == "none"
    assert lr.ctx_rules_fingerprint({"_league_rules": b}) \
        == lr.rules_fingerprint(b)


# ── waiver derivation from claim history ────────────────────────────────

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

_ET = ZoneInfo("America/New_York")
_MON = datetime(2026, 9, 7, tzinfo=_ET)  # a Monday


def _claim(day_offset, hour=3, minute=0, kind="waiver"):
    dt = _MON + timedelta(days=day_offset, hours=hour, minutes=minute)
    return {"type": kind, "created": int(dt.timestamp() * 1000)}


def test_derive_waiver_daily_3am_from_consistent_claims():
    # Fourteen claims across two full weeks, all at the 3 AM run
    # (a few stamped a minute into the run): daily, 03:00.
    rows = [_claim(d, minute=1 if d % 4 == 0 else 0) for d in range(14)]
    out = lr.derive_waiver_from_activity(rows)
    assert out == {
        "waiver_process_time": "03:00",
        "waiver_process_days": "daily",
        "waiver_process_tz": "America/New_York",
        "waiver_process_derived": True,
    }


def test_derive_waiver_ignores_free_agent_rows():
    rows = [_claim(d) for d in range(7)]
    rows += [_claim(d, hour=15, kind="free_agent") for d in range(7)]
    out = lr.derive_waiver_from_activity(rows)
    assert out["waiver_process_time"] == "03:00"


def test_derive_waiver_single_weekday_cadence():
    rows = [_claim(1 + 7 * w) for w in range(6)]  # Tuesdays only
    out = lr.derive_waiver_from_activity(rows)
    assert out["waiver_process_time"] == "03:00"
    assert out["waiver_process_days"] == "tue"


def test_derive_waiver_fails_closed_on_scattered_hours():
    rows = [_claim(d, hour=h)
            for d, h in enumerate([3, 7, 12, 18, 22, 3, 9, 15])]
    assert lr.derive_waiver_from_activity(rows) is None


def test_derive_waiver_fails_closed_on_thin_history():
    rows = [_claim(d) for d in range(4)]
    assert lr.derive_waiver_from_activity(rows) is None


def test_derive_waiver_fails_closed_on_ambiguous_cadence():
    # Claims only ever land Mon/Tue: cannot tell a Mon+Tue schedule
    # from a daily one nobody used later in the week.
    rows = [_claim(d) for d in (0, 1, 7, 8, 14, 15, 21, 22)]
    assert lr.derive_waiver_from_activity(rows) is None


def test_derive_waiver_fails_closed_without_claims():
    assert lr.derive_waiver_from_activity([]) is None
    assert lr.derive_waiver_from_activity(None) is None


def test_derive_waiver_real_92916_feed_shape_fails_closed():
    # League 92916's real processed-claim stamps (Fleaflicker feed,
    # captured live 2026-11-05): a dominant Wednesday 06:00 ET batch
    # (46 of 51) plus a Thursday minority at other hours. The batch
    # contradicts the league's daily processing and the cadence is
    # not single-story, so the only honest derivation is none: no
    # process time is stamped from this evidence.
    rows = [_claim(2, hour=6, minute=0) for _ in range(46)]  # Wed 06:00
    rows += [_claim(3, hour=16), _claim(3, hour=16),
             _claim(3, hour=8), _claim(3, hour=8),
             _claim(2, hour=12)]
    assert lr.derive_waiver_from_activity(rows) is None


def _waiver_deriver(**over):
    values = {
        "waiver_type": "rolling",
        "waiver_process_time": "03:00",
        "waiver_process_days": "daily",
        "waiver_process_tz": "America/New_York",
        "waiver_process_derived": True,
    }
    values.update(over)
    return lambda p, l, s: dict(values)


def test_resolve_merges_claim_history_waiver_on_first_derive(store):
    out = lr.resolve_league_rules(
        "fleaflicker", "92916", 2026,
        provider_settings={"playoff_teams": 6, "playoff_week_start": 15},
        total_rosters=12,
        deriver=_waiver_deriver(playoff_teams=8, playoff_week_start=15),
    )
    assert out["source"] == lr.SOURCE_DERIVED
    assert out["waiver_process_time"] == "03:00"
    assert out["waiver_type"] == "rolling"
    assert out["waiver_process_derived"] is True


def test_resolve_tops_up_waiver_on_already_derived_record(store):
    store["stored"] = _record(
        source=lr.SOURCE_DERIVED, playoff_teams=8, playoff_week_start=15)
    lr._WAIVER_DERIVE_ATTEMPTED.clear()
    out = lr.resolve_league_rules(
        "fleaflicker", "92916", 2026,
        provider_settings={"playoff_teams": 6, "playoff_week_start": 15},
        total_rosters=12, deriver=_waiver_deriver(),
    )
    # Playoff values untouched; only the waiver fields landed.
    assert out["source"] == lr.SOURCE_DERIVED
    assert out["playoff_teams"] == 8
    assert out["waiver_process_time"] == "03:00"
    assert out["waiver_process_derived"] is True
    assert store["saved"]


def test_resolve_top_up_refuses_unmarked_waiver_values(store):
    store["stored"] = _record(
        source=lr.SOURCE_DERIVED, playoff_teams=8, playoff_week_start=15)
    lr._WAIVER_DERIVE_ATTEMPTED.clear()
    out = lr.resolve_league_rules(
        "fleaflicker", "92916", 2026,
        provider_settings={"playoff_teams": 6, "playoff_week_start": 15},
        total_rosters=12,
        deriver=lambda p, l, s: {"waiver_process_time": "03:00"},
    )
    # No claim-history marker: the time is not evidence, not merged.
    assert out["waiver_process_time"] is None
    assert store["saved"] == []


# ── resolved_playoff_format (bracket consumers bypassing the ctx) ───

def test_resolved_playoff_format_returns_confirmed_format(store):
    store["stored"] = _record(
        source=lr.SOURCE_USER_CONFIRMED, playoff_teams=8,
        playoff_week_start=15,
    )
    fmt = lr.resolved_playoff_format(
        "fleaflicker", "92916", 2026,
        provider_settings={"playoff_teams": 6, "playoff_week_start": 15},
        total_rosters=12,
    )
    assert fmt == {"playoff_teams": 8, "playoff_week_start": 15}


def test_resolved_playoff_format_returns_derived_format(store):
    store["stored"] = _record(
        source=lr.SOURCE_DERIVED, playoff_teams=8, playoff_week_start=15,
    )
    fmt = lr.resolved_playoff_format(
        "fleaflicker", "92916", 2026,
        provider_settings={"playoff_teams": 6, "playoff_week_start": 15},
        total_rosters=12,
    )
    assert fmt == {"playoff_teams": 8, "playoff_week_start": 15}


def test_resolved_playoff_format_ignores_default_unverified(store):
    # A default_unverified record is just the provider's own defaults
    # (Fleaflicker's silent 6) round-tripped through the store; the
    # bracket must keep behaving as it does today for such leagues.
    store["stored"] = _record(
        source=lr.SOURCE_DEFAULT, playoff_teams=6, playoff_week_start=15,
    )
    fmt = lr.resolved_playoff_format(
        "fleaflicker", "92916", 2026,
        provider_settings={"playoff_teams": 6, "playoff_week_start": 15},
        total_rosters=12,
    )
    assert fmt is None
