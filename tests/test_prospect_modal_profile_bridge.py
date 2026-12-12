"""Prospect modal -> standard player modal bridge (2026-12-05).

Kaedon's settled model: the two modals stay separate worlds with a
one-way bridge. Inside the PROSPECT modal, a "Full player profile"
action opens the player's standard player modal — shown ONLY when
that player is actually in the NFL system (has a sleeper_id AND
exists in the site's NFL player pool). Pre-draft prospects show no
such action; it appears on its own once a player is drafted and
linked. Veterans get NO prospect tab in the standard modal (that
direction is PR #3445's rework, not this bridge).

The serve gate mirrors the Class Strength has-value guard: a live
prospect's stored sleeper_id may be a name-only auto-link to an NFL
namesake, so live rows light the bridge only when draft_confirmed;
archive rows are drafted by construction and their ids come through
the gsis crosswalk.

Synthetic fixtures only; no DB needed.
"""

import os
import sys
from contextlib import contextmanager

import pytest

pytest.importorskip("pandas")  # noqa: F401  (keeps CI shard conventions)
pytest.importorskip("flask")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dashboard_services import rookie_api as ra

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _read(rel):
    with open(os.path.join(_ROOT, rel), encoding="utf-8") as fh:
        return fh.read()


def _function_source(source, name):
    start = source.index("function %s(" % name)
    brace = source.index("{", start)
    depth = 0
    for pos in range(brace, len(source)):
        if source[pos] == "{":
            depth += 1
        elif source[pos] == "}":
            depth -= 1
            if depth == 0:
                return source[start:pos + 1]
    raise AssertionError("unterminated %s" % name)


# ── Pool + draft fixtures ────────────────────────────────────────

# 7564: a drafted player in the pool. 11969: an NFL namesake's id —
# in the pool (he is a real NFL player) but attached to an undrafted
# prospect by the name-only auto-link; the draft gate is what keeps
# the bridge dark for the prospect.
_POOL = {
    "7564": {"name": "Drafted Vet", "pos": "WR"},
    "11969": {"name": "Namesake Pro", "pos": "WR"},
}


@pytest.fixture
def pool(monkeypatch):
    monkeypatch.setattr(
        "utils.utils.load_players_index", lambda: dict(_POOL))
    return _POOL


class _FakeConn:
    def __init__(self, row):
        self._row = row

    def execute(self, sql, params):
        return self

    def fetchone(self):
        return self._row


def _patch_draft_confirmed(monkeypatch, row):
    @contextmanager
    def fake_get_conn():
        yield _FakeConn(row)

    monkeypatch.setattr(
        "dashboard_services.db.get_conn", lambda: fake_get_conn())


# ── The pool check ───────────────────────────────────────────────

class TestSleeperInNflPool:
    def test_in_pool(self, pool):
        assert ra._sleeper_in_nfl_pool("7564") is True

    def test_not_in_pool(self, pool):
        assert ra._sleeper_in_nfl_pool("4242") is False

    def test_no_id(self, pool):
        assert ra._sleeper_in_nfl_pool(None) is False
        assert ra._sleeper_in_nfl_pool("") is False

    def test_index_unavailable_fails_closed(self, monkeypatch):
        monkeypatch.setattr(
            "utils.utils.load_players_index", lambda: None)
        assert ra._sleeper_in_nfl_pool("7564") is False

    def test_index_error_fails_closed(self, monkeypatch):
        def boom():
            raise RuntimeError("index unreadable")
        monkeypatch.setattr("utils.utils.load_players_index", boom)
        assert ra._sleeper_in_nfl_pool("7564") is False


# ── The draft_confirmed read ─────────────────────────────────────

class TestLiveDraftConfirmed:
    def test_confirmed(self, monkeypatch):
        _patch_draft_confirmed(monkeypatch, {"draft_confirmed": True})
        assert ra._live_draft_confirmed("ROOKIE_2026_X") is True

    def test_not_confirmed(self, monkeypatch):
        _patch_draft_confirmed(monkeypatch, {"draft_confirmed": False})
        assert ra._live_draft_confirmed("ROOKIE_2027_X") is False

    def test_missing_row(self, monkeypatch):
        _patch_draft_confirmed(monkeypatch, None)
        assert ra._live_draft_confirmed("ROOKIE_2027_X") is False

    def test_db_error_fails_closed(self, monkeypatch):
        def boom():
            raise RuntimeError("no db")
        monkeypatch.setattr("dashboard_services.db.get_conn", boom)
        assert ra._live_draft_confirmed("ROOKIE_2027_X") is False


# ── The four payload cases ───────────────────────────────────────

class TestAttachProfileBridge:
    def test_drafted_linked_live_prospect_shows(self, pool):
        payload = {"sleeper_id": "7564"}
        ra._attach_profile_bridge(payload, draft_confirmed=True)
        assert payload["has_player_profile"] is True
        assert payload["sleeper_id"] == "7564"

    def test_undrafted_namesake_link_stays_dark(self, pool):
        # The stored id IS in the pool (it is the namesake's own
        # id); only the draft gate keeps the bridge off.
        payload = {"sleeper_id": "11969"}
        ra._attach_profile_bridge(payload, draft_confirmed=False)
        assert payload["has_player_profile"] is False
        assert payload["sleeper_id"] == "11969"

    def test_archive_row_with_crosswalk_id_shows(self, pool):
        # _archive_detail calls the attach with draft_confirmed=True:
        # archive rows are drafted by construction.
        payload = {"sleeper_id": "7564"}
        ra._attach_profile_bridge(payload, draft_confirmed=True)
        assert payload["has_player_profile"] is True

    def test_archive_row_without_id_stays_dark(self, pool):
        payload = {"sleeper_id": None}
        ra._attach_profile_bridge(payload, draft_confirmed=True)
        assert payload["has_player_profile"] is False
        assert payload["sleeper_id"] is None

    def test_drafted_linked_but_not_in_pool_stays_dark(self, pool):
        payload = {"sleeper_id": "4242"}
        ra._attach_profile_bridge(payload, draft_confirmed=True)
        assert payload["has_player_profile"] is False


# ── Archive detail end to end (fixture store) ────────────────────

def _archive_store_row(**over):
    row = {
        "player_name": "Drafted Vet", "position": "WR",
        "draft_class_year": 2021, "school": "State U",
        "actual_pick": 15, "prospect_score": 90.5,
        "production_score": 88.0, "efficiency_score": 81.0,
        "breakout_profile_score": 77.0, "competition_score": 66.0,
        "model_version": "3.27", "key_reasons": None,
        "sleeper_id": "7564",
    }
    row.update(over)
    return row


@pytest.fixture
def archive_env(monkeypatch, pool):
    rows = [_archive_store_row(),
            _archive_store_row(player_name="Unlinked Vet",
                               sleeper_id=None)]
    monkeypatch.setattr(ra, "_archive_store_rows", lambda year=None: rows)
    monkeypatch.setattr(
        ra, "reference_population",
        lambda pos: {"values": {}, "drivers": {}, "classes": [], "n": 0})
    monkeypatch.setattr(ra, "_archive_ref_lookup", lambda pos: {})
    # No stored season lines in the fixture world.
    monkeypatch.setattr(ra, "_source_data_seasons", lambda pid: [])
    return rows


class TestArchiveDetailBridge:
    def test_crosswalk_id_lights_the_bridge(self, archive_env):
        detail = ra._archive_detail(
            ra.archive_player_id(2021, "WR", "Drafted Vet"))
        assert detail is not None
        assert detail["sleeper_id"] == "7564"
        assert detail["has_player_profile"] is True

    def test_no_id_no_bridge(self, archive_env):
        detail = ra._archive_detail(
            ra.archive_player_id(2021, "WR", "Unlinked Vet"))
        assert detail is not None
        assert detail["sleeper_id"] is None
        assert detail["has_player_profile"] is False


# ── Serve wiring ─────────────────────────────────────────────────

class TestServeWiring:
    def test_live_detail_attaches_behind_the_draft_gate(self):
        src = _read("dashboard_services/rookie_api.py")
        assert "_attach_profile_bridge(" in src
        # The stored flag is resolved once and the same resolution
        # gates both the market facts and the profile bridge.
        assert "_dc = _live_draft_confirmed(player_id)" in src
        assert "draft_confirmed=_dc" in src

    def test_archive_detail_attaches_as_drafted(self):
        src = _read("dashboard_services/rookie_api.py")
        assert "_attach_profile_bridge(detail, draft_confirmed=True)" in src


# ── Frontend pair ────────────────────────────────────────────────

class TestFrontendPair:
    def test_both_copies_stay_byte_consistent(self):
        app = _read("static/app.js")
        page = _read("static/prospects.js")
        a = _function_source(app, "rcfRcRenderProfileLink").replace(
            "rcf", "rk")
        b = _function_source(page, "rkRcRenderProfileLink")
        assert a == b

    def test_skeleton_hosts_exist_in_both(self):
        assert 'id="rcfRcProfileLink"' in _read("static/app.js")
        assert 'id="rkRcProfileLink"' in _read("static/prospects.js")

    def test_fill_detail_calls_the_renderer_in_both(self):
        app_fn = _function_source(_read("static/app.js"), "rcfFillDetail")
        page_fn = _function_source(
            _read("static/prospects.js"), "rkFillDetail")
        assert "rcfRcRenderProfileLink(r, d)" in app_fn
        assert "rkRcRenderProfileLink(r, d)" in page_fn

    def test_click_opens_the_standard_modal_via_the_existing_opener(self):
        for src, name in ((_read("static/app.js"),
                           "rcfRcRenderProfileLink"),
                          (_read("static/prospects.js"),
                           "rkRcRenderProfileLink")):
            fn = _function_source(src, name)
            # The flag gates the row; the click leaves the prospect
            # modal and calls player_modal.js's own entry point.
            assert "has_player_profile" in fn
            assert "rkCloseModal()" in fn
            assert "openPlayerModal(pid, name, { force: true })" in fn
            assert "Full player profile" in fn

    def test_styles_are_a_plain_text_button(self):
        css = _read("static/dashboard.css")
        assert ".rc-profile-link" in css
        # The shared block sits before the merged icons.css block.
        assert css.index(".rc-profile-link") < css.index(
            "MERGED: icons.css")
        rule = css[css.index(".rc-profile-link {"):css.index(
            "}", css.index(".rc-profile-link {"))]
        assert "border: none" in rule
        assert "background: none" in rule
        assert "999px" not in rule
