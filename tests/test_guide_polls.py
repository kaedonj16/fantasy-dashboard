"""Guide poll voting (Dynasty Outlook strips + Tate versus polls).

Covers the registry, the vote/results endpoints (one vote per browser
token, percentages only, no raw counts anywhere in a response), the
rendered voting markup with its no-JS static fallback, and the
087 migration's idempotent shape.
"""
import sys
from pathlib import Path

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUTLOOK_SLUGS = [
    "dynasty-outlook-washington-burden-golden",
    "dynasty-outlook-olave-flowers-mcmillan",
    "dynasty-outlook-chase-st-brown-lamb",
    "dynasty-outlook-burden-tate-golden",
]
TATE_SLUG = "carnell-tate-trade-polls"


# ── Fake Postgres connection (dict-backed) ───────────────────────────────────

class _FakeCursor:
    def __init__(self, rows):
        self._rows = rows

    def fetchall(self):
        return list(self._rows)

    def fetchone(self):
        return self._rows[0] if self._rows else None


class _FakeConn:
    """Implements just the statements the guide-poll store issues.
    The store dict is {(poll_id, voter_token): option_key}, which is
    exactly the table's PRIMARY KEY, so dict setdefault IS the
    ON CONFLICT DO NOTHING dedupe."""

    def __init__(self, store):
        self.store = store

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def commit(self):
        pass

    def execute(self, sql, params=()):
        norm = " ".join(str(sql).split()).upper()
        if norm.startswith("CREATE TABLE"):
            return _FakeCursor([])
        if norm.startswith("INSERT INTO GUIDE_POLL_VOTES"):
            poll_id, option_key, token = params
            self.store.setdefault((poll_id, token), option_key)
            return _FakeCursor([])
        if norm.startswith("SELECT OPTION_KEY FROM GUIDE_POLL_VOTES"):
            poll_id, token = params
            pick = self.store.get((poll_id, token))
            return _FakeCursor([{"option_key": pick}] if pick else [])
        if norm.startswith("SELECT OPTION_KEY, COUNT(*)"):
            (poll_id,) = params
            counts = {}
            for (pid, _tok), opt in self.store.items():
                if pid == poll_id:
                    counts[opt] = counts.get(opt, 0) + 1
            rows = [{"option_key": k, "n": v} for k, v in sorted(counts.items())]
            return _FakeCursor(rows)
        raise AssertionError(f"unexpected SQL: {norm[:60]}")


@pytest.fixture
def poll_env(offline_client, monkeypatch):
    import dashboard_services.db as db
    import routes.guide_polls as gp

    store = {}
    monkeypatch.setattr(db, "get_conn", lambda *a, **k: _FakeConn(store))
    monkeypatch.setattr(gp, "_TABLE_READY", False)
    return offline_client, store


# ── Registry ─────────────────────────────────────────────────────────────────

def test_registry_covers_the_five_poll_guides():
    from routes.guide_polls import GUIDE_POLLS, POLLS_BY_ID
    assert sorted(GUIDE_POLLS) == sorted(OUTLOOK_SLUGS + [TATE_SLUG])
    assert len(POLLS_BY_ID) == 12  # 4 outlook polls + 8 tate polls
    for polls in GUIDE_POLLS.values():
        for poll in polls:
            assert poll["question"] == "Who you taking?"
            keys = [o["key"] for o in poll["options"]]
            assert len(keys) == len(set(keys)) and all(keys)


def test_registry_options_are_the_articles_own_names():
    from routes.guide_polls import GUIDE_POLLS
    outlook = GUIDE_POLLS["dynasty-outlook-olave-flowers-mcmillan"][0]
    labels = [o["label"] for o in outlook["options"]]
    assert labels == ["Chris Olave", "Zay Flowers", "Tetairoa McMillan"]
    tate_first = GUIDE_POLLS[TATE_SLUG][0]
    labels = [o["label"] for o in tate_first["options"]]
    assert labels == ["Carnell Tate", "Garrett Wilson + a 2028 first-round pick"]


def test_percentages_sum_to_100_and_hide_counts():
    from routes.guide_polls import percentages
    pct = percentages({"a": 2, "b": 1}, ["a", "b"])
    assert pct == {"a": 67, "b": 33}
    assert sum(pct.values()) == 100
    assert percentages({}, ["a", "b"]) == {"a": 0, "b": 0}
    pct = percentages({"a": 1, "b": 1, "c": 1}, ["a", "b", "c"])
    assert sum(pct.values()) == 100


# ── Endpoints ────────────────────────────────────────────────────────────────

def _no_counts_anywhere(obj):
    if isinstance(obj, dict):
        for key, val in obj.items():
            assert key not in ("count", "counts", "votes", "total", "n"), key
            _no_counts_anywhere(val)
    elif isinstance(obj, list):
        for val in obj:
            _no_counts_anywhere(val)


def test_first_vote_counts_and_returns_percentages(poll_env):
    client, store = poll_env
    res = client.post(
        "/api/guide-polls/dynasty-outlook-olave-flowers-mcmillan/vote",
        json={"option": "chris-olave"},
    )
    assert res.status_code == 200
    data = res.get_json()
    assert data["ok"] is True and data["voted"] is True
    assert data["your_pick"] == "chris-olave"
    assert data["percentages"]["chris-olave"] == 100
    assert sum(data["percentages"].values()) == 100
    _no_counts_anywhere(data)
    assert len(store) == 1
    # The vote set the long-lived voter cookie.
    assert "br_guide_poll_voter=" in (res.headers.get("Set-Cookie") or "")


def test_repeat_vote_same_browser_does_not_double_count(poll_env):
    client, store = poll_env
    url = "/api/guide-polls/carnell-tate-trade-polls-1/vote"
    first = client.post(url, json={"option": "carnell-tate"})
    assert first.get_json()["percentages"]["carnell-tate"] == 100
    # Same browser (cookie carried by the client) votes the other side:
    # no second vote, no vote change, percentages untouched.
    second = client.post(
        url, json={"option": "garrett-wilson-a-2028-first-round-pick"})
    data = second.get_json()
    assert data["voted"] is True
    assert data["your_pick"] == "carnell-tate"
    assert data["percentages"]["carnell-tate"] == 100
    assert len(store) == 1


def test_results_split_across_browsers(poll_env):
    client, store = poll_env
    from routes.guide_polls import cast_vote
    cast_vote("carnell-tate-trade-polls-2", "carnell-tate", "tok-a")
    cast_vote("carnell-tate-trade-polls-2", "carnell-tate", "tok-b")
    cast_vote("carnell-tate-trade-polls-2", "matthew-golden", "tok-c")
    res = client.get("/api/guide-polls/carnell-tate-trade-polls-2/results")
    data = res.get_json()
    assert data["percentages"] == {"carnell-tate": 67, "matthew-golden": 33}
    assert data["voted"] is False and data["your_pick"] is None
    _no_counts_anywhere(data)


def test_results_show_own_pick_from_cookie(poll_env):
    client, store = poll_env
    from routes.guide_polls import cast_vote
    cast_vote("dynasty-outlook-chase-st-brown-lamb", "ceedee-lamb", "tok-me")
    client.set_cookie("br_guide_poll_voter", "tok-me")
    res = client.get(
        "/api/guide-polls/dynasty-outlook-chase-st-brown-lamb/results")
    data = res.get_json()
    assert data["voted"] is True and data["your_pick"] == "ceedee-lamb"


def test_unknown_poll_and_option_rejected(poll_env):
    client, _ = poll_env
    assert client.get("/api/guide-polls/nope/results").status_code == 404
    assert client.post("/api/guide-polls/nope/vote",
                       json={"option": "x"}).status_code == 404
    res = client.post(
        "/api/guide-polls/carnell-tate-trade-polls-1/vote",
        json={"option": "not-a-side"})
    assert res.status_code == 400
    res = client.post(
        "/api/guide-polls/carnell-tate-trade-polls-1/vote", json={})
    assert res.status_code == 400


# ── Rendering ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("slug", OUTLOOK_SLUGS)
def test_outlook_guide_renders_voting_ui_with_static_fallback(offline_client, slug):
    body = offline_client.get(f"/guides/{slug}").get_data(as_text=True)
    assert f'data-guide-poll="{slug}"' in body
    assert "Who you taking?" in body
    assert "/api/guide-polls/" in body  # the poll script is emitted
    # No-JS fallback: the original static strip is still there.
    assert '<div class="do-poll">' in body
    assert '<div class="do-poll-names">' in body
    # The results region ships empty: percentages are never hardcoded.
    assert 'aria-live="polite" hidden></div>' in body


def test_tate_guide_renders_eight_voting_blocks(offline_client):
    body = offline_client.get(f"/guides/{TATE_SLUG}").get_data(as_text=True)
    for n in range(1, 9):
        assert f'data-guide-poll="{TATE_SLUG}-{n}"' in body
    assert body.count('<div class="poll-vs">') == 8
    assert body.count('<div class="poll-vs-sides">') == 8  # static fallback


def test_guide_without_polls_has_no_voting_markup(offline_client):
    body = offline_client.get("/guides/dynasty-trade-value").get_data(as_text=True)
    assert "data-guide-poll" not in body
    assert "/api/guide-polls/" not in body


# ── Migration ────────────────────────────────────────────────────────────────

def test_migration_087_is_idempotent_shaped():
    sql = (ROOT / "migrations" / "087_guide_poll_votes.sql").read_text(
        encoding="utf-8")
    assert "CREATE TABLE IF NOT EXISTS guide_poll_votes" in sql
    assert "PRIMARY KEY (poll_id, voter_token)" in sql
    # Applying it twice is a no-op by construction: the only DDL in the
    # file is the IF NOT EXISTS create above.
    ddl = [ln.strip() for ln in sql.splitlines()
           if ln.strip().upper().startswith("CREATE TABLE")]
    assert ddl == ["CREATE TABLE IF NOT EXISTS guide_poll_votes ("]
