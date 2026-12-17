"""Bell-panel changelog duplicates: headline rule, dedupe, sort order.

Regression (Kaedon screenshot, 2026-12-16): the 2026-12-15 playoff-mode
entry rendered TWICE in the notification bell, once as a vague "Update"
item (the recorded push inbox copy) and once as a giant bold paragraph
(the folded-in changelog copy). Three causes:

1. _entryHeadline (static/app.js, mirrored by the push-title rule in
   app.py) only accepted a colon head of <= 40 chars; the playoff head
   is 68 chars, so the JS fell back to title = the ENTIRE text, and the
   push fell back to the generic tag label "Update" as its title.
2. buildPanel deduped folded-in entries against recorded changelog
   inbox items by exact headline only, so the "Update"-titled inbox
   item never matched and both copies rendered. Production inbox items
   are already recorded that way (title = tag label, body = the entry
   text truncated to 120 chars), so the dedupe must also match on
   normalized body / reconstruction prefixes.
3. Changelog items sorted on Date.parse(entry.date) (midnight UTC)
   while displaying entry.date + "T12:00:00" (noon), so a "Tue 12:00
   PM" entry sorted below that morning's inbox items.

The JS logic is exercised by extracting the pure functions from
static/app.js and running them under node (same pattern as
tests/test_alert_dots.py); the app.py mirror is exercised through the
startup notifier with faked store/broadcast, as in
tests/test_changelog_push_dedupe.py.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

ROOT = Path(__file__).resolve().parent.parent

PLAYOFF_TEXT = (
    "Once your league's playoffs start, the site switches to playoff mode: "
    "headline odds become Title Odds from the championship sim, Playoff Path "
    "becomes your bracket path, and a team on a bye sees the game that "
    "decides its next opponent instead of an empty matchup slot. Anywhere "
    "title odds are not available, Playoff Odds stay in place."
)
PLAYOFF_HEAD = "Once your league's playoffs start, the site switches to playoff mode"
assert len(PLAYOFF_HEAD) == 68

NAV_TEXT = (
    "Navigation is reorganized: Stats is now Research, home to NFL Team "
    "Rankings, Advanced Metrics, and the Breakout Engine, and Awards, "
    "Graphs, and League History now live under League. Same pages, easier "
    "to find."
)

COLONLESS_TEXT = (
    "Autopilot now has its own tab in the notification bell, next to "
    "Updates and ScoreZone, and its own section in Notification Settings "
    "where Autopilot Alerts can be turned off in one place."
)


def _read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def _function_source(source: str, name: str) -> str:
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


# ── Source pins: the two headline mirrors and the sort timestamp ────────────

def test_headline_limit_is_80_in_both_mirrors():
    js = _read("static/app.js")
    py = _read("app.py")
    assert "head.length <= 80" in js
    assert "head.length <= 40" not in js
    assert "len(head) <= 80" in py
    assert "len(head) <= 40" not in py


def test_js_never_uses_full_text_as_title():
    js = _read("static/app.js")
    assert 'return { title: text, body: "" }' not in js
    # Tag-label fallback mirrors app.py's tag_labels.
    for label in ('"New feature"', '"What\'s new"', '"Fix"', '"Update"'):
        assert label in js


def test_changelog_sort_uses_displayed_noon_timestamp():
    js = _read("static/app.js")
    assert 'Date.parse(entry.date + "T12:00:00")' in js
    assert "ts: Date.parse(entry.date) || 0" not in js


def test_real_playoff_entry_head_is_68_chars():
    from dashboard_services.changelog import CHANGELOG

    entry = next(e for e in CHANGELOG if e["date"] == "2026-12-15")
    head = entry["text"].split(":", 1)[0].strip()
    assert head == PLAYOFF_HEAD
    assert len(head) == 68


# ── JS headline + dedupe logic (node) ───────────────────────────────────────

@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not available")
def test_js_headline_and_dedupe_logic():
    source = _read("static/app.js")
    const_start = source.index("const _ENTRY_TAG_LABELS")
    const_src = source[const_start:source.index(";", const_start) + 1]
    fns = "\n".join([
        const_src,
        _function_source(source, "_entryHeadline"),
        _function_source(source, "_niNorm"),
        _function_source(source, "_changelogInboxDup"),
    ])
    harness = """
function ok(v, m) { if (!v) throw new Error(m); }
%s

var PLAYOFF = %r;
var NAV = %r;
var COLONLESS = %r;

// Headline rule: the 68-char playoff head is a real headline now.
var hb = _entryHeadline({ tag: "update", text: PLAYOFF });
ok(hb.title === "Once your league's playoffs start, the site switches to playoff mode",
   "68-char head must be the title, got: " + hb.title);
ok(hb.body.indexOf("Headline odds become Title Odds") === 0,
   "body must be the rest, capitalized");

// Short heads keep working.
hb = _entryHeadline({ tag: "update", text: NAV });
ok(hb.title === "Navigation is reorganized", "short head regressed: " + hb.title);

// Colon-less entries: tag label as title, full text as body.
hb = _entryHeadline({ tag: "feature", text: COLONLESS });
ok(hb.title === "New feature", "colon-less feature title must be the tag label");
ok(hb.body === COLONLESS, "colon-less body must be the full text");
hb = _entryHeadline({ tag: "update", text: "A plain sentence with no colon at all." });
ok(hb.title === "Update" && hb.body === "A plain sentence with no colon at all.",
   "colon-less update fallback failed");

// A head that is itself a sentence (contains .) is not a headline.
hb = _entryHeadline({ tag: "fix", text: "Fixed it. Really: the rest follows here." });
ok(hb.title === "Fix", "sentence head must fall back to the tag label");

// A head over 80 chars is not a headline either.
var longHead = new Array(82).join("x");
hb = _entryHeadline({ tag: "update", text: longHead + ": body text" });
ok(hb.title === "Update", "81-char head must fall back to the tag label");

// Dedupe: the production inbox item for the playoff entry was recorded
// by the OLD push rule -- title "Update", body truncated to 120 chars.
var prodInbox = [{ type: "changelog", title: "Update",
                   body: PLAYOFF.slice(0, 117) + "\\u2026" }];
var playoffEntry = { tag: "update", text: PLAYOFF };
ok(_changelogInboxDup(playoffEntry, _entryHeadline(playoffEntry), prodInbox) === true,
   "prod 'Update' inbox item must dedupe the folded-in playoff entry");

// Dedupe: a headline-titled inbox item with a truncated body matches too.
var navEntry = { tag: "update", text: NAV };
var navInbox = [{ type: "changelog", title: "Navigation is reorganized",
                  body: "Stats is now Research, home to NFL Team Rankings, Advanced M\\u2026" }];
ok(_changelogInboxDup(navEntry, _entryHeadline(navEntry), navInbox) === true,
   "headline inbox item must dedupe the folded-in nav entry");

// Dedupe: an unrelated changelog inbox item must NOT swallow an entry.
var otherInbox = [{ type: "changelog", title: "Update",
                    body: "Something completely different shipped today for everyone." }];
ok(_changelogInboxDup(playoffEntry, _entryHeadline(playoffEntry), otherInbox) === false,
   "unrelated inbox item must not dedupe");

// Dedupe: non-changelog inbox items never count, even with the same body.
var wrongType = [{ type: "recap_ready", title: "Update", body: PLAYOFF.slice(0, 117) + "\\u2026" }];
ok(_changelogInboxDup(playoffEntry, _entryHeadline(playoffEntry), wrongType) === false,
   "non-changelog inbox item must not dedupe");

// Dedupe: two DISTINCT colon-less entries share the tag-label title
// ("New feature"); the recorded item for one must not swallow the other.
var otherColonless = { tag: "feature", text: "Teams pages now carry a value label for every team, built from what the roster's dynasty value actually sits in, with a trait when one is earned." };
var colonlessInbox = [{ type: "changelog", title: "New feature", body: COLONLESS.slice(0, 117) + "\\u2026" }];
ok(_changelogInboxDup(otherColonless, _entryHeadline(otherColonless), colonlessInbox) === false,
   "distinct colon-less entry sharing the tag-label title must not dedupe");
// ...while the recorded colon-less entry itself still dedupes.
var colonlessEntry = { tag: "feature", text: COLONLESS };
ok(_changelogInboxDup(colonlessEntry, _entryHeadline(colonlessEntry), colonlessInbox) === true,
   "recorded colon-less entry must dedupe against its own inbox item");

// Dedupe: empty inbox never dedupes.
ok(_changelogInboxDup(playoffEntry, _entryHeadline(playoffEntry), []) === false,
   "empty inbox must not dedupe");
""" % (fns, PLAYOFF_TEXT, NAV_TEXT, COLONLESS_TEXT)
    res = subprocess.run(["node", "-e", harness], capture_output=True, text=True, timeout=20)
    assert res.returncode == 0, res.stderr or res.stdout


# ── app.py push-title mirror (behavioral, faked store/broadcast) ────────────

class _FakeResult:
    def __init__(self, row, rowcount=0):
        self._row = row
        self.rowcount = rowcount

    def fetchone(self):
        return self._row


_KEY_EQ_RE = re.compile(r"key\s*=\s*'([^']+)'")
_VALUES_KEY_RE = re.compile(r"VALUES\s*\(\s*'([^']+)'")


class _FakeConn:
    """Just the app_state slice of the DB the notifier touches."""

    def __init__(self, store):
        self.store = store

    def execute(self, sql, params=None):
        params = params or ()
        if "SELECT value FROM app_state" in sql:
            m = _KEY_EQ_RE.search(sql)
            key = m.group(1) if m else "changelog_last_pushed"
            value = self.store.get(key)
            return _FakeResult({"value": value} if value is not None else None)
        if "INSERT INTO app_state" in sql:
            m = _VALUES_KEY_RE.search(sql)
            key = m.group(1) if m else "changelog_last_pushed"
            if "DO NOTHING" in sql and key in self.store:
                return _FakeResult(None, rowcount=0)
            self.store[key] = params[0]
            return _FakeResult(None, rowcount=1)
        if "DELETE FROM app_state" in sql:
            m = _KEY_EQ_RE.search(sql)
            key = m.group(1) if m else None
            if key is not None and params and self.store.get(key) == params[0]:
                del self.store[key]
                return _FakeResult(None, rowcount=1)
            return _FakeResult(None, rowcount=0)
        return _FakeResult(None)

    def commit(self):
        pass


class _ConnCtx:
    def __init__(self, conn):
        self._conn = conn

    def __enter__(self):
        return self._conn

    def __exit__(self, *exc):
        return False


@pytest.fixture()
def notify(monkeypatch):
    import dashboard_services.changelog as changelog_mod
    import dashboard_services.db as db_mod
    import routes.push_bp as push_bp

    store: dict = {}
    conn = _FakeConn(store)
    monkeypatch.setattr(db_mod, "get_conn", lambda: _ConnCtx(conn))

    calls: list = []

    def fake_broadcast(**kwargs):
        calls.append(kwargs)
        return ({"ok": True, "sent": 3, "failed": 0}, 200)

    monkeypatch.setattr(push_bp, "_push_broadcast", fake_broadcast)
    monkeypatch.setattr(changelog_mod, "CHANGELOG", [
        {"date": "2026-12-15", "tag": "update", "text": PLAYOFF_TEXT, "link": "/"},
    ])

    import app

    calls.clear()
    store.clear()
    return {"app": app, "calls": calls, "changelog_mod": changelog_mod,
            "monkeypatch": monkeypatch}


def test_push_title_uses_68_char_headline(notify):
    notify["app"]._notify_changelog_on_startup()
    assert len(notify["calls"]) == 1
    call = notify["calls"][0]
    assert call["title"] == PLAYOFF_HEAD
    # Body is the rest of the entry, capitalized, push-truncated.
    assert call["body"].startswith("Headline odds become Title Odds")


def test_push_title_colonless_falls_back_to_tag_label(notify):
    notify["monkeypatch"].setattr(notify["changelog_mod"], "CHANGELOG", [
        {"date": "2026-12-14", "tag": "feature", "text": COLONLESS_TEXT, "link": "/"},
    ])
    notify["app"]._notify_changelog_on_startup()
    assert len(notify["calls"]) == 1
    call = notify["calls"][0]
    assert call["title"] == "New feature"
    assert call["body"].startswith("Autopilot now has its own tab")
