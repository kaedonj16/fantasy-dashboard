"""Guide poll voting: registry, storage, and the voting UI injection.

The Dynasty Outlook guides and the Carnell Tate trade-poll guide carry
reader polls (the same polls the X threads ran). This module is the
single source of truth for what polls exist: the endpoints in
routes/public_bp.py validate every poll id and option key against
GUIDE_POLLS, and the client never supplies labels, only an option key.

Voting rules (Kaedon, 2026-12-10):
  * One vote per browser. The first vote sets a long-lived httpOnly
    cookie holding a random voter token; the server dedupes on
    (poll_id, voter_token), so a repeat vote returns the current
    results without double counting. No login, no vote changing.
  * Results are PERCENTAGES ONLY. Raw vote counts never leave the
    server: they are not in the API response and never in the HTML.
  * The static article HTML never hardcodes percentages; results are
    fetched from the endpoint at runtime, and the no-JS presentation
    stays the article's original static poll strip / versus blocks.

Storage mirrors migration 087_guide_poll_votes.sql; the runtime also
creates the table idempotently on first use (the same interchangeable
pattern as the accounts default-league columns), so the feature works
whether or not the migration has been applied yet.
"""
from __future__ import annotations

import logging
import re
import secrets

logger = logging.getLogger(__name__)

VOTER_COOKIE = "br_guide_poll_voter"
VOTER_COOKIE_MAX_AGE = 400 * 24 * 60 * 60  # ~13 months, like analytics cookies

POLL_QUESTION = "Who you taking?"


def _key(label: str) -> str:
    """Stable option key derived from the option's own label."""
    slug = re.sub(r"[^a-z0-9]+", "-", label.lower().replace("'", ""))
    return slug.strip("-")


def _poll(poll_id: str, question: str, labels: list[str]) -> dict:
    return {
        "id": poll_id,
        "question": question,
        "options": [{"key": _key(label), "label": label} for label in labels],
    }


def _outlook(slug: str, labels: list[str]) -> dict:
    return _poll(slug, POLL_QUESTION, labels)


# Poll ids are slug-derived and stable: an Outlook guide's poll id is
# its guide slug; the Tate guide's eight polls are <slug>-1 .. <slug>-8,
# in the order the versus blocks appear in the article. Option labels
# are the article's own text (the do-poll names line for Outlook, the
# condensed package heads the .poll-vs blocks print for Tate).
GUIDE_POLLS: dict[str, list[dict]] = {
    "dynasty-outlook-washington-burden-golden": [
        _outlook("dynasty-outlook-washington-burden-golden",
                 ["Parker Washington", "Luther Burden III", "Matthew Golden"]),
    ],
    "dynasty-outlook-olave-flowers-mcmillan": [
        _outlook("dynasty-outlook-olave-flowers-mcmillan",
                 ["Chris Olave", "Zay Flowers", "Tetairoa McMillan"]),
    ],
    "dynasty-outlook-chase-st-brown-lamb": [
        _outlook("dynasty-outlook-chase-st-brown-lamb",
                 ["Ja'Marr Chase", "Amon-Ra St. Brown", "CeeDee Lamb"]),
    ],
    "dynasty-outlook-burden-tate-golden": [
        _outlook("dynasty-outlook-burden-tate-golden",
                 ["Luther Burden III", "Carnell Tate", "Matthew Golden"]),
    ],
    "carnell-tate-trade-polls": [
        _poll("carnell-tate-trade-polls-1", POLL_QUESTION,
              ["Carnell Tate", "Garrett Wilson + a 2028 first-round pick"]),
        _poll("carnell-tate-trade-polls-2", POLL_QUESTION,
              ["Carnell Tate", "Matthew Golden"]),
        _poll("carnell-tate-trade-polls-3", POLL_QUESTION,
              ["Carnell Tate + a 2027 third", "Emeka Egbuka + a 2027 first"]),
        _poll("carnell-tate-trade-polls-4", POLL_QUESTION,
              ["Carnell Tate + Chuba Hubbard", "Justin Jefferson + Isaiah Likely"]),
        _poll("carnell-tate-trade-polls-5", POLL_QUESTION,
              ["Carnell Tate + DeVonta Smith", "Puka Nacua"]),
        _poll("carnell-tate-trade-polls-6", POLL_QUESTION,
              ["Carnell Tate + a 2028 second", "2028 and 2029 first-round picks"]),
        _poll("carnell-tate-trade-polls-7", POLL_QUESTION,
              ["Carnell Tate", "Jeremiyah Love"]),
        _poll("carnell-tate-trade-polls-8", POLL_QUESTION,
              ["Carnell Tate + a 2028 third", "Luther Burden III"]),
    ],
}

POLLS_BY_ID: dict[str, dict] = {
    poll["id"]: poll for polls in GUIDE_POLLS.values() for poll in polls
}


def get_poll(poll_id: str) -> dict | None:
    return POLLS_BY_ID.get(poll_id or "")


def option_keys(poll: dict) -> list[str]:
    return [opt["key"] for opt in poll["options"]]


# ── Storage ──────────────────────────────────────────────────────────────────

_TABLE_READY = False

_CREATE_SQL = """
CREATE TABLE IF NOT EXISTS guide_poll_votes (
    poll_id     TEXT NOT NULL,
    option_key  TEXT NOT NULL,
    voter_token TEXT NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (poll_id, voter_token)
)
"""


def _init_table() -> bool:
    global _TABLE_READY
    if _TABLE_READY:
        return True
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            conn.execute(_CREATE_SQL)
            conn.commit()
        _TABLE_READY = True
    except Exception as exc:  # DB down: endpoints degrade, pages never break
        logger.warning("[guide-polls] table init failed: %s", exc)
    return _TABLE_READY


def new_voter_token() -> str:
    return secrets.token_urlsafe(32)


def cast_vote(poll_id: str, option_key: str, voter_token: str) -> None:
    """Record one vote; a repeat vote by the same token is a no-op
    (PRIMARY KEY + ON CONFLICT DO NOTHING), never a vote change."""
    if not _init_table():
        raise RuntimeError("guide poll storage unavailable")
    from dashboard_services.db import get_conn
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO guide_poll_votes (poll_id, option_key, voter_token) "
            "VALUES (%s, %s, %s) ON CONFLICT DO NOTHING",
            (poll_id, option_key, voter_token),
        )
        conn.commit()


def voter_pick(poll_id: str, voter_token: str | None) -> str | None:
    if not voter_token or not _init_table():
        return None
    from dashboard_services.db import get_conn
    with get_conn() as conn:
        row = conn.execute(
            "SELECT option_key FROM guide_poll_votes "
            "WHERE poll_id = %s AND voter_token = %s",
            (poll_id, voter_token),
        ).fetchone()
    if not row:
        return None
    return row["option_key"] if isinstance(row, dict) else row[0]


def poll_counts(poll_id: str) -> dict[str, int]:
    if not _init_table():
        return {}
    from dashboard_services.db import get_conn
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT option_key, COUNT(*) AS n FROM guide_poll_votes "
            "WHERE poll_id = %s GROUP BY option_key",
            (poll_id,),
        ).fetchall()
    counts = {}
    for row in rows:
        if isinstance(row, dict):
            counts[row["option_key"]] = int(row["n"])
        else:
            counts[row[0]] = int(row[1])
    return counts


def percentages(counts: dict[str, int], keys: list[str]) -> dict[str, int]:
    """Integer percentages per option key, adjusted by largest remainder
    so they always sum to exactly 100 when any vote exists. Counts are
    used only inside this function; callers expose percentages alone."""
    total = sum(counts.get(k, 0) for k in keys)
    if total <= 0:
        return {k: 0 for k in keys}
    exact = {k: counts.get(k, 0) * 100.0 / total for k in keys}
    pct = {k: int(exact[k]) for k in keys}
    short = 100 - sum(pct.values())
    by_remainder = sorted(keys, key=lambda k: exact[k] - pct[k], reverse=True)
    for k in by_remainder[:short]:
        pct[k] += 1
    return pct


def results_payload(poll: dict, voter_token: str | None) -> dict:
    """The only results shape the API returns: percentages, the caller's
    own pick, and whether they have voted. No counts, ever."""
    keys = option_keys(poll)
    pick = voter_pick(poll["id"], voter_token)
    return {
        "poll_id": poll["id"],
        "question": poll["question"],
        "options": [
            {"key": opt["key"], "label": opt["label"]} for opt in poll["options"]
        ],
        "voted": pick is not None,
        "your_pick": pick,
        "percentages": percentages(poll_counts(poll["id"]), keys),
    }


# ── Voting UI injection ──────────────────────────────────────────────────────
# Progressive enhancement: the article body keeps its static poll strip
# (Outlook) / versus blocks (Tate) untouched as the no-JS presentation.
# guide_page() injects one hidden UI container per poll next to its
# static block; the inline script in public_bp unhides it, hides the
# static fallback, and drives it from the results endpoint.

def _poll_ui_html(poll: dict, variant: str) -> str:
    from html import escape as _escape
    buttons = "".join(
        f'<button type="button" class="gp-opt" data-option="{_escape(opt["key"])}">'
        f'{_escape(opt["label"])}</button>'
        for opt in poll["options"]
    )
    return (
        f'<div class="guide-poll-ui gp-{variant}" data-guide-poll="{poll["id"]}" hidden>'
        f'<div class="gp-q">{_escape(poll["question"])}</div>'
        f'<div class="gp-opts" role="group" aria-label="{_escape(poll["question"])}">'
        f"{buttons}</div>"
        '<div class="gp-results" role="status" aria-live="polite" hidden></div>'
        "</div>"
    )


_DO_POLL_RE = re.compile(
    r'(<div class="do-poll">'
    r'(?:\s*<div class="do-poll-(?:q|names|note)">.*?</div>){3}\s*)'
    r"(</div>)",
    re.DOTALL,
)
_POLL_VS_RE = re.compile(
    r'(<div class="poll-vs-sides">.*?</div></div>)',
    re.DOTALL,
)


def inject_poll_ui(slug: str, body_html: str) -> str:
    """Insert the hidden voting UI for each of the guide's polls, in
    article order. Guides without polls are returned unchanged."""
    polls = GUIDE_POLLS.get(slug)
    if not polls:
        return body_html
    if len(polls) == 1:
        ui = _poll_ui_html(polls[0], "strip")
        return _DO_POLL_RE.sub(lambda m: m.group(1) + ui + m.group(2),
                               body_html, count=1)
    queue = list(polls)

    def _next_ui(_m: re.Match) -> str:
        if not queue:
            return _m.group(0)
        poll = queue.pop(0)
        return _m.group(1) + _poll_ui_html(poll, "vs")

    return _POLL_VS_RE.sub(_next_ui, body_html)
