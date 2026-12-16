"""Server-side ScoreZone play store.

One elected poller (see ``start_scorezone_store_thread``) fetches play-by-play
upstream every ~15s while NFL games are live and upserts into ``redzone_plays``.
Page loads (``_scorezone_collect``) and the TD notifier read from this table, so
upstream ESPN is hit once per interval total -- never once per viewer
per worker.

Plays are stored exactly as ``fetch_alt_pbp_plays`` returns them (pid-resolved
via the global player index, which is league-agnostic), so readers get the same
shape the client already consumes.
"""
from __future__ import annotations

import json
import logging
import time

logger = logging.getLogger(__name__)

_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS redzone_plays (
    season      INTEGER NOT NULL,
    game_id     TEXT NOT NULL,
    play_id     TEXT NOT NULL,
    pid         TEXT NOT NULL DEFAULT '',
    seq         INTEGER NOT NULL DEFAULT 0,
    is_td       BOOLEAN NOT NULL DEFAULT FALSE,
    week        INTEGER,
    payload     JSONB NOT NULL,
    observed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (season, game_id, play_id, pid)
)
"""

# The pre-pid schema keyed rows by (season, game_id, play_id) only, but the
# extractors emit ONE ROW PER INVOLVED PLAYER under the same play_id (a TD
# pass yields a QB row and a receiver row; an interception yields a QB row
# and a defender row). That key silently kept only one player's row per
# play, so readers asking for the other player's plays (e.g. the QB's
# touchdown or interception) missed them. The pid column (sourced from
# payload->>'pid') makes each player's row independently addressable.
_OLD_PK_COLS = "season,game_id,play_id"

_PK_COLS_SQL = """
SELECT string_agg(a.attname, ',' ORDER BY array_position(c.conkey, a.attnum)) AS pk_cols
FROM pg_constraint c
JOIN pg_class t ON t.oid = c.conrelid
JOIN pg_namespace n ON n.oid = t.relnamespace
JOIN pg_attribute a ON a.attrelid = t.oid AND a.attnum = ANY (c.conkey)
WHERE t.relname = 'redzone_plays' AND n.nspname = 'public' AND c.contype = 'p'
GROUP BY c.oid
"""

_MIG_TABLE_DDL = """
CREATE TABLE redzone_plays_pidmig (
    season      INTEGER NOT NULL,
    game_id     TEXT NOT NULL,
    play_id     TEXT NOT NULL,
    pid         TEXT NOT NULL DEFAULT '',
    seq         INTEGER NOT NULL DEFAULT 0,
    is_td       BOOLEAN NOT NULL DEFAULT FALSE,
    week        INTEGER,
    payload     JSONB NOT NULL,
    observed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (season, game_id, play_id, pid)
)
"""


def _migrate_plays_pid_key(conn) -> None:
    """Rebuild redzone_plays onto the per-player key if it has the old one.

    Idempotent: a no-op unless the live primary key is exactly the pre-pid
    key. Rows are preserved; each surviving row's pid comes from its payload
    (the old key kept one row per play, so extracted pids cannot collide).
    Fail-soft: a failed migration logs and leaves the old table in place --
    migration 043 applies the same rebuild at deploy.
    """
    try:
        row = conn.execute(_PK_COLS_SQL).fetchone()
    except Exception:
        return
    if not row:
        return  # No table (or no PK) yet; _TABLE_DDL creates the new schema.
    pk_cols = row.get("pk_cols") if isinstance(row, dict) else row[0]
    if pk_cols != _OLD_PK_COLS:
        return
    try:
        # A table created by migration 041 has no week column: 042 adds it,
        # but migrations run in post-deploy AFTER the web process starts
        # serving, so this in-code safety net can fire first (prod
        # 2026-09-30: the INSERT below failed with UndefinedColumn -- the
        # DETAIL noted week exists only on redzone_plays_pidmig). Add the
        # column here so the rebuild never assumes a later migration has
        # already run.
        conn.execute(
            "ALTER TABLE redzone_plays ADD COLUMN IF NOT EXISTS week INTEGER"
        )
        conn.execute(_MIG_TABLE_DDL)
        conn.execute(
            """INSERT INTO redzone_plays_pidmig
                   (season, game_id, play_id, pid, seq, is_td, week, payload, observed_at)
               SELECT season, game_id, play_id, COALESCE(payload->>'pid', ''),
                      seq, is_td, week, payload, observed_at
               FROM redzone_plays"""
        )
        conn.execute("DROP TABLE redzone_plays")
        conn.execute("ALTER TABLE redzone_plays_pidmig RENAME TO redzone_plays")
        logger.info("[scorezone-store] migrated redzone_plays to per-player (pid) key")
    except Exception:
        logger.exception("[scorezone-store] redzone_plays pid-key migration failed")
        # The failed statement aborts the transaction, so without a
        # rollback every later statement in _ensure_table dies with
        # InFailedSqlTransaction and the store call that triggered this
        # ensure fails too -- on every retry, since _ENSURED_TABLES is
        # never marked. Roll back so the rest of the ensure (and the
        # caller's read/write) can still proceed on the old schema.
        try:
            conn.rollback()
        except Exception:
            pass
_INDEX_DDL = [
    "CREATE INDEX IF NOT EXISTS idx_redzone_plays_game_seq "
    "ON redzone_plays (season, game_id, seq)",
    "CREATE INDEX IF NOT EXISTS idx_redzone_plays_td_seen "
    "ON redzone_plays (season, observed_at) WHERE is_td",
    "CREATE INDEX IF NOT EXISTS idx_redzone_plays_observed "
    "ON redzone_plays (observed_at)",
    "CREATE INDEX IF NOT EXISTS idx_redzone_plays_week "
    "ON redzone_plays (season, week)",
]

# Advisory-lock key electing the single store poller across gunicorn workers.
# Fixed bigint; pg_try_advisory_lock is per-connection, so the leader holds a
# dedicated connection for the life of the thread. If the leader dies the
# connection drops, the lock releases, and another worker takes over.
_LEADER_LOCK_KEY = 934172001

_WATERMARK_KEY = "redzone_td_poll_watermark"
_BIG_PLAY_WATERMARK_KEY = "redzone_big_play_poll_watermark"


# Process-level guard: the migration creates the table at deploy; the in-code
# DDL is a safety net for environments where it hasn't run yet. Run it once
# per database per process instead of on every store call.
_ENSURED_TABLES: set = set()


def _ensure_table(conn) -> None:
    try:
        dbname = getattr(getattr(conn, "info", None), "dbname", None)
    except Exception:
        dbname = None
    key = dbname or "default"
    if key in _ENSURED_TABLES:
        return
    _migrate_plays_pid_key(conn)
    conn.execute(_TABLE_DDL)
    # CREATE TABLE IF NOT EXISTS is a no-op on a pre-existing table, so a
    # 041-shape table keeps missing every column added later (week in 042,
    # pid in 043) until its file migration runs -- and post-deploy runs
    # after serving starts. Heal in place so the index DDL below and the
    # upserts can rely on both columns existing.
    conn.execute(
        "ALTER TABLE redzone_plays ADD COLUMN IF NOT EXISTS week INTEGER"
    )
    conn.execute(
        "ALTER TABLE redzone_plays ADD COLUMN IF NOT EXISTS pid "
        "TEXT NOT NULL DEFAULT ''"
    )
    for ddl in _INDEX_DDL:
        conn.execute(ddl)
    _ENSURED_TABLES.add(key)


def upsert_plays(season: int, game_id: str, plays: list[dict], week: int | None = None) -> int:
    """Upsert one game's plays. Idempotent; revisions overwrite. Returns rows written."""
    from dashboard_services.db import get_conn

    wk = int(week) if week is not None else None
    rows = [
        (
            int(season),
            str(game_id),
            str(p.get("play_id") or p.get("seq") or ""),
            str(p.get("pid") or ""),
            int(p.get("seq") or 0),
            bool(p.get("is_td")),
            wk,
            json.dumps(p),
        )
        for p in (plays or [])
        if isinstance(p, dict) and (p.get("play_id") or p.get("seq") is not None)
    ]
    if not rows:
        return 0
    try:
        with get_conn() as conn:
            _ensure_table(conn)
            # psycopg3 Connections have no executemany; it lives on Cursor.
            with conn.cursor() as cur:
                cur.executemany(
                    """INSERT INTO redzone_plays
                       (season, game_id, play_id, pid, seq, is_td, week, payload)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                   ON CONFLICT (season, game_id, play_id, pid) DO UPDATE SET
                       seq = EXCLUDED.seq,
                       is_td = EXCLUDED.is_td,
                       -- Never let a week-less re-upsert wipe a stamped week.
                       week = COALESCE(EXCLUDED.week, redzone_plays.week),
                       payload = EXCLUDED.payload,
                       -- Only re-stamp when the play actually changed (a
                       -- revision or a scoring flip). Unchanged re-upserts
                       -- must not look "new" to the TD watermark query.
                       observed_at = CASE
                           WHEN redzone_plays.payload IS DISTINCT FROM EXCLUDED.payload
                           THEN NOW() ELSE redzone_plays.observed_at END""",
                    rows,
                )
            conn.commit()
        return len(rows)
    except Exception as exc:
        logger.warning("[scorezone-store] upsert failed game=%s: %s", game_id, exc)
        return 0


def get_plays(season: int, game_ids: list[str]) -> dict[str, list[dict]]:
    """Return {game_id: [play dicts]} ordered by seq. Missing games -> absent keys."""
    from dashboard_services.db import get_conn

    gids = [str(g) for g in (game_ids or []) if g]
    if not gids:
        return {}
    try:
        with get_conn() as conn:
            _ensure_table(conn)
            rows = conn.execute(
                """SELECT game_id, payload FROM redzone_plays
                   WHERE season = %s AND game_id = ANY(%s)
                   ORDER BY game_id, seq""",
                (int(season), gids),
            ).fetchall()
    except Exception as exc:
        logger.warning("[scorezone-store] read failed: %s", exc)
        return {}
    out: dict[str, list[dict]] = {}
    for r in rows:
        gid = r["game_id"] if isinstance(r, dict) else r[0]
        payload = r["payload"] if isinstance(r, dict) else r[1]
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except Exception:
                continue
        if isinstance(payload, dict):
            out.setdefault(str(gid), []).append(payload)
    return out


def get_td_plays_since(season: int, since_ts: float) -> list[tuple[str, dict, float]]:
    """TD plays first observed after ``since_ts`` (epoch seconds).

    Returns [(game_id, play_dict, observed_at_epoch)]. Watermark callers on the
    max observed_at, never wall-clock now, so a play stored mid-check can't be
    skipped by the watermark advancing past it.
    """
    from dashboard_services.db import get_conn

    try:
        with get_conn() as conn:
            _ensure_table(conn)
            rows = conn.execute(
                """SELECT game_id, payload,
                          EXTRACT(EPOCH FROM observed_at) AS ts
                   FROM redzone_plays
                   WHERE season = %s AND is_td
                     AND observed_at > to_timestamp(%s)
                   ORDER BY observed_at""",
                (int(season), float(since_ts)),
            ).fetchall()
    except Exception as exc:
        logger.warning("[scorezone-store] td-since failed: %s", exc)
        return []
    out = []
    for r in rows:
        gid = r["game_id"] if isinstance(r, dict) else r[0]
        payload = r["payload"] if isinstance(r, dict) else r[1]
        ts = r["ts"] if isinstance(r, dict) else r[2]
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except Exception:
                continue
        if isinstance(payload, dict):
            try:
                ts = float(ts or 0)
            except Exception:
                ts = 0.0
            out.append((str(gid), payload, ts))
    return out


def get_big_play_candidates_since(season: int, since_ts: float) -> list[tuple[str, dict, float]]:
    """Non-TD plays first observed after ``since_ts`` (epoch seconds).

    Candidate rows for the big-play alert check: every non-TD play in the
    watermark window, unfiltered by yardage -- the notifier applies the
    30+ yard rule per row (and owns the threshold if it ever changes).
    TD plays are excluded here because the TD alert already covers them.
    Returns [(game_id, play_dict, observed_at_epoch)], same watermark
    contract as ``get_td_plays_since``.
    """
    from dashboard_services.db import get_conn

    try:
        with get_conn() as conn:
            _ensure_table(conn)
            rows = conn.execute(
                """SELECT game_id, payload,
                          EXTRACT(EPOCH FROM observed_at) AS ts
                   FROM redzone_plays
                   WHERE season = %s AND NOT is_td
                     AND observed_at > to_timestamp(%s)
                   ORDER BY observed_at""",
                (int(season), float(since_ts)),
            ).fetchall()
    except Exception as exc:
        logger.warning("[scorezone-store] big-play-since failed: %s", exc)
        return []
    out = []
    for r in rows:
        gid = r["game_id"] if isinstance(r, dict) else r[0]
        payload = r["payload"] if isinstance(r, dict) else r[1]
        ts = r["ts"] if isinstance(r, dict) else r[2]
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except Exception:
                continue
        if isinstance(payload, dict):
            try:
                ts = float(ts or 0)
            except Exception:
                ts = 0.0
            out.append((str(gid), payload, ts))
    return out


def get_plays_for_pids(season: int, pids: list[str], days: int = 5, week: int | None = None) -> list[dict]:
    """Plays involving any of ``pids``.

    When ``week`` is given, only plays stamped for that NFL week are
    returned (rows collected before week-stamping, i.e. week IS NULL, are
    excluded) and the week stamp is the ONLY time filter: a week-scoped read
    must stay correct for the whole week and beyond, but the old 5-day
    observed_at window dropped Sunday plays by Friday -- exactly the
    late-week reads the Weekly Hub makes. Without ``week``, the legacy
    ``days`` recency window bounds the scan as before.

    Returns play payload dicts (with game_id attached) ordered by observed_at
    descending. Used by ScoreZone Moments to surface a matchup's big plays.
    """
    from dashboard_services.db import get_conn

    pid_list = [str(p) for p in (pids or []) if p]
    if not pid_list:
        return []
    if week is not None:
        sql = """SELECT game_id, payload,
                        EXTRACT(EPOCH FROM observed_at) AS ts
                 FROM redzone_plays
                 WHERE season = %s
                   AND payload->>'pid' = ANY(%s)
                   AND week = %s
                 ORDER BY observed_at DESC"""
        params = (int(season), pid_list, int(week))
    else:
        sql = """SELECT game_id, payload,
                        EXTRACT(EPOCH FROM observed_at) AS ts
                 FROM redzone_plays
                 WHERE season = %s
                   AND observed_at >= NOW() - (%s || ' days')::INTERVAL
                   AND payload->>'pid' = ANY(%s)
                 ORDER BY observed_at DESC"""
        params = (int(season), str(int(days)), pid_list)
    try:
        with get_conn() as conn:
            _ensure_table(conn)
            rows = conn.execute(sql, params).fetchall()
    except Exception as exc:
        logger.warning("[scorezone-store] plays-for-pids failed: %s", exc)
        return []
    out = []
    for r in rows:
        gid = r["game_id"] if isinstance(r, dict) else r[0]
        payload = r["payload"] if isinstance(r, dict) else r[1]
        ts = r["ts"] if isinstance(r, dict) else r[2]
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except Exception:
                continue
        if isinstance(payload, dict):
            try:
                ts = float(ts or 0)
            except Exception:
                ts = 0.0
            payload = dict(payload)
            payload["_observed_ts"] = ts
            out.append(payload)
    return out


def get_watermark() -> float:
    from dashboard_services.db import get_conn

    try:
        with get_conn() as conn:
            row = conn.execute(
                "SELECT value FROM app_state WHERE key = %s", (_WATERMARK_KEY,)
            ).fetchone()
    except Exception:
        return 0.0
    try:
        return float((row["value"] if isinstance(row, dict) else row[0]) or 0)
    except Exception:
        return 0.0


def set_watermark(ts: float) -> None:
    from dashboard_services.db import get_conn

    try:
        with get_conn() as conn:
            conn.execute(
                """INSERT INTO app_state (key, value) VALUES (%s, %s)
                   ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value""",
                (_WATERMARK_KEY, str(float(ts))),
            )
            conn.commit()
    except Exception as exc:
        logger.warning("[scorezone-store] watermark write failed: %s", exc)


def get_big_play_watermark() -> float:
    """The big-play check's own watermark: it must advance independently of
    the TD watermark, or whichever check ran first would starve the other."""
    from dashboard_services.db import get_conn

    try:
        with get_conn() as conn:
            row = conn.execute(
                "SELECT value FROM app_state WHERE key = %s", (_BIG_PLAY_WATERMARK_KEY,)
            ).fetchone()
    except Exception:
        return 0.0
    try:
        return float((row["value"] if isinstance(row, dict) else row[0]) or 0)
    except Exception:
        return 0.0


def set_big_play_watermark(ts: float) -> None:
    from dashboard_services.db import get_conn

    try:
        with get_conn() as conn:
            conn.execute(
                """INSERT INTO app_state (key, value) VALUES (%s, %s)
                   ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value""",
                (_BIG_PLAY_WATERMARK_KEY, str(float(ts))),
            )
            conn.commit()
    except Exception as exc:
        logger.warning("[scorezone-store] big-play watermark write failed: %s", exc)


# ---------------------------------------------------------------------------
# Play clips (utils.scorezone_clips matcher writes, feed payloads read)
#
# One row per play: the official X clip matched to that exact play
# (a touchdown, a 40+ yard gain, or a turnover).
# Keyed by the same (season, game_id, play_id) identity redzone_plays uses,
# so serving joins on the ids the play payloads already carry. First match
# wins (the matcher gate is precision-first); re-runs are idempotent.
# ---------------------------------------------------------------------------

_CLIPS_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS redzone_play_clips (
    season     INTEGER NOT NULL,
    game_id    TEXT NOT NULL,
    play_id    TEXT NOT NULL,
    tweet_id   TEXT NOT NULL,
    tweet_url  TEXT NOT NULL,
    author     TEXT NOT NULL DEFAULT '',
    scorer     TEXT NOT NULL DEFAULT '',
    tweet_ts   TIMESTAMPTZ,
    video_url  TEXT NOT NULL DEFAULT '',
    poster_url TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (season, game_id, play_id)
)
"""

# Columns added after the table first shipped (native player media).
_CLIPS_COLUMN_DDL = [
    "ALTER TABLE redzone_play_clips "
    "ADD COLUMN IF NOT EXISTS video_url TEXT NOT NULL DEFAULT ''",
    "ALTER TABLE redzone_play_clips "
    "ADD COLUMN IF NOT EXISTS poster_url TEXT NOT NULL DEFAULT ''",
]

_ENSURED_CLIP_TABLES: set = set()


def _ensure_clips_table(conn) -> None:
    try:
        dbname = getattr(getattr(conn, "info", None), "dbname", None)
    except Exception:
        dbname = None
    key = dbname or "default"
    if key in _ENSURED_CLIP_TABLES:
        return
    conn.execute(_CLIPS_TABLE_DDL)
    for ddl in _CLIPS_COLUMN_DDL:
        conn.execute(ddl)
    _ENSURED_CLIP_TABLES.add(key)


def upsert_play_clip(season: int, game_id: str, play_id: str, clip: dict) -> bool:
    """Store one matched clip. Returns True when the row changed.

    First match wins for the tweet identity (ON CONFLICT DO NOTHING), so
    re-running the matcher over the same tweets can never churn the row.
    Two deliberate exceptions: a row stored before native-player media
    existed (or from a tweet whose media the fetch missed) gets its
    empty video/poster filled by a later match of the SAME play, so a
    backfill re-run upgrades old clips to the instant player; and a row
    whose stored video is a square/portrait social graphic is replaced
    outright when a later match brings the landscape broadcast clip.
    """
    from dashboard_services.db import get_conn

    tweet_id = str((clip or {}).get("tweet_id") or "")
    if not tweet_id or not game_id or not play_id:
        return False
    tweet_ts = (clip or {}).get("tweet_ts")
    video_url = str((clip or {}).get("video_url") or "")
    poster_url = str((clip or {}).get("poster_url") or "")
    try:
        with get_conn() as conn:
            _ensure_clips_table(conn)
            row = conn.execute(
                """INSERT INTO redzone_play_clips
                       (season, game_id, play_id, tweet_id, tweet_url,
                        author, scorer, tweet_ts, video_url, poster_url)
                   VALUES (%s, %s, %s, %s, %s, %s, %s,
                           CASE WHEN %s IS NULL THEN NULL
                                ELSE to_timestamp(%s) END, %s, %s)
                   ON CONFLICT (season, game_id, play_id) DO NOTHING
                   RETURNING play_id""",
                (
                    int(season), str(game_id), str(play_id), tweet_id,
                    str(clip.get("tweet_url")
                        or f"https://x.com/i/status/{tweet_id}"),
                    str(clip.get("author") or ""),
                    str(clip.get("scorer") or ""),
                    tweet_ts, tweet_ts, video_url, poster_url,
                ),
            ).fetchone()
            changed = bool(row)
            if not changed and video_url:
                row = conn.execute(
                    """UPDATE redzone_play_clips
                       SET video_url = %s, poster_url = %s
                       WHERE season = %s AND game_id = %s AND play_id = %s
                         AND video_url = ''
                       RETURNING play_id""",
                    (video_url, poster_url,
                     int(season), str(game_id), str(play_id)),
                ).fetchone()
                changed = bool(row)
            if not changed and video_url:
                from utils.scorezone_clips import video_url_qualifies

                if video_url_qualifies(video_url):
                    cur = conn.execute(
                        """SELECT video_url FROM redzone_play_clips
                           WHERE season = %s AND game_id = %s AND play_id = %s""",
                        (int(season), str(game_id), str(play_id)),
                    ).fetchone()
                    if isinstance(cur, dict):
                        cur_url = str(cur.get("video_url") or "")
                    elif cur:
                        cur_url = str(cur[0] or "")
                    else:
                        cur_url = ""
                    if cur_url and not video_url_qualifies(cur_url):
                        row = conn.execute(
                            """UPDATE redzone_play_clips /* replace-graphic */
                               SET video_url = %s, poster_url = %s,
                                   tweet_id = %s, tweet_url = %s,
                                   author = %s, scorer = %s,
                                   tweet_ts = CASE WHEN %s IS NULL THEN NULL
                                                   ELSE to_timestamp(%s) END
                               WHERE season = %s AND game_id = %s AND play_id = %s
                                 AND video_url <> ''
                               RETURNING play_id""",
                            (
                                video_url, poster_url, tweet_id,
                                str(clip.get("tweet_url")
                                    or f"https://x.com/i/status/{tweet_id}"),
                                str(clip.get("author") or ""),
                                str(clip.get("scorer") or ""),
                                tweet_ts, tweet_ts,
                                int(season), str(game_id), str(play_id),
                            ),
                        ).fetchone()
                        changed = bool(row)
            conn.commit()
        return changed
    except Exception as exc:
        logger.warning("[scorezone-store] clip upsert failed: %s", exc)
        return False


def delete_play_clips_by_tweet(season: int, tweet_ids: list[str]) -> int:
    """Delete stored clips by tweet id. Returns the rows deleted.

    Eviction path for a wrongly matched clip: the store's first-match-wins
    upsert otherwise keeps the bad row forever (its landscape video reads
    as complete, so neither the live pass nor a backfill ever re-wants the
    play). Deleting the row makes the play wantable again, so a backfill
    re-run can store the real clip instead.
    """
    from dashboard_services.db import get_conn

    ids = [str(t) for t in (tweet_ids or []) if str(t or "").strip()]
    if not ids:
        return 0
    try:
        with get_conn() as conn:
            _ensure_clips_table(conn)
            rows = conn.execute(
                """DELETE FROM redzone_play_clips
                   WHERE season = %s AND tweet_id = ANY(%s)
                   RETURNING play_id""",
                (int(season), ids),
            ).fetchall()
            conn.commit()
        return len(rows or [])
    except Exception as exc:
        logger.warning("[scorezone-store] clip delete failed: %s", exc)
        return 0


def get_play_clips(season: int, game_ids: list[str]) -> dict:
    """Return {(game_id, play_id): clip dict} for the given games."""
    from dashboard_services.db import get_conn

    gids = [str(g) for g in (game_ids or []) if g]
    if not gids:
        return {}
    try:
        with get_conn() as conn:
            _ensure_clips_table(conn)
            rows = conn.execute(
                """SELECT game_id, play_id, tweet_id, tweet_url, author,
                          scorer, EXTRACT(EPOCH FROM tweet_ts) AS ts,
                          video_url, poster_url
                   FROM redzone_play_clips
                   WHERE season = %s AND game_id = ANY(%s)""",
                (int(season), gids),
            ).fetchall()
    except Exception as exc:
        logger.warning("[scorezone-store] clip read failed: %s", exc)
        return {}
    out: dict = {}
    for r in rows:
        if isinstance(r, dict):
            gid, pid = r["game_id"], r["play_id"]
            clip = {
                "tweet_id": r["tweet_id"], "tweet_url": r["tweet_url"],
                "author": r["author"], "scorer": r["scorer"],
                "tweet_ts": r["ts"],
                "video_url": r.get("video_url") or "",
                "poster_url": r.get("poster_url") or "",
            }
        else:
            gid, pid = r[0], r[1]
            clip = {
                "tweet_id": r[2], "tweet_url": r[3], "author": r[4],
                "scorer": r[5], "tweet_ts": r[6],
                "video_url": (r[7] if len(r) > 7 else "") or "",
                "poster_url": (r[8] if len(r) > 8 else "") or "",
            }
        out[(str(gid), str(pid))] = clip
    return out


def attach_clips_to_plays(plays_by_game: dict, clips: dict) -> int:
    """Stamp clip fields onto play rows in a {game_id: [plays]} map.

    Pure: mutates the play dicts in place, returns how many rows gained a
    clip. Clips only exist for wanted plays (any stored play the matcher
    could claim: TDs, 40+ gains, turnovers, ordinary plays), so clip
    presence is the only gate: any row of a matched play is stamped.
    Rows without a stored clip are left exactly as they were, so the
    payload (and the client) cannot tell clips exist for unmatched
    plays.
    """
    n = 0
    for gid, plays in (plays_by_game or {}).items():
        for play in plays or []:
            if not isinstance(play, dict):
                continue
            clip = (clips or {}).get((str(gid), str(play.get("play_id") or "")))
            if clip:
                from utils.scorezone_clips import clip_stream_url

                play["clip_tweet_id"] = clip.get("tweet_id") or ""
                play["clip_url"] = clip.get("tweet_url") or ""
                if clip.get("video_url"):
                    play["clip_video_url"] = clip_stream_url(clip.get("video_url"))
                    play["clip_poster_url"] = clip.get("poster_url") or ""
                n += 1
    return n


def attach_clips_to_moments(moments: list, clips: dict) -> int:
    """Stamp clip fields onto highlight moments (routes payload shape).

    Pure. Moments come in exactly the kinds the clip matcher wants
    (td / big_gain / turnover), so all three can carry a clip.
    """
    n = 0
    for m in moments or []:
        if not isinstance(m, dict) or m.get("kind") not in (
            "td", "big_gain", "turnover",
        ):
            continue
        clip = (clips or {}).get(
            (str(m.get("game_id") or ""), str(m.get("play_id") or ""))
        )
        if clip:
            from utils.scorezone_clips import clip_stream_url

            m["clip_tweet_id"] = clip.get("tweet_id") or ""
            m["clip_url"] = clip.get("tweet_url") or ""
            if clip.get("video_url"):
                m["clip_video_url"] = clip_stream_url(clip.get("video_url"))
                m["clip_poster_url"] = clip.get("poster_url") or ""
            n += 1
    return n


def prune_plays(retention_days: int = 7) -> int:
    """Delete plays older than ``retention_days``. Returns rows deleted."""
    from dashboard_services.db import get_conn

    try:
        with get_conn() as conn:
            _ensure_table(conn)
            row = conn.execute(
                "DELETE FROM redzone_plays WHERE observed_at < NOW() - (%s || ' days')::interval RETURNING 1",
                (str(int(retention_days)),),
            ).fetchall()
            conn.commit()
            return len(row)
    except Exception as exc:
        logger.warning("[scorezone-store] prune failed: %s", exc)
        return 0


# Retention enforced by the poll cron (see scripts/scorezone_poll.py).
# 14 days, not the historical 7: the win-% graph rebuild reads the
# just-completed week's plays, and 14 days always covers the current and
# previous game weeks. The 2026-12-16 DB audit found the old 7-day prune
# (called only from the in-app leader loop) never fired in production --
# Weeks 3-14 were all still stored, ~580 MB -- because collection moved
# to the scorezone-store-poll cron while the prune stayed behind in a
# loop that no longer holds leadership.
PLAY_RETENTION_DAYS = 14
_PRUNE_STATE_KEY = "redzone_plays_prune_last_at"
_PRUNE_MIN_INTERVAL_S = 86400.0


def _get_prune_last_at() -> float:
    from dashboard_services.db import get_conn

    try:
        with get_conn() as conn:
            row = conn.execute(
                "SELECT value FROM app_state WHERE key = %s", (_PRUNE_STATE_KEY,)
            ).fetchone()
    except Exception:
        return 0.0
    if not row:
        return 0.0
    try:
        return float((row["value"] if isinstance(row, dict) else row[0]) or 0)
    except Exception:
        return 0.0


def _set_prune_last_at(ts: float) -> None:
    from dashboard_services.db import get_conn

    try:
        with get_conn() as conn:
            conn.execute(
                """INSERT INTO app_state (key, value) VALUES (%s, %s)
                   ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value""",
                (_PRUNE_STATE_KEY, str(float(ts))),
            )
            conn.commit()
    except Exception as exc:
        logger.warning("[scorezone-store] prune stamp write failed: %s", exc)


def maybe_prune_plays(
    retention_days: int = PLAY_RETENTION_DAYS,
    *,
    now: float | None = None,
    min_interval_s: float = _PRUNE_MIN_INTERVAL_S,
) -> int:
    """Prune at most once per ``min_interval_s`` across all processes.

    The poll cron fires every minute and each run is a fresh process, so
    the throttle lives in app_state, not in memory. The stamp is written
    BEFORE the delete runs: a crashed prune then waits out the interval
    instead of retrying (and re-scanning) every minute. Fail-soft like
    ``prune_plays`` -- returns rows deleted, 0 when throttled or failed.
    """
    now = time.time() if now is None else float(now)
    try:
        if now - _get_prune_last_at() < float(min_interval_s):
            return 0
    except Exception:
        return 0
    _set_prune_last_at(now)
    return prune_plays(retention_days)


def discover_live_games(current_week: int | None = None) -> list[dict]:
    """League-agnostic live/final game discovery via the ESPN scoreboard.

    Returns [{game_id ('YYYYMMDD_AWAY@HOME' form), live, final, week}].

    The scoreboard is fetched for the current NFL week AND the previous week
    explicitly (``?week=N``). Relying on the unparameterized scoreboard alone
    goes blind to last week's games the moment ESPN flips it forward, so
    collection gaps from the previous week could never be backfilled. Each
    game is tagged with the week it was discovered under, so the collector
    stamps the correct week even when backfilling an older game.
    """
    from utils.scorezone import (
        _ESPN_SCOREBOARD,
        _UA,
        extract_espn_scoreboard_lookup,
    )

    def _fetch(week: int | None) -> dict:
        params = {"xhr": "1"}
        if week:
            params["week"] = str(week)
        try:
            import requests

            resp = requests.get(
                _ESPN_SCOREBOARD,
                params=params,
                headers={"User-Agent": _UA, "Accept": "application/json"},
                timeout=10,
            )
            if resp.status_code != 200:
                return {}
            return extract_espn_scoreboard_lookup(resp.json())
        except Exception as exc:
            logger.debug("[scorezone-store] scoreboard discovery failed: %s", exc)
            return {}

    # (scoreboard week to fetch, NFL week to tag). The explicit week param
    # keeps working before and after ESPN flips its default scoreboard, and
    # the tag tells the collector which week a backfilled game belongs to.
    fetches: list[tuple[int | None, int | None]] = []
    wk = int(current_week) if current_week else 0
    if wk >= 1:
        fetches.append((wk, wk))
        if wk > 1:
            fetches.append((wk - 1, wk - 1))
    else:
        # Week unknown (e.g. state fetch failed): legacy single fetch.
        fetches.append((None, None))

    seen: dict[str, dict] = {}
    for sb_week, tag in fetches:
        for game in _fetch(sb_week).values():
            if not isinstance(game, dict):
                continue
            gid = str(game.get("gameID") or "")
            if not gid or gid in seen:
                continue
            code = str(game.get("gameStatusCode") or "")
            if code not in ("1", "2"):
                continue
            seen[gid] = {
                "game_id": gid,
                "live": code == "1",
                "final": code == "2",
                "week": tag,
            }
    return list(seen.values())


def _build_name_maps(nfl_players: dict, teams: set[str]):
    """pid-resolution maps for one game's teams (mirrors _scorezone_collect)."""
    from utils.scorezone import _normalize_name, _extract_first_initial_last
    from utils.nfl import canon_team

    wanted = {str(t).upper() for t in teams if t}
    name_to_pid: dict[str, str] = {}
    player_meta_by_pid: dict[str, dict] = {}
    for pid, p in (nfl_players or {}).items():
        if not isinstance(p, dict):
            continue
        team = canon_team(p.get("team")) or ""
        if str(team).upper() not in wanted:
            continue
        full_name = p.get("full_name") or ""
        pos = p.get("position", "")
        if not full_name:
            continue
        if pos != "DEF":
            player_meta_by_pid[str(pid)] = {
                "name": full_name,
                "team": team,
                "position": pos,
                **{
                    k: p.get(k)
                    for k in (
                        "player_id", "sleeper_id", "tank01_id", "espn_id",
                        "yahoo_id", "mfl_id", "fleaflicker_id", "gsis_id",
                        "sportradar_id",
                    )
                    if p.get(k) not in (None, "")
                },
            }
        normalized = _normalize_name(str(full_name).lower())
        name_to_pid[normalized] = str(pid)
        abbrev = _extract_first_initial_last(str(full_name).lower())
        if abbrev and abbrev != normalized:
            name_to_pid[abbrev] = str(pid)
        parts = str(full_name).split()
        if len(parts) >= 2:
            fi, last = parts[0][0], " ".join(parts[1:])
            for alias in (f"{fi}.{last}", f"{fi}. {last}", f"{fi} {last}"):
                name_to_pid[_normalize_name(alias)] = str(pid)
    return name_to_pid, player_meta_by_pid


def _build_def_pid_map(nfl_players: dict) -> dict[str, str]:
    """Team abbreviation -> fantasy DST pid from the global player index.

    Sleeper-style DEF entries carry position "DEF" and their pid IS the
    starter pid roster slots use, so DST rows emitted by the PBP extractors
    can be keyed exactly like any other starter's rows.
    """
    from utils.nfl import canon_team

    out: dict[str, str] = {}
    for pid, p in (nfl_players or {}).items():
        if not isinstance(p, dict):
            continue
        if str(p.get("position") or "") != "DEF":
            continue
        team = canon_team(p.get("team")) or ""
        if team:
            out[str(team).upper()] = str(pid)
    return out


def _in_nfl_game_window(now=None) -> bool:
    """True when NFL games should be live or just final (US/Eastern).

    Lets a poll distinguish a genuinely idle moment (a Tuesday) from broken
    discovery: zero games discovered inside a window means the scoreboard
    fetch/parse is down and the store -- moments, TD pushes, everything
    downstream -- silently goes stale.
    """
    from datetime import datetime, timezone
    from zoneinfo import ZoneInfo

    et = (now or datetime.now(timezone.utc)).astimezone(ZoneInfo("America/New_York"))
    weekday, hour = et.weekday(), et.hour  # Monday == 0
    if weekday == 6:  # Sunday: 1pm kickoffs through the Sunday night game
        return 13 <= hour <= 23
    if weekday == 3:  # Thursday night
        return 20 <= hour <= 23
    if weekday == 0:  # Monday night
        return 20 <= hour <= 23
    if weekday == 4:  # Friday: rare (international, Black Friday, Christmas)
        return 20 <= hour <= 23
    if weekday == 5 and et.month in (12, 1):  # late-season / playoff Saturdays
        return 13 <= hour <= 23
    return False


def poll_once() -> dict:
    """One store iteration: discover games, fetch PBP, upsert. Returns stats."""
    from dashboard_services.api import get_nfl_players, get_nfl_state
    from utils.scorezone import fetch_alt_pbp_plays, parse_game_id

    stats = {"games": 0, "plays": 0}
    try:
        state = get_nfl_state() or {}
        season = int(state.get("season") or 0)
        week = int(state.get("week") or 1)
    except Exception:
        return stats
    if not season:
        return stats

    games = discover_live_games(current_week=week)
    if not games:
        # Zero games is normal most of the week, but NOT while NFL games are
        # being played: then it means discovery is broken and every consumer
        # of the store quietly serves stale/empty data. Say so, loudly.
        if (
            str(state.get("season_type") or "").lower() in ("reg", "regular", "post")
            and _in_nfl_game_window()
        ):
            logger.warning(
                "[scorezone-store] WARNING: poll discovered 0 live/final games "
                "during an NFL game window (season=%s week=%s) -- scoreboard "
                "discovery may be broken; moments and TD pushes will go stale",
                season,
                week,
            )
        return stats

    # Finals already in the store keep polling for closing-drive catch-up
    # (fetch_alt_pbp_plays force-refreshes until ESPN reports complete).
    # Finals never seen are normally skipped -- nothing new to learn -- but a
    # recent final may have gone final while the poller was down (deploy,
    # outage). Self-heal: backfill unseen finals from the last 7 days so a
    # poller gap can't permanently lose a game's plays (and its TDs). The
    # window matches the play-prune horizon: anything older is pruned anyway.
    live = [g for g in games if g["live"]]
    finals = [g for g in games if g["final"]]
    if finals:
        known = set(get_plays(season, [g["game_id"] for g in finals]).keys())
        try:
            from datetime import datetime, timedelta, timezone
            _cutoff = (datetime.now(timezone.utc) - timedelta(days=7)).strftime("%Y%m%d")
        except Exception:
            _cutoff = ""
        def _is_recent_unseen(gid: str) -> bool:
            if not _cutoff:
                return False
            try:
                _date_part = parse_game_id(gid)[0]
            except Exception:
                return False
            return bool(_date_part) and _date_part >= _cutoff
        finals = [
            g for g in finals
            if g["game_id"] in known or _is_recent_unseen(g["game_id"])
        ]

    nfl_players = get_nfl_players() or {}
    for g in live + finals:
        gid = g["game_id"]
        try:
            _date_part, away, home = parse_game_id(gid)
        except Exception:
            continue
        if not away or not home:
            continue
        try:
            name_to_pid, meta = _build_name_maps(nfl_players, {away, home})
            plays = fetch_alt_pbp_plays(
                gid,
                season=season,
                week=week,
                name_to_pid=name_to_pid,
                team_to_def_pid=_build_def_pid_map(nfl_players),
                player_meta_by_pid=meta,
                live=g["live"],
                final=g["final"],
                providers=("espn", "sleeper"),
            ) or []
        except Exception as exc:
            logger.debug("[scorezone-store] pbp failed game=%s: %s", gid, exc)
            continue
        # Stamp the game's own week, not the current NFL week: a backfilled
        # previous-week final must not be stamped as this week, or the
        # week-scoped moments query would serve last week's plays again.
        n = upsert_plays(season, gid, plays, week=g.get("week") or week)
        stats["games"] += 1
        stats["plays"] += n
    # TD clip pass: match official X clips to the TD plays just stored.
    # Self-gated (bearer token env, per-process throttle, open windows only)
    # and fail-soft by contract: it can never break the play poll.
    try:
        from utils.scorezone_clips import maybe_run_clip_pass

        clip_stats = maybe_run_clip_pass(season, games, nfl_players)
        if clip_stats:
            stats["clips"] = clip_stats.get("matched", 0)
    except Exception as exc:
        logger.debug("[scorezone-store] clip pass failed: %s", exc)
    return stats


def _leader_loop(poll_interval: float = 15.0, idle_interval: float = 60.0) -> None:
    """Run forever on the advisory-lock leader; losers retry election.

    Uses a dedicated (non-pooled) connection: the lock is bound to the
    session, so holding it must not consume a pool slot forever.
    """
    import psycopg
    from psycopg.rows import dict_row

    from dashboard_services.db import get_database_url

    prune_at = 0.0
    while True:
        try:
            conn = psycopg.connect(get_database_url(), row_factory=dict_row)
        except Exception as exc:
            logger.warning("[scorezone-store] db connect failed, retrying: %s", exc)
            time.sleep(30)
            continue
        try:
            conn.autocommit = True
            row = conn.execute(
                "SELECT pg_try_advisory_lock(%s)", (_LEADER_LOCK_KEY,)
            ).fetchone()
            leader = bool(row["pg_try_advisory_lock"])
            if not leader:
                logger.info("[scorezone-store] lock held elsewhere; retrying election in 60s")
                conn.close()
                time.sleep(60)
                continue
            logger.info("[scorezone-store] elected leader; polling every %ss", poll_interval)
            try:
                while True:
                    try:
                        stats = poll_once()
                    except Exception as exc:
                        logger.warning("[scorezone-store] poll iteration failed: %s", exc)
                        stats = {"games": 0, "plays": 0}
                    if stats.get("games"):
                        # Near-instant TD alerts: check the plays just stored.
                        # The 1-min cron remains as backstop + digest flusher.
                        try:
                            from utils.push_notifications import _scorezone_td_check

                            _scorezone_td_check()
                        except Exception as exc:
                            logger.warning("[scorezone-store] td check failed: %s", exc)
                        try:
                            from utils.push_notifications import (
                                _scorezone_big_play_check,
                            )

                            _scorezone_big_play_check()
                        except Exception as exc:
                            logger.warning("[scorezone-store] big-play check failed: %s", exc)
                    now = time.time()
                    if now >= prune_at:
                        try:
                            prune_plays(PLAY_RETENTION_DAYS)
                        except Exception:
                            pass
                        prune_at = now + 86400
                    time.sleep(poll_interval if stats.get("games") else idle_interval)
            finally:
                try:
                    conn.execute("SELECT pg_advisory_unlock(%s)", (_LEADER_LOCK_KEY,))
                except Exception:
                    pass
                conn.close()
        except Exception as exc:
            logger.warning("[scorezone-store] leader loop error, retrying: %s", exc)
            try:
                conn.close()
            except Exception:
                pass
            time.sleep(30)


# ---------------------------------------------------------------------------
# Store freshness + bounded web-tier fallback (item: poller SPOF)
#
# Collection normally belongs to the scorezone-store-poll cron / the elected
# in-app leader. If that poller dies (cron failure, deploy orphan), every
# reader of the store silently serves stale plays. Readers can ask for a
# fallback collect: it only fires while games are actually live AND the
# store is stale beyond the threshold, it is throttled per process, and the
# collect itself runs under the SAME advisory leader lock the real poller
# holds, so a fallback can never run concurrently with (or stampede
# alongside) the cron. This does not fix the poller or Render OOM; it keeps
# one dead cron from freezing ScoreZone until someone notices.
# ---------------------------------------------------------------------------

STALE_THRESHOLD_S = 180.0
_FALLBACK_THROTTLE_S = 120.0
_fallback_attempts: dict = {}


def latest_observed_ts(season: int, week: int | None = None) -> float:
    """Newest observed_at (epoch) in the store for a season/week, 0 if none."""
    from dashboard_services.db import get_conn

    try:
        with get_conn() as conn:
            _ensure_table(conn)
            if week is not None:
                row = conn.execute(
                    "SELECT EXTRACT(EPOCH FROM MAX(observed_at)) AS ts "
                    "FROM redzone_plays WHERE season = %s AND week = %s",
                    (int(season), int(week)),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT EXTRACT(EPOCH FROM MAX(observed_at)) AS ts "
                    "FROM redzone_plays WHERE season = %s",
                    (int(season),),
                ).fetchone()
    except Exception as exc:
        logger.warning("[scorezone-store] freshness read failed: %s", exc)
        return 0.0
    if not row:
        return 0.0
    ts = row["ts"] if isinstance(row, dict) else row[0]
    try:
        return float(ts or 0)
    except (TypeError, ValueError):
        return 0.0


def store_is_stale(
    season: int,
    week: int | None = None,
    *,
    now: float | None = None,
    threshold: float = STALE_THRESHOLD_S,
) -> bool:
    """True when the newest stored play is older than ``threshold`` seconds."""
    latest = latest_observed_ts(season, week)
    if latest <= 0:
        return True
    return (time.time() if now is None else now) - latest > threshold


def _fallback_collect_once() -> None:
    """One collect under the poller leader lock; a no-op if a poller holds it."""
    import psycopg
    from psycopg.rows import dict_row

    from dashboard_services.db import get_database_url

    conn = None
    try:
        conn = psycopg.connect(get_database_url(), row_factory=dict_row)
        conn.autocommit = True
        row = conn.execute(
            "SELECT pg_try_advisory_lock(%s)", (_LEADER_LOCK_KEY,)
        ).fetchone()
        if not row or not row.get("pg_try_advisory_lock"):
            return  # The real poller is alive and holding the lock.
        try:
            stats = poll_once()
            logger.info("[scorezone-store] fallback collect ran: %s", stats)
        finally:
            try:
                conn.execute("SELECT pg_advisory_unlock(%s)", (_LEADER_LOCK_KEY,))
            except Exception:
                pass
    except Exception as exc:
        logger.warning("[scorezone-store] fallback collect failed: %s", exc)
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def maybe_fallback_collect(
    season: int,
    week: int | None = None,
    *,
    now: float | None = None,
) -> bool:
    """Trigger one bounded fallback collect if live games + a stale store.

    Returns True when a collect was triggered. Cheap on the hot path: the
    per-process throttle short-circuits repeat calls, and the live/stale
    checks only run once per throttle window per (season, week).
    """
    if not season:
        return False
    key = (int(season), int(week) if week is not None else None)
    ts_now = time.time() if now is None else now
    last = _fallback_attempts.get(key) or 0.0
    if ts_now - last < _FALLBACK_THROTTLE_S:
        return False
    try:
        if not store_is_stale(season, week, now=ts_now):
            return False
        games = discover_live_games(current_week=week)
        if not any(g.get("live") for g in games or []):
            return False
    except Exception as exc:
        logger.warning("[scorezone-store] fallback gate failed: %s", exc)
        return False
    _fallback_attempts[key] = ts_now
    import threading

    threading.Thread(
        target=_fallback_collect_once, name="scorezone-fallback-collect",
        daemon=True,
    ).start()
    return True


def start_scorezone_store_thread() -> None:
    """Start the daemon poller thread. Safe to call in every gunicorn worker;
    the advisory lock ensures only one actually polls."""
    import threading

    t = threading.Thread(
        target=_leader_loop, name="scorezone-store", daemon=True
    )
    t.start()
