"""Refresh current NFL team affiliations + injury statuses from Sleeper.

Used by the daily cron so trades / signings / cuts land in:
  1. cache/players_index.json (+ relevant index) on the cron disk
  2. player_current_team (shared Postgres — what the web service reads)
  3. player_values.team for players that already have a values row

Each index record also gets its live ``injury_status`` stamped from the
same Sleeper payload ("" when healthy): the start-score bundle build
runs later in the same daily run and reads the status from this index.

``publish_players_index_snapshot`` (run right after the refresh in the
daily cron) additionally rebuilds the FULL index -- existing curated
entries preserved, genuinely new Sleeper players appended -- and
publishes it to the ``players_index_snapshot`` DB table, which is what
the web service reads first (``dashboard_services.players_index_store``).
The refresh alone only patches files on the cron disk, which the web
service never sees; the Sept-2026 committed snapshot was the web's only
source until this publish existed, and its absence broke player names
site-wide on 2026-12-20.

Sleeper is the primary source: free, keyed by the same player_id the rest of
the app uses.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from data_building.external_data.player_current_team import (
    normalize_nfl_team,
    update_player_values_teams,
    upsert_current_teams,
)
from utils.paths import CACHE_DIR

logger = logging.getLogger(__name__)

SLEEPER_PLAYERS_URL = "https://api.sleeper.app/v1/players/nfl"


def path_players_index() -> str:
    return str(CACHE_DIR / "players_index.json")


def path_relevant_index() -> str:
    return str(CACHE_DIR / "players_index_relevant.json")


def _write_json(path: Union[str, Path], data: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    tmp.replace(p)


def fetch_sleeper_players() -> dict:
    # stdlib only — unit CI installs a slim dep set without requests.
    import json as _json
    import urllib.request

    req = urllib.request.Request(
        SLEEPER_PLAYERS_URL,
        headers={"User-Agent": "fantasy-dashboard-nfl-teams/1.0"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return _json.loads(resp.read().decode("utf-8"))

def _bye_by_team() -> Dict[str, int]:
    """team abbrev -> bye week from teams_index (best-effort)."""
    try:
        from utils.utils import load_teams_index
        teams = load_teams_index() or {}
    except Exception:
        return {}
    out: Dict[str, int] = {}
    for abv, meta in teams.items():
        if not isinstance(meta, dict):
            continue
        bye = meta.get("byeWeek")
        if bye is None:
            continue
        try:
            out[normalize_nfl_team(abv)] = int(bye)
        except (TypeError, ValueError):
            continue
    return out


def _apply_teams_to_index(
    index: Dict[str, Any],
    sleeper_players: dict,
    *,
    keep_missing_team: bool,
    bye_by_team: Dict[str, int],
) -> List[dict]:
    """Mutate index in place; return list of change dicts."""
    changed: List[dict] = []
    for sleeper_id, existing in index.items():
        if not isinstance(existing, dict):
            continue

        fresh = sleeper_players.get(str(sleeper_id))
        if not isinstance(fresh, dict):
            continue

        # Injury status rides the same Sleeper refresh. The slim index
        # historically carried identity only (name/team/pos), so every
        # reader of meta["injury_status"] -- the start-score bundle
        # builder above all -- silently saw "" and the start/sit pool's
        # IR / Out / PUP / NFI exclusion never fired. Stamp the live
        # value ("" when Sleeper reports no designation) for every
        # indexed player, not just team-changers. Practice participation
        # rides along on the same stamp: it is the cross-check that
        # tells a stale Out tag (the player has since practiced in full)
        # from a real one, and Autopilot's planner reads it off the
        # bundle before it lets an Out tag bench a cleared player.
        existing["injury_status"] = str(fresh.get("injury_status") or "")
        existing["practice_participation"] = str(
            fresh.get("practice_participation") or "")

        old_team = normalize_nfl_team(existing.get("team"))
        new_team_raw = fresh.get("team")
        if new_team_raw is None or str(new_team_raw).strip() == "":
            # Present in the Sleeper feed with no team means released / a
            # free agent (e.g. Aaron Rodgers, PIT -> FA, Nov 2026): clear
            # the team so the release sticks everywhere the index feeds.
            # Players ABSENT from the feed never reach here (the
            # ``fresh`` check above keeps their team), and a malformed
            # record with no identity is not trusted as a release.
            if keep_missing_team:
                continue
            if not (fresh.get("full_name") or fresh.get("first_name")):
                continue
            new_team = ""
        else:
            new_team = normalize_nfl_team(new_team_raw)

        if old_team == new_team:
            # Keep byeWeek in sync even when the team didn't change.
            if new_team and bye_by_team.get(new_team) is not None:
                if existing.get("byeWeek") != bye_by_team[new_team]:
                    existing["byeWeek"] = bye_by_team[new_team]
            continue

        existing["team"] = new_team
        if new_team and bye_by_team.get(new_team) is not None:
            existing["byeWeek"] = bye_by_team[new_team]
        changed.append({
            "sleeper_id": str(sleeper_id),
            "name": existing.get("name") or fresh.get("full_name"),
            "old_team": old_team,
            "new_team": new_team,
        })
    return changed


def update_player_teams_from_sleeper(
    player_index_path: Union[str, Path],
    *,
    write: bool = True,
    keep_missing_team: bool = False,
    sleeper_players: Optional[dict] = None,
) -> dict[str, Any]:
    """
    Update the `team` field in an existing player index using Sleeper data.

    ``keep_missing_team=False`` (the default) clears the team of a player
    Sleeper lists with no team, i.e. a release / free agency. Players
    absent from the Sleeper feed entirely always keep their indexed team.

    Returns:
      {
        "updated_index": <dict>,
        "changed_players": <list[dict]>,
        "unchanged_count": <int>,
        "changed_count": <int>,
      }
    """
    player_index_path = Path(player_index_path)

    if not player_index_path.exists():
        raise FileNotFoundError(f"Player index file not found: {player_index_path}")

    with player_index_path.open("r", encoding="utf-8") as f:
        player_index = json.load(f)

    if sleeper_players is None:
        sleeper_players = fetch_sleeper_players()

    bye = _bye_by_team()
    changed_players = _apply_teams_to_index(
        player_index,
        sleeper_players,
        keep_missing_team=keep_missing_team,
        bye_by_team=bye,
    )
    unchanged_count = max(0, len(player_index) - len(changed_players))

    if write:
        _write_json(player_index_path, player_index)

    return {
        "updated_index": player_index,
        "changed_players": changed_players,
        "unchanged_count": unchanged_count,
        "changed_count": len(changed_players),
    }


def refresh_current_nfl_teams(
    *,
    keep_missing_team: bool = False,
    write_files: bool = True,
    write_db: bool = True,
) -> dict[str, Any]:
    """Daily entry point: refresh both indexes + shared DB + player_values.team.

    Fetches Sleeper once and applies to players_index + players_index_relevant.
    Always upserts the *full* current team map for indexed players into
    player_current_team so the web overlay stays complete (not just deltas).
    """
    print("[nfl-teams] Fetching Sleeper player list...")
    sleeper_players = fetch_sleeper_players()
    print(f"[nfl-teams] Sleeper returned {len(sleeper_players)} players")

    paths = [Path(path_players_index()), Path(path_relevant_index())]
    all_changed: List[dict] = []
    seen_change_ids = set()
    full_team_map: Dict[str, str] = {}

    for path in paths:
        if not path.exists():
            print(f"[nfl-teams] {path.name} not found, skipping")
            continue
        result = update_player_teams_from_sleeper(
            path,
            write=write_files,
            keep_missing_team=keep_missing_team,
            sleeper_players=sleeper_players,
        )
        print(
            f"[nfl-teams] {path.name}: {result['changed_count']} team changes "
            f"({result['unchanged_count']} unchanged)"
        )
        for c in result["changed_players"]:
            sid = c["sleeper_id"]
            if sid not in seen_change_ids:
                seen_change_ids.add(sid)
                all_changed.append(c)
                print(f"   • {c.get('name')}: {c['old_team'] or '—'} → {c['new_team'] or 'FA'}")

        # Collect full team map from the primary index (or whichever we have).
        for pid, meta in (result["updated_index"] or {}).items():
            if isinstance(meta, dict):
                full_team_map[str(pid)] = normalize_nfl_team(meta.get("team"))

    db_upserted = 0
    values_updated = 0
    if write_db and full_team_map:
        db_upserted = upsert_current_teams(full_team_map)
        print(f"[nfl-teams] Upserted {db_upserted} rows into player_current_team")
        # Only patch player_values for players whose team actually changed —
        # avoids rewriting the whole values table every day.
        changed_map = {
            c["sleeper_id"]: c["new_team"] for c in all_changed
        }
        if changed_map:
            values_updated = update_player_values_teams(changed_map)
            print(f"[nfl-teams] Updated player_values.team for {values_updated} players")

    summary = {
        "changed_count": len(all_changed),
        "changed_players": all_changed,
        "db_upserted": db_upserted,
        "player_values_updated": values_updated,
        "indexed_players": len(full_team_map),
    }
    print(
        f"[nfl-teams] Done — {summary['changed_count']} players changed teams "
        f"(indexed={summary['indexed_players']})"
    )
    return summary


# Back-compat alias used by older one-off scripts / docs.
update_player_teams = update_player_teams_from_sleeper


# ---------------------------------------------------------------------------
# Full-index merge + DB publish
#
# The committed players_index.json carries curated fields a Sleeper-only
# rebuild cannot reproduce: the pos taxonomy (OT/G/C, DT/DE/EDGE, CB/S vs
# Sleeper's OL/DL/DB), espnID/tankId (Sleeper's current espn_id disagrees
# on ~66% of shared players, and production headshots run on the committed
# values), draft_year, and espnHeadshot on a subset. So the daily rebuild
# MERGES instead of regenerating:
#   * every existing entry is preserved verbatim, except the fields the
#     team refresh already owns (team / byeWeek / injury_status), which
#     are re-stamped from the live Sleeper payload;
#   * a Sleeper player with no existing entry is appended with
#     Sleeper-derived identity fields only (name, team, pos, bDay,
#     byeWeek, espnID/tankId when Sleeper has an espn_id);
#   * Sleeper records with no usable name (duplicates, coaches, junk
#     shards) are skipped.
# This is exactly the merge performed by hand on 2026-12-20 to restore
# names after the container shipped without the index (5,925 committed
# entries + 6,272 additions = 12,197).
# ---------------------------------------------------------------------------

def _sleeper_bday(raw: Any) -> str:
    """Sleeper birth_date '2003-04-23' -> committed-index bDay '4/23/2003'."""
    s = str(raw or "").strip()
    parts = s.split("-")
    if len(parts) != 3:
        return ""
    try:
        year, month, day = (int(p) for p in parts)
    except ValueError:
        return ""
    if not (1900 <= year <= 2100 and 1 <= month <= 12 and 1 <= day <= 31):
        return ""
    return f"{month}/{day}/{year}"


def _sleeper_index_entry(
    sleeper_id: str,
    rec: Any,
    bye_by_team: Dict[str, int],
) -> Optional[Dict[str, Any]]:
    """Identity record for a player the existing index does not carry.

    Returns None for junk records (not a dict, or no usable name) so the
    caller skips them. Only Sleeper-derivable fields are set; curated
    fields (draft_year, espnHeadshot, exp) stay absent rather than being
    fabricated.
    """
    if not isinstance(rec, dict):
        return None
    # full_name is the junk gate: the Sleeper payload carries a few dozen
    # records with no full_name (duplicate shards, coaches) that the
    # 2026-12-20 hand merge skipped; first/last alone is not trusted as a
    # player identity.
    name = str(rec.get("full_name") or "").strip()
    if not name:
        return None
    team = normalize_nfl_team(rec.get("team"))
    entry: Dict[str, Any] = {"name": name, "team": team}
    espn_id = rec.get("espn_id")
    if espn_id not in (None, ""):
        entry["tankId"] = str(espn_id)
        entry["espnID"] = str(espn_id)
    if team and bye_by_team.get(team) is not None:
        entry["byeWeek"] = bye_by_team[team]
    entry["pos"] = str(rec.get("position") or "")
    bday = _sleeper_bday(rec.get("birth_date"))
    if bday:
        entry["bDay"] = bday
    entry["injury_status"] = str(rec.get("injury_status") or "")
    entry["practice_participation"] = str(
        rec.get("practice_participation") or "")
    return entry


def build_merged_players_index(
    existing: Optional[Dict[str, Any]],
    sleeper_players: Optional[dict],
    *,
    bye_by_team: Optional[Dict[str, int]] = None,
) -> tuple[Dict[str, Any], Dict[str, int]]:
    """Merge the full Sleeper payload into the existing index.

    Existing entries keep every curated field verbatim; only team /
    byeWeek / injury_status / practice_participation are re-stamped
    (via the same helper the team refresh uses). New Sleeper players
    are appended identity-only.
    Returns (merged_index, {"existing", "added", "skipped", "total"}).
    """
    if bye_by_team is None:
        bye_by_team = _bye_by_team()
    merged: Dict[str, Any] = {}
    for pid, meta in (existing or {}).items():
        merged[str(pid)] = dict(meta) if isinstance(meta, dict) else meta
    existing_count = len(merged)

    if sleeper_players:
        _apply_teams_to_index(
            merged,
            sleeper_players,
            keep_missing_team=False,
            bye_by_team=bye_by_team,
        )

    added = 0
    skipped = 0
    for sleeper_id, rec in (sleeper_players or {}).items():
        sid = str(sleeper_id)
        if sid in merged:
            continue
        entry = _sleeper_index_entry(sid, rec, bye_by_team)
        if entry is None:
            skipped += 1
            continue
        merged[sid] = entry
        added += 1

    counts = {
        "existing": existing_count,
        "added": added,
        "skipped": skipped,
        "total": len(merged),
    }
    return merged, counts


def _load_existing_index_for_merge() -> Dict[str, Any]:
    """Freshest curated base for the merge: the last published DB snapshot
    (any age -- it is still the latest merge result), else the committed /
    on-disk file, else empty."""
    try:
        from dashboard_services.players_index_store import (
            load_players_index_snapshot,
        )

        snapshot = load_players_index_snapshot(max_age_days=None)
        if snapshot:
            return snapshot
    except Exception:
        logger.debug("[players-index] snapshot base load failed", exc_info=True)
    path = Path(path_players_index())
    if path.exists():
        try:
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
        except Exception:
            logger.warning(
                "[players-index] could not read %s as merge base", path,
                exc_info=True,
            )
    return {}


def publish_players_index_snapshot(
    *,
    write_file: bool = True,
    write_db: bool = True,
    sleeper_players: Optional[dict] = None,
) -> Dict[str, Any]:
    """Daily entry point: merge the full index and publish it to the DB.

    Runs right after refresh_current_nfl_teams in the daily cron. The web
    service reads the published snapshot first
    (utils.data_cache.load_players_index) and falls back to the committed
    file only when the snapshot is missing or >4 days old -- so player
    names no longer depend on a file surviving the deploy path.
    Never raises: a failed publish degrades to yesterday's snapshot/file.
    """
    summary: Dict[str, Any] = {
        "existing": 0, "added": 0, "skipped": 0, "total": 0,
        "db_saved": False, "file_written": False,
    }
    try:
        if sleeper_players is None:
            print("[players-index] Fetching Sleeper player list...")
            sleeper_players = fetch_sleeper_players()
            print(
                f"[players-index] Sleeper returned {len(sleeper_players)} players"
            )
        existing = _load_existing_index_for_merge()
        merged, counts = build_merged_players_index(existing, sleeper_players)
        summary.update(counts)
        if not merged:
            print("[players-index] merged index is empty; refusing to publish")
            return summary
        if write_db:
            from dashboard_services.players_index_store import (
                save_players_index_snapshot,
            )

            summary["db_saved"] = bool(save_players_index_snapshot(merged))
        if write_file:
            try:
                _write_json(path_players_index(), merged)
                summary["file_written"] = True
            except Exception:
                logger.warning(
                    "[players-index] file write failed", exc_info=True
                )
        print(
            "[players-index] Published: "
            f"{counts['existing']} existing + {counts['added']} new "
            f"({counts['skipped']} junk skipped) = {counts['total']} total; "
            f"db={summary['db_saved']}, file={summary['file_written']}"
        )
    except Exception:
        logger.warning("[players-index] publish failed", exc_info=True)
        print("[players-index] Publish FAILED (see log); previous snapshot kept")
    return summary


if __name__ == "__main__":
    refresh_current_nfl_teams()
