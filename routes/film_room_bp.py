"""Film Room routes — Prospect Scouting in the admin portal.

Access is the password-only portal login
(dashboard_services.scouting_auth): there are no usernames, and which
password matches decides who you are. The owner's password is the
site ADMIN_PASSWORD — the same password as /admin/analytics — and a
successful sign-in at either login page marks both his admin session
and his scouting identity and lands him on the portal hub, which
presents both avenues. Each scout has their own password (a row in
the film_graders registry): it works only for scouting, its sign-in
goes straight to Prospect Scouting, its session never carries the
admin mark, and the Analytics avenue does not exist for it. Scout
management is the owner's alone: its API denies scout sessions
fail-closed.

Games and play rows are SHARED structure (migration 080): all
scouts see and build the same games/plays for a player, while marks
and notes stay scoped to the signed-in scout — their payload never
carries another scout's rating layer. Each other scout appears
solely as a label plus a bare status word, and a Compare payload is
served per scout pair only when both of that pair have completed
the player (film_room.get_charting enforces that).
"""
from __future__ import annotations

import csv
import html
import io
import logging

from flask import Blueprint, Response, jsonify, redirect, request

from dashboard_services import film_room as fr
from dashboard_services import scouting_auth as sa
from dashboard_services.admin_auth import (
    clear_admin_session, is_admin, mark_admin_session)
from dashboard_services.pages.admin_portal import THEME_BOOT_SCRIPT
from extensions import limiter

logger = logging.getLogger(__name__)

film_room_bp = Blueprint("film_room", __name__)


def render_page(*args, **kwargs):
    from app import render_page as _fn
    return _fn(*args, **kwargs)


def _all_graders() -> list[str]:
    return sa.all_graders()


def _enrich_labels(row, labels: dict) -> None:
    """Attach display labels to a payload's cross-scout fields, in
    place: each `others` entry gains its scout's label, the legacy
    single-other fields gain `other_label`, and each Compare payload
    gains its scout's label. Labels are display only — the payload
    still carries keys and status words, never another scout's
    numbers. Callers fetch the label map once per request."""
    if not isinstance(row, dict):
        return
    others = row.get("others")
    if isinstance(others, list):
        for entry in others:
            if isinstance(entry, dict):
                entry["label"] = labels.get(entry.get("grader")) \
                    or entry.get("grader")
    other = row.get("other_grader")
    if other:
        row["other_label"] = labels.get(other) or other
    compares = row.get("compares")
    if isinstance(compares, dict):
        for key, cmp_payload in compares.items():
            if isinstance(cmp_payload, dict):
                cmp_payload["other_label"] = labels.get(key) or key
    compare = row.get("compare")
    if isinstance(compare, dict) and compare.get("other_grader"):
        compare["other_label"] = labels.get(compare["other_grader"]) \
            or compare["other_grader"]


def _can_analytics() -> bool:
    """Analytics avenue visibility: site admin session, or scouting owner."""
    return is_admin() or sa.is_owner()


# ── Login / logout ───────────────────────────────────────────────────────────

_LOGIN_STYLE = """
*{box-sizing:border-box}
body{margin:0;font-family:Archivo,system-ui,sans-serif;background:#f4f6f9;color:#122d4b}
.wrap{min-height:100vh;display:flex;align-items:center;justify-content:center;padding:20px}
.card{background:#fff;border:1px solid #e2e8f0;border-radius:12px;padding:28px;width:100%;max-width:360px}
h1{margin:0 0 4px;font-size:22px}
.sub{margin:0 0 18px;color:#64748b;font-size:14px}
label{display:block;font-size:13px;font-weight:700;margin:0 0 6px}
input{width:100%;font:inherit;font-size:14px;padding:9px 10px;border:1px solid #cbd5e1;border-radius:8px;margin-bottom:14px}
button{width:100%;font:inherit;font-size:14px;font-weight:700;color:#fff;background:#122d4b;border:0;border-radius:8px;padding:10px;cursor:pointer}
.err{background:#fef2f2;border:1px solid #fecaca;color:#b91c1c;border-radius:8px;padding:9px 11px;font-size:13px;margin-bottom:14px}
html[data-theme="dark"] body{background:#030304;color:#e5e7eb}
html[data-theme="dark"] .card{background:#101012;border-color:#26262b}
html[data-theme="dark"] .sub{color:#94a3b8}
html[data-theme="dark"] input{background:#0a0a0b;border-color:#334155;color:#e5e7eb}
html[data-theme="dark"] .err{background:#3f1d20;border-color:#7f1d1d;color:#fca5a5}
"""


def _login_page(error: str = "") -> str:
    err = f'<p class="err">{html.escape(error)}</p>' if error else ""
    configured = sa.auth_configured()
    note = "" if configured else (
        '<p class="err">Film Room is not configured.</p>')
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Prospect Scouting · sign in</title>
{THEME_BOOT_SCRIPT}
<style>{_LOGIN_STYLE}</style>
</head>
<body>
<div class="wrap"><div class="card">
  <h1>Prospect Scouting</h1>
  <p class="sub">Sign in to the Film Room.</p>
  {note}{err}
  <form method="post" action="/admin/scouting/login">
    <label for="password">Password</label>
    <input id="password" name="password" type="password"
           autocomplete="current-password" required>
    <button type="submit">Sign in</button>
  </form>
</div></div>
</body>
</html>"""


def _signed_in_redirect():
    """Where a login door sends an already-signed-in session: the
    owner to the portal hub, the grader straight to scouting."""
    return redirect("/admin" if sa.is_owner() else "/admin/scouting")


@film_room_bp.route("/admin/scouting/login", methods=["GET"])
def scouting_login_form():
    if sa.current_user():
        return _signed_in_redirect()
    return Response(_login_page(), mimetype="text/html")


@film_room_bp.route("/admin/scouting/login", methods=["POST"])
@limiter.limit("10 per minute")
def scouting_login_submit():
    if sa.current_user():
        return _signed_in_redirect()
    password = request.form.get("password") or ""
    record = sa.verify_password(password)
    if record:
        sa.mark_scouting_session(record["username"], record["role"])
        if record["role"] == sa.ROLE_OWNER:
            # One password for the owner, everywhere in the portal:
            # his scouting sign-in also marks the admin session, and
            # he lands on the hub, which presents both avenues.
            mark_admin_session()
            return redirect("/admin")
        # A scout password's session is scouting-only: drop any
        # admin mark this browser session happened to carry, so
        # Analytics denies it as if the avenue did not exist, and go
        # straight to Prospect Scouting — no hub, no choice.
        clear_admin_session()
        return redirect("/admin/scouting")
    # Generic message on purpose: never distinguish a wrong password
    # from an unconfigured state.
    return Response(_login_page(error="Incorrect password."),
                    mimetype="text/html")


@film_room_bp.route("/admin/scouting/logout")
def scouting_logout():
    # The portal's sign-out clears both marks: the owner's scouting
    # sign-in set the admin mark too, so leaving drops both.
    sa.clear_scouting_session()
    clear_admin_session()
    return redirect("/admin/scouting/login")


# ── Page ─────────────────────────────────────────────────────────────────────

@film_room_bp.route("/admin/scouting")
@sa.scouting_page_required
def page_scouting():
    from dashboard_services.pages.admin_portal import build_portal_header
    from dashboard_services.pages.film_room_page import build_film_room_body
    header = build_portal_header(
        active="scouting",
        viewer_name=("Owner" if sa.is_owner()
                     else sa.scout_label(sa.current_user())),
        can_analytics=_can_analytics(),
        logout_href="/admin/scouting/logout")
    body = header + build_film_room_body(is_owner=sa.is_owner())
    try:
        return render_page("Prospect Scouting", None, "film-room", body,
                           noindex=True)
    except Exception:
        logger.exception("[film-room] render_page failed; serving bare body")
        return Response(
            "<!doctype html><html><head><title>Prospect Scouting</title>"
            '<link rel="stylesheet" href="/static/dashboard.css"></head>'
            f"<body>{body}</body></html>", mimetype="text/html")


@film_room_bp.route("/film-room")
def page_film_room_legacy():
    return redirect("/admin/scouting")


# ── Scout management (owner only) ────────────────────────────────────────────

@film_room_bp.route("/api/film-room/scouts")
@sa.owner_required
def api_film_scouts_list():
    return jsonify({"scouts": sa.list_scouts()})


@film_room_bp.route("/api/film-room/scouts", methods=["POST"])
@sa.owner_required
def api_film_scouts_add():
    data = request.get_json(silent=True) or {}
    try:
        scout = sa.add_scout(str(data.get("label") or ""),
                             str(data.get("password") or ""))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    return jsonify({"scout": scout}), 201


@film_room_bp.route("/api/film-room/scouts/<key>/password",
                    methods=["POST"])
@sa.owner_required
def api_film_scouts_set_password(key):
    data = request.get_json(silent=True) or {}
    try:
        ok = sa.set_scout_password(key, str(data.get("password") or ""))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    if not ok:
        return jsonify({"error": "Scout not found"}), 404
    return jsonify({"ok": True})


@film_room_bp.route("/api/film-room/scouts/<key>/label", methods=["POST"])
@sa.owner_required
def api_film_scouts_rename(key):
    data = request.get_json(silent=True) or {}
    try:
        ok = sa.rename_scout(key, str(data.get("label") or ""))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    if not ok:
        return jsonify({"error": "Scout not found"}), 404
    return jsonify({"ok": True})


@film_room_bp.route("/api/film-room/scouts/<key>", methods=["DELETE"])
@sa.owner_required
def api_film_scouts_remove(key):
    if not sa.remove_scout(key):
        return jsonify({"error": "Scout not found"}), 404
    return jsonify({"removed": True})


@film_room_bp.route("/api/film-room/passwords/reveal")
@sa.owner_required
def api_film_passwords_reveal():
    # Owner only (owner_required denies scout and anonymous
    # sessions). The values are fetched at reveal time only: they are
    # never embedded in the page and never logged.
    return jsonify(sa.reveal_passwords())


# ── API (all scoped to the signed-in grader) ─────────────────────────────────

def _locked_or_404(exc: Exception):
    if isinstance(exc, (fr.GameLockedError, fr.OtherMarksError)):
        return jsonify({"error": str(exc)}), 409
    return jsonify({"error": "Not found"}), 404


@film_room_bp.route("/api/film-room/pilot")
@sa.scouting_required
def api_film_pilot():
    try:
        pilot = fr.list_pilot(sa.current_user(), _all_graders())
    except Exception:
        logger.exception("[film-room] pilot payload failed")
        pilot = {**fr.get_pilot_state(), "player_count": 0,
                 "resolved_count": 0, "players": []}
    pilot["can_manage"] = sa.is_owner()
    labels = sa.scout_labels()
    for row in pilot.get("players") or []:
        _enrich_labels(row, labels)
    return jsonify({"pilot": pilot})


@film_room_bp.route("/api/film-room/pilot/complete", methods=["POST"])
@sa.scouting_required
def api_film_pilot_complete():
    if not sa.is_owner():
        return jsonify({"error": "Owner only"}), 403
    state = fr.set_pilot_complete(sa.current_user(), True)
    return jsonify({"pilot": {**state, "can_manage": True}})


@film_room_bp.route("/api/film-room/pilot/reopen", methods=["POST"])
@sa.scouting_required
def api_film_pilot_reopen():
    if not sa.is_owner():
        return jsonify({"error": "Owner only"}), 403
    state = fr.set_pilot_complete(sa.current_user(), False)
    return jsonify({"pilot": {**state, "can_manage": True}})


@film_room_bp.route("/api/film-room/players")
@sa.scouting_required
def api_film_players():
    rows = fr.list_charted(sa.current_user(), _all_graders())
    labels = sa.scout_labels()
    for row in rows:
        _enrich_labels(row, labels)
    return jsonify({"players": rows})


@film_room_bp.route("/api/film-room/search")
@sa.scouting_required
def api_film_search():
    return jsonify({"results": fr.search_prospects(request.args.get("q", ""))})


@film_room_bp.route("/api/film-room/schedule")
@sa.scouting_required
def api_film_schedule():
    schedule = fr.get_schedule(str(request.args.get("player_ref") or ""))
    if schedule is None:
        return jsonify({"error": "Prospect not found"}), 404
    return jsonify({"schedule": schedule})


@film_room_bp.route("/api/film-room/charting")
@sa.scouting_required
def api_film_preview_charting():
    """Read-only charting view: the grader's charting when one
    exists, else a transient preview. Opening a player creates
    nothing — the record starts at the first game (POST below)."""
    prospect = fr.get_prospect(str(request.args.get("player_ref") or ""))
    if not prospect:
        return jsonify({"error": "Prospect not found"}), 404
    try:
        charting = fr.get_or_preview_charting(
            prospect, str(request.args.get("charted_position") or ""),
            sa.current_user(), _all_graders())
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    _enrich_labels(charting, sa.scout_labels())
    return jsonify({"charting": charting})


@film_room_bp.route("/api/film-room/chartings", methods=["POST"])
@sa.scouting_required
def api_film_create_charting():
    data = request.get_json(silent=True) or {}
    prospect = fr.get_prospect(str(data.get("player_ref") or ""))
    if not prospect:
        return jsonify({"error": "Prospect not found"}), 404
    try:
        charting = fr.get_or_create_charting(
            prospect, str(data.get("charted_position") or ""),
            sa.current_user())
    except fr.PilotGateError as e:
        return jsonify({"error": str(e)}), 403
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    # Re-read so the create response carries the same cross-scout
    # status / Compare fields as the GET detail.
    full = fr.get_charting(int(charting["charting_id"]), sa.current_user(),
                           _all_graders())
    payload = full or charting
    _enrich_labels(payload, sa.scout_labels())
    return jsonify({"charting": payload}), 201


@film_room_bp.route("/api/film-room/chartings/<int:charting_id>")
@sa.scouting_required
def api_film_get_charting(charting_id):
    charting = fr.get_charting(charting_id, sa.current_user(),
                                _all_graders())
    if not charting:
        return jsonify({"error": "Charting not found"}), 404
    _enrich_labels(charting, sa.scout_labels())
    return jsonify({"charting": charting})


@film_room_bp.route("/api/film-room/chartings/<int:charting_id>/games",
                    methods=["POST"])
@sa.scouting_required
def api_film_create_game(charting_id):
    data = request.get_json(silent=True) or {}
    try:
        game = fr.create_game(charting_id, sa.current_user(),
                              str(data.get("opponent") or ""),
                              data.get("game_date") or None,
                              str(data.get("film_source") or ""))
    except fr.PilotGateError as e:
        return jsonify({"error": str(e)}), 403
    except fr.NotOwnerError:
        return jsonify({"error": "Charting not found"}), 404
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    return jsonify({"game": game}), 201


@film_room_bp.route("/api/film-room/games/<int:game_id>", methods=["PATCH"])
@sa.scouting_required
def api_film_update_game(game_id):
    data = request.get_json(silent=True) or {}
    try:
        ok = fr.update_game(game_id, sa.current_user(), data)
    except (fr.NotOwnerError, fr.GameLockedError,
            fr.OtherMarksError) as e:
        return _locked_or_404(e)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    if not ok:
        return jsonify({"error": "Game not found"}), 404
    return jsonify({"ok": True})


@film_room_bp.route("/api/film-room/games/<int:game_id>/complete",
                    methods=["POST"])
@sa.scouting_required
def api_film_complete_game(game_id):
    try:
        state = fr.set_game_complete(game_id, sa.current_user(), True)
    except fr.PilotGateError as e:
        return jsonify({"error": str(e)}), 403
    except fr.NotOwnerError:
        return jsonify({"error": "Game not found"}), 404
    return jsonify({"game": state})


@film_room_bp.route("/api/film-room/games/<int:game_id>/reopen",
                    methods=["POST"])
@sa.scouting_required
def api_film_reopen_game(game_id):
    try:
        state = fr.set_game_complete(game_id, sa.current_user(), False)
    except fr.NotOwnerError:
        return jsonify({"error": "Game not found"}), 404
    return jsonify({"game": state})


@film_room_bp.route("/api/film-room/games/<int:game_id>", methods=["DELETE"])
@sa.scouting_required
def api_film_delete_game(game_id):
    try:
        ok = fr.delete_game(game_id, sa.current_user())
    except (fr.NotOwnerError, fr.GameLockedError,
            fr.OtherMarksError) as e:
        return _locked_or_404(e)
    if not ok:
        return jsonify({"error": "Game not found"}), 404
    return jsonify({"ok": True})


@film_room_bp.route("/api/film-room/games/<int:game_id>/plays",
                    methods=["POST"])
@sa.scouting_required
def api_film_create_play(game_id):
    # An optional game_number anchors the new play in the game's
    # real sequence (a scout filling a gap passes it; without one
    # the play takes the next number after the highest charted).
    data = request.get_json(silent=True) or {}
    try:
        play = fr.create_play(game_id, sa.current_user(),
                              data.get("game_number"))
    except (fr.NotOwnerError, fr.GameLockedError) as e:
        return _locked_or_404(e)
    except (ValueError, TypeError) as e:
        return jsonify({"error": str(e)}), 400
    return jsonify({"play": play}), 201


@film_room_bp.route("/api/film-room/games/<int:game_id>/plays/reorder",
                    methods=["POST"])
@sa.scouting_required
def api_film_reorder_plays(game_id):
    # Drag reorder is in the adds class: it persists even while a
    # completion stands on the game (see fr.reorder_plays), so this
    # route maps no GameLockedError — the service never raises it.
    data = request.get_json(silent=True) or {}
    try:
        result = fr.reorder_plays(game_id, sa.current_user(),
                                  data.get("play_ids") or [])
    except fr.NotOwnerError:
        return jsonify({"error": "Game not found"}), 404
    except (ValueError, TypeError) as e:
        return jsonify({"error": str(e)}), 400
    return jsonify(result)


@film_room_bp.route("/api/film-room/plays/<int:play_id>", methods=["PATCH"])
@sa.scouting_required
def api_film_update_play(play_id):
    data = request.get_json(silent=True) or {}
    try:
        play = fr.update_play(play_id, sa.current_user(), data)
    except fr.PilotGateError as e:
        return jsonify({"error": str(e)}), 403
    except fr.GameLockedError as e:
        return jsonify({"error": str(e)}), 409
    except (ValueError, TypeError) as e:
        return jsonify({"error": str(e)}), 400
    if not play:
        return jsonify({"error": "Play not found"}), 404
    return jsonify({"play": play})


@film_room_bp.route("/api/film-room/plays/<int:play_id>", methods=["DELETE"])
@sa.scouting_required
def api_film_delete_play(play_id):
    try:
        ok = fr.delete_play(play_id, sa.current_user())
    except (fr.GameLockedError, fr.OtherMarksError) as e:
        return jsonify({"error": str(e)}), 409
    if not ok:
        return jsonify({"error": "Play not found"}), 404
    return jsonify({"ok": True})


@film_room_bp.route("/api/film-room/export.csv")
@sa.scouting_required
def api_film_export_csv():
    """The signed-in grader's own grades only."""
    grader = sa.current_user()
    rows = fr.list_charted(grader, _all_graders())
    details = {}
    for r in rows:
        c = fr.get_charting(int(r["charting_id"]), grader, _all_graders())
        if c:
            details[r["charting_id"]] = c
    all_traits: list[str] = []
    for traits in fr.TRAITS.values():
        for t in traits:
            if t not in all_traits:
                all_traits.append(t)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["name", "charted_position", "record_position", "school",
                "draft_class_year", "games", "plays",
                *[f"{t} grade" for t in all_traits],
                "qualifying_traits", "trait_count", "film_grade"])
    for r in rows:
        c = details.get(r["charting_id"])
        grades = {}
        if c:
            for t in c["grades"]["traits"]:
                grades[t["trait"]] = t["grade"]
        w.writerow([r["name"], r["charted_position"], r["position"],
                    r["school"] or "", r["draft_class_year"] or "",
                    r["games_charted"], r["plays_charted"],
                    *[("" if grades.get(t) is None else grades.get(t))
                      for t in all_traits],
                    r["qualifying_count"], r["trait_count"],
                    "" if r["film_grade"] is None else r["film_grade"]])
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition":
                             "attachment; filename=film-room.csv"})
