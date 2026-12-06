"""Film Room routes — Prospect Scouting in the admin portal.

Access is the per-user scouting login (dashboard_services.scouting_auth).
The owner (Kaedon) signs in with the site ADMIN_PASSWORD — the same
password as /admin/analytics — and a successful sign-in at either
login page marks both his admin session and his scouting identity, so
he sees both portal avenues. The second grader is added by the owner
in the portal (persisted in the film_graders table) or configured
server-side via FILM_ROOM_USERS; their password works only for
scouting, and their session never carries the admin mark, so the
Analytics avenue does not exist for them. Grader management is the
owner's alone: its API denies grader sessions fail-closed.

Every API is scoped to the signed-in grader: their own chartings,
games and plays only. The other grader appears solely as a bare status
word, and the Compare payload is served only when both graders have
completed the player (film_room.get_charting enforces that).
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
from extensions import limiter

logger = logging.getLogger(__name__)

film_room_bp = Blueprint("film_room", __name__)


def render_page(*args, **kwargs):
    from app import render_page as _fn
    return _fn(*args, **kwargs)


def _all_graders() -> list[str]:
    return sa.all_graders()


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
<title>Prospect Scouting — sign in</title>
<style>{_LOGIN_STYLE}</style>
</head>
<body>
<div class="wrap"><div class="card">
  <h1>Prospect Scouting</h1>
  <p class="sub">Sign in to the Film Room.</p>
  {note}{err}
  <form method="post" action="/admin/scouting/login">
    <label for="username">Username</label>
    <input id="username" name="username" autocomplete="username" required>
    <label for="password">Password</label>
    <input id="password" name="password" type="password"
           autocomplete="current-password" required>
    <button type="submit">Sign in</button>
  </form>
</div></div>
</body>
</html>"""


@film_room_bp.route("/admin/scouting/login", methods=["GET"])
def scouting_login_form():
    if sa.current_user():
        return redirect("/admin/scouting")
    return Response(_login_page(), mimetype="text/html")


@film_room_bp.route("/admin/scouting/login", methods=["POST"])
@limiter.limit("10 per minute")
def scouting_login_submit():
    if sa.current_user():
        return redirect("/admin/scouting")
    username = request.form.get("username") or ""
    password = request.form.get("password") or ""
    record = sa.verify_user(username, password)
    if record:
        sa.mark_scouting_session(record["username"], record["role"])
        if record["role"] == sa.ROLE_OWNER:
            # One password for the owner, everywhere in the portal:
            # his scouting sign-in also marks the admin session, so
            # the Analytics avenue opens with the same session.
            mark_admin_session()
        else:
            # A grader's session is scouting-only: drop any admin mark
            # this browser session happened to carry, so Analytics
            # denies it as if the avenue did not exist.
            clear_admin_session()
        return redirect("/admin/scouting")
    # Generic message on purpose: never distinguish unknown user,
    # wrong password, or unconfigured state.
    return Response(_login_page(error="Incorrect username or password."),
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
        active="scouting", viewer_name=sa.current_user() or "",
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


# ── Grader management (owner only) ───────────────────────────────────────────

@film_room_bp.route("/api/film-room/graders")
@sa.owner_required
def api_film_graders_list():
    return jsonify({"graders": sa.list_managed_graders(),
                    "owner": sa.owner_username()})


@film_room_bp.route("/api/film-room/graders", methods=["POST"])
@sa.owner_required
def api_film_graders_add():
    data = request.get_json(silent=True) or {}
    username = str(data.get("username") or "").strip()
    if sa.grader_exists(username):
        return jsonify({"error": "Grader already exists"}), 409
    try:
        sa.add_grader(username, str(data.get("password") or ""))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    return jsonify({"grader": {"username": username, "source": "portal",
                               "disabled": False}}), 201


@film_room_bp.route("/api/film-room/graders/<username>", methods=["DELETE"])
@sa.owner_required
def api_film_graders_remove(username):
    try:
        removed = sa.remove_grader(username)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    if not removed:
        return jsonify({"error": "Grader not found"}), 404
    return jsonify({"ok": True})


# ── API (all scoped to the signed-in grader) ─────────────────────────────────

def _locked_or_404(exc: Exception):
    if isinstance(exc, fr.GameLockedError):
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
    return jsonify({"players": fr.list_charted(sa.current_user(),
                                               _all_graders())})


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
    # Re-read so the create response carries the same cross-grader
    # status / Compare fields as the GET detail.
    full = fr.get_charting(int(charting["charting_id"]), sa.current_user(),
                           _all_graders())
    return jsonify({"charting": full or charting}), 201


@film_room_bp.route("/api/film-room/chartings/<int:charting_id>")
@sa.scouting_required
def api_film_get_charting(charting_id):
    charting = fr.get_charting(charting_id, sa.current_user(),
                                _all_graders())
    if not charting:
        return jsonify({"error": "Charting not found"}), 404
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
    except (fr.NotOwnerError, fr.GameLockedError) as e:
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
    except (fr.NotOwnerError, fr.GameLockedError) as e:
        return _locked_or_404(e)
    if not ok:
        return jsonify({"error": "Game not found"}), 404
    return jsonify({"ok": True})


@film_room_bp.route("/api/film-room/games/<int:game_id>/plays",
                    methods=["POST"])
@sa.scouting_required
def api_film_create_play(game_id):
    try:
        play = fr.create_play(game_id, sa.current_user())
    except (fr.NotOwnerError, fr.GameLockedError) as e:
        return _locked_or_404(e)
    return jsonify({"play": play}), 201


@film_room_bp.route("/api/film-room/plays/<int:play_id>", methods=["PATCH"])
@sa.scouting_required
def api_film_update_play(play_id):
    data = request.get_json(silent=True) or {}
    try:
        play = fr.update_play(play_id, sa.current_user(), data)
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
    except fr.GameLockedError as e:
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
