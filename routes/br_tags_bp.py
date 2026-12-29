"""BR tag read API (Buy / Fade / Upside Shot).

One route: the player modal's evidence home. Returns the player's
frozen tag record (live, expired, or graded) from
``dashboard_services.br_tags``; 404-shaped ``{"tag": null}`` when the
player has never carried a call, so the modal simply renders no
strip. Display data only; nothing here computes or mutates a tag.

Surfacing gate: the store hides editions whose season's draft
season has not opened yet, so this route returns ``{"tag": null}``
for them exactly as for an untagged player. Previewing a gated
edition takes the BR_TAGS_PREVIEW env flag, or an admin-authenticated
request that ALSO asks for the preview explicitly (``?preview=1``).
Admin auth alone is not a preview: the operator's everyday browser
session is admin-marked (a permanent session flag), so treating it
as one made gated editions render in his normal browsing - he
could never see the public view (leak found 2026-12-29: the gate
itself held for anonymous traffic; the modal strip rendered for
the operator through this path). Preview is opt-in per request.
"""
from __future__ import annotations

import logging

from flask import Blueprint, jsonify

logger = logging.getLogger(__name__)

br_tags_bp = Blueprint("br_tags", __name__)


def _preview_requested() -> bool:
    """Preview of gated editions: the env flag on this deployment,
    or an admin-authenticated request carrying an explicit
    ``?preview=1``. A bare admin session does NOT preview (see the
    module docstring: the operator's permanent admin session made
    gated tags render in ordinary browsing)."""
    try:
        from dashboard_services import br_tags
        if br_tags.preview_enabled():
            return True
    except Exception:
        pass
    try:
        from flask import request
        asked = (request.args.get("preview") or "").strip().lower()
        if asked not in ("1", "true", "yes"):
            return False
    except Exception:
        return False
    try:
        from dashboard_services.admin_auth import is_admin
        return bool(is_admin())
    except Exception:
        return False


@br_tags_bp.route("/api/br-tag/<player_id>")
def api_br_tag(player_id: str):
    try:
        from dashboard_services import br_tags
        preview = _preview_requested()
        record = br_tags.tag_record(player_id, preview=preview)
        stamp = br_tags.live_edition_stamp(preview=preview)
        return jsonify({"tag": record, "edition": stamp})
    except Exception:
        logger.exception("[br-tags] tag lookup failed")
        return jsonify({"tag": None, "edition": None})
