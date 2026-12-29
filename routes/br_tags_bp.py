"""BR tag read API (Buy / Fade / Upside Shot).

One route: the player modal's evidence home. Returns the player's
frozen tag record (live, expired, or graded) from
``dashboard_services.br_tags``; 404-shaped ``{"tag": null}`` when the
player has never carried a call, so the modal simply renders no
strip. Display data only; nothing here computes or mutates a tag.

Surfacing gate: the store hides editions whose season's draft
season has not opened yet, so this route returns ``{"tag": null}``
for them exactly as for an untagged player. Previewing a gated
edition is admin-only: the BR_TAGS_PREVIEW env flag, or an
admin-authenticated request (``dashboard_services.admin_auth``,
the site's existing admin pattern).
"""
from __future__ import annotations

import logging

from flask import Blueprint, jsonify

logger = logging.getLogger(__name__)

br_tags_bp = Blueprint("br_tags", __name__)


def _preview_requested() -> bool:
    """Admin-only preview of gated editions: env flag on this
    deployment, or the existing admin session / key auth."""
    try:
        from dashboard_services import br_tags
        if br_tags.preview_enabled():
            return True
    except Exception:
        pass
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
