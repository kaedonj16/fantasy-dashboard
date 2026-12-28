"""BR tag read API (Buy / Fade / Upside Shot).

One route: the player modal's evidence home. Returns the player's
frozen tag record (live, expired, or graded) from
``dashboard_services.br_tags``; 404-shaped ``{"tag": null}`` when the
player has never carried a call, so the modal simply renders no
strip. Display data only; nothing here computes or mutates a tag.
"""
from __future__ import annotations

import logging

from flask import Blueprint, jsonify

logger = logging.getLogger(__name__)

br_tags_bp = Blueprint("br_tags", __name__)


@br_tags_bp.route("/api/br-tag/<player_id>")
def api_br_tag(player_id: str):
    try:
        from dashboard_services import br_tags
        record = br_tags.tag_record(player_id)
        stamp = br_tags.live_edition_stamp()
        return jsonify({"tag": record, "edition": stamp})
    except Exception:
        logger.exception("[br-tags] tag lookup failed")
        return jsonify({"tag": None, "edition": None})
