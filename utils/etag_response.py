"""Content-hash ETag responses for polled JSON APIs.

Several JSON endpoints are re-fetched on a timer by the frontend
(notifications, league scores, ScoreZone moments). Their bodies are
deterministic between polls, so re-sending the full body every poll is
pure origin bandwidth. This helper follows the pattern already used by
/api/weekly-week and the ScoreZone data feed: serialize the payload
exactly as ``jsonify`` would, hash the bytes into a strong ETag, answer
304 when the client's ``If-None-Match`` matches, and send
``Cache-Control: private, no-cache`` so clients may store the body but
must revalidate before reusing it (which is what turns the next poll
into a 304).

The response body bytes are byte-for-byte what ``jsonify(payload)``
would have produced; only the ETag / Cache-Control headers are added.
"""
from __future__ import annotations

import hashlib

from flask import Response, jsonify, request


def etag_json_response(payload, *, prefix: str) -> Response:
    """200 JSON with a content-hash ETag, or 304 on a matching revalidation."""
    resp = jsonify(payload)
    body = resp.get_data(as_text=True)
    etag = '"%s-%s"' % (
        prefix,
        hashlib.sha1(body.encode("utf-8")).hexdigest()[:32],
    )
    if request.headers.get("If-None-Match") == etag:
        not_modified = Response(status=304)
        not_modified.headers["ETag"] = etag
        not_modified.headers["Cache-Control"] = "private, no-cache"
        return not_modified
    resp.headers["ETag"] = etag
    resp.headers["Cache-Control"] = "private, no-cache"
    return resp
