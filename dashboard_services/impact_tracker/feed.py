"""Read path for the tracker's stored calls.

The page and the API serve data/calls.json exactly as the builder
wrote it. A missing or unreadable file is the empty state, never an
error page and never invented content.
"""
from __future__ import annotations

import json
import os

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "calls.json")


def load_feed():
    """The stored feed dict, or None when no calls have been built yet."""
    try:
        with open(_PATH) as f:
            feed = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(feed, dict) or not isinstance(feed.get("events"), list):
        return None
    return feed


def has_calls():
    feed = load_feed()
    return bool(feed and feed["events"])
