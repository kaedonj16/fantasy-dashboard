"""Dummy events for the Impact Tracker admin preview.

These events exist only so the site owner can test the real tracker
page outside NFL offseason mode. They are served ONLY on the admin
preview path (see app.py: page and API serve them when the request is
admin-authenticated and the tracker is not in offseason mode). They
are never written to data/calls.json, never served to the public, and
never appear once the tracker is live in offseason mode.

Every subject is clearly labelled dummy in its reason and evidence.
Labels use the shipped taxonomy only (Stock Up / Stock Down /
Balanced / No Call), directional only, no numeric value deltas.
"""
from __future__ import annotations

import copy

_DUMMY_EVENTS = [
    {
        "id": "preview-dummy-signing",
        "sort_date": "2026-12-22",
        "date_label": "Preview dummy",
        "type": "Signing",
        "headline": "PREVIEW DUMMY: Example Runner signs with Kansas City",
        "detail": (
            "Dummy signing invented for page testing only. Not a real "
            "transaction, not a real signing, and never shown to the public."
        ),
        "subjects": [
            {
                "name": "Example Runner",
                "pos": "RB",
                "team": "KC",
                "role": "primary",
                "call": 1,
                "label": "Stock Up",
                "reason": (
                    "Dummy call for testing: invented RB1 job on a strong "
                    "offense, shown so the Stock Up pill and Why panel render."
                ),
                "trigger": "Dummy data. Changes nothing; it is removed with the preview.",
                "evidence": [
                    "PREVIEW DUMMY DATA: this player and move are invented for testing.",
                    "Stage 1 Role: dummy chart RB2 -> RB1 in the invented room.",
                    "Stage 2 Translation: dummy projected share rises with the slot change.",
                ],
            },
            {
                "name": "Example Backup",
                "pos": "RB",
                "team": "KC",
                "role": "arrival",
                "call": -1,
                "label": "Stock Down",
                "reason": (
                    "Dummy call for testing: the invented signing pushes this "
                    "back down the chart, shown so the Stock Down pill renders."
                ),
                "trigger": "Dummy data. Changes nothing; it is removed with the preview.",
                "evidence": [
                    "PREVIEW DUMMY DATA: invented ripple subject for testing.",
                    "Stage 1 Role: dummy chart RB1 -> RB2 among the remaining room.",
                ],
            },
            {
                "name": "Example Pass Catcher",
                "pos": "WR",
                "team": "KC",
                "role": "arrival",
                "call": 0,
                "label": "Balanced",
                "reason": (
                    "Dummy call for testing: positives and negatives offset, "
                    "shown so the Balanced pill renders in the same card."
                ),
                "trigger": "Dummy data. Changes nothing; it is removed with the preview.",
                "evidence": [
                    "PREVIEW DUMMY DATA: invented ripple subject for testing.",
                    "Balanced is the starting point and no dummy leg moves it.",
                ],
            },
        ],
    },
    {
        "id": "preview-dummy-trade",
        "sort_date": "2026-12-22",
        "date_label": "Preview dummy",
        "type": "Trade",
        "headline": "PREVIEW DUMMY: Example Receiver traded to Buffalo",
        "detail": (
            "Dummy trade invented for page testing only. Not a real "
            "transaction and never shown to the public."
        ),
        "subjects": [
            {
                "name": "Example Receiver",
                "pos": "WR",
                "team": "BUF",
                "role": "primary",
                "call": 1,
                "label": "Stock Up",
                "reason": (
                    "Dummy call for testing: invented WR2 to WR1 role upgrade, "
                    "shown so a trade card renders with its ripple rows."
                ),
                "trigger": "Dummy data. Changes nothing; it is removed with the preview.",
                "evidence": [
                    "PREVIEW DUMMY DATA: this player and move are invented for testing.",
                    "Stage 1 Role: dummy chart WR2 -> WR1 in the destination room.",
                    "Stage 2 Translation: the role upgrade is the signal, per the shipped chain.",
                ],
            },
            {
                "name": "Example Heir",
                "pos": "WR",
                "team": "MIA",
                "role": "departure",
                "call": 1,
                "label": "Stock Up",
                "reason": (
                    "Dummy call for testing: the invented departure vacates "
                    "targets for the room left behind."
                ),
                "trigger": "Dummy data. Changes nothing; it is removed with the preview.",
                "evidence": [
                    "PREVIEW DUMMY DATA: invented departure ripple for testing.",
                    "Stage 1 Role: dummy chart WR2 -> WR1 among the remaining room.",
                ],
            },
            {
                "name": "Example Mystery",
                "pos": "TE",
                "team": "BUF",
                "role": "arrival",
                "call": None,
                "label": "No Call",
                "reason": (
                    "Dummy call for testing: no honest dummy grade exists, "
                    "shown so the No Call pill renders."
                ),
                "trigger": "Dummy data. Changes nothing; it is removed with the preview.",
                "evidence": [
                    "PREVIEW DUMMY DATA: invented subject for testing the No Call state.",
                    "A move the data cannot honestly grade is a No Call, never a guess.",
                ],
            },
        ],
    },
]


def dummy_events():
    """A fresh copy of the preview-only dummy events, newest first."""
    return copy.deepcopy(_DUMMY_EVENTS)


def preview_feed(feed):
    """The stored feed with the dummy events prepended, for preview only.

    ``feed`` may be None (no stored calls built yet); the preview still
    needs testable content, so it synthesises the minimal feed shell.
    The stored feed object is never mutated.
    """
    out = copy.deepcopy(feed) if isinstance(feed, dict) else {
        "asof_season": 2026,
        "data_through_season": 2025,
        "generated_at": "",
        "events": [],
    }
    out["events"] = dummy_events() + list(out.get("events") or [])
    out["preview"] = True
    out["preview_dummy_events"] = len(_DUMMY_EVENTS)
    return out
