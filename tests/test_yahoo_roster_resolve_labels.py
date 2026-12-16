"""Yahoo shared-guid roster resolving: every team must keep its own label.

Yahoo league 1307110 shape: the provider stamps the CALLER's guid as
user_id/owner_id on ALL 10 teams. Any dict keyed by user_id/owner_id (or a
first-match owner scan) collapses every team onto one survivor -- roster 10,
"Free win", built last. roster_id and roster metadata.team_name stay
distinct and correct, and users carry roster_id, so resolution must go
roster-first and only trust an owner id that is UNIQUE in the league.
"""
import pytest

pytest.importorskip("flask")
# history_page imports numpy/pandas at module load; the lint CI shard lacks
# them, so guard before importing it (repo convention, cf.
# tests/test_game_log_proj_from_week.py).
pytest.importorskip("numpy")
pytest.importorskip("pandas")

from dashboard_services.pages.recap_page import _usernames_by_roster_id
from dashboard_services.pages.history_page import (
    _wrapped_mgr_by_rid,
    _wrapped_team_managers,
)

GUID = "caller-guid-1307110"


def _yahoo_users():
    return [
        {"user_id": GUID, "roster_id": rid,
         "username": f"manager{rid}", "display_name": f"Manager {rid}",
         "metadata": {"team_name": f"Team {rid}"}}
        for rid in range(1, 11)
    ]


def _yahoo_rosters():
    rosters = [
        {"roster_id": rid, "owner_id": GUID,
         "metadata": {"team_name": f"Team {rid}"},
         "players": [f"p{rid}"]}
        for rid in range(1, 11)
    ]
    rosters[-1]["metadata"]["team_name"] = "Free win"
    return rosters


def test_recap_usernames_resolve_per_roster_under_shared_guid():
    out = _usernames_by_roster_id(_yahoo_users(), _yahoo_rosters())
    for rid in range(1, 11):
        assert out[str(rid)] == f"manager{rid}"


def test_history_mgr_by_rid_resolves_per_roster_under_shared_guid():
    ctx = {"users": _yahoo_users(), "rosters": _yahoo_rosters()}
    out = _wrapped_mgr_by_rid(ctx)
    for rid in range(1, 11):
        assert out[str(rid)] == f"manager{rid}"


def test_history_team_managers_resolve_per_roster_under_shared_guid():
    ctx = {"users": _yahoo_users(), "rosters": _yahoo_rosters(),
           "roster_map": {rid: (r["metadata"]["team_name"])
                          for rid, r in enumerate(_yahoo_rosters(), 1)}}
    ctx["roster_map"][10] = "Free win"
    out = _wrapped_team_managers(ctx)
    for rid in range(1, 10):
        assert out[f"Team {rid}"] == f"manager{rid}"
    assert out["Free win"] == "manager10"


def test_helper_resolves_roster_first_and_distrusts_shared_owner():
    from dashboard_services.roster_resolve import (
        resolve_user_for_roster, team_name_for_roster, manager_by_roster_id,
    )
    users, rosters = _yahoo_users(), _yahoo_rosters()
    for roster in rosters:
        user = resolve_user_for_roster(users, roster)
        assert user["roster_id"] == roster["roster_id"]
    assert team_name_for_roster(rosters[0], users) == "Team 1"
    assert team_name_for_roster(rosters[-1], users) == "Free win"
    mgrs = manager_by_roster_id(users, rosters)
    assert mgrs["3"] == "manager3"
    assert mgrs["10"] == "manager10"


def test_unique_owner_ids_still_resolve_by_owner_sleeper_shape():
    # Sleeper shape: distinct user_ids, users carry NO roster_id.
    users = [{"user_id": f"u{rid}", "username": f"sleeper{rid}",
              "display_name": f"Sleeper {rid}"} for rid in range(1, 4)]
    rosters = [{"roster_id": rid, "owner_id": f"u{rid}",
                "metadata": {"team_name": f"S Team {rid}"}, "players": []}
               for rid in range(1, 4)]
    out = _usernames_by_roster_id(users, rosters)
    assert out == {"1": "sleeper1", "2": "sleeper2", "3": "sleeper3"}
    ctx = {"users": users, "rosters": rosters}
    assert _wrapped_mgr_by_rid(ctx) == {
        "1": "sleeper1", "2": "sleeper2", "3": "sleeper3"}
    from dashboard_services.roster_resolve import resolve_user_for_roster
    assert resolve_user_for_roster(users, rosters[1])["user_id"] == "u2"


def test_owner_label_falls_back_to_roster_team_name_when_user_unresolved():
    from dashboard_services.roster_resolve import owner_label_for_roster
    # Only the caller's user row exists (roster 1); every other Yahoo
    # roster must label by its own team_name, never the caller's name.
    users = [_yahoo_users()[0]]
    rosters = _yahoo_rosters()
    assert owner_label_for_roster(rosters[0], users) == "Manager 1"
    assert owner_label_for_roster(rosters[2], users) == "Team 3"
    assert owner_label_for_roster(rosters[-1], users) == "Free win"


def test_empty_owner_id_is_never_trusted():
    from dashboard_services.roster_resolve import resolve_user_for_roster
    users = [{"user_id": "", "username": "ghost", "display_name": "Ghost"}]
    roster = {"roster_id": 5, "owner_id": "", "metadata": {"team_name": "T5"}}
    assert resolve_user_for_roster(users, roster) is None
