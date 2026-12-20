"""Value profiles (descriptive, ported from prototype v2.6).

The classification tests run the production classify/classify_trait
against serialized post-composites feature dicts captured from the
real 264-player pool the prototype validated on, and assert the
prototype's verdicts (v2.5, plus the v2.6 established-level waiver:
Purdy's pop is Backed, not Hollow; Golden, the deteriorating-elite
control, keeps his v2.5 diagnosis): Kelce and Kittle are Win-Now Vets, Chase
Brown is a Fading Star with Cliff Edge, Drake Maye earns no Cliff
Edge, the Blue Chip set is exactly the prototype's eleven, the
expanded primary taxonomy (Fading Asset / Rising Mid / Bridge /
Steady Piece / Stash / Core Priced / Roster Depth / Roster Fringe)
lands on its panel cases, the displayed traits are the value-side
forms only (TD-Priced, Priced Behind, Whipsaw, Backed Pop, Hollow
Pop, Injury Dip, Uninsulated — the production forms stay in
prod_traits), and Set-and-Forget is computed but never the displayed
trait. Kaedon's v2.5 rule: every valued player is classified in a
primary (Roster Fringe is the structural catch-all); None is only
for players with no value, who are outside the pool.
"""
import json
import os

import pytest

from dashboard_services import value_profiles as vp

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures",
                       "value_profiles", "features_fixture.json")

BLUE_CHIPS = ["Jahmyr Gibbs", "Bijan Robinson", "Jaxon Smith-Njigba",
                "Ja'Marr Chase", "Amon-Ra St. Brown", "Puka Nacua",
                "CeeDee Lamb", "Brock Bowers", "Trey McBride",
                "Josh Allen", "Joe Burrow"]


def _decode_feat(enc):
    f = dict(enc)
    tm = {}
    for key, val in (enc.get("tm") or {}).items():
        parts = key.split("|")
        if len(parts) == 3:
            tm[(parts[0], int(parts[1]), "pct")] = val
        else:
            tm[(parts[0], int(parts[1]))] = val
    f["tm"] = tm
    f["hfam_pct"] = {(k.split("|")[0], int(k.split("|")[1])): v
                     for k, v in (enc.get("hfam_pct") or {}).items()}
    for key in ("fam_h", "fam_raw"):
        f[key] = {int(s): {m: (tuple(t) if isinstance(t, list) else t)
                           for m, t in inner.items()}
                  for s, inner in (enc.get(key) or {}).items()}
    f["eff_seasons"] = {int(s): v for s, v in (enc.get("eff_seasons") or {}).items()}
    return f


@pytest.fixture(scope="module")
def fixture():
    with open(FIXTURE) as fh:
        raw = json.load(fh)
    return {name: (_decode_feat(row["feat"]), row) for name, row in raw.items()}


def _verdict(fixture, name):
    feat, _row = fixture[name]
    primary, _reasons = vp.classify(feat)
    trait, _why, also = vp.classify_trait(feat, primary)
    return primary, trait, also


def test_kelce_is_win_now_vet(fixture):
    primary, _trait, _also = _verdict(fixture, "Travis Kelce")
    assert primary == "Win-Now Vet"


def test_kittle_is_win_now_vet(fixture):
    # v2.2 conversion: the displayed trait is the value-side form
    # TD-Priced; the production form TD-Propped is computed and kept
    # in prod_traits only.
    feat, _row = fixture["George Kittle"]
    primary, trait, _also = _verdict(fixture, "George Kittle")
    assert primary == "Win-Now Vet"
    assert trait == "TD-Priced"
    assert "TD-Propped" in (feat.get("_prod_traits") or [])


def test_chase_brown_is_fading_star_with_cliff_edge(fixture):
    primary, trait, _also = _verdict(fixture, "Chase Brown")
    assert primary == "Fading Star"
    assert trait == "Cliff Edge"


def test_maye_has_no_cliff_edge(fixture):
    _primary, trait, also = _verdict(fixture, "Drake Maye")
    assert trait == "TD-Priced"
    assert "Cliff Edge" not in also


def test_blue_chip_set_is_stable(fixture):
    got = {name for name in BLUE_CHIPS
           if _verdict(fixture, name)[0] == "Blue Chip"}
    assert got == set(BLUE_CHIPS)


def test_mccaffrey_is_core_priced_with_cliff_edge(fixture):
    # v2.5: McCaffrey's price sits in the core band (89th percentile)
    # without Blue Chip/Prime Core certification — Core Priced names
    # the price; Cliff Edge still carries the risk read.
    primary, trait, _also = _verdict(fixture, "Christian McCaffrey")
    assert primary == "Core Priced"
    assert trait == "Cliff Edge"


def test_core_priced_tier(fixture):
    # Core-band price, certification missing on a named leg: the tier
    # names the price and nothing else.
    assert _verdict(fixture, "Malik Nabers")[0] == "Core Priced"
    assert _verdict(fixture, "Ashton Jeanty")[0] == "Core Priced"
    assert _verdict(fixture, "Drake Maye")[0] == "Core Priced"


def test_roster_depth_tier(fixture):
    # Mid-band price with no certifiable trajectory (Steady Piece is
    # the certified-flat subset of the band and runs earlier).
    assert _verdict(fixture, "A.J. Brown")[0] == "Roster Depth"
    assert _verdict(fixture, "Travis Etienne Jr.")[0] == "Roster Depth"


def test_roster_fringe_is_the_catch_all(fixture):
    # v2.5 dropped the v2.4 pop/games guards: a valued player no tier
    # above claims lands in Fringe even with zero current-season
    # evidence (Hill) or a season lost to injury (Conner).
    primary, trait, _also = _verdict(fixture, "Tyreek Hill")
    assert primary == "Roster Fringe"
    primary, trait, _also = _verdict(fixture, "James Conner")
    assert primary == "Roster Fringe"
    assert trait == "Cliff Edge"


def test_every_valued_fixture_player_has_a_primary(fixture):
    # Kaedon's rule: the fixture pool is value > 0 by construction, so
    # no valued player may come back unclassified; traits stay earned.
    for name in fixture:
        primary, _trait, _also = _verdict(fixture, name)
        assert primary is not None, name


def test_fixture_expectations_match_prototype(fixture):
    for name, (_feat, row) in fixture.items():
        primary, trait, also = _verdict(fixture, name)
        assert primary == row["expect_primary"], name
        assert trait == row["expect_trait"], name
        assert sorted(also) == sorted(row["expect_also"]), name


def test_set_and_forget_is_never_the_displayed_trait(fixture):
    for name in fixture:
        _primary, trait, also = _verdict(fixture, name)
        assert trait != "Set-and-Forget", name
        if "Set-and-Forget" in also:
            # it stays in the data as an earned trait / flag only
            assert trait in (None, "Cliff Edge", "Backed Pop", "Hollow Pop",
                             "Injury Dip", "Uninsulated", "TD-Priced",
                             "Priced Behind", "Roster Trap", "Whipsaw")


def test_production_traits_are_never_displayed(fixture):
    # Market-value scope ruling: Wildcard / Due for More / TD-Propped
    # are production facts, computed into prod_traits only; the
    # displayed trait is always a value-side form (or Cliff Edge /
    # Roster Trap, which are price-and-role facts).
    for name in fixture:
        _primary, trait, _also = _verdict(fixture, name)
        assert trait not in ("Wildcard", "Due for More", "TD-Propped"), name


def test_skattebo_earns_uninsulated(fixture):
    # The named insulation case: pick 105, sub-featured healthy snap
    # share, volatile role — a real price on thin commitment.
    primary, trait, also = _verdict(fixture, "Cam Skattebo")
    assert primary == "Steady Piece"
    assert trait == "Uninsulated"
    assert "Uninsulated" in also


def test_kyren_is_not_uninsulated(fixture):
    # Control: a day-3 pick (164) whose featured role insulates him —
    # draft capital alone never earns the trait.
    primary, trait, also = _verdict(fixture, "Kyren Williams")
    assert primary == "Steady Piece"
    assert trait is None
    assert "Uninsulated" not in also


def test_aj_brown_earns_injury_dip(fixture):
    # The pool's one certified crash: -52% in 90d inside a documented
    # spell, no healthy-sample deterioration. His mid-band price with
    # no certifiable trajectory is Roster Depth (v2.5).
    primary, trait, _also = _verdict(fixture, "A.J. Brown")
    assert primary == "Roster Depth"
    assert trait == "Injury Dip"


def test_ollie_gordon_hollow_pop_not_priced_behind(fixture):
    # Production form earned (Due for More in prod_traits) but the
    # price already ran +321%/90d, so the value-side form is NOT
    # earned; the unsupported pop is Hollow.
    feat, _row = fixture["Ollie Gordon II"]
    primary, trait, also = _verdict(fixture, "Ollie Gordon II")
    assert primary == "Next Wave"
    assert trait == "Hollow Pop"
    assert "Priced Behind" not in also
    assert "Due for More" in (feat.get("_prod_traits") or [])


def test_purdy_backed_pop_via_established_level_waiver(fixture):
    # v2.6: the backing count demands trend IMPROVEMENT, but Purdy is
    # an entrenched elite whose level is already the support: healthy
    # production 96th percentile, 96.5% healthy snap share, no
    # measured decline, price +51%/90d not ahead of his production
    # standing. The old level leg missed him because its role
    # component is the season snap-share percentile (49th for a QB
    # who missed one game). The established-level waiver reads him
    # Backed; v2.5 read the same file Hollow.
    primary, trait, also = _verdict(fixture, "Brock Purdy")
    assert primary == "Core Priced"
    assert trait == "Backed Pop"
    assert "Backed Pop" in also
    assert "Hollow Pop" not in also


def test_golden_deteriorating_elite_is_not_waived(fixture):
    # Control for the waiver's NON-DECLINE leg: Golden's healthy
    # production also stands at the elite line (90th percentile) and
    # his role is entrenched, but his healthy efficiency decay is
    # -16, beyond the -10 decline line, so the waiver refuses him.
    # His diagnosis is unchanged from v2.5: he is Backed through the
    # older level leg (production >= 75th pct on a >= 60th-pct role),
    # not through the waiver.
    feat, _row = fixture["Matthew Golden"]
    assert feat["prod_pct_h"] >= 90
    assert feat["eff_decay_h"] <= -10
    primary, trait, also = _verdict(fixture, "Matthew Golden")
    assert primary == "Rising Mid"
    assert trait == "Backed Pop"
    assert "Hollow Pop" not in also


def test_converted_traits_display_value_side_forms(fixture):
    _p, trait, _a = _verdict(fixture, "Michael Wilson")
    assert trait == "Priced Behind"
    _p, trait, _a = _verdict(fixture, "J.J. McCarthy")
    assert trait == "Whipsaw"


def test_expanded_primary_tiers(fixture):
    assert _verdict(fixture, "Jaylen Waddle")[0] == "Fading Asset"
    assert _verdict(fixture, "Chuba Hubbard")[0] == "Rising Mid"
    assert _verdict(fixture, "Jared Goff")[0] == "Bridge"
    assert _verdict(fixture, "Jaxson Dart")[0] == "Stash"
    assert _verdict(fixture, "Alvin Kamara")[0] == "Roster Fringe"
    assert _verdict(fixture, "Cam Skattebo")[0] == "Steady Piece"


def test_qb_fading_stars_via_production_rank_path(fixture):
    # v2.4: a QB's snap share does not fall when his play does, so the
    # Fading Star role leg reads through production rank for QBs.
    assert _verdict(fixture, "Justin Herbert")[0] == "Fading Star"
    assert _verdict(fixture, "Jalen Hurts")[0] == "Fading Star"


def test_trait_precedence_order():
    assert vp is not None  # precedence lives in classify_trait; the
    # fixture verdicts above pin it (Brown: Cliff Edge over every
    # other earned trait; Hubbard: Backed Pop over Set-and-Forget;
    # Skattebo: Uninsulated over Roster Trap).


def _stub_production_inputs(monkeypatch):
    """Isolate build_production_inputs from every production store.

    Population: 1001 is valued in both formats, 1002 only in 1QB
    (absent from the SF map), 1004 only in Superflex (absent from the
    1QB-filtered loader output entirely).

    The current-values loader is stubbed through sys.modules (scoped
    by monkeypatch, auto-undone): the real module imports numpy at
    load, which the lint/unit CI shard does not install, so importing
    it here would fail there even though the loader is never called."""
    import sys
    import types

    import utils.utils as utils_mod

    current = [
        {"id": "1001", "name": "Both Formats RB", "position": "RB",
         "team": "DET", "age": 25.0, "value": 500.0},
        {"id": "1002", "name": "One QB Only QB", "position": "QB",
         "team": "BUF", "age": 28.0, "value": 300.0},
        {"id": "1003", "name": "Pick Asset", "position": "PICK",
         "team": None, "age": None, "value": 100.0},
    ]
    pvh_stub = types.ModuleType("dashboard_services.player_value_history")
    pvh_stub.load_current_values_from_db = lambda: current
    monkeypatch.setitem(sys.modules,
                        "dashboard_services.player_value_history", pvh_stub)
    monkeypatch.setattr(vp, "_sf_current_values", lambda: {
        "1001": {"value_sf": 700.0, "position": "RB", "team": "DET", "age": 25.0},
        "1004": {"value_sf": 900.0, "position": "QB", "team": "NYJ", "age": 24.0},
    })
    monkeypatch.setattr(utils_mod, "load_players_index", lambda: {
        "1004": {"name": "SF Only QB", "team": "NYJ"},
    })
    monkeypatch.setattr(vp, "_current_season", lambda: 2026)
    populations = {}

    def _fake_payload(rows):
        ids = [str(r.get("id")) for r in rows]
        populations.setdefault("calls", []).append(ids)
        return {pid: {"id": pid, "position": None, "ppg": 12.0, "ppg_games": 10}
                for pid in ids}

    monkeypatch.setattr(vp, "_production_payload", _fake_payload)
    monkeypatch.setattr(vp, "_production_raw", lambda pool, seasons: {})
    monkeypatch.setattr(vp, "_production_injury_data",
                        lambda pool, seasons: {"seasons": seasons})
    return populations


def test_pools_are_built_per_format(monkeypatch):
    # Kaedon's ruling: handle SF values too. A player enters a format's
    # pool iff his value in THAT format is > 0, and each pool row
    # carries that format's current value.
    populations = _stub_production_inputs(monkeypatch)
    pools, payloads, _raw, _inj, _seasons = vp.build_production_inputs()
    qb = {r["id"]: r for r in pools["1qb"]}
    sf = {r["id"]: r for r in pools["sf"]}
    assert set(qb) == {"1001", "1002"}
    assert set(sf) == {"1001", "1004"}
    assert qb["1001"]["value"] == 500.0
    assert sf["1001"]["value"] == 700.0
    assert sf["1004"]["value"] == 900.0
    # The SF-only player's identity resolves like the loader's does
    # (players index), and his PPG backfills from the SF payload.
    assert sf["1004"]["name"] == "SF Only QB"
    assert sf["1004"]["ppg"] == 12.0
    # The SF payload population includes the SF-only player; the 1QB
    # payload population is the loader population, unchanged.
    assert "1004" not in populations["calls"][0]
    assert "1004" in populations["calls"][1]
    assert "1004" in payloads["sf"] and "1004" not in payloads["1qb"]


def test_compute_runs_each_format_on_its_own_pool(monkeypatch):
    pools = {"1qb": [{"id": "1002"}], "sf": [{"id": "1004"}]}
    payloads = {"1qb": {"1002": {}}, "sf": {"1004": {}}}
    monkeypatch.setattr(vp, "build_production_inputs",
                        lambda: (pools, payloads, {}, {"seasons": (2025, 2026)},
                                 (2025, 2026)))
    calls = []

    def _fake_run_pool(pool, payload_by_id, raw, inj_data, *, value_key):
        calls.append((pool, payload_by_id, value_key))
        return [], {}, "2026-12-11"

    monkeypatch.setattr(vp, "run_pool", _fake_run_pool)
    out = vp.compute_value_profiles(store=False)
    assert set(out) == {"1qb", "sf"}
    assert calls[0] == (pools["1qb"], payloads["1qb"], "value_1qb")
    assert calls[1] == (pools["sf"], payloads["sf"], "value_sf")


def test_profiles_loader_fails_open(monkeypatch):
    import dashboard_services.db as db

    def _boom():
        raise RuntimeError("no db in test env")

    monkeypatch.setattr(db, "get_conn", _boom)
    vp._PROFILES_CACHE["data"] = None
    vp._PROFILES_CACHE["ts"] = 0.0
    assert vp.get_value_profiles() == {}


class _DictRowCursor:
    """Fake cursor mirroring the real pool: dashboard_services.db builds
    every connection with psycopg's dict_row factory, so fetchall()
    returns a list of DICTS keyed by column name, never tuples. Fakes
    must mirror that shape (AGENTS.md psycopg3 lesson)."""

    def __init__(self, rows):
        self._rows = rows

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, *args, **kwargs):
        pass

    def fetchall(self):
        return list(self._rows)


class _DictRowConn:
    def __init__(self, rows):
        self._rows = rows

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def cursor(self):
        return _DictRowCursor(self._rows)

    def commit(self):
        pass


def test_profiles_loader_reads_dict_rows(monkeypatch):
    # Regression: get_value_profiles() once unpacked each row as a
    # positional tuple. Against dict_row cursors that silently yielded
    # the column NAMES as values, so every real player lookup missed
    # and the live payloads served null profiles for the whole pool
    # even though the table was fully populated. Feed dict rows through
    # the real loader and assert the entries come back populated.
    import dashboard_services.db as db

    rows = [
        # The stored 1qb row deliberately carries the legacy
        # "Cornerstone" string: pre-rename rows stay in the table
        # until the next compute run, and the shared read layer must
        # surface them as "Blue Chip" (asserted below).
        {"player_id": "4242", "format": "1qb",
         "primary_profile": "Cornerstone", "primary_why": "elite and young",
         "trait": "Backed Pop", "trait_why": "pop with support",
         # JSONB can arrive as a raw string on some paths: the loader's
         # string-parse fallback must still apply.
         "also_earned_traits": "[\"Whipsaw\"]", "set_and_forget": True},
        {"player_id": "4242", "format": "sf",
         "primary_profile": "Prime Core", "primary_why": "sf why",
         "trait": None, "trait_why": None,
         "also_earned_traits": [], "set_and_forget": False},
        {"player_id": "7777", "format": "1qb",
         "primary_profile": None, "primary_why": None,
         "trait": None, "trait_why": None,
         "also_earned_traits": [], "set_and_forget": False},
    ]
    monkeypatch.setattr(db, "get_conn", lambda: _DictRowConn(rows))
    vp._PROFILES_CACHE["data"] = None
    vp._PROFILES_CACHE["ts"] = 0.0
    try:
        out = vp.get_value_profiles()
    finally:
        vp._PROFILES_CACHE["data"] = None
        vp._PROFILES_CACHE["ts"] = 0.0
    assert set(out) == {"4242", "7777"}
    one_qb = out["4242"]["1qb"]
    assert one_qb["primary"] == "Blue Chip"
    assert one_qb["primary_why"] == "elite and young"
    assert one_qb["trait"] == "Backed Pop"
    assert one_qb["trait_why"] == "pop with support"
    assert one_qb["also_earned_traits"] == ["Whipsaw"]
    assert one_qb["set_and_forget"] is True
    sf = out["4242"]["sf"]
    assert sf["primary"] == "Prime Core"
    assert sf["trait"] is None
    assert sf["set_and_forget"] is False
    # A stored row with no labels at all still maps to a None entry.
    assert out["7777"] == {"1qb": None, "sf": None}


def test_display_primary_label_maps_only_the_legacy_name():
    # The one shared rename: legacy stored "Cornerstone" displays as
    # "Blue Chip"; every other label (and None) passes through.
    assert vp.display_primary_label("Cornerstone") == "Blue Chip"
    assert vp.display_primary_label("Blue Chip") == "Blue Chip"
    assert vp.display_primary_label("Prime Core") == "Prime Core"
    assert vp.display_primary_label(None) is None


def test_changelog_entry_present():
    from tests.pin_helpers import changelog_entry
    entry = changelog_entry("Value Profiles", tag="feature")
    assert entry is not None


def test_display_hooks_present():
    root = os.path.join(os.path.dirname(__file__), "..")
    # Rankings board: Kaedon ruled the profile label off the rows
    # entirely (the league-players vp_1qb/vp_sf payload fields stay
    # for future surfaces; the board just no longer renders them).
    with open(os.path.join(root, "static", "rankings.js")) as fh:
        rankings_js = fh.read()
    assert "pr-vp-label" not in rankings_js
    assert "vp_1qb" not in rankings_js and "vp_sf" not in rankings_js
    with open(os.path.join(root, "dashboard_services", "pages", "players_page.py")) as fh:
        page = fh.read()
    assert ".pr-vp-label" not in page
    # Player modal (Kaedon unification, 2026-12-17): profiles and
    # categories are the same thing and categories win, so the modal
    # renders a Category row (shared pm-ov-kv grammar, panel class
    # unchanged) from the player-details payload's value_category,
    # the monthly snapshot name, with the trait (a separate
    # descriptor) joined on the SAME line. One category for both
    # formats: no Superflex row. No category, no panel: the modal
    # never falls back to the old profile primaries, whose payload
    # (value_profiles) is no longer read here at all.
    with open(os.path.join(root, "static", "player_modal.js")) as fh:
        modal_js = fh.read()
    assert "value_category" in modal_js and "value_trait" in modal_js
    assert "value_profiles" not in modal_js
    assert "pm-ov-profile" in modal_js and "pm-ov-kv" in modal_js
    assert "<span>Category</span>" in modal_js
    assert "if (!_cat) return '';" in modal_js
    assert "Profile (SF)" not in modal_js and "_sfDiffers" not in modal_js
    assert "pm-vp" not in modal_js
    assert "primary_why" not in modal_js and "trait_why" not in modal_js
    with open(os.path.join(root, "static", "dashboard.css")) as fh:
        css = fh.read()
    assert ".pm-vp" not in css
    assert ".pm-ov-profile" in css
    # standing style rule: no pill radius anywhere in the modal CSS hook
    assert "999px" not in css.split(".pm-ov-profile .pm-ov-kv:first-child")[1].split("}")[0]


# Every label the modal can display (Kaedon unification, 2026-12-17):
# the 12 categories from value_categories.CATEGORY_ORDER and the 9
# traits in classify_trait's displayed precedence. The old profile
# primaries are no longer a display taxonomy. Set-and-Forget is
# earned but never displayed, so it is excluded.
from dashboard_services.value_categories import CATEGORY_ORDER

VP_CATEGORY_LABELS = set(CATEGORY_ORDER)
VP_TRAIT_LABELS = {"Cliff Edge", "Backed Pop", "Hollow Pop",
                   "Injury Dip", "Uninsulated", "TD-Priced",
                   "Priced Behind", "Roster Trap", "Whipsaw"}


def _vp_defs(modal_js):
    import re
    block = modal_js.split("const _VP_DEFS = {", 1)[1].split("};", 1)[0]
    pairs = re.findall(r"'((?:[^'\\]|\\.)*)':\s*'((?:[^'\\]|\\.)*)'", block)
    return {k.replace("\\'", "'"): v.replace("\\'", "'") for k, v in pairs}


def test_profile_tooltip_definitions_cover_every_displayable_label(fixture):
    root = os.path.join(os.path.dirname(__file__), "..")
    with open(os.path.join(root, "static", "player_modal.js")) as fh:
        modal_js = fh.read()
    defs = _vp_defs(modal_js)
    # One static definition per displayable label, no more, no fewer:
    # the 12 categories plus the 9 traits. Old profile primaries
    # (Prime Core, Win-Now Vet, ...) have no definitions anymore
    # because the modal never renders them.
    assert set(defs) == VP_CATEGORY_LABELS | VP_TRAIT_LABELS
    assert "Set-and-Forget" not in defs
    # Every trait the production classifier displays on the fixture
    # pool has a definition (the tooltip can never come up empty for
    # a rendered trait).
    for _name, (_feat, row) in fixture.items():
        label = row["expect_trait"]
        if label:
            assert label in defs, label
    for label, text in defs.items():
        # One short descriptive sentence: market-value framing, no
        # em dashes, no prediction language.
        assert text and len(text) <= 160, label
        assert text.endswith("."), label
        assert "—" not in text, label
        assert " will " not in (" " + text.lower() + " "), label


def test_profile_tooltip_wiring_uses_shared_bubble():
    root = os.path.join(os.path.dirname(__file__), "..")
    with open(os.path.join(root, "static", "player_modal.js")) as fh:
        modal_js = fh.read()
    # Names render as shared [data-tooltip] triggers (the modal's
    # Recent Form / ADP-dot grammar), fed ONLY by the static _VP_DEFS
    # map keyed on the label name: the per-player reason strings are
    # never what the tooltip shows.
    assert "_VP_DEFS[n]" in modal_js
    assert "pm-prof-name" in modal_js
    assert 'data-tooltip="${_pmEsc(_def)}"' in modal_js
    assert 'tabindex="0"' in modal_js
    vp_block = modal_js.split("const _VP_DEFS", 1)[1].split("})();", 1)[0]
    assert "_why" not in vp_block and ".reason" not in vp_block
    # One row only (unification): the category and the trait render
    # through the same _name builder, so both carry the same tooltip
    # behavior by construction.
    assert "[_cat, _trait].filter(Boolean).map(_name)" in modal_js
    with open(os.path.join(root, "static", "dashboard.css")) as fh:
        css = fh.read()
    # Quiet affordance on the tappable names; the bubble itself is the
    # shared .br-tip engine in app.js, not a one-off style here.
    assert ".pm-prof-name[data-tooltip]" in css
    assert ".pm-vp" not in css


def test_profile_panel_styled_and_playoff_always_lands_under_it():
    root = os.path.join(os.path.dirname(__file__), "..")
    with open(os.path.join(root, "static", "player_modal.js")) as fh:
        modal_js = fh.read()
    with open(os.path.join(root, "static", "dashboard.css")) as fh:
        css = fh.read()
    # Styled row (2026-12-17): section-label style row label and a
    # larger heavier value. The shared rail panel treatment itself
    # is untouched for uncolored panels.
    assert ".pm-ov-profile .pm-ov-kv > span {" in css
    assert "text-transform: uppercase; color: var(--text); }" in css
    assert ".pm-ov-profile .pm-ov-kv b { font-size: 15px; font-weight: 800; color: var(--accent); }" in css
    # The name spans carry the generic .pm-ov-kv span muted color, so
    # the accent has to be reasserted on the names themselves.
    assert ".pm-ov-profile .pm-prof-name { color: var(--accent); }" in css
    # Category colors: the panel fills with its primary's category
    # color (one palette shared with the By Category view), text
    # turns white, and the names keep their dotted tooltip underline
    # in white so they stay hoverable on the color.
    assert "const _VP_COLORS = {" in modal_js
    for name, hex_ in {
        "Blue Chip": "#0284c7", "Centerpiece": "#2563eb",
        "On the Rise": "#059669", "Next Wave": "#0891b2",
        "Locked-In Starter": "#122d4b", "Final Window": "#d97706",
        "Fading Star": "#dc2626", "Fading Asset": "#881337",
        "Reliable Depth": "#64748b", "Next Man Up": "#7c3aed",
        "Stash": "#c026d3", "Roster Fringe": "#9ca3af",
    }.items():
        assert f"'{name}': '{hex_}'" in modal_js, name
    assert "pm-ov-profile pm-ov-colored" in modal_js
    assert 'style="--vpc:${_color}"' in modal_js
    assert ".pm-ov-rail .pm-ov-profile.pm-ov-colored { background: var(--vpc); border-color: transparent; }" in css
    assert ".pm-ov-colored .pm-ov-kv b { color: #fff; }" in css
    assert ".pm-ov-colored .pm-prof-name { color: #fff; }" in css
    assert ".pm-ov-colored .pm-prof-name[data-tooltip] { text-decoration-color: rgba(255, 255, 255, 0.75); }" in css
    # Synchronous render: Profile sits above the Playoff card in the rail.
    ov = modal_js[modal_js.find('<div class="pm-ov-rail">'):]
    assert ov.find('${_vpProfile}') < ov.find('${playoffCard}')
    # Deferred render: when the playoff SoS arrives after first paint,
    # the card inserts directly AFTER the Profile panel, never at the
    # top of the rail, so the Profile/Playoff order is identical on
    # both paths. The afterbegin fallback remains only for players
    # with no Profile panel.
    patch = modal_js[modal_js.find("function _pmPatchDeferred"):]
    patch = patch[:patch.find("Metrics tab eligibility")]
    assert "_profEl.insertAdjacentHTML('afterend', _pcHtml)" in patch
    assert "_railEl.insertAdjacentHTML('afterbegin', _pcHtml)" in patch
    assert patch.find("_profEl.insertAdjacentHTML('afterend'") < patch.find(
        "_railEl.insertAdjacentHTML('afterbegin'")


# --------------------------------------- role quality on the healthy
# sample (Dec 2026): the season share aggregates dilute every share
# by games missed, so roleq taxed availability at every position.
# composites now percentiles the healthy-sample values (roleq_h,
# built in build_features from the weekly rows), and reads a QB's
# snap share raw -- the share IS the role quality on a 0-100 scale
# for a position where every starter sits at 0.95-1.00 -- shrunk
# toward neutral by healthy opportunity volume like eff_pct.

def _synth_feat(name, position, **kw):
    f = {"id": name, "name": name, "position": position, "team": "NE",
         "age": 25.0, "value": 100.0, "pri_season": 2025,
         "cur_season": 2026, "tm": {}, "uay_g": None,
         "season_opp": None, "season_opp_h": None,
         "fam_h": {2025: {}, 2026: {}}, "games": None,
         "games_raw": None, "ppg_cur_raw": None, "ppg_cur_h": None,
         "recent_cur_raw": None, "recent_cur_h": None,
         "vol180": None, "chg90": None, "xfp_g": None,
         "snap_h": None, "roleq_h": {}, "ppg_pri_h": None}
    f.update(kw)
    return f


def test_qb_roleq_reads_the_healthy_share_not_the_season_percentile():
    # The Maye shape: an entrenched starter whose season snap share
    # (0.879, the 38th percentile) taxes his 4 missed games. His
    # healthy share is 95.8; shrunk by his healthy volume
    # (350 / (350 + 200)) the role reads ~79, not 38.
    maye = _synth_feat("Maye", "QB", snap_h=95.8, season_opp_h=350)
    maye["tm"][("snap_share", 2026)] = 0.879
    maye["tm"][("snap_share", 2026, "pct")] = 38.0
    # A timeshare QB: half the snaps when he plays reads ~53.
    share = _synth_feat("Share", "QB", snap_h=55.0, season_opp_h=300)
    # A one-game cameo at a perfect share is shrunk toward neutral:
    # the share is real but the sample is one game.
    cameo = _synth_feat("Cameo", "QB", snap_h=100.0, season_opp_h=35)
    feats = {f["name"]: f for f in (maye, share, cameo)}
    vp.composites(feats)
    assert maye["roleq_pct"] == pytest.approx(50 + 45.8 * 350 / 550, abs=0.2)
    assert share["roleq_pct"] == pytest.approx(53.0, abs=0.2)
    assert cameo["roleq_pct"] < 60
    assert maye["roleq_pct"] > cameo["roleq_pct"]


def test_roleq_percentiles_the_healthy_share_not_the_season_aggregate():
    # The Adams shape: season target_share 11.2% (his total over
    # EVERY team game) percentiled at 20, while his share in the
    # weeks he played is ~24%. The healthy percentile decides.
    def wr(name, healthy, season_pct):
        f = _synth_feat(name, "WR", roleq_h={"target_share": healthy})
        f["tm"][("target_share", 2026)] = 0.11
        f["tm"][("target_share", 2026, "pct")] = season_pct
        return f
    a = wr("A", 24.0, 20.0)   # diluted season read, elite healthy share
    b = wr("B", 10.0, 95.0)   # flattering season read, thin healthy share
    c = wr("C", 17.0, 50.0)
    feats = {f["name"]: f for f in (a, b, c)}
    vp.composites(feats)
    # Healthy values 24 / 10 / 17 percentile to 83.3 / 16.7 / 50.
    assert a["roleq_pct"] == pytest.approx(83.3, abs=0.2)
    assert b["roleq_pct"] == pytest.approx(16.7, abs=0.2)
    assert c["roleq_pct"] == pytest.approx(50.0, abs=0.2)
