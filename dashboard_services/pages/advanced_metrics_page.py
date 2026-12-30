"""
Advanced Metrics leaderboard page.

Pick an advanced metric (e.g. yards/carry) and see every player ranked at that
metric in a sortable, searchable table with a relative bar. The position filter
auto-narrows to the positions where the metric is meaningful (with manual
override). Data comes from /api/advanced-metrics/leaderboard. The page is free.
"""
import json
from html import escape as _esc
from typing import Optional


# Presets are data, rather than UI behaviour.  Keeping this metadata in Python
# makes it possible to validate every key against LEADERBOARD_METRICS and gives
# the client one authoritative definition for ordering, position and sorting.
# ``samples`` uses canonical identities (not labels), which is also what the
# table/export column builder uses for de-duplication.
ADVANCED_METRIC_PRESETS = {
    "rushing": {"label": "Rushing", "description": "Rushing workload and per-attempt efficiency.", "position": None, "primary": "rushing_epa_per_att", "metrics": ["rushing_epa_per_att", "carries_per_game", "yards_per_carry", "ngs_rush_yards_over_expected_per_att", "rushing_success_rate", "breakaway_percentage", "rz_opp_share"], "sort": "desc", "samples": ["games", "carries"]},
    "receiving": {"label": "Receiving", "description": "Receiving opportunity and target efficiency.", "position": None, "primary": "target_share", "metrics": ["target_share", "targets_per_snap", "receptions_per_game", "yards_per_target", "receiving_epa_per_target", "avg_depth_of_target", "ngs_avg_yac_above_expectation", "rz_target_share"], "sort": "desc", "samples": ["games", "targets", "receptions"]},
    "passing": {"label": "Passing", "description": "Passing efficiency per dropback and attempt.", "position": "QB", "primary": "epa_per_play", "metrics": ["epa_per_play", "cpoe", "success_rate", "explosive_pass_rate", "sack_rate", "td_rate", "int_rate"], "sort": "desc", "samples": ["games", "attempts", "dropbacks"]},
    "rb": {"label": "RB", "description": "Running back opportunity and production.", "position": "RB", "primary": "opportunity_share", "metrics": ["opportunity_share", "carries_per_game", "target_share", "rz_opp_share", "goalline_share", "short_yardage_share", "third_down_share", "early_down_share", "two_minute_share", "ngs_rush_yards_over_expected_per_att", "yards_per_touch", "pts_per_snap", "yards_per_snap", "total_tds_per_game"], "sort": "desc", "samples": ["games", "carries", "targets", "receptions"]},
    "wr": {"label": "WR", "description": "Wide receiver opportunity and target efficiency.", "position": "WR", "primary": "target_share", "metrics": ["target_share", "targets_per_snap", "pts_per_snap", "yards_per_snap", "air_yards_share", "avg_depth_of_target", "yards_per_target", "receiving_epa_per_target", "rz_target_share", "fpts_per_target"], "sort": "desc", "samples": ["games", "targets", "receptions"]},
    "te": {"label": "TE", "description": "Tight end opportunity and target efficiency.", "position": "TE", "primary": "target_share", "metrics": ["target_share", "targets_per_snap", "pts_per_snap", "yards_per_snap", "receptions_per_game", "rz_target_share", "yards_per_target", "receiving_epa_per_target", "ngs_avg_yac_above_expectation", "fpts_per_target"], "sort": "desc", "samples": ["games", "targets", "receptions"]},
    "qb": {"label": "QB", "description": "Quarterback passing efficiency and dual-threat production.", "position": "QB", "primary": "epa_per_play", "metrics": ["epa_per_play", "cpoe", "pass_tds_per_game", "rush_yards_per_game", "scramble_rate", "sack_rate", "int_rate"], "sort": "desc", "samples": ["games", "attempts", "dropbacks", "carries"]},
    "general": {"label": "General / Opportunity", "description": "Cross-position opportunity and red-zone workload.", "position": None, "primary": "opportunity_share", "metrics": ["opportunity_share", "snap_share", "pts_per_snap", "yards_per_snap", "carries_per_game", "target_share", "air_yards_share", "rz_opp_share", "rz_target_share"], "sort": "desc", "samples": ["games", "carries", "targets"]},
    "expected": {"label": "Expected Points", "description": "Opportunity-based expected PPR production and efficiency vs. expectation; FPOE is not a promise of future points.", "position": None, "primary": "expected_ppr_per_game", "metrics": ["expected_ppr_per_game", "ppr_over_expected_per_game", "xfp_trend", "opportunity_share", "target_share", "rz_opp_share", "total_tds_per_game"], "sort": "desc", "samples": ["games"]},
    "receiving_profile": {"label": "Receiving Profile", "description": "Target shape, alignment context, and after-catch performance.", "position": None, "primary": "target_share", "metrics": ["target_share", "avg_depth_of_target", "air_yards_share", "ngs_avg_cushion", "ngs_avg_separation", "yards_after_catch_per_reception", "ngs_avg_yac_above_expectation"], "sort": "desc", "samples": ["games", "targets", "receptions"]},
    "target_quality": {"label": "Target Quality", "description": "How catchable a receiver's targets are: throw quality, contested and deep looks, end-zone and screen usage.", "position": None, "primary": "uncatchable_tgt_rate", "metrics": ["uncatchable_tgt_rate", "contested_target_rate", "qb_rating_when_targeted", "deep_target_rate", "end_zone_target_rate", "screen_target_rate", "first_read_tgt_pct", "designed_tgt_pct", "first_read_share"], "sort": "asc", "samples": ["games", "targets", "receptions"]},
    "td_regression": {"label": "TD Regression", "description": "Touchdowns vs. expectation: who is running hot or cold on TD luck, and the goal-line role behind it.", "position": None, "primary": "td_over_expected", "metrics": ["td_over_expected", "xtd_per_game", "td_share", "goal_line_opp_share", "first_downs_per_game"], "sort": "desc", "samples": ["games"]},
    "qb_charting": {"label": "QB Charting", "description": "Quarterback decision-making and scheme, per FTN charting: first-read reliance, adjusted completion, turnover-worthy throws, play-action, blitz and out-of-pocket rates.", "position": "QB", "primary": "first_read_pct", "metrics": ["first_read_pct", "adjusted_completion_rate", "turnover_worthy_rate", "play_action_rate", "blitz_rate_faced", "out_of_pocket_rate"], "sort": "desc", "samples": ["games", "attempts", "dropbacks"]},
    # --- Decision presets: organized by the question being answered, not the
    # metric taxonomy. "kind": "decision" puts them in their own picker group
    # and drives the preset-pill row above the table. ---
    "key_metrics": {"label": "Key Metrics", "kind": "decision", "tagline": "The metrics that actually predict fantasy points.", "description": "The predictive core: expected points, efficiency vs. expectation, and the opportunity signals that stick week to week. This is the default landing view.", "position": None, "primary": "expected_ppr_per_game", "metrics": ["expected_ppr_per_game", "ppr_over_expected_per_game", "opportunity_share", "target_share", "air_yards_share", "snap_share", "rz_opp_share", "opportunity_trend", "xfp_trend"], "sort": "desc", "samples": ["games"]},
    "start_sit": {"label": "Start / Sit", "kind": "decision", "tagline": "Set your lineup with confidence.", "description": "Role first (expected PPR), then TD equity (red-zone usage), then week-to-week reliability (bust rate, consistency) and matchup ease.", "position": None, "primary": "expected_ppr_per_game", "metrics": ["expected_ppr_per_game", "ppr_over_expected_per_game", "opportunity_share", "snap_share", "rz_opp_share", "rz_target_share", "schedule_ease", "bust_rate", "fp_cv"], "sort": "desc", "samples": ["games"]},
    "buy_low_sell_high": {"label": "Buy Low / Sell High", "kind": "decision", "tagline": "Find mispriced players before your league does.", "description": "Sorts by PPR over expected, ascending: the most negative names are the buy-low list (role is real, production hasn't caught up); flip the sort for the sell-high list.", "position": None, "primary": "ppr_over_expected_per_game", "metrics": ["ppr_over_expected_per_game", "expected_ppr_per_game", "target_share", "air_yards_share", "opportunity_trend", "xfp_trend"], "sort": "asc", "samples": ["games"]},
    "waiver_wire": {"label": "Waiver Wire", "kind": "decision", "tagline": "Who's earning a role worth adding?", "description": "Sorted by usage trend: players whose opportunity is growing fastest, with the snap/target/carry volume to back it up.", "position": None, "primary": "opportunity_trend", "metrics": ["opportunity_trend", "snap_share", "target_share", "carries_per_game", "expected_ppr_per_game", "rz_opp_share"], "sort": "desc", "samples": ["games"]},
    "breakout_check": {"label": "Is This Breakout Real?", "kind": "decision", "tagline": "Separate role growth from hot streaks.", "description": "Role growing + efficient = real. Role flat + way over expected = regression candidate. Sorted by the Breakout Score, a 0-100 blend of xFP trend, usage trend, and efficiency over expectation.", "position": None, "primary": "breakout_trend_score", "metrics": ["breakout_trend_score", "xfp_trend", "opportunity_trend", "snap_share", "ppr_over_expected_per_game", "target_share", "air_yards_share"], "sort": "desc", "samples": ["games"]},
    "ceiling_dfs": {"label": "Ceiling / DFS", "kind": "decision", "tagline": "Who can win you a week?", "description": "Sorted by boom rate: players with the per-target, per-touch, and breakaway efficiency to post a slate-breaking score.", "position": None, "primary": "boom_rate", "metrics": ["boom_rate", "expected_ppr_per_game", "fp_cv", "fpts_per_target", "yards_per_touch", "breakaway_percentage"], "sort": "desc", "samples": ["games"]},
}


# Gold lock icon for PRO-locked UI (decision pills, etc.). Theme-colored like
# the PRO badge; no emoji. Inherits gold via .am-lock-ico.
_LOCK_SVG_HTML = (
    '<span class="am-lock-ico" aria-hidden="true">'
    '<svg width="12" height="12" viewBox="0 0 12 12" fill="none">'
    '<rect x="2.5" y="5.5" width="7" height="5" rx="1.2" fill="currentColor"/>'
    '<path d="M4 5.5V4a2 2 0 0 1 4 0v1.5" stroke="currentColor" '
    'stroke-width="1.6" stroke-linecap="round"/>'
    "</svg></span>"
)


def build_metrics_seo_section(rows: list | None = None,
                              season: int | None = None) -> str:
    """Server-rendered content below the Advanced Metrics board.

    The board itself is client-driven (its rows load from the
    leaderboard API), so a crawler used to receive the page as an
    empty table plus a glossary modal (AdSense audit, 2026-12-24).
    This section fixes that in the served HTML: a real top-25 snapshot
    of the board's default metric (Expected FPTS/G, the Key Metrics
    preset's primary) built from the same get_metric_leaderboard data
    the API serves, plus the explainer prose on what the metrics mean
    and how to use them. Rows are the caller's real leaderboard rows;
    when no rows are available the table is omitted entirely rather
    than rendered empty, and the prose still serves. Placed below the
    board by the route, never above it. No em dashes (site rule).

    Defensive filter: a row whose player never resolved to a real name
    (the leaderboard's unresolved rows used to render as "Unknown" and
    topped this snapshot with impossible values on 2026-12-25), or
    whose season does not match the snapshot's season, is dropped here
    even if a caller passes one through.
    """
    def _usable(r) -> bool:
        if not isinstance(r, dict):
            return False
        name = str(r.get("name") or "").strip()
        if not name or name.lower() == "unknown":
            return False
        if season is not None and r.get("season") is not None:
            try:
                if int(r["season"]) != int(season):
                    return False
            except (TypeError, ValueError):
                return False
        return True

    rows = [r for r in (rows or []) if _usable(r)]
    table_html = ""
    if rows:
        trs = ""
        for i, r in enumerate(rows[:25], 1):
            try:
                val = f"{float(r.get('value')):.2f}"
            except (TypeError, ValueError):
                val = ""
            games = r.get("games")
            games_txt = "" if games is None else _esc(str(games))
            trs += (
                f"<tr><td>{i}</td>"
                f"<td>{_esc(str(r.get('name')))}</td>"
                f"<td>{_esc(str(r.get('position') or ''))}</td>"
                f"<td>{_esc(str(r.get('team') or ''))}</td>"
                f"<td>{games_txt}</td><td>{val}</td></tr>"
            )
        season_txt = f" ({int(season)})" if season else ""
        table_html = f"""
    <h3 style="margin:16px 0 6px;">Expected points per game leaders{season_txt}</h3>
    <div class="am-ssr-table-wrap">
      <table class="am-ssr-table">
        <thead><tr><th>#</th><th>Player</th><th>Pos</th><th>Team</th><th>G</th><th>Expected FPTS/G</th></tr></thead>
        <tbody>{trs}</tbody>
      </table>
    </div>
    <p style="color:var(--text-muted);line-height:1.7;">
      This snapshot is the board's default view in plain form. Open the board
      above to change the metric, filter by position, or narrow the week range.
    </p>"""
    return f"""
<section class="card central" id="metricsAbout" style="max-width:1180px;margin-top:14px;">
  <div style="padding:6px 4px;">
    <h2 style="margin:0 0 8px;">What these advanced metrics mean</h2>
    <p style="color:var(--text-muted);line-height:1.7;">
      Fantasy points are an outcome. The metrics on this board measure the
      inputs that produce them, because the inputs repeat more reliably than
      the outcomes do. Opportunity metrics count the work a player is given:
      snap share, target share, carries, and the red zone share of his team's
      chances near the goal line. Efficiency metrics measure what he does with
      that work: yards per target, expected points added per play, and yards
      after the catch against expectation. Expected points tie the two
      together, pricing every target and carry by where it happened on the
      field, so a player can be compared with the points his role should have
      produced, not only the points it did produce.
    </p>
    <p style="color:var(--text-muted);line-height:1.7;">
      That comparison is the most useful read on the page. A player scoring
      well below his expected points on a large, stable role is usually
      unlucky, not bad: the work is real and the finishing has lagged, which
      makes him a buy in dynasty and a hold in redraft. A player scoring far
      above expectation on a thin role is living on touchdowns and long plays,
      and his line is the one most likely to fall back. Neither signal is a
      verdict by itself. Sample size is the guardrail: a share built on three
      games is a rumor, the same share over ten games is a job, which is why
      the board carries minimum volume filters and why the decision presets
      group metrics by the question they answer, start or sit, buy low or
      sell high, waiver adds, and whether a breakout is real.
    </p>
    <p style="color:var(--text-muted);line-height:1.7;">
      Use the board in that order: role first, efficiency second, box score
      last. The
      <a href="/guides/reading-advanced-metrics">reading advanced metrics guide</a>
      walks through each metric family in plain language, and the
      <a href="/guides/usage-over-box-score">usage over box score guide</a>
      shows how to act when the two disagree.
    </p>
    {table_html}
  </div>
</section>
"""


def build_advanced_metrics_body(
        has_premium: bool,
        metrics_spec: dict,
        league_id: Optional[str] = None,
        season: Optional[int] = None,
        platform: Optional[str] = None,
        is_guest: bool = False,
) -> str:
    from data_building.advanced_metrics import (
        get_available_seasons, get_available_weeks_by_season, _WEEKLY_METRICS,
        ADV_WEEKLY_METRIC_KEYS, adv_weekly_vol_spec,
        PREMIUM_METRICS, premium_metrics_exposed, PRO_METRICS,
        LEADERBOARD_METRICS, SITUATIONAL_METRICS, COMPOSITE_RANGE_METRICS,
    )
    _hide_premium = not premium_metrics_exposed()
    # Decision presets whose primary metric is PRO-gated (the four advanced
    # decision presets). Non-PRO users see them locked; tapping opens the
    # paywall instead of loading the view. Key Metrics and Start / Sit stay
    # free: their primary (expected_ppr_per_game) is free.
    _pro_presets = [
        key for key, p in ADVANCED_METRIC_PRESETS.items()
        if p.get("kind") == "decision" and p.get("primary") in PRO_METRICS
    ]
    # Public-safe "what am I missing" copy for the PRO-gated metrics and the
    # locked decision presets: names plus a one-line why-it-matters. Shipped
    # to every client (names/descriptions only, never values) so a free user
    # tapping a lock sees the metric name and why it matters instead of a
    # generic paywall headline. No em dashes in UI copy (house style).
    _PRO_METRIC_WHY = {
        "ppr_over_expected_per_game": "Shows whether a player's points came from efficiency or just volume. Negative FPOE flags buy-low targets whose role is better than their box score.",
        "half_ppr_over_expected_per_game": "The efficiency-vs-expectation read, tuned for half-PPR scoring.",
        "standard_over_expected_per_game": "The efficiency-vs-expectation read, tuned for non-PPR scoring.",
        "wopr": "Target share plus air-yards share in one number. One of the stickiest predictors of WR fantasy value.",
        "opportunity_trend": "Whether the player's role is growing or shrinking over the last 3 weeks. Catches breakouts and benchings before the box score does.",
        "xfp_trend": "Whether the quality of the player's opportunity is trending up. Separates real role growth from one hot week.",
        "breakout_trend_score": "xFP trend, usage trend, and points over expectation blended into one 0-100 score. The sort for the Is This Breakout Real? board.",
        "fp_cv": "How steady the weekly scoring is. Low CV means set-and-forget starters; high CV means boom-or-bust.",
        "role_score": "One composite of target, carry, and red-zone share. The backbone of breakout detection.",
        "target_quality_score": "Rates the quality of a receiver's targets, not just the count. Separates target hogs from efficient ones.",
        "vorp": "Season points above a replacement-level starter, sized to your league. The single best 'how valuable is this player' number.",
        "war": "Translates VORP into wins. Tells you how many standings spots a player is actually worth.",
    }
    _pro_metric_info = {
        key: {
            "label": (LEADERBOARD_METRICS.get(key) or {}).get("label") or key,
            "why": _PRO_METRIC_WHY.get(key) or "A PRO intelligence metric.",
        }
        for key in PRO_METRICS
    }
    _pro_preset_info = {
        key: {
            "label": ADVANCED_METRIC_PRESETS[key]["label"],
            "tagline": ADVANCED_METRIC_PRESETS[key].get("tagline") or "",
        }
        for key in _pro_presets
    }
    # Public metrics also live in this table; season discovery must not depend
    # on PFF entitlement (otherwise a newly ingested season such as 2026 is
    # hidden from the selector for ordinary users).
    available_seasons: list = get_available_seasons()
    # Week-filterable metrics: usage-derived (_WEEKLY_METRICS), the
    # NGS/FTN/EPA metrics that have a per-week store (ADV_WEEKLY_METRIC_KEYS),
    # and the situational RB shares computed from play-by-play ranges.
    weekly_metric_keys: list = sorted(
        set(_WEEKLY_METRICS.keys()) | set(ADV_WEEKLY_METRIC_KEYS)
        | set(SITUATIONAL_METRICS) | set(COMPOSITE_RANGE_METRICS))
    # weeklyVol: per-metric min filter spec for when week-range mode is active
    _weekly_vol_map: dict = {
        k: {"label": v["min_label"], "opts": v["min_opts"]}
        for k, v in _WEEKLY_METRICS.items()
        if v.get("min_opts")
    }
    for _k in ADV_WEEKLY_METRIC_KEYS:
        _vs = adv_weekly_vol_spec(_k)
        if _vs:
            _weekly_vol_map[_k] = _vs
    # Group metrics into <optgroup>s by category (General / Passing / Rushing / Receiving).
    _CAT_ORDER = ["Value", "General", "Passing", "Rushing", "Receiving"]
    groups: dict = {}
    for key, spec in metrics_spec.items():
        if spec.get("hidden"):
            continue
        if _hide_premium and key in PREMIUM_METRICS:
            continue  # don't offer premium (PFF) metrics on the public site
        if not has_premium and key in PRO_METRICS:
            continue  # PRO intelligence metrics stay out of the free picker
        cat = spec.get("category", "Other")
        groups.setdefault(cat, []).append((key, spec["label"]))

    def _group_key(cat):
        try:
            return _CAT_ORDER.index(cat)
        except ValueError:
            return len(_CAT_ORDER)

    preset_optgroup = '<optgroup label="Decisions">' + "".join(
        f'<option value="__preset__{key}">{_esc(p["label"])}</option>'
        for key, p in ADVANCED_METRIC_PRESETS.items() if p.get("kind") == "decision"
    ) + '</optgroup><optgroup label="Metric Sets">' + "".join(
        f'<option value="__preset__{key}">{_esc(p["label"])} Set</option>'
        for key, p in ADVANCED_METRIC_PRESETS.items() if p.get("kind") != "decision"
    ) + '</optgroup>'
    metric_options = preset_optgroup + "\n" + "\n".join(
        '<optgroup label="{label}">{cat_preset}{opts}</optgroup>'.format(
            label=cat,
            cat_preset='',
            opts="".join(
                f'<option value="{k}"{" selected" if k == "opportunity_share" else ""}>{lbl}</option>'
                for k, lbl in groups[cat]
            ),
        )
        for cat in sorted(groups, key=_group_key)
    )

    def _min_vol_cfg(spec: dict) -> Optional[dict]:
        mv = spec.get("min_vol")
        if not mv:
            return None
        # One is always selectable for explicit Week 1/small-sample analysis.
        return {"label": mv["label"], "opts": sorted(set([1, *mv["opts"]]))}

    # Glossary: every metric grouped by category (same order as the dropdown).
    # PRO-gated metrics carry the PRO badge.
    _legend_sections = []
    for cat in sorted(groups, key=_group_key):
        _rows = "".join(
            '<div class="am-legend-row">'
            '<div class="am-legend-name">{label}{pro}</div>'
            '<div class="am-legend-desc">{desc}</div>'
            '</div>'.format(
                label=_esc(metrics_spec[k]["label"]),
                pro=' <span class="nav-pro-badge">PRO</span>' if k in PRO_METRICS else "",
                desc=_esc(metrics_spec[k].get("desc") or "No description available."),
            )
            for k, _lbl in groups[cat]
        )
        _legend_sections.append(
            '<div class="am-legend-group">'
            '<div class="am-legend-grouphead">{head}</div>{rows}</div>'.format(
                head=_esc(cat), rows=_rows,
            )
        )
    legend_html = "".join(_legend_sections)

    # Week availability is the union of both weekly stores, per season.
    _weeks_by_season = get_available_weeks_by_season()

    cfg = json.dumps({
        "hasPremium": bool(has_premium),
        "proMetricInfo": _pro_metric_info,
        "proPresetInfo": _pro_preset_info,
        "leagueId": league_id or "",
        "platform": platform or "sleeper",
        "seasons": available_seasons,
        "availableWeeksBySeason": _weeks_by_season,
        "presets": ADVANCED_METRIC_PRESETS,
        "proPresets": _pro_presets,
        "weeklyMetrics": weekly_metric_keys,
        "metrics": {
            key: {
                "label": spec["label"],
                "positions": spec["positions"],
                "category": spec.get("category", "Other"),
                "lowerBetter": bool(spec.get("lower_better")),
                "efficiency": bool(spec.get("efficiency")),
                "pct": bool(spec.get("pct")),
                "pctFrac": bool(spec.get("pct_frac")),
                "desc": spec.get("desc", ""),
                "pro": key in PRO_METRICS,
                "minVol": _min_vol_cfg(spec),
                "weeklyCapable": key in weekly_metric_keys,
                "weeklyVol": _weekly_vol_map.get(key) or None,
                "subcategory": spec.get("subcategory", ""),
                "sample": (
                    # Denominator first: a rate reads next to the volume it
                    # divides by. Per-snap rates sit beside Snaps, not the
                    # numerator the category rules below would pick (targets
                    # for Receiving, carries for Rushing).
                    "snaps" if "per_snap" in key
                    else "touches" if key == "touches_per_game"
                    # First Down Rate divides by targets + carries, so both
                    # component counts are its context (a list sample).
                    else ["targets", "carries"] if key == "first_down_rate"
                    else "dropbacks" if key in {"epa_per_play", "cpoe", "success_rate", "sack_rate", "scramble_rate", "qb_hit_rate"}
                    else "attempts" if spec.get("category") == "Passing"
                    else "carries" if spec.get("category") == "Rushing" and key != "total_carries"
                    else "receptions" if key in {"yards_after_catch_per_reception", "ngs_avg_yac", "ngs_avg_expected_yac", "ngs_avg_yac_above_expectation"}
                    else "targets" if spec.get("category") == "Receiving" and key != "total_targets"
                    else "games"
                ),
            }
            for key, spec in metrics_spec.items()
            if not spec.get("hidden")
               and not (_hide_premium and key in PREMIUM_METRICS)
               and not (not has_premium and key in PRO_METRICS)
        },
    })

    # available_seasons only contains seasons with real data, so [0] is always right.
    if season and season in available_seasons:
        _default_season = season
    else:
        _default_season = available_seasons[0] if available_seasons else None

    season_options = "".join(
        f'<option value="{s}"{"selected" if s == _default_season else ""}>{s}</option>'
        for s in available_seasons
    ) or '<option value="">No data</option>'

    # Decision pills: one per decision preset, in dict order (Key Metrics first).
    # PRO presets render locked for non-PRO users; tapping opens the paywall.
    def _pill_html(key, p):
        locked = (not has_premium) and key in _pro_presets
        cls = "am-pill am-pill-locked" if locked else "am-pill"
        lock = " " + _LOCK_SVG_HTML if locked else ""
        return (
            '<button type="button" class="{cls}" role="tab" data-preset="{key}"'
            ' data-locked="{locked}" title="{tag}">{label}{lock}</button>'
        ).format(
            cls=cls, key=key, locked="1" if locked else "0",
            tag=_esc(p.get("tagline") or p.get("description") or p["label"]),
            label=_esc(p["label"]), lock=lock,
        )
    decision_pills = "".join(
        _pill_html(key, p)
        for key, p in ADVANCED_METRIC_PRESETS.items() if p.get("kind") == "decision"
    )
    # "All metrics" restores the classic browse-everything view.
    decision_pills += '<button type="button" class="am-pill am-pill-all" data-preset="" title="Browse all metrics by category">All metrics</button>'

    # Custom metric sets (saved to localStorage) are a signed-in perk: guests
    # get no dropdown, no Save/Delete buttons.
    _custom_sets_html = (
        '<select id="amSavedSet" class="am-select" title="Saved metric sets" style="max-width:150px"><option value="">Custom sets…</option></select>\n'
        '          <span id="amActiveSet" class="am-ctrl-label" title="Active metric set">Custom</span>\n'
        '          <button id="amSaveSetBtn" type="button" class="am-add-stat-btn" title="Save or update a named custom set">Save set</button>\n'
        '          <button id="amDeleteSetBtn" type="button" class="am-add-stat-btn am-clear-btn" title="Delete the selected custom set">Delete</button>'
        if not is_guest else ""
    )

    html = """
    <div class="card central">
      <div class="am-cmd-shell">
      <!-- Command bar: slim sticky strip. Search, filters, and the overflow
           menu live here; secondary controls collapse into the filter sheet. -->
      <div class="am-cmdbar" id="amCmdBar">
        <h1 class="am-cmd-title">Advanced Metrics</h1>
        <div class="am-cmd-actions">
          <div class="nav-search-wrapper am-search-expand" id="amSearchExpand">
            <div class="nav-search-inner am-search-inner" id="amSearchInner">
              <svg class="nav-search-icon" width="18" height="18" viewBox="0 0 16 16" fill="none" aria-hidden="true"><circle cx="7" cy="7" r="5" stroke="currentColor" stroke-width="1.6"/><path d="M11 11l3 3" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg>
              <input id="amSearch" type="text" autocomplete="off" spellcheck="false" placeholder="Search players…" class="nav-search-input am-search-input" aria-label="Search players">
              <button type="button" class="nav-search-clear" id="amSearchClear" aria-label="Clear search">×</button>
            </div>
          </div>
          <button id="amGraphBtn" type="button" class="am-cmd-btn" aria-label="Graph Metrics" title="Graph Metrics" onclick="amOpenGraph()">
            <svg width="14" height="14" viewBox="0 0 14 14" fill="none" style="flex-shrink:0"><path d="M2 2v10h10" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/><circle cx="5" cy="9" r="1.3" fill="currentColor"/><circle cx="8" cy="5.5" r="1.3" fill="currentColor"/><circle cx="11" cy="7.5" r="1.3" fill="currentColor"/></svg>
          </button>
          <button id="amFilterToggle" type="button" class="am-cmd-btn" aria-label="Filters" aria-expanded="false" title="Filters">
            <svg width="16" height="16" viewBox="0 0 16 16" fill="none" style="flex-shrink:0"><path d="M2 3.5h12l-4.6 5.4v4.1l-2.8 1.5V8.9L2 3.5z" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/></svg>
            <span id="amFilterBadge" class="am-filter-badge" hidden></span>
          </button>
          <button id="amMoreToggle" type="button" class="am-cmd-btn" aria-label="More actions" aria-expanded="false" aria-haspopup="menu" title="More actions">
            <svg width="16" height="16" viewBox="0 0 16 16" fill="none" style="flex-shrink:0"><circle cx="3.5" cy="8" r="1.4" fill="currentColor"/><circle cx="8" cy="8" r="1.4" fill="currentColor"/><circle cx="12.5" cy="8" r="1.4" fill="currentColor"/></svg>
          </button>
        </div>
        <div id="amMoreMenu" class="am-more-menu" role="menu" hidden>
          <button id="amLegendBtn" type="button" class="am-legend-btn" role="menuitem" title="Metric glossary"
            onclick="document.getElementById('amLegendModal').style.display='flex'">
            <svg width="14" height="14" viewBox="0 0 14 14" fill="none" style="flex-shrink:0"><circle cx="7" cy="7" r="6" stroke="currentColor" stroke-width="1.5"/><path d="M7 6.5v3M7 4.5h.01" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg>
            <span class="am-legend-btn-label">Metric Glossary</span>
          </button>
          <button id="amExportBtn" type="button" class="am-legend-btn" role="menuitem" title="Download the current filtered view as a CSV">
            <svg width="14" height="14" viewBox="0 0 14 14" fill="none" style="flex-shrink:0"><path d="M7 1.5v7m0 0 2.3-2.3M7 8.5 4.7 6.2M2.5 10v1.5a1 1 0 0 0 1 1h7a1 1 0 0 0 1-1V10" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>
            <span class="am-legend-btn-label">CSV</span>
          </button>
        </div>
      </div>

        <!-- Filter sheet: every secondary control, grouped. Bottom sheet on
             mobile, anchored panel on desktop. Toggled by amToggleSheet(). -->
        <div id="amSheetBackdrop" class="am-sheet-backdrop" hidden></div>
        <div id="amFilterSheet" class="am-filter-sheet" role="dialog" aria-label="Filters" hidden>
          <div class="am-sheet-head">
            <span class="am-sheet-title">Filters</span>
            <button id="amSheetClose" type="button" class="am-cmd-btn" aria-label="Close filters" title="Close filters">
              <svg width="14" height="14" viewBox="0 0 14 14" fill="none"><path d="M3 3l8 8M11 3l-8 8" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg>
            </button>
          </div>
          <div class="am-sheet-body">
            <section class="am-sheet-sec" aria-label="Time">
              <h4 class="am-sheet-sec-title">Time</h4>
              <div class="am-season-row">
                <div class="am-season-multi" id="amSeasonMulti">
                  <button type="button" class="am-select am-season-select am-season-btn" id="amSeasonBtn"
                    aria-haspopup="listbox" aria-expanded="false" aria-label="Select seasons">
                    <span id="amSeasonBtnLabel"></span>
                    <i class="fa-solid fa-chevron-down am-metric-chevron"></i>
                  </button>
                  <div class="am-season-menu" id="amSeasonMenu" role="listbox" aria-multiselectable="true" style="display:none;"></div>
                </div>
                <div id="amCombineToggle" class="otc-day-filters am-combine-toggle" style="display:none;" title="Each year keeps one row per player-season. Combine merges selected years into one row per player.">
                  <button type="button" class="otc-day-filter am-combine-btn active" data-combine="0">Each year</button>
                  <button type="button" class="otc-day-filter am-combine-btn" data-combine="1">Combine</button>
                </div>
              </div>
              <select id="amSeason" class="am-select am-season-select" style="display:none" aria-hidden="true">__SEASON_OPTIONS__</select>
              <div class="am-ctrl am-ctrl-weekbar" id="amWeekCtrl">
                <div class="am-weekbar-head">
                  <div class="otc-day-filters am-quick-ranges" id="amQuickRanges">
                    <button type="button" class="otc-day-filter am-qr active" data-range="">Season</button>
                    <button type="button" class="otc-day-filter am-qr" data-range="last2">Last 2 games</button>
                    <button type="button" class="otc-day-filter am-qr" data-range="last4">Last 4 games</button>
                  </div>
                </div>
                <div id="amWkBarHost"></div>
              </div>
            </section>
            <section class="am-sheet-sec" aria-label="Players">
              <h4 class="am-sheet-sec-title">Players</h4>
              <div class="am-filter-ctrl" id="amTeamCtrl">
                <span class="am-filter-label">Team</span>
                <select id="amTeamFilter" class="am-select am-season-select">
                  <option value="">All Teams</option>
                </select>
              </div>
              <div class="am-vol-ctrl" id="amGamesCtrl" style="display:none;">
                <span class="am-filter-label" id="amVolLabel">Min</span>
                <select id="amMinGames" class="am-select am-season-select" style="font-size:13px;padding:4px 8px;"></select>
              </div>
              <div class="am-age-wrap" id="amAgeWrap" style="display:none;">
                <span class="am-filter-label">Age</span>
                <input type="number" id="amAgeMin" class="am-age-input" placeholder="Min" min="18" max="45">
                <span class="am-filter-sep">&#8211;</span>
                <input type="number" id="amAgeMax" class="am-age-input" placeholder="Max" min="18" max="45">
              </div>
              <label class="am-roster-toggle am-toggle-chip" id="amTrendToggleWrap" title="Show each player's recent usage trend (last 6 weeks) next to the metric">
                <input type="checkbox" class="am-toggle-input" id="amTrendToggle">
                <span class="am-toggle-box" aria-hidden="true"><svg width="10" height="10" viewBox="0 0 10 10" fill="none"><path d="M1.5 5.2 4 7.7 8.5 2.5" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg></span>
                <span class="am-toggle-text">Usage trends</span>
              </label>
              <label class="am-roster-toggle am-toggle-chip" id="amRosterToggleWrap" style="display:none;">
                <input type="checkbox" class="am-toggle-input" id="amRosterToggle">
                <span class="am-toggle-box" aria-hidden="true"><svg width="10" height="10" viewBox="0 0 10 10" fill="none"><path d="M1.5 5.2 4 7.7 8.5 2.5" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg></span>
                <span class="am-toggle-text">My roster only</span>
              </label>
            </section>
            <section class="am-sheet-sec" aria-label="Custom filters">
              <h4 class="am-sheet-sec-title">Filters</h4>
              <button id="amAddFilterBtn" type="button" class="am-add-stat-btn">&#43; Filter</button>
              <div class="am-filter-chips" id="amFilterChips"></div>
              <div id="amFilterForm" class="am-filter-form" style="display:none;">
                <select id="amFilterKey" class="am-select am-season-select" style="min-width:110px;font-size:13px;padding:5px 8px;"></select>
                <select id="amFilterOp" class="am-select am-season-select" style="min-width:52px;font-size:13px;padding:5px 8px;">
                  <option value="gte">&ge;</option>
                  <option value="lte">&le;</option>
                </select>
                <input type="number" id="amFilterVal" class="am-age-input" placeholder="Value" style="width:70px;">
                <button id="amFilterApply" type="button" class="am-filter-apply-btn">Add</button>
                <button id="amFilterCancel" type="button" class="am-filter-cancel-btn">Cancel</button>
              </div>
            </section>
            <section class="am-sheet-sec" aria-label="Custom sets">
              <h4 class="am-sheet-sec-title">Sets</h4>
              __CUSTOM_SETS__
            </section>
            <section class="am-sheet-sec" aria-label="View">
              <h4 class="am-sheet-sec-title">View</h4>
              <div class="am-filter-ctrl" id="amSortCtrl">
                <span class="am-filter-label">Sort</span>
                <button id="amSortBtn" type="button" class="am-sort-btn">High &rarr; Low</button>
              </div>
            </section>
          </div>
        </div>
      </div>

      <div id="amLegendModal" class="am-legend-modal" style="display:none;"
        onclick="if(event.target===this)this.style.display='none'">
        <div class="am-legend-card" role="dialog" aria-label="Metric glossary">
          <div class="am-legend-head">
            <span>Metric Glossary <span style="font-size:11px;font-weight:500;opacity:.55;margin-left:6px;">{count} metrics</span></span>
            <button type="button" class="am-legend-close" aria-label="Close"
              onclick="document.getElementById('amLegendModal').style.display='none'">&times;</button>
          </div>
          <div class="am-legend-body">__LEGEND__</div>
        </div>
      </div>
      <div class="card-body" style="padding-top:0;">

      <!-- Desktop pairs these controls into a two-column grid (.am-cmd-controls);
           on mobile they keep their stacked full-width layout. -->
      <div class="am-cmd-controls">
        <!-- Primary metric: always visible, under the command strip. -->
        <div class="am-cmd-metric">
          <div class="am-metric-picker" id="amMetricPickerWrap">
            <button type="button" class="am-select am-metric-btn" id="amMetricBtn" aria-haspopup="listbox" aria-expanded="false" aria-label="Primary metric">
              <span id="amMetricBtnLabel"></span>
              <i class="fa-solid fa-chevron-down am-metric-chevron"></i>
            </button>
            <div class="am-stat-picker am-metric-dropdown" id="amMetricDropdown" role="listbox" style="display:none;right:auto;left:0;"></div>
          </div>
          <select id="amMetric" style="display:none">__METRIC_OPTIONS__</select>
        </div>

        <!-- Positions: one 36px chip row (Rankings template). There is
             NO All chip: no chip selected means every position shows,
             and tapping the active chip again clears it. JS toggles
             .active on the buttons. The row also hosts the Sort chip
             and the + Metric wrap at its right end, and the
             compare bar lands in the host directly under the row. Both
             controls live in these hosts at every width (they moved out of
             the filter sheet), so adding a comparison metric never needs
             the sheet on desktop either. -->
        <div class="am-pos-row" id="amPosRow">
          <div id="amPositions" class="otc-day-filters filter-positions" role="group" aria-label="Positions">
            <button type="button" class="otc-day-filter pos-pill" data-pos="QB" aria-pressed="false">QB</button>
            <button type="button" class="otc-day-filter pos-pill" data-pos="RB" aria-pressed="false">RB</button>
            <button type="button" class="otc-day-filter pos-pill" data-pos="WR" aria-pressed="false">WR</button>
            <button type="button" class="otc-day-filter pos-pill" data-pos="TE" aria-pressed="false">TE</button>
          </div>
          <span class="am-vdiv" aria-hidden="true"></span>
          <button type="button" class="am-sort-chip" id="amSortChip" aria-haspopup="true" aria-expanded="false" onclick="amToggleSortMenu()">Sort: <span id="amSortChipLabel">High &rarr; Low</span> <span class="am-sort-caret" aria-hidden="true">&#x25BE;</span></button>
          <div id="amSortMenu" class="am-sort-menu" style="display:none;" role="menu" aria-label="Sort by">
            <button type="button" class="am-sort-opt active" data-sortdir="desc" role="menuitemradio" aria-checked="true" onclick="amPickSort('desc')">High &rarr; Low</button>
            <button type="button" class="am-sort-opt" data-sortdir="asc" role="menuitemradio" aria-checked="false" onclick="amPickSort('asc')">Low &rarr; High</button>
          </div>
          <div id="amAddStatHost" class="am-add-stat-host">
            <div id="amAddStatWrap" style="position:relative;flex-shrink:0;">
              <button id="amAddStatBtn" type="button" class="am-add-stat-btn">&#43; Metric</button>
              <div id="amStatPicker" class="am-stat-picker" style="display:none;"></div>
            </div>
          </div>
        </div>
        <div id="amCompareHost" class="am-compare-host">
          <div id="amCompareBar" class="am-compare-bar" style="display:none;">
            <div id="amCompareChips" class="am-compare-chips"></div>
            <button id="amComparePinnedBtn" type="button" class="am-add-stat-btn" style="display:none;">&#8645; Compare Pinned</button>
            <button id="amClearExtrasBtn" type="button" class="am-add-stat-btn am-clear-btn" style="display:none;" onclick="amClearExtras()">&#10005; Clear</button>
            <button id="amClearExtrasLink" type="button" class="am-clear-link" onclick="amClearExtras()">Clear all</button>
          </div>
        </div>

        <!-- Up-front filter strip: Season, week-range quick options, and Min
             live here on the main bar. The hosts start empty; JS relocates
             the real controls (#amSeasonMulti, #amQuickRanges, #amGamesCtrl)
             out of the filter sheet into them, so IDs, listeners, and state
             stay single-sourced. The sheet keeps the week drag bar, the
             Each year/Combine toggle, and every other filter. -->
        <div id="amFilterStrip" class="am-filter-strip" aria-label="Season, week range and minimum filters">
          <div id="amStripSeason" class="am-strip-group"></div>
          <div id="amStripWeeks" class="am-strip-group"></div>
          <div id="amStripMin" class="am-strip-group"></div>
        </div>
        <!-- Active-filter chips: one editable chip per non-default filter,
             filled by amRenderActiveChips(). The popover editor is a sibling
             of the scrolling row so the row's overflow never clips it. -->
        <div id="amActiveWrap" class="am-active-wrap" style="display:none;">
          <div id="amActiveChips" class="am-active-chips"></div>
          <div id="amChipEditor" class="am-chip-editor" hidden></div>
        </div>

        <!-- Decision presets: one-tap views organized by the question being answered.
             Pills are server-rendered; JS wires clicks and the active state. -->
        <div class="am-decisions" id="amDecisionPills" role="tablist" aria-label="Decision views">
          __DECISION_PILLS__
        </div>
        <div class="am-preset-tagline" id="amPresetTagline" aria-live="polite"></div>

        <!-- Context line: current filter summary; taps open the filter sheet.
             Text is filled by amUpdateContextLine(). -->
        <button id="amContextLine" type="button" class="am-context-line" aria-expanded="false" title="Open filters">
          <span id="amContextLineText"></span>
          <svg class="am-context-chev" width="12" height="12" viewBox="0 0 16 16" fill="none"><path d="M4 6l4 4 4-4" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>
        </button>

        <!-- What changed: usage/xFP movers and efficiency outliers, filled by JS.
             The in-row element is a permanent slim bar (bolt, label, one-line
             summary, chevron); the groups open in an anchored popover under
             the bar (#amMoversPop, the chip-editor popover pattern) so the
             leaderboard never shifts. -->
        <div class="am-movers" id="amMovers" style="display:none;">
          <div class="am-movers-head" id="amMoversHead" role="button" tabindex="0" aria-expanded="false" aria-haspopup="true" title="Show what changed">
            <span class="am-movers-bolt" aria-hidden="true"><svg width="14" height="14" viewBox="0 0 16 16" fill="none"><path d="M9 1L3 9h4l-1 6 6-8H8l1-6z" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/></svg></span>
            <span class="am-ctrl-label">What changed</span>
            <span class="am-movers-summary" id="amMoversSummary"></span>
            <span class="am-movers-chev" id="amMoversChev"><svg width="14" height="14" viewBox="0 0 16 16" fill="none"><path d="M4 6l4 4 4-4" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg></span>
          </div>
          <div class="am-movers-pop" id="amMoversPop" hidden>
            <div class="am-movers-sub" id="amMoversSub"></div>
            <div class="am-movers-groups" id="amMoversGroups"></div>
          </div>
        </div>
      </div><!-- /am-cmd-controls -->


        <div id="amCompareModal" class="am-legend-modal" style="display:none;"
          onclick="if(event.target===this){this.style.display='none';var b=document.getElementById('amCompareBody');if(b)b.dataset.cmpReady='';}">
          <div class="am-legend-card am-cmp-card" role="dialog" aria-label="Compare pinned players">
            <div class="am-legend-head">
              <span>Compare Pinned Players</span>
              <button type="button" class="am-legend-close" aria-label="Close"
                onclick="document.getElementById('amCompareModal').style.display='none';var b=document.getElementById('amCompareBody');if(b)b.dataset.cmpReady='';">&times;</button>
            </div>
            <div class="am-legend-body" id="amCompareBody"></div>
          </div>
        </div>

        <!-- Graph metrics modal: scatter of X vs Y (+ optional bubble metric) -->
        <div id="amGraphModal" class="am-legend-modal" style="display:none;"
          onclick="if(event.target===this)this.style.display='none'">
          <div class="am-legend-card am-graph-card" role="dialog" aria-label="Graph metrics">
            <div class="am-legend-head">
              <span>Graph Metrics <span id="amGraphCtxNote" style="font-size:11px;font-weight:500;opacity:.55;margin-left:6px;"></span></span>
              <button type="button" class="am-legend-close" aria-label="Close"
                onclick="document.getElementById('amGraphModal').style.display='none'">&times;</button>
            </div>
            <button type="button" class="am-graph-ctrl-toggle" id="amGraphCtrlToggle" onclick="amToggleGraphControls()">
              <span id="amGraphCtrlLabel">Settings</span>
              <span id="amGraphCtrlChev">&#9660;</span>
            </button>
            <div class="am-graph-body">
            <div class="am-graph-rail">
            <div class="am-graph-controls">
              <div class="am-gctrl"><label id="amGraphXLabel">X axis</label>
                <div class="am-metric-picker am-graph-picker" id="amGraphXWrap">
                  <button type="button" class="am-select am-metric-btn" id="amGraphXBtn" aria-haspopup="listbox" aria-expanded="false" aria-label="X axis metric">
                    <span id="amGraphXBtnLabel"></span>
                    <i class="fa-solid fa-chevron-down am-metric-chevron"></i>
                  </button>
                  <div class="am-stat-picker am-metric-dropdown" id="amGraphXDropdown" role="listbox" style="display:none;right:auto;left:0;"></div>
                </div>
                <select id="amGraphX" onchange="amRenderGraph()" style="display:none;"></select>
              </div>
              <div class="am-gctrl"><label id="amGraphYLabel">Y axis</label>
                <div class="am-metric-picker am-graph-picker" id="amGraphYWrap">
                  <button type="button" class="am-select am-metric-btn" id="amGraphYBtn" aria-haspopup="listbox" aria-expanded="false" aria-label="Y axis metric">
                    <span id="amGraphYBtnLabel"></span>
                    <i class="fa-solid fa-chevron-down am-metric-chevron"></i>
                  </button>
                  <div class="am-stat-picker am-metric-dropdown" id="amGraphYDropdown" role="listbox" style="display:none;right:auto;left:0;"></div>
                </div>
                <select id="amGraphY" onchange="amRenderGraph()" style="display:none;"></select>
              </div>
              <div class="am-gctrl"><label id="amGraphZLabel">Bubble size</label>
                <div class="am-metric-picker am-graph-picker" id="amGraphZWrap">
                  <button type="button" class="am-select am-metric-btn" id="amGraphZBtn" aria-haspopup="listbox" aria-expanded="false" aria-label="Bubble size metric">
                    <span id="amGraphZBtnLabel"></span>
                    <i class="fa-solid fa-chevron-down am-metric-chevron"></i>
                  </button>
                  <div class="am-stat-picker am-metric-dropdown" id="amGraphZDropdown" role="listbox" style="display:none;right:auto;left:0;"></div>
                </div>
                <select id="amGraphZ" onchange="amRenderGraph()" style="display:none;"></select>
              </div>
              <div class="am-gctrl"><label for="amGraphTopN">Show</label><select id="amGraphTopN" onchange="amRenderGraph()">
                <option value="25">Top 25 by X</option>
                <option value="50">Top 50 by X</option>
                <option value="75">Top 75 by X</option>
              </select></div>
              <div class="am-gctrl am-gctrl-sm"><label for="amGraphLabels">Labels</label><select id="amGraphLabels" onchange="amRenderGraph()">
                <option value="8">8</option>
                <option value="12" selected>12</option>
                <option value="18">18</option>
                <option value="25">25</option>
                <option value="9999">All</option>
                <option value="0">Off</option>
              </select></div>
              <div class="am-gctrl am-gctrl-sm" id="amGraphVolCtrl" style="display:none;">
                <label id="amGraphVolLabel">Min</label>
                <select id="amGraphMinVolSel"></select>
              </div>
              <div class="am-gctrl am-graph-pos-ctrl"><label>Position</label>
                <div class="otc-day-filters am-graph-pos-bar" id="amGraphPosBar">
                  <button class="otc-day-filter am-pos active" data-gpos="">All</button>
                  <button class="otc-day-filter am-pos" data-gpos="QB">QB</button>
                  <button class="otc-day-filter am-pos" data-gpos="RB">RB</button>
                  <button class="otc-day-filter am-pos" data-gpos="WR">WR</button>
                  <button class="otc-day-filter am-pos" data-gpos="TE">TE</button>
                </div>
              </div>
              <div class="am-gctrl am-graph-actions">
                <label class="am-graph-view-label">View</label>
                <div class="am-graph-actions-row am-graph-view-row">
                  <button type="button" id="amGraphThemeBtn" class="am-add-stat-btn" onclick="amToggleGraphTheme()" title="Toggle light / dark"></button>
                  <button type="button" id="amGraphLabelAxisBtn" class="am-add-stat-btn" onclick="amToggleGraphLabelAxis()" title="Flip star labels between X and Y values">X vals</button>
                  <button type="button" id="amGraphQuadrantsBtn" class="am-add-stat-btn am-active" onclick="amToggleGraphQuadrants()" title="Show quadrant dividers and labels">Quadrants</button>
                  <span class="am-graph-mode" role="group" aria-label="Graph detail level">
                    <button type="button" id="amGraphModeSimple" class="am-add-stat-btn am-active" onclick="amSetGraphMode('simple')" title="Consumer-friendly: bigger dots, no quadrant clutter">Simple</button>
                    <button type="button" id="amGraphModeDetailed" class="am-add-stat-btn" onclick="amSetGraphMode('detailed')" title="Full analyst view: quadrants, trend strength, more labels">Detailed</button>
                  </span>
                </div>
                <div class="am-graph-actions-row am-graph-file-row">
                  <button type="button" id="amGraphDownloadBtn" class="am-add-stat-btn" onclick="amDownloadGraph()" title="Download image">
                    <svg width="13" height="13" viewBox="0 0 16 16" fill="none" style="vertical-align:-1px"><path d="M8 1.5v8M8 9.5 5.5 7M8 9.5 10.5 7" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/><path d="M3 11v3.5h10V11" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg>
                    Download
                  </button>
                  <button type="button" id="amGraphCopyBtn" class="am-add-stat-btn am-graph-copy-btn" onclick="amCopyGraphLink()" title="Copy a link that reopens this graph">
                    <svg width="13" height="13" viewBox="0 0 16 16" fill="none" style="vertical-align:-1px"><path d="M6.5 9.5a2.5 2.5 0 0 0 3.6.1l2-2a2.5 2.5 0 0 0-3.5-3.6l-1 1" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/><path d="M9.5 6.5a2.5 2.5 0 0 0-3.6-.1l-2 2a2.5 2.5 0 0 0 3.5 3.6l1-1" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg>
                    Copy link
                  </button>
                </div>
              </div>
            </div>
            </div>
            <div class="am-graph-plot-wrap">
              <div class="am-graph-zoom" role="group" aria-label="Graph zoom">
                <button type="button" id="amGraphZoomOut" class="am-graph-zoom-btn" onclick="amZoomGraph(0.7)" title="Zoom out" aria-label="Zoom out">&minus;</button>
                <span id="amGraphZoomPct" class="am-graph-zoom-pct">100%</span>
                <button type="button" id="amGraphZoomIn" class="am-graph-zoom-btn" onclick="amZoomGraph(1.45)" title="Zoom in" aria-label="Zoom in">+</button>
                <button type="button" id="amGraphZoomReset" class="am-graph-zoom-btn am-graph-zoom-reset" onclick="amResetGraphZoom()" title="Reset zoom">Reset</button>
              </div>
              <div id="amGraphPlot"><div class="am-graph-empty">Pick two metrics to plot.</div></div>
              <div id="amGraphVeil" class="am-graph-veil" style="display:none;" role="status" aria-label="Loading graph">
                <span class="am-graph-spinner" aria-hidden="true"></span>
                <span class="am-graph-veil-label">Loading graph</span>
              </div>
              <div id="amGraphHover" class="am-graph-hover"></div>
              <div id="amGraphTip" class="am-graph-tip"></div>
            </div>
            </div>
          </div>
        </div>

        <div id="amEmpty" style="display:none;">
          <div class="empty-state">
            <span class="empty-state-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M4 19V5"/><path d="M4 19h16"/><rect x="7" y="11" width="3" height="5" rx="1"/><rect x="12.5" y="8" width="3" height="8" rx="1"/><rect x="18" y="13" width="3" height="3" rx="1" opacity=".5"/></svg></span>
            <p class="empty-state-title">No data yet</p>
            <p class="empty-state-msg">This metric doesn’t have enough sample to chart for the current filters.</p>
          </div>
        </div>

        <div id="amAvgNote" class="am-avg-note" style="display:none;">
          <button type="button" id="amAvgToggle" class="am-avg-toggle" aria-expanded="false" aria-controls="amAvgGrid">
            <span id="amAvgToggleText"></span>
            <svg width="14" height="14" viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="M4 6l4 4 4-4" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>
          </button>
          <div class="am-avg-full" id="amAvgFull">
            <span id="amAvgNoteText"></span>
            <span id="amTrendLegend" class="am-trend-legend" style="display:none;">
              <span class="am-trend-up">&#8593;</span><span class="am-trend-down">&#8595;</span>
              vs last season
            </span>
          </div>
          <div class="am-avg-grid" id="amAvgGrid" hidden></div>
        </div>

        <div id="amWeekNote" class="am-week-note" style="display:none;">
          <svg width="13" height="13" viewBox="0 0 14 14" fill="none" style="flex-shrink:0;opacity:.7"><circle cx="7" cy="7" r="6" stroke="currentColor" stroke-width="1.4"/><path d="M7 6.5v3M7 4.5h.01" stroke="currentColor" stroke-width="1.4" stroke-linecap="round"/></svg>
          <span id="amWeekNoteText">Full Season Only: this metric doesn't support week filtering.</span>
        </div>

        <div class="am-count-row">
          <span id="amCount"></span>
          <span class="am-count-actions">
            <button type="button" class="am-text-action" onclick="document.getElementById('amLegendBtn').click()">Glossary</button>
            <button type="button" class="am-text-action" onclick="document.getElementById('amExportBtn').click()">CSV Export</button>
          </span>
        </div>

        <div class="am-table-wrap">
        <table id="amTable" class="am-table">
          <thead>
            <tr>
              <th class="am-rank">#</th>
              <th class="am-player">Player</th>
              <th class="am-season-col" id="amSeasonColHdr" style="display:none" title="NFL season">Year</th>
              <th class="am-games" title="Games played">G</th>
              <th class="am-weeks" style="display:none" title="Weeks in range">Wks</th>
              <th class="am-barcell" id="amMetricHeader">–</th>
            </tr>
          </thead>
          <tbody id="amTableBody"></tbody>
        </table>
        </div>

        <div id="amPagination" class="am-pagination" style="display:none;"></div>

      </div>
    </div>
    """.replace("__METRIC_OPTIONS__", metric_options).replace("__SEASON_OPTIONS__", season_options).replace(
        "__LEGEND__", legend_html).replace("__DECISION_PILLS__", decision_pills).replace("__CUSTOM_SETS__", _custom_sets_html).replace("{count}", str(sum(1 for s in metrics_spec.values() if not s.get("hidden"))))

    style = """
    <style>
      /* Widen the card on desktop so wide presets (9-12 metric columns)
         fit without squeezing the bars; phones are unaffected (width:100%
         under the cap). */
      .card.central:has(#amTable) { max-width:1920px; transition:max-width .35s ease; }
      /* One metric does not need the wide card: at 1920px its lone bar
         stretches across the page while the player name still truncates.
         Keep single-metric view at a readable 1200px and give Player the
         first share of that width. Extra metric headers opt back into the
         full width above. */
      .card.central:has(#amTable):not(:has(#amTable th.am-extra-header)) { max-width:1200px; }
      @media (min-width:761px) {
        .card.central:has(#amTable):not(:has(#amTable th.am-extra-header)) .am-player { width:300px; max-width:300px; }
      }
      .am-legend-btn {
        flex-shrink:0; display:flex; align-items:center; gap:6px;
        padding:5px 10px; border:1px solid var(--border); border-radius:8px;
        background:var(--card); color:var(--text-muted); font-size:13px;
        cursor:pointer; white-space:nowrap; text-align:left; transition:background .14s;
      }
      .am-legend-btn:hover { background:var(--row); }
      .am-legend-modal {
        position:fixed; inset:0; z-index:1000; display:flex; align-items:center;
        justify-content:center; padding:20px; background:rgba(0,0,0,.5);
      }
      .am-legend-card {
        background:var(--card); border:1px solid var(--border); border-radius:14px;
        width:100%; max-width:560px; max-height:82vh; display:flex; flex-direction:column;
        box-shadow:0 16px 48px rgba(0,0,0,.3); overflow:hidden;
      }
      .am-legend-head {
        display:flex; align-items:center; justify-content:space-between;
        padding:14px 18px; border-bottom:1px solid var(--border);
        font-size:15px; font-weight:800; color:var(--text);
      }
      .am-legend-close {
        border:none; background:none; color:var(--text-muted); font-size:22px;
        line-height:1; cursor:pointer; padding:0 4px;
      }
      .am-legend-close:hover { color:var(--text); }
      .am-legend-body { padding:8px 18px 18px; overflow-y:auto; }
      .am-legend-group { margin-top:14px; }
      .am-legend-grouphead {
        font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:.05em;
        color:var(--accent); margin-bottom:6px; padding-bottom:4px;
        border-bottom:1px solid var(--border);
      }
      .am-legend-row { padding:7px 0; border-bottom:1px solid var(--border); }
      .am-legend-row:last-child { border-bottom:none; }
      .am-legend-name { font-size:13px; font-weight:700; color:var(--text); }
      .am-legend-desc { font-size:13px; color:var(--text-muted); margin-top:2px; line-height:1.4; }
      @media (max-width:600px) {
        .am-legend-btn { padding:6px 10px; font-size:11px; }
      }
      .am-cmd-metric { margin:12px 0 8px; }
      /* Decision preset pills */
      .am-decisions { display:flex; gap:8px; flex-wrap:wrap; align-items:center; margin:10px 0 2px; }
      .am-decisions-label { font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:.05em; color:var(--text-muted); }
      .am-pill {
        padding:7px 14px; border:1px solid var(--border); border-radius:var(--radius-pill);
        background:var(--card); color:var(--text); font-size:13px; font-weight:600;
        cursor:pointer; white-space:nowrap; transition:background .14s, border-color .14s;
      }
      .am-pill:hover { background:var(--row); }
      .am-pill.active { background:var(--accent); border-color:var(--accent); color:#fff; }
      .am-pill-all { border-style:dashed; color:var(--text-muted); }
      .am-pill-locked { opacity:.65; border-style:dashed; }
      .am-preset-tagline { font-size:13px; color:var(--text-muted); font-style:italic; margin:2px 0 6px; min-height:0; }
      .am-preset-tagline:empty { display:none; }
      /* What-changed movers: slim bar in the row + anchored popover.
         .am-movers is the positioned anchor (position:relative, no overflow
         on it or on .am-cmd-controls / .am-cmd-shell above it, so the
         popover is never clipped); the popover floats over the leaderboard
         and opening/closing it cannot reflow the page. */
      .am-movers { position:relative; margin:8px 0 4px; padding:10px 12px; border:1px solid var(--border); border-radius:12px; background:var(--card); }
      .am-movers-head { display:flex; align-items:center; gap:8px; cursor:pointer; user-select:none; }
      .am-movers-head .am-ctrl-label { flex-shrink:0; }
      .am-movers-chev { margin-left:auto; display:flex; align-items:center; color:var(--text-muted); transition:transform .15s ease; }
      .am-movers.open .am-movers-chev { transform:rotate(180deg); }
      .am-movers-pop {
        position:absolute; top:calc(100% + 6px); right:0; z-index:60;
        width:min(880px, calc(100vw - 24px));
        max-height:min(70vh, 560px); overflow-y:auto;
        padding:10px 12px; background:var(--card); color:var(--text);
        border:1px solid var(--border); border-radius:12px;
        box-shadow:0 12px 32px rgba(0,0,0,.18);
      }
      .am-movers-pop[hidden] { display:none; }
      .am-movers-sub { font-size:11px; color:var(--text-muted); }
      .am-movers-pop .am-movers-sub { margin-bottom:8px; }
      .am-movers-pop .am-movers-sub:empty { display:none; margin-bottom:0; }
      .am-movers-groups { display:flex; gap:14px; }
      .am-movers-group { min-width:200px; flex:1; }
      .am-movers-ghead { font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:.05em; margin-bottom:6px; display:flex; align-items:center; gap:6px; }
      .am-movers-ghead.up { color:#2e9e5b; }
      .am-movers-ghead.down { color:#d64545; }
      .am-movers-ghead.out { color:var(--accent); }
      .am-movers-gunit { font-weight:600; text-transform:none; letter-spacing:0; color:var(--text-muted); font-size:11px; }
      /* When only one group has data, show chips in a wrapped grid so it doesn't look sparse. */
      .am-movers-groups.single { display:block; }
      .am-movers-groups.single .am-movers-group { min-width:0; display:flex; flex-wrap:wrap; gap:8px; }
      .am-movers-groups.single .am-movers-ghead { width:100%; margin-bottom:2px; }
      .am-movers-groups.single .am-mover-chip { width:auto; flex:1 1 220px; max-width:320px; }
      .am-mover-chip {
        display:flex; align-items:center; gap:8px; width:100%; text-align:left;
        padding:5px 8px; border:none; border-radius:8px; background:none;
        cursor:pointer; font-size:13px; color:var(--text);
      }
      .am-mover-chip:hover { background:var(--row); }
      .am-mover-name { font-weight:700; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
      .am-mover-meta { color:var(--text-muted); font-size:11px; white-space:nowrap; }
      .am-mover-val { margin-left:auto; font-weight:700; font-variant-numeric:tabular-nums; white-space:nowrap; }
      .am-mover-val.up { color:#2e9e5b; }
      .am-mover-val.down { color:#d64545; }
      @media (max-width:760px) {
        /* Phone: the popover spans the bar's full width (the bar is
           full-width in the stacked layout) and the groups stack. */
        .am-movers-pop { left:0; right:0; width:auto; }
        .am-movers-groups { flex-direction:column; gap:10px; }
        .am-movers-group { min-width:0; }
      }
      @media (max-width:600px) {
        .am-pill { padding:6px 11px; font-size:13px; }
      }
      .am-controls { display:flex; gap:10px; flex-wrap:wrap; align-items:flex-end; margin:0 0 8px; }
      .am-ctrl { display:flex; flex-direction:column; gap:4px; }
      .am-ctrl-search { flex:1; min-width:160px; }
      .am-ctrl-season { min-width:min(280px,100%); }
      .am-season-row { display:flex; align-items:center; gap:8px; min-width:0; }
      .am-season-row .am-season-multi { flex:1 1 140px; min-width:0; }
      .am-ctrl-weekbar { width:100%; margin:0 0 8px; }
      .am-ctrl-label { font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:.05em; color:var(--text-muted); }
      .am-select, .am-search, .am-sort-btn {
        padding:8px 12px; border:1px solid var(--border); border-radius:8px;
        background-color:var(--card); color:var(--text); font-size:13px; outline:none;
      }
      .am-select { min-width:180px; cursor:pointer; }
      /* Custom metric picker */
      .am-metric-picker { position:relative; }
      .am-metric-btn { min-width:180px; display:flex; align-items:center; justify-content:space-between; gap:8px; text-align:left; }
      .am-metric-chevron { font-size:11px; opacity:.55; flex-shrink:0; transition:transform .15s; }
      .am-metric-picker.open .am-metric-chevron { transform:rotate(180deg); }
      .am-stat-picker.am-metric-dropdown {
        display:none; overflow:hidden; padding:0;
        min-width:min(440px, calc(100vw - 16px));
        max-width:min(560px, calc(100vw - 16px));
        width:min(520px, calc(100vw - 16px));
        max-height:none;
      }
      .am-metric-picker.open .am-metric-dropdown {
        display:flex !important; flex-direction:column;
      }
      .am-md-search-wrap { padding:8px 10px 8px; border-bottom:1px solid var(--border); flex-shrink:0; }
      .am-md-body { display:flex; min-height:240px; flex:1 1 auto; }
      .am-md-cats {
        width:148px; flex:0 0 148px; overflow-y:auto; overflow-x:hidden;
        border-right:1px solid var(--border); overscroll-behavior:contain;
      }
      .am-md-cat {
        display:flex; align-items:center; justify-content:space-between; gap:8px;
        padding:8px 10px 8px 12px; font-size:13px; font-weight:600; color:var(--text);
        cursor:pointer; user-select:none;
      }
      .am-md-cat:hover { background:var(--row,rgba(0,0,0,.04)); }
      .am-md-cat.am-md-cat-active {
        background:color-mix(in srgb, var(--accent,#2563eb) 10%, transparent);
        color:var(--accent,#2563eb);
      }
      .am-md-cat.am-md-cat-dim { opacity:.38; }
      .am-md-cat-chevron { font-size:13px; opacity:.45; flex-shrink:0; font-weight:400; }
      .am-md-metrics { flex:1 1 auto; min-width:0; overflow-y:auto; overscroll-behavior:contain; padding:4px 0; }
      .am-md-item-label { flex:1; min-width:0; }
      .am-md-item-cat {
        margin-left:auto; flex-shrink:0;
        font-size:11px; font-weight:600; color:var(--text-muted); letter-spacing:.02em;
      }
      .am-md-empty { padding:18px 14px; font-size:13px; color:var(--text-muted); }
      @media (max-width:600px) {
        .am-md-cats { width:120px; flex-basis:120px; }
        .am-md-cat { padding:9px 8px 9px 10px; font-size:13px; }
      }
      .am-season-select { min-width:90px; }
      .am-season-multi { position:relative; }
      .am-season-btn { display:flex; align-items:center; justify-content:space-between; gap:8px; width:100%; text-align:left; cursor:pointer; }
      .am-season-btn #amSeasonBtnLabel { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; min-width:0; }
      .am-season-menu {
        position:absolute; z-index:40; top:calc(100% + 4px); left:0; min-width:100%;
        background:var(--card); border:1px solid var(--border); border-radius:10px;
        box-shadow:0 8px 24px rgba(0,0,0,.18); padding:6px 0; max-height:280px; overflow-y:auto;
      }
      .am-season-opt {
        display:flex; align-items:center; gap:8px; width:100%; padding:7px 12px;
        background:transparent; border:0; color:var(--text); font-size:13px; font-weight:600;
        cursor:pointer; text-align:left;
      }
      .am-season-opt:hover { background:var(--row,rgba(0,0,0,.04)); }
      .am-season-opt input { margin:0; accent-color:var(--accent,#2563eb); cursor:pointer; }
      .am-season-opt-hint { padding:6px 12px 4px; font-size:11px; color:var(--text-muted); }
      .am-season-col { width:48px; text-align:center; color:var(--text-muted); font-size:13px; white-space:nowrap; }
      .am-table th.am-season-col, td.am-season-col { border-left:1px solid var(--border); }
      .am-search { width:100%; box-sizing:border-box; }
      .am-sort-btn { cursor:pointer; font-weight:600; white-space:nowrap; }
      /* Week Range header: label + quick-range chips share one row so the
         presets don't add height or push the bar out of line. */
      .am-weekbar-head { display:flex; align-items:center; gap:12px; flex-wrap:wrap; }
      /* Quick week-range chips (Season / Last 2 / Last 4) */
      .am-quick-ranges { display:flex; gap:6px; }
      /* Compare position-average baseline column */
      .am-cmp-baseline-head .am-cmp-head-name { color:var(--text-muted); }
      .am-cmp-baseline { opacity:.75; border-left:1px dashed var(--border); }
      /* Positions live below the command strip as one segmented control. */
      .am-positions { display:flex; gap:6px; flex:1 1 auto; min-width:0; overflow-x:auto; padding-bottom:1px; }
      .am-combine-toggle { display:flex; gap:6px; flex-shrink:0; }
      .am-roster-toggle { flex-shrink:0; }
      /* Mobile: metric full width; positions wrap. Secondary controls live in
         the filter sheet, so nothing hides behind a toggle row anymore. */
      @media (max-width:600px) {
        .am-season-row { flex-wrap:wrap; }
        .am-ctrl .am-select, .am-filter-ctrl .am-select, .am-filter-ctrl .am-sort-btn { width:100%; min-width:0; box-sizing:border-box; }
        .am-positions { flex:1 1 auto; flex-wrap:wrap; overflow-x:visible; min-width:0; }
        /* Decide pills: one swipeable row instead of three wrapped rows. */
        .am-decisions { flex-wrap:nowrap; overflow-x:auto; -webkit-overflow-scrolling:touch; padding-bottom:4px; }
        .am-decisions .am-decisions-label, .am-decisions .am-pill { flex-shrink:0; }
      }
      .am-pos {
        padding:6px 14px; border-radius:8px; border:1px solid var(--border);
        background:var(--card); color:var(--text-muted); cursor:pointer;
        font-size:13px; font-weight:600; transition:transform .15s ease,opacity .15s ease,background-color .15s ease,color .15s ease,border-color .15s ease,box-shadow .15s ease; white-space:nowrap;
      }
      .am-pos.active { background:var(--text); color:var(--card); border-color:var(--text); }
      /* Dark: --text is near-white, so the inverted fill glares. Raised
         card surface + normal text, matching the main tab controls. */
      [data-theme="dark"] .am-pos.active { background:var(--card); color:var(--text); border-color:var(--border); }
      /* Metric description tooltip -- chrome matches .adv-def-tip (shared --tooltip-* tokens) */
      .am-info { position:relative; display:inline-flex; margin-left:5px; color:var(--text-muted); cursor:help; vertical-align:middle; }
      .am-info i { font-size:11px; }
      /* My roster toggle */
      .am-roster-toggle {
        display:inline-flex; align-items:center; gap:6px; padding:6px 12px; border-radius:8px;
        border:1px solid var(--border); background:var(--card); color:var(--text); cursor:pointer;
        font-size:13px; font-weight:600; white-space:nowrap;
      }
      .am-roster-toggle input { width:14px; height:14px; margin:0; accent-color:var(--accent,#2563eb); cursor:pointer; }
      /* Registered custom properties for the mobile column morph: the
         schema JS publishes column widths as --am-pw / --am-mw on #amTable
         and the <=600px block transitions them (see amLayoutTableColumns).
         Browsers without @property support jump to the end state. */
      @property --am-mw { syntax:'<length>'; inherits:true; initial-value:76px; }
      @property --am-pw { syntax:'<length>'; inherits:true; initial-value:148px; }
      .am-table { width:100%; border-collapse:collapse; }
      .am-table th { text-align:left; font-size:11px; text-transform:uppercase; letter-spacing:.04em;
        color:var(--text-muted); padding:8px 10px; border-bottom:1px solid var(--border); }
      .am-table th.am-sortable { cursor:pointer; user-select:none; }
      .am-table th.am-sortable:hover { color:var(--text); }
      /* Column header with a metric definition shows a dotted underline on hover */
      .am-table th[data-def] { cursor:help; }
      .am-table th[data-def]:hover { color:var(--text); text-decoration:underline dotted; text-underline-offset:2px; }
      .am-table th.am-sort-desc::after { content:' ↓'; }
      .am-table th.am-sort-asc::after { content:' ↑'; }
      .am-table td { padding:9px 10px; border-bottom:1px solid var(--border); font-size:15px; }
      /* Column dividers */
      .am-games, .am-weeks, .am-barcell,
      .am-table th.am-games, .am-table th.am-weeks, .am-table th.am-barcell {
        border-left:1px solid var(--border);
      }
      .am-row:hover { background:var(--bg-alt, rgba(0,0,0,.03)); }
      .am-row.am-owned { background:color-mix(in srgb, var(--accent) 8%, transparent); }
      .am-row.am-owned:hover { background:color-mix(in srgb, var(--accent) 14%, transparent); }
      .am-rank { width:52px; color:var(--text-muted); font-size:13px; }
      .am-games { width:40px; text-align:center; color:var(--text-muted); font-size:13px; white-space:nowrap; }
      .am-weeks { width:36px; text-align:center; color:var(--text-muted); font-size:13px; white-space:nowrap; }
      .am-player { width:220px; max-width:220px; }
      .am-barcell { width:auto; min-width:120px; }
      .am-table-wrap { overflow-x:auto; -webkit-overflow-scrolling:touch; }
      /* Sticky Player column: stays pinned during horizontal scroll on all viewports. */
      .am-table thead th.am-player, .am-table tbody td.am-player {
        position:sticky; left:0; z-index:2; background:var(--card);
        box-shadow:8px 0 8px -8px rgba(0,0,0,.18);
      }
      .am-table thead th.am-player { z-index:3; }
      /* Keep the sticky cells opaque through the row washes (opaque equivalents
         of the translucent row backgrounds, blended over var(--card)). */
      .am-table tbody tr.am-row:hover td.am-player { background:var(--bg-alt, rgba(0,0,0,.03)); }
      .am-table tbody tr.am-row.am-owned td.am-player { background:color-mix(in srgb, var(--accent) 8%, var(--card)); }
      .am-table tbody tr.am-row.am-owned:hover td.am-player { background:color-mix(in srgb, var(--accent) 14%, var(--card)); }
      .am-table tbody tr.am-row.am-pinned td.am-player { background:color-mix(in srgb, var(--accent) 5%, var(--card)); }
      .am-table tbody tr.am-row.am-pinned:hover td.am-player,
      .am-table tbody tr.am-row.am-pinned.am-owned td.am-player { background:color-mix(in srgb, var(--accent) 10%, var(--card)); }
      /* Player cell: name on left, pos+team on right */
      .am-player td, td.am-player { display:table-cell; }
      .am-player-inner { display:flex; align-items:center; justify-content:space-between; gap:8px; overflow:hidden; }
      .am-name { font-weight:600; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; min-width:0; }
      .am-player-right { display:flex; align-items:center; gap:4px; flex-shrink:0; }
      .am-meta { font-size:11px; color:var(--text-muted); }
      /* Name + mobile subline wrapper. The subline (rank folded in) only
         renders on phones; see the max-width:600px table block below. */
      .am-player-main { min-width:0; }
      .am-player-main .am-name { display:block; }
      .am-player-sub { display:none; }
      /* Merged metric cell: bar on left, value on right */
      .am-metric-cell { display:flex; align-items:center; gap:10px; }
      .am-metric-bar { flex:1; min-width:0; }
      .am-val { font-weight:700; white-space:nowrap; font-size:13px; flex-shrink:0; min-width:46px; text-align:right; }
      .am-bar-track { position:relative; background:rgba(128,128,128,.18); border-radius:6px; height:10px; width:100%; }
      .am-bar-fill { height:100%; border-radius:6px; }
      /* Positional-average marker on each bar */
      .am-bar-avg { position:absolute; top:-3px; bottom:-3px; width:2px; background:var(--text-muted); opacity:.55; border-radius:1px; }
      .am-bar-avg-lbl {
        position:absolute; bottom:calc(100% + 1px); left:50%; transform:translateX(-50%);
        font-size:11px; font-weight:800; letter-spacing:.06em; color:var(--text-muted);
        opacity:1; white-space:nowrap;
      }
      .am-avg-note { font-size:11px; color:var(--text-muted); margin:0 0 10px; }
      .am-avg-toggle { display:none; }
      .am-avg-full { display:flex; align-items:center; gap:6px; flex-wrap:wrap; }
      .am-avg-grid { display:none; }
      .am-trend-legend { display:inline-flex; align-items:center; gap:3px; padding-left:8px; margin-left:2px; border-left:1px solid var(--border); }
      .am-trend-legend .am-trend-up, .am-trend-legend .am-trend-down { font-size:11px; }
      @media (max-width:600px){
        .am-games, .am-table th.am-games,
        .am-weeks, .am-table th.am-weeks { display:none !important; }
        /* Table redesign (supersedes the Fit 3 columns geometry): column
           widths are keyed to the ACTUAL metric-column count, which the
           schema JS publishes as --am-pw / --am-mw on #amTable together
           with an am-cols-1 / am-cols-2 / am-cols-many mode class:
             1 metric:  Player flexes (JS-sized), metric pinned at 132px,
                        value centered, bar visible under the value.
             2 metrics: Player flexes, two 76px metric columns, values
                        centered inside their fixed columns.
             3+:        Player pinned at 148px, metrics at 76px, sideways
                        scroll (the Fit 3 behaviour, kept).
           The Fit 3 block sized everything for exactly 3 metrics, so at
           1-2 metrics fixed layout stretched both visible columns and
           the lone value centered. One synchronized 320ms transition
           morphs every width together when the count changes; nothing
           staggers or slides. Player names run smaller (13px) and
           left-aligned here so long names fit the pinned column, and
           every metric value/header centers in its column (Kaedon,
           2026-12-15). The YOURS ownership chip no longer renders in
           this table at any width (removed 2026-12-15). */
        .am-table {
          table-layout:fixed;
          transition:width .32s cubic-bezier(.4,0,.2,1),
            --am-mw .32s cubic-bezier(.4,0,.2,1),
            --am-pw .32s cubic-bezier(.4,0,.2,1);
        }
        .am-table.am-noanim { transition:none !important; }
        .am-table td { padding:8px 6px; }
        .am-table th { padding:8px 6px; }
        /* Header row sticks at the top of the scroll region; the Player
           header is the corner cell: sticky left from the base rules,
           same var width, card background and divider as its column. */
        .am-table thead th { position:sticky; top:0; z-index:3; background:var(--card); }
        .am-table thead th.am-player { z-index:4; }
        /* The # column folds into the player cell subline (below). */
        .am-rank, .am-table th.am-rank { display:none !important; }
        .am-player { width:var(--am-pw,148px); max-width:var(--am-pw,148px); }
        .am-player-inner { flex-wrap:nowrap; }
        .am-player-main { flex:1 1 auto; min-width:0; }
        .am-player-right { display:none; }
        /* Smaller, left-aligned names so long names fit the pinned
           player column instead of crowding it at the desktop 15px. */
        .am-name { font-size:13px; text-align:left; }
        .am-player-sub {
          display:block; margin-top:2px; font-size:11px; line-height:1.25;
          color:var(--text-muted); white-space:nowrap; overflow:hidden;
          text-overflow:ellipsis; text-align:left;
        }
        .am-metric-bar { display:none; transition:opacity .15s ease; }
        /* Leaving single-metric mode fades the on-screen bars out first
           (JS adds .am-bar-out for one beat before the re-render). */
        .am-table.am-bar-out .am-metric-bar { opacity:0; }
        .am-metric-cell { gap:0; justify-content:center; }
        /* .am-table prefix: the base .am-val-wrap rule (width:78px,
           align-items:flex-end) sits LATER in this stylesheet at equal
           specificity, so the unprefixed override lost the cascade and
           phone values right-aligned inside an overflowing 78px wrap
           instead of centering. The prefixed rule wins it back. */
        .am-table .am-val-wrap { width:auto; align-items:center; }
        .am-val-row { justify-content:center; }
        .am-val { min-width:0; font-size:13px; text-align:center; }
        /* Single-metric mode: the bar, with its positional-average tick,
           comes back UNDER the centered value. */
        .am-table.am-cols-1 .am-metric-cell {
          flex-direction:column-reverse; align-items:stretch;
          justify-content:flex-start; gap:4px;
        }
        .am-table.am-cols-1 .am-metric-bar { display:block; flex:none; width:100%; }
        .am-table.am-cols-1 .am-bar-track { height:6px; }
        .am-table.am-cols-1 .am-val-wrap { width:auto; align-items:center; }
        .am-table.am-cols-1 .am-val-row { justify-content:center; }
        .am-table.am-cols-1 .am-val { font-size:15px; text-align:center; }
        .am-controls { gap:10px; }
        .am-ctrl:first-child { flex:1 0 100%; }
        .am-ctrl-search { flex:1 0 100%; }
        .am-ctrl-season { flex:1 0 100%; }
        .am-select { min-width:0; width:100%; }
        .am-roster-toggle { padding:5px 10px; font-size:11px; }
        .am-barcell { width:var(--am-mw,76px); min-width:var(--am-mw,76px); max-width:var(--am-mw,76px); }
        /* No short-label field exists in the metric catalog, so headers
           wrap inside their column instead of forcing it wider. Every
           header centers over its centered values, single-metric too. */
        .am-table th.am-barcell {
          font-size:11px; white-space:normal; text-align:center;
          line-height:1.2; letter-spacing:0; overflow-wrap:break-word;
        }
        .am-table.am-cols-1 th.am-barcell { text-align:center; }
      }
      /* The column morph is motion, so reduced-motion users skip it. */
      @media (prefers-reduced-motion: reduce){
        .am-table { transition:none !important; }
        .am-metric-bar { transition:none !important; }
      }
      .am-pagination { display:flex; align-items:center; justify-content:center; gap:16px; padding:16px 0 4px; }
      .am-page-btn {
        padding:6px 14px; border-radius:8px; border:1px solid var(--border);
        background:var(--card); color:var(--text); font-size:13px; font-weight:600; cursor:pointer;
      }
      .am-page-btn:disabled { opacity:.35; cursor:not-allowed; }
      .am-page-info { font-size:13px; color:var(--text-muted); white-space:nowrap; }

      /* ── Multi-stat compare bar ─────────────────────────────────────── */
      .am-compare-bar {
        display:flex; align-items:center; gap:6px; flex-wrap:wrap;
        margin-bottom:8px;
      }
      .am-compare-chips { display:flex; flex-wrap:wrap; gap:6px; flex:1; min-width:0; }
      @media (max-width:600px) {
        .am-compare-chips { flex-wrap:nowrap; overflow-x:auto; -webkit-overflow-scrolling:touch; padding-bottom:2px; }
      }
      .am-chip {
        display:inline-flex; align-items:center; gap:5px;
        padding:3px 10px; border-radius:14px;
        border:1px solid var(--border); background:var(--bg-alt);
        font-size:13px; font-weight:600; color:var(--text-muted); white-space:nowrap;
      }
      .am-chip.am-chip-primary {
        background:var(--text); color:var(--card); border-color:var(--text);
      }
      [data-theme="dark"] .am-chip.am-chip-primary {
        background:var(--card); color:var(--text); border-color:var(--border);
      }
      .am-chip-x {
        border:none; background:none; padding:0; margin:0; line-height:1;
        font-size:15px; cursor:pointer; color:inherit; opacity:.6;
      }
      .am-chip-x:hover { opacity:1; }
      .am-add-stat-btn {
        display:inline-flex; align-items:center; gap:4px;
        padding:3px 11px; border-radius:14px;
        border:1px dashed var(--border); background:transparent;
        color:var(--text-muted); font-size:13px; font-weight:600; cursor:pointer;
        transition:border-color .15s, color .15s; white-space:nowrap;
      }
      .am-add-stat-btn:hover { border-color:var(--accent,#2563eb); color:var(--accent,#2563eb); }
      .am-add-stat-btn:disabled { opacity:.35; cursor:not-allowed; }
      .am-clear-btn { border-style:solid; }
      .am-clear-btn:hover { border-color:var(--loss); color:var(--loss); }
      /* Stat picker dropdown */
      .am-stat-picker {
        position:absolute; top:calc(100% + 6px); right:0; z-index:200;
        background:var(--card); border:1px solid var(--border); border-radius:12px;
        box-shadow:0 8px 32px rgba(0,0,0,.18);
        min-width:220px; width:max-content; max-width:min(320px,90vw); max-height:300px; overflow-y:auto;
        overscroll-behavior:contain;
        padding:6px 0;
      }
      .am-sp-group { border-bottom:1px solid var(--border); padding:4px 0; }
      .am-sp-group:last-child { border-bottom:none; }
      .am-sp-head {
        font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:.05em;
        color:var(--text-muted); padding:4px 14px 2px;
      }
      .am-sp-cat-head {
        font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:.05em;
        color:var(--accent,#2563eb); padding:8px 14px 4px;
        border-bottom:1px solid var(--border);
      }
      .am-sp-cat-note {
        font-size:11px; color:var(--text-muted); padding:8px 14px;
        border-top:1px solid var(--border); line-height:1.4; font-style:italic;
      }
      .am-sp-item {
        display:flex; align-items:center; gap:8px;
        padding:7px 14px; font-size:13px; color:var(--text); cursor:pointer;
      }
      .am-sp-item:hover { background:var(--row,rgba(0,0,0,.04)); }
      .am-sp-item.am-sp-active { color:var(--accent,#2563eb); font-weight:600; }
      .am-sp-weekly-badge {
        margin-left:auto; flex-shrink:0;
        font-size:11px; font-weight:800; letter-spacing:.04em;
        padding:1px 4px; border-radius:4px;
        background:color-mix(in srgb, var(--win) 12%, transparent); color:var(--win);
        border:1px solid color-mix(in srgb, var(--win) 30%, transparent);
      }
      .am-sp-check { width:14px; text-align:center; flex-shrink:0; font-size:13px; }
      /* Multi-stat stacked bar rows in table cell */
      .am-multi { vertical-align:middle; }
      .am-mrow {
        display:flex; align-items:center; gap:8px;
        padding:2px 0;
      }
      .am-mlabel {
        font-size:11px; font-weight:600; color:var(--text-muted);
        width:72px; flex-shrink:0;
        overflow:hidden; text-overflow:ellipsis; white-space:nowrap;
      }
      .am-mbar-wrap { flex:1; min-width:0; }
      .am-mbar-track { background:rgba(128,128,128,.18); border-radius:4px; height:7px; }
      .am-mbar-fill { height:100%; border-radius:4px; transition:width .3s; }
      .am-mval {
        font-size:11px; font-weight:700; min-width:42px; text-align:right;
        white-space:nowrap; flex-shrink:0;
      }
      /* Skeleton shimmer for loading extra metric columns */
      @keyframes am-shimmer {
        0%   { background-position: 200% 0; }
        100% { background-position: -200% 0; }
      }
      .am-skel-bar {
        background: linear-gradient(90deg,
          var(--bg-alt,rgba(0,0,0,.06)) 25%,
          rgba(0,0,0,.1) 50%,
          var(--bg-alt,rgba(0,0,0,.06)) 75%);
        background-size: 200% 100%;
        animation: am-shimmer 1.2s ease-in-out infinite;
        border-radius: 4px; height: 10px; width: 100%;
      }
      @media (max-width:600px) { .am-skel-bar { display:none; } }
      /* Percentile badge */
      .am-val-wrap { display:flex; flex-direction:column; align-items:flex-end; flex-shrink:0; width:78px; }
      .am-pct-badge { font-size:11px; font-weight:700; letter-spacing:.02em; line-height:1.3; white-space:nowrap; opacity:.85; }
      @media (max-width:600px) { .am-pct-badge { display:none; } }
      /* Weekly usage trend column */
      .am-trendcell { white-space:nowrap; min-width:110px; }
      th.am-trendcell { font-size:11px; }
      .am-trend-inner { display:flex; align-items:center; gap:7px; }
      .am-spark { display:block; opacity:.85; }
      .am-trend-delta { font-size:11px; font-weight:700; white-space:nowrap; }
      .am-trend-delta-up   { color:var(--win); }
      .am-trend-delta-down { color:var(--loss); }
      .am-trend-delta-flat { color:var(--text-muted); opacity:.6; }
      .am-trend-nums { font-size:11px; color:var(--text-muted); margin-top:2px; white-space:nowrap; }
      /* PRO-locked column: blocked like a paywalled column. Blurred
         placeholder bars read as hidden data; the lock badge and the
         tinted column are one tap target that opens the paywall. */
      th.am-th-locked { color:var(--gold, #ca8a04); }
      th.am-th-locked .am-lock-ico { color:var(--gold, #ca8a04); }
      .am-cell-locked { cursor:pointer; background:rgba(202,138,4,.05); }
      .am-cell-locked:hover { background:rgba(202,138,4,.10); }
      .am-cell-locked .am-locked-blur { background:var(--text-muted); filter:blur(4px); opacity:.55; }
      .am-cell-locked .am-val-wrap { position:relative; }
      .am-lock-ico { display:inline-block; vertical-align:-2px; color:var(--gold, #ca8a04); }
      @media (max-width:600px) { .am-trendcell { min-width:80px; } .am-spark { width:44px; height:14px; } }
      /* Pinned-player comparison modal -- width grows with player count */
      .am-cmp-card { max-width:min(95vw,1760px); }
      .am-legend-body { overflow-x:auto; }
      .am-cmp-table { width:100%; border-collapse:separate; border-spacing:0; font-size:13px; margin-top:4px; }
      .am-cmp-table th, .am-cmp-table td { padding:10px 12px; border-bottom:1px solid var(--border); text-align:left; vertical-align:top; }
      .am-cmp-table thead th { border-bottom:2px solid var(--border); }
      .am-cmp-table tbody tr:hover td { background:rgba(128,128,128,.04); }
      .am-cmp-table thead th:first-child { text-align:right; font-size:11px; font-weight:800;
        letter-spacing:.06em; color:var(--text-muted); }
      /* Player header cell: headshot + name + week-range pill */
      .am-cmp-player-head { position:relative; min-width:170px; vertical-align:top; }
      .am-cmp-phead-top { display:flex; align-items:center; gap:10px; }
      .am-cmp-hs { position:relative; width:46px; height:46px; border-radius:50%; overflow:hidden; flex-shrink:0;
        display:inline-block; background:transparent; }
      /* Initials fallback: only rendered when there is no photo (or it 404s).
         Rendered via ::after so a letter can never show through a photo. */
      .am-cmp-hs-fb { display:inline-flex; align-items:center; justify-content:center; }
      .am-cmp-hs-fb::after { content:attr(data-init); font-size:15px; font-weight:800; color:var(--text-muted); }
      .am-cmp-hs img { position:absolute; inset:0; width:100%; height:100%; object-fit:cover; object-position:top; }
      .am-cmp-phead-id { min-width:0; }
      .am-cmp-phead-name { font-size:15px; font-weight:800; color:var(--text);
        white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
      .am-cmp-range { display:inline-flex; align-items:center; gap:5px; margin-top:7px; cursor:pointer;
        font-size:11px; font-weight:700; white-space:nowrap;
        color:var(--brand-blue,#3b82f6);
        background:color-mix(in srgb, var(--brand-blue,#3b82f6) 12%, transparent);
        border:1px solid color-mix(in srgb, var(--brand-blue,#3b82f6) 25%, transparent);
        border-radius:8px; padding:4px 10px; }
      .am-cmp-range:hover { background:color-mix(in srgb, var(--brand-blue,#3b82f6) 20%, transparent); }
      /* Week-range popover (season select + draggable slider) */
      .am-cmp-rangepop { position:absolute; top:calc(100% - 6px); left:8px; z-index:30; width:280px; max-width:80vw;
        background:var(--card); border:1px solid var(--border); border-radius:12px;
        box-shadow:0 12px 36px rgba(0,0,0,.20); padding:14px; }
      .am-cmp-rangepop-title { font-size:13px; font-weight:800; color:var(--text); margin-bottom:10px; }
      .am-cmp-rangepop-right { left:auto; right:8px; }
      .am-cmp-baseline-note { display:block; margin-top:7px; font-size:11px; font-weight:600; color:var(--text-muted); }
      .am-cmp-season-sel { font-weight:600; border-radius:8px; padding:5px 10px; font-size:13px;
        border:1px solid var(--border); background:var(--card); color:var(--text); width:100%; }
      .am-cmp-player-head .csd-wrap { margin-top:8px; }
      .am-cmp-rangepop .am-cmp-wkbar-wrap { margin-top:12px; }
      .am-cmp-rangepop .wk-bar { flex:unset; display:block; width:100%; }
      .am-cmp-rangepop .wk-bar-ticks { display:flex; justify-content:space-between; margin-top:4px; }
      .am-cmp-rangepop .wk-tick { font-size:11px; font-weight:700; color:var(--text-muted); }
      .am-cmp-rangepop .wk-tick:nth-child(even) { font-size:0; }
      .am-cmp-wknote { margin-top:8px; font-size:11px; font-weight:700; color:var(--text-muted); text-align:center; }
      .am-cmp-wknote-warn { color:var(--warning); }
      .am-cmp-wknote-muted { font-weight:600; opacity:.55; }
      /* Metric rows */
      .am-cmp-metric { font-weight:700; color:var(--text-muted); font-size:13px; text-align:right; white-space:nowrap; }
      .am-cmp-val { font-weight:800; font-variant-numeric:tabular-nums; font-size:15px; color:var(--text); }
      .am-cmp-best { color:var(--win); }
      .am-cmp-rank { font-size:11px; font-weight:800; color:var(--text-muted); white-space:nowrap;
        background:rgba(128,128,128,.13); border-radius:20px; padding:2px 8px; margin-left:8px; }
      .am-cmp-bar { height:6px; border-radius:4px; background:rgba(128,128,128,.16); margin-top:7px; overflow:hidden; max-width:160px; }
      .am-cmp-bar > div { height:100%; border-radius:4px; background:#f59e0b; transition:width .2s ease; }
      .am-cmp-bar > div.am-cmp-best { background:var(--win); }
      .am-cmp-gap { margin-top:4px; font-size:11px; font-weight:700; color:var(--text-muted); opacity:.8;
        font-variant-numeric:tabular-nums; min-height:15px; }
      .am-cmp-meta { display:none; }
      .am-cmp-cat-row td { font-size:11px !important; font-weight:800; text-transform:uppercase; letter-spacing:.05em;
        color:var(--text-muted); background:rgba(128,128,128,.05); padding:5px 12px !important; }
      /* Keep the metric column pinned when the table scrolls horizontally
         (many players on a narrow viewport). */
      .am-cmp-table thead th:first-child, .am-cmp-table td.am-cmp-metric { position:sticky; left:0; background:var(--card); z-index:2; border-right:1px solid var(--border); }
      .am-cmp-table thead th:first-child { z-index:3; }
      .am-cmp-table tbody tr:hover td.am-cmp-metric { background-color:var(--card); background-image:linear-gradient(rgba(128,128,128,.04), rgba(128,128,128,.04)); }
      /* YoY trend arrows - inline beside the value */
      .am-val-row { display:flex; align-items:center; gap:3px; }
      .am-trend-up   { font-size:11px; font-weight:700; color:var(--win); line-height:1; flex-shrink:0; }
      .am-trend-down { font-size:11px; font-weight:700; color:var(--loss); line-height:1; flex-shrink:0; }
      /* Pin button */
      .am-rank-cell { display:flex; align-items:center; gap:3px; }
      .am-pin-btn {
        border:none; background:none; padding:1px 2px; margin:0; line-height:1;
        cursor:pointer; color:var(--text-muted); opacity:0; transition:opacity .12s, color .12s;
        flex-shrink:0;
      }
      .am-row:hover .am-pin-btn { opacity:.55; }
      .am-pin-btn.am-pin-active { opacity:1 !important; color:var(--accent,#2563eb); }
      .am-row:focus-within .am-pin-btn { opacity:.55; }
      .am-pin-btn:focus-visible { opacity:.55; }
      @media (pointer: coarse) { .am-pin-btn { opacity:.55; } }
      .am-row.am-pinned { background:color-mix(in srgb, var(--accent) 5%, transparent); }
      .am-row.am-pinned:hover { background:color-mix(in srgb, var(--accent) 10%, transparent); }
      .am-row.am-pinned.am-owned { background:color-mix(in srgb, var(--accent) 10%, transparent); }
      .am-pin-divider td { border-bottom:2px dashed var(--accent,#2563eb) !important; padding:0 !important; height:2px !important; }
      /* Mobile: fixed layout so every pinned player fits without sideways
         scrolling. Metric labels get a fixed column; player columns share the
         rest. Rank pill + gap collapse into one meta line under the bar. The
         range popover becomes a centered sheet so it can't clip. */
      @media (max-width:600px) {
        .am-cmp-table { table-layout:fixed; font-size:13px; }
        .am-cmp-table col.am-cmp-mcol { width:82px; }
        .am-cmp-table th, .am-cmp-table td { padding:8px 4px; }
        .am-cmp-player-head { min-width:0; }
        .am-cmp-phead-top { flex-direction:column; gap:5px; text-align:center; }
        .am-cmp-hs { width:60px; height:60px; }
        .am-cmp-hs-fb::after { font-size:13px; }
        .am-cmp-phead-name { font-size:11px; white-space:normal; line-height:1.3; }
        .am-cmp-range { margin-top:2px; font-size:11px; padding:3px 7px; }
        .am-cmp-metric { font-size:11px; white-space:normal; line-height:1.35; }
        .am-cmp-val { font-size:13px; }
        .am-cmp-rank { display:none; }
        .am-cmp-gap { display:none; }
        .am-cmp-meta { display:block; margin-top:3px; font-size:11px; font-weight:700;
          color:var(--text-muted); opacity:.8; font-variant-numeric:tabular-nums; white-space:nowrap; }
        .am-cmp-bar { max-width:none; }
        .am-cmp-rangepop { position:fixed; left:50%; top:50%; transform:translate(-50%,-50%);
          width:min(320px,88vw); max-width:88vw; z-index:1200; }
      }
      /* ── Filter bar ──────────────────────────────────────────────────────── */
      .am-filter-bar {
        display:flex; align-items:center; gap:8px; flex-wrap:wrap;
        margin-bottom:8px; padding-right:4px;
      }
      .am-filter-ctrl { display:flex; align-items:center; gap:6px; flex-shrink:0; }
      .am-filter-ctrl .am-select, .am-filter-ctrl .am-sort-btn {
        padding:5px 10px; font-size:13px;
      }
      .am-filter-chips { display:flex; flex-wrap:wrap; gap:5px; flex:1; min-width:0; }
      @media (max-width:600px) {
        .am-filter-chips { flex-wrap:nowrap; overflow-x:auto; -webkit-overflow-scrolling:touch; }
      }
      .am-filter-chip {
        display:inline-flex; align-items:center; gap:4px;
        padding:3px 9px; border-radius:8px;
        border:1px solid var(--accent,#2563eb); background:color-mix(in srgb, var(--accent) 8%, transparent);
        font-size:13px; font-weight:600; color:var(--accent,#2563eb); white-space:nowrap;
      }
      .am-filter-label { font-size:11px; font-weight:700; color:var(--text-muted); white-space:nowrap; }
      .am-filter-sep { font-size:13px; color:var(--text-muted); }
      .am-age-wrap { display:flex; align-items:center; gap:4px; flex-shrink:0; }
      .am-vol-ctrl { display:flex; align-items:center; gap:6px; flex-shrink:0; }
      .am-age-input {
        padding:5px 8px; border:1px solid var(--border); border-radius:8px;
        background:var(--card); color:var(--text); font-size:13px; width:58px;
        outline:none; box-sizing:border-box;
      }
      .am-age-input:focus { border-color:var(--accent,#2563eb); }
      .am-filter-form {
        display:flex; align-items:center; gap:5px; flex-wrap:wrap;
        padding:5px 10px; border:1px solid var(--border); border-radius:10px;
        background:var(--card); box-shadow:0 2px 8px rgba(0,0,0,.08);
      }
      .am-filter-apply-btn {
        padding:5px 12px; border-radius:8px; border:none;
        background:var(--accent,#2563eb); color:#fff;
        font-size:13px; font-weight:700; cursor:pointer;
      }
      .am-filter-apply-btn:hover { opacity:.88; }
      .am-filter-cancel-btn {
        padding:5px 10px; border-radius:8px; border:1px solid var(--border);
        background:var(--card); color:var(--text-muted);
        font-size:13px; font-weight:600; cursor:pointer;
      }
      .am-filter-cancel-btn:hover { background:var(--row,rgba(0,0,0,.04)); }
      /* Preset load button in stat picker */
      .am-sp-search-wrap { padding:8px 10px 6px; border-bottom:1px solid var(--border); }
      .am-sp-search { width:100%; padding:5px 8px; font-size:13px; border:1px solid var(--border); border-radius:6px; background:var(--bg-alt,#f1f5f9); color:var(--text); outline:none; box-sizing:border-box; }
      .am-sp-search:focus { border-color:var(--accent,#2563eb); }
      .am-sp-preset-wrap { padding:6px 10px; border-bottom:1px solid var(--border); }
      .am-sp-preset-btn {
        width:100%; padding:7px 10px; border:1px solid var(--accent,#2563eb); border-radius:8px;
        background:color-mix(in srgb, var(--accent) 7%, transparent); color:var(--accent,#2563eb);
        font-size:13px; font-weight:700; cursor:pointer; text-align:center;
      }
      .am-sp-preset-btn:hover { background:color-mix(in srgb, var(--accent) 14%, transparent); }
      /* Filter column headers inserted before primary metric column */
      th.am-filter-col-hdr { border-left:1px solid var(--border); }
      /* Week range note */
      .am-week-note {
        display:flex; align-items:center; gap:6px;
        font-size:13px; font-weight:600; color:var(--text-muted);
        background:color-mix(in srgb, var(--warning) 8%, transparent); border:1px solid color-mix(in srgb, var(--warning) 25%, transparent);
        border-radius:8px; padding:6px 12px; margin-bottom:10px;
      }
      /* Graph (scatter) modal */
      .am-graph-card { max-width:1140px; max-height:97vh; }
      /* Body wraps the plot + the controls rail. Mobile (and the base
         layout) stacks them in a column, controls first; the desktop
         min-width:601px block below flips it to plot-left / rail-right. */
      .am-graph-body { display:flex; flex-direction:column; flex:1 1 auto; min-height:0; }
      .am-graph-rail { display:flex; flex-direction:column; flex:0 1 auto; min-height:0; }
      .am-graph-view-label { display:none; }
      /* The header and the mobile Settings toggle never compress; the
         controls and the plot are the two flexible regions below them. */
      .am-graph-card .am-legend-head { flex:0 0 auto; }
      .am-graph-ctrl-toggle { flex:0 0 auto; }
      .am-graph-controls {
        display:flex; flex-wrap:wrap; gap:10px 12px; align-items:flex-end;
        padding:12px 18px; border-bottom:1px solid var(--border);
        /* When the card runs out of height (mobile, Settings open) the
           controls must SCROLL inside the rail, not shrink: a flex-shrunk
           controls box left its wrapped rows overflowing visibly, and the
           plot wrap painted over the spill, burying the bottom action row
           (Download / Copy link) under the chart, untappable. Desktop's
           rail block below sets these same properties for its column. */
        flex:1 1 auto; min-height:0; overflow-y:auto;
        -webkit-overflow-scrolling:touch; overscroll-behavior:contain;
      }
      .am-graph-controls .am-gctrl { display:flex; flex-direction:column; gap:3px; flex:1 1 150px; min-width:0; }
      .am-graph-controls label {
        font-size:11px; text-transform:uppercase; letter-spacing:.04em;
        color:var(--text-muted); font-weight:700; white-space:nowrap;
      }
      .am-graph-controls select {
        font-size:13px; padding:6px 8px; border:1px solid var(--border);
        border-radius:7px; background:var(--card); color:var(--text); cursor:pointer; width:100%;
        height:32px; box-sizing:border-box;
      }
      /* Metric pickers inside the graph controls: the global .am-metric-btn
         min-width (180px) overflowed the flex cell and the label wrapped to
         two lines ("Uncatchable Tgt" / "%"), growing that one button taller
         than its row. Inside the modal the button fills its cell, stays one
         line, and truncates with an ellipsis. */
      .am-graph-controls .am-graph-picker { width:100%; min-width:0; }
      .am-graph-controls .am-graph-picker .am-metric-btn {
        width:100%; min-width:0; height:32px; box-sizing:border-box;
        white-space:nowrap; overflow:hidden;
      }
      .am-graph-controls .am-graph-picker .am-metric-btn > span {
        min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;
      }
      /* Actions get their own full-width row and wrap, instead of being
         squeezed into the position row (the old markup nested this block
         inside the position control, which clipped the TE pill and pushed
         the action buttons off the card edge). */
      .am-graph-actions { flex:1 1 100% !important; min-width:0 !important; }
      .am-graph-actions-row { display:flex; gap:6px; flex-wrap:wrap; align-items:center; }
      .am-graph-actions .am-add-stat-btn { display:inline-flex; align-items:center; gap:5px; white-space:nowrap; }
      /* Position filter bar inside the graph modal */
      .am-graph-pos-bar {
        display:flex; gap:6px; flex-wrap:nowrap;
      }
      .am-graph-pos-bar .am-pos { flex:0 0 auto; white-space:nowrap; }
      .am-graph-pos-ctrl { flex:1 1 250px !important; }
      .am-gctrl-sm { flex:0 1 96px !important; min-width:84px !important; }
      /* Zoom controls: overlay at the plot's top-right. Buttons step the
         axis (domain) zoom, the wheel zooms toward the cursor, drag pans
         and two fingers pinch (wired in _amWireGraphZoom). */
      .am-graph-zoom {
        position:absolute; top:10px; right:12px; z-index:7;
        display:flex; align-items:center; gap:2px;
        background:var(--card); border:1px solid var(--border); border-radius:10px;
        padding:2px; box-shadow:0 4px 14px rgba(0,0,0,.10);
      }
      .am-graph-zoom-btn {
        border:none; background:transparent; color:var(--text); cursor:pointer;
        font-size:15px; font-weight:700; line-height:1; min-width:28px; height:26px;
        border-radius:7px; padding:0 6px;
      }
      .am-graph-zoom-btn:hover { background:var(--row,rgba(0,0,0,.05)); }
      .am-graph-zoom-reset { font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:.03em; }
      .am-graph-zoom-pct { font-size:11px; font-weight:700; color:var(--text-muted); min-width:36px; text-align:center; }
      .am-graph-svg.am-graph-zoomed { cursor:grab; }
      .am-graph-svg.am-graph-panning { cursor:grabbing; }
      /* Plot area flexes and scrolls inside the 82vh card so controls never clip. */
      .am-graph-plot-wrap { position:relative; padding:14px 16px 16px; overflow:auto; flex:1 1 auto; min-height:0; -webkit-overflow-scrolling:touch; }
      /* Hover/tap card: player headshot + the selected stats. Uses site-theme
         vars (it's screen chrome, not part of the exported image). */
      .am-graph-hover {
        position:absolute; z-index:6; pointer-events:none; display:none;
        background:var(--tooltip-bg,var(--card)); color:var(--tooltip-fg,var(--text)); border:1px solid var(--tooltip-border,var(--border)); border-radius:var(--tooltip-radius,10px);
        box-shadow:var(--tooltip-shadow,0 10px 30px rgba(0,0,0,.30)); padding:9px 11px;
        min-width:150px; max-width:240px;
      }
      .am-graph-hover.show { display:block; }
      .am-graph-hover.pinned { pointer-events:auto; border-color:var(--accent,#f59e0b); box-shadow:0 10px 30px rgba(0,0,0,.30),0 0 0 2px color-mix(in srgb,var(--accent,#f59e0b) 25%,transparent); }
      .am-graph-hover-close { position:absolute; top:5px; right:7px; background:none; border:none; padding:2px 4px; cursor:pointer; font-size:13px; line-height:1; color:var(--text-muted); }
      .am-graph-hover-close:hover { color:var(--text); }
      .am-graph-hover-top { display:flex; align-items:center; gap:9px; }
      .am-graph-hover-hs {
        width:42px; height:42px; border-radius:8px; object-fit:cover;
        background:var(--row,rgba(0,0,0,.06)); flex-shrink:0;
      }
      .am-graph-hover-nm { font-size:13px; font-weight:800; color:var(--text); line-height:1.15; }
      .am-graph-hover-pos { font-size:11px; color:var(--text-muted); font-weight:600; margin-top:1px; }
      .am-graph-hover-stats { margin-top:7px; display:flex; flex-direction:column; gap:3px; font-size:13px; color:var(--text); }
      .am-graph-hover-stats .k { color:var(--text-muted); }
      /* Tap-to-inspect line (touch has no hover for the <title> tooltips). */
      .am-graph-tip {
        margin-top:8px; min-height:18px; text-align:center;
        font-size:13px; color:var(--text-muted); line-height:1.4;
      }
      .am-graph-tip b { color:var(--text); }
      /* Mobile controls toggle button (hidden on desktop) */
      .am-graph-ctrl-toggle {
        display:none; width:100%; padding:7px 14px;
        border:none; border-bottom:1px solid var(--border);
        background:var(--bg-alt,rgba(0,0,0,.03)); cursor:pointer;
        font-size:11px; font-weight:700; color:var(--text-muted);
        text-transform:uppercase; letter-spacing:.04em;
        align-items:center; justify-content:space-between;
      }
      .am-graph-ctrl-toggle:active { background:var(--row,rgba(0,0,0,.06)); }
      /* Controls hidden state (mobile) */
      .am-graph-controls.am-ctrl-hidden,
      .am-graph-pos-bar.am-ctrl-hidden { display:none !important; }
      @media (max-width:600px) {
        .am-graph-ctrl-toggle { display:flex; }
        .am-legend-modal { padding:8px; }
        .am-graph-card { max-height:92vh; }
        .am-graph-controls { gap:8px; padding:10px 12px; }
        .am-graph-controls .am-gctrl { flex:1 1 46%; min-width:0; }
        .am-graph-actions { flex:1 1 100% !important; }
        .am-graph-actions > div { width:100%; }
        .am-graph-actions .am-add-stat-btn { flex:1 1 0; justify-content:center; padding:8px 10px; }
        .am-graph-plot-wrap { padding:10px 10px 12px; }
        .am-graph-dot { stroke-width:1.25; }
        /* Mobile keeps the pre-rail layout exactly: the View and file rows
           dissolve (display:contents) so every action button shares one
           wrapping row, as it did when the actions were a single row. The
           two-class selector is required: .am-graph-controls .am-gctrl
           (also two classes) sets flex-direction:column on the container. */
        .am-graph-controls .am-graph-actions { display:flex; flex-direction:row; flex-wrap:wrap; gap:6px; }
        .am-graph-actions-row { display:contents; }
        /* One scroll surface on phones: the body scrolls as a single
           sheet and the controls take their natural height. The old
           layout capped the controls in their own inner scroller whose
           last row (Simple / Detailed, Download, Copy link) rendered
           half under the plot wrap, untappable until the user found and
           scrolled that invisible inner box. Nested scrollers inside a
           modal are also why settings felt like they "worked weird":
           a drag could scroll the controls, the plot, or the page
           depending on exactly where it started. */
        .am-graph-body { overflow-y:auto; -webkit-overflow-scrolling:touch; overscroll-behavior:contain; }
        /* Neither body child may flex-shrink: a shrunk rail lets the
           controls paint past its box into the plot wrap's area, which
           is the original half-buried-row bug in a new costume. With
           shrink off, the body genuinely scrolls instead. */
        .am-graph-body > * { flex-shrink:0; }
        .am-graph-controls { overflow-y:visible; flex:0 0 auto; }
        .am-graph-plot-wrap { overflow:visible; flex:0 0 auto; }
        .am-graph-loading { min-height:420px; }
      }
      /* Desktop rail layout (Kaedon 2026-10-15): the top-stacked controls
         ate ~180px and forced scrolling to see the whole graph. On desktop
         the plot takes the left and every control moves into a 238px right
         rail; the SVG is height-constrained so the full graph fits the
         card with no plot scrolling. The metric picker panels are pinned
         position:fixed by amInitSearchPicker when open, so the rail's
         overflow-y:auto cannot clip them. */
      @media (min-width:601px) {
        .am-graph-body { flex-direction:row; }
        .am-graph-rail {
          order:2; width:238px; flex:0 0 238px; min-height:0;
          border-left:1px solid var(--border); background:var(--card);
        }
        .am-graph-plot-wrap {
          order:1; flex:1 1 auto; min-width:0; overflow:hidden;
          display:flex; flex-direction:column;
        }
        #amGraphPlot {
          flex:1 1 auto; min-height:0; width:100%;
          display:flex; align-items:center; justify-content:center;
        }
        .am-graph-svg { width:100%; height:100%; max-height:100%; }
        .am-graph-controls {
          flex-direction:column; flex-wrap:nowrap; align-items:stretch;
          flex:1 1 auto; min-height:0; overflow-y:auto;
          border-bottom:none; padding:14px 16px 16px; gap:13px;
        }
        .am-graph-controls .am-gctrl { flex:0 0 auto; width:100%; }
        .am-graph-controls .am-gctrl-sm { flex:0 0 auto !important; min-width:0 !important; }
        .am-graph-pos-ctrl { flex:0 0 auto !important; }
        .am-graph-pos-bar { flex-wrap:wrap; }
        .am-graph-actions {
          flex:1 1 auto !important; display:flex; flex-direction:column; gap:6px;
          border-top:1px solid var(--border); padding-top:12px; margin-top:2px;
        }
        .am-graph-view-label { display:block; }
        .am-graph-view-row { width:100%; }
        .am-graph-mode { flex:1 1 100%; }
        .am-graph-mode .am-add-stat-btn { flex:1 1 0; justify-content:center; }
        .am-graph-file-row {
          margin-top:auto; padding-top:12px; flex-direction:column;
          align-items:stretch; flex-wrap:nowrap; width:100%;
        }
        .am-graph-file-row .am-add-stat-btn { justify-content:center; }
      }
      .am-graph-svg { width:100%; height:auto; display:block; touch-action:none; }
      .am-graph-empty { text-align:center; color:var(--text-muted); font-size:13px; padding:48px 0; }
      /* Graph loading state: a real loading screen, not the bare grey
         skeleton box the plot used to swap in while its leaderboard
         fetches ran. First load shows a framed panel with a spinner and
         a label, sized like the chart it is about to become; a re-render
         with a chart already on screen keeps that chart visible under
         the .am-graph-veil chip instead of wiping it to grey. */
      .am-graph-loading {
        display:flex; flex-direction:column; align-items:center; justify-content:center;
        gap:10px; width:100%; box-sizing:border-box; min-height:340px; height:100%;
        border:1px solid var(--border); border-radius:14px; background:var(--card);
        padding:32px 20px; text-align:center;
      }
      .am-graph-load-title { font-size:14px; font-weight:800; color:var(--text); }
      .am-graph-load-sub { font-size:12px; color:var(--text-muted); margin-top:-6px; }
      .am-graph-spinner {
        width:30px; height:30px; border-radius:50%; flex:0 0 auto;
        border:3px solid color-mix(in srgb, var(--spinner,#38bdf8) 22%, transparent);
        border-top-color:var(--spinner,#38bdf8);
        animation:amGraphSpin .8s linear infinite;
      }
      @keyframes amGraphSpin { to { transform:rotate(360deg); } }
      @media (prefers-reduced-motion: reduce) {
        .am-graph-spinner { animation-duration:2.4s; }
      }
      .am-graph-veil {
        position:absolute; inset:0; z-index:8;
        display:flex; align-items:center; justify-content:center; gap:9px;
        background:color-mix(in srgb, var(--card) 55%, transparent);
        font-size:13px; font-weight:700; color:var(--text);
      }
      .am-graph-veil .am-graph-spinner { width:20px; height:20px; border-width:2.5px; }
      .am-graph-plot-wrap.am-graph-busy .am-graph-zoom { visibility:hidden; }
      .am-graph-axis { stroke:var(--border); }
      .am-graph-tick { fill:var(--text-muted); font-size:11px; }
      .am-graph-axislbl { fill:var(--text); font-size:11px; font-weight:700; }
      .am-graph-ptlbl { fill:var(--text-muted); font-size:11px; pointer-events:none; }
      .am-graph-dot { cursor:pointer; transition:fill-opacity .12s; }
      .am-graph-dot:hover { fill-opacity:1 !important; }

      /* ── Graph entrance animations ──────────────────────────────────
         Dots pop in staggered (best-ranked first), labels rise after them,
         trend + quadrants + headline fade in. Replays on every re-render so
         swapping metrics feels alive. */
      @keyframes amDotIn { from { opacity:0; transform:scale(.25); } to { opacity:1; transform:scale(1); } }
      @keyframes amFadeUp { from { opacity:0; transform:translateY(5px); } to { opacity:1; transform:none; } }
      @keyframes amFadeIn { from { opacity:0; } to { opacity:1; } }
      .am-graph-svg .am-graph-dot {
        transform-box:fill-box; transform-origin:center;
        animation:amDotIn .5s cubic-bezier(.2,.75,.3,1.15) backwards;
      }
      .am-graph-svg .am-graph-lbl { animation:amFadeUp .45s ease-out backwards; }
      .am-graph-svg .am-graph-trend, .am-graph-svg .am-graph-quad { animation:amFadeIn .6s ease-out backwards; animation-delay:.55s; }
      .am-graph-svg .am-graph-headline { animation:amFadeUp .5s ease-out backwards; animation-delay:.12s; }
      /* Scoped re-animation: a toggle rebuilds the whole SVG, but only the
         layer that changed replays its entrance. */
      .am-graph-svg.am-anim-quadrants .am-graph-dot, .am-graph-svg.am-anim-quadrants .am-graph-lbl,
      .am-graph-svg.am-anim-quadrants .am-graph-trend, .am-graph-svg.am-anim-quadrants .am-graph-headline { animation:none !important; }
      .am-graph-svg.am-anim-labels .am-graph-dot, .am-graph-svg.am-anim-labels .am-graph-trend,
      .am-graph-svg.am-anim-labels .am-graph-quad, .am-graph-svg.am-anim-labels .am-graph-headline { animation:none !important; }
      .am-graph-svg.am-anim-mode .am-graph-trend, .am-graph-svg.am-anim-mode .am-graph-headline { animation:none !important; }
      .am-graph-svg.am-anim-none .am-graph-dot, .am-graph-svg.am-anim-none .am-graph-lbl,
      .am-graph-svg.am-anim-none .am-graph-trend, .am-graph-svg.am-anim-none .am-graph-quad,
      .am-graph-svg.am-anim-none .am-graph-headline { animation:none !important; }
      @media (prefers-reduced-motion: reduce) {
        .am-graph-svg .am-graph-dot, .am-graph-svg .am-graph-lbl,
        .am-graph-svg .am-graph-trend, .am-graph-svg .am-graph-quad,
        .am-graph-svg .am-graph-headline,
        .am-graph-svg[class*=am-anim-] .am-graph-dot, .am-graph-svg[class*=am-anim-] .am-graph-lbl,
        .am-graph-svg[class*=am-anim-] .am-graph-trend, .am-graph-svg[class*=am-anim-] .am-graph-quad,
        .am-graph-svg[class*=am-anim-] .am-graph-headline { animation:none !important; }
      }
      /* og=1 social-preview screenshots must capture the finished frame, never
         a mid-animation one. */
      html.og-render .am-graph-svg .am-graph-dot, html.og-render .am-graph-svg .am-graph-lbl,
      html.og-render .am-graph-svg .am-graph-trend, html.og-render .am-graph-svg .am-graph-quad,
      html.og-render .am-graph-svg .am-graph-headline,
      html.og-render .am-graph-svg[class*=am-anim-] .am-graph-dot, html.og-render .am-graph-svg[class*=am-anim-] .am-graph-lbl,
      html.og-render .am-graph-svg[class*=am-anim-] .am-graph-trend, html.og-render .am-graph-svg[class*=am-anim-] .am-graph-quad,
      html.og-render .am-graph-svg[class*=am-anim-] .am-graph-headline { animation:none !important; }

      /* ── Simple / Detailed mode segmented control ─────────────────── */
      .am-graph-mode { display:flex; border:1px solid var(--border); border-radius:9px; overflow:hidden; }
      .am-graph-mode .am-add-stat-btn { border:none !important; border-radius:0 !important; }
      .am-graph-mode .am-add-stat-btn + .am-add-stat-btn { border-left:1px solid var(--border) !important; }
      .am-graph-mode .am-add-stat-btn.am-active { background:var(--accent); border-color:var(--accent); color:#fff; }
      /* og=1 social-preview render mode: turn the graph modal into a clean,
         full-bleed 1200x630 dark canvas with the scatter centered. Rather than
         hiding the modal's own ancestors (which would also hide the modal), we
         lay an opaque, top-of-stack overlay over the whole page. Used by
         /metrics/og.png (headless screenshot). */
      html.og-render, html.og-render body { background:#eef2f7 !important; margin:0 !important; padding:0 !important; overflow:hidden !important; }
      html.og-render #appSplash { display:none !important; }
      /* Any transform on an ancestor would make position:fixed relative to it,
         not the viewport -- neutralize so the overlay truly fills the frame. */
      html.og-render #app-scale { transform:none !important; }
      html.og-render #amGraphModal {
        position:fixed !important; inset:0 !important; z-index:2147483600 !important; display:flex !important;
        align-items:center !important; justify-content:center !important;
        background:radial-gradient(circle at 50% 0%, #ffffff 0%, #e2e8f0 75%) !important; padding:0 !important;
      }
      html.og-render .am-graph-card {
        width:1200px !important; height:630px !important; max-width:1200px !important; max-height:630px !important;
        border:none !important; border-radius:0 !important; box-shadow:none !important;
        background:transparent !important; display:flex !important; flex-direction:column !important;
      }
      html.og-render .am-legend-head, html.og-render .am-graph-controls,
      html.og-render .am-graph-zoom, html.og-render .am-graph-rail,
      html.og-render #amGraphHover, html.og-render #amGraphTip, html.og-render #amGraphVeil { display:none !important; }
      html.og-render .am-graph-body { display:block !important; }
      html.og-render .am-graph-plot-wrap {
        flex:1 1 auto !important; display:flex !important; align-items:center !important; justify-content:center !important;
        padding:18px !important; overflow:hidden !important;
      }
      html.og-render #amGraphPlot { width:100%; display:flex; align-items:center; justify-content:center; }
      html.og-render .am-graph-svg { width:auto !important; height:594px !important; max-width:1164px !important; }

      /* ── Advanced Metrics mobile visual rework ──────────────────────────
         Command strip, expanding icon search, solid + Metric button,
         fading preset rail, wrapping chips, collapsible field averages,
         sticky player column. (The old icon-button header and the
         search+season row were replaced by the command-bar rework;
         the rules below that still apply are kept.) */
      .am-clear-link { display:none; }
      @media (max-width:600px) {
        /* 1. Command strip: compact title, icon actions, labeled menu rows. */
        .am-cmdbar { margin:0 -4px; padding:2px 4px 0; }
        .am-cmd-title { font-size:20px; }
        .am-more-menu .am-legend-btn { padding:10px 12px; }
        .am-more-menu .am-legend-btn svg { width:16px; height:16px; }
        /* 2. Search input rides a touch larger in the expanded bar box
           so iOS does not zoom on focus. */
        #amSearchExpand .am-search-input { font-size:15px; }
        /* 3. + Metric: solid outlined button matching the position pills,
           not the near-invisible dashed ghost. 8px radius per --radius-pill. */
        #amAddStatBtn {
          border:1px solid var(--border); border-radius:8px; background:var(--card);
          color:var(--text); padding:6px 14px; font-size:13px; font-weight:600;
        }
        #amAddStatBtn:hover { border-color:var(--accent,#2563eb); color:var(--accent,#2563eb); }
        /* 4. Decide presets: edge fade so the rail reads as swipeable.
           (The "Decide:" label was removed from the markup by the desktop
           rework; the group keeps aria-label="Decision views".) */
        .am-decisions {
          -webkit-mask-image:linear-gradient(to right,#000 88%,transparent 100%);
          mask-image:linear-gradient(to right,#000 88%,transparent 100%);
        }
        /* 5. Added-metric chips ride one flat line like the presets rail:
           no wrapping, sideways scroll with the same edge fade; Clear
           becomes a text link pinned beside the rail. */
        .am-compare-bar { flex-wrap:nowrap; }
        .am-compare-chips {
          flex-wrap:nowrap; overflow-x:auto; -webkit-overflow-scrolling:touch;
          padding-bottom:2px;
          -webkit-mask-image:linear-gradient(to right,#000 88%,transparent 100%);
          mask-image:linear-gradient(to right,#000 88%,transparent 100%);
        }
        .am-compare-chips .am-chip { flex-shrink:0; }
        #amClearExtrasBtn { display:none !important; }
        .am-clear-link {
          display:none; border:0; background:none; padding:6px 4px; cursor:pointer;
          color:var(--text-muted); font-size:13px; font-weight:600;
          text-decoration:underline; text-underline-offset:3px; white-space:nowrap;
        }
        .am-clear-link.am-clear-link-show { display:inline-block; }
        /* 6. Field averages: collapsed one-liner, tap to expand the grid. */
        .am-avg-note { margin:2px 0 8px; }
        .am-avg-toggle {
          display:flex; align-items:center; justify-content:space-between; gap:8px;
          width:100%; padding:10px 2px; background:none; border:0; cursor:pointer;
          font-size:13px; color:var(--text-muted); text-align:left;
        }
        .am-avg-toggle #amAvgToggleText b, .am-avg-toggle #amAvgToggleText strong { color:var(--text); }
        .am-avg-toggle svg { flex-shrink:0; color:var(--text-muted); transition:transform .15s ease; }
        .am-avg-note.am-avg-open .am-avg-toggle svg { transform:rotate(180deg); }
        .am-avg-full { display:none; }
        .am-avg-note.am-avg-open .am-avg-grid {
          display:grid; grid-template-columns:1fr 1fr; gap:6px 14px;
          padding:2px 2px 10px; font-size:13px; color:var(--text-muted);
        }
        .am-avg-cell b, .am-avg-cell strong { color:var(--text); font-weight:600; }
        /* 7. Results table: edge fade on horizontal scroll, ONLY while
           the table actually overflows (the schema JS toggles
           .am-has-overflow from the wrap's scrollWidth). A table that
           fits keeps its last column fully opaque. */
        .am-table-wrap.am-has-overflow {
          -webkit-mask-image:linear-gradient(to right,#000 92%,transparent 100%);
          mask-image:linear-gradient(to right,#000 92%,transparent 100%);
        }
      }

      /* ── Advanced Metrics desktop visual rework ───────────────────────────
         Kaedon-approved mockup: icon-only header actions, no all-caps control
         labels, compact control rows, solid + Metric / + Filter buttons,
         Usage-trends / My-roster toggle chips, unlabeled preset pills,
         single-row week range, Clear-all text link, collapsible field
         averages. The data table and all data logic are untouched.
         Rules that would change the approved mobile look stay inside
         min-width:601px; the rest are safe to share.
         (Superseded in part by the command-bar rework: the .am-head toolbar
         became the .am-cmdbar strip and the toolbar rows became the filter
         sheet. The toggle-chip, preset, week-range, clear-link, and field
         average rules below still apply.) */
      /* 1. Overflow menu rows: icon + label (labels live in title attributes). */
      .am-more-menu .am-legend-btn { padding:10px 12px; }
      .am-more-menu .am-legend-btn svg { width:16px; height:16px; }
      /* 2. Chips row: the Clear-all text link replaces the ghost button
         everywhere now (JS already toggles .am-clear-link-show). */
      #amClearExtrasBtn { display:none !important; }
      .am-clear-link {
        display:none; border:0; background:none; padding:6px 4px; cursor:pointer;
        color:var(--text-muted); font-size:13px; font-weight:600;
        text-decoration:underline; text-underline-offset:3px; white-space:nowrap;
      }
      .am-clear-link:hover { color:var(--loss); }
      .am-clear-link.am-clear-link-show { display:inline-block; }
      /* 3. Toggle chips replace the native checkboxes on desktop. The real
         checkbox stays inside the label (visually hidden) so every existing
         change-listener keeps working with zero JS changes. */
      .am-toggle-chip { position:relative; color:var(--text-muted); }
      .am-toggle-chip .am-toggle-input {
        position:absolute; opacity:0; width:1px; height:1px; margin:0; pointer-events:none;
      }
      .am-toggle-chip .am-toggle-box {
        width:14px; height:14px; flex-shrink:0;
        border:1.5px solid color-mix(in srgb, var(--text-muted) 55%, transparent);
        border-radius:4px; display:inline-flex; align-items:center; justify-content:center;
        font-size:11px; line-height:1; color:transparent; background:transparent;
        transition:background .12s, border-color .12s, color .12s;
      }
      .am-toggle-chip .am-toggle-input:checked + .am-toggle-box {
        background:var(--accent,#2563eb); border-color:var(--accent,#2563eb); color:#fff;
      }
      .am-toggle-chip .am-toggle-input:checked ~ .am-toggle-text { color:var(--text); font-weight:700; }
      .am-toggle-chip:focus-within { outline:2px solid var(--accent,#2563eb); outline-offset:1px; }
      @media (max-width:600px) {
        /* Mobile keeps the native checkbox look from the approved mobile rework. */
        .am-toggle-chip { color:var(--text); }
        .am-toggle-chip .am-toggle-input {
          position:static; opacity:1; width:14px; height:14px; pointer-events:auto;
        }
        .am-toggle-chip .am-toggle-box { display:none; }
        .am-toggle-chip .am-toggle-text { font-weight:600; }
      }
      @media (min-width:601px) {
        /* 4. Command bar: title left, actions right; metric picker full width. */
        .am-cmdbar { margin:0 -4px; padding:2px 4px 0; }
        #amMetricBtn { width:100%; min-width:0; }
        /* Graph modal metric pickers: same search-picker UI, full width of the control. */
        .am-graph-picker { width:100%; }
        .am-graph-picker .am-metric-btn { width:100%; min-width:0; justify-content:space-between; }
        /* 5. Sheet buttons stay solid; the redundant "Custom" echo hides. */
        #amActiveSet { display:none; }
        #amAddStatBtn, #amAddFilterBtn, #amSaveSetBtn, #amDeleteSetBtn {
          border:1px solid var(--border); border-radius:var(--radius-pill,8px);
          background:var(--card); color:var(--text);
          padding:6px 14px; font-size:13px; font-weight:600;
        }
        #amAddStatBtn:hover, #amAddFilterBtn:hover, #amSaveSetBtn:hover {
          border-color:var(--accent,#2563eb); color:var(--accent,#2563eb);
        }
        #amDeleteSetBtn:hover { border-color:var(--loss); color:var(--loss); }
        /* 6. Presets: no label in the markup; keep the rail tidy. */
        .am-decisions { margin:8px 0 2px; }
        /* 7. What-changed bar, quieter. (No head margin-bottom: the bar
           is slim now and the groups live in the popover.) */
        .am-movers { padding:8px 14px; }
        /* 8. Week range: quick pills + slim slider in one compact row. */
        #amWeekCtrl { display:flex; flex-direction:row; align-items:center; gap:14px; }
        #amWeekCtrl .am-weekbar-head { flex:0 0 auto; }
        #amWeekCtrl .am-weekbar-head .am-ctrl-label { display:none; }
        #amWkBarHost { flex:1 1 auto; min-width:0; }
        /* Slimmer slider, scoped to this host so the shared wk-bar keeps its
           size in the player and compare modals. */
        #amWkBarHost .wk-bar-track { height:24px; }
        #amWkBarHost .wk-bar-bg { top:8px; bottom:8px; }
        #amWkBarHost .wk-bar-sel { top:8px; bottom:8px; }
        #amWkBarHost .wk-bar-grip { height:22px; width:20px; }
        #amWkBarHost .wk-bar-grip-l { margin-left:-10px; }
        #amWkBarHost .wk-bar-grip-r { margin-right:-10px; }
        /* 9. Field averages: collapsed one-liner, chevron expands the grid. */
        .am-avg-note { margin:2px 0 8px; }
        .am-avg-toggle {
          display:flex; align-items:center; justify-content:space-between; gap:8px;
          width:100%; padding:8px 2px; background:none; border:0; cursor:pointer;
          font-size:13px; color:var(--text-muted); text-align:left;
        }
        .am-avg-toggle #amAvgToggleText b { color:var(--text); }
        .am-avg-toggle svg { flex-shrink:0; color:var(--text-muted); transition:transform .15s ease; }
        .am-avg-note.am-avg-open .am-avg-toggle svg { transform:rotate(180deg); }
        .am-avg-full { display:none; }
        .am-avg-note.am-avg-open .am-avg-grid {
          display:grid; grid-template-columns:repeat(auto-fill,minmax(220px,1fr));
          gap:6px 18px; padding:2px 2px 10px; font-size:13px; color:var(--text-muted);
        }
        .am-avg-cell b { color:var(--text); font-weight:600; }
      }
      /* ── Advanced Metrics command bar rework (A) ──────────────────────────
         Progressive disclosure: a slim sticky strip up top (title + search /
         filter / overflow), the metric picker, position segmented control,
         and decision presets always visible. Everything else (time, players,
         metrics, filters, sets, view) lives in one filter sheet behind the
         filter icon. Uses existing site vars so light/dark themes keep working. */
      .am-cmd-shell { position:relative; }
      .am-cmdbar {
        position:sticky; top:0; z-index:60;
        display:flex; align-items:center; gap:8px;
        padding:6px 2px; background:var(--card);
      }
      .am-cmd-title {
        flex:1 1 auto; min-width:0; margin:0; text-align:left;
        font-size:22px; font-weight:800; letter-spacing:-0.02em; color:var(--text);
        white-space:nowrap; overflow:hidden; text-overflow:ellipsis;
      }
      .am-cmd-title::after { content:none; display:none; }
      .am-cmd-actions { display:flex; align-items:center; gap:4px; flex-shrink:0; }
      .am-cmd-btn {
        position:relative; display:inline-flex; align-items:center; justify-content:center;
        width:36px; height:36px; border:1px solid transparent; border-radius:10px;
        background:transparent; color:var(--text); cursor:pointer;
      }
      .am-cmd-btn:hover { background:var(--row,rgba(0,0,0,.05)); }
      .am-cmd-btn[aria-expanded="true"] { background:var(--row,rgba(0,0,0,.06)); border-color:var(--border); }
      /* Command-bar tooltips open DOWNWARD. The shared [data-tooltip] bubble
         renders above its trigger, but this bar sits at the top of the first
         card, flush under the sticky top nav: the bubble needs ~41px above
         the button and only ~19px is clear, so most of it (text included)
         slid behind the opaque nav (z 100) -- the bar's own sticky stacking
         context (z 60) traps the bubble's z-index under the nav, leaving
         just the bubble's bottom sliver visible. Downward keeps the bubble
         inside the card, the same direction the overflow menu opens. */
      .am-cmdbar .am-cmd-btn[data-tooltip]:hover::after,
      .am-cmdbar .am-cmd-btn[data-tooltip]:focus-visible::after {
        bottom:auto; top:100%; margin-bottom:0; margin-top:6px;
      }
      /* The overflow button hugs the card's right edge, so the centered
         bubble spills ~21px past the card and the viewport and clips its
         own text ("More actio..."). Right-align its bubble to the
         button's right edge; the other buttons sit far enough inboard
         that centering never reaches the edge. */
      #amMoreToggle[data-tooltip]:hover::after,
      #amMoreToggle[data-tooltip]:focus-visible::after {
        left:auto; right:0; transform:none;
      }
      /* The filter sheet's close button reads too tall at the shared 36px
         command size; pin it shorter with its own box model. */
      #amSheetClose {
        width:30px; height:30px; padding:0; box-sizing:border-box;
        border-radius:8px; line-height:1; flex-shrink:0;
      }
      .am-filter-badge {
        position:absolute; top:1px; right:0;
        min-width:18px; height:18px; padding:0 5px; box-sizing:border-box;
        display:inline-flex; align-items:center; justify-content:center;
        background:var(--accent,#2563eb); color:#fff;
        font-size:11px; font-weight:800; line-height:1; border-radius:10px;
      }
      .am-filter-badge[hidden] { display:none; }
      .am-more-menu {
        position:absolute; top:calc(100% + 4px); right:0; z-index:70;
        min-width:180px; padding:6px;
        background:var(--card); border:1px solid var(--border); border-radius:12px;
        box-shadow:0 12px 32px rgba(0,0,0,.18);
        display:flex; flex-direction:column; gap:2px;
      }
      .am-more-menu[hidden] { display:none; }
      .am-more-menu .am-legend-btn {
        display:flex; align-items:center; gap:10px; width:100%;
        padding:10px 12px; border:0; border-radius:8px; background:transparent;
        color:var(--text); font-size:13px; font-weight:600; cursor:pointer; text-align:left;
      }
      .am-more-menu .am-legend-btn:hover { background:var(--row,rgba(0,0,0,.05)); }
      /* Player search lives in the command bar and expands leftward out
         of its icon, mirroring the top nav search: the shared
         .nav-search-* classes supply the collapsed icon box and the
         :focus-within width transition (240px, narrower at small
         widths). The actions group is pinned to the bar's right edge,
         so the widening box grows left while the graph / filter / more
         buttons stay put. These rules only align the collapsed box with
         the .am-cmd-btn geometry (36px, 10px radius). */
      .am-search-expand { flex-shrink:0; }
      .am-search-expand .nav-search-inner {
        width:36px; height:36px; border:1px solid transparent; border-radius:10px;
      }
      .am-search-expand .nav-search-inner:hover { background:var(--row,rgba(0,0,0,.05)); }
      .am-search-expand:focus-within .nav-search-inner { border-radius:var(--radius, 10px); }
      /* Positions as one segmented unit; the buttons keep .otc-day-filter so the
         existing active-state JS keeps working untouched. */
      .am-positions.am-segmented {
        gap:0; padding:0; overflow:hidden; flex-wrap:nowrap;
        border:1px solid var(--border); border-radius:10px; background:var(--card);
        margin:0 0 8px;
      }
      .am-positions.am-segmented .am-pos {
        flex:1 1 0; border:0; border-radius:0; background:transparent;
        padding:8px 4px; text-align:center; color:var(--text-muted);
      }
      .am-positions.am-segmented .am-pos + .am-pos { border-left:1px solid var(--border); }
      .am-positions.am-segmented .am-pos.active {
        background:var(--text); color:var(--card);
      }
      [data-theme="dark"] .am-positions.am-segmented .am-pos.active {
        background:var(--card); color:var(--text);
      }
      /* Metric-control hosts: the + Metric wrap sits beside the position
         filters and the compare bar lands directly under that row, at every
         width. The compare host only takes space while the bar is shown
         (updateCompareBar toggles .am-compare-on with the bar's display). */
      .am-pos-row { display:flex; align-items:stretch; gap:8px; margin:0 0 8px; min-width:0; }
      .am-pos-row .am-positions.am-segmented { flex:1 1 auto; margin:0; }
      .am-add-stat-host { display:flex; }
      .am-compare-host { display:none; }
      .am-compare-host.am-compare-on { display:block; }
      .am-add-stat-host #amAddStatWrap { display:flex; }
      .am-add-stat-host #amAddStatBtn { height:100%; }
      /* Context line: tappable summary of the current filter state. */
      .am-context-line {
        display:flex; align-items:center; gap:8px;
        width:100%; margin:0 0 8px; padding:2px 0;
        border:0; border-radius:0; background:transparent;
        color:var(--text-muted); font-size:12.5px; font-weight:600; cursor:pointer; text-align:left;
      }
      .am-context-line:hover { color:var(--text); }
      /* Chip row (Rankings template): 36px position chips, a divider,
         and one Sort chip whose menu carries the sort directions; the
         row anchors the menu. Values copied from the Rankings /
         Prospects .pr-sort-chip / .rk-sort-chip rules. */
      .am-pos-row { position:relative; }
      .am-pos-row .filter-positions { gap:4px; flex-wrap:nowrap; }
      .am-pos-row .pos-pill { min-height:36px; padding:6px 13px; font-size:13px; }
      .am-vdiv { width:1px; height:22px; background:var(--border); margin:0 3px; flex:none; align-self:center; }
      .am-sort-chip { flex:none; display:inline-flex; align-items:center; gap:5px; min-height:36px; padding:6px 12px; border-radius:var(--radius-pill); border:1px solid var(--border); background:var(--card-bg); color:var(--text-muted); font:inherit; font-size:13px; font-weight:600; white-space:nowrap; cursor:pointer; }
      .am-sort-chip #amSortChipLabel { color:var(--accent); font-weight:800; }
      .am-sort-chip:hover { border-color:var(--accent); }
      .am-sort-caret { font-size:10px; line-height:1; }
      .am-sort-menu { position:absolute; right:0; top:calc(100% + 6px); z-index:1000; display:flex; flex-direction:column; gap:2px; min-width:168px; padding:5px; background:var(--card); border:1px solid var(--border); border-radius:10px; box-shadow:0 8px 24px rgba(0,0,0,0.15); }
      .am-sort-opt { border:0; background:transparent; color:var(--text-muted); font:inherit; font-size:13.5px; font-weight:600; text-align:left; padding:8px 10px; border-radius:6px; cursor:pointer; white-space:nowrap; }
      .am-sort-opt:hover { background:var(--accent-soft); }
      .am-sort-opt.active { background:var(--accent-soft); color:var(--accent); font-weight:800; }
      /* Count line (Rankings pattern): Showing count left, Glossary /
         CSV Export as small text actions right. The actions forward to
         the overflow-menu buttons, so the menu stays the single
         handler owner. */
      .am-count-row { display:flex; align-items:center; justify-content:space-between; gap:8px; margin:0 0 8px; }
      #amCount { font-size:13px; color:var(--text-muted); }
      .am-count-actions { display:flex; gap:8px; flex:none; }
      .am-text-action { display:inline-flex; align-items:center; gap:6px; padding:5px 10px; min-height:32px; background:transparent; border:1px solid var(--border); border-radius:8px; color:var(--text-muted); font-size:12.5px; font-weight:600; line-height:1; white-space:nowrap; cursor:pointer; font-family:inherit; }
      .am-text-action:hover { color:var(--text); border-color:var(--accent); }
      #amContextLineText { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
      .am-context-chev { flex-shrink:0; }
      /* Movers slim bar: the summary counts are always the bar's text;
         the detail note moved into the popover with the groups. */
      .am-movers-bolt { display:inline-flex; color:var(--accent,#2563eb); }
      .am-movers-summary { font-size:11px; color:var(--text-muted); overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
      /* Filter sheet */
      .am-sheet-backdrop {
        position:fixed; inset:0; z-index:1000; background:rgba(0,0,0,.45);
      }
      .am-sheet-backdrop[hidden] { display:none; }
      .am-filter-sheet {
        z-index:1001; background:var(--card); border:1px solid var(--border);
        color:var(--text);
      }
      .am-filter-sheet[hidden] { display:none; }
      .am-sheet-head {
        display:flex; align-items:center; justify-content:space-between;
        padding:12px 16px; border-bottom:1px solid var(--border);
      }
      .am-sheet-title { font-size:15px; font-weight:800; }
      .am-sheet-body { padding:4px 16px 20px; overflow-y:auto; }
      .am-sheet-sec { padding:12px 0; border-bottom:1px solid var(--border); }
      .am-sheet-sec:last-child { border-bottom:0; }
      .am-sheet-sec-title {
        margin:0 0 10px; font-size:11px; font-weight:700; text-transform:uppercase;
        letter-spacing:.06em; color:var(--text-muted);
      }
      .am-sheet-sec .am-season-row { margin-bottom:10px; }
      .am-sheet-sec .am-ctrl-weekbar { margin:0; }
      .am-sheet-sec .am-filter-ctrl { display:flex; align-items:center; gap:10px; margin-bottom:10px; }
      .am-sheet-sec .am-filter-ctrl:last-child { margin-bottom:0; }
      .am-sheet-sec .am-filter-label { min-width:34px; font-size:13px; font-weight:600; color:var(--text-muted); }
      .am-sheet-sec .am-vol-ctrl { display:flex; align-items:center; gap:10px; margin-bottom:10px; }
      .am-sheet-sec .am-age-wrap { display:flex; align-items:center; gap:8px; margin-bottom:10px; }
      .am-sheet-sec .am-roster-toggle { margin:0 8px 8px 0; }
      .am-sheet-sec #amAddFilterBtn { margin-bottom:10px; }
      .am-sheet-sec .am-filter-chips { margin-bottom:4px; }
      .am-sheet-sec .am-filter-chips:empty { margin-bottom:0; }
      @media (max-width:760px) {
        /* Bottom sheet on phones. Anchored above the fixed bottom dock via
           --dock-safe-bottom (56px + safe-area) so the last sections are
           never hidden behind it. */
        .am-filter-sheet {
          position:fixed; left:0; right:0;
          bottom:calc(var(--dock-safe-bottom, 0px) + 8px);
          max-height:85vh; display:flex; flex-direction:column;
          border-radius:16px;
          box-shadow:0 -12px 40px rgba(0,0,0,.25);
        }
      }
      @media (min-width:761px) {
        /* Anchored panel under the strip on desktop. .am-cmd-shell wraps the
           strip, search row, and sheet and is the positioned ancestor, so the
           panel tracks the strip. */
        .am-filter-sheet {
          position:absolute; top:calc(100% + 6px); right:0;
          width:400px; max-width:calc(100vw - 32px); max-height:72vh;
          display:flex; flex-direction:column;
          border-radius:14px; box-shadow:0 16px 48px rgba(0,0,0,.22);
        }
        .am-sheet-backdrop { background:transparent; }
      }
      @media (min-width:761px) {
        /* Desktop control grid: pair the metric picker with the position
           segmented control, keep the preset pills full width, and put the
           context line next to the What Changed banner. Mobile keeps the
           stacked full-width layout (no .am-cmd-controls styles below 761px). */
        .am-cmd-controls {
          display:grid;
          grid-template-columns:minmax(280px, 340px) minmax(0, 1fr);
          grid-template-areas:
            "metric positions"
            "strip strip"
            "chips chips"
            "pills pills"
            "tagline tagline"
            "context movers";
          gap:10px 16px;
          align-items:start;
          margin:12px 0 10px;
        }
        .am-cmd-controls .am-cmd-metric,
        .am-cmd-controls .am-pos-row,
        .am-cmd-controls .am-compare-host,
        .am-cmd-controls .am-filter-strip,
        .am-cmd-controls .am-active-wrap,
        .am-cmd-controls .am-decisions,
        .am-cmd-controls .am-preset-tagline,
        .am-cmd-controls .am-context-line,
        .am-cmd-controls .am-movers { margin:0; min-width:0; }
        .am-cmd-controls .am-cmd-metric { grid-area:metric; }
        .am-cmd-controls .am-pos-row { grid-area:positions; align-self:center; }
        .am-cmd-controls .am-filter-strip { grid-area:strip; }
        .am-cmd-controls .am-active-wrap { grid-area:chips; }
        /* The compare row only exists while extra metrics (or pinned
           compare) are showing; updateCompareBar toggles .am-has-compare
           with the bar, so the layout is unchanged when nothing is picked. */
        .am-cmd-controls.am-has-compare {
          grid-template-areas:
            "metric positions"
            "compare compare"
            "strip strip"
            "chips chips"
            "pills pills"
            "tagline tagline"
            "context movers";
        }
        .am-cmd-controls.am-has-compare .am-compare-host { grid-area:compare; }
        .am-cmd-controls .am-decisions { grid-area:pills; }
        .am-cmd-controls .am-preset-tagline { grid-area:tagline; }
        .am-cmd-controls .am-context-line { grid-area:context; width:100%; align-self:center; }
        .am-cmd-controls .am-movers { grid-area:movers; }
      }
      /* Hit-area floor (44px rule, 2026-11-14): coarse pointers only.
         The chip row grows to 44px tall so the remove-x can carry a full
         44px box inside it instead of the old 10x15px target. */
      @media (pointer: coarse) {
        .am-pill { min-height:44px; }
        .am-cmd-btn { min-width:44px; min-height:44px; }
        .am-chip { min-height:44px; }
        .am-chip-x { min-width:44px; min-height:44px; margin:0; }
        .am-add-stat-btn { min-height:44px; }
        .am-select, .am-context-line { min-height:44px; }
        .am-clear-link.am-clear-link-show {
          display:inline-flex; align-items:center; min-height:44px;
        }
      }
    </style>
    """

    script = (
            "<script>\n(function(){\n"
            "const AM_CFG = " + cfg + ";\n"
            + _AM_JS +
            "\n})();\n</script>"
    )

    return html + style + script


# Plain JS (template literals use ${...}; kept out of any f-string).
_AM_JS = r"""
  const cfg = AM_CFG;
  // PRO-gated metric/preset names + why-it-matters, for the paywall headline
  // when a free user taps a lock (resolved in paywall.js).
  window.__brProMetricInfo = cfg.proMetricInfo || {};
  window.__brProPresetInfo = cfg.proPresetInfo || {};
  // Metric display name. PRO-gated metrics are absent from cfg.metrics for
  // free viewers, so fall back to the PRO info map: a locked column header
  // must read "FPOE/G", never the raw key "ppr_over_expected_per_game".
  function _mLabel(key) {
    return (cfg.metrics[key] && cfg.metrics[key].label)
        || (cfg.proMetricInfo && cfg.proMetricInfo[key] && cfg.proMetricInfo[key].label)
        || key;
  }
  function _mLocked(key) {
    return !cfg.hasPremium && !!(
      (cfg.metrics[key] && cfg.metrics[key].pro) ||
      (cfg.proMetricInfo && cfg.proMetricInfo[key]));
  }
  // Gold lock icon for locked PRO columns, theme-colored like the PRO badge.
  // No emoji: the icon inherits the gold via .am-lock-ico.
  const _LOCK_SVG = '<span class="am-lock-ico" aria-hidden="true">'
    + '<svg width="12" height="12" viewBox="0 0 12 12" fill="none">'
    + '<rect x="2.5" y="5.5" width="7" height="5" rx="1.2" fill="currentColor"/>'
    + '<path d="M4 5.5V4a2 2 0 0 1 4 0v1.5" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>'
    + '</svg></span>';
  // paywall.js loads deferred, so the brUpsell nudge infra may not exist yet
  // while this inline script runs during the initial parse. Run fn once it
  // does (deferred scripts always run before DOMContentLoaded).
  function _whenUpsellReady(fn) {
    if (window.brUpsell || document.readyState !== 'loading') { fn(); return; }
    document.addEventListener('DOMContentLoaded', fn, { once: true });
  }
  const metricSel = document.getElementById('amMetric');
  const posWrap   = document.getElementById('amPositions');
  const searchEl  = document.getElementById('amSearch');
  const searchClear = document.getElementById('amSearchClear');
  const sortBtn   = document.getElementById('amSortBtn');
  const seasonSel = document.getElementById('amSeason');
  const seasonCtrl= document.getElementById('amSeasonMulti');
  const teamSel   = document.getElementById('amTeamFilter');
  const minGamesSel = document.getElementById('amMinGames');
  const gamesCtrl = document.getElementById('amGamesCtrl');
  const rosterWrap= document.getElementById('amRosterToggleWrap');
  const rosterChk = document.getElementById('amRosterToggle');
  const avgNote   = document.getElementById('amAvgNote');
  const avgNoteTxt= document.getElementById('amAvgNoteText');
  const tbody     = document.getElementById('amTableBody');
  const loading   = document.getElementById('amLoading');
  const empty     = document.getElementById('amEmpty');
  const tableWrap = document.querySelector('.am-table-wrap');
  if (!metricSel || !tbody) return;

  function amParseSeasons(raw) {
    return String(raw || '').split(',').map(function(s) { return s.trim(); })
      .filter(function(s) { return /^\d{4}$/.test(s); })
      .map(Number);
  }
  function amSelectedSeasons() { return amParseSeasons(state && state.season); }
  function amIsMultiSeason() { return amSelectedSeasons().length > 1; }
  function amIsCombine() { return !!(state && state.combine) && amIsMultiSeason(); }
  function amIsEachYear() { return amIsMultiSeason() && !amIsCombine(); }
  function amRowKey(r) {
    if (r && r.season != null && amIsEachYear()) return String(r.player_id) + ':' + r.season;
    return String(r && r.player_id != null ? r.player_id : '');
  }
  function amSeasonLabel(years) {
    years = (years || []).slice();
    if (!years.length) return 'Season';
    if (years.length === 1) return String(years[0]);
    if (years.length === 2) return years[0] + ' + ' + years[1];
    return years[0] + ' + ' + (years.length - 1) + ' more';
  }

  // ── Read URL params and pre-set controls so state inherits them ───────────
  (function() {
    const p = new URLSearchParams(window.location.search);
    const m = p.get('metric');
    if (m && Array.from(metricSel.options).some(o => o.value === m)) metricSel.value = m;
    const s = p.get('season');
    const allowed = new Set((cfg.seasons || []).map(Number));
    const years = amParseSeasons(s).filter(function(y) { return allowed.has(y); });
    if (years.length && seasonSel) {
      seasonSel.value = String(years[0]);
      seasonSel.dataset.multi = years.join(',');
    }
  })();

  // Hide season selector when only one season (or none) is available.
  if (seasonCtrl && (!cfg.seasons || cfg.seasons.length <= 1)) seasonCtrl.style.display = 'none';

  const PAGE_SIZE = 25;
  function _loadPins() { try { return new Set(JSON.parse(localStorage.getItem('am_pins') || '[]')); } catch { return new Set(); } }
  function _savePins() { try { localStorage.setItem('am_pins', JSON.stringify([...state.pinnedIds])); } catch {} }
  const _CUSTOM_SET_KEY = 'advanced_metrics_custom_sets_v1';
  function _loadCustomSets() {
    try { const v = JSON.parse(localStorage.getItem(_CUSTOM_SET_KEY) || '{}'); return v && typeof v === 'object' ? v : {}; }
    catch (_) { return {}; }
  }
  function _validCustomSet(raw) {
    if (!raw || !cfg.metrics[raw.primary]) return null;
    const seen = new Set([raw.primary]);
    const extras = (Array.isArray(raw.metrics) ? raw.metrics : []).filter(function(k) {
      if (!cfg.metrics[k] || seen.has(k)) return false; seen.add(k); return true;
    }).slice(0, MAX_COMPARE);
    return {primary:raw.primary, metrics:extras, position:_sanitizePosParam(raw.position), sort:raw.sort === 'asc' ? 'asc' : 'desc', minVol:raw.minVol == null ? '' : String(raw.minVol)};
  }

  // Working-view persistence: the board's current view (active preset or
  // hand-built columns, position, season, week range, sort) is kept in
  // localStorage so a reload - stale-page auto-refresh, app update, manual -
  // lands back on the same metrics instead of resetting to the last preset.
  // Written from syncURL() (the choke point view changes flow through) plus
  // the few paths that skip syncURL: column add/remove/clear, sort, preset
  // load, and saved-set apply.
  const _AM_VIEW_KEY = 'amViewV1';
  function _persistAmView() {
    try {
      localStorage.setItem(_AM_VIEW_KEY, JSON.stringify({
        v: 1,
        preset: _activePresetId || null,
        metric: state.metric,
        extraMetrics: state.extraMetrics.slice(),
        position: state.position,
        season: state.season,
        weekRange: state.weekRange,
        weekStart: state.weekStart,
        weekEnd: state.weekEnd,
        sortBy: state.sortBy,
        sortDir: state.sortDir,
      }));
    } catch (e) {}
  }
  function _loadAmView() {
    let v = null;
    try { v = JSON.parse(localStorage.getItem(_AM_VIEW_KEY) || 'null'); } catch (e) { return null; }
    if (!v || typeof v !== 'object' || v.v !== 1) return null;
    // The primary metric must still exist; anything unrecognized is dropped
    // the same way _validCustomSet sanitizes a saved set. Corrupt or stale
    // views return null and the caller falls back to today's landing rules.
    if (!v.metric || !cfg.metrics[v.metric]) return null;
    const seen = new Set([v.metric]);
    const extras = (Array.isArray(v.extraMetrics) ? v.extraMetrics : []).filter(function(k) {
      if (!cfg.metrics[k] || seen.has(k)) return false; seen.add(k); return true;
    }).slice(0, MAX_COMPARE);
    const wk = function(n) { const x = Number(n); return Number.isFinite(x) && x >= 1 && x <= 18 ? x : null; };
    const range = ['last4', 'last8', 'last12', 'custom'].includes(v.weekRange) ? v.weekRange : '';
    const ws = wk(v.weekStart), we = wk(v.weekEnd);
    return {
      preset: (typeof v.preset === 'string' && _PRESETS[v.preset]) ? v.preset : null,
      metric: v.metric,
      extraMetrics: extras,
      position: _sanitizePosParam(v.position),
      season: typeof v.season === 'string' ? v.season : '',
      weekRange: (range === 'custom' && (ws == null || we == null)) ? '' : range,
      weekStart: ws, weekEnd: we,
      sortBy: (v.sortBy === 'name' || v.sortBy === 'games' || cfg.metrics[v.sortBy]) ? v.sortBy : v.metric,
      sortDir: v.sortDir === 'asc' ? 'asc' : 'desc',
    };
  }

  const _initParams = new URLSearchParams(window.location.search);

  // Position selection: state.position is 'ALL' or a comma-joined subset
  // ('RB,WR') - the segmented control toggles membership, so several
  // positions can be on at once. These helpers keep every consumer
  // (render, URL, saved views, presets, graph seeding) on one encoding.
  const _POS_ORDER = ['QB', 'RB', 'WR', 'TE'];
  function _posList() {
    if (!state.position || state.position === 'ALL') return [];
    return state.position.split(',').filter(function(p) { return _POS_ORDER.indexOf(p) >= 0; });
  }
  function _posLabel() {
    const l = _posList();
    return l.length ? l.join('/') : 'Field';
  }
  function _setPositions(list) {
    const s = _POS_ORDER.filter(function(p) { return (list || []).indexOf(p) >= 0; });
    state.position = s.length ? s.join(',') : 'ALL';
  }
  function _sanitizePosParam(raw) {
    if (!raw) return 'ALL';
    const parts = String(raw).split(',');
    const s = _POS_ORDER.filter(function(p) { return parts.indexOf(p) >= 0; });
    return s.length ? s.join(',') : 'ALL';
  }
  // Drop selected positions the current metric does not cover; if none
  // survive, fall back to All (the old single-position rule, generalized).
  function _narrowPositionsToMetric() {
    const cur = _posList();
    if (!cur.length) return;
    const rel = new Set(relevantPositions(state.metric));
    _setPositions(cur.filter(function(p) { return rel.has(p); }));
  }
  // Refresh the custom picker's button label after a programmatic
  // metricSel.value set (which fires no 'change' event).
  function _syncMetricPickerLabel() {
    if (metricSel && metricSel._amSyncLabel) metricSel._amSyncLabel();
  }

  function syncURL() {
    const p = new URLSearchParams();
    if (state.metric) p.set('metric', state.metric);
    if (_activePresetId) p.set('preset', _activePresetId);
    if (state.position && state.position !== 'ALL') p.set('pos', state.position);
    if (state.season) p.set('season', state.season);
    if (state.combine && amIsMultiSeason()) p.set('combine', '1');
    if (state.minVol) p.set('minvol', String(state.minVol));
    if (state.team) p.set('team', state.team);
    const urlRange = resolveWeekRange();
    if (isMetricWeeklyCapable() && urlRange.ws != null && urlRange.we != null) {
      p.set('week_start', String(urlRange.ws)); p.set('week_end', String(urlRange.we));
    }
    const qs = p.toString();
    history.replaceState(null, '', qs ? '?' + qs : window.location.pathname);
    _persistAmView();
  }

  const state = { metric: metricSel.value,
                  position: _initParams.get('pos') || 'ALL',
                  sortDir: 'desc', sortBy: metricSel.value, rows: [], search: '',
                  season: (seasonSel && (seasonSel.dataset.multi || seasonSel.value)) || '',
                  combine: (_initParams.get('combine') || '') === '1' || (_initParams.get('combine') || '').toLowerCase() === 'true',
                  minVol: _initParams.get('minvol') || '',
                  rosterOnly: false, page: 0,
                  team: _initParams.get('team') || '',
                  fetching: false, volCol: 'games',
                  weekRange: '',       // '', 'last4', 'last8', 'last12', 'custom'
                  weekStart: null,     // resolved numeric week start
                  weekEnd: null,       // resolved numeric week end
                  extraMetrics: [],     // up to 4 extra metric keys
                  extraData: {},        // key -> { byId:{player_id->value}, maxAbs }
                  playerPos: {},        // player_id -> position (for positional ranks/bounds)
                  extraPrevData: {},    // key -> { player_id -> prev-season value }
                  prevData: {},         // player_id -> previous-season value (for YoY trend)
                  showTrends: false,    // weekly usage trend column toggle
                  trendsBySeason: {},   // seasonKey -> { player_id -> trend obj }
                  trendsFailed: {},     // seasonKey -> true after a failed trends fetch (retried on toggle)
                  ageMin: '', ageMax: '',
                  comboFilters: [],     // [{key, op, val}]
                  filterColKeys: new Set(), // keys auto-shown as compact cols when used in filters
                  cmpSeasons: {},       // player_id -> season override in the Compare modal
                  cmpRanges: {},        // player_id -> week-range key ('' | 'first' | 'second' | 'last4' | 'custom')
                  cmpWk: {},            // player_id -> { start, end } for custom ranges
                  requestToken: 0,       // invalidates responses from an older schema/selection
                  _boardSig: null,       // signature of the last successfully loaded board (idempotent reloads)
                  pinnedIds: _loadPins() };
  // {kind, index} whose chip editor is open. Declared with state on
  // purpose: amRenderActiveChips() runs during init (below), long before
  // the chip-editor section, and its empty-chips path calls
  // amCloseChipEditor() — a `let` declared down there is still in the
  // temporal dead zone at that call and throws a ReferenceError that
  // kills the rest of the page script.
  let _amEditorChip = null;
  // Seven displayed metrics means six comparisons plus the primary.
  const MAX_COMPARE = Math.max(6, ...Object.values(cfg.presets || {}).map(p => (p.metrics || []).length - 1));
  // Multi-position subsets ('RB,WR') ride in the same field; normalize
  // whatever the URL carried before anything reads state.position.
  state.position = _sanitizePosParam(state.position);
  const _amCmpWeekly = {};  // `${pid}_${season}` -> weekly series (Compare modal week ranges)
  const _amCmpSeason = {};   // `${pid}_${season}` -> season-level metrics (non-page seasons)
  let _amCmpToken = 0;       // guards against overlapping/stale re-renders while dragging
  let _amCmpRangePop = null; // player_id whose week-range popover is open in the Compare modal

  // Fetch JSON with a hard timeout so a slow/overloaded endpoint can't leave the
  // Compare modal stuck on "Loading…" forever; on timeout/failure resolve null.
  function _amCmpFetch(url, ms, mode) {
    const ctl = (typeof AbortController !== 'undefined') ? new AbortController() : null;
    const t = ctl ? setTimeout(function() { ctl.abort(); }, ms || 8000) : null;
    return fetch(url, ctl ? { signal: ctl.signal } : undefined)
      .then(function(r) {
        // In 'pro' mode a 403 means the metric is PRO-gated: surface a
        // distinct signal so the column can render locked, not empty.
        if (mode === 'pro' && r.status === 403) return { proLocked: true };
        return r.ok ? r.json() : null;
      })
      .catch(function() { return null; })
      .finally(function() { if (t) clearTimeout(t); });
  }

  // Resolve a week-range key into [lo, hi] against the season's last played week.
  function _amCmpBounds(range, wk, maxWk) {
    maxWk = maxWk || 18;
    if (range === 'custom') {
      const a = Math.min(maxWk, Math.max(1, Math.round(Number(wk && wk.start) || 1)));
      const b = Math.min(maxWk, Math.max(1, Math.round(Number(wk && wk.end) || maxWk)));
      return [Math.min(a, b), Math.max(a, b)];
    }
    if (range === 'first')  return [1, Math.ceil(maxWk / 2)];
    if (range === 'second') return [Math.ceil(maxWk / 2) + 1, maxWk];
    if (range === 'last4')  return [Math.max(1, maxWk - 3), maxWk];
    return [1, maxWk];
  }

  // Aggregate weekly rows over [lo,hi] into the week-sliceable metric keys, using
  // the SAME formulas as the server's _WEEKLY_METRICS (advanced_metrics.py) so a
  // range here matches the week-range leaderboard exactly. Provider-only metrics
  // such as PFF grades and role score remain unavailable in range mode.
  function _amCmpAgg(weeks, lo, hi) {
    const sel = (weeks || []).filter(w => { const wk = Number(w.week); return wk >= lo && wk <= hi; });
    const out = { _games: sel.length };
    if (!sel.length) return out;
    let snap = 0, snapN = 0, ts = 0, tsN = 0;
    let tgt = 0, rec = 0, car = 0, tch = 0, recYds = 0, rushYds = 0;
    let rzTgt = 0, rzCar = 0;
    sel.forEach(w => {
      const sp = parseFloat(w.snap_pct); if (!isNaN(sp)) { snap += sp; snapN++; }
      const tsv = parseFloat(w.target_share); if (!isNaN(tsv)) { ts += tsv; tsN++; }
      tgt += Number(w.targets || 0); rec += Number(w.receptions || 0);
      car += Number(w.carries || 0); tch += Number(w.touches || 0);
      recYds += Number(w.rec_yards || 0); rushYds += Number(w.rush_yards || 0);
      rzTgt += Number(w.rz_targets || 0); rzCar += Number(w.rz_carries || 0);
    });
    const n = sel.length;
    const div = (a, b) => b > 0 ? a / b : null;
    let pprPts = 0;
    sel.forEach(w => { pprPts += Number(w.ppr_pts || 0); });
    out.snap_share = snapN ? (snap / snapN) / 100 : null;
    out.target_share = tsN ? (ts / tsN) : null;
    out.yards_per_target = div(recYds, tgt);
    out.yards_per_reception = div(recYds, rec);
    out.catch_rate = div(rec, tgt);
    out.yards_per_carry = div(rushYds, car);
    out.yards_per_touch = div(recYds + rushYds, tch);
    out.targets_per_game = div(tgt, n);
    out.receptions_per_game = div(rec, n);
    out.rec_yards_per_game = div(recYds, n);
    out.carries_per_game = div(car, n);
    out.rush_yards_per_game = div(rushYds, n);
    out.touches_per_game = div(tch, n);
    out.ppr_pts = pprPts;          out.ppr_pts_per_game = div(pprPts, n);
    out.fpts_per_target = tgt > 0 ? (rec + recYds * 0.1 + (sel.reduce((s,w) => s + Number(w.rec_tds||0),0)) * 6) / tgt : null;
    out.fpts_per_carry = car > 0 ? (rushYds * 0.1 + (sel.reduce((s,w) => s + Number(w.rush_tds||0),0)) * 6) / car : null;

    // NGS/FTN/EPA metrics: totals summed, rates volume-weighted -- parity with
    // the server's get_adv_weekly_range_leaderboard so ranges match the board.
    const ADV_TOTALS = ['passing_epa', 'rushing_epa', 'receiving_epa',
      'yards_after_catch', 'ngs_rush_yards_over_expected',
      'expected_ppr', 'expected_half_ppr', 'expected_standard',
      'ppr_over_expected', 'half_ppr_over_expected', 'standard_over_expected',
      'expected_tds', 'td_over_expected', 'first_downs'];
    const ADV_WEIGHTED = {
      epa_per_play: 'w_dropbacks', cpoe: 'w_dropbacks', success_rate: 'w_dropbacks',
      sack_rate: 'w_dropbacks', scramble_rate: 'w_dropbacks', nfl_passer_rating: 'w_dropbacks',
      adjusted_completion_rate: 'w_pass_att', first_read_pct: 'w_pass_att',
      qb_hit_rate: 'w_dropbacks', explosive_pass_rate: 'w_pass_att',
      play_action_rate: 'w_dropbacks', play_action_epa: 'w_dropbacks',
      out_of_pocket_rate: 'w_dropbacks',
      blitz_rate_faced: 'w_dropbacks',
      epa_vs_blitz: 'w_dropbacks',
      ngs_avg_time_to_throw: 'w_pass_att', ngs_aggressiveness: 'w_pass_att',
      ngs_avg_completed_air_yards: 'w_pass_att',
      ngs_avg_air_yards_to_sticks: 'w_pass_att',
      ngs_rush_yards_over_expected_per_att: 'w_carries', ngs_rush_efficiency: 'w_carries',
      breakaway_percentage: 'w_carries',
      rushing_success_rate: 'w_carries', rushing_epa_per_att: 'w_carries',
      ngs_percent_attempts_gte_eight_defenders: 'w_carries',
      epa_vs_stacked_box: 'w_carries',
      ngs_avg_separation: 'w_targets', ngs_avg_cushion: 'w_targets',
      ngs_avg_intended_air_yards: 'w_targets', avg_depth_of_target: 'w_targets',
      ngs_catch_pct: 'w_targets', drop_rate: 'w_targets', uncatchable_tgt_rate: 'w_targets', contested_catch_rate: 'w_targets',
      qb_rating_when_targeted: 'w_targets', pressure_rate_faced: 'w_pressure_opps',
      end_zone_target_rate: 'w_targets', deep_target_rate: 'w_targets',
      goal_line_opp_share: 'w_team_gl_opps', third_down_conv_rate: 'w_third_down_dropbacks',
      stuffed_rate: 'w_carries', turnover_worthy_rate: 'w_dropbacks',
      contested_target_rate: 'w_targets', screen_target_rate: 'w_targets',
      first_read_tgt_pct: 'w_targets', designed_tgt_pct: 'w_targets',
      first_read_share: 'w_targets',
      rec_broken_tackles_per_reception: 'w_receptions',
      rec_first_down_rate: 'w_targets', rush_first_down_rate: 'w_carries',
      receiving_success_rate: 'w_targets', receiving_epa_per_target: 'w_targets',
      yards_after_catch_per_reception: 'w_receptions', ngs_avg_yac: 'w_receptions',
      ngs_avg_expected_yac: 'w_receptions', ngs_avg_yac_above_expectation: 'w_receptions',
    };
    ADV_TOTALS.forEach(k => {
      let s = 0, any = false;
      sel.forEach(w => { const v = w[k]; if (v != null && !isNaN(v)) { s += Number(v); any = true; } });
      if (any) out[k] = s;
    });
    Object.keys(ADV_WEIGHTED).forEach(k => {
      const wc = ADV_WEIGHTED[k];
      let num = 0, den = 0;
      sel.forEach(w => {
        const v = w[k], wt = w[wc];
        if (v != null && !isNaN(v) && wt != null && !isNaN(wt) && wt > 0) {
          num += Number(v) * Number(wt); den += Number(wt);
        }
      });
      if (den > 0) out[k] = num / den;
    });
    return out;
  }

  // Preset sets: clicking "Load X Set" clears current extras and loads these metrics.
  // All free/redistributable (NGS + EPA + computed); no gated PFF metrics.
  const _PRESETS = cfg.presets || {};
  let _activeSet = 'Custom';
  let _activePresetId = null;
  function _showActiveSet(name) { _activeSet = name || 'Custom'; const el = document.getElementById('amActiveSet'); if (el) el.textContent = _activeSet; }
  window.amLoadPreset = function(cat) {
    const preset = _PRESETS[cat] || _PRESETS[String(cat).toLowerCase()];
    const keys = preset && preset.metrics;
    if (!keys || !keys.length) return;
    // PRO presets are locked for non-PRO users: open the paywall instead.
    if (!cfg.hasPremium && (cfg.proPresets || []).indexOf(cat) !== -1) {
      if (typeof window.showPaywall === 'function') window.showPaywall('advanced-metrics-' + cat);
      return;
    }
    const primary = keys[0];
    const extras = keys.slice(1);
    if (extras.length > MAX_COMPARE) throw new Error('Preset exceeds comparison-column limit');
    const _primaryChanged = state.metric !== primary;
    state.metric = primary;
    if (metricSel) metricSel.value = primary;
    // The visible picker button reads the hidden select only on a real
    // 'change' event, which a programmatic value set never fires: refresh
    // its label explicitly or the button keeps showing the old metric.
    _syncMetricPickerLabel();
    state.page = 0;
    state.extraMetrics = extras.slice();
    // A threshold on the old primary has different units and must not leak.
    state.comboFilters = state.comboFilters.filter(f => f.key === 'age' || f.key === 'exp');
    state.filterColKeys = new Set();
    // YoY arrows are keyed to the primary metric: keep them when the same
    // preset (same primary) is re-applied so an idempotent re-apply does
    // not strip them; fetchData rebuilds them whenever the primary moves.
    if (_primaryChanged) state.prevData = {};
    _narrowPositionsToMetric();
    state.sortDir = preset.sort || 'desc';
    state.sortBy = state.metric;
    state.minVol = defaultVol(state.metric);
    // Position presets auto-filter to their (single) position
    if (preset.position) _setPositions([preset.position]);
    _activePresetId = Object.keys(_PRESETS).find(k => _PRESETS[k] === preset) || String(cat).toLowerCase();
    _showActiveSet(preset.label);
    try { localStorage.setItem('amLastPreset', _activePresetId); } catch (e) {}
    _updateDecisionUI(preset);
    const picker = document.getElementById('amStatPicker');
    if (picker) picker.style.display = 'none';
    updateSortBtn(); updatePosButtons(); updateMetricTip(); updateVolCtrl(); updateVolHeader();
    _amRefreshWeekControls();
    updateSortHeaders(); updateCompareBar(); syncExtraCols(); updateFilterBar();
    amUpdateContextLine();
    _persistAmView();
    fetchData();
  };

  // Decision pills + tagline stay in sync with the active preset.
  function _updateDecisionUI(preset) {
    const tag = document.getElementById('amPresetTagline');
    if (tag) tag.textContent = (preset && preset.tagline) || '';
    const pills = document.getElementById('amDecisionPills');
    if (pills) pills.querySelectorAll('.am-pill').forEach(function(b) {
      const on = !!preset && b.dataset.preset === _activePresetId;
      b.classList.toggle('active', on);
      b.setAttribute('aria-selected', on ? 'true' : 'false');
    });
  }
  // "All metrics": leave preset mode and return to the classic single-metric browse.
  window.amClearDecision = function() {
    _activePresetId = null;
    _showActiveSet('Custom');
    try { localStorage.removeItem('amLastPreset'); } catch (e) {}
    _updateDecisionUI(null);
    state.extraMetrics = []; state.extraData = {}; state.extraPrevData = {};
    state.page = 0;
    updateCompareBar(); syncExtraCols(); updateFilterBar(); amUpdateContextLine(); syncURL(); fetchData();
  };
  (function _wireDecisionPills() {
    const pills = document.getElementById('amDecisionPills');
    if (!pills || pills.dataset.wired) return;
    pills.dataset.wired = '1';
    pills.addEventListener('click', function(e) {
      const b = e.target.closest('[data-preset]');
      if (!b) return;
      // Locked PRO pills open the paywall; the amLoadPreset guard covers
      // any other path (e.g. ?preset= deep links).
      if (b.dataset.locked === '1' && !cfg.hasPremium) {
        if (typeof window.showPaywall === 'function') window.showPaywall('advanced-metrics-' + b.dataset.preset);
        return;
      }
      if (b.dataset.preset) window.amLoadPreset(b.dataset.preset);
      else window.amClearDecision();
    });
  })();

  // PRO-locked extra-column cells: tap the lock to open the paywall.
  // Delegated on the table body so re-renders stay wired.
  (function _wireProCells() {
    const host = document.getElementById('amTableBody');
    if (!host || host.dataset.proWired) return;
    host.dataset.proWired = '1';
    host.addEventListener('click', function(e) {
      const cell = e.target.closest('[data-pro-metric]');
      if (!cell || cfg.hasPremium) return;
      if (typeof window.showPaywall === 'function') window.showPaywall('advanced-metrics-metric-' + cell.dataset.proMetric);
    });
  })();

  // What-changed strip: heating up / cooling off / efficiency outliers.
  function _moverSeason() {
    const sel = (typeof amSelectedSeasons === 'function') ? amSelectedSeasons() : null;
    if (sel && sel.length === 1) return sel[0];
    return (cfg.seasons && cfg.seasons[0]) || '';
  }
  // Movers values are metric-shaped: trend metrics are fractions
  // (0.9 = +90% usage), FPOE is points per game. Format by metric so a
  // fraction never prints as if it were points.
  function _moverValText(m) {
    const v = Number(m.value);
    if (!isFinite(v)) return '—';
    if (m.metric === 'opportunity_trend') {
      const p = Math.round(v * 100);
      return (p > 0 ? '+' : '') + p + '%';
    }
    return (v >= 0 ? '+' : '') + v.toFixed(1);
  }
  function _moverChip(m, cls) {
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'am-mover-chip'; b.title = 'Filter table to ' + m.name;
    const nm = document.createElement('span'); nm.className = 'am-mover-name'; nm.textContent = m.name;
    const meta = document.createElement('span'); meta.className = 'am-mover-meta';
    meta.textContent = [m.team, m.position].filter(Boolean).join(' · ');
    const val = document.createElement('span'); val.className = 'am-mover-val ' + cls;
    val.textContent = _moverValText(m);
    b.appendChild(nm); b.appendChild(meta); b.appendChild(val);
    b.addEventListener('click', function() {
      amCloseMoversPopover();
      if (!searchEl) return;
      searchEl.value = m.name; state.search = m.name; state.page = 0; _amSyncSearchClear(); render();
      const t = document.getElementById('amTable');
      if (t && t.scrollIntoView) t.scrollIntoView({ behavior: 'smooth', block: 'start' });
    });
    return b;
  }
  function _moverGroup(titleHtml, cls, items, valCls, unit) {
    const g = document.createElement('div'); g.className = 'am-movers-group';
    const h = document.createElement('div'); h.className = 'am-movers-ghead ' + cls; h.innerHTML = titleHtml;
    if (unit) {
      const u = document.createElement('span'); u.className = 'am-movers-gunit'; u.textContent = unit;
      h.appendChild(u);
    }
    g.appendChild(h);
    items.forEach(function(m) { g.appendChild(_moverChip(m, valCls)); });
    return g;
  }
  // "What changed" popover: the in-row card is a permanent slim bar and
  // the groups live in the anchored #amMoversPop panel under it, so
  // opening/closing never reflows the leaderboard. Open state is NOT
  // persisted: every load starts closed (the chip-editor pattern).
  let _amMoversOpen = false;
  function amSetMoversPopover(open) {
    const host = document.getElementById('amMovers');
    const pop = document.getElementById('amMoversPop');
    const head = document.getElementById('amMoversHead');
    _amMoversOpen = !!open;
    if (pop) pop.hidden = !_amMoversOpen;
    if (host) host.classList.toggle('open', _amMoversOpen);
    if (head) {
      head.setAttribute('aria-expanded', String(_amMoversOpen));
      head.title = _amMoversOpen ? 'Hide what changed' : 'Show what changed';
    }
  }
  function amCloseMoversPopover() { if (_amMoversOpen) amSetMoversPopover(false); }
  function _initMoversPopover() {
    const head = document.getElementById('amMoversHead');
    if (!head || head.dataset.popoverInit) return;
    head.dataset.popoverInit = '1';
    head.addEventListener('click', function() { amSetMoversPopover(!_amMoversOpen); });
    head.addEventListener('keydown', function(e) {
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); amSetMoversPopover(!_amMoversOpen); }
      if (e.key === 'Escape') amCloseMoversPopover();
    });
    // Outside-click / Escape close, mirroring the chip editor's
    // document-level handlers in initActiveChips.
    document.addEventListener('click', function(e) {
      if (!_amMoversOpen) return;
      if (e.target.closest && e.target.closest('#amMovers')) return;
      amCloseMoversPopover();
    });
    document.addEventListener('keydown', function(e) {
      if (e.key === 'Escape') amCloseMoversPopover();
    });
    amSetMoversPopover(false);
  }
  function _loadMovers() {
    _initMoversPopover();
    const host = document.getElementById('amMovers');
    if (!host) return;
    // The movers strip is PRO intelligence. Free users get one slim
    // dismissible nudge instead of the strip: a value moment for it, never a
    // gate, and the dismissal is remembered (brUpsell infra in paywall.js).
    if (!cfg.hasPremium) {
      _whenUpsellReady(function () {
        var _shown = window.brUpsell && window.brUpsell.nudge(host, {
          key: 'am-movers',
          feature: 'advanced-metrics-movers',
          message: 'PRO tracks who is heating up and cooling off across every metric.',
          ctaLabel: 'Get PRO'
        });
        if (_shown) {
          host.style.display = '';
          host.addEventListener('click', function _amHideOnDismiss(e) {
            if (e.target && e.target.closest && e.target.closest('.br-upsell-nudge-x')) {
              host.style.display = 'none';
              host.removeEventListener('click', _amHideOnDismiss);
            }
          });
        } else {
          host.style.display = 'none';
        }
      });
      return;
    }
    const groups = document.getElementById('amMoversGroups');
    if (!groups) return;
    const params = new URLSearchParams({ platform: cfg.platform });
    const season = _moverSeason();
    if (season) params.set('season', String(season));
    if (cfg.leagueId) params.set('league_id', cfg.leagueId);
    fetch('/api/advanced-metrics/movers?' + params.toString())
      .then(function(r) { return r.ok ? r.json() : null; })
      .then(function(d) {
        groups.innerHTML = '';
        if (!d) { host.style.display = 'none'; return; }
        // Display-magnitude guard: drop anything whose DISPLAYED value
        // rounds to zero. A stored -0.04 trend is not exactly 0, but it
        // renders as "-0%" / "-0.0", which reads as a bug, not a mover.
        function _displayable(items) {
          return (items || []).filter(function(m) {
            const v = Number(m.value);
            if (!isFinite(v)) return false;
            if (m.metric === 'opportunity_trend') return Math.round(v * 100) !== 0;
            return Number(v.toFixed(1)) !== 0;
          });
        }
        const heating = _displayable(d.heating);
        const cooling = _displayable(d.cooling);
        const outliers = _displayable(d.outliers);
        if (!heating.length && !cooling.length && !outliers.length) {
          host.style.display = 'none'; return;
        }
        const _UP_SVG = '<svg width="14" height="14" viewBox="0 0 16 16" fill="none" style="flex-shrink:0"><path d="M2 13l4-4 3 3 5-6" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/><path d="M11 6h3v3" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>';
        const _DOWN_SVG = '<svg width="14" height="14" viewBox="0 0 16 16" fill="none" style="flex-shrink:0"><path d="M2 3l4 4 3-3 5 6" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/><path d="M11 10h3V7" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>';
        const _BOLT_SVG = '<svg width="14" height="14" viewBox="0 0 16 16" fill="none" style="flex-shrink:0"><path d="M9 1L3 9h4l-1 6 6-8H8l1-6z" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/></svg>';
        const _groupCount = (heating.length ? 1 : 0) + (cooling.length ? 1 : 0) + (outliers.length ? 1 : 0);
        // Single group gets a wrapped grid layout so it doesn't look sparse in the wide container.
        groups.classList.toggle('single', _groupCount === 1);
        if (heating.length) groups.appendChild(_moverGroup(_UP_SVG + '<span>Heating up</span>', 'up', heating, 'up', 'Usage Trend, last 3 vs prior'));
        if (cooling.length) groups.appendChild(_moverGroup(_DOWN_SVG + '<span>Cooling off</span>', 'down', cooling, 'down', 'Usage Trend, last 3 vs prior'));
        if (outliers.length) groups.appendChild(_moverGroup(_BOLT_SVG + '<span>Efficiency outliers</span>', 'out', outliers, '', 'PPR pts/g vs expected · min 5 xFP/g'));
        const sub = document.getElementById('amMoversSub');
        if (sub) sub.textContent = d.note || '';
        // One-line summary counts: the slim bar's permanent text.
        const sumEl = document.getElementById('amMoversSummary');
        if (sumEl) {
          const parts = [];
          if (outliers.length) parts.push(outliers.length + ' efficiency outlier' + (outliers.length === 1 ? '' : 's'));
          if (heating.length) parts.push(heating.length + ' heating up');
          if (cooling.length) parts.push(cooling.length + ' cooling off');
          sumEl.textContent = parts.join(' \u00b7 ');
        }
        host.style.display = '';
      })
      .catch(function() { host.style.display = 'none'; });
  }

  window.amSpFilter = function(q) {
    const picker = document.getElementById('amStatPicker');
    if (!picker) return;
    const term = q.trim().toLowerCase();
    picker.querySelectorAll('.am-sp-item').forEach(function(el) {
      el.style.display = (!term || el.textContent.toLowerCase().includes(term)) ? '' : 'none';
    });
    // Hide category headers when all their items are filtered out
    picker.querySelectorAll('.am-sp-cat-head').forEach(function(hdr) {
      let sib = hdr.nextElementSibling;
      let visible = false;
      while (sib && !sib.classList.contains('am-sp-cat-head') && !sib.classList.contains('am-sp-cat-note')) {
        if (sib.classList.contains('am-sp-item') && sib.style.display !== 'none') { visible = true; break; }
        sib = sib.nextElementSibling;
      }
      hdr.style.display = visible ? '' : 'none';
    });
  };

  const _PIN_SVG = '<svg width="10" height="10" viewBox="0 0 16 16" fill="currentColor"><path d="M9.828.722a.5.5 0 0 1 .354.146l4.95 4.95a.5.5 0 0 1 0 .707c-.48.48-1.072.588-1.503.588-.177 0-.335-.018-.46-.039l-3.134 3.134a5.927 5.927 0 0 1 .16 1.013c.046.702-.032 1.687-.72 2.375a.5.5 0 0 1-.707 0l-2.829-2.828-3.182 3.182c-.195.195-1.219.902-1.414.707-.195-.195.512-1.22.707-1.414l3.182-3.182-2.828-2.829a.5.5 0 0 1 0-.707c.688-.688 1.673-.767 2.375-.72a5.922 5.922 0 0 1 1.013.16l3.134-3.133a2.772 2.772 0 0 1-.04-.461c0-.43.108-1.022.589-1.503a.5.5 0 0 1 .353-.146z"/></svg>';

  function percentileBadge(rank, total, tied) {
    // Rank is meaningless when every displayed value ties (e.g. all-0.0
    // trends): every row would get an arbitrary rank and the first few
    // would wear a bogus "Top 5%". Skip the badge in that case.
    if (!total || !rank || tied) return '';
    const pct = rank / total;
    let label, color;
    if      (pct <= 0.05) { label = 'Top 5%';  color = '#10b981'; }
    else if (pct <= 0.10) { label = 'Top 10%'; color = '#22c55e'; }
    else if (pct <= 0.25) { label = 'Top 25%'; color = '#3b82f6'; }
    else if (pct <= 0.50) { label = 'Top 50%'; color = '#94a3b8'; }
    else return '';
    return '<span class="am-pct-badge" style="color:' + color + '">' + label + '</span>';
  }

  const _AM_MAX_PINS = 5;
  window.amTogglePin = function(id) {
    const sid = String(id);
    if (state.pinnedIds.has(sid)) {
      state.pinnedIds.delete(sid);
    } else {
      if (state.pinnedIds.size >= _AM_MAX_PINS) return; // silently ignore beyond 5
      state.pinnedIds.add(sid);
    }
    _savePins();
    render();
  };
  let ownedIds = new Set();
  const paginationEl = document.getElementById('amPagination');
  const volLabel = document.getElementById('amVolLabel');

  // ── Multi-stat compare ────────────────────────────────────────────────────
  function updateCompareBar() {
    const bar     = document.getElementById('amCompareBar');
    const chipsEl = document.getElementById('amCompareChips');
    const addBtn  = document.getElementById('amAddStatBtn');
    const pinnedBtn = document.getElementById('amComparePinnedBtn');
    if (!chipsEl) return;
    // Only show extra-metric chips (not the primary) -- the primary is already
    // visible in the dropdown, so showing it here when alone is redundant clutter.
    chipsEl.innerHTML = state.extraMetrics.map(function(key) {
      const lbl = _mLabel(key);
      return '<span class="am-chip">' + lbl
        + '<button class="am-chip-x" onclick="event.stopPropagation();amRemoveExtra(\'' + key + '\')" aria-label="Remove">\xd7</button></span>';
    }).join('');
    if (addBtn) addBtn.disabled = state.extraMetrics.length >= MAX_COMPARE;
    const clearBtn = document.getElementById('amClearExtrasBtn');
    if (clearBtn) clearBtn.style.display = state.extraMetrics.length ? '' : 'none';
    // Mobile shows a "Clear all" text link instead of the ghost button.
    const clearLink = document.getElementById('amClearExtrasLink');
    if (clearLink) clearLink.classList.toggle('am-clear-link-show', state.extraMetrics.length > 0);
    // Show the compare bar only when there's something to show. The host
    // and the desktop control grid key off the same state: the host takes
    // space only while the bar is visible, and the grid opens its full
    // width compare row under the positions row.
    const hasPinned = pinnedBtn && pinnedBtn.style.display !== 'none';
    const showBar = state.extraMetrics.length > 0 || hasPinned;
    if (bar) bar.style.display = showBar ? 'flex' : 'none';
    const cmpHost = document.getElementById('amCompareHost');
    if (cmpHost) cmpHost.classList.toggle('am-compare-on', showBar);
    const cmdControls = document.querySelector('.am-cmd-controls');
    if (cmdControls) cmdControls.classList.toggle('am-has-compare', showBar);
  }

  function buildStatPicker() {
    const picker = document.getElementById('amStatPicker');
    if (!picker) return;
    const primaryCat = (cfg.metrics[state.metric] && cfg.metrics[state.metric].category) || 'Other';
    const active = new Set([state.metric, ...state.extraMetrics]);
    const primaryPositions = new Set((cfg.metrics[state.metric] && cfg.metrics[state.metric].positions) || []);

    function _allowed([, spec]) {
      const cat = spec.category || 'Other';
      // Non-General same-category: always include
      if (cat === primaryCat && cat !== 'General') return true;
      // General metrics: position overlap + subcategory affinity (subcategory only
      // matters when primary is a specific category, not when it is itself General)
      if (cat === 'General') {
        if (spec.positions && !spec.positions.some(p => primaryPositions.has(p))) return false;
        if (spec.subcategory && primaryCat !== 'General' && spec.subcategory !== primaryCat) return false;
        return true;
      }
      // When primary is General, also include specific-category metrics whose
      // positions overlap so users can compare across categories.
      if (primaryCat === 'General') {
        if (!spec.positions || spec.positions.some(p => primaryPositions.has(p))) return true;
      }
      return false;
    }

    // Group allowed metrics by their category
    const groups = {};
    for (const entry of Object.entries(cfg.metrics).filter(_allowed)) {
      const grp = entry[1].category || 'Other';
      (groups[grp] = groups[grp] || []).push(entry);
    }

    // Category display order: primary category first, then General, then others
    const _CAT_ORDER = ['Value', 'Passing', 'Rushing', 'Receiving', 'General'];
    const catOrder = [];
    if (primaryCat !== 'General' && groups[primaryCat]) catOrder.push(primaryCat);
    if (groups['General']) catOrder.push('General');
    // When primary is General, append the specific categories that have items
    if (primaryCat === 'General') {
      for (const c of _CAT_ORDER) {
        if (c !== 'General' && groups[c]) catOrder.push(c);
      }
    }

    const _presetKey = String(primaryCat).toLowerCase();
    const _preset = _PRESETS[_presetKey];
    let html = '<div class="am-sp-search-wrap"><input type="text" id="amSpSearch" class="am-sp-search" placeholder="Search metrics…" oninput="amSpFilter(this.value)" autocomplete="off"></div>'
      + (_preset ? '<div class="am-sp-preset-wrap"><button type="button" class="am-sp-preset-btn" onclick="amLoadPreset(\'' + _presetKey + '\')">&#9889; Load ' + _preset.label + ' Set</button></div>' : '');

    for (const grp of catOrder) {
      const grpItems = groups[grp] || [];
      if (!grpItems.length) continue;
      html += '<div class="am-sp-cat-head">' + grp + '</div>';
      for (const [key, spec] of grpItems) {
        const on = active.has(key);
        const isPrimary = key === state.metric;
        const wBadge = spec.weeklyCapable
          ? ' <span class="am-sp-weekly-badge" title="Supports week-range filtering">W</span>'
          : '';
        html += '<div class="am-sp-item' + (on ? ' am-sp-active' : '') + '" onclick="amPickerClick(\'' + key + '\')">'
          + '<span class="am-sp-check">' + (on ? '&#10003;' : '') + '</span>'
          + spec.label + wBadge
          + (isPrimary ? ' <span style="font-size:11px;opacity:.6">(primary)</span>' : '')
          + '</div>';
      }
    }

    if (primaryCat !== 'General') {
      const otherCats = ['Passing', 'Rushing', 'Receiving'].filter(c => c !== primaryCat);
      if (otherCats.length) {
        html += '<div class="am-sp-cat-note">To compare ' + otherCats.join(' or ') + ' stats, switch the Primary Metric</div>';
      }
    }
    picker.innerHTML = html;
  }

  window.amPickerClick = function(key) {
    _showActiveSet('Custom');
    _activePresetId = null;
    if (key === state.metric) return;
    if (state.extraMetrics.includes(key)) {
      amRemoveExtra(key);
    } else {
      if (state.extraMetrics.length < MAX_COMPARE) {
        // If this key was a filter col, promote it to extra metric (richer view).
        if (state.filterColKeys && state.filterColKeys.has(key)) {
          state.filterColKeys.delete(key);
          syncFilterCols();
        }
        state.extraMetrics.push(key);
        updateCompareBar();
        syncExtraCols();
        updateFilterBar();
        render();        // show skeleton column immediately
        fetchExtraData(key);
      }
    }
    _persistAmView();
    buildStatPicker();
  };

  window.amRemoveExtra = function(key) {
    _showActiveSet('Custom');
    _activePresetId = null;
    state.extraMetrics = state.extraMetrics.filter(k => k !== key);
    delete state.extraData[key];
    delete state.extraPrevData[key];
    if (state.filterColKeys) state.filterColKeys.delete(key);
    state.comboFilters = state.comboFilters.filter(f => f.key !== key);
    if (state.sortBy === key) {
      state.sortBy = state.metric;
      state.sortDir = (cfg.metrics[state.metric] && cfg.metrics[state.metric].lowerBetter) ? 'asc' : 'desc';
    }
    updateCompareBar();
    buildStatPicker();
    syncExtraCols();
    updateFilterBar();
    render();
    _persistAmView();
  };

  // Per-column retry for a failed extra/filter column: drop the failed
  // entry (the column falls back to its skeleton), then refetch just it.
  window.amRetryExtra = function(key) {
    if (!state.extraMetrics.includes(key) && !(state.filterColKeys && state.filterColKeys.has(key))) return;
    delete state.extraData[key];
    render();
    fetchExtraData(key);
  };
  (function _wireColRetry() {
    const host = document.getElementById('amTableBody');
    if (!host || host.dataset.retryWired) return;
    host.dataset.retryWired = '1';
    // Capture phase: the retry button sits inside a row whose own click
    // opens the player modal, so claim the click before it reaches the row.
    host.addEventListener('click', function(e) {
      const btn = e.target && e.target.closest ? e.target.closest('[data-am-retry]') : null;
      if (!btn) return;
      e.stopPropagation();
      window.amRetryExtra(btn.dataset.amRetry);
    }, true);
  })();

  window.amClearExtras = function() {
    _showActiveSet('Custom');
    _activePresetId = null;
    state.extraMetrics.forEach(key => {
      delete state.extraData[key];
      delete state.extraPrevData[key];
      if (state.filterColKeys) state.filterColKeys.delete(key);
    });
    state.extraMetrics = [];
    state.comboFilters = state.comboFilters.filter(f => f.key === 'primary' || f.key === 'age');
    if (state.sortBy !== state.metric) {
      state.sortBy = state.metric;
      state.sortDir = (cfg.metrics[state.metric] && cfg.metrics[state.metric].lowerBetter) ? 'asc' : 'desc';
    }
    updateCompareBar();
    buildStatPicker();
    syncExtraCols();
    updateFilterBar();
    render();
    _persistAmView();
  };

  function _orderByCategory(keys) {
    const CAT_ORDER = ['General', 'Passing', 'Rushing', 'Receiving'];
    const groups = {};
    for (const key of keys) {
      const spec = cfg.metrics[key];
      const cat = (spec && spec.category) || 'Other';
      (groups[cat] = groups[cat] || []).push(key);
    }
    const ordered = [];
    for (const cat of CAT_ORDER) { if (groups[cat]) ordered.push(...groups[cat]); }
    for (const [cat, ks] of Object.entries(groups)) {
      if (!CAT_ORDER.includes(cat)) ordered.push(...ks);
    }
    return ordered;
  }

  function fetchExtraData(key, _attempt) {
    _attempt = _attempt || 0;
    // PRO-gated column for a free viewer: the client already knows this
    // metric is locked, so settle the column into its locked state right
    // away instead of depending on a leaderboard request that can only
    // 403. When that round trip stalls, the cells sit on the skeleton
    // shimmer indefinitely; the locked state renders immediately and
    // gives the paywall a real tap target from first paint.
    if (_mLocked(key)) {
      if (!state.extraData[key] || !state.extraData[key].proLocked) {
        state.extraData[key] = { byId: {}, maxAbs: 1, proLocked: true };
        render();
      }
      return Promise.resolve();
    }
    const requestToken = state.requestToken;
    function _buildExtraParams(s) {
      const p = new URLSearchParams({ metric: key, platform: cfg.platform });
      if (cfg.leagueId) p.set('league_id', cfg.leagueId);
      if (s) p.set('season', String(s));
      if (state.combine && amIsMultiSeason()) p.set('combine', '1');
      const vol = defaultVol(key);
      if (vol) p.set('min_vol', vol);
      // Apply the same week range as the primary metric so columns stay in sync.
      _amApplyRangeParams(p);
      return p;
    }
    const curSeason = state.season || (cfg.seasons && cfg.seasons[0] ? String(cfg.seasons[0]) : '');
    const seasons = cfg.seasons || [];
    const primaryYear = amSelectedSeasons()[0] || Number(curSeason) || null;
    const curIdx = primaryYear != null ? seasons.indexOf(Number(primaryYear)) : -1;
    const prevSeason = (!amIsMultiSeason() && curIdx >= 0 && curIdx + 1 < seasons.length) ? seasons[curIdx + 1] : null;
    const curUrl = '/api/advanced-metrics/leaderboard?' + _buildExtraParams(curSeason);
    const prevUrl = prevSeason ? '/api/advanced-metrics/leaderboard?' + _buildExtraParams(String(prevSeason)) : null;
    // Primary (current-season) column, with a hard timeout so a hung request
    // can't leave the column's skeleton spinning forever. A 403 means the
    // metric is PRO-gated for this viewer: lock the column instead of
    // retrying or clearing it, so the paywall has a real entry point.
    return _amCmpFetch(curUrl, 12000, 'pro').then(function(curr) {
      if (requestToken !== state.requestToken || !state.extraMetrics.includes(key) && !(state.filterColKeys && state.filterColKeys.has(key))) return;
      if (curr && curr.proLocked) {
        state.extraData[key] = { byId: {}, maxAbs: 1, proLocked: true };
        render();
        return;
      }
      if (!curr) {
        // Transient failure/timeout (often server contention from a preset's
        // burst of requests): retry once, then give up and clear the skeleton.
        if (_attempt < 1) {
          return new Promise(function(res) { setTimeout(res, 1200); })
            .then(function() { return fetchExtraData(key, _attempt + 1); });
        }
        state.extraData[key] = { byId: {}, maxAbs: 1, failed: true };
        render();
        return;
      }
      const rows = curr.players || [];
      const maxAbs = rows.reduce((m, r) => Math.max(m, Math.abs(Number(r.value) || 0)), 0) || 1;
      // Capture positions so the Compare modal can rank/scale within position.
      rows.forEach(r => {
        if (r.player_id != null && r.position) {
          state.playerPos[String(r.player_id)] = String(r.position).toUpperCase();
        }
      });
      state.extraData[key] = {
        byId: Object.fromEntries(rows.map(r => [amRowKey(r), Number(r.value)])),
        context: Object.fromEntries(rows.map(r => [amRowKey(r), {tgt:r.tgt, car:r.car, rec:r.rec, att:r.att, db:r.db, snp:r.snp, tch:r.tch, games:r.games}])),
        maxAbs: maxAbs
      };
      render();
      // Previous-season values (YoY trend arrows) are non-essential -- fetch them
      // off the critical path so the column shows immediately and the initial
      // request burst is halved.
      if (prevUrl) {
        _amCmpFetch(prevUrl, 12000).then(function(prev) {
          if (prev) {
            state.extraPrevData[key] = Object.fromEntries((prev.players || []).map(r => [amRowKey(r), Number(r.value)]));
            render();
          }
        });
      }
    });
  }
  // Per-key loading with bounded concurrency (fallback when the batch
  // request itself fails; also the shape single-column retries use).
  function _loadExtrasPerKey(keys) {
    const list = (keys || []).filter(Boolean);
    const MAX = 4;
    let i = 0, active = 0;
    function pump() {
      while (active < MAX && i < list.length) {
        active++;
        fetchExtraData(list[i++]).catch(function() {}).finally(function() { active--; pump(); });
      }
    }
    pump();
  }
  // Batch URL for several extra metrics in ONE leaderboard request: shared
  // params ride once, per-metric volume thresholds ride in min_vol_map.
  // Mirrors fetchExtraData's _buildExtraParams exactly.
  function _extraBatchUrl(keys, seasonStr) {
    const p = new URLSearchParams({ metrics: keys.join(','), platform: cfg.platform });
    if (cfg.leagueId) p.set('league_id', cfg.leagueId);
    if (seasonStr) p.set('season', String(seasonStr));
    if (state.combine && amIsMultiSeason()) p.set('combine', '1');
    const vols = [];
    keys.forEach(function(k) { const v = defaultVol(k); if (v) vols.push(k + ':' + v); });
    if (vols.length) p.set('min_vol_map', vols.join(','));
    _amApplyRangeParams(p);
    return '/api/advanced-metrics/leaderboard?' + p;
  }
  // Load several extra-metric columns. PRO-locked columns settle locally as
  // before; the rest ride one batch request per season instead of one
  // request per metric per season (the Key Metrics preset was 18 calls).
  function _loadExtras(keys) {
    const list = (keys || []).filter(Boolean);
    if (!list.length) return;
    const locked = list.filter(function(k) { return _mLocked(k); });
    const open = list.filter(function(k) { return !_mLocked(k); });
    locked.forEach(function(k) { fetchExtraData(k); });
    if (!open.length) return;
    const requestToken = state.requestToken;
    const curSeason = state.season || (cfg.seasons && cfg.seasons[0] ? String(cfg.seasons[0]) : '');
    const seasons = cfg.seasons || [];
    const primaryYear = amSelectedSeasons()[0] || Number(curSeason) || null;
    const curIdx = primaryYear != null ? seasons.indexOf(Number(primaryYear)) : -1;
    const prevSeason = (!amIsMultiSeason() && curIdx >= 0 && curIdx + 1 < seasons.length) ? seasons[curIdx + 1] : null;
    // Fold one batch payload into a column, mirroring fetchExtraData's
    // success fold exactly so both paths render identical values.
    function applyCurr(k, curr) {
      const rows = curr.players || [];
      const maxAbs = rows.reduce((m, r) => Math.max(m, Math.abs(Number(r.value) || 0)), 0) || 1;
      rows.forEach(r => {
        if (r.player_id != null && r.position) {
          state.playerPos[String(r.player_id)] = String(r.position).toUpperCase();
        }
      });
      state.extraData[k] = {
        byId: Object.fromEntries(rows.map(r => [amRowKey(r), Number(r.value)])),
        context: Object.fromEntries(rows.map(r => [amRowKey(r), {tgt:r.tgt, car:r.car, rec:r.rec, att:r.att, db:r.db, snp:r.snp, tch:r.tch, games:r.games}])),
        maxAbs: maxAbs
      };
      render();
    }
    function applyPrev(k, prev) {
      state.extraPrevData[k] = Object.fromEntries((prev.players || []).map(r => [amRowKey(r), Number(r.value)]));
      render();
    }
    _amCmpFetch(_extraBatchUrl(open, curSeason), 20000).then(function(res) {
      if (requestToken !== state.requestToken) return;
      if (!res || !res.results) { _loadExtrasPerKey(open); return; }
      open.forEach(function(k) {
        if (!state.extraMetrics.includes(k) && !(state.filterColKeys && state.filterColKeys.has(k))) return;
        const r = res.results[k];
        if (!r) { fetchExtraData(k); return; }
        if (r.error === 'pro_only' || r.status === 403) {
          state.extraData[k] = { byId: {}, maxAbs: 1, proLocked: true };
          render();
          return;
        }
        if (r.error) {
          state.extraData[k] = { byId: {}, maxAbs: 1, failed: true };
          render();
          return;
        }
        applyCurr(k, r);
      });
      // Previous-season values ride one batch request too, off the
      // critical path just like the per-key prev fetch was.
      if (prevSeason) {
        _amCmpFetch(_extraBatchUrl(open, String(prevSeason)), 20000).then(function(pres) {
          if (requestToken !== state.requestToken || !pres || !pres.results) return;
          open.forEach(function(k) {
            const r = pres.results[k];
            if (r && !r.error) applyPrev(k, r);
          });
        });
      }
    });
  }

  // ── Weekly usage trends ───────────────────────────────────────────────────
  function trendSeasonKey() { return String(state.season || 'cur'); }
  function fetchTrends() {
    const q = state.season ? ('?season=' + encodeURIComponent(state.season)) : '';
    fetch('/api/weekly-trends' + q)
      .then(r => r.ok ? r.json() : null)
      .then(d => {
        // A non-OK response resolves null here: mark it failed instead of
        // caching it as an empty season, which stranded the trends column
        // on dashes with no refetch for that season.
        if (!d) {
          state.trendsBySeason[trendSeasonKey()] = {};
          state.trendsFailed[trendSeasonKey()] = true;
          syncTrendHeader(); render();
          return;
        }
        state.trendsBySeason[trendSeasonKey()] = d.players || {};
        delete state.trendsFailed[trendSeasonKey()];
        syncTrendHeader();  // header label reflects how many weeks exist
        render();
      })
      .catch(() => {
        state.trendsBySeason[trendSeasonKey()] = {};
        state.trendsFailed[trendSeasonKey()] = true;
        syncTrendHeader(); render();
      });
  }
  function sparkline(series, color) {
    if (!series || series.length < 2) return '';
    const w = 60, h = 18;
    const max = Math.max.apply(null, series.concat([1]));
    const step = w / (series.length - 1);
    const pts = series.map(function(v, i) {
      return (i * step).toFixed(1) + ',' + (h - 1 - (v / max) * (h - 3)).toFixed(1);
    }).join(' ');
    return '<svg class="am-spark" width="' + w + '" height="' + h + '" viewBox="0 0 ' + w + ' ' + h + '">'
      + '<polyline fill="none" stroke="' + color + '" stroke-width="1.5" stroke-linejoin="round" points="' + pts + '"/></svg>';
  }
  function trendCellHtml(playerId, color) {
    const tm = state.trendsBySeason[trendSeasonKey()];
    if (!tm) {
      return '<td class="am-trendcell" data-column-id="trend"><div class="am-skel-bar" style="width:60px;height:10px;border-radius:4px;"></div></td>';
    }
    const t = tm[String(playerId)];
    if (!t || !t.series || t.series.length < 2) {
      return '<td class="am-trendcell" data-column-id="trend"><span style="opacity:.35">–</span></td>';
    }
    const statLbl = { snap_pct: 'snap%', touches: 'touches', targets: 'targets' }[t.stat] || t.stat;
    const unit = t.stat === 'snap_pct' ? '%' : '';
    const d = t.delta;
    let deltaHtml = '<span class="am-trend-delta am-trend-delta-flat">&ndash;</span>';
    if (d != null && d >= 0.5) deltaHtml = '<span class="am-trend-delta am-trend-delta-up">&#9650; +' + d.toFixed(1) + '</span>';
    else if (d != null && d <= -0.5) deltaHtml = '<span class="am-trend-delta am-trend-delta-down">&#9660; ' + d.toFixed(1) + '</span>';
    else if (d != null) deltaHtml = '<span class="am-trend-delta am-trend-delta-flat">' + (d > 0 ? '+' : '') + d.toFixed(1) + '</span>';
    // The numbers render IN the cell, not only in the title tooltip: on
    // touch devices the tooltip never shows, so a sparkline plus a dash
    // reads as "a bar with no info". Early season (<=3 weeks) the delta
    // compares the last week against the prior weeks' average; after that
    // it is the last-3 average vs the season average (see _trend_window).
    const early = (t.weeks_played || 0) <= 3;
    let numsHtml, tip;
    if (d != null && t.recent_avg != null && t.baseline_avg != null) {
      numsHtml = '<div class="am-trend-nums">'
        + t.recent_avg + unit + (early ? ' last wk' : ' L3 avg')
        + ' vs ' + t.baseline_avg + unit + (early ? ' prior avg' : ' season')
        + ' ' + statLbl + '</div>';
      tip = (early ? 'Last week ' : 'Last-3-week avg ') + statLbl + ' (' + t.recent_avg + unit
        + ') vs ' + (early ? 'prior weeks avg' : 'season avg') + ' (' + t.baseline_avg + unit + ')';
    } else {
      numsHtml = '<div class="am-trend-nums">Only ' + (t.weeks_played || 0) + ' wk so far: no trend yet</div>';
      tip = 'Only ' + (t.weeks_played || 0) + ' week(s) so far: trend signal starts with a second week';
    }
    return '<td class="am-trendcell" data-column-id="trend" title="' + tip + '">'
      + '<div class="am-trend-inner">' + sparkline(t.series, color) + deltaHtml + '</div>'
      + numsHtml + '</td>';
  }
  function trendWindowWeeks() {
    // Longest series among loaded players - the label adapts to how many
    // weeks of data actually exist (early season shows L1W/L2W, etc).
    const tm = state.trendsBySeason[trendSeasonKey()];
    if (!tm) return 0;
    let n = 0;
    Object.values(tm).forEach(function(t) {
      if (t.series && t.series.length > n) n = t.series.length;
    });
    return n;
  }
  function syncTrendHeader() {
    syncTableHeader();
    const th = document.querySelector('#amTable thead th[data-column-id="trend"]');
    if (!th) return;
    th.id = 'amTrendHeader'; th.className = 'am-trendcell';
    const n = trendWindowWeeks();
    th.textContent = n > 0 ? ('Usage L' + n + 'W') : 'Usage Trend';
    th.title = 'Recent usage: ' + (n > 0 ? 'last-' + n + '-week' : 'recent') + ' trend of the key volume stat for the position (QB snap %, RB touches, WR/TE targets)';
  }

  // ── Pinned-player comparison ──────────────────────────────────────────────
  function pinnedRows() {
    return state.rows.filter(r => state.pinnedIds.has(String(r.player_id)));
  }
  function updateComparePinnedBtn() {
    const btn = document.getElementById('amComparePinnedBtn');
    if (btn) btn.style.display = pinnedRows().length >= 2 ? '' : 'none';
  }
  // Missing metric values must sort after every real number, in both
  // directions. Extra columns used to coerce gaps to 0 (`?? 0`), which put
  // uncharted players at the top of signed stats (EPA, created sep, CPOE).
  function _amMissing(v) {
    if (v == null || v === '') return true;
    return Number.isNaN(Number(v));
  }
  function _amCmpVal(av, bv, desc) {
    const aMiss = _amMissing(av);
    const bMiss = _amMissing(bv);
    if (aMiss !== bMiss) return aMiss ? 1 : -1;
    if (aMiss) return 0;
    const diff = Number(av) - Number(bv);
    return desc ? -diff : diff;
  }
  // Positional rank + value bounds for a metric, computed from the loaded
  // leaderboard field (same data & filters the page is showing). Ranks are
  // WITHIN each position -- matching the player modal / a position-filtered
  // leaderboard -- so a multi-position efficiency metric like yards/touch doesn't
  // bury RBs beneath WRs. bounds[pos] = [min, max] drive position-aware bars.
  function _amPosStats(key) {
    const lower = !!(cfg.metrics[key] && cfg.metrics[key].lowerBetter);
    let entries;  // [id, value, position]
    if (key === state.metric) {
      entries = state.rows.map(r => [String(r.player_id), r.value,
        String(r.position || state.playerPos[String(r.player_id)] || '').toUpperCase()]);
    } else {
      const ed = state.extraData[key];
      if (!ed) return null;  // still loading
      entries = Object.entries(ed.byId).map(([id, v]) =>
        [id, v, String(state.playerPos[id] || '').toUpperCase()]);
    }
    entries = entries.filter(e => !_amMissing(e[1])).map(e => [e[0], Number(e[1]), e[2]]);
    const byPos = {};
    entries.forEach(e => { (byPos[e[2]] = byPos[e[2]] || []).push(e); });
    const ranks = {}, bounds = {}, counts = {}, avgs = {};
    Object.keys(byPos).forEach(pos => {
      const arr = byPos[pos];
      arr.sort((a, b) => lower ? a[1] - b[1] : b[1] - a[1]);
      arr.forEach((e, i) => { ranks[e[0]] = i + 1; });
      const vals = arr.map(e => e[1]);
      bounds[pos] = [Math.min(...vals), Math.max(...vals)];
      counts[pos] = arr.length;
      avgs[pos] = vals.reduce((a, b) => a + b, 0) / vals.length;
    });
    return { ranks: ranks, bounds: bounds, counts: counts, avgs: avgs };
  }
  // Change a single player's season in the Compare modal and re-render.
  window.amSetCmpSeason = function(pid, season) {
    state.cmpSeasons[String(pid)] = season;
    state.cmpRanges[String(pid)] = '';  // week ranges are season-specific
    window.amShowCompare();
  };
  // Toggle the week-range popover for one player in the Compare modal header.
  window.amCmpToggleRange = function(pid, ev) {
    if (ev && ev.stopPropagation) ev.stopPropagation();
    pid = String(pid);
    _amCmpRangePop = (_amCmpRangePop === pid) ? null : pid;
    window.amShowCompare();
  };
  // Clicking anywhere outside an open range popover closes it.
  document.addEventListener('click', function(e) {
    if (!_amCmpRangePop) return;
    const t = (e.target && e.target.closest) ? e.target.closest('.am-cmp-rangepop,.am-cmp-range') : null;
    if (t) return;
    _amCmpRangePop = null;
    window.amShowCompare();
  });
  // Initials for the headshot fallback, e.g. "Chris Olave" -> "CO".
  function _amInitials(nm) {
    const parts = String(nm || '').trim().split(/\s+/).filter(Boolean);
    if (!parts.length) return '';
    if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
    return (parts[0].charAt(0) + parts[parts.length - 1].charAt(0)).toUpperCase();
  }
  // Pill label for a player's range, e.g. "W1&ndash;W4", "Full season".
  // Prefixed with the season when it differs from the page season.
  function _amCmpRangeLabel(p, meta, s, pageSeason) {
    const r = state.cmpRanges[String(p.player_id)] || '';
    let lbl = (r && meta) ? ('W' + meta.lo + '&ndash;W' + meta.hi) : 'Full season';
    if (String(s) !== String(pageSeason)) lbl = '&rsquo;' + String(s).slice(2) + ' &middot; ' + lbl;
    return lbl;
  }
  // Week-range popover: season select + draggable week bar + games note.
  // Reuses the page-level wk-bar component (_wkBarBuild/_wkBarInit) so the
  // compare splits use the same control as the main leaderboard. Dragging
  // applies live on release (same as before); the popover stays open for
  // further tweaks until dismissed.
  function cmpRangePop(p, meta, s, seasonsList, rightCls) {
    if (typeof _wkBarBuild !== 'function') return '';
    const pid = String(p.player_id);
    const r = state.cmpRanges[pid] || '';
    const latest = String((cfg.seasons && cfg.seasons[0]) || '');
    // Before weekly data loads we don't know the player's true last week, so
    // default to the current NFL week for the latest season, else a full 18.
    const defMax = (String(s) === latest) ? (cfg.currentWeek || 18) : 18;
    const maxWk = (meta && meta.maxWk) ? meta.maxWk : defMax;
    let ws = 1, we = maxWk;
    if (r === 'custom') {
      const wk = state.cmpWk[pid] || { start: 1, end: maxWk };
      ws = Math.min(maxWk, Math.max(1, wk.start || 1));
      we = Math.min(maxWk, Math.max(ws, wk.end || maxWk));
    }
    const opts = (seasonsList || []).map(yr =>
      '<option value="' + yr + '"' + (String(yr) === String(s) ? ' selected' : '') + '>' + yr + '</option>'
    ).join('');
    let note;
    if (r && meta) {
      note = meta.games > 0
        ? 'Wks ' + meta.lo + '&ndash;' + meta.hi + ' &middot; ' + meta.games + 'g'
        : '<span class="am-cmp-wknote-warn">No games in range</span>';
    } else {
      note = '<span class="am-cmp-wknote-muted">Full season &middot; drag to filter</span>';
    }
    return '<div class="am-cmp-rangepop' + (rightCls || '') + '" onclick="if(event.stopPropagation)event.stopPropagation();">'
      + '<div class="am-cmp-rangepop-title">' + (p.name || '') + ' &mdash; weeks</div>'
      + ((seasonsList && seasonsList.length)
          ? '<select class="am-cmp-season-sel" onchange="amSetCmpSeason(\'' + pid + '\', this.value)">' + opts + '</select>'
          : '')
      + '<div class="am-cmp-wkbar-wrap">' + _wkBarBuild('amCmpWk_' + pid, 1, maxWk, ws, we)
      + '<div class="am-cmp-wknote">' + note + '</div></div></div>';
  }

  // Wire drag interaction on every per-player week bar after a modal re-render.
  function _amCmpInitWkBars(players) {
    if (typeof _wkBarInit !== 'function') return;
    players.forEach(function(p) {
      const pid = String(p.player_id);
      const bar = document.getElementById('amCmpWk_' + pid);
      if (!bar) return;
      const mx = Number(bar.dataset.max) || (cfg.currentWeek || 18);
      _wkBarInit('amCmpWk_' + pid, function(ws, we) {
        if (ws <= 1 && we >= mx) {
          state.cmpRanges[pid] = '';   // full season
          state.cmpWk[pid] = null;
        } else {
          state.cmpRanges[pid] = 'custom';
          state.cmpWk[pid] = { start: ws, end: we };
        }
        window.amShowCompare();
      });
    });
  }

  window.amShowCompare = async function() {
    const modal = document.getElementById('amCompareModal');
    const body = document.getElementById('amCompareBody');
    if (!modal || !body) return;
    const players = pinnedRows();
    if (players.length < 2) return;
    // Size card to content: each player column needs ~250px, metric label ~140px.
    const card = modal.querySelector('.am-cmp-card');
    if (card) {
      const ideal = 140 + players.length * 250;
      card.style.maxWidth = Math.min(Math.max(560, ideal), window.innerWidth * 0.95) + 'px';
    }
    let metricsList = [state.metric, ...state.extraMetrics];
    const pageSeason = String(state.season || (cfg.seasons && cfg.seasons[0]) || '');
    const seasonsList = (cfg.seasons || []).slice();
    const seasonFor = (p) => String(state.cmpSeasons[String(p.player_id)] || pageSeason);
    const rangeFor = (p) => state.cmpRanges[String(p.player_id)] || '';

    modal.style.display = 'flex';
    const token = ++_amCmpToken;

    // Only the players whose split needs uncached data require a network call.
    // Page-season / full-season columns reuse already-loaded values, so adjusting
    // one player's week range never re-fetches the others -- it just re-aggregates
    // that one player's (cached) weekly series locally.
    const needsFetch = players.some((p) => {
      const pid = String(p.player_id);
      const s = seasonFor(p);
      if (rangeFor(p)) return !_amCmpWeekly[pid + '_' + s];
      if (s === pageSeason) return false;
      return !_amCmpSeason[pid + '_' + s];
    });
    // Show the spinner only when we actually have to wait on the network and the
    // table isn't already on screen -- so tweaking a cached range never flashes
    // (or sticks on) "Loading…".
    if (needsFetch && body.dataset.cmpReady !== '1') {
      body.innerHTML = '<div style="padding:18px;color:var(--text-muted);font-size:13px;">Loading…</div>';
    }

    // Resolve each pinned player's data source:
    //   • 'range' – client-side weekly aggregate for a selected week range
    //   • 'page'  – reuse the loaded leaderboard's in-memory values (keeps rank)
    //   • 'fetch' – pull that season's season-level metrics on demand
    const rangeMeta = {};  // pid -> { lo, hi, games, maxWk }
    const perPlayer = await Promise.all(players.map(async (p) => {
      const pid = String(p.player_id);
      const s = seasonFor(p);
      const range = rangeFor(p);
      if (range) {
        const ck = pid + '_' + s;
        let weeks = _amCmpWeekly[ck];
        if (!weeks) {
          const d = await _amCmpFetch('/api/player-weekly-metrics/' + encodeURIComponent(pid) + '?season=' + encodeURIComponent(s));
          weeks = (d && d.weeks) || [];
          // Only cache a real result; don't poison the cache on a transient
          // failure/timeout so a later interaction can retry.
          if (weeks.length) _amCmpWeekly[ck] = weeks;
        }
        const maxWk = weeks.length ? Math.max(...weeks.map(w => Number(w.week) || 0)) : 18;
        const [lo, hi] = _amCmpBounds(range, state.cmpWk[pid], maxWk);
        const agg = _amCmpAgg(weeks, lo, hi);
        rangeMeta[pid] = { lo: lo, hi: hi, games: agg._games || 0, maxWk: maxWk };
        return { mode: 'range', agg: agg };
      }
      if (s === pageSeason) return { mode: 'page' };
      const ck = pid + '_' + s;
      let metrics = _amCmpSeason[ck];
      if (!metrics) {
        const d = await _amCmpFetch('/api/player-advanced-metrics/' + encodeURIComponent(pid) + '?season=' + encodeURIComponent(s));
        metrics = (d && d.metrics) || {};
        if (Object.keys(metrics).length) _amCmpSeason[ck] = metrics;
      }
      return { mode: 'fetch', metrics: metrics };
    }));

    // A newer drag/season change started while we were awaiting -- drop this
    // stale render so the latest interaction wins (prevents flicker / clobber).
    if (token !== _amCmpToken) return;

    const valueFor = (p, i, key) => {
      const pp = perPlayer[i];
      if (pp.mode === 'range') {
        const v = pp.agg[key];
        return (v !== undefined && v !== null) ? Number(v) : null;
      }
      if (pp.mode === 'fetch') {
        const v = pp.metrics[key];
        return (v !== undefined && v !== null) ? Number(v) : null;
      }
      if (key === state.metric) return Number(p.value);
      const ed = state.extraData[key];
      const v = ed ? ed.byId[String(p.player_id)] : undefined;
      return (v !== undefined && v !== null) ? Number(v) : null;
    };

    const anyRange = players.some(p => rangeFor(p));

    // Always show exactly the metrics the user selected on the page (primary +
    // any added compare metrics) -- even when a week range is active. Week ranges
    // simply re-aggregate those same metrics over the chosen weeks.
    metricsList = [state.metric, ...state.extraMetrics];

    // Baseline column: when every pinned player shares a position, show that
    // position's average (from the loaded page-season leaderboard) as a
    // reference point next to the player columns.
    const _cmpBasePos = (players.length && players.every(p =>
        String(p.position || '').toUpperCase() === String(players[0].position || '').toUpperCase()
      )) ? String(players[0].position || '').toUpperCase() : null;

    let html = '<table class="am-cmp-table"><colgroup><col class="am-cmp-mcol">'
      + players.map(() => '<col>').join('') + (_cmpBasePos ? '<col>' : '') + '</colgroup>'
      + '<thead><tr><th>Metric</th>';
    players.forEach((p, idx) => {
      const pid = String(p.player_id);
      const s = seasonFor(p);
      const popRight = (idx === players.length - 1) ? ' am-cmp-rangepop-right' : '';
      html += '<th class="am-cmp-player-head">'
        + '<div class="am-cmp-phead-top">'
        + '<span class="am-cmp-hs' + (p.headshot ? '' : ' am-cmp-hs-fb') + '" data-init="' + _amInitials(p.name) + '">'
        + (p.headshot ? '<img src="' + _hiResHeadshot(p.headshot, 180) + '" data-raw="' + p.headshot + '" alt="" loading="lazy" onerror="if(this.dataset.raw&&this.src!==this.dataset.raw){this.src=this.dataset.raw;}else{this.parentNode.classList.add(\'am-cmp-hs-fb\');this.remove();}">' : '')
        + '</span>'
        + '<div class="am-cmp-phead-id">'
        + '<div class="am-cmp-phead-name">' + (p.name || '') + '</div>'
        + '<button type="button" class="am-cmp-range" onclick="amCmpToggleRange(\'' + pid + '\',event)">'
        + _amCmpRangeLabel(p, rangeMeta[pid], s, pageSeason) + ' &#9662;</button>'
        + '</div></div>'
        + (_amCmpRangePop === pid ? cmpRangePop(p, rangeMeta[pid], s, seasonsList, popRight) : '')
        + '</th>';
    });
    if (_cmpBasePos) {
      html += '<th class="am-cmp-player-head am-cmp-baseline-head">'
        + '<div class="am-cmp-phead-top"><div class="am-cmp-phead-id">'
        + '<div class="am-cmp-phead-name">' + _cmpBasePos + ' avg</div>'
        + '<span class="am-cmp-baseline-note">page season</span>'
        + '</div></div></th>';
    }
    html += '</tr></thead><tbody>';

    metricsList.forEach(key => {
      const lbl = _mLabel(key);
      const lower = !!(cfg.metrics[key] && cfg.metrics[key].lowerBetter);
      const stats = _amPosStats(key);  // positional ranks + per-position bounds
      const vals = players.map((p, i) => valueFor(p, i, key));
      const present = vals.filter(v => v != null);
      const best = present.length
        ? (lower ? Math.min(...present) : Math.max(...present))
        : null;

      html += '<tr><td class="am-cmp-metric">' + lbl + '</td>';
      players.forEach((p, i) => {
        const v = vals[i];
        if (v == null) { html += '<td><span style="opacity:.4">–</span></td>'; return; }
        const isBest = best != null && v === best && present.length > 1;
        // Rank only for page-season columns (positional, matching the leaderboard).
        const rk = (perPlayer[i].mode === 'page' && stats) ? stats.ranks[String(p.player_id)] : null;
        // Bar scales to the best pinned value in the row (best = full bar).
        let w;
        if (isBest) w = 100;
        else if (lower) w = (v !== 0 && best !== 0) ? (best / v) * 100 : 0;
        else w = best ? (v / best) * 100 : 0;
        if (!isFinite(w)) w = 0;
        w = Math.max(3, Math.min(100, Math.round(w)));
        // Gap to the leader, e.g. "&minus;2.3".
        let gap = '';
        if (!isBest && best != null) {
          gap = fmtVal(v - best, key).replace('%', '')
            .replace(/(\.\d*?)0+$/, '$1').replace(/\.$/, '');
          if (gap.charAt(0) === '-') gap = '&minus;' + gap.slice(1);
        }
        const metaLine = (rk ? '#' + rk : '') + (gap ? (rk ? ' &middot; ' : '') + gap : '');
        html += '<td><span class="am-cmp-val' + (isBest ? ' am-cmp-best' : '') + '">' + fmtVal(v, key) + '</span>'
          + (rk ? '<span class="am-cmp-rank">#' + rk + '</span>' : '')
          + '<div class="am-cmp-bar"><div class="' + (isBest ? 'am-cmp-best' : '') + '" style="width:' + w + '%"></div></div>'
          + '<div class="am-cmp-gap">' + gap + '</div>'
          + (metaLine ? '<div class="am-cmp-meta">' + metaLine + '</div>' : '')
          + '</td>';
      });
      if (_cmpBasePos) {
        const av = (stats && stats.avgs) ? stats.avgs[_cmpBasePos] : null;
        html += '<td class="am-cmp-baseline">'
          + (av != null ? '<span class="am-cmp-val">' + fmtVal(av, key) + '</span>' : '<span style="opacity:.4">–</span>')
          + '</td>';
      }
      html += '</tr>';
    });
    html += '</tbody></table>';
    html += '<div style="font-size:11px;color:var(--text-muted);margin-top:10px;">'
      + (anyRange
          ? 'Week ranges are aggregated from weekly usage data (matching the week-range leaderboard); season-level metrics like PFF grades and role score show “–” for a range. Ranks apply only to full page-season columns.'
          : 'Each player can use a different week range. Tap a range pill to change it. Ranks and bars are within position, using the current page filters, matching the leaderboard.')
      + '</div>';
    body.innerHTML = html;
    body.dataset.cmpReady = '1';
    if (window.initCustomSelects) window.initCustomSelects(body);
    _amCmpInitWkBars(players);
    modal.style.display = 'flex';
  };

  function toggleStatPicker() {
    const picker = document.getElementById('amStatPicker');
    const btn = document.getElementById('amAddStatBtn');
    if (!picker) return;
    const open = picker.style.display !== 'none' && picker.style.display !== '';
    if (open) {
      picker.style.display = 'none';
      const srch = document.getElementById('amSpSearch');
      if (srch) { srch.value = ''; amSpFilter(''); }
      return;
    }
    buildStatPicker();
    picker.style.position = 'fixed';
    picker.style.display = '';
    requestAnimationFrame(function() {
      if (!btn) return;
      const rect = btn.getBoundingClientRect();
      const ph = picker.offsetHeight;
      picker.style.right = (window.innerWidth - rect.right) + 'px';
      picker.style.left = 'auto';
      if (rect.bottom + 6 + ph > window.innerHeight - 20) {
        picker.style.bottom = (window.innerHeight - rect.top + 6) + 'px';
        picker.style.top = 'auto';
      } else {
        picker.style.top = (rect.bottom + 6) + 'px';
        picker.style.bottom = 'auto';
      }
    });
  }

  // Close picker when clicking outside.
  document.addEventListener('click', function(e) {
    const wrap = document.getElementById('amAddStatWrap');
    if (wrap && !wrap.contains(e.target)) {
      const p = document.getElementById('amStatPicker');
      if (p) p.style.display = 'none';
    }
  });

  document.getElementById('amAddStatBtn').addEventListener('click', function(e) {
    e.stopPropagation();
    toggleStatPicker();
  });

  const _cmpBtn = document.getElementById('amComparePinnedBtn');
  if (_cmpBtn) _cmpBtn.addEventListener('click', function() { amShowCompare(); });

  function relevantPositions(m) {
    return (cfg.metrics[m] && cfg.metrics[m].positions) || ['QB','RB','WR','TE'];
  }
  function isEfficiency(m) { return !!(cfg.metrics[m] && cfg.metrics[m].efficiency); }
  function posColor(p) {
    return ({ QB:'#3b82f6', RB:'#22c55e', WR:'#f59e0b', TE:'#8b5cf6' })[p] || '#888';
  }
  function fmtVal(v, m) {
    if (v == null) return '-';
    const n = Number(v);
    const spec = m ? cfg.metrics[m] : null;
    if (spec && spec.pct) {
      const pct = spec.pctFrac ? n * 100 : n;
      return (Math.abs(pct) >= 10 ? pct.toFixed(1) : pct.toFixed(2)) + '%';
    }
    if ((spec && spec.integer) || Number.isInteger(n)) return Math.round(n).toFixed(0);
    return Math.abs(n) >= 100 ? n.toFixed(0) : n.toFixed(2);
  }
  function updateSortBtn() {
    sortBtn.innerHTML = state.sortDir === 'desc' ? 'High &rarr; Low' : 'Low &rarr; High';
    const chipLbl = document.getElementById('amSortChipLabel');
    if (chipLbl) chipLbl.textContent = state.sortDir === 'desc' ? 'High \u2192 Low' : 'Low \u2192 High';
    document.querySelectorAll('.am-sort-opt').forEach(function(b) {
      const on = b.getAttribute('data-sortdir') === state.sortDir;
      b.classList.toggle('active', on);
      b.setAttribute('aria-checked', on ? 'true' : 'false');
    });
  }
  // Sort chip + menu (Rankings pattern): the chip carries the current
  // direction; picking a menu option sets it directly. The sheet's
  // #amSortBtn stays as the toggle control and stays in sync through
  // updateSortBtn().
  window.amToggleSortMenu = function(force) {
    const menu = document.getElementById('amSortMenu');
    const chip = document.getElementById('amSortChip');
    if (!menu || !chip) return;
    const show = (typeof force === 'boolean') ? force : menu.style.display !== 'flex';
    menu.style.display = show ? 'flex' : 'none';
    chip.setAttribute('aria-expanded', show ? 'true' : 'false');
  };
  window.amPickSort = function(dir) {
    window.amToggleSortMenu(false);
    state.sortBy = state.metric;
    state.sortDir = dir === 'asc' ? 'asc' : 'desc'; state.page = 0;
    updateSortBtn(); updateSortHeaders(); amUpdateContextLine(); _persistAmView(); render();
  };
  document.addEventListener('click', function(e) {
    const menu = document.getElementById('amSortMenu');
    if (!menu || menu.style.display !== 'flex') return;
    if (e.target.closest('#amSortMenu') || e.target.closest('#amSortChip')) return;
    window.amToggleSortMenu(false);
  });
  function updateSortHeaders() {
    const ths = [
      { el: document.querySelector('#amTable thead th.am-player'), col: 'name' },
      { el: document.querySelector('#amTable thead th.am-games'), col: 'games' },
      { el: document.getElementById('amMetricHeader'), col: state.metric },
    ];
    state.extraMetrics.forEach(function(key) {
      const el = document.getElementById('amExtraHeader_' + key);
      if (el) ths.push({ el: el, col: key });
    });
    if (state.filterColKeys) {
      [...state.filterColKeys].forEach(function(key) {
        const el = document.getElementById('amFilterColHdr_' + key);
        if (el) ths.push({ el: el, col: key });
      });
    }
    ths.forEach(function({ el, col }) {
      if (!el) return;
      el.classList.add('am-sortable');
      el.classList.toggle('am-sort-asc', state.sortBy === col && state.sortDir === 'asc');
      el.classList.toggle('am-sort-desc', state.sortBy === col && state.sortDir === 'desc');
    });
  }
  function sortByCol(col) {
    if (state.sortBy === col) {
      state.sortDir = state.sortDir === 'desc' ? 'asc' : 'desc';
    } else {
      state.sortBy = col;
      if (col === 'name' || col === 'games') {
        state.sortDir = 'asc';
      } else {
        state.sortDir = (cfg.metrics[col] && cfg.metrics[col].lowerBetter) ? 'asc' : 'desc';
      }
    }
    state.page = 0;
    updateSortHeaders();
    amUpdateContextLine();
    _persistAmView();
    render();
  }
  // Filter columns: compact columns inserted right before the primary metric column
  // when a metric key is used as a combo filter condition. Share extraData with
  // extra metrics but render differently (number only, no bar, after Games column).
  function syncFilterCols() {
    syncTableHeader();
  }
  // Shared semantic sample-column builder for table rows, presets, manual
  // comparisons and CSV. Counts are grouped beside Games and de-duplicated by
  // identity, not by their display text.
  function contextColsFor() {
    const defs = {
      targets:{key:'tgt',label:'Tgt',title:'Targets in the selected season/week range'},
      carries:{key:'car',label:'Car',title:'Carries in the selected season/week range'},
      attempts:{key:'att',label:'Att',title:'Pass attempts in the selected season/week range'},
      dropbacks:{key:'db',label:'DB',title:'Qualifying dropbacks covered by the metric'},
      receptions:{key:'rec',label:'Rec',title:'Receptions in the selected season/week range'},
      snaps:{key:'snp',label:'Snaps',title:'Offensive snaps in the selected season/week range'},
      touches:{key:'tch',label:'Touches',title:'Touches (carries + receptions) in the selected season/week range'}
    };
    // Filter metrics count as selected too: a stat added as a custom filter
    // brings its companion column with it, same as an added compare column.
    const selected = [state.metric, ...state.extraMetrics,
      ...(state.filterColKeys ? [...state.filterColKeys] : [])];
    const explicit = new Set();
    if (selected.includes('total_targets')) explicit.add('targets');
    if (selected.includes('total_carries')) explicit.add('carries');
    if (selected.includes('total_receptions')) explicit.add('receptions');
    if (selected.includes('total_pass_att')) explicit.add('attempts');
    const wanted = [];
    // Presets declare their complete context (for example Receiving needs both
    // targets and receptions even though Target Share itself only uses targets).
    const preset = _activePresetId && _PRESETS[_activePresetId];
    (preset && preset.samples || []).forEach(function(identity) {
      if (identity !== 'games' && !explicit.has(identity) && !wanted.includes(identity)) wanted.push(identity);
    });
    selected.forEach(function(k) {
      // A metric's sample is one identity, or a list when its rate has two
      // component counts (First Down Rate divides by targets + carries).
      const sample = cfg.metrics[k] && cfg.metrics[k].sample;
      (Array.isArray(sample) ? sample : [sample]).forEach(function(identity) {
        if (identity && identity !== 'games' && !explicit.has(identity) && !wanted.includes(identity)) wanted.push(identity);
      });
    });
    const cols = wanted.map(k => Object.assign({id:'sample:' + k, semantic:k, kind:'sample'}, defs[k])).filter(Boolean);
    const rows = state.rows || [];
    // Context can ride on any fetched column payload: the primary rows,
    // an extra column's payload, or a filter column's payload.
    const ctxKeys = state.extraMetrics.concat(state.filterColKeys ? [...state.filterColKeys] : []);
    return cols.filter(function(c) {
      if (rows.some(function(r) { return r[c.key] != null; })) return true;
      return ctxKeys.some(function(k) {
        const ed = state.extraData[k];
        return ed && ed.context && Object.values(ed.context).some(v => v && v[c.key] != null);
      });
    });
  }
  function contextValue(row, key) {
    if (row[key] != null) return row[key];
    const rk = amRowKey(row);
    const ctxKeys = state.extraMetrics.concat(state.filterColKeys ? [...state.filterColKeys] : []);
    for (const metric of ctxKeys) {
      const ed = state.extraData[metric];
      if (ed && ed.context && ed.context[rk] && ed.context[rk][key] != null) return ed.context[rk][key];
    }
    return null;
  }
  function schemaValue(column, row) {
    if (column.kind === 'games') return row.games;
    if (column.kind === 'weeks') return row.weeks;
    if (column.kind === 'sample') return contextValue(row, column.key);
    if (column.kind === 'metric') {
      if (column.metricKey === state.metric) return row.value;
      const ed = state.extraData[column.metricKey];
      return ed && ed.byId[amRowKey(row)] !== undefined ? ed.byId[amRowKey(row)] : null;
    }
    return null;
  }
  // The single ordered schema is the contract between headers, rows and CSV.
  // No renderer is allowed to infer an additional volume column from vol_col.
  function tableColumnSchema() {
    const cols = [
      {id:'rank', kind:'rank', label:'#'},
      {id:'player', kind:'player', label:'Player', sortKey:'name'},
      {id:'season', kind:'season', label:'Year'},
      {id:'games', kind:'games', label:'G', title:'Games played in the selected period', sortKey:'games'},
      {id:'weeks', kind:'weeks',
       label: (state.weekRange === 'last2' || state.weekRange === 'last4') ? 'Gms' : 'Wks',
       title: (state.weekRange === 'last2' || state.weekRange === 'last4') ? 'Games included (per player)' : 'Weeks in range'}
    ];
    contextColsFor().forEach(c => cols.push(c));
    if (state.filterColKeys) [...state.filterColKeys].forEach(function(key) {
      if (key !== state.metric && !state.extraMetrics.includes(key)) cols.push({id:'filter:' + key,kind:'filter',metricKey:key,label:_mLabel(key),sortKey:key});
    });
    cols.push({id:'metric:' + state.metric,kind:'metric',metricKey:state.metric,label:_mLabel(state.metric),sortKey:state.metric,primary:true});
    state.extraMetrics.forEach(function(key) {
      const _locked = _mLocked(key);
      cols.push({id:'metric:' + key, kind:'metric', metricKey:key,
        label: _mLabel(key), sortKey:key, locked: _locked});
    });
    if (state.showTrends) cols.push({id:'trend',kind:'trend',label:'Recent'});
    return cols;
  }
  function syncTableHeader() {
    const tr = document.querySelector('#amTable thead tr');
    if (!tr) return;
    tr.innerHTML = '';
    tableColumnSchema().forEach(function(c) {
      const th = document.createElement('th'); th.dataset.columnId = c.id;
      th.textContent = c.label; if (c.title) th.title = c.title;
      if (c.locked) th.insertAdjacentHTML('beforeend', ' ' + _LOCK_SVG);
      if (c.kind === 'rank') th.className = 'am-rank';
      else if (c.kind === 'player') th.className = 'am-player';
      else if (c.kind === 'season') { th.className = 'am-season-col'; th.id = 'amSeasonColHdr'; th.style.display = amIsEachYear() ? '' : 'none'; }
      else if (c.kind === 'weeks') { th.className = 'am-weeks'; th.style.display = state.responseWeekFiltered ? '' : 'none'; }
      else if (c.kind === 'metric') { th.className = 'am-barcell' + (c.primary ? '' : ' am-extra-header') + (c.locked ? ' am-th-locked' : ''); th.id = c.primary ? 'amMetricHeader' : 'amExtraHeader_' + c.metricKey; _bindColTip(th,c.metricKey); if (c.locked) th.title = _mLabel(c.metricKey) + ' is PRO only: tap to unlock'; }
      else { th.className = 'am-games' + (c.kind === 'sample' ? ' am-context-col-hdr' : ' am-filter-col-hdr'); if (c.kind === 'filter') { th.id='amFilterColHdr_'+c.metricKey; _bindColTip(th,c.metricKey); } }
      if (c.locked) {
        // Locked PRO column header: tapping opens the paywall, not a sort.
        th.classList.add('am-sortable');
        th.addEventListener('click', function() {
          if (typeof window.showPaywall === 'function') window.showPaywall('advanced-metrics-metric-' + c.metricKey);
        });
      } else if (c.sortKey) { th.classList.add('am-sortable'); th.addEventListener('click',function(){sortByCol(c.sortKey);}); }
      tr.appendChild(th);
    });
    updateSortHeaders();
    if (typeof amLayoutTableColumns === 'function') amLayoutTableColumns();
  }
  // Table redesign (mobile): key the column widths to the ACTUAL metric
  // column count and morph between counts. The mode class and the two
  // registered custom properties live on the persistent #amTable element,
  // so the 320ms width transition in the <=600px block survives the
  // thead/tbody rebuilds a column change triggers. Desktop never consumes
  // the vars (every consuming rule is phone-only) and the inline table
  // width is cleared again off-phone.
  let _amPrevColMode = null;
  let _amLayoutBound = false;
  function amLayoutTableColumns() {
    const table = document.getElementById('amTable');
    if (!table) return;
    const wrap = table.closest('.am-table-wrap');
    const n = tableColumnSchema().filter(function(c) { return c.kind === 'metric'; }).length;
    const mode = n <= 1 ? '1' : (n === 2 ? '2' : 'many');
    // Leaving single-metric mode: fade the bars currently on screen
    // before the re-render replaces them (150ms opacity transition).
    if (_amPrevColMode === '1' && mode !== '1') {
      table.classList.add('am-bar-out');
      setTimeout(function() { table.classList.remove('am-bar-out'); }, 200);
    }
    const firstRun = _amPrevColMode === null;
    _amPrevColMode = mode;
    table.classList.toggle('am-cols-1', mode === '1');
    table.classList.toggle('am-cols-2', mode === '2');
    table.classList.toggle('am-cols-many', mode === 'many');
    if (!_amLayoutBound) {
      _amLayoutBound = true;
      let rzTimer = null;
      window.addEventListener('resize', function() {
        // Recompute the flexed Player width for the new wrap size, but
        // do not morph on a resize: suppress the transition for a beat.
        table.classList.add('am-noanim');
        clearTimeout(rzTimer);
        rzTimer = setTimeout(function() {
          amLayoutTableColumns();
          requestAnimationFrame(function() { table.classList.remove('am-noanim'); });
        }, 120);
      });
      window.matchMedia('(max-width: 600px)').addEventListener('change', function() {
        amLayoutTableColumns();
      });
    }
    if (firstRun) table.classList.add('am-noanim');
    const mq = window.matchMedia('(max-width: 600px)');
    if (!mq.matches) {
      table.style.width = '';
      if (firstRun) table.classList.remove('am-noanim');
      if (typeof amUpdateOverflowFade === 'function') amUpdateOverflowFade();
      return;
    }
    const wrapW = wrap ? wrap.clientWidth : 0;
    // Non-metric extras that can ride along on phones: the trend column
    // and the Each-year season column reserve their share too.
    const extraW = (state.showTrends ? 88 : 0) + (amIsEachYear() ? 52 : 0);
    let mw, pw;
    if (mode === '1') { mw = 132; pw = Math.max(120, wrapW - mw - extraW); }
    else if (mode === '2') { mw = 76; pw = Math.max(120, wrapW - 2 * mw - extraW); }
    else { mw = 76; pw = 148; }
    table.style.setProperty('--am-mw', mw + 'px');
    table.style.setProperty('--am-pw', pw + 'px');
    const total = pw + n * mw + extraW;
    table.style.width = (mode === 'many' && total > wrapW) ? total + 'px' : '';
    if (firstRun) requestAnimationFrame(function() { table.classList.remove('am-noanim'); });
    if (typeof amUpdateOverflowFade === 'function') amUpdateOverflowFade();
    // The mask state depends on the END width, so recheck once the
    // morph has settled as well as immediately.
    setTimeout(function() { if (typeof amUpdateOverflowFade === 'function') amUpdateOverflowFade(); }, 360);
  }
  function amUpdateOverflowFade() {
    const wrap = document.querySelector('.am-table-wrap');
    if (!wrap) return;
    wrap.classList.toggle('am-has-overflow', wrap.scrollWidth > wrap.clientWidth + 1);
  }
  function schemaSkeletonRows() {
    const ids = tableColumnSchema().map(c => c.id);
    return [0,1,2].map(function() {
      return '<tr class="am-row am-schema-skeleton">' + ids.map(function(id) {
        return '<td data-column-id="' + id + '"><span class="skeleton" style="display:block;height:12px;min-width:28px"></span></td>';
      }).join('') + '</tr>';
    }).join('');
  }
  function verifyRenderedSchema() {
    const expected = tableColumnSchema().map(c => c.id).join('|');
    document.querySelectorAll('#amTable tbody tr.am-row:not(.am-pin-divider)').forEach(function(tr) {
      const actual = [...tr.children].map(td => td.dataset.columnId || '').join('|');
      if (actual !== expected) console.error('Advanced Metrics column schema mismatch', {expected:expected, actual:actual});
    });
  }
  function syncContextCols() {
    syncTableHeader();
  }

  // Attach the shared metric-definition tooltip to a column header <th>.
  // Uses mouseenter/mouseleave (desktop hover) plus focus/blur (keyboard)
  // bound via addEventListener so the sort click-handler already on the
  // element is not affected.  Stores the bound functions on the element
  // itself so they can be removed cleanly when the primary metric header
  // is refreshed.
  function _bindColTip(th, key) {
    const desc = (cfg.metrics[key] && cfg.metrics[key].desc) || '';
    // Remove any previous tooltip listeners to avoid duplicates on re-bind.
    if (th._amTipEnter) { th.removeEventListener('mouseenter', th._amTipEnter); delete th._amTipEnter; }
    if (th._amTipLeave) { th.removeEventListener('mouseleave', th._amTipLeave); delete th._amTipLeave; }
    if (th._amTipFocus) { th.removeEventListener('focus', th._amTipFocus); delete th._amTipFocus; }
    if (th._amTipBlur) { th.removeEventListener('blur', th._amTipBlur); delete th._amTipBlur; }
    if (!desc) { delete th.dataset.def; th.removeAttribute('title'); th.removeAttribute('tabindex'); th.style.cursor = ''; return; }
    th.dataset.def = desc;
    th.removeAttribute('title');
    th.style.cursor = 'help';
    th.tabIndex = 0;
    th._amTipEnter = function(e) { if (typeof advEnterMetricDef === 'function') advEnterMetricDef(e); };
    th._amTipLeave = function(e) { if (typeof advLeaveMetricDef === 'function') advLeaveMetricDef(e); };
    th.addEventListener('mouseenter', th._amTipEnter);
    th.addEventListener('mouseleave', th._amTipLeave);
    th._amTipFocus = function(e) { if (typeof advEnterMetricDef === 'function') advEnterMetricDef(e); };
    th._amTipBlur = function(e) { if (typeof advLeaveMetricDef === 'function') advLeaveMetricDef(e); };
    th.addEventListener('focus', th._amTipFocus);
    th.addEventListener('blur', th._amTipBlur);
  }

  function syncExtraCols() {
    syncTableHeader();
    syncTrendHeader();
  }
  function updateMetricTip() {
    const info = document.getElementById('amMetricInfo');
    if (!info) return;
    const desc = (cfg.metrics[state.metric] && cfg.metrics[state.metric].desc) || '';
    if (desc) info.dataset.def = desc;
    else delete info.dataset.def;
  }
  // Lowest threshold for a metric - the sensible default so the leaderboard
  // isn't dominated by tiny-sample players (e.g. 1-carry QBs at 198 yds/carry).
  function defaultVol(m) {
    // Empty means "server-selected shared qualification", not unrestricted.
    // Explicit user choices remain in state.minVol and are sent unchanged.
    return '';
  }
  // Volume filter: switches between season options and weekly-appropriate options
  // depending on whether a week range is active.
  function updateVolCtrl() {
    if (!gamesCtrl || !minGamesSel) return;
    const mspec = cfg.metrics[state.metric];
    const isWeekly = state.weekRange && state.weekRange !== '';

    if (isWeekly) {
      const wv = mspec && mspec.weeklyVol;
      if (!wv || !wv.opts || !wv.opts.length) {
        gamesCtrl.style.display = 'none';
        return;
      }
      if (volLabel) volLabel.textContent = wv.label;
      const prev = state.minVol;
      minGamesSel.innerHTML = '<option value="">Any</option>'
        + wv.opts.map(v => '<option value="' + v + '"' + (String(v) === prev ? ' selected' : '') + '>' + v + '+</option>').join('');
      minGamesSel.value = prev || '';
      gamesCtrl.style.display = '';
    } else {
      const spec = mspec && mspec.minVol;
      if (!spec) { gamesCtrl.style.display = 'none'; return; }
      if (volLabel) volLabel.textContent = spec.label;
      const prev = state.minVol;
      minGamesSel.innerHTML = '<option value="">Any</option>'
        + (spec.opts || []).map(v => '<option value="' + v + '"' + (String(v) === prev ? ' selected' : '') + '>' + v + '+</option>').join('');
      minGamesSel.value = prev || '';
      gamesCtrl.style.display = '';
    }
    // Sync filter-bar visibility after the vol control state changes.
    updateFilterBar();
  }
  function updatePosButtons() {
    const rel = new Set(relevantPositions(state.metric));
    const sel = _posList();
    posWrap.querySelectorAll('[data-pos]').forEach(b => {
      const p = b.dataset.pos;
      const ok = rel.has(p);
      b.disabled = !ok;
      b.style.opacity = ok ? '' : '0.35';
      b.style.cursor = ok ? 'pointer' : 'not-allowed';
      const on = sel.indexOf(p) >= 0;
      b.classList.toggle('active', on);
      b.setAttribute('aria-pressed', on ? 'true' : 'false');
    });
  }
  // Compact week list -> "1-9" / "1-3, 7-10" for the traded-player tooltip.
  function amWeekRange(wks) {
    if (!wks || !wks.length) return '';
    wks = wks.slice().sort((a, b) => a - b);
    const parts = []; let s = wks[0], p = wks[0];
    for (let i = 1; i < wks.length; i++) {
      if (wks[i] === p + 1) { p = wks[i]; continue; }
      parts.push(s === p ? String(s) : s + '-' + p); s = p = wks[i];
    }
    parts.push(s === p ? String(s) : s + '-' + p);
    return parts.join(', ');
  }
  // Team cell label. For a player who was on one team all season this is just
  // the team code. For a mid-season trade it shows the team relevant to the
  // current view (the filtered team, else the primary) with a '*' whose tooltip
  // lists the weeks he was on it - so filtering "TB" for 2025 flags that a
  // traded player was only there part of the year.
  function amTeamLabel(r) {
    const teams = (r.teams && r.teams.length) ? r.teams : [r.team || ''];
    const sel = state.team ? state.team.toUpperCase() : '';
    let shown = r.team || '';
    if (sel && teams.some(t => (t || '').toUpperCase() === sel)) {
      shown = teams.find(t => (t || '').toUpperCase() === sel) || shown;
    }
    if (!r.multi_team) return shown;
    const wks = (r.team_weeks || {})[shown];
    const tip = (wks && wks.length)
      ? (shown + ': weeks ' + amWeekRange(wks) + ' · traded mid-season')
      : (shown + ' · multiple teams this season');
    return shown + '<span class="am-team-star" style="color:var(--accent);cursor:help;margin-left:1px;font-weight:700;" title="' + tip.replace(/"/g, '&quot;') + '">*</span>';
  }
  function populateTeamFilter() {
    if (!teamSel) return;
    // Include every team a player was on this season (traded players have a
    // `teams` array), not just their displayed team, so the filter offers both.
    const teams = [...new Set(state.rows.flatMap(r => (r.teams && r.teams.length ? r.teams : [r.team || ''])).filter(Boolean))].sort();
    const prev = state.team;
    teamSel.innerHTML = '<option value="">All Teams</option>'
      + teams.map(t => '<option value="' + t + '"' + (t === prev ? ' selected' : '') + '>' + t + '</option>').join('');
    if (!teams.includes(state.team)) state.team = '';
  }

  function trendArrow(curr, prev, metricKey) {
    if (prev == null || prev === undefined) return '';
    const mkey = metricKey || state.metric;
    const isLower = !!(cfg.metrics[mkey] && cfg.metrics[mkey].lowerBetter);
    const delta = Number(curr) - Number(prev);
    if (Math.abs(Number(prev)) < 0.001) return '';
    const pct = Math.abs(delta / Number(prev));
    if (pct < 0.03) return '';
    const improved = isLower ? delta < 0 : delta > 0;
    const word = improved ? 'Up' : 'Down';
    const tip = word + ' vs ' + (prevSeasonLabel() || 'last season') + ': '
      + fmtVal(prev, mkey) + ' → ' + fmtVal(curr, mkey);
    return improved
      ? '<span class="am-trend-up" title="' + tip + '">&#8593;</span>'
      : '<span class="am-trend-down" title="' + tip + '">&#8595;</span>';
  }
  function prevSeasonLabel() {
    const cur = state.season ? parseInt(state.season) : (cfg.seasons && cfg.seasons[0]);
    return cur ? String(cur - 1) : '';
  }

  // Combo filters on metric keys evaluate against state.extraData, which
  // loads async (fetchExtraData / _loadExtras). Until a filter key's data
  // lands, its value reads null for EVERY player, so the combo stage in
  // render() drops the whole board; if both fetch attempts fail, the entry
  // settles {failed:true} and the board stays dropped. Either way the
  // filter-empty verdict ("No players pass these filters") would claim the
  // filter matched no one when it has not actually been evaluated. These
  // helpers let the empty branch report the load state honestly instead;
  // a settled filter that genuinely matches no one still gets the verdict.
  function _amFilterLoadState() {
    const pending = [], failed = [];
    (state.comboFilters || []).forEach(function(f) {
      if (f.key === 'primary' || f.key === 'age' || f.key === 'exp') return;
      const ed = state.extraData[f.key];
      if (!ed) pending.push(f.key);
      else if (ed.failed) failed.push(f.key);
    });
    return { pending: pending, failed: failed };
  }
  function amRenderFilterLoad(empty, load) {
    if (load.failed.length) {
      const names = load.failed.map(function(k) { return _mLabel(k); }).join(', ');
      empty.innerHTML = '<div class="empty-state">'
        + '<p class="empty-state-title">Filter data failed to load</p>'
        + '<p class="empty-state-msg">' + _amEsc(names)
        + ' could not be loaded, so this filter has not been checked yet.</p>'
        + '<div class="am-empty-actions">'
        + load.failed.map(function(k) {
            return '<button type="button" class="am-empty-relax" onclick="amRetryExtra(\''
              + k + '\')">Retry ' + _amEsc(_mLabel(k)) + '</button>';
          }).join('')
        + '</div></div>';
      return;
    }
    const names = load.pending.map(function(k) { return _mLabel(k); }).join(', ');
    empty.innerHTML = '<div class="empty-state">'
      + '<p class="empty-state-title">Loading filter data</p>'
      + '<p class="empty-state-msg">' + _amEsc(names)
      + ' is still loading. The board updates as soon as it lands.</p>'
      + '</div>';
  }
  function render() {
    if (state.fetching) return; // keep the spinner up while a fetch is in flight
    const rel = new Set(relevantPositions(state.metric));
    const up = v => String(v || '').toUpperCase();

    // Sort the full positional set first to establish canonical ranks.
    const _selPos = _posList();
    const posRows = (!_selPos.length
      ? state.rows.filter(r => rel.has(up(r.position)))
      : state.rows.filter(r => _selPos.indexOf(up(r.position)) >= 0));
    posRows.sort((a, b) => {
      const desc = state.sortDir === 'desc';
      if (state.sortBy === 'name') {
        const diff = (a.name || '').localeCompare(b.name || '');
        return desc ? -diff : diff;
      }
      if (state.sortBy === 'games') {
        const av = a.vol != null ? a.vol : a.games;
        const bv = b.vol != null ? b.vol : b.games;
        return _amCmpVal(av, bv, desc);
      }
      if (state.sortBy === state.metric || !state.extraData[state.sortBy]) {
        return _amCmpVal(a.value, b.value, desc);
      }
      const ed = state.extraData[state.sortBy];
      return _amCmpVal(
        ed.byId[amRowKey(a)],
        ed.byId[amRowKey(b)],
        desc);
    });

    // Rank map so roster/search filters preserve original rank numbers.
    const rankMap = new Map(posRows.map((r, i) => [amRowKey(r), i + 1]));

    // All displayed primary values identical? Then quality ranks are
    // arbitrary and the percentile badge would be a lie (see percentileBadge).
    const _primNonMissing = posRows.map(r => r.value).filter(v => !_amMissing(v));
    const _primAllTie = _primNonMissing.length > 1
      && _primNonMissing.every(v => Number(v) === Number(_primNonMissing[0]));

    // Quality rank: standing on the PRIMARY metric in its "good" direction
    // (ascending for lower-is-better, descending otherwise), independent of the
    // current display sort. Drives the percentile badge so flipping the sort to
    // show the worst values first doesn't mislabel them as "Top 5%".
    const _primLower = !!(cfg.metrics[state.metric] && cfg.metrics[state.metric].lowerBetter);
    const qualityRankMap = new Map(
      posRows.slice()
        .sort((a, b) => _amCmpVal(a.value, b.value, !_primLower))
        .map((r, i) => [amRowKey(r), i + 1])
    );

    // Scale to the leaderboard's true max, honestly proportional: the
    // leader is 100% and every other bar is value/max. The old scale
    // capped at p95 * 1.3 to keep an outlier leader from squishing the
    // rest, but on a wide field (Targets/G: field avg 2.67) that cap
    // landed below the leaders, so 13.29, 11.69 and 10.15 ALL clamped
    // to identical 100%-full bars (Kaedon's 2026-12-15 screenshot). A bar
    // that saturates for different values is a lie; squished small
    // bars at the bottom of the board are the honest picture.
    const _vals = posRows.filter(r => !_amMissing(r.value))
      .map(r => Math.abs(Number(r.value))).sort((a, b) => a - b);
    const _trueMax = _vals[_vals.length - 1] || 1;
    const maxAbs = _trueMax || 1;
    // Signed field detection: when any value is negative (EPA, CPOE, RYOE…),
    // |value|/max would draw a long bar for a below-average player. Use a
    // min→max mapping instead. Lower-better metrics are inverted so good = long.
    const _signedVals = posRows.map(r => r.value).filter(v => !_amMissing(v)).map(v => Number(v));
    const _fieldMin = _signedVals.length ? Math.min.apply(null, _signedVals) : 0;
    const _fieldMax = _signedVals.length ? Math.max.apply(null, _signedVals) : 1;
    // Bar fill %: relative-to-leader for normal non-negative higher-better
    // metrics; min→max (direction-aware) for signed or lower-better metrics.
    function _barPct(val, opts) {
      if (val == null || isNaN(Number(val))) return 2;
      const v = Number(val);
      if (opts.signed || opts.lower) {
        const span = (opts.fieldMax - opts.fieldMin) || 1;
        let t = (v - opts.fieldMin) / span;
        if (opts.lower) t = 1 - t;
        return Math.round(8 + Math.max(0, Math.min(1, t)) * 92);
      }
      // One decimal of precision so close values (10.15 vs 10.08) do
      // not round to the same whole-percent width either.
      return Math.min(100, Math.max(2, Math.round(Math.abs(v) / opts.capMax * 1000) / 10));
    }
    const _primBar = { signed: _fieldMin < 0, lower: _primLower,
      fieldMin: _fieldMin, fieldMax: _fieldMax, capMax: maxAbs };

    // Extra columns: same logic - scale to the max among the displayed rows so the leader fills the bar.
    const extraMaxMap = {};
    const extraAvgMap = {};
    const extraRankMap = {};
    const extraRankTotal = {};
    const extraTieMap = {};  // key -> true when every displayed value ties
    const extraBarMap = {};  // key -> {signed, lower, fieldMin, fieldMax, capMax}
    state.extraMetrics.forEach(function(key) {
      const ed = state.extraData[key];
      if (!ed) return;
      let mx = 0, sum = 0, n = 0, fMin = Infinity, fMax = -Infinity;
      posRows.forEach(function(r) {
        const v = ed.byId[amRowKey(r)];
        if (v != null) {
          const nv = Number(v) || 0;
          mx = Math.max(mx, Math.abs(nv));
          fMin = Math.min(fMin, nv); fMax = Math.max(fMax, nv);
          sum += nv;
          n++;
        }
      });
      extraMaxMap[key] = mx || 1;
      if (n) {
        const _eLow = !!(cfg.metrics[key] && cfg.metrics[key].lowerBetter);
        extraBarMap[key] = { signed: fMin < 0, lower: _eLow,
          fieldMin: fMin, fieldMax: fMax, capMax: mx || 1 };
      }
      if (n) extraAvgMap[key] = sum / n;
      const _extraLower = !!(cfg.metrics[key] && cfg.metrics[key].lowerBetter);
      const _ePairs = posRows
        .map(r => [amRowKey(r), ed.byId[amRowKey(r)]])
        .filter(([, v]) => v != null)
        .sort((a, b) => { const d = Number(a[1]) - Number(b[1]); return _extraLower ? d : -d; });
      const _eRankMap = {};
      _ePairs.forEach(([id], i) => { _eRankMap[id] = i + 1; });
      extraRankMap[key] = _eRankMap;
      extraRankTotal[key] = _ePairs.length;
      // All displayed values identical -> percentile badges would be arbitrary.
      const _eDistinct = new Set(_ePairs.map(([, v]) => Number(v)));
      extraTieMap[key] = _ePairs.length > 1 && _eDistinct.size <= 1;
    });



    // Apply roster/search filters for display only (order already set by posRows sort).
    // Pinned players float to the top of the display; rank numbers reflect sort position.
    let displayRows = state.pinnedIds.size > 0
      ? [...posRows.filter(r => state.pinnedIds.has(String(r.player_id))),
         ...posRows.filter(r => !state.pinnedIds.has(String(r.player_id)))]
      : posRows.slice();
    if (state.rosterOnly) displayRows = displayRows.filter(r => ownedIds.has(String(r.player_id)));
    if (state.search) {
      const q = state.search.toLowerCase();
      displayRows = displayRows.filter(r => (typeof brScorePlayerName === 'function') ? brScorePlayerName(r, q) > 0 : (r.name || '').toLowerCase().includes(q));
    }
    if (state.team) {
      const _st = state.team.toUpperCase();
      // Match any team the player was on this season (handles mid-season trades).
      displayRows = displayRows.filter(r => {
        const ts = (r.teams && r.teams.length) ? r.teams : [r.team || ''];
        return ts.some(t => (t || '').toUpperCase() === _st);
      });
    }
    if (state.ageMin !== '' || state.ageMax !== '') {
      displayRows = displayRows.filter(function(r) {
        const age = r.age;
        if (age == null) return false;
        if (state.ageMin !== '' && age < Number(state.ageMin)) return false;
        if (state.ageMax !== '' && age > Number(state.ageMax)) return false;
        return true;
      });
    }
    state.comboFilters.forEach(function(f) {
      displayRows = displayRows.filter(function(r) {
        let v;
        if (f.key === 'primary') {
          v = Number(r.value);
        } else if (f.key === 'age') {
          v = r.age != null ? Number(r.age) : null;
        } else if (f.key === 'exp') {
          v = r.years_exp != null ? Number(r.years_exp) : null;
        } else {
          const ed2 = state.extraData[f.key];
          v = ed2 ? ed2.byId[amRowKey(r)] : undefined;
          v = (v !== undefined && v !== null) ? Number(v) : null;
        }
        if (v == null) return false;
        return f.op === 'gte' ? v >= Number(f.val) : v <= Number(f.val);
      });
    });
    // Hide rows that lack data in most of the loaded extra metric columns (e.g. a
    // fullback shown with all dashes when rushing efficiency metrics are added).
    if (state.extraMetrics.length > 0) {
      // Only columns that can actually carry values count toward the hit
      // budget. PRO-locked and failed columns settle with an empty byId by
      // construction, so counting them inflates minHits past what the free,
      // healthy columns can ever reach (a logged-out Key Metrics board has
      // 3 of 8 extras locked) and the whole board filters to the empty
      // state even though the primary data is fine.
      const loadedExtras = state.extraMetrics.filter(k => {
        const ed = state.extraData[k];
        return ed && !ed.proLocked && !ed.failed;
      });
      if (loadedExtras.length > 0) {
        const minHits = Math.max(1, Math.ceil(loadedExtras.length / 2));
        displayRows = displayRows.filter(function(r) {
          let hits = 0;
          for (let i = 0; i < loadedExtras.length; i++) {
            const ed = state.extraData[loadedExtras[i]];
            if (ed && ed.byId[amRowKey(r)] != null) { hits++; if (hits >= minHits) return true; }
          }
          return false;
        });
      }
    }

    if (loading) loading.style.display = 'none';
    if (!displayRows.length) {
      // No data: hide the table (headers included) and show the empty state
      // in its place instead of stacking "No data yet" above the headers.
      empty.style.display = ''; tbody.innerHTML = '';
      if (tableWrap) tableWrap.style.display = 'none';
      if (avgNote) avgNote.style.display = 'none';
      if (paginationEl) paginationEl.style.display = 'none';
      const _fLoad = _amFilterLoadState();
      if (state.rosterOnly) {
        window.brEmptyState(empty, { icon: 'search', title: 'No ranked players', message: 'None of your rostered players rank for this metric yet.' });
      } else if (_fLoad.pending.length || _fLoad.failed.length) {
        // An active combo filter whose data is still loading (or failed)
        // empties the board by construction: say that, not "no players
        // pass", which is only true once the data has actually landed.
        amRenderFilterLoad(empty, _fLoad);
      } else if (amActiveFilterChips().length) {
        // Active filters emptied the board: name them and offer one-tap
        // relax actions instead of the generic no-data copy.
        amRenderFilterEmpty(empty);
      } else {
        window.brEmptyState(empty, { icon: 'search', title: 'No data yet', message: 'This metric doesn’t have enough sample to rank for the current filters.' });
      }
      return;
    }
    empty.style.display = 'none';
    if (tableWrap) tableWrap.style.display = '';

    // Average marker across all displayed rows (position-filtered but not roster/search filtered).
    let avgPct = null;
    if (posRows.length) {
      const avg = posRows.reduce((s, r) => s + (Number(r.value) || 0), 0) / posRows.length;
      avgPct = Math.max(0, Math.min(100, _barPct(avg, _primBar)));
      if (avgNote) {
        avgNote.style.display = '';
        const lbl = _posLabel();
        // One entry per visible metric column: primary first, then extras.
        const parts = [(_mLabel(state.metric))
          + ' ' + fmtVal(avg, state.metric)];
        state.extraMetrics.forEach(function(key) {
          if (extraAvgMap[key] != null) {
            parts.push((_mLabel(key))
              + ' ' + fmtVal(extraAvgMap[key], key));
          }
        });
        avgNoteTxt.textContent = lbl + ' averages: ' + parts.join(' · ');
        if (parts.length === 1) avgNoteTxt.textContent = lbl + ' average: ' + fmtVal(avg, state.metric);
        // Mobile rework: collapsed one-liner ("Field avg · <Metric> <val>") plus
        // an expandable grid. Desktop keeps the paragraph above untouched.
        const avgToggleTxt = document.getElementById('amAvgToggleText');
        if (avgToggleTxt) {
          avgToggleTxt.textContent = '';
          const primaryLabel = _mLabel(state.metric);
          avgToggleTxt.append(document.createTextNode(lbl + ' avg · ' + primaryLabel + ' '));
          const avgVal = document.createElement('b');
          avgVal.textContent = fmtVal(avg, state.metric);
          avgToggleTxt.append(avgVal);
        }
        const avgGrid = document.getElementById('amAvgGrid');
        if (avgGrid) {
          avgGrid.textContent = '';
          parts.forEach(function(p) {
            const cell = document.createElement('div');
            cell.className = 'am-avg-cell';
            const idx = p.lastIndexOf(' ');
            cell.append(document.createTextNode(idx > 0 ? p.slice(0, idx) + ' ' : p));
            if (idx > 0) {
              const vb = document.createElement('b');
              vb.textContent = p.slice(idx + 1);
              cell.append(vb);
            }
            avgGrid.append(cell);
          });
        }
        if (avgNote) avgNote.classList.toggle('am-avg-open', !!window.__amAvgOpen);
        // Legend only when there are trend arrows to explain (single-metric view
        // with prior-season data loaded).
        const trendLegend = document.getElementById('amTrendLegend');
        if (trendLegend) {
          const hasTrend = state.extraMetrics.length === 0
            && state.prevData && Object.keys(state.prevData).length > 0;
          trendLegend.style.display = hasTrend ? '' : 'none';
        }
      }
    } else if (avgNote) {
      avgNote.style.display = 'none';
    }

    // Snapshot the fully filtered/sorted view (pre-pagination) for CSV export.
    state._exportRows = displayRows;

    // Pagination: clamp current page then slice.
    const total = displayRows.length;
    const countEl = document.getElementById('amCount');
    if (countEl) countEl.textContent = total ? ('Showing ' + total + ' player' + (total === 1 ? '' : 's')) : '';
    const maxPage = Math.max(0, Math.ceil(total / PAGE_SIZE) - 1);
    if (state.page > maxPage) state.page = maxPage;
    const start = state.page * PAGE_SIZE;
    const pageRows = displayRows.slice(start, start + PAGE_SIZE);

    // Rank by sort position in posRows (not display position) so pinned players
    // show their true rank rather than 1, 2, 3... just because they float to top.
    const _visibleIds = new Set(displayRows.map(r => amRowKey(r)));
    const filteredRankMap = new Map(
      posRows
        .filter(r => _visibleIds.has(amRowKey(r)))
        .map((r, i) => [amRowKey(r), i + 1])
    );

    const multiMode = state.extraMetrics.length > 0;
    const totalRanked = posRows.length;
    const _rowsHtml = pageRows.map((r, i) => {
      const safe = (r.name || '').replace(/'/g, "\\'");
      const col = posColor(r.position);
      const owned = ownedIds.has(String(r.player_id));
      const pinned = state.pinnedIds.has(String(r.player_id));
      const rank = filteredRankMap.get(amRowKey(r)) || '';
      const gamesCell = '<td class="am-games" data-column-id="games">' + (r.games != null ? r.games : '–') + '</td>';
      const weeksCell = '<td class="am-weeks" data-column-id="weeks" style="display:' + (!!(state.weekRange && state.weekRange !== '') ? '' : 'none') + '">' + (r.weeks != null ? r.weeks : '–') + '</td>';
      // Context volume cells (plain numbers, like Games) for the metric's category.
      let contextCells = '';
      contextColsFor().forEach(function(c) {
        const cv = schemaValue(c, r);
        contextCells += '<td class="am-games" data-column-id="' + c.id + '">' + (cv != null ? cv : '–') + '</td>';
      });
      const pinBtn = '<button class="am-pin-btn' + (pinned ? ' am-pin-active' : '') + '" '
        + 'onclick="event.stopPropagation();amTogglePin(\'' + r.player_id + '\')" '
        + 'title="' + (pinned ? 'Unpin' : (state.pinnedIds.size >= _AM_MAX_PINS ? 'Unpin another player first (max 5)' : 'Pin to compare')) + '">' + _PIN_SVG + '</button>';
      const rankCell = '<td class="am-rank" data-column-id="rank"><div class="am-rank-cell">' + pinBtn + '<span>' + rank + '</span></div></td>';
      // Mobile Fit 3: the # column is display:none on phones, so the rank
      // folds into this subline under the name (.am-player-sub only renders
      // at <=600px; desktop keeps the separate # column and the right-hand
      // team/pos meta). Position is left out of the subline when the view
      // is already filtered to exactly that one position: it adds nothing
      // there. The pin button rides along so pinning still works on phones.
      const _posNow = _posList();
      const _subPos = (r.position && !(_posNow.length === 1 && _posNow[0] === r.position))
        ? ' <span style="color:' + col + ';font-weight:600">' + r.position + '</span>' : '';
      // No YOURS ownership chip in this table (removed 2026-12-15 at
      // Kaedon's word: it clipped in the pinned player column). Owned
      // rows keep their .am-owned row wash; no chip renders in the
      // subline or beside the name at any width.
      const playerSub = '<span class="am-player-sub">' + pinBtn + '#' + rank + ' · ' + amTeamLabel(r) + _subPos
        + '</span>';
      const playerCell = '<td class="am-player" data-column-id="player"><div class="am-player-inner">'
        + '<span class="am-player-main"><span class="am-name">' + (r.name || '') + '</span>'
        + playerSub + '</span>'
        + _weeklyChipHtml(r)
        + '<span class="am-player-right">'
        + '<span class="am-meta">' + amTeamLabel(r) + '</span>'
        + '<span class="am-meta" style="color:' + col + ';font-weight:600">' + r.position + '</span>'
        + '</span></div></td>';
      const showYear = amIsEachYear();
      const seasonCell = '<td class="am-season-col" data-column-id="season"' + (showYear ? '' : ' style="display:none"') + '>'
        + (showYear && r.season != null ? r.season : '') + '</td>';

      // Compact filter-column cells (appear right before the primary metric cell).
      let filterColCells = '';
      if (state.filterColKeys && state.filterColKeys.size) {
        [...state.filterColKeys].forEach(function(fkey) {
          if (fkey === state.metric || state.extraMetrics.includes(fkey)) return;
          const fed = state.extraData[fkey];
          if (!fed) {
            filterColCells += '<td class="am-games" data-column-id="filter:' + fkey + '" style="opacity:.35">–</td>';
            return;
          }
          const fval = fed.byId[amRowKey(r)];
          filterColCells += '<td class="am-games" data-column-id="filter:' + fkey + '">' + (fval != null ? fmtVal(fval, fkey) : '–') + '</td>';
        });
      }

      const badge = percentileBadge(qualityRankMap.get(amRowKey(r)) || rank, totalRanked, _primAllTie);
      const primaryValue = schemaValue({kind:'metric', metricKey:state.metric}, r);
      const prevVal = amIsMultiSeason() ? null : state.prevData[String(r.player_id)];
      const trend = trendArrow(r.value, prevVal);
      let metricCell;
      if (!multiMode) {
        const pct = _barPct(Number(primaryValue), _primBar);
        const avgLbl = (avgPct != null && i === 0) ? '<span class="am-bar-avg-lbl">AVG</span>' : '';
        const avgMark = (avgPct != null)
          ? '<div class="am-bar-avg" style="left:' + avgPct + '%" title="' + _posLabel() + ' average">' + avgLbl + '</div>'
          : '';
        metricCell = '<td class="am-barcell" data-column-id="metric:' + state.metric + '"><div class="am-metric-cell">'
          + '<div class="am-metric-bar"><div class="am-bar-track"><div class="am-bar-fill" style="width:' + pct + '%;background:' + col + '"></div>' + avgMark + '</div></div>'
          + '<div class="am-val-wrap"><div class="am-val-row">' + trend + '<span class="am-val">' + fmtVal(primaryValue, state.metric) + '</span></div>' + badge + '</div>'
          + '</div></td>';
      } else {
        const pct = _barPct(Number(primaryValue), _primBar);
        const avgLbl2 = (avgPct != null && i === 0) ? '<span class="am-bar-avg-lbl">AVG</span>' : '';
        const avgMark2 = (avgPct != null)
          ? '<div class="am-bar-avg" style="left:' + avgPct + '%" title="' + _posLabel() + ' average">' + avgLbl2 + '</div>'
          : '';
        metricCell = '<td class="am-barcell" data-column-id="metric:' + state.metric + '"><div class="am-metric-cell">'
          + '<div class="am-metric-bar"><div class="am-bar-track"><div class="am-bar-fill" style="width:' + pct + '%;background:' + col + '"></div>' + avgMark2 + '</div></div>'
          + '<div class="am-val-wrap"><div class="am-val-row">' + trend + '<span class="am-val">' + fmtVal(primaryValue, state.metric) + '</span></div>' + badge + '</div>'
          + '</div></td>';
        state.extraMetrics.forEach(function(key) {
          const ed = state.extraData[key];
          if (!ed) {
            metricCell += '<td class="am-barcell" data-column-id="metric:' + key + '"><div class="am-metric-cell">'
              + '<div class="am-metric-bar"><div class="am-skel-bar"></div></div>'
              + '<div class="am-val-wrap"><span class="am-val" style="opacity:.25">–</span></div>'
              + '</div></td>';
            return;
          }
          // PRO-locked extra column: the column renders blocked, like a
          // paywalled column. Blurred placeholder bars (deterministic width
          // per player so it reads as hidden data) plus a lock badge; the
          // whole column is one click target that opens the paywall.
          if (ed.proLocked) {
            const _ml = _mLabel(key);
            const _rs = String(amRowKey(r)); let _hh = 0;
            for (let _i = 0; _i < _rs.length; _i++) _hh = (_hh * 31 + _rs.charCodeAt(_i)) % 97;
            const _bw = 30 + _hh;
            metricCell += '<td class="am-barcell am-cell-locked" data-column-id="metric:' + key + '"'
              + ' data-pro-metric="' + key + '" title="' + _esc(_ml) + ' is PRO only: tap to unlock">'
              + '<div class="am-metric-cell"><div class="am-metric-bar"><div class="am-bar-track"><div class="am-bar-fill am-locked-blur" style="width:' + _bw + '%"></div></div></div>'
              + '<div class="am-val-wrap">' + _LOCK_SVG + '</div>'
              + '</div></td>';
            return;
          }
          // Failed column: the fetch (and its one retry) produced no data.
          // Say so in the cell and offer a per-column retry. A plain dash
          // here would read as "this player has no data" and hide the
          // failure entirely.
          if (ed.failed) {
            metricCell += '<td class="am-barcell" data-column-id="metric:' + key + '"><div class="am-metric-cell">'
              + '<div class="am-val-wrap"><button type="button" data-am-retry="' + key + '"'
              + ' title="' + _esc(_mLabel(key)) + ' failed to load. Tap to retry."'
              + ' style="padding:3px 10px;border:1px solid var(--border);border-radius:8px;background:var(--card);color:var(--accent,#2563eb);cursor:pointer;font-weight:700;font-size:11px;">Retry</button></div>'
              + '</div></td>';
            return;
          }
          const val = schemaValue({kind:'metric', metricKey:key}, r);
          const _eBar = extraBarMap[key] || { signed: false, lower: false, fieldMin: 0, fieldMax: 1, capMax: extraMaxMap[key] };
          const pctBar = val != null ? _barPct(Number(val), _eBar) : 2;
          const disp = val != null ? fmtVal(val, key) : '–';
          const avgVE = extraAvgMap[key];
          const avgMarkE = (avgVE != null)
            ? '<div class="am-bar-avg" style="left:' + Math.max(0, Math.min(100, _barPct(avgVE, _eBar))) + '%" '
              + 'title="Average: ' + fmtVal(avgVE, key) + '"></div>'
            : '';
          const rkE = extraRankMap[key] ? extraRankMap[key][amRowKey(r)] : null;
          const badgeE = (rkE && extraRankTotal[key]) ? percentileBadge(rkE, extraRankTotal[key], extraTieMap[key]) : '';
          const prevE = (!amIsMultiSeason() && state.extraPrevData[key]) ? state.extraPrevData[key][String(r.player_id)] : undefined;
          const trendE = (val != null && prevE !== undefined) ? trendArrow(val, prevE, key) : '';
          metricCell += '<td class="am-barcell" data-column-id="metric:' + key + '"><div class="am-metric-cell">'
            + '<div class="am-metric-bar"><div class="am-bar-track"><div class="am-bar-fill" style="width:' + pctBar + '%;background:' + col + '"></div>' + avgMarkE + '</div></div>'
            + '<div class="am-val-wrap"><div class="am-val-row">' + trendE + '<span class="am-val">' + disp + '</span></div>' + badgeE + '</div>'
            + '</div></td>';
        });
      }

      // Divider row after the last pinned player (when pinned and unpinned are both present).
      const nextRow = pageRows[i + 1];
      const isPinBoundary = pinned && nextRow && !state.pinnedIds.has(String(nextRow.player_id));
      const divider = isPinBoundary
        ? '<tr class="am-pin-divider"><td colspan="99"></td></tr>'
        : '';

      return '<tr class="am-row' + (owned ? ' am-owned' : '') + (pinned ? ' am-pinned' : '') + '" data-rk-key="' + amRowKey(r) + '" style="cursor:pointer;" '
        + 'onclick="window.openPlayerModal&&openPlayerModal(\'' + r.player_id + '\',\'' + safe + '\',{tab:\'metrics\'})">'
        + rankCell
        + playerCell
        + seasonCell
        + gamesCell
        + weeksCell
        + contextCells
        + filterColCells
        + metricCell
        + (state.showTrends ? trendCellHtml(r.player_id, col) : '')
        + '</tr>' + divider;
    }).join('');
    // Animated re-sort: climbers/fallers tint by rank movement (a FLIP glide is
    // impossible on real <tr>s, which ignore transforms). Falls back to a plain
    // swap when the motion helper is unavailable.
    if (window.brTableSortSwap) window.brTableSortSwap(tbody, _rowsHtml, 'data-rk-key');
    else tbody.innerHTML = _rowsHtml;
    verifyRenderedSchema();
    if (typeof amUpdateOverflowFade === 'function') amUpdateOverflowFade();

    updateComparePinnedBtn();

    // Pagination controls.
    if (paginationEl) {
      if (total > PAGE_SIZE) {
        paginationEl.style.display = '';
        const end = Math.min(start + PAGE_SIZE, total);
        paginationEl.innerHTML = '<button class="am-page-btn" id="amPagePrev"' + (state.page === 0 ? ' disabled' : '') + '>&larr; Prev</button>'
          + '<span class="am-page-info">' + (start + 1) + '–' + end + ' of ' + total + '</span>'
          + '<button class="am-page-btn" id="amPageNext"' + (state.page >= maxPage ? ' disabled' : '') + '>Next &rarr;</button>';
        document.getElementById('amPagePrev').onclick = () => { state.page--; render(); };
        document.getElementById('amPageNext').onclick = () => { state.page++; render(); };
      } else {
        paginationEl.style.display = 'none';
      }
    }
  }
  function updateVolHeader() {
    // Legacy code relabelled the Games header from metric-specific vol_col while
    // the body still rendered games. That produced duplicate CAR headers and
    // shifted-looking Passing values. Rebuild both from the canonical schema.
    syncTableHeader();
  }
  // Resolve ranges against the selected season's actual populated weeks.
  function availableWeeks() {
    if (amIsMultiSeason()) return [];
    const year = amSelectedSeasons()[0];
    return ((cfg.availableWeeksBySeason || {})[String(year)] || []).map(Number).sort(function(a,b){return a-b;});
  }
  function isMetricWeeklyCapable() {
    return !!(cfg.metrics[state.metric] && cfg.metrics[state.metric].weeklyCapable) && !amIsMultiSeason();
  }
  function resolveWeekRange() {
    const weeks = availableWeeks();
    if (!state.weekRange || !weeks.length || !isMetricWeeklyCapable()) return { ws: null, we: null };
    const lo = weeks[0], hi = weeks[weeks.length - 1];
    if (state.weekRange === 'last2' || state.weekRange === 'last4') {
      const count = state.weekRange === 'last2' ? 2 : 4;
      const picked = weeks.slice(-count);
      return { ws: picked[0], we: picked[picked.length - 1] };
    }
    if (state.weekRange === 'custom') {
      const ws = Math.max(lo, Math.min(hi, Number(state.weekStart)));
      const we = Math.max(lo, Math.min(hi, Number(state.weekEnd)));
      return { ws: Math.min(ws,we), we: Math.max(ws,we) };
    }
    return { ws: null, we: null };
  }

  // Fetch-param view of the active range. Last 2 / Last 4 are per-player
  // last-games windows: they travel as last_n_games and deliberately NOT
  // as week_start/week_end, which remain the calendar Custom range.
  // resolveWeekRange() above still resolves the calendar span for the
  // week bar, URL sync and sort order; only the fetch params differ.
  function amRangeFetchParams() {
    if (!state.weekRange || !isMetricWeeklyCapable()) return { lastN: null, ws: null, we: null };
    if (state.weekRange === 'last2') return { lastN: 2, ws: null, we: null };
    if (state.weekRange === 'last4') return { lastN: 4, ws: null, we: null };
    const r = resolveWeekRange();
    return { lastN: null, ws: r.ws, we: r.we };
  }
  function _amApplyRangeParams(p) {
    const r = amRangeFetchParams();
    if (r.lastN) p.set('last_n_games', String(r.lastN));
    if (r.ws) p.set('week_start', String(r.ws));
    if (r.we) p.set('week_end', String(r.we));
    return p;
  }
  // Short label for the active range in notes: games wording for the
  // per-player shortcuts, the week span for a Custom range.
  function _amRangeNoteLabel() {
    if (state.weekRange === 'last2') return 'Last 2 games';
    if (state.weekRange === 'last4') return 'Last 4 games';
    const wr = resolveWeekRange();
    if (wr.ws && wr.we) return 'W' + wr.ws + '–W' + wr.we;
    return '';
  }

  function updateWeekNote(isWeekFiltered, weekCapable) {
    const el = document.getElementById('amWeekNote');
    if (!el) return;
    // The response is authoritative about whether filtering was applied. For a
    // non-weekly metric, always explain why the disabled control is season-only.
    if (!weekCapable) el.style.display = 'flex';
    else el.style.display = 'none';
  }

  // ── Graph Metrics (scatter X vs Y, optional bubble = 3rd metric) ──────────
  function _amEsc(s) {
    return String(s == null ? '' : s)
      .replace(/&/g, '&amp;').replace(/</g, '&lt;')
      .replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }
  // Short label = surname, keeping a generational suffix attached
  // (e.g. "Harold Fannin Jr." -> "Fannin Jr.", "Marvin Harrison Jr." -> "Harrison Jr.").
  function _amLastName(name) {
    const parts = String(name || '').trim().split(/\s+/).filter(Boolean);
    if (!parts.length) return '';
    const SUF = /^(jr|sr|ii|iii|iv|v)\.?$/i;
    const last = parts.length - 1;
    if (parts.length >= 2 && SUF.test(parts[last])) return parts[last - 1] + ' ' + parts[last];
    return parts[last];
  }
  // Graph's own theme (independent of the site, so shared images can be either).
  // Defaults to the current site theme when the modal opens.
  let _amGraphTheme = (document.documentElement.getAttribute('data-theme') === 'dark') ? 'dark' : 'light';
  function _amGraphPalette() {
    return (_amGraphTheme === 'dark')
      ? { bg: '#0f172a', text: '#e2e8f0', muted: '#94a3b8',
          grid: 'rgba(148,163,184,.22)', axis: 'rgba(148,163,184,.45)', border: 'rgba(148,163,184,.25)' }
      : { bg: '#ffffff', text: '#1e293b', muted: '#64748b',
          grid: 'rgba(100,116,139,.16)', axis: 'rgba(100,116,139,.40)', border: 'rgba(100,116,139,.20)' };
  }
  // Preload the BR logo (theme-appropriate) as a data URI so it embeds in the SVG
  // and survives canvas rasterization for the shareable PNG.
  const _amLogoCache = {};
  function _amLoadLogo(theme) {
    if (_amLogoCache[theme] !== undefined) return Promise.resolve(_amLogoCache[theme]);
    const url = (theme === 'dark') ? '/static/BR_Logo_dark.png?v=6c0c4828' : '/static/BR_Logo.png?v=6c0c4828';
    return fetch(url).then(function(r) { return r.ok ? r.blob() : null; }).then(function(b) {
      if (!b) { _amLogoCache[theme] = ''; return ''; }
      return new Promise(function(res) {
        const fr = new FileReader();
        fr.onload = function() { _amLogoCache[theme] = fr.result; res(fr.result); };
        fr.onerror = function() { _amLogoCache[theme] = ''; res(''); };
        fr.readAsDataURL(b);
      });
    }).catch(function() { _amLogoCache[theme] = ''; return ''; });
  }
  function _amSyncGraphThemeBtn() {
    const b = document.getElementById('amGraphThemeBtn');
    if (b) b.innerHTML = (_amGraphTheme === 'dark')
      ? '<span style="font-size:13px;">☾</span> Dark'
      : '<span style="font-size:13px;">☀</span> Light';
  }
  window.amToggleGraphTheme = function() {
    _amGraphTheme = (_amGraphTheme === 'dark') ? 'light' : 'dark';
    _amSyncGraphThemeBtn();
    _amAnimPending = 'none';
    window.amRenderGraph();
  };
  window.amToggleGraphLabelAxis = function() {
    _amGraphLabelAxis = (_amGraphLabelAxis === 'y') ? 'x' : 'y';
    const btn = document.getElementById('amGraphLabelAxisBtn');
    if (btn) btn.textContent = (_amGraphLabelAxis === 'y') ? 'Y vals' : 'X vals';
    _amAnimPending = 'labels';
    window.amRenderGraph();
  };
  window.amToggleGraphQuadrants = function() {
    _amGraphQuadrants = !_amGraphQuadrants;
    const btn = document.getElementById('amGraphQuadrantsBtn');
    if (btn) btn.classList.toggle('am-active', _amGraphQuadrants);
    _amAnimPending = 'quadrants';
    window.amRenderGraph();
  };
  // ── Graph zoom (axis zoom) ──────────────────────────────────────────
  // Zoom state is a data-domain window, NOT a viewBox crop (Kaedon,
  // 2026-10-26: "when I zoom on a graph, I want the axises to zoom, not
  // the whole image to zoom"). Zooming re-renders the scatter with
  // narrowed x/y domains, so the axes and ticks rescale to finer steps
  // while the header, every font size and every dot radius stay at their
  // base size. _amZoomWin is null at the full graph; otherwise it is
  // {x0, x1, y0, y1} inside the full padded domain the builder stamps on
  // the svg (data-full-domain). Interactions are wired once on the plot
  // container so they survive the re-renders they trigger.
  let _amZoomWin = null, _amPanMovedAt = 0;
  // Single-axis zoom is a GESTURE, not a setting (Kaedon, 2026-11-04:
  // "pinching on the axis?"): a pinch that starts on the X axis band
  // zooms X only, on the Y axis band zooms Y only, in the plot zooms
  // both; the wheel does the same by where it hovers, and a one-finger
  // drag that starts on an axis pans that axis only. The +/- buttons
  // always zoom both. Which axis a gesture acts on is decided per
  // gesture by _amAxisAt, never stored as a mode.
  let _amLastScatter = null;   // last built scatter inputs, for zoom re-renders
  let _amZoomRaf = 0;
  function _amFullDomainOf(svg) {
    if (!svg) return null;
    const f = (svg.getAttribute('data-full-domain') || '').split(',').map(Number);
    return (f.length === 4 && f.every(isFinite)) ? { x0: f[0], y0: f[1], x1: f[2], y1: f[3] } : null;
  }
  function _amPlotRectOf(svg) {
    if (!svg) return null;
    const p = (svg.getAttribute('data-plot-rect') || '').split(',').map(Number);
    return (p.length === 4 && p.every(isFinite)) ? { x: p[0], y: p[1], w: p[2], h: p[3] } : null;
  }
  // Zoom factor of one axis ('x' or 'y') against the full domain.
  function _amZoomKAxis(axis) {
    if (!_amZoomWin || !_amLastScatter || !_amLastScatter.full) return 1;
    const f = _amLastScatter.full, w = _amZoomWin;
    return axis === 'y' ? (f.y1 - f.y0) / (w.y1 - w.y0)
                        : (f.x1 - f.x0) / (w.x1 - w.x0);
  }
  function _amClampWin(w, full) {
    const spanX = Math.min(w.x1 - w.x0, full.x1 - full.x0);
    const spanY = Math.min(w.y1 - w.y0, full.y1 - full.y0);
    const x0 = Math.min(Math.max(w.x0, full.x0), full.x1 - spanX);
    const y0 = Math.min(Math.max(w.y0, full.y0), full.y1 - spanY);
    return { x0: x0, x1: x0 + spanX, y0: y0, y1: y0 + spanY };
  }
  // Pure window math (node-tested): zoom the current window to nk around
  // the data anchor (ax, ay), K clamped to [1, 5], window clamped inside
  // the full domain. Returns null at K=1: null IS the full graph.
  // `axis` ('x' / 'y', default 'both') restricts the zoom to one axis:
  // nk is that axis's target K and the other axis keeps its current K,
  // so an X-only zoom out of a both-axes zoom still leaves the Y window
  // narrowed instead of snapping it back to full.
  // Core window math: zoom the current window to the per-axis targets
  // (kxT, kyT), each clamped to [1, 5], around the data anchor (ax, ay).
  function _amZoomWindowToK(cur, full, kxT, kyT, ax, ay) {
    const kx = Math.min(5, Math.max(1, kxT)), ky = Math.min(5, Math.max(1, kyT));
    if (kx <= 1.001 && ky <= 1.001) return null;
    const spanX = (full.x1 - full.x0) / kx, spanY = (full.y1 - full.y0) / ky;
    const fx = (ax - cur.x0) / (cur.x1 - cur.x0), fy = (ay - cur.y0) / (cur.y1 - cur.y0);
    return _amClampWin({ x0: ax - fx * spanX, x1: ax - fx * spanX + spanX,
                         y0: ay - fy * spanY, y1: ay - fy * spanY + spanY }, full);
  }
  function _amZoomWindowTo(cur, full, nk, ax, ay, axis) {
    const kx0 = (full.x1 - full.x0) / (cur.x1 - cur.x0);
    const ky0 = (full.y1 - full.y0) / (cur.y1 - cur.y0);
    return _amZoomWindowToK(cur, full,
      axis === 'y' ? kx0 : nk, axis === 'x' ? ky0 : nk, ax, ay);
  }
  // Factor form for gestures: multiply the CURRENT per-axis K by
  // `factor` on the gesture's axis only (or both), so a pinch on the
  // X axis composes with whatever window earlier gestures produced
  // instead of re-deriving a target from one axis's K.
  function _amZoomWindowByFactor(cur, full, factor, ax, ay, axis) {
    const kx0 = (full.x1 - full.x0) / (cur.x1 - cur.x0);
    const ky0 = (full.y1 - full.y0) / (cur.y1 - cur.y0);
    return _amZoomWindowToK(cur, full,
      axis === 'y' ? kx0 : kx0 * factor, axis === 'x' ? ky0 : ky0 * factor, ax, ay);
  }
  // Pure window math (node-tested): pan by a data-space delta, clamped so
  // the window never leaves the full domain.
  function _amPanWindow(cur, full, dxData, dyData) {
    return _amClampWin({ x0: cur.x0 + dxData, x1: cur.x1 + dxData,
                         y0: cur.y0 + dyData, y1: cur.y1 + dyData }, full);
  }
  function _amSyncZoomPct() {
    const pct = document.getElementById('amGraphZoomPct');
    if (pct) {
      // The pill reports what the window actually is: a single-axis
      // window names its axis ("X 210%"), an even both-axes window is a
      // plain percent, and a mixed window names both factors.
      const kx = _amZoomKAxis('x'), ky = _amZoomKAxis('y');
      let txt = Math.round(kx * 100) + '%';
      if (_amZoomWin && ky <= 1.001 && kx > 1.001) txt = 'X ' + txt;
      else if (_amZoomWin && kx <= 1.001 && ky > 1.001) txt = 'Y ' + Math.round(ky * 100) + '%';
      else if (_amZoomWin && Math.abs(kx - ky) > 0.01) txt = 'X ' + txt + ' · Y ' + Math.round(ky * 100) + '%';
      pct.textContent = txt;
    }
    const svg = document.querySelector('#amGraphPlot svg.am-graph-svg');
    if (svg) svg.classList.toggle('am-graph-zoomed', !!_amZoomWin);
  }
  // Which axis band a client point falls in: 'x' below the plot rect
  // (X ticks + axis title), 'y' left of it (Y ticks + axis title), else
  // null. Decides single-axis zoom/pan gestures per gesture.
  function _amAxisAt(svg, clientX, clientY) {
    const pr = _amPlotRectOf(svg);
    if (!pr) return null;
    const r = svg.getBoundingClientRect();
    const vb = (svg.getAttribute('data-base-vb') || '0 0 720 600').split(/\s+/).map(Number);
    const sx = (clientX - r.left) / Math.max(1, r.width) * (vb[2] || 720);
    const sy = (clientY - r.top) / Math.max(1, r.height) * (vb[3] || 600);
    if (sx < 0 || sy < 0 || sx > (vb[2] || 720) || sy > (vb[3] || 600)) return null;
    if (sy > pr.y + pr.h) return 'x';
    if (sx < pr.x) return 'y';
    return null;
  }
  function _amRerenderZoom() {
    const plot = document.getElementById('amGraphPlot');
    if (!plot || !_amLastScatter) return;
    const c = _amLastScatter;
    _amPinnedDot = null; _amHideHoverForce();
    plot.innerHTML = _amBuildScatter(c.pts, c.xk, c.yk, c.zk, c.logo, c.trend, 'none');
    _amSyncZoomPct();
  }
  function _amScheduleZoomRender() {
    if (_amZoomRaf) return;
    _amZoomRaf = requestAnimationFrame(function() { _amZoomRaf = 0; _amRerenderZoom(); });
  }
  // Data coordinates of a client point, via the live svg's stamped
  // geometry (full domain + plot rect) and the current window.
  function _amDataAt(svg, clientX, clientY) {
    const full = _amFullDomainOf(svg), pr = _amPlotRectOf(svg);
    if (!full || !pr) return null;
    const r = svg.getBoundingClientRect();
    const vb = (svg.getAttribute('data-base-vb') || '0 0 720 600').split(/\s+/).map(Number);
    const sx = (clientX - r.left) / Math.max(1, r.width) * (vb[2] || 720);
    const sy = (clientY - r.top) / Math.max(1, r.height) * (vb[3] || 600);
    const w = _amZoomWin || full;
    return { x: w.x0 + ((sx - pr.x) / pr.w) * (w.x1 - w.x0),
             y: w.y0 + (1 - (sy - pr.y) / pr.h) * (w.y1 - w.y0) };
  }
  // Zoom by a factor around a client point, on `axis` ('x' / 'y' /
  // null = both). The anchor data point stays under the cursor/finger.
  function _amZoomByAt(svg, factor, clientX, clientY, axis) {
    const full = _amFullDomainOf(svg);
    if (!full) return;
    const at = _amDataAt(svg, clientX, clientY);
    if (!at) return;
    _amZoomWin = _amZoomWindowByFactor(_amZoomWin || full, full, factor, at.x, at.y, axis || 'both');
    _amScheduleZoomRender();
  }
  window.amZoomGraph = function(factor) {
    const svg = document.querySelector('#amGraphPlot svg.am-graph-svg');
    if (!svg) return;
    const r = svg.getBoundingClientRect();
    _amZoomByAt(svg, factor, r.left + r.width / 2, r.top + r.height / 2, 'both');
  };
  window.amResetGraphZoom = function() {
    if (!_amZoomWin) { _amSyncZoomPct(); return; }
    _amZoomWin = null;
    _amRerenderZoom();
  };
  function _amWireGraphZoom(plot) {
    if (!plot || plot.dataset.zoomWired) return;
    plot.dataset.zoomWired = '1';
    function svgEl() { return plot.querySelector('svg.am-graph-svg'); }
    plot.addEventListener('wheel', function(e) {
      const svg = svgEl(); if (!svg) return;
      e.preventDefault();
      // Wheel over an axis band zooms that axis only; over the plot, both.
      _amZoomByAt(svg, e.deltaY < 0 ? 1.18 : 0.85, e.clientX, e.clientY,
                  _amAxisAt(svg, e.clientX, e.clientY) || 'both');
    }, { passive: false });
    const ptrs = new Map();
    let panStart = null, pinchD0 = 0, pinchWin0 = null, pinchAxis = 'both', pinchMetric = 'hypot';
    // Pinch size along the gesture's axis: fingers resting on the X axis
    // spread horizontally, on the Y axis vertically; a plot pinch uses
    // the full distance. Falls back to the full distance when the
    // projected start distance is too small to ratio against.
    function pinchDist(p) {
      const dx = Math.abs(p[0].x - p[1].x), dy = Math.abs(p[0].y - p[1].y);
      if (pinchMetric === 'x') return dx;
      if (pinchMetric === 'y') return dy;
      return Math.hypot(dx, dy);
    }
    plot.addEventListener('pointerdown', function(e) {
      const svg = svgEl(); if (!svg) return;
      ptrs.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (ptrs.size === 2) {
        const p = Array.from(ptrs.values());
        // Pinching ON an axis zooms that axis only: both fingers must
        // start in the same axis band, else it is a plot pinch (both).
        const a0 = _amAxisAt(svg, p[0].x, p[0].y), a1 = _amAxisAt(svg, p[1].x, p[1].y);
        pinchAxis = (a0 && a0 === a1) ? a0 : 'both';
        pinchMetric = pinchAxis;
        pinchD0 = pinchDist(p);
        if (pinchD0 < 4) { pinchMetric = 'hypot'; pinchD0 = pinchDist(p) || 1; }
        const full = _amFullDomainOf(svg);
        pinchWin0 = _amZoomWin ? { x0: _amZoomWin.x0, x1: _amZoomWin.x1, y0: _amZoomWin.y0, y1: _amZoomWin.y1 }
                               : (full ? { x0: full.x0, x1: full.x1, y0: full.y0, y1: full.y1 } : null);
        panStart = null;
        try { plot.setPointerCapture(e.pointerId); } catch (_) {}
      } else if (ptrs.size === 1 && _amZoomWin) {
        panStart = { x: e.clientX, y: e.clientY,
                     axis: _amAxisAt(svg, e.clientX, e.clientY),
                     win: { x0: _amZoomWin.x0, x1: _amZoomWin.x1, y0: _amZoomWin.y0, y1: _amZoomWin.y1 },
                     moved: false };
      }
    });
    plot.addEventListener('pointermove', function(e) {
      if (!ptrs.has(e.pointerId)) return;
      ptrs.set(e.pointerId, { x: e.clientX, y: e.clientY });
      const svg = svgEl(); if (!svg) return;
      const full = _amFullDomainOf(svg), pr = _amPlotRectOf(svg);
      if (!full || !pr) return;
      if (ptrs.size === 2 && pinchWin0) {
        const p = Array.from(ptrs.values());
        const d = pinchDist(p) || 1;
        const r = svg.getBoundingClientRect();
        const vb = (svg.getAttribute('data-base-vb') || '0 0 720 600').split(/\s+/).map(Number);
        const sx = ((p[0].x + p[1].x) / 2 - r.left) / Math.max(1, r.width) * (vb[2] || 720);
        const sy = ((p[0].y + p[1].y) / 2 - r.top) / Math.max(1, r.height) * (vb[3] || 600);
        const ax = pinchWin0.x0 + ((sx - pr.x) / pr.w) * (pinchWin0.x1 - pinchWin0.x0);
        const ay = pinchWin0.y0 + (1 - (sy - pr.y) / pr.h) * (pinchWin0.y1 - pinchWin0.y0);
        _amZoomWin = _amZoomWindowByFactor(pinchWin0, full, d / pinchD0, ax, ay, pinchAxis);
        _amScheduleZoomRender();
        return;
      }
      if (!panStart) return;
      const r = svg.getBoundingClientRect();
      const vb = (svg.getAttribute('data-base-vb') || '0 0 720 600').split(/\s+/).map(Number);
      const dxSvg = (e.clientX - panStart.x) / Math.max(1, r.width) * (vb[2] || 720);
      const dySvg = (e.clientY - panStart.y) / Math.max(1, r.height) * (vb[3] || 600);
      if (!panStart.moved && Math.abs(e.clientX - panStart.x) + Math.abs(e.clientY - panStart.y) > 6) {
        panStart.moved = true;
        svg.classList.add('am-graph-panning');
        _amPinnedDot = null; _amHideHoverForce();
        try { plot.setPointerCapture(e.pointerId); } catch (_) {}
      }
      if (panStart.moved) {
        _amPanMovedAt = Date.now();
        const spanX = panStart.win.x1 - panStart.win.x0, spanY = panStart.win.y1 - panStart.win.y0;
        // A drag that STARTED on an axis band pans that axis only; a
        // drag in the plot pans both, as before.
        let pdx = -(dxSvg / pr.w) * spanX, pdy = (dySvg / pr.h) * spanY;
        if (panStart.axis === 'x') pdy = 0; else if (panStart.axis === 'y') pdx = 0;
        _amZoomWin = _amPanWindow(panStart.win, full, pdx, pdy);
        _amScheduleZoomRender();
      }
    });
    function ptrUp(e) {
      ptrs.delete(e.pointerId);
      if (!ptrs.size) {
        panStart = null; pinchWin0 = null;
        const svg = svgEl(); if (svg) svg.classList.remove('am-graph-panning');
      }
    }
    plot.addEventListener('pointerup', ptrUp);
    plot.addEventListener('pointercancel', ptrUp);
    // A pan drag ends in a click on whatever dot sits under the pointer;
    // swallow that one click so panning never pins a player card.
    plot.addEventListener('click', function(e) {
      if (Date.now() - _amPanMovedAt < 250) { e.stopPropagation(); e.preventDefault(); }
    }, true);
  }
  // Position filter local to the graph modal (null = all). Initialized from
  // state.position each time the modal opens; can be changed without leaving the modal.
  let _amGraphPos = null;
  // Build <optgroup> options from cfg.metrics, filtered to the graph-local position.
  function _amGraphMetricOptions(selectedKey) {
    const pos = _amGraphPos;
    const cats = {};
    Object.keys(cfg.metrics).forEach(function(k) {
      const m = cfg.metrics[k];
      if (pos && m.positions && m.positions.indexOf(pos) === -1) return;
      const c = m.category || 'Other';
      (cats[c] = cats[c] || []).push([k, m.label]);
    });
    const order = ['Value', 'General', 'Passing', 'Rushing', 'Receiving'];
    const catKeys = Object.keys(cats).sort(function(a, b) {
      const ia = order.indexOf(a), ib = order.indexOf(b);
      return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib) || a.localeCompare(b);
    });
    let html = '';
    catKeys.forEach(function(c) {
      html += '<optgroup label="' + _amEsc(c) + '">';
      cats[c].sort(function(a, b) { return a[1].localeCompare(b[1]); }).forEach(function(pair) {
        html += '<option value="' + _amEsc(pair[0]) + '"'
          + (pair[0] === selectedKey ? ' selected' : '') + '>' + _amEsc(pair[1]) + '</option>';
      });
      html += '</optgroup>';
    });
    return html;
  }
  // Min vol state for the graph-modal X metric. Initialized to defaultVol(xk)
  // each time X changes; user can override via the #amGraphMinVolSel control.
  let _amGraphMinVol = '';
  let _amGraphLastXk = '';
  // Which axis value star labels show: 'x' or 'y'. Toggled via the label-axis
  // button in the graph controls.
  let _amGraphLabelAxis = 'x';
  // Whether quadrant dividers + labels are shown. Toggled via the quadrants
  // button in the graph controls.
  let _amGraphQuadrants = true;
  // Simple (consumer) vs Detailed (analyst) graph mode. Simple is the default:
  // bigger dots, no quadrant dividers, no R^2 chip. Sticky per
  // browser via localStorage; the segmented control presets the underlying
  // toggles so everything stays consistent.
  let _amGraphSimple = true;
  try { if (localStorage.getItem('amGraphMode') === 'detailed') _amGraphSimple = false; } catch (e) {}
  // Animation scope for the next render: which layer changed, so only that
  // layer replays its entrance ('quadrants', 'labels', 'mode', 'none', or null
  // for a full entrance on data/initial renders). Consumed by amRenderGraph.
  let _amAnimPending = null;
  // Apply the current mode to the controls (no re-render; callers render after).
  // The Labels count is NOT a mode preset: it is the user's own control and
  // this sync used to overwrite it with 8 (Simple) / 12 (Detailed) on every
  // modal open and every mode switch, so a 25/All pick silently snapped back
  // to the original 12. Mode owns quadrants + button states only.
  function _amSyncGraphModeCtrls() {
    _amGraphQuadrants = !_amGraphSimple;
    const q = document.getElementById('amGraphQuadrantsBtn');
    if (q) q.classList.toggle('am-active', _amGraphQuadrants);
    const ms = document.getElementById('amGraphModeSimple');
    if (ms) ms.classList.toggle('am-active', _amGraphSimple);
    const md = document.getElementById('amGraphModeDetailed');
    if (md) md.classList.toggle('am-active', !_amGraphSimple);
  }
  window.amSetGraphMode = function(mode) {
    _amGraphSimple = (mode !== 'detailed');
    try { localStorage.setItem('amGraphMode', _amGraphSimple ? 'simple' : 'detailed'); } catch (e) {}
    _amSyncGraphModeCtrls();
    _amAnimPending = 'mode';
    window.amRenderGraph();
  };
  // Populate/show the min-vol control for a given X metric key, or hide it.
  function _amUpdateGraphVolCtrl(xk) {
    const ctrl = document.getElementById('amGraphVolCtrl');
    const sel = document.getElementById('amGraphMinVolSel');
    const lbl = document.getElementById('amGraphVolLabel');
    if (!ctrl || !sel) return;
    const spec = cfg.metrics[xk] && cfg.metrics[xk].minVol;
    if (!spec || !spec.opts || !spec.opts.length) { ctrl.style.display = 'none'; return; }
    if (lbl) lbl.textContent = spec.label;
    sel.innerHTML = '<option value="">Any</option>'
      + spec.opts.map(function(v) {
          return '<option value="' + v + '"' + (String(v) === _amGraphMinVol ? ' selected' : '') + '>' + v + '+</option>';
        }).join('');
    sel.value = _amGraphMinVol;
    ctrl.style.display = '';
  }
  // Leaderboard params for one metric. Uses the graph-modal's own position filter
  // (_amGraphPos) if set, otherwise falls back to the page's position filter.
  // For the X metric _amGraphMinVol overrides the default min-vol so the user
  // can adjust it from the graph modal's own control.
  function _amGraphParams(metricKey, isX) {
    const p = new URLSearchParams({ metric: metricKey, platform: cfg.platform });
    if (cfg.leagueId) p.set('league_id', cfg.leagueId);
    if (state.season) p.set('season', String(state.season));
    if (state.combine && amIsMultiSeason()) p.set('combine', '1');
    // The graph's own position filter is single-select: seed it from the
    // page only when exactly one position is selected there.
    const _pageSel = _posList();
    const graphPos = _amGraphPos || (_pageSel.length === 1 ? _pageSel[0] : null);
    if (graphPos) p.set('position', graphPos);
    const vol = isX ? _amGraphMinVol : defaultVol(metricKey);
    if (vol) p.set('min_vol', vol); else p.delete('min_vol');
    _amApplyRangeParams(p);
    return p;
  }
  let _amGraphToken = 0;
  let _amPinnedDot = null;
  const _amHsPreload = {};
  // Client-side cache of per-metric leaderboard responses, keyed by request URL
  // (the params are deterministic for a given metric + filter set). Reopening a
  // graph or toggling back to a prior axis is then instant -- no refetch. Entries
  // are invalidated whenever the underlying season/week filters change.
  const _amLbCache = new Map();
  let _amLbCacheSig = '';
  function _amFetchLeaderboard(url) {
    const hit = _amLbCache.get(url);
    if (hit) return Promise.resolve(hit);
    return fetch(url).then(function(r) { return r.ok ? r.json() : null; })
      .then(function(d) {
        if (d) {
          _amLbCache.set(url, d);
          if (_amLbCache.size > 60) _amLbCache.delete(_amLbCache.keys().next().value);
        }
        return d;
      }).catch(function() { return null; });
  }
  // Drop cached leaderboards when the season/week/league context changes so we
  // never show stale data after the user switches the page-level filters.
  function _amSyncLbCache() {
    const sig = [state.season || '', state.combine ? '1' : '0', cfg.leagueId || '', cfg.platform || '',
                 (resolveWeekRange().ws || ''), (resolveWeekRange().we || ''),
                 (amRangeFetchParams().lastN || '')].join('|');
    if (sig !== _amLbCacheSig) { _amLbCache.clear(); _amLbCacheSig = sig; }
  }
  // Sync the graph-modal's position button active states to _amGraphPos.
  function _amSyncGraphPosBtns() {
    const bar = document.getElementById('amGraphPosBar');
    if (!bar) return;
    bar.querySelectorAll('[data-gpos]').forEach(function(btn) {
      const v = btn.getAttribute('data-gpos');
      btn.classList.toggle('active', v === (_amGraphPos || ''));
    });
  }
  // Preset graph axes from the compare selection: the metrics the user
  // added as extra columns become the graph's X / Y / bubble, in order.
  // Returns null when nothing usable is selected (the caller keeps its
  // defaults). `applic` is the graphable key list for the graph-local
  // position; extras outside it are skipped first, so the mapping degrades
  // to the longest usable prefix of the selection.
  function _amGraphPresetFromSelection(applic) {
    const extras = (state.extraMetrics || []).filter(function(k) {
      return applic.indexOf(k) >= 0;
    });
    if (!extras.length) return null;
    if (extras.length >= 3) return { x: extras[0], y: extras[1], z: extras[2] };
    if (extras.length === 2) return { x: extras[0], y: extras[1], z: '' };
    return { x: state.metric, y: extras[0], z: '' };
  }
  window.amOpenGraph = function() {
    const modal = document.getElementById('amGraphModal');
    const xSel = document.getElementById('amGraphX');
    const ySel = document.getElementById('amGraphY');
    const zSel = document.getElementById('amGraphZ');
    const note = document.getElementById('amGraphCtxNote');
    if (!modal || !xSel || !ySel || !zSel) return;
    // Initialize the graph-local position filter from the page's current position.
    _amGraphPos = _posList().length === 1 ? _posList()[0] : null;
    _amSyncGraphPosBtns();
    const applic = Object.keys(cfg.metrics).filter(function(k) {
      const m = cfg.metrics[k];
      return !_amGraphPos || !m.positions || m.positions.indexOf(_amGraphPos) >= 0;
    });
    // X = current primary metric; Y = next metric in same category.
    // If primary is the last in its category, use the one above it instead
    // (so Y is always adjacent and never from a different category).
    let curX = (applic.indexOf(state.metric) >= 0) ? state.metric : (applic[0] || '');
    let curY = '', curZ = '';
    if (curX) {
      const xCat = cfg.metrics[curX] && cfg.metrics[curX].category;
      // Sort within category by label (same order as the dropdown) for a stable "next".
      const catMetrics = applic
        .filter(function(k) { return cfg.metrics[k].category === xCat; })
        .sort(function(a, b) { return cfg.metrics[a].label.localeCompare(cfg.metrics[b].label); });
      const idx = catMetrics.indexOf(curX);
      if (catMetrics.length > 1) {
        curY = idx < catMetrics.length - 1 ? catMetrics[idx + 1] : catMetrics[idx - 1];
      } else {
        curY = applic.find(function(k) { return k !== curX; }) || '';
      }
    }
    // A compare selection wins over the defaults above: two or more added
    // metrics become X / Y ( / bubble); a single one becomes Y against the
    // primary metric on X. Values are only taken when the metric is
    // graphable under the graph-local position filter.
    const preset = _amGraphPresetFromSelection(applic);
    if (preset) {
      if (preset.x && applic.indexOf(preset.x) >= 0) curX = preset.x;
      if (preset.y && applic.indexOf(preset.y) >= 0) curY = preset.y;
      curZ = (preset.z && applic.indexOf(preset.z) >= 0) ? preset.z : '';
    }
    xSel.innerHTML = _amGraphMetricOptions(curX);
    ySel.innerHTML = _amGraphMetricOptions(curY);
    zSel.innerHTML = '<option value="">None</option>' + _amGraphMetricOptions('');
    xSel.value = curX; ySel.value = curY; zSel.value = curZ;
    // Reset the label-axis toggle to X and sync its button.
    _amGraphLabelAxis = 'x';
    const _lblBtn = document.getElementById('amGraphLabelAxisBtn');
    if (_lblBtn) _lblBtn.textContent = 'X vals';
    // Init the search pickers (first open) and sync their labels.
    amInitGraphPickers();
    [xSel, ySel, zSel].forEach(function(s) {
      s.dispatchEvent(new Event('change'));
    });
    // Initialise the min-vol control for the chosen X metric.
    _amGraphLastXk = curX;
    _amGraphMinVol = defaultVol(curX);
    _amUpdateGraphVolCtrl(curX);
    // Default graph theme to the site theme each open; preload both logos.
    _amGraphTheme = (document.documentElement.getAttribute('data-theme') === 'dark') ? 'dark' : 'light';
    _amSyncGraphThemeBtn();
    // Apply the sticky Simple/Detailed mode to the controls before first render.
    _amSyncGraphModeCtrls();
    // A fresh open starts at the full graph, not wherever a previous
    // session's zoom/pan happened to leave the view.
    _amZoomWin = null;
    _amLoadLogo('light'); _amLoadLogo('dark');
    if (note) {
      const bits = [];
      bits.push(state.season || (cfg.seasons && cfg.seasons[0]) || '');
      bits.push(_amGraphPos ? _amGraphPos : 'All positions');
      const _rl = _amRangeNoteLabel();
      if (_rl) bits.push(_rl);
      note.textContent = bits.filter(Boolean).join(' · ');
    }
    modal.style.display = 'flex';
    // On mobile, start with controls collapsed so the chart is immediately visible.
    const isMobileView = window.matchMedia('(max-width:600px)').matches;
    const ctrl = modal.querySelector('.am-graph-controls');
    const pos = document.getElementById('amGraphPosBar');
    const chev = document.getElementById('amGraphCtrlChev');
    if (isMobileView && ctrl) {
      ctrl.classList.add('am-ctrl-hidden');
      if (pos) pos.classList.add('am-ctrl-hidden');
      if (chev) chev.textContent = '▼';
    } else {
      if (ctrl) ctrl.classList.remove('am-ctrl-hidden');
      if (pos) pos.classList.remove('am-ctrl-hidden');
      if (chev) chev.textContent = '▲';
    }
    window.amRenderGraph();
  };
  window.amToggleGraphControls = function() {
    const modal = document.getElementById('amGraphModal');
    if (!modal) return;
    const ctrl = modal.querySelector('.am-graph-controls');
    const pos = document.getElementById('amGraphPosBar');
    const chev = document.getElementById('amGraphCtrlChev');
    if (!ctrl) return;
    const nowHidden = ctrl.classList.toggle('am-ctrl-hidden');
    if (pos) pos.classList.toggle('am-ctrl-hidden', nowHidden);
    if (chev) chev.textContent = nowHidden ? '▼' : '▲';
    if (!nowHidden) {
      // Reopening Settings starts at the top of the sheet, so the first
      // controls are in view instead of wherever the graph was scrolled to.
      const body = modal.querySelector('.am-graph-body');
      if (body) body.scrollTop = 0;
    }
  };
  // Graph loading state. First load (no chart on screen yet) replaces
  // the plot with the .am-graph-loading panel; a re-render keeps the
  // current chart visible under the veil chip. Either way the zoom pill
  // hides while busy, since there is no stable chart to zoom yet.
  function _amGraphBusy(busy) {
    const wrap = document.querySelector('.am-graph-plot-wrap');
    const veil = document.getElementById('amGraphVeil');
    const plot = document.getElementById('amGraphPlot');
    if (!busy) {
      if (veil) veil.style.display = 'none';
      if (wrap) wrap.classList.remove('am-graph-busy');
      return;
    }
    if (wrap) wrap.classList.add('am-graph-busy');
    if (plot && plot.querySelector('svg.am-graph-svg')) {
      if (veil) veil.style.display = 'flex';
    } else if (plot) {
      if (veil) veil.style.display = 'none';
      plot.innerHTML = '<div class="am-graph-loading" role="status" aria-label="Loading graph">'
        + '<span class="am-graph-spinner" aria-hidden="true"></span>'
        + '<div class="am-graph-load-title">Loading graph</div>'
        + '<div class="am-graph-load-sub">Pulling the latest numbers for these metrics.</div></div>';
    }
  }
  window.amRenderGraph = function() {
    const plot = document.getElementById('amGraphPlot');
    const xSel = document.getElementById('amGraphX');
    const ySel = document.getElementById('amGraphY');
    const zSel = document.getElementById('amGraphZ');
    const nSel = document.getElementById('amGraphTopN');
    if (!plot || !xSel || !ySel) return;
    const xk = xSel.value, yk = ySel.value, zk = zSel ? zSel.value : '';
    const topN = nSel ? (parseInt(nSel.value, 10) || 25) : 25;
    if (!xk || !yk) { _amGraphBusy(false); plot.innerHTML = '<div class="am-graph-empty">Pick an X and Y metric.</div>'; return; }
    // When X changes reset min-vol to the new metric's default and refresh the control.
    if (xk !== _amGraphLastXk) {
      _amGraphLastXk = xk;
      _amGraphMinVol = defaultVol(xk);
      _amUpdateGraphVolCtrl(xk);
    }
    _amSyncLbCache();
    const token = ++_amGraphToken;
    const uniq = [xk, yk]; if (zk && uniq.indexOf(zk) === -1) uniq.push(zk);
    const urls = uniq.map(function(k) { return '/api/advanced-metrics/leaderboard?' + _amGraphParams(k, k === xk); });
    // If every needed series is already cached, render synchronously (no spinner
    // flash) so reopening / toggling axes is effectively instant.
    const allCached = urls.every(function(u) { return _amLbCache.has(u); });
    if (!allCached) {
      _amGraphBusy(true);
    }
    Promise.all(urls.map(_amFetchLeaderboard)).then(function(results) {
      if (token !== _amGraphToken) return;
      const byKey = {};
      uniq.forEach(function(k, i) { byKey[k] = (results[i] && results[i].players) || []; });
      const xRows = byKey[xk];
      const yMap = new Map(byKey[yk].map(function(r) { return [amRowKey(r), Number(r.value)]; }));
      const zMap = zk ? new Map((byKey[zk] || []).map(function(r) { return [amRowKey(r), Number(r.value)]; })) : null;
      let ptsAll = [];
      xRows.forEach(function(rx) {
        const pid = amRowKey(rx);
        if (!yMap.has(pid)) return;
        const xv = Number(rx.value), yv = yMap.get(pid);
        if (!isFinite(xv) || !isFinite(yv)) return;
        const nm = (amIsEachYear() && rx.season != null)
          ? ((rx.name || '') + ' · ' + rx.season)
          : (rx.name || '');
        ptsAll.push({ pid: pid, name: nm, position: rx.position, headshot: rx.headshot || '',
                      x: xv, y: yv, z: (zMap && zMap.has(pid)) ? zMap.get(pid) : null });
      });
      const xLower = cfg.metrics[xk] && cfg.metrics[xk].lowerBetter;
      ptsAll.sort(function(a, b) { return xLower ? a.x - b.x : b.x - a.x; });
      // Least-squares trend fit over the FULL eligible population, so the line
      // is stable regardless of the TopN display setting.
      let trend = null;
      if (ptsAll.length >= 3) {
        const n = ptsAll.length;
        let sx = 0, sy = 0, sxx = 0, sxy = 0, syy = 0;
        ptsAll.forEach(function(p) { sx += p.x; sy += p.y; sxx += p.x * p.x; sxy += p.x * p.y; syy += p.y * p.y; });
        const den = n * sxx - sx * sx;
        if (Math.abs(den) > 1e-9) {
          const m = (n * sxy - sx * sy) / den;
          const b = (sy - m * sx) / n;
          const denR = (n * sxx - sx * sx) * (n * syy - sy * sy);
          const r = denR > 0 ? (n * sxy - sx * sy) / Math.sqrt(denR) : 0;
          trend = { m: m, b: b, r2: r * r };
        }
      }
      const pts = ptsAll.slice(0, topN);
      if (!pts.length) {
        _amGraphBusy(false);
        window.brEmptyState(plot, { icon: 'search', title: 'Nothing to plot', message: 'No players have data for both metrics with the current filters.' });
        return;
      }
      // Preload headshots so they're browser-cached by first hover.
      pts.forEach(function(p) {
        if (p.headshot && !_amHsPreload[p.headshot]) {
          const _pi = new Image(); _pi.src = p.headshot;
          _amHsPreload[p.headshot] = _pi;
        }
      });
      _amPinnedDot = null; _amHideHoverForce();
      _amLoadLogo(_amGraphTheme).then(function(logo) {
        if (token !== _amGraphToken) return;
        const _scope = _amAnimPending || 'all';
        _amAnimPending = null;
        plot.innerHTML = _amBuildScatter(pts, xk, yk, zk, logo, trend, _scope);
        _amGraphBusy(false);
        _amLastScatter = { pts: pts, xk: xk, yk: yk, zk: zk, logo: logo, trend: trend,
                           full: _amFullDomainOf(plot.querySelector('svg.am-graph-svg')) };
        _amWireGraphZoom(plot);
        _amSyncZoomPct();
        const tipEl = document.getElementById('amGraphTip');
        if (tipEl) tipEl.innerHTML = '<span style="opacity:.6">Hover or tap a point for player details</span>';
        // Signal the social-preview renderer that the graph is fully drawn.
        if (_initParams.get('og') === '1') {
          document.documentElement.setAttribute('data-og-ready', '1');
        }
      });
    }).catch(function() {
      if (token === _amGraphToken) { _amGraphBusy(false); window.brErrorState(plot, 'Could not load graph data.', window.amRenderGraph); }
    });
  };
  // Builds a fully self-contained SVG (explicit theme colors, embedded logo
  // watermark, in-SVG title/legend) so it renders identically on screen and when
  // rasterized to a shareable PNG. `logo` is a data: URI (may be empty).
  // `trend` is a least-squares fit {m, b, r2} over the full population, so the
  // line reflects the whole position group, not just the visible TopN.
  function _amBuildScatter(pts, xk, yk, zk, logo, trend, animScope) {
    const TH = _amGraphPalette();
    const FONT = "'Archivo',system-ui,-apple-system,'Segoe UI',Roboto,Helvetica,Arial,sans-serif";
    // Responsive layout: a portrait viewBox with larger relative fonts on phones
    // (smaller viewBox width => each unit scales up on screen, so text stays legible).
    const isNarrow = (window.innerWidth || 800) <= 600;
    const L = isNarrow
      ? { W: 392, H: 540, padL: 46, padR: 16, padT: 92, padB: 96, fTitle: 16, fSub: 10.5, fTick: 11, fAxis: 10, fLeg: 10.5, ntX: 4, ntY: 5, dotMin: 5.5, dotMax: 13, fStar: 11.5, fLbl: 10 }
      : { W: 720, H: 600, padL: 60, padR: 24, padT: 100, padB: 96, fTitle: 19, fSub: 11.5, fTick: 10.5, fAxis: 10.5, fLeg: 10.5, ntX: 5, ntY: 6, dotMin: 4, dotMax: 15, fStar: 11, fLbl: 9 };
    const W = L.W, H = L.H, padL = L.padL, padR = L.padR, padB = L.padB;
    let padT = L.padT;   // grows below if the headline takeaway needs room
    const xs = pts.map(function(p) { return p.x; });
    const ys = pts.map(function(p) { return p.y; });
    // Round tick domains: snap the axis to a nice step so ticks read "9, 12, 15"
    // instead of the raw data min/max.
    function niceStep(span, target) {
      const raw = span / Math.max(1, target);
      const mag = Math.pow(10, Math.floor(Math.log(raw) / Math.LN10));
      const cands = [1, 2, 2.5, 5, 10];
      for (let i = 0; i < cands.length; i++) { if (mag * cands[i] >= raw - 1e-9) return mag * cands[i]; }
      return mag * 10;
    }
    function niceDomain(vmin, vmax, target) {
      if (vmin === vmax) { vmin -= 1; vmax += 1; }
      const step = niceStep(vmax - vmin, target);
      const lo = Math.floor(vmin / step) * step;
      const hi = Math.ceil(vmax / step) * step;
      return { lo: lo, hi: hi, step: step };
    }
    const dx = niceDomain(Math.min.apply(null, xs), Math.max.apply(null, xs), L.ntX);
    const dy = niceDomain(Math.min.apply(null, ys), Math.max.apply(null, ys), L.ntY);
    // Zoom the view out beyond the nice tick domain so the data cloud never
    // hugs the frame -- breathing room around the cluster (and its stacked
    // labels) is the readability win. Pad the *positioning* domain by a
    // fraction of the data span; ticks stay on the same nice values, they just
    // sit inside a roomier frame. min()/max() guarantee we only ever zoom out
    // relative to the old snapped domain, never in.
    const _gpad = 0.35;
    const _xlo = Math.min.apply(null, xs), _xhi = Math.max.apply(null, xs);
    const _ylo = Math.min.apply(null, ys), _yhi = Math.max.apply(null, ys);
    const _xp = ((_xhi - _xlo) || dx.step) * _gpad;
    const _yp = ((_yhi - _ylo) || dy.step) * _gpad;
    let xmin = Math.min(dx.lo, _xlo - _xp), xmax = Math.max(dx.hi, _xhi + _xp);
    let ymin = Math.min(dy.lo, _ylo - _yp), ymax = Math.max(dy.hi, _yhi + _yp);
    const _fullDom = { x0: xmin, y0: ymin, x1: xmax, y1: ymax };
    let stepX = dx.step, stepY = dy.step;
    // Axis zoom: narrow the *positioning* domain to the zoom window, so the
    // axes, gridlines and ticks rescale while every font size and dot radius
    // below stays at its base value. Ticks recompute on the window's span,
    // which is what makes them land on finer steps (0.5s instead of 1s).
    if (_amZoomWin) {
      const zx0 = Math.max(xmin, Math.min(_amZoomWin.x0, _amZoomWin.x1));
      const zx1 = Math.min(xmax, Math.max(_amZoomWin.x0, _amZoomWin.x1));
      const zy0 = Math.max(ymin, Math.min(_amZoomWin.y0, _amZoomWin.y1));
      const zy1 = Math.min(ymax, Math.max(_amZoomWin.y0, _amZoomWin.y1));
      if (zx1 - zx0 > 1e-9 && zy1 - zy0 > 1e-9
          && (zx0 > xmin || zx1 < xmax || zy0 > ymin || zy1 < ymax)) {
        xmin = zx0; xmax = zx1; ymin = zy0; ymax = zy1;
        stepX = niceStep(xmax - xmin, L.ntX);
        stepY = niceStep(ymax - ymin, L.ntY);
      }
    }
    const px = function(v) { return padL + ((v - xmin) / (xmax - xmin)) * (W - padL - padR); };
    const py = function(v) { return H - padB - ((v - ymin) / (ymax - ymin)) * (H - padT - padB); };
    let rOf = function() { return isNarrow ? 6 : 5; };
    let zmin = null, zmax = null;
    if (zk) {
      const zs = pts.map(function(p) { return p.z; }).filter(function(v) { return v != null && isFinite(v); });
      if (zs.length) {
        zmin = Math.min.apply(null, zs); zmax = Math.max.apply(null, zs);
        const span = (zmax - zmin) || 1;
        rOf = function(p) { return (p.z == null || !isFinite(p.z)) ? (L.dotMin * 0.7) : (L.dotMin + ((p.z - zmin) / span) * (L.dotMax - L.dotMin)); };
      }
    }
    const fmtX = function(v) { return fmtVal(v, xk); };
    const fmtY = function(v) { return fmtVal(v, yk); };
    const fmtTick = function(v, step) { return (step % 1 === 0) ? String(Math.round(v)) : v.toFixed(step * 10 % 1 === 0 ? 1 : 2); };
    const txt = function(x, y, str, size, fill, weight, anchor, transform, ls) {
      return '<text x="' + x + '" y="' + y + '"'
        + (anchor ? ' text-anchor="' + anchor + '"' : '')
        + (transform ? ' transform="' + transform + '"' : '')
        + (ls ? ' letter-spacing="' + ls + '"' : '')
        + ' font-size="' + size + '" font-weight="' + (weight || 400)
        + '" fill="' + fill + '">' + str + '</text>';
    };
    const accent = posColor((pts[0] && pts[0].position) || 'WR');
    const chipBg = TH.dark ? '#1b2740' : '#f2f5f9';
    const chipBorder = TH.dark ? 'rgba(148,163,184,.32)' : '#dbe2ea';
    // Animation scope for this render: 'all' (default) replays every layer's
    // entrance; a toggle passes its layer ('quadrants', 'labels', 'mode') or
    // 'none' so only what changed animates. Surfaced as am-anim-<scope> on the
    // svg; CSS suppresses the other layers.
    const _asc = animScope || 'all';
    const _animCls = _asc === 'all' ? '' : ' am-anim-' + _asc;
    // Plain-speak descriptors for high/low values, keyed by metric, shared by
    // the quadrant labels and the headline takeaway. Falls back to
    // High/Low {label} when a metric has no entry.
    const _qd = {
      'adjusted_completion_rate': ['Accurate', 'Inaccurate'],
      'air_yards_per_game': ['Downfield volume', 'No downfield'],
      'air_yards_share': ['Commands air yards', 'Few air yards'],
      'avg_depth_of_target': ['Deep threat', 'Short-area'],
      'avoided_tackles': ['Broken tackles', 'Goes down easy'],
      'blitz_rate_faced': ['Blitzed often', 'Rarely blitzed'],
      'boom_rate': ['Boom weeks', 'No ceiling'],
      'breakaway_percentage': ['Home-run hitter', 'Grinder'],
      'breakout_trend_score': ['Breakout trending', 'Fading'],
      'bust_rate': ['Bust risk', 'Safe floor'],
      'carries_per_game': ['Carry volume', 'No carries'],
      'catch_rate': ['Sure hands', 'Inconsistent hands'],
      'catchable_pass_pct': ['Catchable balls', 'Uncatchable'],
      'completion_pct': ['Completes passes', 'Misses throws'],
      'contested_catch_rate': ['Wins contested', 'Loses 50/50s'],
      'contested_target_rate': ['Contested looks', 'Open looks'],
      'cpoe': ['Above expected', 'Below expected'],
      'deep_target_rate': ['Deep looks', 'No deep looks'],
      'designed_tgt_pct': ['Schemed the ball', 'Not schemed'],
      'drop_rate': ['Drop issues', 'Reliable hands'],
      'end_zone_target_rate': ['End zone looks', 'No end zone looks'],
      'epa_per_play': ['Efficient passer', 'Inefficient'],
      'epa_vs_blitz': ['Beats the blitz', 'Folds vs blitz'],
      'epa_vs_stacked_box': ['Beats stacked boxes', 'Stuffed vs stacked'],
      'expected_half_ppr_per_game': ['High expected scoring', 'Low expected scoring'],
      'expected_ppr_per_game': ['High expected scoring', 'Low expected scoring'],
      'expected_standard_per_game': ['High expected scoring', 'Low expected scoring'],
      'expected_tds': ['TDs coming', 'No TDs expected'],
      'explosive_pass_rate': ['Explosive passes', 'Dink and dunk'],
      'explosive_run_rate': ['Explosive runs', 'No explosives'],
      'explosive_runs_10_plus': ['Explosive runs', 'No explosives'],
      'first_downs_per_game': ['Chain mover', 'No first downs'],
      'first_down_rate': ['Moves the chains', 'Stalls out'],
      'first_read_pct': ['First read or designed', 'Later reads'],
      'first_read_share': ['First-look throws', 'Rest of team'],
      'first_read_tgt_pct': ['First read', 'Later reads'],
      'fp_cv': ['Volatile', 'Consistent'],
      'fpts_per_carry': ['Scores per carry', 'Empty carries'],
      'fpts_per_target': ['Scores per target', 'Empty targets'],
      'goal_line_opp_share': ['Goal-line role', 'No goal-line work'],
      'half_ppr_over_expected_per_game': ['Outscoring expectation', 'Underperforming'],
      'int_rate': ['INT problem', 'Protects the ball'],
      'intended_air_yards_per_game': ['Intended deep volume', 'No deep intent'],
      'intended_air_yards_share': ['Intended air share', 'No air share'],
      'nfl_passer_rating': ['Elite rating', 'Poor rating'],
      'ngs_aggressiveness': ['Aggressive', 'Checkdown Charlie'],
      'ngs_avg_air_yards_to_sticks': ['Past the sticks', 'Short of sticks'],
      'ngs_avg_completed_air_yards': ['Deep completions', 'Short completions'],
      'ngs_avg_cushion': ['Given cushion', 'Pressed tight'],
      'ngs_avg_separation': ['Gets open', 'No separation'],
      'ngs_avg_time_to_throw': ['Holds the ball', 'Quick release'],
      'ngs_avg_yac_above_expectation': ['YAC over expected', 'YAC below expected'],
      'ngs_avg_sep_score': ['Gets open', 'Blanketed'],
      'ngs_percent_attempts_gte_eight_defenders': ['Faces stacked boxes', 'Light boxes'],
      'ngs_rush_yards_over_expected': ['Creates yards', 'Leaves yards'],
      'ngs_rush_yards_over_expected_per_att': ['Creates yards', 'Leaves yards'],
      'opportunity_share': ['Workhorse', 'Limited role'],
      'opportunity_trend': ['Role growing', 'Role shrinking'],
      'out_of_pocket_rate': ['Out of pocket', 'In pocket'],
      'pass_tds_per_game': ['TD passer', 'No pass TDs'],
      'pass_yards_per_game': ['Pass yards', 'No pass yards'],
      'passing_epa': ['Adds value', 'Hurts offense'],
      'play_action_epa': ['PA efficient', 'PA hurts'],
      'play_action_rate': ['Heavy play-action', 'No play-action'],
      'ppr_over_expected_per_game': ['Outscoring expectation', 'Underperforming'],
      'ppr_pts': ['Scoring', 'Not scoring'],
      'ppr_pts_per_game': ['High scorer', 'Low scorer'],
      'pressure_rate_faced': ['Under siege', 'Clean pocket'],
      'qb_hit_rate': ['Gets hit', 'Stays clean'],
      'qb_rating_when_targeted': ['QB cooks', 'QB struggles'],
      'racr': ['Cashing air yards', 'Empty air yards'],
      'rec_broken_tackles_per_reception': ['Breaks tackles', 'Goes down easy'],
      'rec_first_down_rate': ['Moves the chains', 'No first downs'],
      'rec_tds_per_game': ['Scores', 'No TDs'],
      'rec_yards_per_game': ['Receiving yards', 'No receiving yards'],
      'receiving_epa': ['Adds value', 'Hurts offense'],
      'receiving_epa_per_target': ['EPA per target', 'Negative EPA'],
      'receiving_success_rate': ['Successful catches', 'Empty catches'],
      'receptions_per_game': ['Catch volume', 'Few catches'],
      'rush_first_down_rate': ['Moves chains', 'No first downs'],
      'rush_td_rate': ['TD runner', 'No rush TDs'],
      'rush_tds_per_game': ['Ground scores', 'No ground TDs'],
      'rush_yards_per_game': ['Rush yards', 'No rush yards'],
      'rushing_epa': ['Adds value', 'Hurts offense'],
      'rushing_epa_per_att': ['EPA per carry', 'Negative EPA'],
      'rushing_success_rate': ['Successful runs', 'Failed runs'],
      'rz_opp_share': ['Goal-line role', 'No goal-line role'],
      'rz_opps_per_game': ['Red zone role', 'No RZ role'],
      'rz_target_share': ['Red zone weapon', 'Not a RZ factor'],
      'rz_touches': ['Red zone touches', 'No RZ touches'],
      'sack_rate': ['Sack-prone', 'Avoids sacks'],
      'schedule_ease': ['Soft schedule', 'Brutal schedule'],
      'scramble_rate': ['Scrambler', 'Statue'],
      'screen_target_rate': ['Screen game', 'No screens'],
      'snap_share': ['Every-down player', 'Rotational'],
      'standard_over_expected_per_game': ['Outscoring expectation', 'Underperforming'],
      'stuffed_rate': ['Gets stuffed', 'Never stuffed'],
      'success_rate': ['Stays on schedule', 'Behind the chains'],
      'target_share': ['Target hog', 'Few targets'],
      'targets_per_game': ['Target volume', 'No targets'],
      'targets_per_snap': ['Targeted often', 'Ignored'],
      'td_over_expected': ['Finishing drives', 'Leaving TDs'],
      'td_rate': ['TD thrower', 'No TDs'],
      'td_rate_per_opp': ['Scores on touches', 'Empty touches'],
      'td_share': ['Team TD hog', 'No TD share'],
      'third_down_conv_rate': ['Money on 3rd', '3rd-down liability'],
      'total_pass_yards': ['Pass yards', 'No pass yards'],
      'total_rec_yards': ['Receiving yards', 'No receiving yards'],
      'total_rush_yards': ['Rush yards', 'No rush yards'],
      'total_tds_per_game': ['Finding paint', 'No TDs'],
      'total_yards': ['Yardage machine', 'No yards'],
      'touches_per_game': ['Heavy usage', 'Light usage'],
      'touches_per_snap': ['Touch magnet', 'Decoy'],
      'turnover_worthy_rate': ['Reckless', 'Safe with ball'],
      'uncatchable_tgt_rate': ['Uncatchable targets', 'Catchable targets'],
      'unrealized_air_yards': ['Wasted air yards', 'No wasted yards'],
      'unrealized_air_yards_per_game': ['Wasted deep looks', 'Efficient deep looks'],
      'vorp': ['Above replacement', 'Below replacement'],
      'war': ['Wins added', 'Wins lost'],
      'wopr': ['Weighted opportunity', 'No opportunity'],
      'xfp_trend': ['Usage rising', 'Usage falling'],
      'xtd_per_game': ['TD chances', 'No TD chances'],
      'yac_per_carry': ['YAC machine', 'Goes down on contact'],
      'yards_after_contact': ['After-contact yards', 'No after-contact yards'],
      'yards_before_contact': ['Before-contact yards', 'Met at the line'],
      'yards_after_catch': ['YAC monster', 'Goes down easy'],
      'yards_after_catch_per_reception': ['YAC per catch', 'No YAC'],
      'yards_per_attempt': ['Pushes downfield', 'Dinks and dunks'],
      'yards_per_carry': ['Efficient runner', 'Stuffed often'],
      'yards_per_reception': ['Big-play threat', 'Possession type'],
      'yards_per_target': ['Efficient target', 'Inefficient target'],
      'yards_per_touch': ['Per-touch weapon', 'Needs volume'],
      'pts_per_snap': ['Scores per snap', 'Quiet snaps'],
      'yards_per_snap': ['Yards per snap', 'No yardage'],
      'ybc_per_carry': ['Hits holes fast', 'Met at the line'],
    };
    const _qdHi = function(k) { return (_qd[k] && _qd[k][0]) || ('High ' + cfg.metrics[k].label); };
    const _qdLo = function(k) { return (_qd[k] && _qd[k][1]) || ('Low ' + cfg.metrics[k].label); };
    // Headline takeaway: name the top-right standout in plain words so a casual
    // reader gets the point without decoding the scatter. Skipped when the field
    // is small or nobody owns the top-right quadrant. Wrapped to max 2 lines;
    // padT grows so the plot never collides with it.
    const _hlFs = isNarrow ? 11.5 : 12.5, _hlLH = _hlFs + 6;
    let _hlLines = [];
    (function() {
      if (pts.length < 4) return;
      const n = pts.length;
      let mx = 0, my = 0;
      pts.forEach(function(p) { mx += p.x; my += p.y; });
      mx /= n; my /= n;
      let vx = 0, vy = 0;
      pts.forEach(function(p) { vx += (p.x - mx) * (p.x - mx); vy += (p.y - my) * (p.y - my); });
      const sx = Math.sqrt(vx / n) || 1, sy = Math.sqrt(vy / n) || 1;
      const qx = pts.map(function(p) { return p.x; }).sort(function(a, b) { return a - b; });
      const qy = pts.map(function(p) { return p.y; }).sort(function(a, b) { return a - b; });
      const xmed = qx[Math.floor(n / 2)], ymed = qy[Math.floor(n / 2)];
      let best = null, bestScore = -Infinity;
      pts.forEach(function(p) {
        if (p.x <= xmed || p.y <= ymed) return;
        const sc = (p.x - mx) / sx + (p.y - my) / sy;
        if (sc > bestScore) { bestScore = sc; best = p; }
      });
      if (!best) return;
      const nm = String(best.name || '').split(' · ')[0];
      if (!nm) return;
      const full = nm + ': ' + _qdHi(yk) + ' (' + fmtY(best.y) + ') and ' + _qdHi(xk) + ' (' + fmtX(best.x) + ')';
      const maxW = W - padL - padR, cw = _hlFs * 0.52;
      const words = full.split(' ');
      let cur = '';
      words.forEach(function(w) {
        const t = cur ? cur + ' ' + w : w;
        if (t.length * cw > maxW && cur) { _hlLines.push(cur); cur = w; }
        else cur = t;
      });
      if (cur) _hlLines.push(cur);
      if (_hlLines.length > 2) { _hlLines = _hlLines.slice(0, 2); _hlLines[1] += '…'; }
    })();
    padT += _hlLines.length ? _hlLines.length * _hlLH + 6 : 0;
    let s = '<svg class="am-graph-svg' + _animCls + '" xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"'
      + ' viewBox="0 0 ' + W + ' ' + H + '" data-base-vb="0 0 ' + W + ' ' + H + '"'
      + ' data-full-domain="' + _fullDom.x0 + ',' + _fullDom.y0 + ',' + _fullDom.x1 + ',' + _fullDom.y1 + '"'
      + ' data-plot-rect="' + padL + ',' + padT + ',' + (W - padL - padR) + ',' + (H - padB - padT) + '"'
      + ' preserveAspectRatio="xMidYMid meet" style="font-family:' + FONT + ';">';
    // Plot-area clip: with an axis-zoom window active, points, quadrant
    // dividers and the trend line can land outside the frame; they clip at
    // the plot edge instead of painting over the header and footer.
    s += '<defs><clipPath id="amPlotClip"><rect x="' + padL + '" y="' + padT + '" width="' + (W - padL - padR) + '" height="' + (H - padB - padT) + '"/></clipPath></defs>';
    // Themed panel background.
    s += '<rect x="0.5" y="0.5" width="' + (W - 1) + '" height="' + (H - 1) + '" rx="14" fill="' + TH.bg + '" stroke="' + TH.border + '"/>';
    // Editorial header: accent kicker rule + label, left-aligned title + context.
    s += '<rect x="' + padL + '" y="24" width="20" height="3.5" rx="1.75" fill="' + accent + '"/>';
    s += txt(padL + 28, 30, 'ADVANCED METRICS', L.fSub - 1, accent, 800, 'start', null, 2.2);
    s += txt(padL, 56, _amEsc(cfg.metrics[yk].label) + ' vs ' + _amEsc(cfg.metrics[xk].label), L.fTitle, TH.text, 800, 'start');
    const noteEl = document.getElementById('amGraphCtxNote');
    const ctx = noteEl ? noteEl.textContent : '';
    const sub = [ctx, (zk ? 'bubble = ' + cfg.metrics[zk].label : '')].filter(Boolean).join(' · ');
    if (sub) s += txt(padL, 76, _amEsc(sub), L.fSub, TH.muted, 500, 'start');
    _hlLines.forEach(function(ln, i) {
      s += '<text x="' + padL + '" y="' + (76 + (i + 1) * _hlLH).toFixed(1) + '"'
        + ' font-size="' + _hlFs + '" font-weight="600" fill="' + TH.text + '"'
        + ' class="am-graph-headline">' + _amEsc(ln) + '</text>';
    });
    // Grid: hairlines at round ticks; a single baseline instead of a hard frame.
    for (let xv = Math.ceil(xmin / stepX - 1e-9) * stepX; xv <= xmax + 1e-9; xv += stepX) {
      const xx = px(xv);
      s += '<line x1="' + xx.toFixed(1) + '" y1="' + padT + '" x2="' + xx.toFixed(1) + '" y2="' + (H - padB) + '" stroke="' + TH.grid + '"/>';
      s += txt(xx.toFixed(1), (H - padB + 16), fmtTick(xv, stepX), L.fTick, TH.muted, 600, 'middle');
    }
    for (let yv = Math.ceil(ymin / stepY - 1e-9) * stepY; yv <= ymax + 1e-9; yv += stepY) {
      const yy = py(yv);
      s += '<line x1="' + padL + '" y1="' + yy.toFixed(1) + '" x2="' + (W - padR) + '" y2="' + yy.toFixed(1) + '" stroke="' + TH.grid + '"/>';
      s += txt((padL - 8), (yy + 3.5).toFixed(1), fmtTick(yv, stepY), L.fTick, TH.muted, 600, 'end');
    }
    s += '<line x1="' + padL + '" y1="' + (H - padB) + '" x2="' + (W - padR) + '" y2="' + (H - padB) + '" stroke="' + TH.axis + '" stroke-width="1.2"/>';
    // Axis titles: small caps, letter-spaced.
    s += txt(((padL + W - padR) / 2).toFixed(1), (H - padB + 36), _amEsc(cfg.metrics[xk].label).toUpperCase(), L.fAxis, TH.text, 800, 'middle', null, 1.8);
    s += txt(0, 0, _amEsc(cfg.metrics[yk].label).toUpperCase(), L.fAxis, TH.text, 800, 'middle',
      'translate(13,' + ((padT + H - padB) / 2).toFixed(1) + ') rotate(-90)', 1.8);
    // Quadrant dividers + labels (toggle). Split at the medians; each corner
    // names which side of each axis it sits on.
    if (_amGraphQuadrants && pts.length >= 4) {
      s += '<g class="am-graph-quad" clip-path="url(#amPlotClip)">';

      const _qx = pts.map(function(p) { return p.x; }).sort(function(a, b) { return a - b; });
      const _qy = pts.map(function(p) { return p.y; }).sort(function(a, b) { return a - b; });
      const _xmed = _qx[Math.floor(_qx.length / 2)], _ymed = _qy[Math.floor(_qy.length / 2)];
      // Clamp the dividers into the plot: under an axis-zoom window the
      // median can sit outside the visible domain, and the corner labels
      // key off these pixels.
      const _qxPx = Math.min(Math.max(px(_xmed), padL), W - padR), _qyPx = Math.min(Math.max(py(_ymed), padT), H - padB);
      const _qCol = TH.dark ? 'rgba(148,163,184,.45)' : '#9aa6b5';
      s += '<line x1="' + _qxPx.toFixed(1) + '" y1="' + padT + '" x2="' + _qxPx.toFixed(1) + '" y2="' + (H - padB)
        + '" stroke="' + _qCol + '" stroke-width="1.2" stroke-dasharray="5,4"/>';
      s += '<line x1="' + padL + '" y1="' + _qyPx.toFixed(1) + '" x2="' + (W - padR) + '" y2="' + _qyPx.toFixed(1)
        + '" stroke="' + _qCol + '" stroke-width="1.2" stroke-dasharray="5,4"/>';
      const _xl = cfg.metrics[xk].label, _yl = cfg.metrics[yk].label;
      const _qfs = L.fTick, _qc = TH.dark ? 'rgba(148,163,184,.75)' : '#8a95a5';
      const _qw = function(a, b) { return ((a + b) / 2).toFixed(1); };
      // top-right: high X, high Y
      s += txt(_qw(_qxPx, W - padR), padT + 16, _amEsc(_qdHi(xk)), _qfs, _qc, 600, 'middle');
      s += txt(_qw(_qxPx, W - padR), padT + 16 + _qfs + 3, _amEsc(_qdHi(yk)), _qfs, _qc, 600, 'middle');
      // top-left: low X, high Y
      s += txt(_qw(padL, _qxPx), padT + 16, _amEsc(_qdLo(xk)), _qfs, _qc, 600, 'middle');
      s += txt(_qw(padL, _qxPx), padT + 16 + _qfs + 3, _amEsc(_qdHi(yk)), _qfs, _qc, 600, 'middle');
      // bottom-right: high X, low Y
      s += txt(_qw(_qxPx, W - padR), (H - padB - 8 - _qfs).toFixed(1), _amEsc(_qdHi(xk)), _qfs, _qc, 600, 'middle');
      s += txt(_qw(_qxPx, W - padR), (H - padB - 8).toFixed(1), _amEsc(_qdLo(yk)), _qfs, _qc, 600, 'middle');
      // bottom-left: low X, low Y
      s += txt(_qw(padL, _qxPx), (H - padB - 8 - _qfs).toFixed(1), _amEsc(_qdLo(xk)), _qfs, _qc, 600, 'middle');
      s += txt(_qw(padL, _qxPx), (H - padB - 8).toFixed(1), _amEsc(_qdLo(yk)), _qfs, _qc, 600, 'middle');
      s += '</g>';
    }
    const avgCol = TH.dark ? 'rgba(148,163,184,.55)' : '#aab4c2';
    const chip = function(x, y, t, anchor) {
      const w = t.length * (L.fLeg - 3.2) * 0.62 + 16;
      const bx = anchor === 'end' ? x - w : x;
      return '<rect x="' + bx.toFixed(1) + '" y="' + (y - 11) + '" width="' + w.toFixed(1) + '" height="16" rx="8" fill="' + chipBg + '" stroke="' + chipBorder + '"/>'
        + txt((bx + w / 2).toFixed(1), (y + 1).toFixed(1), t, L.fLeg - 2, TH.muted, 700, 'middle');
    };
    // Obstacle boxes labels must dodge (the trend chip is registered here so
    // names never sit on top of it); Pass 2 appends every placed label too.
    const placed = [];
    const chipW = function(t) { return t.length * (L.fLeg - 3.2) * 0.62 + 16; };
    // Trend line: the population's least-squares fit, clipped to the plot area,
    // tagged with a chip carrying R^2 so the strength of the fit is visible.
    if (trend && isFinite(trend.m) && isFinite(trend.b)) {
      const yAt = function(x) { return trend.m * x + trend.b; };
      let x1 = xmin, x2 = xmax;
      if (Math.abs(trend.m) > 1e-12) {
        // Intersect the line with the y-range so a steep fit doesn't overshoot.
        const cand = [(ymin - trend.b) / trend.m, (ymax - trend.b) / trend.m].sort(function(a, b) { return a - b; });
        x1 = Math.max(x1, cand[0]); x2 = Math.min(x2, cand[1]);
      } else if (trend.b < ymin || trend.b > ymax) {
        x2 = x1 - 1;   // flat line outside the view: skip
      }
      if (x2 > x1) {
        s += '<g class="am-graph-trend" clip-path="url(#amPlotClip)">';
        const tx1 = px(x1), ty1 = py(yAt(x1)), tx2 = px(x2), ty2 = py(yAt(x2));
        s += '<line x1="' + tx1.toFixed(1) + '" y1="' + ty1.toFixed(1) + '" x2="' + tx2.toFixed(1) + '" y2="' + ty2.toFixed(1)
          + '" stroke="' + accent + '" stroke-width="1.6" stroke-dasharray="7 5" opacity="0.55" stroke-linecap="round"/>';
        // Chip near the line's right end, nudged clear of the plot edge.
        // Simple mode tucks the R^2 chip away: the line stays, the jargon goes.
        if (!_amGraphSimple) {
          const chipTxt = 'TREND · R² ' + (Math.round(trend.r2 * 100) / 100).toFixed(2);
          const cy2 = Math.min(Math.max(ty2 + (ty2 < (padT + H - padB) / 2 ? 22 : -16), padT + 14), H - padB - 10);
          const cx2 = Math.min(tx2, W - padR - 4);
          s += chip(cx2, cy2, chipTxt, 'end');
          const cw = chipW(chipTxt);
          placed.push({ x1: cx2 - cw - 2, y1: cy2 - 12, x2: cx2 + 2, y2: cy2 + 6 });
        }
        s += '</g>';
      }
    }
    // Emphasis: the top-ranked players carry the story -- full-strength dots and
    // bold "Name 23.6" labels; the rest of the pool becomes a muted field with a
    // few quiet labels. pts is pre-sorted best-first, so index = rank.
    // Every dot stays tappable for its full detail card, and the printed
    // label count is whatever the user picked in the Labels control.
    // User picks the label count via #amGraphLabels; stars are the top ~40%.
    // The count is honored as picked in BOTH modes -- Simple used to cap it
    // at 8 here, so choosing 25 still printed only the capped handful.
    const _lblSel = document.getElementById('amGraphLabels');
    const _lblCount = _lblSel ? (parseInt(_lblSel.value, 10) || 0) : 12;
    const showCut = Math.min(pts.length, _lblCount);
    const starCut = showCut === 0 ? 0
      : Math.min(showCut, isNarrow ? 6 : 8, Math.max(4, Math.round(showCut * 0.4)));
    const lblSize = L.fLbl;
    // Simple mode gets roomier dots for a calmer consumer default.
    const _dotBoost = _amGraphSimple ? 1.28 : 1;
    const ptData = pts.map(function(p, idx) {
      const cx = px(p.x), cy = py(p.y), r = rOf(p) * _dotBoost, col = posColor(p.position);
      const stats = [[cfg.metrics[xk].label, fmtX(p.x)], [cfg.metrics[yk].label, fmtY(p.y)]];
      if (zk) stats.push([cfg.metrics[zk].label, p.z != null ? fmtVal(p.z, zk) : '–']);
      const info = { nm: p.name, pos: p.position || '', hs: p.headshot || '', stats: stats };
      return { p: p, idx: idx, cx: cx, cy: cy, r: r, col: col, info: info, star: idx < starCut };
    });
    // Pass 1 -- field dots first (muted), then stars on top, largest-first within
    // each group so small dots stay clickable. The field is kept quieter than the
    // stars but visible enough to read the shape of the distribution -- at the old
    // 0.24 the non-highlighted dots all but vanished on a bright phone screen.
    const fieldOp = TH.dark ? 0.42 : 0.36;
    ptData.filter(function(d) { return !d.star; }).sort(function(a, b) { return b.r - a.r; }).forEach(function(d) {
      s += '<circle class="am-graph-dot" cx="' + d.cx.toFixed(1) + '" cy="' + d.cy.toFixed(1) + '" r="' + d.r.toFixed(1)
        + '" fill="' + d.col + '" fill-opacity="' + fieldOp + '" stroke="' + TH.bg + '" stroke-width="1.4" clip-path="url(#amPlotClip)"'
        + ' style="animation-delay:' + Math.min(d.idx * 14, 480) + 'ms"'
        + ' data-info="' + _amEsc(JSON.stringify(d.info)) + '"></circle>';
    });
    ptData.filter(function(d) { return d.star; }).sort(function(a, b) { return b.r - a.r; }).forEach(function(d) {
      s += '<circle class="am-graph-dot" cx="' + d.cx.toFixed(1) + '" cy="' + d.cy.toFixed(1) + '" r="' + d.r.toFixed(1)
        + '" fill="' + d.col + '" stroke="' + TH.bg + '" stroke-width="2" clip-path="url(#amPlotClip)"'
        + ' style="animation-delay:' + Math.min(d.idx * 14, 480) + 'ms"'
        + ' data-info="' + _amEsc(JSON.stringify(d.info)) + '"></circle>';
    });
    // Pass 2 -- labels with collision avoidance; higher-ranked names claim space
    // first. Star labels are bold ink with the ranked value in the accent; the
    // rest are quiet and dropped when they'd collide.
    const lblH = lblSize + 2;
    // Intersection area of two boxes (0 when clear) -- lets a crowded star pick
    // the least-bad anchor instead of stacking on a neighbour.
    const ovArea = function(a, b) {
      const ix = Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1);
      const iy = Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1);
      return (ix > 0 && iy > 0) ? ix * iy : 0;
    };
    let _li = 0;   // label entrance stagger index
    ptData.forEach(function(d) {
      if (d.idx >= showCut) return;
      // Axis zoom: a point outside the visible window gets no label (its
      // dot is clipped at the plot edge; a label would float free of it).
      if (d.p.x < xmin || d.p.x > xmax || d.p.y < ymin || d.p.y > ymax) return;
      const _ld = 380 + Math.min(_li * 24, 420); _li++;
      const isStar = d.star;
      const nm = _amLastName(d.p.name);
      const valTxt = isStar ? ' ' + (_amGraphLabelAxis === 'y' ? fmtY(d.p.y) : fmtX(d.p.x)) : '';
      const fs = isStar ? L.fStar : lblSize;
      const tw = (nm.length + valTxt.length) * fs * 0.56;
      const gap = d.r + 4, vy = d.cy + 3.5;
      const up1 = d.cy - d.r - 4, dn1 = d.cy + d.r + lblH;
      // Eight anchors around the dot, near ones first, farther stacked ones last
      // so a tight cluster spreads vertically instead of piling up.
      const cands = [
        { x: d.cx + gap, y: vy, anchor: 'start' },
        { x: d.cx - gap, y: vy, anchor: 'end' },
        { x: d.cx + gap, y: up1, anchor: 'start' },
        { x: d.cx - gap, y: up1, anchor: 'end' },
        { x: d.cx + gap, y: dn1, anchor: 'start' },
        { x: d.cx - gap, y: dn1, anchor: 'end' },
        { x: d.cx + gap, y: up1 - lblH, anchor: 'start' },
        { x: d.cx - gap, y: up1 - lblH, anchor: 'end' },
        { x: d.cx + gap, y: dn1 + lblH, anchor: 'start' },
        { x: d.cx - gap, y: dn1 + lblH, anchor: 'end' }
      ];
      let chosen = null, chosenBox = null, best = null, bestBox = null, bestScore = Infinity;
      for (let ci = 0; ci < cands.length; ci++) {
        const c = cands[ci];
        const x1 = c.anchor === 'end' ? c.x - tw : c.x;
        const x2 = x1 + tw;
        if (x1 < padL - 2 || x2 > W - padR + 2) continue;
        if (c.y - lblH < padT || c.y + 3 > H - padB) continue;
        const box = { x1: x1 - 1, y1: c.y - lblH, x2: x2 + 1, y2: c.y + 3 };
        let score = 0;
        for (let pi = 0; pi < placed.length; pi++) score += ovArea(box, placed[pi]);
        if (score === 0) { chosen = c; chosenBox = box; break; }
        if (score < bestScore) { bestScore = score; best = c; bestBox = box; }
      }
      if (chosen) {
        placed.push(chosenBox);
      } else {
        // No perfectly clear slot: every label the user asked for keeps its
        // name at the least-crowded anchor. Dropping non-star labels here
        // used to make a 25-label pick print far fewer than 25 in a dense
        // cluster; only a label with no in-bounds anchor at all is skipped.
        if (!best) return;
        chosen = best; placed.push(bestBox);
      }
      const lblFill = isStar ? TH.text : TH.muted;
      // Leader line: when a crowded cluster pushed this name to a stacked anchor
      // away from its dot, draw a thin connector so you can tell which label
      // belongs to which point. Near labels (touching their dot) skip it -- the
      // line would just be noise. Runs dot-edge → just short of the label, tinted
      // to the point colour for stars so the pairing reads at a glance.
      const _lx = chosen.x, _ly = chosen.y - fs * 0.32;
      const _ldx = _lx - d.cx, _ldy = _ly - d.cy;
      const _ldist = Math.sqrt(_ldx * _ldx + _ldy * _ldy);
      if (_ldist > d.r + 7) {
        const _ux = _ldx / _ldist, _uy = _ldy / _ldist;
        s += '<line x1="' + (d.cx + _ux * d.r).toFixed(1) + '" y1="' + (d.cy + _uy * d.r).toFixed(1)
          + '" x2="' + (_lx - _ux * 2).toFixed(1) + '" y2="' + (_ly - _uy * 2).toFixed(1)
          + '" stroke="' + (isStar ? d.col : TH.muted) + '" stroke-width="1"'
          + ' opacity="' + (isStar ? 0.5 : 0.32) + '" stroke-linecap="round"/>';
      }
      s += '<text x="' + chosen.x.toFixed(1) + '" y="' + chosen.y.toFixed(1) + '"'
        + (chosen.anchor === 'end' ? ' text-anchor="end"' : '')
        + ' class="am-graph-lbl" style="animation-delay:' + _ld + 'ms"'
        + ' font-size="' + fs + '" font-weight="' + (isStar ? 800 : 500) + '"'
        + ' fill="' + lblFill + '"'
        + ' stroke="' + TH.bg + '" stroke-width="3" stroke-linejoin="round" paint-order="stroke fill"'
        + '>' + _amEsc(nm)
        + (isStar ? '<tspan font-weight="700" fill="' + d.col + '">' + _amEsc(valTxt) + '</tspan>' : '')
        + '</text>';
    });
    // Footer row: position chips (when mixed) + real bubble-size reference
    // circles + the brand bug, replacing the giant center watermark.
    const posPresent = [];
    pts.forEach(function(p) { if (p.position && posPresent.indexOf(p.position) === -1) posPresent.push(p.position); });
    const footY = H - 22;
    let fx = padL;
    if (posPresent.length > 1) {
      posPresent.forEach(function(pp) {
        s += '<circle cx="' + (fx + 4.5) + '" cy="' + (footY - 3.5) + '" r="4.5" fill="' + posColor(pp) + '"/>';
        s += txt(fx + 13, footY, _amEsc(pp), L.fLeg, TH.muted, 700, 'start');
        fx += 13 + pp.length * L.fLeg * 0.62 + 14;
      });
      fx += 6;
    }
    if (zk && zmin != null && zmax != null && zmax > zmin) {
      s += txt(fx, footY, _amEsc(cfg.metrics[zk].label).toUpperCase(), L.fLeg - 2, TH.muted, 800, 'start', null, 1.6);
      fx += (cfg.metrics[zk].label.length) * (L.fLeg - 2) * 0.78 + 26;
      const refs = isNarrow ? [zmin, zmax] : [zmin, (zmin + zmax) / 2, zmax];
      refs.forEach(function(v) {
        const rr = rOf({ z: v });
        s += '<circle cx="' + (fx + rr).toFixed(1) + '" cy="' + (footY - 4) + '" r="' + rr.toFixed(1) + '" fill="none" stroke="' + avgCol + '" stroke-width="1.4"/>';
        s += txt((fx + rr).toFixed(1), footY + 0.5, fmtTick(Math.round(v * 10) / 10, (zmax - zmin) >= 3 ? 1 : 0.1), L.fLeg - 2.5, TH.muted, 700, 'middle');
        fx += rr * 2 + 16;
      });
    }
    if (logo) {
      const blw = isNarrow ? 30 : 34, blh = blw * 0.887;
      const bx = W - padR - blw;
      if (bx - 14 > fx) {
        s += '<line x1="' + (fx + 8) + '" y1="' + (footY - 4) + '" x2="' + (bx - 12) + '" y2="' + (footY - 4) + '" stroke="' + TH.grid + '"/>';
      }
      s += '<image href="' + logo + '" xlink:href="' + logo + '" x="' + bx + '" y="' + (footY - 4 - blh / 2).toFixed(1)
        + '" width="' + blw + '" height="' + blh.toFixed(1) + '" opacity="0.9" preserveAspectRatio="xMidYMid meet"/>';
    }
    s += '</svg>';
    return s;
  }
  // Build the hover/tap card (headshot + selected stats) from a dot's data-info.
  function _amDotInfo(dot) {
    try { return JSON.parse(dot.getAttribute('data-info') || '{}'); } catch (e) { return null; }
  }
  function _amShowHover(dot, clientX, clientY, pinned) {
    const wrap = document.querySelector('.am-graph-plot-wrap');
    const hover = document.getElementById('amGraphHover');
    if (!wrap || !hover) return;
    const info = _amDotInfo(dot);
    if (!info) return;
    let html = '';
    if (pinned) html += '<button class="am-graph-hover-close" onclick="_amUnpin()" title="Close">✕</button>';
    html += '<div class="am-graph-hover-top">';
    if (info.hs) html += '<img class="am-graph-hover-hs" src="' + _amEsc(info.hs) + '" alt="" onerror="this.style.display=\'none\'"/>';
    html += '<div><div class="am-graph-hover-nm">' + _amEsc(info.nm) + '</div>'
      + '<div class="am-graph-hover-pos">' + _amEsc(info.pos) + '</div></div></div>';
    html += '<div class="am-graph-hover-stats">';
    (info.stats || []).forEach(function(st) {
      html += '<div><span class="k">' + _amEsc(st[0]) + ':</span> <b>' + _amEsc(st[1]) + '</b></div>';
    });
    html += '</div>';
    hover.innerHTML = html;
    hover.classList.toggle('pinned', !!pinned);
    hover.classList.add('show');
    const wr = wrap.getBoundingClientRect();
    let x = clientX - wr.left + 14, y = clientY - wr.top + 14;
    const hw = hover.offsetWidth, hh = hover.offsetHeight;
    if (x + hw > wrap.clientWidth - 4) x = clientX - wr.left - hw - 14;
    if (x < 4) x = 4;
    if (y + hh > wrap.clientHeight - 4) y = Math.max(4, clientY - wr.top - hh - 14);
    hover.style.left = x + 'px';
    hover.style.top = y + 'px';
  }
  function _amHideHover() {
    if (_amPinnedDot) return;
    const hover = document.getElementById('amGraphHover');
    if (hover) { hover.classList.remove('show'); hover.classList.remove('pinned'); }
  }
  function _amHideHoverForce() {
    const hover = document.getElementById('amGraphHover');
    if (hover) { hover.classList.remove('show'); hover.classList.remove('pinned'); }
  }
  window._amUnpin = function() {
    _amPinnedDot = null;
    _amHideHoverForce();
  };
  // One-time wiring: hover (desktop) / tap (touch) a point to show a card with
  // the headshot + selected stats; re-render on resize so layout stays responsive.
  // Also wires the graph-modal position filter buttons.
  (function _amInitGraphInteractions() {
    const graphVolSel = document.getElementById('amGraphMinVolSel');
    if (graphVolSel) {
      graphVolSel.addEventListener('change', function() {
        _amGraphMinVol = this.value;
        window.amRenderGraph();
      });
    }
    const posBar = document.getElementById('amGraphPosBar');
    if (posBar) {
      posBar.addEventListener('click', function(e) {
        const btn = e.target.closest('[data-gpos]');
        if (!btn) return;
        _amGraphPos = btn.getAttribute('data-gpos') || null;
        _amSyncGraphPosBtns();
        // Rebuild metric selectors filtered to the new position, preserving
        // current X/Y selections where valid.
        const xSel = document.getElementById('amGraphX');
        const ySel = document.getElementById('amGraphY');
        const zSel = document.getElementById('amGraphZ');
        const curX = xSel ? xSel.value : '';
        const curY = ySel ? ySel.value : '';
        const curZ = zSel ? zSel.value : '';
        if (xSel) { xSel.innerHTML = _amGraphMetricOptions(curX); xSel.value = curX; }
        if (ySel) { ySel.innerHTML = _amGraphMetricOptions(curY); ySel.value = curY; }
        if (zSel) { zSel.innerHTML = '<option value="">None</option>' + _amGraphMetricOptions(curZ); zSel.value = curZ; }
        // A preserved axis that is not offered for the new position
        // leaves the select blank, and the graph died on "Pick an X and
        // Y metric" even though the user never touched the axes. Fall
        // back to the first offered metric instead (Y: the first one
        // that is not X), the same way a fresh modal open picks axes.
        if (xSel && !xSel.value && xSel.options.length) xSel.value = xSel.options[0].value;
        if (ySel && !ySel.value && ySel.options.length) {
          const alt = Array.from(ySel.options).find(function(o) { return o.value && o.value !== (xSel ? xSel.value : ''); });
          ySel.value = alt ? alt.value : ySel.options[0].value;
        }
        // Sync the search-picker labels with the rebuilt options.
        [xSel, ySel, zSel].forEach(function(s) {
          if (s) s.dispatchEvent(new Event('change'));
        });
        // Update context note
        const note = document.getElementById('amGraphCtxNote');
        if (note) {
          const bits = [state.season || '', _amGraphPos || 'All positions'];
          const _rl = _amRangeNoteLabel();
          if (_rl) bits.push(_rl);
          note.textContent = bits.filter(Boolean).join(' · ');
        }
        window.amRenderGraph();
      });
    }
    const plot = document.getElementById('amGraphPlot');
    if (plot) {
      plot.addEventListener('mousemove', function(e) {
        if (_amPinnedDot) return;
        const dot = e.target.closest && e.target.closest('circle[data-info]');
        if (dot) _amShowHover(dot, e.clientX, e.clientY, false); else _amHideHover();
      });
      plot.addEventListener('mouseleave', function() {
        if (_amPinnedDot) return;
        _amHideHover();
      });
      plot.addEventListener('click', function(e) {
        const dot = e.target.closest && e.target.closest('circle[data-info]');
        if (dot) {
          if (_amPinnedDot === dot) {
            _amPinnedDot = null; _amHideHoverForce();
          } else {
            _amPinnedDot = dot; _amShowHover(dot, e.clientX, e.clientY, true);
          }
        } else {
          _amPinnedDot = null; _amHideHoverForce();
        }
      });
    }
    let _rt;
    window.addEventListener('resize', function() {
      const modal = document.getElementById('amGraphModal');
      if (!modal || modal.style.display !== 'flex') return;
      _amPinnedDot = null; _amHideHoverForce();
      clearTimeout(_rt);
      _rt = setTimeout(function() {
        if (modal.style.display === 'flex') window.amRenderGraph();
      }, 250);
    });
  })();
  // Download / share the current graph as a branded PNG.
  window.amDownloadGraph = function() {
    const svg = document.querySelector('#amGraphPlot svg.am-graph-svg');
    if (!svg) return;
    const btn = document.getElementById('amGraphDownloadBtn');
    const flash = function(msg) {
      if (!btn) return;
      const prev = btn.innerHTML;
      btn.innerHTML = msg;
      setTimeout(function() { btn.innerHTML = prev; }, 2500);
    };
    const TH = _amGraphPalette();
    // Export the FULL graph even when the on-screen view is axis-zoomed:
    // the live svg renders the zoom window, so cloning it would export
    // the crop. Rebuild a full-frame svg from the last scatter inputs
    // with the window temporarily cleared, then size from its base viewBox.
    let exportSvg = svg;
    if (_amZoomWin && _amLastScatter) {
      const c = _amLastScatter, savedWin = _amZoomWin;
      _amZoomWin = null;
      const holder = document.createElement('div');
      holder.innerHTML = _amBuildScatter(c.pts, c.xk, c.yk, c.zk, c.logo, c.trend, 'none');
      _amZoomWin = savedWin;
      if (holder.querySelector('svg')) exportSvg = holder.querySelector('svg');
    }
    const vb = (exportSvg.getAttribute('data-base-vb') || exportSvg.getAttribute('viewBox') || '0 0 720 580').split(/\s+/).map(Number);
    const W = vb[2] || 720, H = vb[3] || 580, scale = 2;
    const clone = exportSvg.cloneNode(true);
    clone.setAttribute('viewBox', '0 0 ' + W + ' ' + H);
    clone.removeAttribute('data-base-vb');
    clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
    clone.setAttribute('xmlns:xlink', 'http://www.w3.org/1999/xlink');
    clone.setAttribute('width', W); clone.setAttribute('height', H);
    const xml = new XMLSerializer().serializeToString(clone);
    // Encode as base64 data URI (not raw URI-encoded) -- more robust across browsers
    // for loading an <svg> into an <img>, and avoids issues with special chars.
    let src;
    try {
      src = 'data:image/svg+xml;base64,' + btoa(unescape(encodeURIComponent(xml)));
    } catch (_) {
      src = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(xml);
    }
    flash('Saving…');
    const xk = document.getElementById('amGraphX').value;
    const yk = document.getElementById('amGraphY').value;
    const fname = 'br-metrics-' + xk + '-vs-' + yk + '.png';
    const img = new Image();
    img.onload = function() {
      let canvas, blobMaker;
      try {
        canvas = document.createElement('canvas');
        canvas.width = W * scale; canvas.height = H * scale;
        const ctx = canvas.getContext('2d');
        ctx.fillStyle = TH.bg; ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      } catch (e) { flash('Failed'); return; }
      // Wrap toBlob in case the canvas is tainted (throws SecurityError).
      blobMaker = function(cb) {
        try { canvas.toBlob(cb, 'image/png'); }
        catch (e) { cb(null); }
      };
      blobMaker(function(blob) {
        if (!blob) {
          // Last-resort fallback: data-URL anchor download. On iOS the
          // download attribute is ignored, so open the PNG in a new tab
          // where the native long-press menu offers Save to Photos / Files.
          try {
            const a = document.createElement('a');
            const durl = canvas.toDataURL('image/png');
            a.href = durl;
            if (_amIsIOS()) { a.target = '_blank'; }
            else { a.download = fname; }
            a.rel = 'noopener';
            a.style.position = 'fixed'; a.style.left = '-9999px';
            document.body.appendChild(a); a.click();
            setTimeout(function() { document.body.removeChild(a); }, 1000);
            flash(_amIsIOS() ? 'Opened: long-press the image to save' : 'Saved ✓');
          } catch (e2) { flash('Failed'); }
          return;
        }
        // Prefer the native share sheet on touch devices (Save to Photos, Messages, …).
        // Desktop browsers that support file sharing (e.g. desktop Safari)
        // would otherwise show a share sheet with no download option, so
        // they go straight to the real file download below.
        let file = null;
        try { file = new File([blob], fname, { type: 'image/png' }); } catch (_) {}
        const coarse = window.matchMedia && window.matchMedia('(pointer: coarse)').matches;
        if (file && coarse && navigator.canShare && navigator.canShare({ files: [file] })) {
          navigator.share({ files: [file], title: 'BR Fantasy Metrics' })
            .then(function() { flash('Shared ✓'); })
            .catch(function(err) {
              if (err && err.name === 'AbortError') { flash('Download'); return; }
              _amAnchorDownload(blob, fname, flash);
            });
          return;
        }
        _amAnchorDownload(blob, fname, flash);
      });
    };
    img.onerror = function() { flash('Failed'); };
    img.src = src;
  };
  // True on iPhone / iPad / iPod (including iPadOS reporting a desktop UA).
  function _amIsIOS() {
    return /iP(hone|od|ad)/.test(navigator.userAgent) ||
      (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
  }
  // Trigger a real file download from a Blob via an <a download> click.
  // iOS Safari ignores the download attribute (the click just navigates to
  // the image with no save option), so there the PNG opens in a new tab and
  // the native long-press menu offers Save to Photos / Save to Files.
  function _amAnchorDownload(blob, fname, flash) {
    try {
      const objUrl = URL.createObjectURL(blob);
      const ios = _amIsIOS();
      const a = document.createElement('a');
      a.href = objUrl;
      if (ios) { a.target = '_blank'; }
      else { a.download = fname; }
      a.rel = 'noopener';
      a.style.position = 'fixed'; a.style.left = '-9999px';
      document.body.appendChild(a); a.click();
      setTimeout(function() {
        document.body.removeChild(a);
        // The new tab still needs the object URL; revoke it later on iOS.
        if (ios) setTimeout(function() { URL.revokeObjectURL(objUrl); }, 60000);
        else URL.revokeObjectURL(objUrl);
      }, 1000);
      flash(ios ? 'Opened: long-press the image to save' : 'Saved ✓');
    } catch (e) { flash('Failed'); }
  }
  // Copy a shareable link that will reopen this exact graph configuration.
  window.amCopyGraphLink = function() {
    const btn = document.getElementById('amGraphCopyBtn');
    const xk = (document.getElementById('amGraphX') || {}).value || '';
    const yk = (document.getElementById('amGraphY') || {}).value || '';
    const zEl = document.getElementById('amGraphZ');
    const zk = zEl ? zEl.value : '';
    const nEl = document.getElementById('amGraphTopN');
    const topN = nEl ? nEl.value : '25';
    const p = new URLSearchParams(window.location.search);
    p.set('graph', '1');
    if (xk) p.set('gx', xk); else p.delete('gx');
    if (yk) p.set('gy', yk); else p.delete('gy');
    if (zk) p.set('gz', zk); else p.delete('gz');
    p.set('gn', topN);
    // Shared links always use the league-free /metrics route: the league-
    // scoped path is /<platform>/<season>/<league_id>/metrics, so copying
    // window.location.pathname would leak the league id into the URL.
    p.delete('league_id');
    const url = window.location.origin + '/metrics?' + p.toString();
    const flash = function(msg) {
      if (!btn) return;
      const prev = btn.innerHTML;
      btn.innerHTML = msg;
      setTimeout(function() { btn.innerHTML = prev; }, 2000);
    };
    navigator.clipboard.writeText(url).then(function() {
      flash('✓ Copied!');
    }).catch(function() {
      try {
        const ta = document.createElement('textarea');
        ta.value = url; ta.style.position = 'fixed'; ta.style.opacity = '0';
        document.body.appendChild(ta); ta.select(); document.execCommand('copy');
        document.body.removeChild(ta);
        flash('✓ Copied!');
      } catch(_) { flash('Failed'); }
    });
  };

  // ── Weekly breakout cross-reference (breakout_check preset only) ──────
  // When the "Is This Breakout Real?" board is on screen, fetch the current
  // weekly Breakout Engine board ONCE and chip the AM rows whose players are
  // on it ("Weekly: Emerging 62"), linking to the board at /breakouts.
  // Best-effort decoration: a failed fetch or an unavailable weekly board
  // simply means no chips, never an error state on this board, and the
  // result is cached per season so rows never refetch individually.
  var _weeklyBo = { season: null, byId: null, inflight: false };
  var _WEEKLY_CHIP_LABELS = {
    emerging_breakout: 'Emerging',
    provisional_emerging: 'Provisional Emerging',
    temporary_opportunity: 'Temporary Opportunity',
    early_watch: 'Early Watch',
    watchlist: 'Watchlist',
  };
  function _ensureWeeklyBreakouts() {
    if (_activePresetId !== 'breakout_check' || amIsMultiSeason()) return;
    const sel = amSelectedSeasons();
    const season = (sel && sel.length === 1) ? sel[0] : ((cfg.seasons && cfg.seasons[0]) || null);
    if (!season) return;
    if (_weeklyBo.season === season && (_weeklyBo.byId || _weeklyBo.inflight)) return;
    _weeklyBo.season = season; _weeklyBo.byId = null; _weeklyBo.inflight = true;
    fetch('/api/breakout/candidates?season=' + encodeURIComponent(season))
      .then(r => (r && r.ok) ? r.json() : null)
      .then(d => {
        _weeklyBo.inflight = false;
        const byId = {};
        if (d && d.data_available !== false && Array.isArray(d.candidates)) {
          d.candidates.forEach(function(c) {
            // Weekly board rows only: offseason candidates carry no
            // `weekly` flag and must never be chipped as a weekly call.
            if (!c || c.weekly !== true || c.player_id == null) return;
            const lbl = _WEEKLY_CHIP_LABELS[c.classification];
            const sc = Number(c.breakout_score);
            if (!lbl || !isFinite(sc)) return;
            byId[String(c.player_id)] = { label: lbl, score: sc };
          });
        }
        _weeklyBo.byId = byId;
        if (_activePresetId === 'breakout_check') render();
      })
      .catch(function() {
        _weeklyBo.inflight = false;
        _weeklyBo.byId = {};
      });
  }
  function _weeklyChipHtml(r) {
    if (_activePresetId !== 'breakout_check' || amIsMultiSeason()) return '';
    if (!_weeklyBo.byId) return '';
    const hit = _weeklyBo.byId[String(r.player_id)];
    if (!hit) return '';
    return '<a class="am-chip am-weekly-chip" href="/breakouts" '
      + 'onclick="event.stopPropagation()" '
      + 'title="On the current weekly Breakout Engine board: ' + hit.label + ', score ' + Math.round(hit.score) + '. Open the board.">'
      + 'Weekly: ' + hit.label + ' ' + Math.round(hit.score) + '</a>';
  }

  function fetchData() {
    // Idempotent reload: if this exact board (metric + season set + volume
    // floor + week range) is already on screen, a repeat trigger (clicking
    // the active preset pill again, re-selecting the same metric) just
    // re-renders what is loaded instead of tearing the table down and
    // re-firing the primary request plus every extra-column request. That
    // burst is what made columns time out on preset re-apply.
    const _sigRange = resolveWeekRange();
    const _sigFetch = amRangeFetchParams();
    const _boardSig = [state.metric, state.season,
      (state.combine && amIsMultiSeason()) ? 'c' : '',
      state.minVol, _sigRange.ws || '', _sigRange.we || '',
      _sigFetch.lastN || ''].join('|');
    if (_boardSig === state._boardSig && state.rows.length) { render(); _ensureWeeklyBreakouts(); return; }
    // paywall removed -- advanced metrics is available to all users
    state.fetching = true;
    const requestToken = ++state.requestToken;
    if (loading) loading.style.display = ''; empty.style.display = 'none'; syncTableHeader(); tbody.innerHTML = schemaSkeletonRows();
    if (avgNote) avgNote.style.display = 'none';
    const params = new URLSearchParams({ metric: state.metric, platform: cfg.platform });
    if (cfg.leagueId) params.set('league_id', cfg.leagueId);
    if (state.season) params.set('season', state.season);
    if (state.combine && amIsMultiSeason()) params.set('combine', '1');
    if (state.minVol) params.set('min_vol', state.minVol);

    // Add week range params when a filter is active. Last 2 / Last 4 ride
    // as last_n_games (per-player last games); Custom rides as week bounds.
    const weekCapable = cfg.metrics[state.metric] && cfg.metrics[state.metric].weeklyCapable;
    const { ws, we } = resolveWeekRange();
    _amApplyRangeParams(params);

    // Determine the previous season to fetch for YoY trend arrows.
    // Skip YoY when a week range is active (not meaningful cross-season).
    const curSeason = amSelectedSeasons()[0] || (cfg.seasons && cfg.seasons[0]);
    const prevSeason = (!amIsMultiSeason() && curSeason) ? curSeason - 1 : null;
    const isWeekFiltered = !!(ws || we);
    const hasPrevInData = !amIsMultiSeason() && !isWeekFiltered && prevSeason && cfg.seasons && cfg.seasons.includes(prevSeason);
    const prevParams = new URLSearchParams({ metric: state.metric, platform: cfg.platform });
    if (cfg.leagueId) prevParams.set('league_id', cfg.leagueId);
    if (prevSeason) prevParams.set('season', String(prevSeason));
    if (state.minVol) prevParams.set('min_vol', state.minVol);

    // Hard timeout so a hung primary request shows the Retry (see .catch) rather
    // than spinning the whole table forever.
    const _mainCtl = (typeof AbortController !== 'undefined') ? new AbortController() : null;
    const _mainTo = _mainCtl ? setTimeout(function() { _mainCtl.abort(); }, 15000) : null;
    const mainFetch = fetch('/api/advanced-metrics/leaderboard?' + params, _mainCtl ? { signal: _mainCtl.signal } : undefined)
      .then(r => {
        if (_mainTo) clearTimeout(_mainTo);
        if (r.status === 403) return r.json().then(
          j => ({ _proOnly: !j || j.error === 'pro_only' }),
          () => ({ _proOnly: true }));
        // Any other HTTP failure (e.g. a 500 from the leaderboard builder)
        // is an error, not an empty board: route it to the Retry state.
        if (!r.ok) throw new Error('leaderboard request failed: ' + r.status);
        return r.json();
      });
    // The YoY previous-season fetch only feeds the trend arrows, so it
    // must not gate the board: render as soon as the primary lands, then
    // merge the arrows in when the prev fetch resolves. (Previously this
    // was Promise.all, so one hung prev request held the whole table on
    // skeletons for up to 15s even with the primary data already back.)
    let _prevDone = false, _prevRows = null, _boardRendered = false;
    function _applyPrev(pd) {
      state.prevData = (pd && pd.players)
        ? Object.fromEntries(pd.players.map(r => [String(r.player_id), Number(r.value)]))
        : {};
    }
    const prevFetch = hasPrevInData
      ? _amCmpFetch('/api/advanced-metrics/leaderboard?' + prevParams, 15000)
      : Promise.resolve(null);
    prevFetch.then(pd => {
      _prevDone = true; _prevRows = pd;
      if (_boardRendered && requestToken === state.requestToken) { _applyPrev(pd); render(); }
    });

    mainFetch
      .then(d => {
        if (requestToken !== state.requestToken) return;
        if (d && d._proOnly) {
          // PRO metric requested without PRO: open the paywall and fall back
          // to a free metric so the table is never stuck on an empty state.
          state.fetching = false; if (loading) loading.style.display = 'none';
          if (typeof window.showPaywall === 'function') window.showPaywall('advanced-metrics-' + state.metric);
          state.metric = 'opportunity_share';
          if (metricSel) metricSel.value = state.metric;
          _syncMetricPickerLabel();
          state.page = 0; syncURL(); fetchData();
          return;
        }
        if (!d) { state.fetching = false; empty.style.display = ''; if (loading) loading.style.display = 'none'; tbody.innerHTML = ''; if (tableWrap) tableWrap.style.display = 'none'; return; }
        state.fetching = false;
        state.rows = d.players || [];
        state.volCol = d.vol_col || 'games';
        // Position lookup for positional ranks/bounds in the Compare modal.
        state.rows.forEach(r => {
          if (r.player_id != null && r.position) {
            state.playerPos[String(r.player_id)] = String(r.position).toUpperCase();
          }
        });
        // Previous-season lookup for trend arrows: use it if it already
        // landed; otherwise the prevFetch handler above merges it in.
        if (_prevDone) _applyPrev(_prevRows);
        else state.prevData = {};
        state.responseWeekFiltered = !!d.is_week_filtered;
        updateWeekNote(d.is_week_filtered, weekCapable);
        updateVolHeader();
        populateTeamFilter();
        showAgeCtrl();
        // Re-fetch all extra metrics and filter col metrics (season / filter may have changed).
        state.extraData = {};
        state.extraPrevData = {};
        _loadExtras([...state.extraMetrics, ...(state.filterColKeys ? [...state.filterColKeys] : [])]);
        state._boardSig = _boardSig;
        _boardRendered = true;
        render();
        _ensureWeeklyBreakouts();
      })
      .catch(() => {
        if (requestToken !== state.requestToken) return;
        state.fetching = false; if (loading) loading.style.display = 'none';
        // Network error (e.g. ERR_NETWORK_CHANGED): show a recoverable retry
        // rather than the misleading "No data for this metric yet." message.
        empty.style.display = ''; tbody.innerHTML = ''; if (tableWrap) tableWrap.style.display = 'none';
        empty.innerHTML = '<div class="empty-state">'
          + '<p class="empty-state-title">Couldn’t load this metric</p>'
          + '<p class="empty-state-msg">Network hiccup. Try again.</p>'
          + '<div class="am-empty-actions">'
          + '<button type="button" id="amRetryBtn" class="am-empty-relax">Retry</button>'
          + '</div></div>';
        const _rb = document.getElementById('amRetryBtn');
        if (_rb) _rb.addEventListener('click', function() { empty.style.display = 'none'; fetchData(); });
      });
  }

  // Load the viewer's roster so owned players can be highlighted / filtered.
  function loadOwnedRoster() {
    if (!cfg.leagueId) return;
    fetch('/api/league-rosters?league_id=' + encodeURIComponent(cfg.leagueId) + '&platform=' + encodeURIComponent(cfg.platform), { cache: 'no-store' })
      .then(r => r.ok ? r.json() : null)
      .then(d => {
        if (!d || !d.teams) return;
        const vid = String(d.viewer_roster_id || '');
        const mine = (d.teams || []).find(t => String(t.roster_id) === vid);
        if (mine && mine.player_ids && mine.player_ids.length) {
          ownedIds = new Set(mine.player_ids.map(String));
          if (rosterWrap) rosterWrap.style.display = '';
          render();
        }
      })
      .catch(() => {});
  }

  function updateFilterBar() {
    // Custom-metric filter chips live in the filter sheet now. The sheet is
    // user-toggled, so there is no show/hide logic here anymore; just refresh
    // the chip list, the filter-key options, the badge, and the context line.
    const chips = document.getElementById('amFilterChips');
    const filterKey = document.getElementById('amFilterKey');
    if (!chips) return;
    if (filterKey) {
      const primaryPositions = new Set(relevantPositions(state.metric));
      const added = new Set(['age', 'exp', 'primary']);

      // Position-aware ordered filter keys: volume counts → per-game rates → usage rates.
      const _FILTER_ORDER = [
        // Passing
        'total_pass_yards',
        // Rushing
        'carries_per_game', 'rush_yards_per_game',
        // Receiving
        'targets_per_game',
        'receptions_per_game',
        'rec_yards_per_game',
        // Combined
        'touches_per_game',
        // Usage rates
        'snap_share', 'target_share', 'air_yards_share',
        // Red zone
        'rz_target_share', 'rz_opp_share',
      ];
      const volOpts = [];
      _FILTER_ORDER.forEach(function(key) {
        const spec = cfg.metrics[key];
        if (!spec) return;
        const mpos = new Set(spec.positions || []);
        const relevant = [...primaryPositions].some(function(p) { return mpos.has(p); });
        if (!relevant) return;
        volOpts.push({ value: key, label: spec.label });
        added.add(key);
      });
      // Order: Age/Exp → volume/rates → primary metric → extra metrics
      const opts = [{ value: 'age', label: 'Age' }, { value: 'exp', label: 'Years Exp' }];
      volOpts.forEach(function(o) { opts.push(o); });
      opts.push({ value: 'primary', label: _mLabel(state.metric) });
      state.extraMetrics.forEach(function(key) {
        if (added.has(key)) return;
        opts.push({ value: key, label: _mLabel(key) });
      });

      filterKey.innerHTML = opts.map(function(o) {
        return '<option value="' + o.value + '">' + o.label + '</option>';
      }).join('');
    }
    chips.innerHTML = state.comboFilters.map(function(f, idx) {
      const lbl = f.key === 'primary'
        ? (_mLabel(state.metric))
        : f.key === 'age' ? 'Age'
        : f.key === 'exp' ? 'Years Exp'
        : (_mLabel(f.key));
      const opSym = f.op === 'gte' ? '≥' : '≤';
      return '<span class="am-filter-chip">' + lbl + ' ' + opSym + ' ' + f.val
        + ' <button class="am-chip-x" onclick="amRemoveFilter(' + idx + ')" aria-label="Remove">\xd7</button></span>';
    }).join('');
    amRefreshFilterBadge();
  }
  window.amRemoveFilter = function(idx) {
    const removed = state.comboFilters[idx];
    state.comboFilters.splice(idx, 1);
    // Clean up auto-added filter col if no other filter still references it
    if (removed && removed.key !== 'primary' && removed.key !== 'age' && state.filterColKeys && state.filterColKeys.has(removed.key)) {
      const stillUsed = state.comboFilters.some(function(f) { return f.key === removed.key; });
      if (!stillUsed && !state.extraMetrics.includes(removed.key)) {
        state.filterColKeys.delete(removed.key);
        delete state.extraData[removed.key];
        delete state.extraPrevData[removed.key];
        syncFilterCols();
      }
    }
    updateFilterBar();
    state.page = 0;
    render();
  };
  function showAgeCtrl() {
    const wrap = document.getElementById('amAgeWrap');
    if (!wrap) return;
    const hasAge = state.rows.some(r => r.age != null);
    if (!hasAge) { wrap.style.display = 'none'; updateFilterBar(); return; }
    // The age inputs live in the filter sheet, which the user opens explicitly.
    wrap.style.display = '';
    updateFilterBar();
  }

  metricSel.addEventListener('change', () => {
    const _v = metricSel.value;
    if (_v && _v.startsWith('__preset__')) { amLoadPreset(_v.replace('__preset__', '')); return; }
    _showActiveSet('Custom');
    _activePresetId = null;
    _updateDecisionUI(null);
    state.metric = metricSel.value; state.page = 0;
    state.extraMetrics = []; state.extraData = {}; state.extraPrevData = {}; state.prevData = {};
    state.comboFilters = []; state.filterColKeys = new Set();
    _narrowPositionsToMetric();
    state.sortDir = (cfg.metrics[state.metric] && cfg.metrics[state.metric].lowerBetter) ? 'asc' : 'desc';
    state.sortBy = state.metric;
    state.minVol = defaultVol(state.metric);
    updateSortBtn(); updatePosButtons(); updateMetricTip(); updateVolCtrl(); updateVolHeader();
    _amRefreshWeekControls();
    updateSortHeaders(); updateCompareBar(); updateFilterBar();
    amUpdateContextLine();
    syncURL(); fetchData();
  });
  posWrap.addEventListener('click', e => {
    const b = e.target.closest('[data-pos]');
    if (!b || b.disabled) return;
    // No All chip (Rankings template): toggle membership; several
    // positions can be on at once (RB + WR), and turning the last one
    // off returns to All (no chip selected = every position shows).
    const cur = _posList();
    const i = cur.indexOf(b.dataset.pos);
    if (i >= 0) cur.splice(i, 1); else cur.push(b.dataset.pos);
    _setPositions(cur);
    state.page = 0;
    updatePosButtons(); syncURL(); render();
  });
  // ── Player search: the bar icon expands into a plain name filter ──────
  // Geometry mirrors the top nav search: the shared .nav-search-inner
  // sits collapsed as a 36px icon box in .am-cmd-actions and widens
  // under :focus-within, growing leftward out of the icon while the
  // other bar buttons stay pinned right. The behaviour is this page's
  // own filter, unchanged from the old in-flow input: typing sets
  // state.search and render() substring-filters the leaderboard's rows
  // by name, live. There is no results dropdown, no pick-a-result step,
  // and no player payload fetch. Collapsing (blur / Escape) keeps the
  // text and the filter, as the old in-flow input's value persisted.
  // The What-changed mover chips and the ?search= deep link drive the
  // same state.search.
  function _amSyncSearchClear() {
    if (searchClear) searchClear.style.display = (searchEl && searchEl.value) ? 'block' : 'none';
  }
  const searchInner = document.getElementById('amSearchInner');
  if (searchInner && searchEl) {
    // Click anywhere on the collapsed box expands and focuses the input.
    searchInner.addEventListener('click', () => {
      if (document.activeElement !== searchEl) searchEl.focus();
    });
  }
  if (searchEl) {
    searchEl.addEventListener('input', () => {
      state.search = searchEl.value.trim(); state.page = 0; _amSyncSearchClear(); render();
    });
    searchEl.addEventListener('keydown', e => {
      if (e.key === 'Escape') searchEl.blur();
    });
    _amSyncSearchClear();
  }
  if (searchClear) {
    searchClear.addEventListener('click', () => {
      if (!searchEl) return;
      searchEl.value = '';
      state.search = '';
      state.page = 0;
      _amSyncSearchClear();
      render();
      searchEl.focus();
    });
  }
  sortBtn.addEventListener('click', () => {
    state.sortBy = state.metric;
    state.sortDir = state.sortDir === 'desc' ? 'asc' : 'desc'; state.page = 0;
    updateSortBtn(); updateSortHeaders(); amUpdateContextLine(); _persistAmView(); render();
  });
  function syncSeasonBtn() {
    const label = document.getElementById('amSeasonBtnLabel');
    if (label) label.textContent = amSeasonLabel(amSelectedSeasons());
  }
  function syncCombineToggle() {
    const wrap = document.getElementById('amCombineToggle');
    if (!wrap) return;
    const multi = amIsMultiSeason();
    wrap.style.display = multi ? '' : 'none';
    wrap.querySelectorAll('[data-combine]').forEach(function(b) {
      const on = (b.getAttribute('data-combine') === '1') === !!state.combine;
      b.classList.toggle('active', on);
    });
  }
  function syncMultiSeasonUI() {
    const multi = amIsMultiSeason();
    const weekCtrl = document.getElementById('amWeekCtrl');
    if (weekCtrl) weekCtrl.style.display = multi ? 'none' : '';
    // The quick ranges live on the up-front strip now, outside #amWeekCtrl;
    // week filtering is single-season only, so hide them there too.
    const stripWeeks = document.getElementById('amStripWeeks');
    if (stripWeeks) stripWeeks.style.display = multi ? 'none' : '';
    const seasonHdr = document.getElementById('amSeasonColHdr');
    if (seasonHdr) seasonHdr.style.display = amIsEachYear() ? '' : 'none';
    if (multi) {
      state.weekRange = '';
      state.weekStart = null;
      state.weekEnd = null;
      _amSyncQuickChips('');
    }
    syncCombineToggle();
    syncSeasonBtn();
  }
  function applySeasonSelection(years) {
    const allowed = new Set((cfg.seasons || []).map(Number));
    const next = (years || []).map(Number).filter(function(y) { return allowed.has(y); });
    next.sort(function(a, b) { return b - a; });
    if (!next.length && cfg.seasons && cfg.seasons.length) next.push(Number(cfg.seasons[0]));
    state.season = next.join(',');
    if (seasonSel && next.length) seasonSel.value = String(next[0]);
    syncMultiSeasonUI();
    _amRefreshWeekControls(true);
    state.page = 0;
    syncURL();
    amUpdateContextLine(); amRefreshFilterBadge();
    fetchData();
    _loadMovers();
  }
  function fillSeasonMenu() {
    const menu = document.getElementById('amSeasonMenu');
    if (!menu) return;
    const selected = new Set(amSelectedSeasons());
    const years = cfg.seasons || [];
    let html = '<div class="am-season-opt-hint">Pick any years that have data. Then choose Each year (one row per season) or Combine (one row per player).</div>';
    years.forEach(function(yr) {
      const on = selected.has(Number(yr));
      html += '<label class="am-season-opt">'
        + '<input type="checkbox" value="' + yr + '"' + (on ? ' checked' : '') + '>'
        + yr + '</label>';
    });
    menu.innerHTML = html;
    menu.querySelectorAll('input[type="checkbox"]').forEach(function(box) {
      box.addEventListener('change', function() {
        const picked = [];
        menu.querySelectorAll('input[type="checkbox"]:checked').forEach(function(el) {
          picked.push(Number(el.value));
        });
        if (!picked.length) {
          box.checked = true;
          return;
        }
        applySeasonSelection(picked);
      });
    });
  }
  // ── Up-front filter strip: relocate the Season multi-select, the ──────
  // week-range quick options, and the Min control out of the filter sheet
  // onto the main bar. The nodes themselves move, so every existing ID,
  // listener, and state binding rides along; the sheet keeps the week drag
  // bar, the Each year/Combine toggle, and the remaining filters.
  (function amRelocateFilterStrip() {
    const seasonHost = document.getElementById('amStripSeason');
    const weekHost = document.getElementById('amStripWeeks');
    const minHost = document.getElementById('amStripMin');
    if (seasonHost && seasonCtrl) seasonHost.appendChild(seasonCtrl);
    const qr = document.getElementById('amQuickRanges');
    if (weekHost && qr) weekHost.appendChild(qr);
    if (minHost && gamesCtrl) minHost.appendChild(gamesCtrl);
  })();
  (function initSeasonPicker() {
    const btn = document.getElementById('amSeasonBtn');
    const menu = document.getElementById('amSeasonMenu');
    if (!btn || !menu) return;
    fillSeasonMenu();
    syncSeasonBtn();
    syncMultiSeasonUI();
    // The strip scrolls sideways, which would clip the season dropdown;
    // while the menu is open the strip lets it overflow visibly instead.
    const strip = document.getElementById('amFilterStrip');
    const syncStripOverflow = function() {
      if (strip) strip.classList.toggle('am-menu-open', menu.style.display !== 'none');
    };
    btn.addEventListener('click', function(e) {
      e.stopPropagation();
      const open = menu.style.display !== 'none';
      menu.style.display = open ? 'none' : '';
      btn.setAttribute('aria-expanded', open ? 'false' : 'true');
      if (!open) fillSeasonMenu();
      syncStripOverflow();
    });
    document.addEventListener('click', function(e) {
      if (menu.style.display === 'none') return;
      if (e.target.closest && e.target.closest('#amSeasonMulti')) return;
      menu.style.display = 'none';
      btn.setAttribute('aria-expanded', 'false');
      syncStripOverflow();
    });
  })();
  if (seasonSel) {
    seasonSel.addEventListener('change', () => { applySeasonSelection([seasonSel.value]); });
  }
  const combineWrap = document.getElementById('amCombineToggle');
  if (combineWrap) {
    combineWrap.addEventListener('click', function(e) {
      const btn = e.target.closest('[data-combine]');
      if (!btn) return;
      const next = btn.getAttribute('data-combine') === '1';
      if (!!state.combine === next) return;
      state.combine = next;
      state.page = 0;
      syncMultiSeasonUI();
      syncURL();
      amUpdateContextLine(); amRefreshFilterBadge();
      fetchData();
    });
  }
  if (teamSel) {
    teamSel.addEventListener('change', () => { state.team = teamSel.value || ''; state.page = 0; syncURL(); amUpdateContextLine(); amRefreshFilterBadge(); render(); });
  }
  if (minGamesSel) {
    minGamesSel.addEventListener('change', () => { state.minVol = minGamesSel.value || ''; state.page = 0; syncURL(); amUpdateContextLine(); amRefreshFilterBadge(); fetchData(); });
  }
  // Week-range helpers are provided by static/week_range.js, loaded before this page script.
  const amWkBarHost = document.getElementById('amWkBarHost');
  function _amSyncQuickChips(key) {
    document.querySelectorAll('#amQuickRanges .am-qr').forEach(function(b) {
      b.classList.toggle('active', (b.getAttribute('data-range') || '') === key);
    });
  }
  function _amBuildWkBar(selWs, selWe) {
    if (!amWkBarHost) return;
    const weeks = availableWeeks();
    if (!weeks.length) { amWkBarHost.innerHTML = ''; return; }
    const minW = weeks[0], maxW = weeks[weeks.length - 1];
    amWkBarHost.innerHTML = _wkBarBuild('amWkBar', minW, maxW, selWs, selWe, weeks);
    _wkBarInit('amWkBar', function(ws, we) {
      // A direct interaction is always an explicit week filter, even when the
      // season currently contains only one populated week (minW === maxW).
      // Only the Season quick button clears week_start/week_end.
      state.weekRange = 'custom';
      state.weekStart = ws; state.weekEnd = we;
      state.minVol = ''; if (minGamesSel) minGamesSel.value = '';
      updateVolCtrl(); _amSyncQuickChips('custom');
      state.page = 0; syncURL(); amUpdateContextLine(); amRefreshFilterBadge(); fetchData();
    });
  }
  function _amRefreshWeekControls(resetInvalid) {
    const capable = isMetricWeeklyCapable(), weeks = availableWeeks();
    const controls = document.getElementById('amWeekCtrl');
    if (controls) controls.classList.toggle('am-week-disabled', !capable);
    document.querySelectorAll('#amQuickRanges .am-qr').forEach(function(b){ b.disabled = !capable; });
    if (!capable) { if (amWkBarHost) amWkBarHost.innerHTML = ''; updateWeekNote(false, false); return; }
    const lo=weeks[0], hi=weeks[weeks.length-1];
    if (!weeks.length) return;
    if (resetInvalid && state.weekRange === 'custom' && (state.weekStart < lo || state.weekEnd > hi)) {
      state.weekRange=''; state.weekStart=null; state.weekEnd=null;
    }
    const r=resolveWeekRange(); _amSyncQuickChips(state.weekRange || '');
    _amBuildWkBar(r.ws == null ? lo : r.ws, r.we == null ? hi : r.we);
    updateWeekNote(false, true);
  }
  const initialWs = Number(_initParams.get('week_start'));
  const initialWe = Number(_initParams.get('week_end'));
  if (_initParams.has('week_start') && _initParams.has('week_end') && Number.isFinite(initialWs) && Number.isFinite(initialWe)) {
    state.weekRange='custom'; state.weekStart=Math.min(initialWs,initialWe); state.weekEnd=Math.max(initialWs,initialWe);
  }
  _amRefreshWeekControls(true);
  amRenderActiveChips();
  const quickWrap = document.getElementById('amQuickRanges');
  if (quickWrap) quickWrap.addEventListener('click', function(e) {
    const btn=e.target.closest('.am-qr'); if(!btn || btn.disabled)return;
    const key=btn.getAttribute('data-range')||'';
    state.weekRange=key; state.weekStart=null; state.weekEnd=null; state.minVol='';
    if(minGamesSel)minGamesSel.value=''; updateVolCtrl(); _amSyncQuickChips(key);
    const weeks=availableWeeks(),r=resolveWeekRange();
    _amBuildWkBar(r.ws == null ? weeks[0] : r.ws, r.we == null ? weeks[weeks.length-1] : r.we);
    state.page=0; syncURL(); amUpdateContextLine(); amRefreshFilterBadge(); fetchData();
  });
  // CSV export of the current filtered/sorted view (all pages, not just the
  // visible one). Columns: identity + primary metric + any added metrics.
  const exportBtn = document.getElementById('amExportBtn');
  if (exportBtn) {
    exportBtn.addEventListener('click', function() {
      const rows = state._exportRows || [];
      if (!rows.length) return;
      const metricLbl = _mLabel(state.metric);
      const extraKeys = state.extraMetrics.filter(k => state.extraData[k]);
      const sampleCols = contextColsFor();
      const head = ['Player', 'Team', 'Pos', 'Age', 'Exp', 'Games']
        .concat(sampleCols.map(c => c.title))
        .concat([metricLbl])
        .concat(extraKeys.map(k => _mLabel(k)));
      if (amIsEachYear()) head.splice(1, 0, 'Year');
      const esc = function(v) {
        if (v == null) return '';
        v = String(v);
        return /[",\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v;
      };
      const lines = [head.map(esc).join(',')];
      rows.forEach(function(r) {
        const line = [
          r.name || '', r.team || '', r.position || '',
          r.age != null ? r.age : '', r.years_exp != null ? r.years_exp : '',
          r.games != null ? r.games : '',
        ].concat(sampleCols.map(c => schemaValue(c, r) ?? '')).concat([
          r.value != null ? r.value : ''
        ]).concat(extraKeys.map(function(k) {
          const v = state.extraData[k].byId[amRowKey(r)];
          return v != null ? v : '';
        }));
        if (amIsEachYear()) line.splice(1, 0, r.season != null ? r.season : '');
        lines.push(line.map(esc).join(','));
      });
      const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8' });
      const rangeTag = state.weekRange ? '_' + state.weekRange : '';
      const fname = 'metrics_' + state.metric + '_' + (state.season || 'season') + rangeTag + '.csv';
      if (window.navigator && window.navigator.msSaveOrOpenBlob) {
        window.navigator.msSaveOrOpenBlob(blob, fname);
        return;
      }
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = fname;
      a.rel = 'noopener';
      a.target = '_self';           // download, never a new tab
      a.style.display = 'none';
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(function() { URL.revokeObjectURL(url); }, 4000);
    });
  }
  if (rosterChk) {
    rosterChk.addEventListener('change', () => { state.rosterOnly = rosterChk.checked; state.page = 0; amRefreshFilterBadge(); render(); });
  }
  // ── Command bar: filter sheet, search row, overflow menu, badge, context ──
  // One toggle for the filter sheet (bottom sheet on mobile, anchored panel
  // on desktop). `open` forces a direction; omitted it toggles.
  function amToggleSheet(open) {
    const sheet = document.getElementById('amFilterSheet');
    const backdrop = document.getElementById('amSheetBackdrop');
    const toggle = document.getElementById('amFilterToggle');
    const ctx = document.getElementById('amContextLine');
    if (!sheet) return;
    const willOpen = (typeof open === 'boolean') ? open : sheet.hidden;
    sheet.hidden = !willOpen;
    if (backdrop) backdrop.hidden = !willOpen;
    if (toggle) toggle.setAttribute('aria-expanded', String(willOpen));
    if (ctx) ctx.setAttribute('aria-expanded', String(willOpen));
  }
  // Context line: "2026 · Weeks 1-4 · All teams · High → Low". Taps open sheet.
  function amUpdateContextLine() {
    const el = document.getElementById('amContextLineText');
    if (!el) return;
    const parts = [amSeasonLabel(amSelectedSeasons())];
    let weekLbl = 'Season';
    if (state.weekRange === 'last2') weekLbl = 'Last 2 games · per player';
    else if (state.weekRange === 'last4') weekLbl = 'Last 4 games · per player';
    else {
      const r = resolveWeekRange();
      if (r.ws != null && r.we != null) weekLbl = 'Weeks ' + r.ws + '-' + r.we;
    }
    parts.push(weekLbl);
    parts.push(state.team || 'All teams');
    parts.push(state.sortDir === 'desc' ? 'High \u2192 Low' : 'Low \u2192 High');
    el.textContent = parts.join(' \u00b7 ');
  }
  // Badge on the filter icon: count of non-default filter states.
  function amRefreshFilterBadge() {
    const badge = document.getElementById('amFilterBadge');
    if (!badge) return;
    let n = 0;
    const seasons = amSelectedSeasons();
    const defSeason = (cfg.seasons && cfg.seasons.length) ? String(cfg.seasons[0]) : '';
    if (seasons.length > 1 || (seasons.length === 1 && defSeason && String(seasons[0]) !== defSeason)) n++;
    if (state.weekRange && state.weekRange !== '') n++;
    if (state.team) n++;
    if (state.minVol) n++;
    if (state.ageMin || state.ageMax) n++;
    if (state.comboFilters && state.comboFilters.length) n += state.comboFilters.length;
    if (state.showTrends) n++;
    if (state.rosterOnly) n++;
    if (n > 0) { badge.textContent = String(n); badge.hidden = false; }
    else { badge.hidden = true; }
    // The chips row under the strip mirrors the same non-default states.
    amRenderActiveChips();
  }
  // ── Active-filter chips ────────────────────────────────────────────────
  // One boxy chip per active non-default filter, under the up-front strip.
  // A chip's × resets just that filter to its default; tapping the chip
  // body opens a small popover editor, pre-filled, that updates the filter
  // in place. Custom metric filters edit here too; the + Filter form in
  // the sheet remains how new ones are added.
  function _amMinUnitWord() {
    const unit = (volLabel && volLabel.textContent || 'Min').trim();
    const m = /^Min\s+(.+)$/i.exec(unit);
    return m ? m[1].charAt(0).toLowerCase() + m[1].slice(1) : '';
  }
  function _amMinChipLabel() {
    const w = _amMinUnitWord();
    return w ? ('Min ' + state.minVol + ' ' + w) : ('Min ' + state.minVol);
  }
  function _amWeekChipLabel() {
    if (state.weekRange === 'last2') return 'Last 2 games';
    if (state.weekRange === 'last4') return 'Last 4 games';
    if (state.weekRange === 'last8') return 'Last 8 weeks';
    if (state.weekRange === 'last12') return 'Last 12 weeks';
    const r = resolveWeekRange();
    if (r.ws != null && r.we != null) return 'Weeks ' + r.ws + '-' + r.we;
    return 'Week range';
  }
  function _amCustomChipLabel(f) {
    const lbl = f.key === 'primary' ? _mLabel(state.metric)
      : f.key === 'age' ? 'Age'
      : f.key === 'exp' ? 'Years Exp'
      : _mLabel(f.key);
    return lbl + ' ' + (f.op === 'gte' ? '≥' : '≤') + ' ' + f.val;
  }
  function amActiveFilterChips() {
    const chips = [];
    const seasons = amSelectedSeasons();
    const def = (cfg.seasons && cfg.seasons.length) ? Number(cfg.seasons[0]) : null;
    if (seasons.length && !(seasons.length === 1 && def != null && seasons[0] === def)) {
      chips.push({ kind: 'season', label: amSeasonLabel(seasons) + (seasons.length > 1 ? ' seasons' : '') });
    }
    if (state.weekRange) chips.push({ kind: 'weeks', label: _amWeekChipLabel() });
    if (state.minVol) chips.push({ kind: 'min', label: _amMinChipLabel() });
    if (state.team) chips.push({ kind: 'team', label: 'Team ' + state.team });
    if (state.ageMin || state.ageMax) {
      const lbl = (state.ageMin && state.ageMax) ? ('Age ' + state.ageMin + '-' + state.ageMax)
        : state.ageMin ? ('Age ≥ ' + state.ageMin) : ('Age ≤ ' + state.ageMax);
      chips.push({ kind: 'age', label: lbl });
    }
    if (state.rosterOnly) chips.push({ kind: 'roster', label: 'My roster only' });
    (state.comboFilters || []).forEach(function(f, i) {
      chips.push({ kind: 'custom', index: i, label: _amCustomChipLabel(f) });
    });
    return chips;
  }
  function amRenderActiveChips() {
    const wrap = document.getElementById('amActiveWrap');
    const row = document.getElementById('amActiveChips');
    if (!wrap || !row) return;
    const chips = amActiveFilterChips();
    if (!chips.length) {
      wrap.style.display = 'none';
      row.innerHTML = '';
      amCloseChipEditor();
      return;
    }
    wrap.style.display = '';
    row.innerHTML = chips.map(function(c) {
      return '<button type="button" class="am-active-chip" data-kind="' + c.kind + '"'
        + (c.index != null ? ' data-idx="' + c.index + '"' : '')
        + ' title="Tap to edit">' + _amEsc(c.label)
        + '<span class="am-active-chip-x" aria-hidden="true">×</span></button>';
    }).join('') + '<button type="button" class="am-active-clear" id="amActiveClearAll">Clear all</button>';
  }
  // Shared tail for chip-driven changes: same setters the controls use.
  function _amAfterFilterChange(fetch) {
    state.page = 0;
    syncURL(); amUpdateContextLine(); amRefreshFilterBadge();
    if (fetch) fetchData(); else render();
  }
  function amResetWeekRange() {
    state.weekRange = ''; state.weekStart = null; state.weekEnd = null;
    state.minVol = ''; if (minGamesSel) minGamesSel.value = '';
    updateVolCtrl(); _amSyncQuickChips('');
    const weeks = availableWeeks(), r = resolveWeekRange();
    _amBuildWkBar(r.ws == null ? (weeks[0] || 1) : r.ws,
                  r.we == null ? (weeks[weeks.length - 1] || 18) : r.we);
  }
  function _amClearCustomFilters() {
    (state.comboFilters || []).forEach(function(f) {
      if (f.key !== 'primary' && f.key !== 'age' && f.key !== 'exp'
          && state.filterColKeys && state.filterColKeys.has(f.key)
          && !state.extraMetrics.includes(f.key)) {
        state.filterColKeys.delete(f.key);
        delete state.extraData[f.key];
        delete state.extraPrevData[f.key];
      }
    });
    state.comboFilters = [];
    syncFilterCols();
    updateFilterBar();
  }
  function amResetFilterChip(kind, idx) {
    amCloseChipEditor();
    if (kind === 'season') {
      if (cfg.seasons && cfg.seasons.length) applySeasonSelection([Number(cfg.seasons[0])]);
      return;
    }
    if (kind === 'weeks') { amResetWeekRange(); _amAfterFilterChange(true); return; }
    if (kind === 'min') {
      state.minVol = ''; if (minGamesSel) minGamesSel.value = '';
      _amAfterFilterChange(true); return;
    }
    if (kind === 'team') {
      state.team = ''; if (teamSel) teamSel.value = '';
      _amAfterFilterChange(false); return;
    }
    if (kind === 'age') {
      state.ageMin = ''; state.ageMax = '';
      const a = document.getElementById('amAgeMin'), b = document.getElementById('amAgeMax');
      if (a) a.value = ''; if (b) b.value = '';
      _amAfterFilterChange(false); return;
    }
    if (kind === 'roster') {
      state.rosterOnly = false; if (rosterChk) rosterChk.checked = false;
      _amAfterFilterChange(false); return;
    }
    if (kind === 'custom' && idx != null) amRemoveFilter(idx);
  }
  function amClearAllFilters() {
    amCloseChipEditor();
    const def = (cfg.seasons && cfg.seasons.length) ? Number(cfg.seasons[0]) : null;
    const seasons = amSelectedSeasons();
    const seasonReset = def != null && !(seasons.length === 1 && seasons[0] === def);
    state.weekRange = ''; state.weekStart = null; state.weekEnd = null;
    state.minVol = ''; if (minGamesSel) minGamesSel.value = '';
    state.team = ''; if (teamSel) teamSel.value = '';
    state.ageMin = ''; state.ageMax = '';
    const a = document.getElementById('amAgeMin'), b = document.getElementById('amAgeMax');
    if (a) a.value = ''; if (b) b.value = '';
    state.rosterOnly = false; if (rosterChk) rosterChk.checked = false;
    _amClearCustomFilters();
    updateVolCtrl(); _amSyncQuickChips('');
    // Applying the default season refetches and refreshes everything else.
    if (seasonReset) { applySeasonSelection([def]); return; }
    _amAfterFilterChange(true);
  }
  // ── Chip popover editor ────────────────────────────────────────────────
  // (_amEditorChip itself is declared up with state; see the note there.)
  function amCloseChipEditor() {
    const ed = document.getElementById('amChipEditor');
    if (ed) { ed.hidden = true; ed.innerHTML = ''; }
    _amEditorChip = null;
  }
  function amOpenChipEditor(chipEl, kind, idx) {
    const ed = document.getElementById('amChipEditor');
    if (!ed || !chipEl) return;
    const myIdx = idx == null ? -1 : idx;
    if (_amEditorChip && _amEditorChip.kind === kind && _amEditorChip.index === myIdx && !ed.hidden) {
      amCloseChipEditor();
      return;
    }
    _amEditorChip = { kind: kind, index: myIdx };
    const field = function(label, inner) {
      return '<label class="am-chip-editor-field"><span>' + label + '</span>' + inner + '</label>';
    };
    let body = '';
    if (kind === 'min') {
      body = field((volLabel && volLabel.textContent) || 'Min',
        '<select id="amEdMin" class="am-select">' + (minGamesSel ? minGamesSel.innerHTML : '<option value="">Any</option>') + '</select>');
    } else if (kind === 'weeks') {
      const opt = function(v, lbl) {
        return '<option value="' + v + '"' + (state.weekRange === v ? ' selected' : '') + '>' + lbl + '</option>';
      };
      body = field('Week range', '<select id="amEdWeeks" class="am-select">'
        + opt('', 'Full season') + opt('last2', 'Last 2 games') + opt('last4', 'Last 4 games')
        + opt('last8', 'Last 8') + opt('last12', 'Last 12')
        + (state.weekRange === 'custom' ? opt('custom', _amWeekChipLabel()) : '')
        + '</select>')
        + '<p class="am-chip-editor-note">Drag exact weeks in Filters.</p>';
    } else if (kind === 'team') {
      body = field('Team', '<select id="amEdTeam" class="am-select">'
        + (teamSel ? teamSel.innerHTML : '<option value="">All Teams</option>') + '</select>');
    } else if (kind === 'age') {
      body = '<div class="am-chip-editor-row">'
        + field('Age min', '<input type="number" id="amEdAgeMin" class="am-age-input" min="18" max="45" value="' + _amEsc(state.ageMin) + '">')
        + field('Age max', '<input type="number" id="amEdAgeMax" class="am-age-input" min="18" max="45" value="' + _amEsc(state.ageMax) + '">')
        + '</div>';
    } else if (kind === 'roster') {
      body = '<label class="am-chip-editor-check"><input type="checkbox" id="amEdRoster"'
        + (state.rosterOnly ? ' checked' : '') + '> My roster only</label>';
    } else if (kind === 'season') {
      const sel = new Set(amSelectedSeasons());
      body = '<div class="am-chip-editor-field"><span>Seasons</span><div class="am-chip-editor-seasons">'
        + (cfg.seasons || []).map(function(y) {
            return '<label class="am-chip-editor-check"><input type="checkbox" class="amEdSeason" value="' + y + '"'
              + (sel.has(Number(y)) ? ' checked' : '') + '> ' + y + '</label>';
          }).join('') + '</div></div>';
    } else if (kind === 'custom') {
      const keySel = document.getElementById('amFilterKey');
      body = '<div class="am-chip-editor-row">'
        + field('Metric', '<select id="amEdKey" class="am-select">' + (keySel ? keySel.innerHTML : '') + '</select>')
        + field('Op', '<select id="amEdOp" class="am-select"><option value="gte">≥</option><option value="lte">≤</option></select>')
        + field('Value', '<input type="number" id="amEdVal" class="am-age-input" value="">')
        + '</div>';
    }
    ed.innerHTML = body + '<div class="am-chip-editor-actions">'
      + '<button type="button" class="am-chip-editor-cancel" id="amEdCancel">Cancel</button>'
      + '<button type="button" class="am-chip-editor-apply" id="amEdApply">Apply</button></div>';
    ed.hidden = false;
    if (kind === 'min') { const s = document.getElementById('amEdMin'); if (s) s.value = state.minVol || ''; }
    if (kind === 'team') { const s = document.getElementById('amEdTeam'); if (s) s.value = state.team || ''; }
    if (kind === 'custom') {
      const f = state.comboFilters[idx] || {};
      const k = document.getElementById('amEdKey'); if (k) k.value = f.key || 'primary';
      const o = document.getElementById('amEdOp'); if (o) o.value = f.op || 'gte';
      const v = document.getElementById('amEdVal'); if (v) v.value = f.val != null ? f.val : '';
    }
    // Anchor the popover under the tapped chip, kept inside the wrap.
    const wrap = document.getElementById('amActiveWrap');
    if (wrap) {
      const maxLeft = Math.max(0, wrap.clientWidth - 264);
      ed.style.left = Math.min(chipEl.offsetLeft, maxLeft) + 'px';
    }
    document.getElementById('amEdCancel').addEventListener('click', amCloseChipEditor);
    document.getElementById('amEdApply').addEventListener('click', function() { amApplyChipEditor(kind, idx); });
  }
  function amApplyChipEditor(kind, idx) {
    if (kind === 'min') {
      const s = document.getElementById('amEdMin');
      state.minVol = s ? (s.value || '') : '';
      if (minGamesSel) minGamesSel.value = state.minVol;
      amCloseChipEditor(); _amAfterFilterChange(true); return;
    }
    if (kind === 'weeks') {
      const s = document.getElementById('amEdWeeks');
      const v = s ? s.value : '';
      amCloseChipEditor();
      if (v === 'custom') return; // keep the dragged range as-is
      if (!v) { amResetWeekRange(); _amAfterFilterChange(true); return; }
      state.weekRange = v; state.weekStart = null; state.weekEnd = null;
      state.minVol = ''; if (minGamesSel) minGamesSel.value = '';
      updateVolCtrl(); _amSyncQuickChips(v);
      const weeks = availableWeeks(), r = resolveWeekRange();
      _amBuildWkBar(r.ws == null ? (weeks[0] || 1) : r.ws,
                    r.we == null ? (weeks[weeks.length - 1] || 18) : r.we);
      _amAfterFilterChange(true); return;
    }
    if (kind === 'team') {
      const s = document.getElementById('amEdTeam');
      state.team = s ? (s.value || '') : '';
      if (teamSel) teamSel.value = state.team;
      amCloseChipEditor(); _amAfterFilterChange(false); return;
    }
    if (kind === 'age') {
      const a = document.getElementById('amEdAgeMin'), b = document.getElementById('amEdAgeMax');
      state.ageMin = a ? (a.value || '') : ''; state.ageMax = b ? (b.value || '') : '';
      const sa = document.getElementById('amAgeMin'), sb = document.getElementById('amAgeMax');
      if (sa) sa.value = state.ageMin; if (sb) sb.value = state.ageMax;
      amCloseChipEditor(); _amAfterFilterChange(false); return;
    }
    if (kind === 'roster') {
      const c = document.getElementById('amEdRoster');
      state.rosterOnly = !!(c && c.checked);
      if (rosterChk) rosterChk.checked = state.rosterOnly;
      amCloseChipEditor(); _amAfterFilterChange(false); return;
    }
    if (kind === 'season') {
      const ed = document.getElementById('amChipEditor');
      const picked = [];
      if (ed) ed.querySelectorAll('.amEdSeason:checked').forEach(function(el) { picked.push(Number(el.value)); });
      amCloseChipEditor();
      if (picked.length) applySeasonSelection(picked);
      return;
    }
    if (kind === 'custom') {
      const k = document.getElementById('amEdKey'), o = document.getElementById('amEdOp'), v = document.getElementById('amEdVal');
      if (!k || !o || !v || !v.value.trim() || !state.comboFilters[idx]) { amCloseChipEditor(); return; }
      const old = state.comboFilters[idx];
      const nf = { key: k.value, op: o.value, val: v.value.trim() };
      state.comboFilters[idx] = nf;
      // Filter-column bookkeeping mirrors amRemoveFilter plus the add form.
      if (old.key !== nf.key && old.key !== 'primary' && old.key !== 'age' && old.key !== 'exp'
          && state.filterColKeys && state.filterColKeys.has(old.key)
          && !state.comboFilters.some(function(f) { return f.key === old.key; })
          && !state.extraMetrics.includes(old.key)) {
        state.filterColKeys.delete(old.key);
        delete state.extraData[old.key];
        delete state.extraPrevData[old.key];
      }
      if (nf.key !== 'primary' && nf.key !== 'age' && nf.key !== 'exp' && cfg.metrics[nf.key]
          && state.filterColKeys && !state.filterColKeys.has(nf.key)
          && !state.extraMetrics.includes(nf.key)) {
        state.filterColKeys.add(nf.key);
        fetchExtraData(nf.key);
      }
      syncFilterCols();
      amCloseChipEditor();
      updateFilterBar();
      state.page = 0;
      amRefreshFilterBadge();
      render();
      return;
    }
    amCloseChipEditor();
  }
  // ── Honest empty state ─────────────────────────────────────────────────
  // When filters (not missing data) emptied the board, name the active
  // constraints and offer one-tap ways to loosen them.
  function _amLowerMinOption() {
    if (!minGamesSel) return null;
    const opts = Array.from(minGamesSel.options).map(function(o) { return o.value; }).filter(Boolean);
    const i = opts.indexOf(String(state.minVol));
    if (i > 0) return opts[i - 1];
    if (i === 0) return '';
    return opts.length ? opts[opts.length - 1] : '';
  }
  function amRenderFilterEmpty(el) {
    const parts = amActiveFilterChips().map(function(c) { return c.label; });
    const pl = _posList();
    if (pl.length) parts.push(pl.join('/'));
    let actions = '';
    if (state.minVol) {
      const lower = _amLowerMinOption();
      const w = _amMinUnitWord();
      actions += '<button type="button" class="am-empty-relax" data-relax="min" data-lower="'
        + _amEsc(lower == null ? '' : lower) + '">'
        + (lower ? ('Lower Min to ' + _amEsc(lower) + (w ? ' ' + _amEsc(w) : '')) : 'Clear Min filter')
        + '</button>';
    }
    if (state.weekRange) {
      actions += '<button type="button" class="am-empty-relax" data-relax="weeks">Use full season</button>';
    }
    if (state.comboFilters && state.comboFilters.length) {
      actions += '<button type="button" class="am-empty-relax" data-relax="custom">Clear custom filters</button>';
    }
    el.innerHTML = '<div class="empty-state">'
      + '<p class="empty-state-title">No players pass these filters</p>'
      + '<p class="empty-state-msg">' + _amEsc(parts.join(' · ')) + '</p>'
      + (actions ? '<div class="am-empty-actions">' + actions + '</div>' : '')
      + '</div>';
  }
  (function initActiveChips() {
    const row = document.getElementById('amActiveChips');
    if (row) {
      row.addEventListener('click', function(e) {
        if (e.target.closest && e.target.closest('#amActiveClearAll')) { amClearAllFilters(); return; }
        const chip = e.target.closest ? e.target.closest('.am-active-chip') : null;
        if (!chip) return;
        const kind = chip.getAttribute('data-kind');
        const idx = chip.hasAttribute('data-idx') ? Number(chip.getAttribute('data-idx')) : null;
        if (e.target.closest('.am-active-chip-x')) { amResetFilterChip(kind, idx); return; }
        amOpenChipEditor(chip, kind, idx);
      });
    }
    document.addEventListener('click', function(e) {
      const ed = document.getElementById('amChipEditor');
      if (!ed || ed.hidden) return;
      if (e.target.closest && (e.target.closest('#amChipEditor') || e.target.closest('.am-active-chip'))) return;
      amCloseChipEditor();
    });
    document.addEventListener('keydown', function(e) {
      if (e.key === 'Escape') amCloseChipEditor();
    });
    // Relax actions in the honest empty state (delegated: the empty
    // container's children are replaced on every render).
    if (empty) {
      empty.addEventListener('click', function(e) {
        const btn = e.target.closest ? e.target.closest('[data-relax]') : null;
        if (!btn) return;
        const mode = btn.getAttribute('data-relax');
        if (mode === 'min') {
          const lower = btn.getAttribute('data-lower') || '';
          state.minVol = lower; if (minGamesSel) minGamesSel.value = lower;
          _amAfterFilterChange(true);
        } else if (mode === 'weeks') {
          amResetWeekRange(); _amAfterFilterChange(true);
        } else if (mode === 'custom') {
          _amClearCustomFilters();
          state.page = 0;
          amRefreshFilterBadge();
          render();
        }
      });
    }
  })();
  const filterToggle = document.getElementById('amFilterToggle');
  if (filterToggle) filterToggle.addEventListener('click', () => amToggleSheet());
  const ctxLine = document.getElementById('amContextLine');
  if (ctxLine) ctxLine.addEventListener('click', () => amToggleSheet(true));
  const sheetClose = document.getElementById('amSheetClose');
  if (sheetClose) sheetClose.addEventListener('click', () => amToggleSheet(false));
  // The + Metric wrap and the added-metric compare bar live in the
  // positions-row hosts (rendered there server-side at every width), so
  // adding a comparison metric never needs the filter sheet.
  const sheetBackdrop = document.getElementById('amSheetBackdrop');
  if (sheetBackdrop) sheetBackdrop.addEventListener('click', () => amToggleSheet(false));
  // Overflow menu: Metric Glossary / CSV. Closes on
  // outside tap or Escape.
  const moreToggle = document.getElementById('amMoreToggle');
  const moreMenu = document.getElementById('amMoreMenu');
  function amCloseMoreMenu() {
    if (moreMenu && !moreMenu.hidden) {
      moreMenu.hidden = true;
      if (moreToggle) moreToggle.setAttribute('aria-expanded', 'false');
    }
  }
  if (moreToggle && moreMenu) {
    moreToggle.addEventListener('click', (e) => {
      e.stopPropagation();
      const opening = moreMenu.hidden;
      moreMenu.hidden = !opening;
      moreToggle.setAttribute('aria-expanded', String(opening));
      if (opening) amToggleSheet(false);
    });
    document.addEventListener('click', (e) => {
      if (!moreMenu.hidden && !moreMenu.contains(e.target) && !moreToggle.contains(e.target)) amCloseMoreMenu();
    });
  }
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') { amToggleSheet(false); amCloseMoreMenu(); }
  });
  const trendChk = document.getElementById('amTrendToggle');
  if (trendChk) {
    trendChk.addEventListener('change', () => {
      state.showTrends = trendChk.checked;
      syncTrendHeader();
      if (state.showTrends && (!state.trendsBySeason[trendSeasonKey()] || state.trendsFailed[trendSeasonKey()])) fetchTrends();
      amRefreshFilterBadge();
      render();
    });
  }

  // Age filter inputs.
  const ageMinEl = document.getElementById('amAgeMin');
  const ageMaxEl = document.getElementById('amAgeMax');
  if (ageMinEl) ageMinEl.addEventListener('input', function() { state.ageMin = ageMinEl.value || ''; state.page = 0; amRefreshFilterBadge(); render(); });
  if (ageMaxEl) ageMaxEl.addEventListener('input', function() { state.ageMax = ageMaxEl.value || ''; state.page = 0; amRefreshFilterBadge(); render(); });

  // Combo filter form.
  const addFilterBtn = document.getElementById('amAddFilterBtn');
  const filterForm   = document.getElementById('amFilterForm');
  const filterApply  = document.getElementById('amFilterApply');
  const filterCancel = document.getElementById('amFilterCancel');
  if (addFilterBtn && filterForm) {
    const toggleFilterForm = function() {
      const opening = filterForm.style.display === 'none';
      filterForm.style.display = opening ? '' : 'none';
      // Make sure the filter sheet is open so the form is actually visible.
      if (opening) amToggleSheet(true);
      updateFilterBar();
    };
    addFilterBtn.addEventListener('click', toggleFilterForm);
  }
  if (filterApply) {
    filterApply.addEventListener('click', function() {
      const keyEl = document.getElementById('amFilterKey');
      const opEl  = document.getElementById('amFilterOp');
      const valEl = document.getElementById('amFilterVal');
      if (!keyEl || !opEl || !valEl || !valEl.value.trim()) return;
      const fkey = keyEl.value;
      state.comboFilters.push({ key: fkey, op: opEl.value, val: valEl.value.trim() });
      valEl.value = '';
      if (filterForm) filterForm.style.display = 'none';
      // Auto-add a compact filter column for metric keys that aren't already shown
      if (fkey !== 'primary' && fkey !== 'age' && cfg.metrics[fkey]) {
        if (!state.extraMetrics.includes(fkey) && (!state.filterColKeys || !state.filterColKeys.has(fkey))) {
          if (!state.filterColKeys) state.filterColKeys = new Set();
          state.filterColKeys.add(fkey);
          fetchExtraData(fkey);
          syncFilterCols();
        }
      }
      updateFilterBar();
      state.page = 0;
      render();
    });
  }
  if (filterCancel) {
    filterCancel.addEventListener('click', function() {
      if (filterForm) filterForm.style.display = 'none';
    });
  }

  // Wire column-header sort clicks.
  const _thPlayer = document.querySelector('#amTable thead th.am-player');
  const _thGames  = document.querySelector('#amTable thead th.am-games');
  const _thMetric = document.getElementById('amMetricHeader');
  if (_thPlayer) _thPlayer.addEventListener('click', () => sortByCol('name'));
  if (_thGames)  _thGames.addEventListener('click', () => sortByCol('games'));
  if (_thMetric) _thMetric.addEventListener('click', () => sortByCol(state.metric));

  // Named custom sets use the same local preference convention as pins. Removed
  // metrics are discarded on load; a missing primary makes the saved set
  // unavailable rather than silently substituting another statistic.
  const savedSetEl = document.getElementById('amSavedSet');
  function refreshSavedSets(selected) {
    if (!savedSetEl) return;
    const sets = _loadCustomSets();
    savedSetEl.innerHTML = '<option value="">Custom sets…</option>';
    Object.keys(sets).sort().forEach(function(n) { const o = document.createElement('option'); o.value = n; o.textContent = n; savedSetEl.appendChild(o); });
    if (selected && sets[selected]) savedSetEl.value = selected;
  }
  if (savedSetEl) savedSetEl.addEventListener('change', function() {
    const name = this.value, saved = _validCustomSet(_loadCustomSets()[name]);
    if (!saved) return;
    state.metric = saved.primary; metricSel.value = saved.primary; _syncMetricPickerLabel();
    state.extraMetrics = saved.metrics; state.position = saved.position;
    state.sortBy = saved.primary; state.sortDir = saved.sort; state.minVol = saved.minVol;
    state.comboFilters = []; state.filterColKeys = new Set(); state.page = 0; _activePresetId = null; _showActiveSet(name);
    _updateDecisionUI(null);
    updateSortBtn(); updatePosButtons(); updateMetricTip(); updateVolCtrl(); updateVolHeader();
    updateCompareBar(); syncExtraCols(); updateFilterBar(); _persistAmView(); fetchData();
  });
  const saveSetBtn = document.getElementById('amSaveSetBtn');
  if (saveSetBtn) saveSetBtn.addEventListener('click', function() {
    const current = savedSetEl && savedSetEl.value;
    const name = (window.prompt('Custom set name', current || (_activeSet === 'Custom' ? '' : _activeSet)) || '').trim();
    if (!name) return;
    const sets = _loadCustomSets();
    sets[name] = {primary:state.metric, metrics:state.extraMetrics.slice(), position:state.position, sort:state.sortDir, minVol:state.minVol};
    try { localStorage.setItem(_CUSTOM_SET_KEY, JSON.stringify(sets)); } catch (_) { return; }
    _showActiveSet(name); refreshSavedSets(name);
  });
  const deleteSetBtn = document.getElementById('amDeleteSetBtn');
  if (deleteSetBtn) deleteSetBtn.addEventListener('click', function() {
    const name = savedSetEl && savedSetEl.value; if (!name) return;
    const sets = _loadCustomSets(); delete sets[name];
    try { localStorage.setItem(_CUSTOM_SET_KEY, JSON.stringify(sets)); } catch (_) { return; }
    _showActiveSet('Custom'); refreshSavedSets();
  });
  refreshSavedSets();

  // Restore the persisted working view (see _persistAmView). Explicit URL
  // params are deep links and keep today's behavior: any state-bearing param
  // suppresses the persisted view entirely.
  const _AM_URL_STATE_KEYS = ['preset', 'metric', 'pos', 'season', 'combine', 'minvol', 'team', 'week_start', 'week_end'];
  function _hasAmUrlState() { return _AM_URL_STATE_KEYS.some(function(k) { return _initParams.has(k); }); }
  function _applyAmViewContext(v) {
    // Season goes through the existing selection path so the season menu,
    // week controls, and combine toggle stay in sync.
    if (v.season) {
      const years = v.season.split(',').map(function(s) { return parseInt(s, 10); })
        .filter(function(y) { return Number.isFinite(y); });
      const sorted = years.slice().sort(function(a, b) { return b - a; });
      if (sorted.length && sorted.join(',') !== amSelectedSeasons().join(',')) applySeasonSelection(years);
    }
    if (v.weekRange) {
      state.weekRange = v.weekRange;
      state.weekStart = v.weekRange === 'custom' ? v.weekStart : null;
      state.weekEnd = v.weekRange === 'custom' ? v.weekEnd : null;
      _amRefreshWeekControls(true);
    }
  }
  function _applyAmView(v) {
    // Custom (hand-built) view: apply through the same refresh chain the
    // saved-set loader uses.
    _applyAmViewContext(v);
    state.metric = v.metric; metricSel.value = v.metric; _syncMetricPickerLabel();
    state.extraMetrics = v.extraMetrics.slice();
    state.extraData = {}; state.extraPrevData = {}; state.prevData = {};
    state.comboFilters = []; state.filterColKeys = new Set();
    state.position = v.position;
    _narrowPositionsToMetric();
    state.sortBy = v.sortBy; state.sortDir = v.sortDir;
    state.minVol = defaultVol(state.metric);
    state.page = 0; _activePresetId = null; _showActiveSet('Custom');
    _updateDecisionUI(null);
    updateCompareBar(); syncExtraCols(); updateFilterBar(); amUpdateContextLine();
    fetchData();
  }
  function _restoreAmView() {
    const v = _loadAmView();
    if (!v) return false;
    if (v.preset) {
      // Same PRO rule as the amLastPreset fallback: a free viewer with a
      // stale PRO preset in the view falls through to the default landing.
      if (!cfg.hasPremium && _isProPreset(v.preset)) return false;
      _applyAmViewContext(v);
      amLoadPreset(v.preset);
      // The preset loader forces its own sort; a sort she chose on top of
      // the preset (header click) is part of the view, so re-apply it.
      if (v.sortBy !== state.sortBy || v.sortDir !== state.sortDir) {
        state.sortBy = v.sortBy; state.sortDir = v.sortDir; updateSortHeaders();
      }
      return true;
    }
    _applyAmView(v);
    return true;
  }

  state.minVol = _initParams.get('minvol') || defaultVol(state.metric);
  const _searchInit = _initParams.get('search') || '';
  if (_searchInit && searchEl) {
    searchEl.value = _searchInit;
    state.search = _searchInit;
    if (searchClear) searchClear.style.display = 'block';
  }
  const _presetInit = _initParams.get('preset') || '';
  const _isProPreset = function(id) { return (cfg.proPresets || []).indexOf(id) !== -1; };
  let _presetLoaded = false;
  // PRO presets never auto-load for non-PRO users (?preset= deep links included:
  // amLoadPreset itself opens the paywall for those).
  if (_presetInit && _PRESETS[_presetInit] && (cfg.hasPremium || !_isProPreset(_presetInit))) {
    amLoadPreset(_presetInit); _presetLoaded = true;
  }
  else if (!_hasAmUrlState() && _restoreAmView()) {
    // No deep-link params: restore the persisted working view (preset via
    // amLoadPreset, custom via the saved-set refresh chain).
    _presetLoaded = true;
  }
  else if (!_hasAmUrlState()) {
    // Default landing: the last-used decision view, else Key Metrics
    // (free). Free users with a stale PRO last-preset fall back to 'general'.
    // A state-bearing deep link (?metric= / ?pos= / ?team= / ...) with no
    // ?preset= must NOT be run over by the landing preset: the URL state
    // already seeded `state`, so fall through and let fetchData() below
    // load exactly the staged board.
    let _lastPreset = null;
    try { _lastPreset = localStorage.getItem('amLastPreset'); } catch (e) {}
    let _landing = (_lastPreset && _PRESETS[_lastPreset]) ? _lastPreset : 'key_metrics';
    if (!cfg.hasPremium && _isProPreset(_landing)) _landing = 'general';
    if (_PRESETS[_landing]) { amLoadPreset(_landing); _presetLoaded = true; }
  }
  updateSortBtn(); updatePosButtons(); updateMetricTip(); updateVolCtrl(); updateVolHeader();
  updateSortHeaders(); updateCompareBar(); updateFilterBar(); syncURL();
  amUpdateContextLine();
  if (!_presetLoaded) fetchData();
  loadOwnedRoster(); _loadMovers();

  // Targeted refresh: force the board's own loader past its
  // board-signature guard and re-run it with the live state (metric,
  // seasons, week range, filters, sort and pins all live in `state`
  // and are read, never reset). The command bar is user state, so
  // nothing here swaps DOM outside the table the loader already owns.
  // Settles when the fetch flag clears; the board's Retry state
  // rejects so the refresh falls back instead of claiming success.
  window.brPageRefresh = function() {
    var tbl = document.getElementById('amTable');
    if (!tbl || tbl.isConnected === false) {
      delete window.brPageRefresh;
      return Promise.resolve();
    }
    state._boardSig = null;
    fetchData();
    _loadMovers();
    return new Promise(function(resolve, reject) {
      var started = Date.now();
      var iv = setInterval(function() {
        if (!state.fetching) {
          clearInterval(iv);
          if (document.getElementById('amRetryBtn')) reject(new Error('advanced metrics load failed'));
          else resolve();
        } else if (Date.now() - started > 25000) {
          clearInterval(iv);
          reject(new Error('advanced metrics load timed out'));
        }
      }, 120);
    });
  };
  // Auto-open graph modal when ?graph=1 is in the URL (from a copied graph
  // link), or when ?og=1 (the headless social-preview render mode).
  const _isOgRender = _initParams.get('og') === '1';
  if (_initParams.get('graph') === '1' || _isOgRender) {
    const _gxInit = _initParams.get('gx') || '';
    const _gyInit = _initParams.get('gy') || '';
    const _gzInit = _initParams.get('gz') || '';
    const _gnInit = _initParams.get('gn') || '';
    if (_isOgRender) {
      // Strip page chrome so only the graph fills the 1200x630 capture frame,
      // and force the light theme for a consistent preview.
      document.documentElement.classList.add('og-render');
      document.documentElement.setAttribute('data-theme', 'light');
      _amGraphTheme = 'light';
    }
    window.addEventListener('load', function() {
      window.amOpenGraph();
      setTimeout(function() {
        const xSel = document.getElementById('amGraphX');
        const ySel = document.getElementById('amGraphY');
        const zSel = document.getElementById('amGraphZ');
        const nSel = document.getElementById('amGraphTopN');
        if (_gxInit && xSel) xSel.value = _gxInit;
        if (_gyInit && ySel) ySel.value = _gyInit;
        if (_gzInit && zSel) zSel.value = _gzInit;
        if (_gnInit && nSel) nSel.value = _gnInit;
        // The search-picker labels sync off the select 'change' event (the
        // same event amOpenGraph dispatches for its defaults); a bare
        // .value assignment leaves the picker buttons naming the default
        // metrics while the plot renders the staged ones.
        [xSel, ySel, zSel].forEach(function(s) {
          if (s) s.dispatchEvent(new Event('change'));
        });
        if (_isOgRender) _amGraphTheme = 'light';
        window.amRenderGraph();
      }, 50);
    });
  }

  // Info tooltip: reuse the shared .adv-def-tip (advEnterMetricDef) so the
  // Primary Metric ⓘ bubble matches column-header and player-modal tips.
  const _infoEl = document.getElementById('amMetricInfo');
  if (_infoEl) {
    _infoEl.addEventListener('mouseenter', function(e) {
      if (typeof advEnterMetricDef === 'function') advEnterMetricDef(e);
    });
    _infoEl.addEventListener('mouseleave', function(e) {
      if (typeof advLeaveMetricDef === 'function') advLeaveMetricDef(e);
    });
    _infoEl.addEventListener('click', function(e) {
      if (typeof advShowMetricDef === 'function') advShowMetricDef(e);
    });
    _infoEl.addEventListener('focus', function(e) {
      if (typeof advEnterMetricDef === 'function') advEnterMetricDef(e);
    });
    _infoEl.addEventListener('blur', function(e) {
      if (typeof advLeaveMetricDef === 'function') advLeaveMetricDef(e);
    });
  }

  // Field-averages one-liner toggle (mobile rework): tap to expand the grid.
  // The open state persists across re-renders via window.__amAvgOpen.
  const _avgToggle = document.getElementById('amAvgToggle');
  if (_avgToggle) {
    _avgToggle.addEventListener('click', function() {
      window.__amAvgOpen = !window.__amAvgOpen;
      const note = document.getElementById('amAvgNote');
      if (note) note.classList.toggle('am-avg-open', !!window.__amAvgOpen);
      _avgToggle.setAttribute('aria-expanded', window.__amAvgOpen ? 'true' : 'false');
    });
  }

  // ── Custom metric picker (search + category flyout) ──────────────────────
  // Reusable: pass {wrap, btn, label, panel, select, onChange, showWeekly}.
  // select is the hidden native <select> backing store; onChange fires after
  // a pick (defaults to dispatching 'change' on the select).
  function amInitSearchPicker(o) {
    const wrap   = o.wrap;
    const btn    = o.btn;
    const label  = o.label;
    const panel  = o.panel;
    const selEl  = o.select;
    if (!wrap || !btn || !panel || !selEl) return;
    const onChange = o.onChange || function() {
      selEl.dispatchEvent(new Event('change'));
    };
    const showWeekly = o.showWeekly !== false;
    const looseLabel = o.looseLabel || 'Options';

    let _mdActiveCat = '';
    let _mdGroups = [];

    function syncLabel() {
      const opt = selEl.options[selEl.selectedIndex];
      // No matching <option> (e.g. a PRO primary on a free picker): use
      // the shared label resolver instead of blanking the button.
      const txt = opt ? opt.textContent : _mLabel(selEl.value);
      const isWeekly = showWeekly && opt && new Set(cfg.weeklyMetrics || []).has(opt.value);
      label.innerHTML = txt + (isWeekly
        ? ' <span class="am-sp-weekly-badge" title="Supports week-range filtering">W</span>'
        : '');
    }
    syncLabel();

    function readGroups() {
      const weeklySet = new Set(cfg.weeklyMetrics || []);
      const groups = [];
      // Options that live directly on the <select>, outside any
      // <optgroup> (the Bubble size picker's "None"), belong to no
      // category; skipping them made that choice unreachable in the
      // picker, so a bubble metric could never be turned back off.
      // They get their own first group.
      const loose = [];
      for (const o of selEl.querySelectorAll(':scope > option')) {
        loose.push({
          value: o.value,
          text: o.textContent,
          weekly: weeklySet.has(o.value),
        });
      }
      if (loose.length) groups.push({ label: looseLabel, options: loose });
      for (const og of selEl.querySelectorAll('optgroup')) {
        const options = [];
        for (const o of og.querySelectorAll('option')) {
          options.push({
            value: o.value,
            text: o.textContent,
            weekly: weeklySet.has(o.value),
          });
        }
        if (options.length) groups.push({ label: og.label, options: options });
      }
      return groups;
    }

    function catForValue(val) {
      for (const g of _mdGroups) {
        if (g.options.some(function(o) { return o.value === val; })) return g.label;
      }
      return _mdGroups[0] ? _mdGroups[0].label : '';
    }

    function searchTerm() {
      const inp = panel.querySelector('#amMdSearch');
      return (inp && inp.value ? inp.value : '').trim().toLowerCase();
    }

    function _normTerm(s) {
      // Natural phrasing finds the short labels: "rushing yards" must hit
      // "Rush Yards" / "Rush Yds/G", "receiving yards per game" the Rec
      // pair. Normalize both sides, then require every word to appear.
      return String(s || '').toLowerCase()
        .replace(/rushing/g, 'rush').replace(/receiving/g, 'rec')
        .replace(/yds/g, 'yards');
    }
    function optMatches(o, term) {
      if (!term) return true;
      if ((o.text || '').toLowerCase().includes(term)
        || (o.value || '').toLowerCase().includes(term)) return true;
      const hay = _normTerm(o.text) + ' ' + _normTerm(o.value);
      return _normTerm(term).split(/\s+/).filter(Boolean)
        .every(function(t) { return hay.includes(t); });
    }

    function metricItemHtml(o) {
      const isSel = o.value === selEl.value;
      const badge = (showWeekly && o.weekly)
        ? '<span class="am-sp-weekly-badge" title="Supports week-range filtering">W</span>'
        : '';
      return '<div class="am-sp-item' + (isSel ? ' am-sp-active' : '') + '" data-val="'
        + o.value + '" role="option">'
        + '<span class="am-sp-check">' + (isSel ? '&#10003;' : '') + '</span>'
        + '<span class="am-md-item-label">' + o.text + '</span>'
        + badge + '</div>';
    }

    function fillMetrics() {
      const pane = panel.querySelector('#amMdMetrics');
      if (!pane) return;
      const term = searchTerm();
      const g = _mdGroups.find(function(x) { return x.label === _mdActiveCat; })
        || _mdGroups[0];
      const items = (g ? g.options : []).filter(function(o) { return optMatches(o, term); });
      if (!items.length) {
        pane.innerHTML = '';
        const empty = document.createElement('div');
        empty.className = 'am-md-empty';
        empty.textContent = term
          ? 'No metrics match "' + term + '" in ' + ((g && g.label) || 'this category') + '.'
          : 'No metrics in this category.';
        pane.appendChild(empty);
        return;
      }
      pane.innerHTML = items.map(metricItemHtml).join('');
      pane.querySelectorAll('.am-sp-item').forEach(function(el) {
        el.addEventListener('click', function() {
          selEl.value = el.dataset.val;
          syncLabel();
          closePanel();
          onChange();
        });
      });
      const sel = pane.querySelector('.am-sp-item.am-sp-active');
      if (sel) sel.scrollIntoView({ block: 'nearest' });
    }

    function syncCatClasses() {
      const term = searchTerm();
      panel.querySelectorAll('.am-md-cat').forEach(function(el) {
        const g = _mdGroups.find(function(x) { return x.label === el.dataset.cat; });
        const hit = !term || (g && g.options.some(function(o) { return optMatches(o, term); }));
        el.classList.toggle('am-md-cat-active', el.dataset.cat === _mdActiveCat);
        el.classList.toggle('am-md-cat-dim', !hit);
      });
    }

    function setActiveCat(label) {
      if (!label) return;
      if (label === _mdActiveCat) { syncCatClasses(); return; }
      _mdActiveCat = label;
      syncCatClasses();
      fillMetrics();
    }

    function fillCats() {
      const pane = panel.querySelector('#amMdCats');
      if (!pane) return;
      pane.innerHTML = _mdGroups.map(function(g) {
        return '<div class="am-md-cat" data-cat="' + g.label + '" role="option">'
          + '<span>' + g.label + '</span>'
          + '<span class="am-md-cat-chevron">&#8250;</span></div>';
      }).join('');
      pane.querySelectorAll('.am-md-cat').forEach(function(el) {
        el.addEventListener('mouseenter', function() {
          if (window.matchMedia('(hover: hover)').matches) setActiveCat(el.dataset.cat);
        });
        el.addEventListener('click', function(e) {
          e.preventDefault();
          setActiveCat(el.dataset.cat);
        });
      });
      syncCatClasses();
    }

    function buildPanel() {
      _mdGroups = readGroups();
      _mdActiveCat = catForValue(selEl.value);
      panel.innerHTML =
        '<div class="am-md-search-wrap">'
        + '<input type="text" id="amMdSearch" class="am-sp-search" placeholder="Search metrics…" autocomplete="off" aria-label="Search metrics">'
        + '</div>'
        + '<div class="am-md-body">'
        + '<div class="am-md-cats" id="amMdCats" role="list"></div>'
        + '<div class="am-md-metrics" id="amMdMetrics" role="listbox"></div>'
        + '</div>';
      fillCats();
      fillMetrics();
      const inp = panel.querySelector('#amMdSearch');
      if (inp) {
        inp.addEventListener('input', function() {
          const term = searchTerm();
          const active = _mdGroups.find(function(g) { return g.label === _mdActiveCat; });
          const activeHit = active && active.options.some(function(o) { return optMatches(o, term); });
          if (term && !activeHit) {
            const firstHit = _mdGroups.find(function(g) {
              return g.options.some(function(o) { return optMatches(o, term); });
            });
            if (firstHit) _mdActiveCat = firstHit.label;
          }
          syncCatClasses();
          fillMetrics();
        });
        inp.addEventListener('keydown', function(e) {
          if (e.key === 'Escape') { e.stopPropagation(); closePanel(); btn.focus(); }
        });
      }
    }

    // The panel is absolutely positioned inside the card, whose global
    // overflow:hidden clips a tall dropdown. Pin it with position:fixed relative
    // to the button (like the info tooltip) so it escapes the card, and cap its
    // height to the space below the button so it scrolls internally.
    function positionPanel() {
      const r = btn.getBoundingClientRect();
      const bottomGap = window.matchMedia('(max-width:768px)').matches ? 78 : 16;
      const avail = window.innerHeight - r.bottom - bottomGap;
      const maxH = Math.max(220, Math.min(520, avail));
      panel.style.position = 'fixed';
      panel.style.top = (r.bottom + 6) + 'px';
      panel.style.zIndex = '900';
      panel.style.maxHeight = maxH + 'px';
      const width = panel.getBoundingClientRect().width || 520;
      let left = r.left;
      if (left + width > window.innerWidth - 8) {
        left = Math.max(8, window.innerWidth - width - 8);
      }
      panel.style.left = left + 'px';
      panel.style.right = 'auto';
    }
    function clearPosition() {
      panel.style.position = '';
      panel.style.top = '';
      panel.style.left = '';
      panel.style.right = '';
      panel.style.zIndex = '';
      panel.style.maxHeight = '';
    }

    function openPanel() {
      buildPanel();
      wrap.classList.add('open');
      btn.setAttribute('aria-expanded', 'true');
      positionPanel();
      const inp = panel.querySelector('#amMdSearch');
      if (inp && window.matchMedia('(hover: hover)').matches) {
        setTimeout(function() { inp.focus(); }, 0);
      }
    }
    function closePanel() {
      wrap.classList.remove('open');
      btn.setAttribute('aria-expanded', 'false');
      clearPosition();
    }

    btn.addEventListener('click', function(e) {
      e.stopPropagation();
      wrap.classList.contains('open') ? closePanel() : openPanel();
    });
    panel.addEventListener('click', function(e) { e.stopPropagation(); });
    document.addEventListener('click', closePanel);
    document.addEventListener('keydown', function(e) {
      if (e.key === 'Escape' && wrap.classList.contains('open')) closePanel();
    });
    window.addEventListener('resize', function() { if (wrap.classList.contains('open')) closePanel(); });
    window.addEventListener('scroll', function(e) {
      if (!wrap.classList.contains('open')) return;
      if (e.target && e.target.nodeType === 1 && (e.target === panel || panel.contains(e.target))) return;
      closePanel();
    }, true);

    selEl.addEventListener('change', syncLabel);
    // Programmatic value sets (preset load, saved-set apply, view restore)
    // fire no 'change': they call this hook to refresh the button label.
    selEl._amSyncLabel = syncLabel;
  }

  // Primary metric picker.
  amInitSearchPicker({
    wrap: document.getElementById('amMetricPickerWrap'),
    btn: document.getElementById('amMetricBtn'),
    label: document.getElementById('amMetricBtnLabel'),
    panel: document.getElementById('amMetricDropdown'),
    select: document.getElementById('amMetric'),
    showWeekly: true,
  });

  // Graph X / Y / Bubble pickers: same search + category UI over the
  // hidden native selects. Initialized lazily on first modal open because
  // the options depend on the position filter.
  var _amGraphPickersInit = false;
  function amInitGraphPickers() {
    if (_amGraphPickersInit) return;
    _amGraphPickersInit = true;
    amInitSearchPicker({
      wrap: document.getElementById('amGraphXWrap'),
      btn: document.getElementById('amGraphXBtn'),
      label: document.getElementById('amGraphXBtnLabel'),
      panel: document.getElementById('amGraphXDropdown'),
      select: document.getElementById('amGraphX'),
      showWeekly: false,
      onChange: function() { amRenderGraph(); },
    });
    amInitSearchPicker({
      wrap: document.getElementById('amGraphYWrap'),
      btn: document.getElementById('amGraphYBtn'),
      label: document.getElementById('amGraphYBtnLabel'),
      panel: document.getElementById('amGraphYDropdown'),
      select: document.getElementById('amGraphY'),
      showWeekly: false,
      onChange: function() { amRenderGraph(); },
    });
    amInitSearchPicker({
      wrap: document.getElementById('amGraphZWrap'),
      btn: document.getElementById('amGraphZBtn'),
      label: document.getElementById('amGraphZBtnLabel'),
      panel: document.getElementById('amGraphZDropdown'),
      select: document.getElementById('amGraphZ'),
      showWeekly: false,
      looseLabel: 'Bubble size',
      onChange: function() { amRenderGraph(); },
    });
  }
"""