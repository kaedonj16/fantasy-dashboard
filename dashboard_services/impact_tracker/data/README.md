# Impact tracker data bundle

Generated 2026-12-15 from the validated Offseason Impact Tracker
backtest harness, whose inputs are free nflverse datasets (rosters,
weekly stats, play-by-play, depth charts, draft picks; CC-BY 4.0) and
the site's own college-football pipeline. Every precomputed table in
this directory was produced by the harness's own code, so the numbers
the engine reads here are exactly the numbers the backtest validated:

- `season_agg.csv.gz`, `drafts.csv.gz`: prior-season usage aggregates
  and draft history (common.build_aggregates).
- `rep_charts.json`, `depth_charts.json`: representative (modal-slot)
  and weekly depth charts.
- `environment.json`: team positional environments and coaching /
  play-caller tendencies inputs; `coaches.json`: caller tenure.
- `qb_lines.json`, `qb_profiles.json`, `lead_rb.json`: the QB-change
  mechanism's passing lines, style profiles and lead receiving backs.
- `contract_states.json`: internal contract-state reads used only by
  the path-to-targets leg (an entrenched alpha on a top commitment
  blocks differently than one on a cheap deal). Derived from the
  nflverse contracts file; internal use only, never displayed.
- `bands.json`: per-position Balanced bands from no-event controls.
- `names.json`: full display names by GSIS id.
- `calls.json`: the stored calls the page serves, written by
  `python -m dashboard_services.impact_tracker.build_calls`.
- `contracts.json`: BR Fantasy's own contract table, compiled by hand
  from dated news reports (see contracts.py). This is the only
  contract data the site displays.
