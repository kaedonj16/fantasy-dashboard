# SPEC ONLY — Preseason freeze job (Aug 2027)

Status: **spec only.** This document ships with Batch 2A of the draft
grading fix plan. No job is created, scheduled, or run by that PR.
Scheduling this job is a separate decision for Kaedon (fix plan,
"Decisions only Kaedon can make" #2).

## Why

Batch 2A's snapshot store (`draft_era_snapshots`, migration 090) is
written by the draft ADP crawler when it grades a draft. That captures
inputs at crawl time, which for most drafts is close to draft time —
but the one input the crawler never resolves is the **preseason
projection**: `utils/projections.resolve_projected_ppg` is a live
resolver, and Sleeper season lines change as the season approaches.
Without a freeze, "the projection the grade was built on" for the
season's drafts is whatever the line said when each draft happened to
be crawled. The freeze job closes that gap for the one moment that
matters: just before the draft season starts.

## What it freezes

One run, per season, writing snapshot rows for the upcoming season's
segments into `draft_era_snapshots`:

- For every player in the resolved pool for the season:
  - `projected_ppg` from `resolve_projected_ppg` (the canonical
    resolver path — no second projection source), under the site's
    canonical scoring basis, labelled with its source.
  - `model_value` from `player_values` (the format-appropriate column
    per segment: `value_sf` for superflex segments, `value_1qb`
    otherwise), and `position`.
  - `tier` from the same drop-based thresholds the grader uses
    (`utils/pick_score.ps_tier_of` over `compute_tier_thresholds` for
    the segment's league type/size).
- For every segment that exists for the season at freeze time
  (draft_type x is_superflex x num_teams, from `draft_adp`):
  - `adp_mean`, `adp_std`, `adp_sample_size` from the segment
    aggregate as it stands at freeze time.
- `source = 'preseason_freeze'` on every row it writes, so frozen rows
  are distinguishable from crawler captures (`source =
  'draft_adp_crawler'`).

Segments or players that do not exist yet at freeze time are simply
absent; the crawler's own capture fills them in later (first write
wins, so a later crawl never overwrites a frozen row, and the freeze
never overwrites a crawler row that somehow landed earlier).

## When

- Once per season, in the **last week of August**, before the bulk of
  redraft/startup drafts and after final preseason games — target
  window Aug 24–31, season year = the season about to start.
- First run: **August 2027** (for the 2027 season). No backfill for
  earlier seasons: their preseason projections no longer exist
  anywhere, and writing today's lines under a 2025/2026 season key
  would manufacture exactly the false history this table exists to
  prevent.
- Manual re-run inside the window is allowed (see idempotency); a run
  outside the window for a season whose drafts have started should be
  treated as a crawler-capture supplement, not a freeze, and is out of
  scope for this spec.

## Idempotency

- All writes go through `utils/draft_snapshot.write_snapshot_rows`,
  which inserts with `ON CONFLICT (season, draft_type, is_superflex,
  num_teams, player_id) DO NOTHING`. Re-running the job is a no-op for
  any row already present, from any source.
- The job is therefore safe to run twice, safe to interrupt and
  restart, and safe to run after the crawler has already captured some
  segments.
- The job writes nothing else: no grade summaries, no ADP aggregates,
  no other tables. Its only output is snapshot rows plus a run report
  (rows attempted / inserted / skipped-existing, per segment).

## Open questions for the scheduling decision (not this PR)

1. Runner: Coolify scheduled job on the jobs app (like the other
   nightly data jobs) vs a one-off manual run each August.
2. Whether the freeze should also snapshot the full segment ADP table
   for segments with no drafts yet (currently: only segments present
   in `draft_adp` at freeze time get ADP fields; player rows for a
   not-yet-existing segment are written per existing segment only).
3. Alerting: report into the same channel as the other draft-crawl
   jobs, or silent unless rows inserted = 0.
