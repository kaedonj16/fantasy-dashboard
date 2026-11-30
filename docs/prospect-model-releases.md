# Prospect model release log

One row per release, written by `scripts/prospect_gate.py --record <version>`.
Cells are Pearson/Spearman of grade vs PPR per completed NFL season, with the
paired-bootstrap verdict against the base when one was given (SHIP = 90% CI
on the Spearman delta clears zero, NOISE = it does not).

Rules:

- Iterate on `--split tune`. It excludes the frozen holdout classes in
  `data_building/rookie_pipeline/gate.py` (`HOLDOUT_CLASSES`).
- Read `--split holdout` once per release candidate. Every read is appended to
  `docs/prospect-gate-holdout-looks.jsonl`; commit that file with the release.
- A version ships only if it is SHIP on the tuning split at the positions it
  claims to improve and not worse than NOISE on the holdout anywhere.
- Changing `HOLDOUT_CLASSES` burns the holdout. Note it here when it happens.

Versions 3.7 to 3.17 shipped before this harness existed, judged on the full
2016-2025 frame (which includes the holdout classes). Their gate numbers live
in the commit messages and in `~/workspace/prospect-runs/`, not here.

| Version | Date | Split | Base | QB | RB | WR | TE | Frame |
|---|---|---|---|---|---|---|---|---|
| 3.18 | 2026-11-30 | tune+holdout (`--market`) | 3.17 | w .55, sigma .70: tune SHIP +.120, holdout NOISE +.070 | w .20: tune SHIP +.025, holdout NOISE +.050 | w .30: tune SHIP +.035, holdout NOISE +.036 | w .25: tune SHIP +.055, holdout NOISE +.067 | `68bd16b32fe7` |
| 3.18 (rev) | 2026-11-30 | tune+holdout (`--market`, look #3) | 3.17 | w .30 (was .55): tune ship SHIP, holdout ship NOISE at sigma .70/1.00 | w .20: tune ship SHIP (.70) / NOISE (1.00), holdout ship NOISE at .70/1.00 | w .30: tune ship SHIP, holdout ship NOISE at .70/1.00 | w .25: tune ship SHIP (.70) / NOISE (1.00), holdout ship NOISE at .70/1.00 | +/-10 shift cap; absent from deep board = pick 262. No WORSE anywhere. SHIPPED DORMANT 2026-11-29: blend env unset in render.yaml after the offline live-2027 preview put 100/143 grades at the -10 cap; snapshots collect, refit on real boards first. |
