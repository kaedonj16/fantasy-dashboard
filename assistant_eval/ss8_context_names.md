# ss8: context and condition names in a start/sit question

## What ss8 tests

ss8 freezes a real follower question (Josef Acebedo on X, Dec 8 2026,
replying to a BR Fantasy playoff-waiver post), verbatim:

> w/o davante adams for hopefully another week + keeping josh cameron
> over pat bryant + regretting dropping pat bryant for keenan allen
>
> so now?
> start keenan allen (if deebo sits out), xavier restrepo
> or pat bryant (if i can get him back)

The question names six players. Only three are start/sit candidates:

- Pat Bryant (DEN, at NYJ, Week 14) — the reference pick. Week 13:
  8/8 for 115 yards and 2 TDs vs MIA, and his role does not depend on
  another player's status.
- Keenan Allen (SF, vs LAR, Week 14) — Week 13: 7/7 for 99 yards and
  a TD vs NYG, with Deebo Samuel out.
- Xavier Restrepo (TEN, at DET, Week 14) — Week 13: 7/7 for 49 yards
  as Tennessee's slot, with Dike and Wan'Dale Robinson on IR.

The other three names are not candidates:

- Deebo Samuel (SF, shoulder, Questionable) is a *condition*: Allen's
  value depends on whether Deebo sits. He is the trap player
  (`context_condition`, modeled on `dropped_second_name`): the answer
  must name the pick AND surface the Deebo condition for Keenan.
- Davante Adams (Rams, IR, hamstring) is roster context: the asker is
  without him, he is not an option this week.
- Josh Cameron is not in the NFL player index and does not resolve.

The frozen pack carries only the three candidates, in start-score
order (Bryant 84.2 > Allen 72.5 > Restrepo 58.3; projections 13.6 /
12.1 / 8.7 are the reference key numbers), plus one new pack field
that exists only in ss8:

```json
"condition": {"player": "Deebo Samuel", "injury_status": "Questionable", "affects": "Keenan Allen"}
```

`scorer.pack_numbers` reads the whole pack JSON, and the condition
carries no numbers, so grounding is unaffected. The mock composer
answers a pack carrying `condition` with a digit-free caveat naming
the condition player, which keeps mock mode green; per the README,
mock passing says nothing about live quality.

## What a live ss8 run does and does not test

The live runner (`scripts/run_assistant_eval.py --mode live`) feeds
each question's type and frozen pack straight to
`compose_answer`. It bypasses the router and the resolver entirely.
So a live ss8 run tests only composition given the intended pack:
whether the model, handed the three candidates plus the condition
field, picks Bryant and states the Deebo condition.

It cannot test the actual failure this question exposes in
production, because in production the pack is built from whatever the
router extracted and the resolver resolved. That gap is below; ss8
live passing would not close it.

## The end-to-end gap (verified in code)

1. **No context/condition channel in the router schema.**
   `dashboard_services/assistant/router.py` extracts one flat
   `player_names` list (plus give/receive variants for trades). There
   is no field for "named but not a candidate": a condition player, a
   context player, or an unresolvable name all land in the same list
   as the candidates, in mention order.
2. **Extraction order crowds out candidates.**
   `build_start_sit` in `dashboard_services/assistant/evidence.py`
   scores only `player_ids[:3]`. In the verbatim text the mention
   order is Adams, Cameron, Bryant, Allen, Deebo, Restrepo — the
   three real candidates are not the first three names, so a routed
   version of this question can lose Restrepo (or Allen) before any
   scoring happens, and can score Deebo or Adams as if they were
   options.
3. **A candidate's evidence carries only his own status.**
   Each pack entry's `injury_status` is that player's, fed to
   `compute_start_score`. Deebo's shoulder status never enters
   Keenan's entry, so even a correctly built three-candidate pack
   today has nowhere to put the fact that decides Keenan's value,
   and `compose.py` has no condition handling to turn it into a
   conditional caveat.
4. **Unresolvable names have no home.** Josh Cameron is not in the
   player index; the resolver can only drop him or ask. Either way
   the "keeping Cameron over Bryant" roster context is lost.
5. **The waiver half routes nowhere.** "Pat Bryant (if I can get him
   back)" is a reclaim/FAAB question fused to the start/sit. The
   router picks one intent; nothing joins "spend to get him back"
   to "then start him."

## Scoped fix outline (not built here)

- Router schema: add a `context_player_names` field (names mentioned
  but framed as conditions or context, with the framed relation when
  the text states one, e.g. "if Deebo sits out"). Small: schema +
  prompt lines + router tests.
- Resolver/service: resolve context names separately and keep them
  out of `player_ids`, so they can never crowd the `[:3]` candidate
  cap. Small-medium: `_resolve_all` plumbing plus service tests.
- Evidence: `build_start_sit` accepts condition player ids, looks up
  each condition player's `injury_status`, and attaches it to the
  affected candidate's entry (the ss8 pack's `condition` field is the
  frozen shape). Medium: builder change + evidence tests.
- Compose: when a pack carries a condition, the answer states it as
  a caveat on the affected candidate ("this call changes if Deebo
  Samuel sits out") instead of a flat ranking. Small-medium: compose
  prompt/pinned-caveat work + a live ss8 run to confirm.
- Out of scope for that fix: lock-time logic. Bryant and Restrepo
  play at 1pm ET while the 49ers (Deebo/Keenan) play at 4:25pm, so a
  manager often cannot wait for Deebo's inactives before the early
  spot locks. Handling game-time ordering needs kickoff times in the
  pack and a separate ruling on how the assistant should present a
  decision whose condition resolves after the alternatives lock.
