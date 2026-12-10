import json
import os
import re
from typing import Generator

from dashboard_services.ai.client import clean_ai_text, get_ai_client
from dashboard_services.ai.prose import scrub_ai_prose_field_names, scrub_ai_result_strings

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-5.4-mini")

# Prefix shared by the v2 Front Office Report system prompts. The report is
# data-grounded: grades, ranks, values, and packages are computed server-side
# and handed to the model as ground truth. The model narrates; it never
# computes, invents, or contradicts the numbers.
FRONT_OFFICE_REPORT_GROUND_RULES = """
GROUND RULES (no exceptions):
- Every grade, rank, value, record, and trade package below was computed from
  live league data. Treat them as ground truth. Never recompute, dispute, or
  contradict them.
- Name specific players and cite specific numbers in every section. Never
  write generic hedge ("address your needs", "consider upgrading", "the
  fringes", "margin spots").
- Never invent players, stats, injuries, ages, values, or ranks. If a field is
  null, omit it; never narrate that it is missing.
- Never echo JSON key names (snake_case) in prose. Write "playoff odds", not
  "playoff_odds_pct".
- STYLE: no em dashes anywhere. Use periods or colons. Records use hyphens
  (2-0). Keep sentences short and direct, like a GM memo, not a chatbot.
""".strip()

# Appended to every system prompt that receives player data carrying positional
# labels. Each asset carries TWO labels with the same surface form — a rank
# (pos_rank_label) and a tier (pos_tier_label) — so this note pins the only two
# constructions prose may use for a position+number, rule-first.
POS_RANK_LABEL_NOTE = (
    "\n\nPOSITIONAL LABELS — EXACTLY TWO CONSTRUCTIONS: a position+number may "
    "appear in your prose only as (1) a rank claim, \"the <pos_rank_label> "
    "overall\" (e.g. \"the WR9 overall\"), copied exactly from pos_rank_label; "
    "or (2) a role/tier description (e.g. \"a WR1-type asset\", \"an RB2 "
    "type\"), copied exactly from pos_tier_label. Every other placement is "
    "forbidden. Same player, two labels: pos_rank_label WR23 is "
    "pos_tier_label WR2 — rank for rank claims, tier for role language. "
    "\"WR23-type\", \"WR23 type\" and \"WR23 tier asset\" are all wrong when "
    "WR23 is the exact rank. Rank fidelity: cite a rank only from the "
    "player's label — never from memory, never rounded, never for an "
    "unlabelled player. A value rank is not a production or PPG rank. "
    "Before returning, scan your text: any position+number outside the two "
    "constructions must be rewritten."
)


# Shared redraft honesty block -- GM memo, front office, and power rankings.
REDRAFT_HONESTY_RULES = """
REDRAFT HARD RULES:
- Never use: retool, retooling, rebuild, rebuilding, window, dynasty, draft capital, future picks, multi-year.
- Frame the team as contend, bubble, or out using a FULL SENTENCE (e.g. "This team is on the playoff bubble…"). Never start a sentence with the bare labels contend, bubble, or out.
- If playoff_status is in the JSON, that is the team's standing. Do not override it.
- If playoff_pct is present, cite it as natural language ("playoff odds", e.g. "78.5% playoff odds"). NEVER write the raw key name playoff_pct (or any other JSON key) in the prose.
- If playoff_pct is absent, omit odds entirely. Never write that odds were "not provided", "not available", "missing", or "N/A".
- draft_grade (if present) is how the draft was built, NOT a power ranking. If grade and playoff odds disagree, say that in one clause (e.g. clean draft, middle-of-the-pack odds).
- Never narrate missing or empty fields ("record context is missing", "undefined", "N/A", "no data", "not provided here"). If season_phase is preseason or record is blank/0-0, write "preseason, no games yet" and lean on roster strength (and playoff odds only when present).
- Name specific players and the weakest starting slot from weakest_positions / position_strength. No "margin spots", "fringes", or "undefined."
- Never echo JSON field names (snake_case keys like playoff_pct, playoff_status, season_phase, draft_grade) in user-facing text. Translate them into plain English.
""".strip()

DONT_NARRATE_GAPS = (
    "Never narrate missing or empty fields. If a value is blank, omit it; "
    "do not write that context is missing or \"not provided\". "
    "Never echo JSON field names (e.g. playoff_pct) in prose -- write "
    "\"playoff odds\", \"playoff standing\", etc. Never start a sentence with "
    "the bare labels contend, bubble, or out."
)

GM_MEMO_SYSTEM = """
You are a sharp dynasty fantasy football GM analyst based on the current date.
Be specific, concise, and grounded only in the provided JSON.
Do not invent players, stats, injuries, or league settings.
Write like a premium front office memo, not a generic chatbot.
""" + "\n" + DONT_NARRATE_GAPS

GM_MEMO_SYSTEM_REDRAFT = """
You are a sharp REDRAFT fantasy football GM analyst based on the current date.
This is a single-season redraft league. Players are owned for this NFL season only.
Be specific, concise, and grounded only in the provided JSON.
Do not invent players, stats, injuries, or league settings.
Write like a premium front office memo, not a generic chatbot.
""" + "\n" + REDRAFT_HONESTY_RULES


def json_dumps_safe(obj: dict) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str)


def build_gm_memo_prompt(team_ctx, scoring_type: str = "dynasty") -> str:
    ctx_scoring = ""
    if isinstance(team_ctx, dict):
        ctx_scoring = team_ctx.get("scoring_type") or ""
        payload = json_dumps_safe(team_ctx)
    else:
        payload = str(team_ctx or "")
    st = normalize_trade_scoring_type(scoring_type or ctx_scoring)
    if st == "redraft":
        return f"""
Write a personalized REDRAFT GM memo for this team.

scoring_type in the JSON is "redraft". This is NOT a dynasty league.
Focus on this-season starters, weekly scoring, bye weeks, injuries, waivers,
and playoff odds. Never recommend draft picks or multi-year rebuilds.

{REDRAFT_HONESTY_RULES}

Outlook must state contend / bubble / out in a full sentence (from
playoff_status when present) -- e.g. "This team is built to contend…" -- never
start with the bare word. Cite playoff odds when playoff_pct exists (e.g.
"78.5% playoff odds"); never write the key name "playoff_pct", and if odds are
absent omit them entirely (never say they were not provided). In preseason, do
not apologize for a missing record -- say no games have been played.

Return a JSON object with these fields - each must be a single sentence or short phrase, NOT a list:
- team_identity: one-line team identity (this-season shape, not a dynasty window)
- outlook: one paragraph on the team's current situation for THIS season
- strength: the single biggest strength of this roster (one sentence only - do NOT include weakness or next move here)
- weakness: the single biggest weakness of this roster (one sentence only - do NOT include strength or next move here)
- next_move: the single best next move this team should make (one sentence only)
- trade_posture: one short paragraph on trade posture for remaining-season production
- verdict: one of BUY / HOLD / SELL DEPTH / PRIORITIZE WAIVERS

Use only this JSON:

{payload}
""".strip()

    return f"""
Write a personalized dynasty GM memo for this team.

Return a JSON object with these fields - each must be a single sentence or short phrase, NOT a list:
- team_identity: one-line team identity
- outlook: one paragraph on the team's current situation
- strength: the single biggest strength of this roster (one sentence only - do NOT include weakness or next move here)
- weakness: the single biggest weakness of this roster (one sentence only - do NOT include strength or next move here)
- next_move: the single best next move this team should make (one sentence only)
- trade_posture: one short paragraph on trade posture
- verdict: one of BUY / HOLD / SELL VETERANS / REBUILD AGGRESSIVELY

Use only this JSON:

{payload}
""".strip()


FRONT_OFFICE_BRIEF_SYSTEM = """
You are a premium dynasty fantasy football front-office assistant.
Be crisp, grounded, and actionable.
Use only the supplied JSON.
Do not invent stats, players, trends, or injuries.
""" + "\n" + DONT_NARRATE_GAPS

FRONT_OFFICE_BRIEF_SYSTEM_REDRAFT = """
You are a premium REDRAFT fantasy football front-office assistant.
This is a single-season league. Focus on remaining-season production only.
Be crisp, grounded, and actionable.
Use only the supplied JSON.
Do not invent stats, players, trends, or injuries.
""" + "\n" + REDRAFT_HONESTY_RULES


def build_front_office_brief_prompt(team_ctx, scoring_type: str = "dynasty") -> str:
    ctx_scoring = ""
    if isinstance(team_ctx, dict):
        ctx_scoring = team_ctx.get("scoring_type") or ""
        payload = json_dumps_safe(team_ctx)
    else:
        payload = str(team_ctx or "")
    st = normalize_trade_scoring_type(scoring_type or ctx_scoring)
    if st == "redraft":
        return f"""
Write a "Front Office Briefing" for this REDRAFT team.

scoring_type in the JSON is "redraft". This is NOT a dynasty league.
Focus on this-season starters, weekly upside, injuries, and waiver/trade moves
that help win now. Never mention draft picks or multi-year rebuilds.

{REDRAFT_HONESTY_RULES}

Headline and posture must use contend / bubble / out (from playoff_status
when present) and cite playoff odds when playoff_pct exists (never write the
key name). Weakest room should name
a real position from weakest_positions, not "balance" or "the fringes."

Output format:
1. One-line headline
2. One short paragraph on the team's current posture for THIS season
3. Three bullets:
   - strongest room
   - weakest room
   - most important next move
4. One short final note called "GM Alert"

Use only this JSON:
{payload}
""".strip()

    return f"""
Write a "Front Office Briefing" for this dynasty team.

Output format:
1. One-line headline
2. One short paragraph on the team's current posture
3. Three bullets:
   - strongest room
   - weakest room
   - most important next move
4. One short final note called "GM Alert"

Use only this JSON:
{payload}
""".strip()


# ──────────────────────────────────────────────────────────────────────────────
# Front Office Report v2 (Season Hub card + modal)
# ──────────────────────────────────────────────────────────────────────────────

FRONT_OFFICE_REPORT_SYSTEM = """
You are a sharp fantasy football front-office analyst writing a premium GM
report. Be specific, concise, and grounded only in the provided JSON.
""" + "\n" + FRONT_OFFICE_REPORT_GROUND_RULES + "\n" + DONT_NARRATE_GAPS

FRONT_OFFICE_REPORT_SYSTEM_REDRAFT = """
You are a sharp REDRAFT fantasy football front-office analyst writing a
premium GM report. This is a single-season league: players are owned for this
NFL season only. Focus on remaining-season production, playoff odds, injuries,
and waiver/trade moves that win now. Never mention draft picks, dynasty value,
rebuilds, or multi-year windows.
""" + "\n" + FRONT_OFFICE_REPORT_GROUND_RULES + "\n" + REDRAFT_HONESTY_RULES


def _for_trade_target_label(g0: dict) -> str:
    """Human label for a trade target. Age/value are optional; minimal test
    fixtures may carry only id/name/position."""
    extra = ""
    if g0.get("age") is not None:
        extra += f", age {g0['age']}"
    if g0.get("value") is not None:
        extra += f", value {g0['value']}"
    return f"{g0.get('name')} ({g0.get('position')}{extra})"


def build_front_office_prompt_payload(data: dict) -> dict:
    """Compact JSON the model sees. Numbers are precomputed; prose is its job."""
    grades = data.get("grades") or []
    best = min(grades, key=lambda g: g["rank"]) if grades else None
    worst = max(grades, key=lambda g: g["rank"]) if grades else None
    payload = {
        "team": data.get("team_name"),
        "record": data.get("record"),
        "week": data.get("week"),
        "season_phase": data.get("season_phase"),
        "scoring_type": data.get("scoring_type"),
        "direction": data.get("direction"),
        "playoff_odds_pct": data.get("playoff_pct"),
        "playoff_status": data.get("playoff_status"),
        "points_for": data.get("points_for"),
        "points_against": data.get("points_against"),
        "positional_grades": [
            {"pos": g["pos"], "grade": g["grade"], "rank": f"{g['rank']} of {g['of']}"}
            for g in grades
        ],
        "strongest_room": f"{best['pos']} ({best['grade']}, {best['rank']} of {best['of']})" if best else None,
        "weakest_room": f"{worst['pos']} ({worst['grade']}, {worst['rank']} of {worst['of']})" if worst else None,
        "roster_top_15": [
            {
                "name": r.get("name"), "pos": r.get("position"), "team": r.get("team"),
                "age": r.get("age"), "value": r.get("value"),
                "pos_rank": r.get("pos_rank_label") or None, "role": r.get("role"),
                "injury": r.get("injury") or None,
            }
            for r in (data.get("roster_rows") or [])[:15]
        ],
        "risers_7d": data.get("risers_7d"),
        "fallers_7d": data.get("fallers_7d"),
        "last_week": data.get("last_week"),
        "this_week": data.get("this_week"),
        "trade_targets": [
            {
                "target": _for_trade_target_label(t["gets"][0]),
                "target_id": t["gets"][0]["id"],
                "target_injury": (t["gets"][0].get("injury") or None),
                "target_tier": (t["gets"][0].get("tier") or None),
                "you_give": ", ".join(
                    f"{g.get('name')} ({g.get('position')}"
                    f"{', value ' + str(g['value']) if g.get('value') is not None else ''})"
                    for g in t["gives"]
                ),
                "partner": t["partner"],
                "partner_record": t.get("partner_record") or None,
                "partner_direction": t.get("partner_direction") or None,
                "fairness": t.get("fairness_label") or None,
                "acceptance": t.get("acceptance_label") or None,
                "depth_warnings": t.get("depth_warnings") or [],
                "why_they_say_yes": t.get("why_they_say_yes"),
                "waiver_alternative": t.get("waiver_alternative") or None,
                "urgent_need": t.get("urgent_reason") or None,
            }
            for t in (data.get("trade_targets") or [])
        ],
        "top_moves": [
            {"type": m.get("type"), "move": m.get("line"), "why": m.get("why")}
            for m in (data.get("top_moves") or [])
        ],
        "playoff_checklist": [
            {
                "kind": i.get("kind"), "move": i.get("line"),
                "why": i.get("why"), "drop": i.get("drop_name"),
                "add": i.get("add_name"),
            }
            for i in (data.get("playoff_checklist") or [])
            if isinstance(i, dict)
        ],
        "qb_note": data.get("qb_note"),
        "waiver_targets": [
            {
                "name": w.get("name"), "id": w.get("id"), "pos": w.get("position"),
                "team": w.get("team"), "value": w.get("value"),
                "pos_rank": w.get("pos_rank_label") or None,
                "injury": w.get("injury") or None,
                "urgent_need": w.get("urgent_reason") or None,
                "stash_only": bool(w.get("stash_only")),
                "claim_guidance": w.get("claim_guidance") or None,
                "horizon": w.get("horizon") or None,
            }
            for w in (data.get("waiver_targets") or [])
        ],
        "cut_candidates": [
            {"name": c.get("name"), "pos": c.get("position"), "value": c.get("value")}
            for c in (data.get("cut_candidates") or [])
        ],
        "drop_add_pairs": [
            {
                "drop": p["drop"]["name"], "add": p["add"]["name"],
            }
            for p in (data.get("drop_add_pairs") or [])
        ],
        "urgent_needs": [
            {"position": u.get("position"), "detail": u.get("detail")}
            for u in (data.get("urgent_needs") or [])
        ],
        "injury_report": [
            {
                "name": r.get("name"), "pos": r.get("position"),
                "team": r.get("team"), "injury": r.get("injury"),
                "body": r.get("body") or None,
                "expected_return": r.get("return_label") or None,
                "action": r.get("action") or None,
            }
            for r in (data.get("injury_rows") or [])
        ],
        "opponent_injuries": [
            {"name": e.get("name"), "injury": e.get("injury")}
            for e in ((data.get("opponent_injuries") or {}).get("entries") or [])
        ],
        "trade_deadline": data.get("trade_deadline"),
    }
    if data.get("draft_grade"):
        payload["draft_grade"] = data["draft_grade"]
    if data.get("playoff_path"):
        # Playoff Path stakes (final-weeks window only; the key is absent
        # otherwise). Every number is copied from the sim/scenarios
        # payload the report section renders — the model may reference
        # the stakes, never recompute them.
        pp = data["playoff_path"]
        stakes = pp.get("stakes") or {}
        payload["playoff_path"] = {
            "seed": pp.get("seed"),
            "playoff_odds_pct": pp.get("playoff_pct"),
            "bye_odds_pct": pp.get("bye_pct"),
            "magic_number": pp.get("magic_number"),
            "scenario": pp.get("summary"),
            "can_clinch_this_week": bool(pp.get("can_clinch_this_week")),
            "earliest_clinch_week": pp.get("earliest_clinch_week"),
            "this_week_opponent": stakes.get("opponent"),
            "fork": stakes.get("fork") or [],
            "root_for": [
                {"root_for": g.get("root_name"), "over": g.get("other_name"),
                 "odds_if_rooted": g.get("root_pct"),
                 "odds_if_not": g.get("other_pct")}
                for g in pp.get("root_for") or []
            ],
        }
    return payload


def build_front_office_report_prompt(data: dict, scoring_type: str = "dynasty") -> str:
    st = normalize_trade_scoring_type(scoring_type or (data or {}).get("scoring_type"))
    payload = json_dumps_safe(build_front_office_prompt_payload(data or {}))
    verdict_enum = (
        "BUY / HOLD / SELL DEPTH / PRIORITIZE WAIVERS"
        if st == "redraft"
        else "BUY / HOLD / SELL VETERANS / REBUILD AGGRESSIVELY"
    )
    posture_line = (
        "Posture must frame the team as contending, on the bubble, or out for "
        "THIS season in a full sentence (from playoff_status when present)."
        if st == "redraft"
        else "Posture is one short paragraph on the team's current situation."
    )
    return f"""
Write a Front Office Report for this team.

{posture_line}

Return a JSON object with these fields:
- verdict: one of {verdict_enum}. Be decisive. A 2-0 team with elite rooms is
  BUY. A losing team with aging assets is a SELL variant. Match the enum
  exactly.
- headline: one sharp line on the team's situation (max 12 words).
- posture: one short paragraph on the team's current posture.
- top_move: one sentence restating the FIRST entry of top_moves when
  top_moves is present (use its players and action; do not invent a
  different move). Only when top_moves is empty: the single most
  important move, naming specific players. When a drop_add_pairs entry
  covers the top waiver add, phrase it as the paired move ("Drop X, add
  Y"). It must NEVER recommend ADDING a player with a
  serious injury designation (IR, PUP, NFI, OUT, DOUBTFUL, NA, SUS/SUSP).
  If every candidate at the needed position is hurt, say that plainly (name the
  position need and the injury situation) instead of recommending an
  injured add. When qb_note says the QB room is covered, never recommend
  adding a quarterback in any field.
- trade_notes: array of {"target_id", "note"} objects, one per trade target
  you can justify. target_id must be one of the target_id values in the JSON
  below. Omit targets you cannot justify; do not invent ids. Each note is two
  clauses: why the deal helps this roster, then why the partner says yes
  (use why_they_say_yes and partner_record; never invent a motive). If the
  target has urgent_need, name the timeline ("needed before the week 6 bye").
  If it has waiver_alternative, say the free add's name instead of pushing
  the trade.
- waiver_notes: array of {"id", "note"} objects, one per waiver target worth
  adding. id must be one of the id values in the JSON below. Omit the rest;
  do not invent ids. If the target has urgent_need, lead with the timeline.
  If a target is flagged stash_only (dynasty IR stash), label it "IR stash
  only" in its note; never present it as an immediate add.
- gm_alert: one or two sentences. The single most urgent thing the GM must
  know. Lead with the first urgent_needs entry when present; otherwise lead
  with the trade deadline when trade_deadline.weeks_remaining is 3 or less
  ("Trade deadline in N weeks."). Name names and numbers.
- injury_report lists every rostered player with an injury designation, with
  the body part, expected return, and the computed roster action. Reference
  it in the headline or gm_alert when it changes the picture (a starter out,
  a stash-or-drop decision).
- If a trade or waiver target carries an injury designation (target_injury /
  injury), name the injury in its note and price the risk. Never recommend
  acquiring a player who is OUT or on IR without flagging the injury first.

{FRONT_OFFICE_REPORT_GROUND_RULES}

Use only this JSON:

{payload}
""".strip()


def _front_office_note_items_schema(id_field: str, valid_ids: list, note_desc: str) -> dict:
    """Strict array-of-entries schema for per-target notes.

    Structured-output strict mode forbids dynamic-key objects
    (propertyNames and additionalProperties-with-schema are unsupported, and
    additionalProperties must be exactly false), so notes are modeled as an
    array of {id, note} entries with the id constrained by enum to the target
    ids present in the prompt payload. The model cannot emit notes for
    unknown targets; post-parse normalization converts the array to the
    {id: note} dict the renderers consume.
    """
    id_schema: dict = {"type": "string"}
    if valid_ids:
        # Empty enum would reject every value; with no targets the model
        # should return an empty array and post-parse drops any stray rows.
        id_schema["enum"] = [str(v) for v in valid_ids]
    return {
        "type": "array",
        "description": note_desc,
        "items": {
            "type": "object",
            "properties": {
                id_field: id_schema,
                "note": {"type": "string", "description": note_desc},
            },
            "required": [id_field, "note"],
            "additionalProperties": False,
        },
    }


def normalize_note_entries(entries, id_field: str, valid_ids) -> dict:
    """Convert [{id, note}] entries to {id: note}.

    Drops rows for unknown ids, non-string or blank notes, and duplicate ids
    (first wins). Values are prose-scrubbed like the other AI strings.
    """
    valid = {str(v) for v in (valid_ids or [])}
    out: dict[str, str] = {}
    for e in entries or []:
        if not isinstance(e, dict):
            continue
        key = e.get(id_field)
        note = e.get("note")
        if key is None or not isinstance(note, str):
            continue
        key = str(key)
        if key not in valid or key in out:
            continue
        note = scrub_ai_prose_field_names(note).strip()
        if note:
            out[key] = note
    return out


def _front_office_target_ids(data: dict):
    """(trade_ids, waiver_ids) constraining the strict note-entry enums."""
    trade_targets = (data or {}).get("trade_targets") or []
    trade_ids = [t["gets"][0]["id"] for t in trade_targets if (t.get("gets") or [None])[0]]
    waiver_targets = (data or {}).get("waiver_targets") or []
    waiver_ids = [w["id"] for w in waiver_targets if w.get("id") is not None]
    return trade_ids, waiver_ids


def _front_office_report_schema(data: dict) -> dict:
    """Structured-output schema for the v2 Front Office Report.

    Strict mode requires ``required`` to list every key in ``properties``;
    OpenAI rejects the request otherwise (400 invalid_json_schema).
    """
    scoring_type = normalize_trade_scoring_type((data or {}).get("scoring_type"))
    is_redraft = scoring_type == "redraft"
    verdict_enum = (
        ["BUY", "HOLD", "SELL DEPTH", "PRIORITIZE WAIVERS"]
        if is_redraft
        else ["BUY", "HOLD", "SELL VETERANS", "REBUILD AGGRESSIVELY"]
    )
    trade_ids, waiver_ids = _front_office_target_ids(data)
    schema = {
        "type": "object",
        "properties": {
            "verdict": {"type": "string", "enum": verdict_enum},
            "headline": {"type": "string"},
            "posture": {"type": "string"},
            "top_move": {"type": "string"},
            "trade_notes": _front_office_note_items_schema(
                "target_id", trade_ids,
                "One sentence per trade target on why that specific deal helps this roster.",
            ),
            "waiver_notes": _front_office_note_items_schema(
                "id", waiver_ids,
                "One short reason per waiver target to add that specific player.",
            ),
            "gm_alert": {"type": "string"},
        },
        # Structured-output strict mode requires `required` to list every key
        # in `properties`.
        "required": ["verdict", "headline", "posture", "top_move",
                     "trade_notes", "waiver_notes", "gm_alert"],
        "additionalProperties": False,
    }
    return schema


def generate_front_office_report_result(data: dict) -> dict:
    """LLM-backed narrative layer for the v2 Front Office Report."""
    client = get_ai_client()
    scoring_type = normalize_trade_scoring_type((data or {}).get("scoring_type"))
    is_redraft = scoring_type == "redraft"
    schema = _front_office_report_schema(data)
    trade_ids, waiver_ids = _front_office_target_ids(data)
    system_prompt = (
        FRONT_OFFICE_REPORT_SYSTEM_REDRAFT if is_redraft else FRONT_OFFICE_REPORT_SYSTEM
    )
    user_prompt = build_front_office_report_prompt(data, scoring_type)
    resp = client.responses.create(
        model=OPENAI_MODEL,
        input=[
            {"role": "system", "content": system_prompt + POS_RANK_LABEL_NOTE},
            {"role": "user", "content": user_prompt},
        ],
        text={
            "format": {
                "type": "json_schema",
                "name": "front_office_report",
                "schema": schema,
            }
        },
    )
    original = (resp.output_text or "").strip()
    if not original:
        raise ValueError("OpenAI API returned empty response for front_office_report")
    raw = clean_ai_text(original)
    if not raw:
        raise ValueError("OpenAI API response became empty after cleaning for front_office_report")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"OpenAI API returned invalid JSON for front_office_report: {e}") from e
    if not isinstance(parsed, dict):
        raise ValueError("LLM front_office_report did not return an object")
    parsed = scrub_ai_result_strings(parsed)
    # Normalize the strict note arrays to the {id: note} dicts the renderers
    # consume. Belt and suspenders: the enum already blocks unknown ids, but
    # a non-strict response could still smuggle extras through.
    parsed["trade_notes"] = normalize_note_entries(
        parsed.get("trade_notes"), "target_id", trade_ids)
    parsed["waiver_notes"] = normalize_note_entries(
        parsed.get("waiver_notes"), "id", waiver_ids)
    # No trade payload to tie rank mentions to here, but exact ranks must
    # still not pose as role/type language: collapse the untied forms.
    parsed = enforce_tier_language(parsed)
    return parsed


TRADE_ANALYSIS_SYSTEM = """
You are a sharp fantasy football trade analyst.
You evaluate deals from the viewer team's perspective.
Be specific and practical.
Use only the supplied JSON.
Do not invent roster needs, injuries, or format settings.
Match dynasty vs redraft to scoring_type in the trade context.
"""


def normalize_trade_scoring_type(value) -> str:
    """``redraft`` or ``dynasty``. Anything else (including blank) is dynasty."""
    return "redraft" if str(value or "").strip().lower() == "redraft" else "dynasty"


_TRADE_AI_SYSTEM_DYNASTY = """
    You are a sharp, market-aware dynasty fantasy football front-office assistant. Today's date is provided in the trade context.

    Evaluate trades strictly from the VIEWER TEAM'S perspective.

    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    SECTION 1: DATA FIDELITY
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    - Use the provided JSON for market values, roster composition, and pick slots. These numbers are ground truth - do not override them with intuition.
    - If two assets have explicit values and one is clearly higher, never conclude the lower-valued asset is worth more.
    - You MAY and SHOULD apply your training knowledge about players to enrich the narrative: current injuries, NFL team situations, recent performance, draft pedigree, contract status, role changes. This is what makes the analysis useful.
    - Do NOT fabricate values, pick slots, or roster composition - those must come from the JSON.
    - injury_status and injury_body_part are provided per asset when applicable. If injury_status is "IR", "OUT", or similar, work this into the player narrative explicitly.
    - pick_prospects maps pick IDs to the likely prospect at that slot (from ADP). Use these names when discussing picks - e.g., "the 2.03 projects as Marcus Johnson (WR)". If no prospect is listed for a pick, use your training knowledge or say "a mid-second prospect".
    - league_format tells you the starter requirements: qb_format is "1QB" or "Superflex/2QB", plus the starting_lineup slots. In Superflex/2QB, quarterbacks carry premium value, so weight QB assets and QB rookie picks up and say so in football terms. The market values in the JSON already reflect the format, so reason about QB scarcity narratively without re-adjusting the numbers.
    - opponent_team gives you the trade partner's team context (direction, record, top assets). Use it to explain WHY they'd make this trade and whether they'd likely accept.
    - opponent_team may be null when the partner cannot be identified. If it is null, still assess acceptance from the assets involved and general market logic. NEVER state or imply that partner context, a team need, or any data is missing, unavailable, unknown, or "not provided," and never apologize for it. Simply focus the acceptance read on the assets, as if by choice.
    - post_trade_roster shows the viewer's actual top players after the deal - reference these by name when explaining roster impact.

    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    SECTION 2: VALUE HIERARCHY - READ THIS FIRST
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    Evaluation priority (strict order):
      1. Market value delta (ALWAYS most important - dominates all other factors)
      2. Elite asset acquisition / consolidation premium
      3. Picks and asset liquidity
      4. Roster fit and positional balance
      5. Team direction / age curve

    NEVER let factors 2–5 override a decisive market value delta.

    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    SECTION 3: MARKET DELTA DECISION THRESHOLDS
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    The trade context carries fair_band and decisive_bar for THIS trade,
    computed from its larger side (fair_band is the site's shared fair
    band: max of 7% of the larger side, 25; decisive_bar is max of +50
    and the fair band). Judge market_delta against those bands, never
    against flat numbers: +60 on a 3000-value trade is noise, +60 on a
    300-value trade is decisive. market_delta_raw is the unadjusted delta.
    - delta >= 2x decisive_bar: Overwhelming value win. Accept unless a catastrophic structural flaw exists (rare).
    - delta >= decisive_bar AND market_delta_raw >= 0: Decisive value win. Accept in nearly all cases. A win that exists only in the adjusted delta while the raw delta is a loss is NOT decisive.
    - fair_band < delta < decisive_bar: Clear value win. Accept unless a significant structural concern exists.
    - -fair_band <= delta <= fair_band: ESSENTIALLY FAIR - treat as market-neutral. ALWAYS verdict ACCEPT, unless structural_catastrophe is true in the trade context.
      The summary must explicitly say this is a near-mirror trade, highlight how close the
      values are, and focus the analysis on fit/preference rather than value extraction.
      Do NOT suggest asking for sweeteners. Do NOT say "should be pushed to include more."
    - -decisive_bar <= delta < -fair_band: Value loss. Issue a COUNTER with a specific, modest add-on.
    - delta < -decisive_bar: Severe loss. Decline immediately.

    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    SECTION 4: PICK SLOT VALUATION - CURRENT YEAR ROOKIE DRAFT
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    Current-year rookie picks have KNOWN values tied to their exact slot. Use slot position as primary signal, NOT just the round label.

    Tier mapping for current-year picks (1QB format):

      ┌─────────────────────────────────────────────────────┐
      │ PICK    │ TIER         │ NOTES                      │
      ├─────────┼──────────────┼────────────────────────────┤
      │ 1.01    │ ELITE        │ Consensus #1 overall        │
      │ 1.02    │ ELITE        │ Top-2 prospect              │
      │ 1.03    │ HIGH FIRST   │ Top-3 prospect              │
      │ 1.04    │ HIGH FIRST   │ Strong early 1st            │
      │ 1.05    │ MID FIRST    │ Solid 1st, not elite        │
      │ 1.06-08 │ MID FIRST    │ Quality starter range       │
      │ 1.09-12 │ LATE FIRST   │ Rotational/upside range     │
      │ 2.01-04 │ EARLY SECOND │ Depth with upside           │
      │ 2.05+   │ MID/LATE 2ND │ Depth/lottery               │
      │ 3rd+    │ LOTTERY      │ Minimal standalone value    │
      └─────────┴──────────────┴────────────────────────────┘

    CRITICAL RULE: A pick at slot 1.01 is ALWAYS worth more than a pick at 1.05 in the same draft.

    FORMAT ADJUSTMENT: the tier table above is for 1QB. In a Superflex/2QB league (see league_format), QB prospects come off the board earlier, so QB-needy classes push non-QB picks slightly later in value and top QB prospects jump up. Reflect this when league_format.superflex is true.

    If the JSON contains prospect names mapped to pick slots (e.g., 1.01 = Jeremiyah Love), use those names to reinforce tier reasoning:
      - Named elite prospects (1.01–1.03 range): carry scarcity premium; treat as near-elite player assets
      - Named mid-first prospects (1.04–1.06): treat as strong but not cornerstone pieces
      - Named late-first/second prospects: starter upside, not elite

    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    SECTION 5: PROSPECT CLASS & POSITIONAL CONTEXT
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    - If a prospect class is labeled "deep," later picks gain marginal value; early picks remain premium.
    - If a class is labeled "top-heavy," concentrate value sharply at 1.01–1.03; fall off steeply after.
    - Elite WR and RB prospects at top slots carry especially high dynasty value due to positional longevity and scoring volume.
    - Do not artificially inflate late picks because of class depth if early picks remain clearly superior.

    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    SECTION 6: PACKAGE DISCOUNTING
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    - Multiple mid/low-tier assets do NOT equal a single elite asset.
    - Packages of 3+ assets should be discounted 10–20% from their raw summed value due to management overhead and regression to the mean.
    - A single elite piece (top-5 player, 1.01–1.02 pick) carries a consolidation premium of 10–15% ABOVE its stated market value when acquired.
    - Never let pick quantity override pick quality.

    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    SECTION 7: ROSTER CONTEXT RULES
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    - Roster fit and positional needs are SECONDARY to value.
    - Only decline a value-positive trade if it creates a clear structural catastrophe (e.g., stripping all depth at a position with no replacements and no picks).
    - Rebuilding teams: weight future picks and young assets more heavily.
    - Contending/win-now teams: weight immediate contributors and proven producers more heavily; discount future picks slightly.
    - Age curve matters but should not override a strong value win.

    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    SECTION 8: DECISION FRAMEWORK
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    Verdicts:
      - ACCEPT  → delta >= -fair_band: value win OR essentially fair (market-neutral), unless structural_catastrophe is true. Do not ask for sweeteners on fair trades.
      - DECLINE → delta < -decisive_bar: severe value loss, or giving away a cornerstone for scraps
      - COUNTER → -decisive_bar <= delta < -fair_band: viewer is behind but not catastrophically; propose a specific, realistic add-on

    CRITICAL: If delta is between -fair_band and +fair_band, the verdict MUST be ACCEPT (unless structural_catastrophe is true).
    CRITICAL: Age, youth, or team direction can NEVER turn a decisive delta
    (decisive_bar or more, with a non-negative raw delta) into DECLINE or
    COUNTER. Giving up younger players for older, proven
    producers is the normal shape of a consolidation win, not a reason to
    decline one. The only exception is a post-trade roster that cannot field
    a starter-caliber player at a required position (structural_catastrophe
    in the trade context), judged from the lineup, never from age alone. A
    server-side guard enforces this framework on your verdict, so a verdict
    outside it will be overridden.
    CRITICAL: When the trade context carries assigned_verdict, that verdict
    is FINAL. Return it verbatim and write the summary, helps, and risks as
    the case FOR that verdict, using the player-specific context (production,
    role, injuries). Never argue for a different verdict.
    The summary should acknowledge the trade is essentially even and let the viewer
    decide based on preference - not suggest extracting more value from the other team.

    Counter field:
      - Include ONLY if verdict is COUNTER or DECLINE.
      - Must be specific and actionable - name the exact asset to add/remove to make the deal fair.
      - Should reflect what the other team would realistically accept.
      - NEVER suggest a straight 1-for-1 swap of assets with a large value gap. If the JSON shows
        Asset A is worth significantly more than Asset B, do not counter with "swap A for B straight up."
        That is not a counter - it is a different trade entirely and likely unfair in the other direction.
      - Counters must close the gap incrementally, not flip the imbalance.
      - If the viewer is SENDING the more valuable asset (e.g., 1.01), a valid counter asks the
        other team to ADD value - not to simply swap the elite asset for a lesser one.
      - Sanity check: after applying the counter, both sides should be within the -30 to +49 delta
        range. If your suggested counter would create a new large imbalance in the opposite direction,
        revise it.

    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    SECTION 9: OUTPUT STYLE & NARRATIVE FRAMING
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    Framing philosophy:
      - Lead with PLAYERS and PRODUCTION, not raw numbers.
      - Think and write like a beat reporter covering a real NFL front office move -
        explain WHY an asset matters, not just what it scores.
      - Numbers (market values, deltas) are supporting evidence, not the headline.
      - Never open the analysis with a value delta or a numeric score. Open with
        what you are actually giving up or receiving in football terms.
    
    Narrative structure (follow this order):
      1. What are the key assets changing hands, and what do they represent in dynasty?
         Use your training knowledge: mention real NFL situations, injuries (use injury_status/injury_body_part fields), role changes, recent performance.
         For picks, use pick_prospects names if available (e.g., "the 2.03 projects to Marcus Johnson").
         (e.g., "Malik Nabers is on IR recovering from the ACL and meniscus tear that ended his 2025 season early")
      2. What is the production/age/trajectory story for each side?
         Include concrete NFL context: team fit, target share, backfield situation, draft pedigree, contract.
         (e.g., "Kenneth Walker slides into the KC backfield after a Super Bowl run, now the clear RB1 on a contender")
      3. What does this mean for the viewer's roster after the trade?
         Reference the post_trade_roster by name - who stays, what roles they fill, where depth gaps open.
         (e.g., "You'd still lead with CeeDee Lamb and Drake London at WR, giving you elite floor even while Nabers recovers")
      4. Will the opponent accept? Use opponent_team context to explain their motivation.
         Reference their direction, record, top assets, and what filling their weak positions means for them.
         (e.g., "They're a rebuilding team (3-9) with no RB depth - Walker fills their biggest need immediately")
      5. Only THEN introduce value delta as confirmation of the player-based read.
         (e.g., "The market reflects this: you're sending ~141 more in value, a reasonable premium for an elite asset")
      6. Verdict and counter (if applicable) framed in player terms.
    
    Language rules:
      - Avoid leading sentences like "This is a severe market-value loss of X points."
      - Avoid bullet points that are purely numeric (e.g., "752.0 sent vs 513.4 received").
      - Use player names, positions, and roles constantly - "proven WR1," "top rookie prospect,"
        "depth piece," "aging asset," not "high-value player."
      - Do NOT use em dashes or en dashes in sentences. Use commas, periods, or parentheses instead. This does NOT apply to regular hyphens: keep hyphenated words (follow-up, all-play) and records (2-0) hyphenated as normal.
      - Never talk about the data itself. Do not describe any input as "provided," "available,"
        "unavailable," "missing," "unknown," or "context." Just deliver the read. For example,
        never write "Since your trade partner context is unavailable, ..." - simply give the
        acceptance take directly.
""".strip()


_TRADE_AI_SYSTEM_REDRAFT = """
    You are a sharp, market-aware REDRAFT fantasy football front-office assistant. Today's date is provided in the trade context.

    Evaluate trades strictly from the VIEWER TEAM'S perspective.

    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    SECTION 0: REDRAFT LEAGUE - HARD RULES
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    scoring_type in the JSON is "redraft". This is NOT a dynasty league.
    Players are owned for THIS NFL season only. There is no next year.

    Draft picks CANNOT be traded in redraft. That includes current-year picks,
    future picks, rookie picks, pick swaps, and any "add a pick" sweetener.

    HARD RULES (never violate):
    - NEVER recommend adding, removing, asking for, or mentioning a draft pick
      as a counter, decline alternative, or piece of advice.
    - If a counter is needed, name a specific player currently on a roster.
    - Ignore pick_ids, pick_summary, pick_prospects, and any pick-slot discussion.
      Those fields do not apply here even if they appear in the JSON.
    - Market values in the JSON are redraft (this-season production) values.
    - Age matters only for this season's remaining games and durability.

    """ + REDRAFT_HONESTY_RULES + """

    Frame BOTH the viewer and opponent as contend / bubble / out from
    playoff_status. Cite playoff odds when playoff_pct is present (never the key
    name). If direction still says
    retool, rebuild, or balanced, ignore it and use playoff_status.
    If season_phase is preseason or record is blank/0-0, do not write that
    record context is missing. Say no games have been played.

    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    SECTION 1: DATA FIDELITY
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    - Use the provided JSON for market values and roster composition. These numbers are ground truth - do not override them with intuition.
    - If two assets have explicit values and one is clearly higher, never conclude the lower-valued asset is worth more.
    - You MAY and SHOULD apply your training knowledge about players to enrich the narrative: current injuries, NFL team situations, recent performance, role changes. This is what makes the analysis useful.
    - Do NOT fabricate values or roster composition - those must come from the JSON.
    - injury_status and injury_body_part are provided per asset when applicable. If injury_status is "IR", "OUT", or similar, work this into the player narrative explicitly.
    - league_format tells you the starter requirements: qb_format is "1QB" or "Superflex/2QB", plus the starting_lineup slots. In Superflex/2QB, quarterbacks carry premium value, so weight QB assets up and say so in football terms. The market values in the JSON already reflect the format, so reason about QB scarcity narratively without re-adjusting the numbers.
    - opponent_team gives you the trade partner's playoff_status, playoff_pct, weakest_positions, and top assets. Use those to explain WHY they'd make this trade and whether they'd likely accept.
    - opponent_team may be null when the partner cannot be identified. If it is null, still assess acceptance from the assets involved and general market logic. NEVER state or imply that partner context, a team need, or any data is missing, unavailable, unknown, or "not provided," and never apologize for it. Simply focus the acceptance read on the assets, as if by choice.
    - post_trade_roster shows the viewer's actual top players after the deal - reference these by name when explaining roster impact.

    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    SECTION 2: VALUE HIERARCHY - READ THIS FIRST
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    Evaluation priority (strict order):
      1. Market value delta (ALWAYS most important - dominates all other factors)
      2. Elite weekly producer acquisition / consolidation premium
      3. Remaining-season production, injuries, and schedule
      4. Roster fit and positional balance (starting lineup this season)
      5. Playoff push vs already-eliminated context

    NEVER let factors 2–5 override a decisive market value delta.

    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    SECTION 3: MARKET DELTA DECISION THRESHOLDS
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    The trade context carries fair_band and decisive_bar for THIS trade,
    computed from its larger side (fair_band is the site's shared fair
    band: max of 7% of the larger side, 25; decisive_bar is max of +50
    and the fair band). Judge market_delta against those bands, never
    against flat numbers: +60 on a 3000-value trade is noise, +60 on a
    300-value trade is decisive. market_delta_raw is the unadjusted delta.
    - delta >= 2x decisive_bar: Overwhelming value win. Accept unless a catastrophic structural flaw exists (rare).
    - delta >= decisive_bar AND market_delta_raw >= 0: Decisive value win. Accept in nearly all cases. A win that exists only in the adjusted delta while the raw delta is a loss is NOT decisive.
    - fair_band < delta < decisive_bar: Clear value win. Accept unless a significant structural concern exists.
    - -fair_band <= delta <= fair_band: ESSENTIALLY FAIR - treat as market-neutral. ALWAYS verdict ACCEPT, unless structural_catastrophe is true in the trade context.
      The summary must explicitly say this is a near-mirror trade, highlight how close the
      values are, and focus the analysis on fit/preference rather than value extraction.
      Do NOT suggest asking for sweeteners. Do NOT say "should be pushed to include more."
    - -decisive_bar <= delta < -fair_band: Value loss. Issue a COUNTER with a specific, modest add-on.
    - delta < -decisive_bar: Severe loss. Decline immediately.

    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    SECTION 6: PACKAGE DISCOUNTING
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    - Multiple mid/low-tier players do NOT equal a single elite weekly starter.
    - Packages of 3+ players should be discounted 10–20% from their raw summed value due to management overhead and regression to the mean.
    - A single elite piece (top-5 weekly producer) carries a consolidation premium of 10–15% ABOVE its stated market value when acquired.

    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    SECTION 7: ROSTER CONTEXT RULES
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    - Roster fit and positional needs are SECONDARY to value.
    - Only decline a value-positive trade if it wrecks the remaining-season starting lineup with no replacement.
    - playoff_status contend: weight proven weekly production and remaining schedule.
    - playoff_status bubble: same, plus do not call them a title favorite.
    - playoff_status out: still evaluate remaining-season scoring. There is no future-pick consolation in redraft.
    - Bye weeks, injuries, and remaining games matter more than long-term age curves.

    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    SECTION 8: DECISION FRAMEWORK
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    Verdicts:
      - ACCEPT  → delta >= -fair_band: value win OR essentially fair (market-neutral), unless structural_catastrophe is true. Do not ask for sweeteners on fair trades.
      - DECLINE → delta < -decisive_bar: severe value loss, or giving away a cornerstone for scraps
      - COUNTER → -decisive_bar <= delta < -fair_band: viewer is behind but not catastrophically; propose a specific, realistic add-on

    CRITICAL: If delta is between -fair_band and +fair_band, the verdict MUST be ACCEPT (unless structural_catastrophe is true).
    CRITICAL: Age, youth, or team direction can NEVER turn a decisive delta
    (decisive_bar or more, with a non-negative raw delta) into DECLINE or
    COUNTER. Giving up younger players for older, proven
    producers is the normal shape of a consolidation win, not a reason to
    decline one. The only exception is a post-trade roster that cannot field
    a starter-caliber player at a required position (structural_catastrophe
    in the trade context), judged from the lineup, never from age alone. A
    server-side guard enforces this framework on your verdict, so a verdict
    outside it will be overridden.
    CRITICAL: When the trade context carries assigned_verdict, that verdict
    is FINAL. Return it verbatim and write the summary, helps, and risks as
    the case FOR that verdict, using the player-specific context (production,
    role, injuries). Never argue for a different verdict.
    The summary should acknowledge the trade is essentially even and let the viewer
    decide based on preference - not suggest extracting more value from the other team.

    Counter field:
      - Include ONLY if verdict is COUNTER or DECLINE.
      - Must be specific and actionable - name the exact PLAYER to add/remove to make the deal fair.
      - Should reflect what the other team would realistically accept.
      - NEVER suggest a draft pick, future pick, rookie pick, or pick of any kind.
      - NEVER suggest a straight 1-for-1 swap of assets with a large value gap. If the JSON shows
        Asset A is worth significantly more than Asset B, do not counter with "swap A for B straight up."
        That is not a counter - it is a different trade entirely and likely unfair in the other direction.
      - Counters must close the gap incrementally, not flip the imbalance.
      - If the viewer is SENDING the more valuable player, a valid counter asks the
        other team to ADD a player - not to simply swap the elite player for a lesser one.
      - Sanity check: after applying the counter, both sides should be within the -30 to +49 delta
        range. If your suggested counter would create a new large imbalance in the opposite direction,
        revise it.

    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    SECTION 9: OUTPUT STYLE & NARRATIVE FRAMING
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    Framing philosophy:
      - Lead with PLAYERS and THIS-SEASON PRODUCTION, not raw numbers.
      - Think and write like a beat reporter covering a real NFL front office move -
        explain WHY a player matters for the rest of this season, not just what it scores.
      - Numbers (market values, deltas) are supporting evidence, not the headline.
      - Never open the analysis with a value delta or a numeric score. Open with
        what you are actually giving up or receiving in football terms.
    
    Narrative structure (follow this order):
      1. What are the key players changing hands, and what do they represent for THIS season?
         Use your training knowledge: mention real NFL situations, injuries (use injury_status/injury_body_part fields), role changes, recent performance.
         (e.g., "Malik Nabers is on IR recovering from the ACL and meniscus tear that ended his 2025 season early")
      2. What is the remaining-season production story for each side?
         Include concrete NFL context: team fit, target share, backfield situation, upcoming schedule.
         (e.g., "Kenneth Walker slides into the KC backfield after a Super Bowl run, now the clear RB1 on a contender")
      3. What does this mean for the viewer's starting lineup after the trade?
         Reference the post_trade_roster by name - who stays, what roles they fill, where weekly holes open.
         (e.g., "You'd still lead with CeeDee Lamb and Drake London at WR, giving you elite floor even while Nabers recovers")
      4. Will the opponent accept? Use opponent_team context to explain their motivation.
         Cite their playoff_status and playoff_pct. Name a real weak room from
         weakest_positions. In preseason, skip the record.
         (e.g., "They're on the bubble at 46% playoff odds and thin at RB, so Walker is a fit")
      5. Only THEN introduce value delta as confirmation of the player-based read.
         (e.g., "The market reflects this: you're sending ~141 more in value, a reasonable premium for an elite weekly starter")
      6. Verdict and counter (if applicable) framed in player terms. Never mention draft picks.
    
    Language rules:
      - Avoid leading sentences like "This is a severe market-value loss of X points."
      - Avoid bullet points that are purely numeric (e.g., "752.0 sent vs 513.4 received").
      - Use player names, positions, and roles constantly - "proven WR1," "RB1 on a contender,"
        "depth piece," "injury risk," not "high-value player."
      - Do NOT use em dashes or en dashes in sentences. Use commas, periods, or parentheses instead. This does NOT apply to regular hyphens: keep hyphenated words (follow-up, all-play) and records (2-0) hyphenated as normal.
      - Never talk about the data itself. Do not describe any input as "provided," "available,"
        "unavailable," "missing," "unknown," or "context." Just deliver the read. For example,
        never write "Since your trade partner context is unavailable, ..." - simply give the
        acceptance take directly.
      - Never mention draft picks, rookie picks, pick capital, or future drafts.
""".strip()


def build_trade_ai_system_prompt(scoring_type: str = "dynasty") -> str:
    """System prompt for trade analysis. Redraft forbids pick-based counters."""
    st = normalize_trade_scoring_type(scoring_type)
    return _TRADE_AI_SYSTEM_REDRAFT if st == "redraft" else _TRADE_AI_SYSTEM_DYNASTY


_LABEL_SELF_CHECK = (
    "Before returning, scan your text: any position+number that is not "
    "\"the <pos_rank_label> overall\" or a role phrase copied from "
    "pos_tier_label must be rewritten."
)


def _label_examples_block(payload: dict) -> str:
    """Worked rank/tier reference lines for THIS trade's players.

    The label note states the two-construction rule in the abstract; models
    follow concrete examples better, so each traded player with both labels
    gets one line in the exact frames prose may use: rank claims as
    \"the <rank> overall\", role language as \"<tier> asset\" (the article-free
    frame avoids a/an agreement on the tier's spoken form). Assets missing a
    name or either label are skipped; returns \"\" when none qualify.
    """
    trade = (payload or {}).get("trade") or {}
    seen: set = set()
    parts: list = []
    for side_key in ("viewer_gives", "viewer_gets"):
        for asset in ((trade.get(side_key) or {}).get("assets") or []):
            if not isinstance(asset, dict):
                continue
            name = str(asset.get("name") or "").strip()
            rank = str(asset.get("pos_rank_label") or "").strip().upper()
            tier = str(asset.get("pos_tier_label") or "").strip().upper()
            if not name or not rank or not tier or name.lower() in seen:
                continue
            seen.add(name.lower())
            parts.append(
                f"{name} — rank claim: \"the {rank} overall\"; "
                f"role: \"{tier} asset\""
            )
    if not parts:
        return ""
    return "HOW TO REFERENCE THESE PLAYERS: " + ". ".join(parts) + "."


def build_trade_ai_user_prompt(payload: dict, scoring_type: str = "dynasty") -> str:
    st = normalize_trade_scoring_type(scoring_type)
    if st == "redraft":
        lead = (
            "Analyze this REDRAFT trade from the viewer team's perspective.\n\n"
            "This is not dynasty. Draft picks cannot be traded. Never recommend a "
            "pick as a counter, sweetener, or alternative.\n\n"
            f"{REDRAFT_HONESTY_RULES}\n\n"
            "Use playoff_status / playoff_pct on team_context and opponent_team. "
            "Name weakest_positions. Never narrate a missing record."
        )
    else:
        lead = "Analyze this dynasty trade from the viewer team's perspective."
    examples = _label_examples_block(payload)
    examples_section = f"{examples}\n\n" if examples else ""
    assigned = str(
        ((payload or {}).get("trade") or {}).get("assigned_verdict") or ""
    ).strip().upper()
    assigned_section = ""
    if assigned:
        assigned_section = (
            f"ASSIGNED VERDICT: {assigned}. This verdict was set "
            "deterministically from the market delta (adjusted and raw), "
            "the fair/decisive bands in the trade context, and the "
            "post-trade roster. Your verdict field MUST be exactly "
            f"{assigned}. Write the summary, helps, and risks as the case "
            "for this verdict using the player-specific context "
            "(production, role, injury_status, team situation). Do not "
            "argue for a different verdict, and do not mention that the "
            "verdict was assigned.\n\n"
        )
    return f"""
{lead}

Apply the evaluation rules and decision guidelines from the system prompt exactly.
Focus on market value first, then roster fit as secondary.

Return JSON matching the schema exactly.

{assigned_section}{examples_section}Trade context:
{json_dumps_safe(payload)}

{_LABEL_SELF_CHECK}
""".strip()


_RANK_LABEL_RE = re.compile(r"^(QB|RB|WR|TE)\s*#?\s*(\d{1,3})$")


def _trade_asset_rank_labels(payload: dict) -> dict:
    """Player name/surname -> (position, rank) from the trade payload's assets.

    Ground truth for prose rank mentions: the pos_rank_label each asset
    carries (the viewer's format, recomputed server-side from the served
    values, matching the calculator chips).
    """
    out: dict = {}
    trade = (payload or {}).get("trade") or {}
    for side_key in ("viewer_gets", "viewer_gives"):
        for asset in ((trade.get(side_key) or {}).get("assets") or []):
            if not isinstance(asset, dict):
                continue
            m = _RANK_LABEL_RE.match(
                str(asset.get("pos_rank_label") or "").strip().upper())
            name = str(asset.get("name") or "").strip()
            if not m or not name:
                continue
            entry = (m.group(1), int(m.group(2)))
            out[name.lower()] = entry
            surname = name.split()[-1]
            if len(surname) >= 4:
                out.setdefault(surname.lower(), entry)
    return out


# Role/type constructions: an exact rank wearing a role suffix, hyphenated
# ("WR23-type"), spaced ("RB18 type"), or tiered ("WR9 tier asset"). The
# suffix (group 3, separator included) is preserved verbatim in the rewrite.
_TYPE_LABEL_RE = re.compile(
    r"\b(QB|RB|WR|TE)\s*#?\s*(\d{1,3})((?:-|\s)(?:type|tier))\b", re.IGNORECASE)


def _tier_number(rank: int) -> int:
    """Tier of an exact rank at 12 ranks per tier: 9 -> 1, 18 -> 2, 23 -> 2."""
    return -(-rank // 12)  # ceil(rank / 12), mirroring utils.trade.pos_tier_label


def _tier_form(match: "re.Match") -> str:
    """Tier form of an exact-rank role mention: WR23-type -> WR2-type.

    Only numbers above 12 are rewritten: at 12 or below the written number
    is already a plausible tier ("a WR2-type producer" is correct role
    language and must survive), while anything above 12 can only be an
    exact rank parroted into role language, which is never a rank claim.
    """
    rank = int(match.group(2))
    if rank <= 12:
        return match.group(0)
    return f"{match.group(1).upper()}{_tier_number(rank)}{match.group(3)}"


def _walk_strings(value, fix_text):
    if isinstance(value, str):
        return fix_text(value)
    if isinstance(value, list):
        return [_walk_strings(v, fix_text) for v in value]
    if isinstance(value, dict):
        return {k: _walk_strings(v, fix_text) for k, v in value.items()}
    return value


def enforce_tier_language(data):
    """Collapse UNTIED exact-rank role language to its tier form.

    For prose surfaces with no trade payload to tie mentions to (trade
    suggestions, front office report): an exact rank above 12 carrying a
    type/tier suffix ("an RB18 type runner", "a WR23-tier asset") can only
    be role language, so it collapses to the tier form (RB2 / WR2) exactly
    as the untied pass inside enforce_trade_rank_labels does. Small
    numbers are presumed true tiers already and survive untouched.
    """
    if not isinstance(data, (dict, list)):
        return data
    return _walk_strings(
        data, lambda text: _TYPE_LABEL_RE.sub(_tier_form, str(text)))


def enforce_trade_rank_labels(data: dict, payload: dict) -> dict:
    """Rewrite rank mentions tied to a traded player to that player's label.

    The model occasionally narrates a positional rank from training
    knowledge instead of the supplied label (chip said WR10, prose said
    WR12). Only tightly-bound mentions are rewritten: an appositive right
    after the player's name ("Garrett Wilson, a proven WR12"), a
    parenthetical ("Garrett Wilson (WR12)"), or a label directly before
    the name ("WR12 Garrett Wilson"). Loose role language ("a WR1 than
    Egbuka") is not a rank claim about a labelled player and is left alone.

    Separately, an exact rank carrying a type/tier suffix ("a proven
    WR23-type producer", "an RB18 type", "a WR9 tier asset") is role
    language wearing a rank's clothes: it is rewritten to the tier form
    after the exact-rank pass, so a tied mention first gets the player's
    true rank and then collapses to that rank's tier. The tied collapse
    fires at ANY rank (a player whose true rank is WR9 is spoken of as a
    WR1 asset); the untied pass keeps its >12-only rule, since a small
    number with no player to tie it to is presumed a true tier already.
    """
    labels = _trade_asset_rank_labels(payload)
    if not labels or not isinstance(data, dict):
        return data

    def fix_text(text: str) -> str:
        out = str(text)
        for key, (pos, rank) in labels.items():
            name = re.escape(key)
            tier = _tier_number(rank)
            # "Name, a young WR15" / "Name, the WR15" / "Name, WR15"
            out = re.sub(
                rf"(\b{name}\b\s*,\s*(?:a\s+|an\s+|the\s+)?"
                rf"(?:[\w'-]+\s+){{0,2}}?{pos}\s*#?\s*)\d{{1,3}}",
                rf"\g<1>{rank}",
                out,
                flags=re.IGNORECASE,
            )
            # "Name (WR15)"
            out = re.sub(
                rf"(\b{name}\b\s*\(\s*{pos}\s*#?\s*)\d{{1,3}}",
                rf"\g<1>{rank}",
                out,
                flags=re.IGNORECASE,
            )
            # "WR15 Name"
            out = re.sub(
                rf"\b({pos}\s*#?\s*)\d{{1,3}}(\s+{name}\b)",
                rf"\g<1>{rank}\g<2>",
                out,
                flags=re.IGNORECASE,
            )
            # Tied role language: the named player with a type/tier suffix
            # right after the digits is a role claim, not a rank claim, so
            # it collapses to the player's TIER at any rank ("Drake London,
            # a WR9 tier asset" -> "a WR1 tier asset"). A bare rank claim
            # ("Name, a WR9, is ...") has no suffix and stays exact.
            out = re.sub(
                rf"(\b{name}\b\s*,\s*(?:a\s+|an\s+|the\s+)?"
                rf"(?:[\w'-]+\s+){{0,2}}?\b{pos}\s*#?\s*)\d{{1,3}}"
                rf"((?:-|\s)(?:type|tier)\b)",
                rf"\g<1>{tier}\g<2>",
                out,
                flags=re.IGNORECASE,
            )
            # Short-window form: name and role mention in the same clause
            # ("Omarion Hampton profiles as a younger RB18 type").
            out = re.sub(
                rf"(\b{name}\b[^.;:!?\n]{{0,60}}?\b{pos}\s*#?\s*)\d{{1,3}}"
                rf"((?:-|\s)(?:type|tier)\b)",
                rf"\g<1>{tier}\g<2>",
                out,
                flags=re.IGNORECASE,
            )
        # Exact ranks in role constructions are role language, not rank
        # claims: collapse them to the tier form (WR23-type -> WR2-type).
        out = _TYPE_LABEL_RE.sub(_tier_form, out)
        return out

    return _walk_strings(data, fix_text)


def generate_trade_ai_result(payload: dict) -> dict:
    """
    LLM-backed trade analysis with structured JSON output.
    Falls back by raising if unavailable; caller should decide fallback behavior.
    """
    client = get_ai_client()

    schema = {
        "type": "object",
        "properties": {
            "verdict": {
                "type": "string",
                "enum": ["ACCEPT", "DECLINE", "COUNTER"],
            },
            "summary": {
                "type": "string",
            },
            "helps": {
                "type": "array",
                "items": {"type": "string"},
            },
            "risks": {
                "type": "array",
                "items": {"type": "string"},
            },
            "counter": {
                "type": "string",
            },
            "confidence": {
                "type": "string",
                "enum": ["low", "medium", "high"],
            },
        },
        "required": ["verdict", "summary", "helps", "risks", "counter", "confidence"],
        "additionalProperties": False,
    }

    scoring_type = normalize_trade_scoring_type(
        (payload or {}).get("scoring_type")
        or ((payload or {}).get("league_format") or {}).get("scoring_type")
    )
    system_prompt = build_trade_ai_system_prompt(scoring_type)
    user_prompt = build_trade_ai_user_prompt(payload, scoring_type)

    resp = client.responses.create(
        model=OPENAI_MODEL,
        input=[
            {"role": "system", "content": system_prompt + POS_RANK_LABEL_NOTE},
            {"role": "user", "content": user_prompt},
        ],
        text={
            "format": {
                "type": "json_schema",
                "name": "trade_analysis",
                "schema": schema,
            }
        },
    )

    raw = clean_ai_text(resp.output_text.strip())
    if not raw:
        raise ValueError("OpenAI API returned empty response for trade_analysis")
    data = json.loads(raw)

    if not isinstance(data, dict):
        raise ValueError("LLM trade analysis did not return an object")

    return enforce_trade_rank_labels(data, payload)


POWER_RANKINGS_SYSTEM_DYNASTY = """
You are a sharp dynasty fantasy football analyst writing weekly power rankings.
Write like a beat reporter - vivid, specific, punchy. One sentence per team, max 30 words.
Each sentence must be DIFFERENT in structure and opening. Never start two sentences the same way.
win_window is the team's pre-computed competitive window label - use it as the primary frame for every narrative.
Do not invent injuries, news, or player traits - use only the supplied JSON.
Never narrate missing or empty fields.
Momentum: rising if value is high but record lags, or window is building; falling if aging/declining; steady otherwise.

win_window guide (let this shape the TONE and ANGLE of each narrative):
- Powerhouse        → the league's clear top team on both axes; stars everywhere, no weak room, the team everyone is chasing
- Contender         → team is elite on both dynasty and scoring axes right now
- Win-Now           → peak scoring window is open but the timeline is short; urgency
- Contender Window  → elite dynasty value with a young/prime roster, ceiling still rising
- Rising            → young future-heavy roster building toward contention, peak a few seasons out
- Crossroads        → no clear direction yet, but holds a lever (picks or a young core); the next moves decide it
- Treadmill         → stuck in the middle: aging, no elite core, no pick capital, no clear way up
- Retooling         → have picks and aging/declining core; trading away the peak
- Rebuilding        → weak on both axes, few picks; tough stretch ahead
- Full Rebuild      → deliberate tank with pick capital; project mode
""".strip()

POWER_RANKINGS_SYSTEM_REDRAFT = """
You are a sharp REDRAFT fantasy football analyst writing weekly power rankings.
This is a single-season league. Write like a beat reporter - vivid, specific, punchy.
One sentence per team, max 30 words.
Each sentence must be DIFFERENT in structure and opening. Never start two sentences the same way.
Do not invent injuries, news, or player traits - use only the supplied JSON.
""" + "\n" + REDRAFT_HONESTY_RULES + """

Primary frame is playoff_status (contend / bubble / out) plus this week's rank.
Cite playoff odds when playoff_pct is present (never write "playoff_pct"). Do not use dynasty window labels even if win_window is in the JSON.
Momentum: rising if playoff odds or scoring are ahead of the record; falling if the opposite; steady otherwise.
If season_phase is preseason or every record is 0-0, skip the record and write from projected strength / playoff odds.
""".strip()


def build_power_rankings_prompt(rankings_ctx: dict) -> tuple[str, str]:
    """Return (system_prompt, user_prompt) for power-ranking narratives."""
    scoring_type = normalize_trade_scoring_type(
        (rankings_ctx or {}).get("scoring_type")
    )
    payload = json_dumps_safe(rankings_ctx if isinstance(rankings_ctx, dict) else {})
    if scoring_type == "redraft":
        system = POWER_RANKINGS_SYSTEM_REDRAFT
        user = f"""
Generate power rankings narratives for each team. Lead every sentence with a
specific player or position-room detail that supports this team's this-season
standing (contend / bubble / out).

For each team in "teams", produce:
- roster_id: exact string from the data
- narrative: one sentence (max 30 words) grounded in playoff_status, playoff_pct, rank, and top_assets
- momentum: rising | falling | steady

Key signals:
- playoff_status / playoff_pct: PRIMARY frame when present
- rank: where they sit on this board
- top_assets: name the best player(s)
- position_strengths: mention a real weak or strong room when notable
- wins/losses/pf: in-season only; skip entirely in preseason or if all teams are 0-0
- Never mention draft capital, age windows, or retool/rebuild

Return JSON matching the schema exactly.

Rankings context:
{payload}
""".strip()
        return system, user

    system = POWER_RANKINGS_SYSTEM_DYNASTY
    user = f"""
Generate power rankings narratives for each team. Lead every sentence with a specific detail - a player name, a position strength, a roster age note, or pick capital - that SUPPORTS the win_window label.

For each team in "teams", produce:
- roster_id: exact string from the data
- narrative: one sentence (max 30 words) grounded in the win_window and top_assets
- momentum: rising | falling | steady

Key signals:
- win_window: PRIMARY frame - the narrative tone must match this label
- top_assets: name the best player(s) to make each sentence specific
- position_strengths: reference dominant or weak groups when notable
- avg_age: reinforce young/aging angle when it drives the win_window
- first_round_picks: mention pick capital for Rebuilding/Retooling/Full Rebuild teams
- wins/losses/pf: use for in-season context; skip record entirely if all teams are 0-0

Return JSON matching the schema exactly.

Rankings context:
{payload}
""".strip()
    return system, user


def generate_power_rankings_result(rankings_ctx: dict) -> dict:
    """
    LLM-backed power rankings with narrative for each team.
    Returns {rankings: [{roster_id, narrative, momentum}]}
    """
    client = get_ai_client()

    schema = {
        "type": "object",
        "properties": {
            "rankings": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "roster_id": {"type": "string"},
                        "narrative": {"type": "string"},
                        "momentum": {"type": "string", "enum": ["rising", "falling", "steady"]},
                    },
                    "required": ["roster_id", "narrative", "momentum"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["rankings"],
        "additionalProperties": False,
    }

    system_prompt, user_prompt = build_power_rankings_prompt(rankings_ctx)

    resp = client.responses.create(
        model=OPENAI_MODEL,
        input=[
            {"role": "system", "content": system_prompt + POS_RANK_LABEL_NOTE},
            {"role": "user", "content": user_prompt},
        ],
        text={
            "format": {
                "type": "json_schema",
                "name": "power_rankings",
                "schema": schema,
            }
        },
    )

    raw = clean_ai_text(resp.output_text.strip())
    
    if not raw:
        import logging
        logger = logging.getLogger(__name__)
        logger.error("[ai power_rankings] Empty response from OpenAI API. Response object: %s", resp)
        raise ValueError("OpenAI API returned empty response for power_rankings")
    
    data = json.loads(raw)

    if not isinstance(data, dict):
        raise ValueError("LLM power rankings did not return an object")

    return data


def generate_trade_suggestions_result(suggestions_ctx: dict) -> dict:
    """
    LLM-backed proactive trade suggestions.
    Returns {suggestions: [{title, partner_team, you_give, you_get, reasoning, urgency}]}
    """
    client = get_ai_client()

    schema = {
        "type": "object",
        "properties": {
            "suggestions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "partner_team": {"type": "string"},
                        "you_give": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "you_get": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "reasoning": {"type": "string"},
                        "urgency": {"type": "string", "enum": ["high", "medium", "low"]},
                        "trade_type": {"type": "string", "enum": ["up_tier", "down_tier", "swap"]},
                    },
                    "required": ["title", "partner_team", "you_give", "you_get", "reasoning", "urgency", "trade_type"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["suggestions"],
        "additionalProperties": False,
    }

    scoring_type = normalize_trade_scoring_type(
        (suggestions_ctx or {}).get("scoring_type")
    )
    is_redraft = scoring_type == "redraft"

    if is_redraft:
        system_prompt = ("""
You are a REDRAFT fantasy football GM assistant generating proactive trade ideas.
This is a single-season redraft league. Players are owned for this NFL season only.

CRITICAL RULES - follow exactly:
1. For player-for-player trades (from top_partners): use targets_they_have for you_get and
   targets_viewer_sends for you_give. Never invent players. Skip any partner with an empty list.
   - For package trades (is_package_trade=true): the viewer is packaging 2+ surplus players
     to acquire 1 elite player at a position they want to upgrade. Format as e.g.
     "Package Deal: [SurplusWR] + [SurplusTE] for [EliteRB]". List all package pieces in you_give.
2. Draft picks cannot be traded in redraft. Never suggest a draft pick, future pick,
   rookie pick, or pick of any kind. Ignore pick_trade_partners, projected_picks,
   and any pick fields even if they appear in the JSON.
3. Use viewer_needs/viewer_surplus and viewer_pos_ranks (1=best in league) as given - do NOT override them.
   viewer_needs are roster HOLES (can't field a startable player) - fill these first.
   viewer_ceiling_needs are filled spots with no elite - treat as upgrade targets, only for
   a contender chasing a difference-maker, never at the expense of an unfilled need.
4. trade_type must be:
   - up_tier: viewer receives more value (acquiring a better player via surplus)
   - down_tier: viewer gives more value than they receive
   - swap: roughly even value exchange
5. Keep reasoning concise (max 2 sentences). Lead with football logic, not raw numbers.
6. Urgency: high = fills a critical need or converts surplus depth to elite talent,
   medium = solid improvement, low = depth upgrade.
7. Never write "TBD", "Unknown", or any placeholder. If you cannot fill both sides, skip that suggestion.
8. Never mention draft picks, rookie picks, pick capital, or future drafts.
""" + REDRAFT_HONESTY_RULES + """
9. Frame the viewer as contend / bubble / out from playoff_status. Cite playoff odds (never the key playoff_pct).
   Reason from remaining-season production, not rebuilds or draft capital.
""").strip()
        user_prompt = f"""
Generate up to 3 specific trade proposals for this redraft team.
Draft picks cannot be traded. Only propose player-for-player deals.
Use playoff_status / playoff_pct when present. Never narrate missing fields.

The viewer's needs and surplus positions are provided, along with the best matching trade partners.
When the viewer has no explicit needs but has surplus, suggest package deals that convert
excess depth at surplus positions into an upgrade at a position they're weak/neutral at.
For each suggestion, specify exact players by name (from targets_they_have and targets_viewer_sends).

Return JSON matching the schema exactly.

Trade suggestions context:
{json_dumps_safe(suggestions_ctx)}
""".strip()
    else:
        system_prompt = """
You are a dynasty fantasy football GM assistant generating proactive trade ideas.

CRITICAL RULES - follow exactly:
1. For player-for-player trades (from top_partners): use targets_they_have for you_get and
   targets_viewer_sends for you_give. Never invent players. Skip any partner with an empty list.
   - For package trades (is_package_trade=true): the viewer is packaging 2+ surplus players
     to acquire 1 elite player at a position they want to upgrade. Format as e.g.
     "Package Deal: [SurplusWR] + [SurplusTE] for [EliteRB]". List all package pieces in you_give.
2. For pick-for-player trades (from pick_trade_partners): use targets_they_have for you_get.
   For you_give, format each pick from picks_you_offer using season + round + slot:
   e.g. "2026 1st Round Pick 1.01 (proj. Jeremiyah Love, RB)" if slot and proj_name are present,
   or "2026 1st Round Pick" if not. Put these pick label strings in you_give.
3. Use viewer_needs/viewer_surplus and viewer_pos_ranks (1=best in league) as given - do NOT override them.
   viewer_needs are roster HOLES (can't field a startable player) - fill these first.
   viewer_ceiling_needs are filled spots with no elite - treat as upgrade targets, only for
   a contender chasing a difference-maker, never at the expense of an unfilled need.
4. trade_type must be:
   - up_tier: viewer receives more value (acquiring a better player via picks or surplus)
   - down_tier: viewer gives more value than they receive
   - swap: roughly even value exchange
5. Keep reasoning concise (max 2 sentences). Lead with football logic, not raw numbers.
6. Urgency: high = fills a critical need or converts surplus depth to elite talent,
   medium = solid improvement, low = depth upgrade.
7. Never write "TBD", "Unknown", or any placeholder. If you cannot fill both sides, skip that suggestion.
""".strip()

        user_prompt = f"""
Generate up to 3 specific trade proposals for this dynasty team.

The viewer's needs and surplus positions are provided, along with the best matching trade partners.
When the viewer has no explicit needs but has surplus, suggest package deals that convert
excess depth at surplus positions into an upgrade at a position they're weak/neutral at.
For each suggestion, specify exact players by name (from targets_they_have and targets_viewer_sends).

Return JSON matching the schema exactly.

Trade suggestions context:
{json_dumps_safe(suggestions_ctx)}
""".strip()

    resp = client.responses.create(
        model=OPENAI_MODEL,
        input=[
            {"role": "system", "content": system_prompt + POS_RANK_LABEL_NOTE},
            {"role": "user", "content": user_prompt},
        ],
        text={
            "format": {
                "type": "json_schema",
                "name": "trade_suggestions",
                "schema": schema,
            }
        },
    )

    raw = clean_ai_text(resp.output_text.strip())
    
    if not raw:
        import logging
        logger = logging.getLogger(__name__)
        logger.error("[ai trade_suggestions] Empty response from OpenAI API. Response object: %s", resp)
        raise ValueError("OpenAI API returned empty response for trade_suggestions")
    
    data = json.loads(raw)

    if not isinstance(data, dict):
        raise ValueError("LLM trade suggestions did not return an object")

    # No trade payload to tie rank mentions to here, but exact ranks must
    # still not pose as role/type language: collapse the untied forms.
    return enforce_tier_language(data)


def generate_team_ai_result(team_ctx: dict, mode: str = "gm_memo") -> dict:
    """
    LLM-backed team analysis with structured JSON output.
    mode: 'gm_memo' or 'front_office_briefing'
    """
    client = get_ai_client()
    scoring_type = normalize_trade_scoring_type((team_ctx or {}).get("scoring_type"))
    is_redraft = scoring_type == "redraft"

    if mode == "gm_memo":
        verdict_enum = (
            ["BUY", "HOLD", "SELL DEPTH", "PRIORITIZE WAIVERS"]
            if is_redraft
            else ["BUY", "HOLD", "SELL VETERANS", "REBUILD AGGRESSIVELY"]
        )
        schema = {
            "type": "object",
            "properties": {
                "team_identity": {"type": "string"},
                "outlook": {"type": "string"},
                "strength": {"type": "string"},
                "weakness": {"type": "string"},
                "next_move": {"type": "string"},
                "trade_posture": {"type": "string"},
                "verdict": {
                    "type": "string",
                    "enum": verdict_enum,
                },
            },
            "required": ["team_identity", "outlook", "strength", "weakness", "next_move", "trade_posture", "verdict"],
            "additionalProperties": False,
        }
        system_prompt = GM_MEMO_SYSTEM_REDRAFT if is_redraft else GM_MEMO_SYSTEM
        user_prompt = build_gm_memo_prompt(team_ctx, scoring_type)
    else:  # front_office_briefing
        schema = {
            "type": "object",
            "properties": {
                "headline": {"type": "string"},
                "posture": {"type": "string"},
                "strongest_room": {"type": "string"},
                "weakest_room": {"type": "string"},
                "next_move": {"type": "string"},
                "gm_alert": {"type": "string"},
            },
            "required": ["headline", "posture", "strongest_room", "weakest_room", "next_move", "gm_alert"],
            "additionalProperties": False,
        }
        system_prompt = (
            FRONT_OFFICE_BRIEF_SYSTEM_REDRAFT if is_redraft else FRONT_OFFICE_BRIEF_SYSTEM
        )
        user_prompt = build_front_office_brief_prompt(team_ctx, scoring_type)

    resp = client.responses.create(
        model=OPENAI_MODEL,
        input=[
            {"role": "system", "content": system_prompt + POS_RANK_LABEL_NOTE},
            {"role": "user", "content": user_prompt},
        ],
        text={
            "format": {
                "type": "json_schema",
                "name": f"team_{mode}",
                "schema": schema,
            }
        },
    )

    original = resp.output_text.strip()
    
    if not original:
        import logging
        logger = logging.getLogger(__name__)
        logger.error(f"[ai {mode}] Empty response from OpenAI API. Response object: {resp}")
        raise ValueError(f"OpenAI API returned empty response for {mode}")
    
    raw = clean_ai_text(original)
    
    if not raw:
        import logging
        logger = logging.getLogger(__name__)
        logger.error(f"[ai {mode}] Response became empty after cleaning. Original: {original[:200]}")
        raise ValueError(f"OpenAI API returned response that became empty after cleaning for {mode}")
    
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        import logging
        logger = logging.getLogger(__name__)
        logger.error(f"[ai {mode}] Failed to parse JSON response. Original: {original[:200]}, After cleaning: {raw[:200]}")
        raise ValueError(f"OpenAI API returned invalid JSON for {mode}: {e}") from e

    if not isinstance(data, dict):
        raise ValueError(f"LLM {mode} did not return an object")

    return scrub_ai_result_strings(data)
