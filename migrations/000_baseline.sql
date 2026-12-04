-- 000_baseline.sql
--
-- Squashed baseline: the FINAL public schema produced by migrations
-- 001-073 (75 files, now in migrations/_archive/), generated from a
-- pg_dump --schema-only of a database built by applying those files in
-- order, then made idempotent:
--   * CREATE TABLE / SEQUENCE / INDEX  -> IF NOT EXISTS
--   * CREATE FUNCTION                  -> OR REPLACE
--   * CREATE TRIGGER                   -> preceded by DROP TRIGGER IF EXISTS
--   * ADD CONSTRAINT                   -> wrapped in a DO block that
--     swallows duplicate_object / duplicate_table /
--     invalid_table_definition (UNIQUE constraints surface as
--     duplicate_table: their backing index is a relation)
-- Running this file against a database that already has the schema is a
-- no-op; scripts/run_migrations.py records it in schema_migrations after
-- the first successful run and never runs it again.
--
-- The dump also carries the final shape of four tables the migrations
-- ALTER but app code creates at runtime (accounts, user_leagues,
-- weekly_breakout_scores, weekly_breakout_runs). Before this baseline, a
-- fresh database could NOT be built from the migration files alone
-- (021 references accounts before any migration creates it); the web
-- process happened to create those tables first in production. The
-- baseline makes a fresh build self-sufficient. Runtime CREATE TABLE
-- IF NOT EXISTS statements in app code remain harmless no-ops.
--
-- Seed/reference rows a fresh database needs are at the END of this
-- file (section SEED DATA), lifted verbatim from the archived
-- migrations that inserted them. Every other INSERT/UPDATE/DELETE in
-- 001-073 was a one-time backfill or dedup over production data; on a
-- fresh database there is nothing to backfill, so they are not here.
-- See the PR description for the full per-file audit.

--
-- PostgreSQL database dump
--


SET statement_timeout = 0;
SET lock_timeout = 0;
SET idle_in_transaction_session_timeout = 0;
SET client_encoding = 'UTF8';
SET standard_conforming_strings = on;
SELECT pg_catalog.set_config('search_path', '', false);
SET check_function_bodies = false;
SET xmloption = content;
SET client_min_messages = warning;
SET row_security = off;

--
-- Name: update_updated_at_column(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE OR REPLACE FUNCTION public.update_updated_at_column() RETURNS trigger
    LANGUAGE plpgsql
    AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$;


SET default_tablespace = '';

SET default_table_access_method = heap;

--
-- Name: account_auth_identities; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.account_auth_identities (
    id integer NOT NULL,
    account_id integer NOT NULL,
    auth_provider text NOT NULL,
    auth_provider_subject text NOT NULL,
    created_at timestamp with time zone DEFAULT now()
);


--
-- Name: account_auth_identities_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE IF NOT EXISTS public.account_auth_identities_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: account_auth_identities_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.account_auth_identities_id_seq OWNED BY public.account_auth_identities.id;


--
-- Name: account_league_visits; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.account_league_visits (
    account_id integer NOT NULL,
    platform text NOT NULL,
    league_id text NOT NULL,
    season integer NOT NULL,
    roster_id text,
    last_visit_at timestamp with time zone DEFAULT now() NOT NULL,
    roster_snapshot jsonb DEFAULT '[]'::jsonb NOT NULL
);


--
-- Name: account_notification_preferences; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.account_notification_preferences (
    account_id integer NOT NULL,
    channel text DEFAULT 'email'::text NOT NULL,
    notification_type text NOT NULL,
    enabled boolean DEFAULT true NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL
);


--
-- Name: accounts; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.accounts (
    id integer NOT NULL,
    email text,
    google_sub text,
    apple_sub text,
    created_at timestamp with time zone DEFAULT now(),
    last_login_at timestamp with time zone DEFAULT now(),
    first_name text,
    last_active_platform text,
    last_active_league_id text,
    last_active_season integer,
    email_opt_out boolean DEFAULT false
);


--
-- Name: accounts_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE IF NOT EXISTS public.accounts_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: accounts_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.accounts_id_seq OWNED BY public.accounts.id;


--
-- Name: adp_snapshots; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.adp_snapshots (
    source text NOT NULL,
    season integer NOT NULL,
    player_id text NOT NULL,
    adp numeric(7,2),
    draft_type text NOT NULL,
    qb_format text NOT NULL,
    ppr numeric(3,2),
    te_premium numeric(4,2),
    num_teams integer,
    source_scope text,
    sample_size integer,
    min_pick numeric(7,2),
    max_pick numeric(7,2),
    draft_pct numeric(6,2),
    collected_at timestamp without time zone DEFAULT now() NOT NULL
);


--
-- Name: autopilot_account_state; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.autopilot_account_state (
    account_id integer NOT NULL,
    kill_switch boolean DEFAULT false NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL
);


--
-- Name: autopilot_audit; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.autopilot_audit (
    id integer NOT NULL,
    account_id integer NOT NULL,
    platform text NOT NULL,
    league_id text NOT NULL,
    season integer NOT NULL,
    plan_id integer,
    scoring_period integer,
    action text NOT NULL,
    mode text,
    player_id integer,
    player_name text,
    from_slot integer,
    to_slot integer,
    score_delta double precision,
    detail text,
    verification text,
    espn_status text,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT valid_autopilot_audit_action CHECK ((action = ANY (ARRAY['planned'::text, 'approved'::text, 'executed'::text, 'skipped'::text, 'failed'::text])))
);


--
-- Name: TABLE autopilot_audit; Type: COMMENT; Schema: public; Owner: -
--

COMMENT ON TABLE public.autopilot_audit IS 'Append-only Autopilot event log: planned/approved/executed/skipped/failed';


--
-- Name: autopilot_audit_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE IF NOT EXISTS public.autopilot_audit_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: autopilot_audit_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.autopilot_audit_id_seq OWNED BY public.autopilot_audit.id;


--
-- Name: autopilot_notify_queue; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.autopilot_notify_queue (
    id integer NOT NULL,
    account_id integer NOT NULL,
    platform text NOT NULL,
    league_id text NOT NULL,
    season integer NOT NULL,
    kind text NOT NULL,
    payload jsonb DEFAULT '{}'::jsonb NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL
);


--
-- Name: autopilot_notify_queue_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE IF NOT EXISTS public.autopilot_notify_queue_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: autopilot_notify_queue_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.autopilot_notify_queue_id_seq OWNED BY public.autopilot_notify_queue.id;


--
-- Name: autopilot_plans; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.autopilot_plans (
    id integer NOT NULL,
    account_id integer NOT NULL,
    platform text NOT NULL,
    league_id text NOT NULL,
    season integer NOT NULL,
    team_id integer NOT NULL,
    scoring_period integer NOT NULL,
    mode text NOT NULL,
    status text DEFAULT 'open'::text NOT NULL,
    snapshot jsonb DEFAULT '{}'::jsonb NOT NULL,
    snapshot_hash text NOT NULL,
    swaps jsonb DEFAULT '[]'::jsonb NOT NULL,
    lineup_items jsonb DEFAULT '[]'::jsonb NOT NULL,
    issues jsonb DEFAULT '[]'::jsonb NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    coverage_gaps jsonb DEFAULT '[]'::jsonb NOT NULL,
    CONSTRAINT valid_autopilot_plan_status CHECK ((status = ANY (ARRAY['open'::text, 'executed'::text, 'partial'::text, 'failed'::text, 'superseded'::text, 'already_applied'::text])))
);


--
-- Name: autopilot_plans_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE IF NOT EXISTS public.autopilot_plans_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: autopilot_plans_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.autopilot_plans_id_seq OWNED BY public.autopilot_plans.id;


--
-- Name: autopilot_settings; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.autopilot_settings (
    id integer NOT NULL,
    account_id integer NOT NULL,
    platform text NOT NULL,
    league_id text NOT NULL,
    season integer NOT NULL,
    mode text DEFAULT 'off'::text NOT NULL,
    lineups_enabled boolean DEFAULT true NOT NULL,
    problem_slots_only boolean DEFAULT false NOT NULL,
    notify_push boolean DEFAULT true NOT NULL,
    notify_email boolean DEFAULT true NOT NULL,
    protected_player_ids jsonb DEFAULT '[]'::jsonb NOT NULL,
    paused boolean DEFAULT false NOT NULL,
    waivers_enabled boolean DEFAULT false NOT NULL,
    faab_cap_per_claim integer,
    faab_cap_per_week integer,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT valid_autopilot_mode CHECK ((mode = ANY (ARRAY['off'::text, 'approve'::text, 'auto'::text])))
);


--
-- Name: TABLE autopilot_settings; Type: COMMENT; Schema: public; Owner: -
--

COMMENT ON TABLE public.autopilot_settings IS 'Per-league Autopilot controls (mode, guardrails, protected players)';


--
-- Name: autopilot_settings_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE IF NOT EXISTS public.autopilot_settings_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: autopilot_settings_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.autopilot_settings_id_seq OWNED BY public.autopilot_settings.id;


--
-- Name: autopilot_waiver_cascades; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.autopilot_waiver_cascades (
    id integer NOT NULL,
    account_id integer NOT NULL,
    platform text NOT NULL,
    league_id text NOT NULL,
    season integer NOT NULL,
    scoring_period integer NOT NULL,
    plan_id integer,
    gap_slot text NOT NULL,
    gap_slot_id integer,
    gap_reason text,
    starter_id integer,
    starter_name text,
    targets jsonb DEFAULT '[]'::jsonb NOT NULL,
    current_index integer DEFAULT 0 NOT NULL,
    status text DEFAULT 'proposed'::text NOT NULL,
    claim_id text,
    claim_target_id integer,
    claim_drop_id integer,
    claim_bid integer,
    claim_placed_at timestamp with time zone,
    attempts jsonb DEFAULT '[]'::jsonb NOT NULL,
    stop_reason text,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT valid_autopilot_cascade_status CHECK ((status = ANY (ARRAY['proposed'::text, 'awaiting_processing'::text, 'filled'::text, 'exhausted'::text, 'stopped'::text])))
);


--
-- Name: autopilot_waiver_cascades_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE IF NOT EXISTS public.autopilot_waiver_cascades_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: autopilot_waiver_cascades_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.autopilot_waiver_cascades_id_seq OWNED BY public.autopilot_waiver_cascades.id;


--
-- Name: autopilot_watchdog_notices; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.autopilot_watchdog_notices (
    id integer NOT NULL,
    account_id integer NOT NULL,
    platform text NOT NULL,
    league_id text NOT NULL,
    season integer NOT NULL,
    scoring_period integer NOT NULL,
    window_start timestamp with time zone NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL
);


--
-- Name: TABLE autopilot_watchdog_notices; Type: COMMENT; Schema: public; Owner: -
--

COMMENT ON TABLE public.autopilot_watchdog_notices IS 'Append-only missed-run watchdog claims: one notification per league window';


--
-- Name: autopilot_watchdog_notices_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE IF NOT EXISTS public.autopilot_watchdog_notices_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: autopilot_watchdog_notices_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.autopilot_watchdog_notices_id_seq OWNED BY public.autopilot_watchdog_notices.id;


--
-- Name: breakout_opportunity_scores; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.breakout_opportunity_scores (
    id integer NOT NULL,
    player_id character varying(50) NOT NULL,
    season integer NOT NULL,
    as_of_date date NOT NULL,
    team character varying(10),
    "position" character varying(5),
    opportunity_opened_score numeric,
    competition_removed_score numeric,
    competition_added_penalty numeric,
    team_environment_score numeric,
    player_readiness_score numeric,
    role_trajectory_score numeric,
    confidence_score numeric,
    breakout_opportunity_score numeric,
    phase character varying(20),
    directional_trend character varying(10),
    key_reasons text,
    recent_transactions_affecting_player text,
    vacated_usage_summary text,
    added_competition_summary text,
    projected_role_tag character varying(100),
    component_details jsonb,
    calculated_at timestamp without time zone DEFAULT now(),
    hit_probability numeric,
    cumulative_ppr numeric,
    peak_ppr numeric
);


--
-- Name: breakout_opportunity_scores_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE IF NOT EXISTS public.breakout_opportunity_scores_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: breakout_opportunity_scores_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.breakout_opportunity_scores_id_seq OWNED BY public.breakout_opportunity_scores.id;


--
-- Name: draft_adp; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.draft_adp (
    player_id text NOT NULL,
    draft_type text NOT NULL,
    season integer NOT NULL,
    is_superflex boolean NOT NULL,
    num_teams integer NOT NULL,
    avg_pick numeric(7,2),
    std_pick numeric(7,2),
    avg_round numeric(5,2),
    sample_size integer,
    updated_at timestamp without time zone
);


--
-- Name: draft_adp_drafts; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.draft_adp_drafts (
    draft_id text NOT NULL,
    league_id text NOT NULL,
    season integer NOT NULL,
    draft_type text NOT NULL,
    num_teams integer,
    is_superflex boolean DEFAULT false NOT NULL,
    rounds integer,
    status text,
    total_picks integer,
    crawled_at timestamp without time zone DEFAULT now() NOT NULL,
    draft_started_at timestamp without time zone,
    league_name text,
    scoring_type text,
    league_format text,
    slot_to_roster_id jsonb,
    draft_order_type text,
    roster_names jsonb,
    roster_owners jsonb,
    grade_summary jsonb,
    grades_computed_at timestamp without time zone
);


--
-- Name: draft_adp_picks; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.draft_adp_picks (
    id bigint NOT NULL,
    draft_id text NOT NULL,
    player_id text NOT NULL,
    pick_no integer NOT NULL,
    round integer,
    pick_in_round integer,
    roster_id text
);


--
-- Name: draft_adp_picks_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE IF NOT EXISTS public.draft_adp_picks_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: draft_adp_picks_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.draft_adp_picks_id_seq OWNED BY public.draft_adp_picks.id;


--
-- Name: email_delivery_events; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.email_delivery_events (
    id integer NOT NULL,
    account_id integer,
    email text,
    email_type text NOT NULL,
    provider text NOT NULL,
    provider_message_id text,
    platform text,
    league_id text,
    season integer,
    iso_week text,
    status text NOT NULL,
    error_category text,
    error_detail text,
    sent_at timestamp with time zone,
    delivered_at timestamp with time zone,
    opened_at timestamp with time zone,
    clicked_at timestamp with time zone,
    bounced_at timestamp with time zone,
    created_at timestamp with time zone DEFAULT now() NOT NULL
);


--
-- Name: email_delivery_events_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE IF NOT EXISTS public.email_delivery_events_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: email_delivery_events_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.email_delivery_events_id_seq OWNED BY public.email_delivery_events.id;


--
-- Name: email_suppressions; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.email_suppressions (
    email text NOT NULL,
    reason text NOT NULL,
    provider text,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL
);


--
-- Name: fantasy_provider_connections; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.fantasy_provider_connections (
    id integer NOT NULL,
    account_id integer NOT NULL,
    provider text NOT NULL,
    connection_method text NOT NULL,
    encrypted_credentials text,
    status text DEFAULT 'connected'::text NOT NULL,
    last_authenticated_at timestamp with time zone,
    created_at timestamp with time zone DEFAULT now(),
    updated_at timestamp with time zone DEFAULT now(),
    last_synced_at timestamp with time zone,
    last_successful_sync_at timestamp with time zone,
    last_error_code text,
    credential_expires_at timestamp with time zone,
    CONSTRAINT fantasy_provider_connections_connection_method_check CHECK ((connection_method = ANY (ARRAY['public'::text, 'private'::text]))),
    CONSTRAINT fantasy_provider_connections_status_check CHECK ((status = ANY (ARRAY['connected'::text, 'reauth_required'::text, 'sync_error'::text, 'disconnected'::text])))
);


--
-- Name: fantasy_provider_connections_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE IF NOT EXISTS public.fantasy_provider_connections_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: fantasy_provider_connections_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.fantasy_provider_connections_id_seq OWNED BY public.fantasy_provider_connections.id;


--
-- Name: historical_prospect_grades; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.historical_prospect_grades (
    player_id text NOT NULL,
    sleeper_id text,
    name text NOT NULL,
    "position" text NOT NULL,
    draft_class_year integer NOT NULL,
    school text,
    prospect_score numeric(6,2),
    tier integer,
    tier_label text,
    overall_rank integer,
    position_rank integer,
    production_score numeric(6,2),
    efficiency_score numeric(6,2),
    age_score numeric(6,2),
    breakout_profile_score numeric(6,2),
    athleticism_score numeric(6,2),
    competition_score numeric(6,2),
    draft_capital_score numeric(6,2),
    confidence_score numeric(6,2),
    actual_pick integer,
    actual_round integer,
    actual_nfl_team text,
    headshot_url text,
    created_at timestamp without time zone DEFAULT now(),
    graded_at timestamp without time zone
);


--
-- Name: league_rules; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.league_rules (
    platform text NOT NULL,
    league_id text NOT NULL,
    season integer NOT NULL,
    playoff_teams integer,
    playoff_week_start integer,
    playoff_round_type integer,
    playoff_reseed boolean,
    waiver_type text,
    waiver_process_time time without time zone,
    waiver_process_days text,
    waiver_process_tz text DEFAULT 'America/New_York'::text,
    trade_deadline date,
    max_keepers integer,
    designated_keepers jsonb DEFAULT '{}'::jsonb NOT NULL,
    keepers_known boolean DEFAULT false NOT NULL,
    source text NOT NULL,
    confirmed_by integer,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    waiver_process_derived boolean DEFAULT false NOT NULL
);


--
-- Name: league_subscriptions; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.league_subscriptions (
    id integer NOT NULL,
    league_id text NOT NULL,
    platform text DEFAULT 'sleeper'::text NOT NULL,
    subscriber_user_id text NOT NULL,
    subscription_status text DEFAULT 'active'::text NOT NULL,
    stripe_subscription_id text,
    stripe_customer_id text,
    expires_at timestamp with time zone NOT NULL,
    created_at timestamp with time zone DEFAULT now(),
    updated_at timestamp with time zone DEFAULT now(),
    billing_interval text DEFAULT 'year'::text NOT NULL,
    CONSTRAINT valid_status CHECK ((subscription_status = ANY (ARRAY['active'::text, 'canceled'::text, 'expired'::text])))
);


--
-- Name: league_subscriptions_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE IF NOT EXISTS public.league_subscriptions_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: league_subscriptions_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.league_subscriptions_id_seq OWNED BY public.league_subscriptions.id;


--
-- Name: luck_index; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.luck_index (
    league_id text NOT NULL,
    season integer NOT NULL,
    roster_id integer NOT NULL,
    team_name text,
    avg_opponent_score numeric(10,2),
    league_avg_opponent_score numeric(10,2),
    schedule_luck_score numeric(5,2),
    close_game_wins integer,
    close_game_losses integer,
    close_game_luck_score numeric(5,2),
    actual_points numeric(10,2),
    optimal_points numeric(10,2),
    lineup_efficiency numeric(5,2),
    overall_luck_score numeric(5,2),
    luck_tier text,
    weeks_analyzed integer,
    calculated_at timestamp without time zone DEFAULT CURRENT_TIMESTAMP
);


--
-- Name: market_consensus; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.market_consensus (
    canonical_player_id text NOT NULL,
    season integer NOT NULL,
    week integer,
    context text NOT NULL,
    stat_type text NOT NULL,
    consensus_line numeric NOT NULL,
    fair_over_probability numeric,
    book_count integer NOT NULL,
    dispersion numeric NOT NULL,
    confidence numeric(5,4) NOT NULL,
    calculated_at timestamp with time zone NOT NULL
);


--
-- Name: market_projections; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.market_projections (
    canonical_player_id text NOT NULL,
    season integer NOT NULL,
    week integer,
    context text NOT NULL,
    fantasy_points numeric NOT NULL,
    coverage numeric(5,4) NOT NULL,
    confidence numeric(5,4) NOT NULL,
    components jsonb DEFAULT '{}'::jsonb NOT NULL,
    calculated_at timestamp with time zone NOT NULL
);


--
-- Name: market_snapshots; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.market_snapshots (
    id bigint NOT NULL,
    provider text NOT NULL,
    provider_event_id text NOT NULL,
    provider_player_id text NOT NULL,
    canonical_player_id text NOT NULL,
    season integer NOT NULL,
    week integer,
    context text NOT NULL,
    stat_type text NOT NULL,
    market_type text NOT NULL,
    period text NOT NULL,
    sportsbook text NOT NULL,
    line numeric NOT NULL,
    over_price numeric,
    under_price numeric,
    event_start_time timestamp with time zone NOT NULL,
    observed_at timestamp with time zone NOT NULL,
    source_updated_at timestamp with time zone,
    CONSTRAINT market_snapshots_context_check CHECK ((context = ANY (ARRAY['weekly'::text, 'season'::text])))
);


--
-- Name: market_snapshots_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE IF NOT EXISTS public.market_snapshots_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: market_snapshots_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.market_snapshots_id_seq OWNED BY public.market_snapshots.id;


--
-- Name: market_team_environments; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.market_team_environments (
    season integer NOT NULL,
    team text NOT NULL,
    implied_points numeric NOT NULL,
    league_average numeric NOT NULL,
    environment_score numeric NOT NULL,
    confidence numeric(5,4) NOT NULL,
    observed_at timestamp with time zone NOT NULL
);


--
-- Name: matchup_moments; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.matchup_moments (
    id bigint NOT NULL,
    league_id text NOT NULL,
    season text NOT NULL,
    week integer NOT NULL,
    matchup_key text NOT NULL,
    left_roster_id text NOT NULL,
    right_roster_id text NOT NULL,
    left_name text,
    right_name text,
    observed_at timestamp with time zone DEFAULT now() NOT NULL,
    left_win_prob double precision NOT NULL,
    left_pts double precision DEFAULT 0 NOT NULL,
    right_pts double precision DEFAULT 0 NOT NULL,
    games_live integer DEFAULT 0 NOT NULL
);


--
-- Name: TABLE matchup_moments; Type: COMMENT; Schema: public; Owner: -
--

COMMENT ON TABLE public.matchup_moments IS 'Win-probability snapshots behind Sunday drama: live lead-change detection and archived turning points.';


--
-- Name: COLUMN matchup_moments.left_win_prob; Type: COMMENT; Schema: public; Owner: -
--

COMMENT ON COLUMN public.matchup_moments.left_win_prob IS 'Observed output of the existing win-probability model; the model itself is not changed by this table.';


--
-- Name: matchup_moments_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE IF NOT EXISTS public.matchup_moments_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: matchup_moments_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.matchup_moments_id_seq OWNED BY public.matchup_moments.id;


--
-- Name: pending_provider_connections; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.pending_provider_connections (
    token_hash text NOT NULL,
    provider text NOT NULL,
    connection_method text NOT NULL,
    league_id text NOT NULL,
    season integer NOT NULL,
    league_name text,
    encrypted_credentials text NOT NULL,
    expires_at timestamp with time zone NOT NULL,
    created_at timestamp with time zone DEFAULT now()
);


--
-- Name: player_current_team; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.player_current_team (
    player_id text NOT NULL,
    team text DEFAULT ''::text NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL
);


--
-- Name: player_external_ids; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.player_external_ids (
    provider text NOT NULL,
    provider_player_id text NOT NULL,
    canonical_player_id text NOT NULL,
    match_confidence numeric(5,4) NOT NULL,
    match_method text NOT NULL,
    metadata jsonb DEFAULT '{}'::jsonb NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL
);


--
-- Name: player_values; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.player_values (
    player_id text NOT NULL,
    last_updated date,
    value_1qb numeric(10,2),
    value_sf numeric(10,2),
    calibrated_value_1qb numeric(10,2),
    calibrated_value_sf numeric(10,2),
    calibration_weight numeric(4,3),
    calibration_source text,
    "position" text,
    pos_rank integer,
    pos_rank_label text,
    age numeric(5,2),
    team text,
    years_exp integer,
    rank_change_7d integer,
    pos_rank_change_7d integer,
    created_at timestamp without time zone DEFAULT CURRENT_TIMESTAMP,
    redraft_value_1qb numeric(10,2),
    redraft_value_sf numeric(10,2),
    sf_rank_change_7d integer,
    sf_pos_rank_change_7d integer
);


--
-- Name: player_weekly_metrics; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.player_weekly_metrics (
    player_id text NOT NULL,
    season integer NOT NULL,
    week integer NOT NULL,
    "position" text,
    snap_pct numeric,
    snaps integer,
    team_snaps integer,
    targets integer,
    receptions integer,
    rec_yards numeric,
    carries integer,
    rush_yards numeric,
    touches integer,
    target_share numeric,
    ppr_pts numeric
);


--
-- Name: playoff_odds; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.playoff_odds (
    league_id text NOT NULL,
    season integer NOT NULL,
    week integer NOT NULL,
    roster_id integer NOT NULL,
    team_name text,
    current_wins integer,
    current_losses integer,
    current_ties integer DEFAULT 0,
    playoff_probability numeric(5,2),
    first_seed_probability numeric(5,2),
    bye_probability numeric(5,2),
    miss_playoffs_probability numeric(5,2),
    avg_final_wins numeric(5,2),
    avg_final_losses numeric(5,2),
    num_simulations integer DEFAULT 10000,
    calculated_at timestamp without time zone DEFAULT CURRENT_TIMESTAMP
);


--
-- Name: power_rank_history; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.power_rank_history (
    league_id text NOT NULL,
    season integer NOT NULL,
    week integer NOT NULL,
    owner_key text NOT NULL,
    rank integer NOT NULL,
    created_at timestamp with time zone DEFAULT now()
);


--
-- Name: pro_league_slots; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.pro_league_slots (
    id integer NOT NULL,
    user_id text NOT NULL,
    platform text DEFAULT 'sleeper'::text NOT NULL,
    league_id text NOT NULL,
    stripe_subscription_id text,
    created_at timestamp with time zone DEFAULT now(),
    updated_at timestamp with time zone DEFAULT now()
);


--
-- Name: pro_league_slots_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE IF NOT EXISTS public.pro_league_slots_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: pro_league_slots_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.pro_league_slots_id_seq OWNED BY public.pro_league_slots.id;


--
-- Name: pro_trials; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.pro_trials (
    id integer NOT NULL,
    user_key text NOT NULL,
    account_id bigint,
    trial_started_at timestamp with time zone DEFAULT now() NOT NULL,
    trial_ends_at timestamp with time zone NOT NULL,
    subscription_status text DEFAULT 'active'::text NOT NULL,
    ended_notified boolean DEFAULT false NOT NULL,
    created_at timestamp with time zone DEFAULT now(),
    updated_at timestamp with time zone DEFAULT now(),
    CONSTRAINT valid_pro_trial_status CHECK ((subscription_status = ANY (ARRAY['active'::text, 'expired'::text])))
);


--
-- Name: pro_trials_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE IF NOT EXISTS public.pro_trials_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: pro_trials_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.pro_trials_id_seq OWNED BY public.pro_trials.id;


--
-- Name: projected_opportunity; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.projected_opportunity (
    id integer NOT NULL,
    player_id character varying(50) NOT NULL,
    season integer NOT NULL,
    team character varying(10),
    "position" character varying(5),
    player_name character varying(255),
    prev_season_targets integer DEFAULT 0,
    prev_season_carries integer DEFAULT 0,
    prev_season_snap_share numeric DEFAULT 0.0,
    prev_season_opportunity_share numeric DEFAULT 0.0,
    projected_targets integer DEFAULT 0,
    projected_carries integer DEFAULT 0,
    projected_snap_share numeric DEFAULT 0.0,
    projected_opportunity_share numeric DEFAULT 0.0,
    target_increase integer DEFAULT 0,
    carry_increase integer DEFAULT 0,
    snap_share_increase numeric DEFAULT 0.0,
    opportunity_share_increase numeric DEFAULT 0.0,
    baseline_targets integer DEFAULT 0,
    baseline_carries integer DEFAULT 0,
    baseline_snap_share numeric DEFAULT 0.0,
    breakout_score numeric DEFAULT 0.0,
    projection_factors jsonb,
    calculated_at timestamp without time zone DEFAULT now()
);


--
-- Name: projected_opportunity_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE IF NOT EXISTS public.projected_opportunity_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: projected_opportunity_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.projected_opportunity_id_seq OWNED BY public.projected_opportunity.id;


--
-- Name: prospect_accuracy_reports; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.prospect_accuracy_reports (
    id integer NOT NULL,
    report_year integer NOT NULL,
    draft_class_year integer NOT NULL,
    "position" text NOT NULL,
    tier integer,
    n_players integer NOT NULL,
    n_with_nfl_data integer NOT NULL,
    n_hits integer NOT NULL,
    hit_rate numeric(5,2),
    avg_prospect_score numeric(6,2),
    created_at timestamp without time zone DEFAULT now()
);


--
-- Name: prospect_accuracy_reports_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE IF NOT EXISTS public.prospect_accuracy_reports_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: prospect_accuracy_reports_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.prospect_accuracy_reports_id_seq OWNED BY public.prospect_accuracy_reports.id;


--
-- Name: prospect_board_snapshots; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.prospect_board_snapshots (
    source text NOT NULL,
    snapshot_date date NOT NULL,
    draft_year integer NOT NULL,
    player_key text NOT NULL,
    player_name text NOT NULL,
    "position" text,
    school text,
    board_rank integer NOT NULL,
    proj_round integer,
    avg_rank real,
    mock_adp real,
    n_sources integer,
    extra jsonb,
    fetched_at timestamp with time zone DEFAULT now()
);


--
-- Name: prospect_class_archive; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.prospect_class_archive (
    id integer NOT NULL,
    player_name text NOT NULL,
    "position" text NOT NULL,
    draft_class_year integer NOT NULL,
    school text,
    actual_pick integer,
    prospect_score double precision,
    production_score double precision,
    efficiency_score double precision,
    breakout_profile_score double precision,
    competition_score double precision,
    model_version text NOT NULL,
    created_at timestamp without time zone DEFAULT now() NOT NULL,
    updated_at timestamp without time zone DEFAULT now() NOT NULL,
    key_reasons text
);


--
-- Name: prospect_class_archive_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE IF NOT EXISTS public.prospect_class_archive_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: prospect_class_archive_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.prospect_class_archive_id_seq OWNED BY public.prospect_class_archive.id;


--
-- Name: prospect_nfl_outcomes; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.prospect_nfl_outcomes (
    player_id text NOT NULL,
    draft_class_year integer NOT NULL,
    "position" text NOT NULL,
    ppr_y1 numeric(8,2) DEFAULT 0 NOT NULL,
    ppr_y2 numeric(8,2) DEFAULT 0 NOT NULL,
    ppr_y3 numeric(8,2) DEFAULT 0 NOT NULL,
    ppr_peak numeric(8,2) DEFAULT 0 NOT NULL,
    ppr_cumulative numeric(9,2) DEFAULT 0 NOT NULL,
    games_y1 integer DEFAULT 0 NOT NULL,
    games_y2 integer DEFAULT 0 NOT NULL,
    games_y3 integer DEFAULT 0 NOT NULL,
    seasons_with_data integer DEFAULT 0 NOT NULL,
    is_hit boolean DEFAULT false NOT NULL,
    hit_season integer,
    updated_at timestamp without time zone DEFAULT now()
);


--
-- Name: prospect_reference_population; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.prospect_reference_population (
    id integer NOT NULL,
    player_name text NOT NULL,
    "position" text NOT NULL,
    draft_class_year integer NOT NULL,
    actual_pick integer,
    production_score double precision,
    efficiency_score double precision,
    breakout_profile_score double precision,
    competition_score double precision,
    athleticism_score double precision,
    tested boolean DEFAULT false NOT NULL,
    advanced_marks jsonb DEFAULT '{}'::jsonb NOT NULL,
    season_rates jsonb DEFAULT '[]'::jsonb NOT NULL,
    testing_marks jsonb DEFAULT '{}'::jsonb NOT NULL,
    model_version text NOT NULL,
    created_at timestamp without time zone DEFAULT now() NOT NULL,
    updated_at timestamp without time zone DEFAULT now() NOT NULL,
    data_quality text DEFAULT 'ok'::text NOT NULL
);


--
-- Name: COLUMN prospect_reference_population.data_quality; Type: COMMENT; Schema: public; Owner: -
--

COMMENT ON COLUMN public.prospect_reference_population.data_quality IS 'Build-time validity screen (model 3.8): ok | truncated. Truncated rows are quarantined out of percentile pools at read time.';


--
-- Name: prospect_reference_population_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE IF NOT EXISTS public.prospect_reference_population_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: prospect_reference_population_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.prospect_reference_population_id_seq OWNED BY public.prospect_reference_population.id;


--
-- Name: prospect_v5_model_artifact; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.prospect_v5_model_artifact (
    id integer DEFAULT 1 NOT NULL,
    artifact bytea NOT NULL,
    fingerprint jsonb,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT prospect_v5_model_artifact_id_check CHECK ((id = 1))
);


--
-- Name: redzone_plays; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.redzone_plays (
    season integer NOT NULL,
    game_id text NOT NULL,
    play_id text NOT NULL,
    pid text DEFAULT ''::text NOT NULL,
    seq integer DEFAULT 0 NOT NULL,
    is_td boolean DEFAULT false NOT NULL,
    week integer,
    payload jsonb NOT NULL,
    observed_at timestamp with time zone DEFAULT now() NOT NULL
);


--
-- Name: role_snapshots; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.role_snapshots (
    platform text NOT NULL,
    league_id text NOT NULL,
    season integer NOT NULL,
    week integer NOT NULL,
    states jsonb DEFAULT '{}'::jsonb NOT NULL,
    captured_at timestamp with time zone DEFAULT now() NOT NULL
);


--
-- Name: rookie_active_class; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.rookie_active_class (
    draft_class_year integer NOT NULL,
    is_active boolean DEFAULT true,
    offseason_start date,
    draft_date date,
    season_start date,
    season_end date,
    notes text,
    created_at timestamp without time zone DEFAULT now()
);


--
-- Name: rookie_mock_draft_consensus; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.rookie_mock_draft_consensus (
    player_id text NOT NULL,
    draft_class_year integer NOT NULL,
    projected_round integer,
    projected_pick integer,
    projected_pick_low integer,
    projected_pick_high integer,
    projected_draft_capital_score numeric(6,2),
    num_mocks_used integer DEFAULT 0,
    consensus_confidence numeric(6,2),
    mock_sources jsonb DEFAULT '[]'::jsonb,
    calculated_at timestamp without time zone DEFAULT now()
);


--
-- Name: rookie_mock_draft_entries; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.rookie_mock_draft_entries (
    id integer NOT NULL,
    player_id text NOT NULL,
    draft_class_year integer NOT NULL,
    source_name text NOT NULL,
    source_url text,
    projected_round integer,
    projected_pick integer,
    mock_date date,
    analyst_name text,
    ingested_at timestamp without time zone DEFAULT now()
);


--
-- Name: rookie_mock_draft_entries_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE IF NOT EXISTS public.rookie_mock_draft_entries_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: rookie_mock_draft_entries_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.rookie_mock_draft_entries_id_seq OWNED BY public.rookie_mock_draft_entries.id;


--
-- Name: rookie_prospect_athleticism; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.rookie_prospect_athleticism (
    player_id text NOT NULL,
    forty_yard numeric(4,2),
    vertical_inches numeric(4,1),
    broad_jump_in integer,
    three_cone numeric(4,2),
    short_shuttle numeric(4,2),
    bench_reps integer,
    speed_score numeric(6,2),
    ras_score numeric(4,2),
    source text DEFAULT 'manual'::text,
    updated_at timestamp without time zone DEFAULT now()
);


--
-- Name: rookie_prospect_pbp_derived; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.rookie_prospect_pbp_derived (
    player_id text NOT NULL,
    season integer NOT NULL,
    team text,
    games_covered integer DEFAULT 0 NOT NULL,
    plays_targets integer DEFAULT 0 NOT NULL,
    plays_carries integer DEFAULT 0 NOT NULL,
    tgt_rz integer DEFAULT 0 NOT NULL,
    team_tgt_rz integer DEFAULT 0 NOT NULL,
    car_rz integer DEFAULT 0 NOT NULL,
    team_car_rz integer DEFAULT 0 NOT NULL,
    car_inside5 integer DEFAULT 0 NOT NULL,
    tgt_3rd integer DEFAULT 0 NOT NULL,
    team_tgt_3rd integer DEFAULT 0 NOT NULL,
    car_3rd integer DEFAULT 0 NOT NULL,
    team_car_3rd integer DEFAULT 0 NOT NULL,
    air_classified integer DEFAULT 0 NOT NULL,
    air_excluded integer DEFAULT 0 NOT NULL,
    air_yards integer DEFAULT 0 NOT NULL,
    air_rec_yards integer DEFAULT 0 NOT NULL,
    tgt_lead integer DEFAULT 0 NOT NULL,
    tgt_trail integer DEFAULT 0 NOT NULL,
    tgt_tied integer DEFAULT 0 NOT NULL,
    tgt_script_missing integer DEFAULT 0 NOT NULL,
    tgt_yds_lead integer DEFAULT 0 NOT NULL,
    tgt_yds_trail integer DEFAULT 0 NOT NULL,
    car_lead integer DEFAULT 0 NOT NULL,
    car_trail integer DEFAULT 0 NOT NULL,
    car_tied integer DEFAULT 0 NOT NULL,
    car_script_missing integer DEFAULT 0 NOT NULL,
    car_yds_lead integer DEFAULT 0 NOT NULL,
    car_yds_trail integer DEFAULT 0 NOT NULL,
    rec_yds_total integer DEFAULT 0 NOT NULL,
    rec_top3 jsonb DEFAULT '[]'::jsonb NOT NULL,
    rush_yds_total integer DEFAULT 0 NOT NULL,
    rush_top3 jsonb DEFAULT '[]'::jsonb NOT NULL,
    updated_at timestamp with time zone DEFAULT now()
);


--
-- Name: TABLE rookie_prospect_pbp_derived; Type: COMMENT; Schema: public; Owner: -
--

COMMENT ON TABLE public.rookie_prospect_pbp_derived IS 'Per player-season play-by-play aggregates (red-zone/goal-line usage, third-down usage, air vs YAC, game-script splits, chunk dependency) from validated CFBD play-by-play. Display only; never feeds a grade.';


--
-- Name: rookie_prospect_pbp_game_logs; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.rookie_prospect_pbp_game_logs (
    player_id text NOT NULL,
    season integer NOT NULL,
    games jsonb DEFAULT '[]'::jsonb NOT NULL,
    updated_at timestamp with time zone DEFAULT now()
);


--
-- Name: TABLE rookie_prospect_pbp_game_logs; Type: COMMENT; Schema: public; Owner: -
--

COMMENT ON TABLE public.rookie_prospect_pbp_game_logs IS 'Per player-season game lines from CFBD box scores: opponent, vs-top-10-defense flag, passing/rushing/receiving lines per recorded game. Display only; never feeds a grade.';


--
-- Name: rookie_prospect_recruiting; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.rookie_prospect_recruiting (
    player_id text NOT NULL,
    draft_class_year integer NOT NULL,
    stars integer,
    composite_rating numeric(6,4),
    national_rank integer,
    position_rank integer,
    recruit_class_year integer,
    committed_school text,
    created_at timestamp without time zone DEFAULT now(),
    updated_at timestamp without time zone DEFAULT now()
);


--
-- Name: rookie_prospect_source_data; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.rookie_prospect_source_data (
    id integer NOT NULL,
    player_id text NOT NULL,
    season integer NOT NULL,
    games_played integer,
    pass_yards integer,
    pass_tds integer,
    pass_attempts integer,
    completions integer,
    interceptions integer,
    rush_attempts integer,
    rush_yards integer,
    rush_tds integer,
    receptions integer,
    targets integer,
    receiving_yards integer,
    receiving_tds integer,
    dominator_rating numeric(6,3),
    market_share_yards numeric(6,3),
    market_share_tds numeric(6,3),
    yds_per_carry numeric(5,2),
    yds_per_reception numeric(5,2),
    yds_per_attempt numeric(5,2),
    completion_pct numeric(5,2),
    td_int_ratio numeric(6,2),
    team text,
    conference text,
    team_pass_rate numeric(5,3),
    team_total_yards integer,
    team_total_tds integer,
    team_pass_yards integer,
    sagarin_team_rating numeric(6,2),
    yards_after_catch numeric(8,1),
    yards_after_catch_per_reception numeric(5,2),
    avg_depth_of_target numeric(5,2),
    contested_catch_rate numeric(5,3),
    avoided_tackles integer,
    drop_rate numeric(5,3),
    slot_rate numeric(5,3),
    wide_rate numeric(5,3),
    inline_rate numeric(5,3),
    pass_block_rate numeric(5,3),
    grades_offense numeric(4,1),
    grades_pass_block numeric(4,1),
    explosive_runs_10_plus integer,
    breakaway_percentage numeric(5,3),
    elusive_rating numeric(5,2),
    pff_rushing_grade numeric(4,1),
    pff_passing_grade numeric(4,1),
    big_time_throw_rate numeric(5,3),
    adjusted_completion_rate numeric(5,3),
    pressure_to_sack_rate numeric(5,3),
    nfl_passer_rating numeric(4,1),
    source text DEFAULT 'cfbd'::text,
    fetched_at timestamp without time zone DEFAULT now(),
    grades_pass_route numeric(5,1),
    success_rate_vs_press numeric(5,1),
    success_rate_vs_man numeric(5,1),
    success_rate_vs_zone numeric(5,1),
    contested_catch_rate_rp numeric(5,1),
    tackle_break_rate numeric(5,1),
    route_target_rate numeric(5,1),
    team_pass_tds integer,
    pbp_rush_att integer,
    pbp_team_games integer,
    pbp_exp12_rate double precision,
    pbp_exp20_rate double precision,
    pbp_stuff_ctx double precision,
    room_games integer,
    room_mate_all_yds double precision,
    room_mate_rec_yds double precision,
    partial_coverage boolean DEFAULT false NOT NULL
);


--
-- Name: COLUMN rookie_prospect_source_data.room_games; Type: COMMENT; Schema: public; Owner: -
--

COMMENT ON COLUMN public.rookie_prospect_source_data.room_games IS 'Games played by the season''s top roommate line (section 20.4 room plumbing): the per-game denominator the measured room price reads. NULL = no room aggregates for this season; the room price fails closed at 1.0.';


--
-- Name: COLUMN rookie_prospect_source_data.room_mate_all_yds; Type: COMMENT; Schema: public; Owner: -
--

COMMENT ON COLUMN public.rookie_prospect_source_data.room_mate_all_yds IS 'Top roommate''s all-purpose yards (rush + receiving) for this player-season, from the pooled live prospect pool. Read by the RB room price.';


--
-- Name: COLUMN rookie_prospect_source_data.room_mate_rec_yds; Type: COMMENT; Schema: public; Owner: -
--

COMMENT ON COLUMN public.rookie_prospect_source_data.room_mate_rec_yds IS 'Top roommate''s receiving yards for this player-season, from the pooled live prospect pool. Read by the WR/TE room price.';


--
-- Name: COLUMN rookie_prospect_source_data.partial_coverage; Type: COMMENT; Schema: public; Owner: -
--

COMMENT ON COLUMN public.rookie_prospect_source_data.partial_coverage IS 'TRUE when the fetch flagged this season as partial source coverage: an FCS season whose games_played covers an implausibly small share of the team''s games (CFBD FCS coverage is game-partial). Stats are stored as fetched; verify against Sports Reference before trusting the row. FALSE = no such flag.';


--
-- Name: rookie_prospect_source_data_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE IF NOT EXISTS public.rookie_prospect_source_data_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: rookie_prospect_source_data_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.rookie_prospect_source_data_id_seq OWNED BY public.rookie_prospect_source_data.id;


--
-- Name: rookie_prospect_target_zone_coverage; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.rookie_prospect_target_zone_coverage (
    player_id text NOT NULL,
    season integer NOT NULL,
    games_covered integer DEFAULT 0 NOT NULL,
    classified_targets integer DEFAULT 0 NOT NULL,
    total_targets integer DEFAULT 0 NOT NULL,
    updated_at timestamp with time zone DEFAULT now()
);


--
-- Name: TABLE rookie_prospect_target_zone_coverage; Type: COMMENT; Schema: public; Owner: -
--

COMMENT ON TABLE public.rookie_prospect_target_zone_coverage IS 'Per player-season zone-split coverage: validated games composed, classified targets of derived total targets. Written with the splits, never inferred.';


--
-- Name: rookie_prospect_target_zone_team_totals; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.rookie_prospect_target_zone_team_totals (
    season integer NOT NULL,
    team text NOT NULL,
    air_yards integer DEFAULT 0 NOT NULL,
    updated_at timestamp with time zone DEFAULT now()
);


--
-- Name: rookie_prospect_target_zones; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.rookie_prospect_target_zones (
    player_id text NOT NULL,
    season integer NOT NULL,
    depth text NOT NULL,
    direction text NOT NULL,
    targets integer DEFAULT 0 NOT NULL,
    yards integer DEFAULT 0 NOT NULL,
    receptions integer,
    touchdowns integer,
    big_catches integer,
    air_yards integer
);


--
-- Name: TABLE rookie_prospect_target_zones; Type: COMMENT; Schema: public; Owner: -
--

COMMENT ON TABLE public.rookie_prospect_target_zones IS 'Targets and receiving yards by throw depth x direction per player-season, from validated CFBD play-by-play. Display only; never feeds a grade.';


--
-- Name: rookie_prospect_wepa; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.rookie_prospect_wepa (
    player_id text NOT NULL,
    season integer NOT NULL,
    wepa_type text NOT NULL,
    adj_efficiency_score numeric(6,2),
    metrics jsonb,
    created_at timestamp without time zone DEFAULT now()
);


--
-- Name: rookie_prospects; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.rookie_prospects (
    player_id text NOT NULL,
    sleeper_id text,
    name text NOT NULL,
    "position" text NOT NULL,
    school text,
    age numeric(4,1),
    height_inches integer,
    weight_lbs integer,
    hometown text,
    state text,
    draft_class_year integer NOT NULL,
    early_declare boolean DEFAULT false,
    transfer_history text,
    headshot_url text,
    actual_pick integer,
    actual_round integer,
    actual_nfl_team text,
    draft_confirmed boolean DEFAULT false,
    created_at timestamp without time zone DEFAULT now(),
    updated_at timestamp without time zone DEFAULT now()
);


--
-- Name: rookie_rankings; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.rookie_rankings (
    player_id text NOT NULL,
    draft_class_year integer NOT NULL,
    overall_rank integer,
    position_rank integer,
    production_score numeric(6,2),
    efficiency_score numeric(6,2),
    age_score numeric(6,2),
    breakout_profile_score numeric(6,2),
    athleticism_score numeric(6,2),
    competition_score numeric(6,2),
    environment_adjustment numeric(6,2),
    durability_score numeric(6,2),
    projected_draft_capital_score numeric(6,2),
    fantasy_translation_score numeric(6,2),
    confidence_score numeric(6,2),
    prospect_score numeric(6,2),
    rookie_value numeric(8,2),
    rookie_sf_value numeric(8,2),
    rookie_value_8 numeric(8,2),
    rookie_value_12 numeric(8,2),
    rookie_value_14 numeric(8,2),
    rookie_sf_value_8 numeric(8,2),
    rookie_sf_value_12 numeric(8,2),
    rookie_sf_value_14 numeric(8,2),
    tier integer,
    tier_label text,
    key_reasons text,
    calculated_at timestamp without time zone DEFAULT now(),
    model_version text,
    recruiting_score numeric(6,2),
    archetype text,
    archetype_receipt text,
    archetype_confidence text,
    talent_score numeric(6,2),
    capital_delta numeric(6,2),
    in_season boolean DEFAULT false NOT NULL
);


--
-- Name: rookie_team_context; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.rookie_team_context (
    school text NOT NULL,
    season integer NOT NULL,
    sp_rating numeric(6,2),
    sp_offense numeric(6,2),
    sp_defense numeric(6,2),
    sp_sos numeric(6,2),
    talent_composite numeric(8,2),
    created_at timestamp without time zone DEFAULT now()
);


--
-- Name: rookie_value_history; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.rookie_value_history (
    player_id text NOT NULL,
    draft_class_year integer NOT NULL,
    snapshot_date date NOT NULL,
    overall_rank integer,
    position_rank integer,
    rookie_value numeric(8,2),
    rookie_sf_value numeric(8,2),
    prospect_score numeric(6,2),
    rank_basis text
);


--
-- Name: roster_changes; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.roster_changes (
    id integer NOT NULL,
    player_id character varying(50) NOT NULL,
    player_name character varying(255),
    "position" character varying(5),
    old_team character varying(10),
    new_team character varying(10),
    change_type character varying(20),
    change_date date,
    season integer,
    last_season_targets integer,
    last_season_carries integer,
    last_season_snap_share numeric,
    last_season_opportunity_share numeric,
    last_season_team_target_pct numeric,
    last_season_team_carry_pct numeric,
    draft_metadata jsonb,
    created_at timestamp without time zone DEFAULT now()
);


--
-- Name: roster_changes_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE IF NOT EXISTS public.roster_changes_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: roster_changes_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.roster_changes_id_seq OWNED BY public.roster_changes.id;


--
-- Name: team_play_volume; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.team_play_volume (
    season integer NOT NULL,
    team text NOT NULL,
    plays_faced_pg double precision,
    plays_faced_l4_pg double precision,
    off_plays_pg double precision,
    games integer,
    nfl_avg_plays_faced_pg double precision,
    generated_at timestamp with time zone NOT NULL
);


--
-- Name: trade_intel_assets; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.trade_intel_assets (
    id bigint NOT NULL,
    trade_id bigint NOT NULL,
    side character(1) NOT NULL,
    asset_type text NOT NULL,
    player_id text,
    pick_season integer,
    pick_round integer,
    pick_order text,
    pick_roster_id text,
    pick_slot integer,
    provider text DEFAULT 'sleeper'::text,
    resolved_draft_id text,
    resolved_player_id text,
    resolved_pick_no integer,
    resolved_round_slot integer,
    resolved_at timestamp without time zone
);


--
-- Name: COLUMN trade_intel_assets.pick_slot; Type: COMMENT; Schema: public; Owner: -
--

COMMENT ON COLUMN public.trade_intel_assets.pick_slot IS '1-based slot within the round (e.g. 6 for pick 1.06 in a 12-team league)';


--
-- Name: COLUMN trade_intel_assets.resolved_player_id; Type: COMMENT; Schema: public; Owner: -
--

COMMENT ON COLUMN public.trade_intel_assets.resolved_player_id IS 'Authoritative fantasy draft selection; never NFL draft/ADP/projection data.';


--
-- Name: COLUMN trade_intel_assets.resolved_round_slot; Type: COMMENT; Schema: public; Owner: -
--

COMMENT ON COLUMN public.trade_intel_assets.resolved_round_slot IS 'Actual within-round selection position derived from provider pick_no.';


--
-- Name: trade_intel_assets_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE IF NOT EXISTS public.trade_intel_assets_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: trade_intel_assets_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.trade_intel_assets_id_seq OWNED BY public.trade_intel_assets.id;


--
-- Name: trade_intel_leagues; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.trade_intel_leagues (
    league_id text NOT NULL,
    season integer NOT NULL,
    num_teams integer,
    scoring_type text,
    league_type integer,
    discovered_at timestamp without time zone DEFAULT CURRENT_TIMESTAMP,
    last_crawled_at timestamp without time zone,
    last_crawled_week integer,
    crawl_enabled boolean DEFAULT true,
    is_superflex boolean,
    last_draft_adp_crawled_at timestamp without time zone,
    previous_league_id text,
    total_trades integer DEFAULT 0 NOT NULL,
    last_trade_at timestamp with time zone
);


--
-- Name: trade_intel_packages; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.trade_intel_packages (
    id bigint NOT NULL,
    anchor_player_id text NOT NULL,
    package_key text NOT NULL,
    season integer NOT NULL,
    occurrence_count numeric DEFAULT 1,
    avg_value_diff numeric(10,2),
    last_seen_at timestamp without time zone DEFAULT CURRENT_TIMESTAMP
);


--
-- Name: trade_intel_packages_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE IF NOT EXISTS public.trade_intel_packages_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: trade_intel_packages_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.trade_intel_packages_id_seq OWNED BY public.trade_intel_packages.id;


--
-- Name: trade_intel_player_stats; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.trade_intel_player_stats (
    player_id text NOT NULL,
    season integer NOT NULL,
    week_updated integer,
    trade_count integer DEFAULT 0,
    trade_count_7d integer DEFAULT 0,
    trade_count_14d integer DEFAULT 0,
    trade_count_30d integer DEFAULT 0,
    market_value_1qb numeric(10,2),
    market_value_sf numeric(10,2),
    weighted_market_value_1qb numeric(10,2),
    weighted_market_value_sf numeric(10,2),
    market_value_1qb_14d numeric(10,2),
    market_value_sf_14d numeric(10,2),
    market_value_1qb_30d numeric(10,2),
    market_value_sf_30d numeric(10,2),
    market_value_1qb_90d numeric(10,2),
    market_value_sf_90d numeric(10,2),
    market_trend_1qb numeric(10,2),
    market_trend_sf numeric(10,2),
    avg_package_value numeric(10,2),
    avg_received_value numeric(10,2),
    avg_sent_value numeric(10,2),
    buy_count integer DEFAULT 0,
    sell_count integer DEFAULT 0,
    buy_sell_ratio numeric(5,2),
    updated_at timestamp without time zone DEFAULT CURRENT_TIMESTAMP,
    league_format text DEFAULT 'all'::text NOT NULL
);


--
-- Name: trade_intel_trades; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.trade_intel_trades (
    id bigint NOT NULL,
    league_id text NOT NULL,
    transaction_id text NOT NULL,
    season integer NOT NULL,
    week integer NOT NULL,
    status text,
    created_at timestamp without time zone,
    ingested_at timestamp without time zone DEFAULT CURRENT_TIMESTAMP,
    trade_context jsonb
);


--
-- Name: trade_intel_trades_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE IF NOT EXISTS public.trade_intel_trades_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: trade_intel_trades_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.trade_intel_trades_id_seq OWNED BY public.trade_intel_trades.id;


--
-- Name: trade_intel_users; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.trade_intel_users (
    user_id text NOT NULL,
    username text,
    source text,
    discovered_at timestamp without time zone DEFAULT CURRENT_TIMESTAMP,
    last_seeded_at timestamp without time zone,
    contrib_opt_in boolean DEFAULT false NOT NULL
);


--
-- Name: user_league_subscriptions; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.user_league_subscriptions (
    id integer NOT NULL,
    user_id text NOT NULL,
    platform text DEFAULT 'sleeper'::text NOT NULL,
    league_id text NOT NULL,
    subscription_status text DEFAULT 'active'::text NOT NULL,
    stripe_subscription_id text,
    stripe_customer_id text,
    expires_at timestamp with time zone NOT NULL,
    created_at timestamp with time zone DEFAULT now(),
    updated_at timestamp with time zone DEFAULT now(),
    billing_interval text DEFAULT 'year'::text NOT NULL,
    CONSTRAINT valid_user_league_status CHECK ((subscription_status = ANY (ARRAY['active'::text, 'canceled'::text, 'expired'::text])))
);


--
-- Name: TABLE user_league_subscriptions; Type: COMMENT; Schema: public; Owner: -
--

COMMENT ON TABLE public.user_league_subscriptions IS 'Buyer-only PRO for a single selected league ($5/year)';


--
-- Name: user_league_subscriptions_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE IF NOT EXISTS public.user_league_subscriptions_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: user_league_subscriptions_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.user_league_subscriptions_id_seq OWNED BY public.user_league_subscriptions.id;


--
-- Name: user_leagues; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.user_leagues (
    id integer NOT NULL,
    account_id integer NOT NULL,
    platform text NOT NULL,
    league_id text NOT NULL,
    season integer,
    team_id text,
    name text,
    is_favorite boolean DEFAULT false NOT NULL,
    favorited_at timestamp with time zone,
    added_at timestamp with time zone DEFAULT now(),
    provider_connection_id integer
);


--
-- Name: user_leagues_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE IF NOT EXISTS public.user_leagues_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: user_leagues_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.user_leagues_id_seq OWNED BY public.user_leagues.id;


--
-- Name: user_subscriptions; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.user_subscriptions (
    id integer NOT NULL,
    user_id text NOT NULL,
    platform text DEFAULT 'sleeper'::text NOT NULL,
    subscription_status text DEFAULT 'active'::text NOT NULL,
    stripe_subscription_id text,
    stripe_customer_id text,
    expires_at timestamp with time zone NOT NULL,
    created_at timestamp with time zone DEFAULT now(),
    updated_at timestamp with time zone DEFAULT now(),
    billing_interval text DEFAULT 'year'::text NOT NULL,
    plan_key text,
    CONSTRAINT valid_user_status CHECK ((subscription_status = ANY (ARRAY['active'::text, 'canceled'::text, 'expired'::text])))
);


--
-- Name: user_subscriptions_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE IF NOT EXISTS public.user_subscriptions_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: user_subscriptions_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.user_subscriptions_id_seq OWNED BY public.user_subscriptions.id;


--
-- Name: vacated_opportunity; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.vacated_opportunity (
    id integer NOT NULL,
    team character varying(10) NOT NULL,
    "position" character varying(5) NOT NULL,
    season integer NOT NULL,
    total_targets_vacated integer DEFAULT 0,
    total_carries_vacated integer DEFAULT 0,
    total_snap_share_vacated numeric DEFAULT 0.0,
    departed_players jsonb,
    calculated_at timestamp without time zone DEFAULT now()
);


--
-- Name: vacated_opportunity_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE IF NOT EXISTS public.vacated_opportunity_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: vacated_opportunity_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.vacated_opportunity_id_seq OWNED BY public.vacated_opportunity.id;


--
-- Name: weekly_breakout_runs; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.weekly_breakout_runs (
    id integer NOT NULL,
    season integer NOT NULL,
    as_of_week integer NOT NULL,
    as_of_date date NOT NULL,
    scoring_version character varying(40),
    mode character varying(20),
    status character varying(20),
    candidates_scored integer DEFAULT 0,
    records_saved integer DEFAULT 0,
    weeks_covered integer DEFAULT 0,
    detail jsonb,
    calculated_at timestamp without time zone DEFAULT now(),
    expected_row_count integer DEFAULT 0,
    inserted_row_count integer DEFAULT 0,
    completed_at timestamp without time zone
);


--
-- Name: weekly_breakout_runs_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE IF NOT EXISTS public.weekly_breakout_runs_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: weekly_breakout_runs_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.weekly_breakout_runs_id_seq OWNED BY public.weekly_breakout_runs.id;


--
-- Name: weekly_breakout_scores; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.weekly_breakout_scores (
    id integer NOT NULL,
    player_id character varying(50) NOT NULL,
    player_name character varying(255),
    season integer NOT NULL,
    as_of_week integer NOT NULL,
    as_of_date date NOT NULL,
    team character varying(10),
    "position" character varying(5),
    scoring_version character varying(40) NOT NULL,
    classification character varying(30),
    breakout_score numeric,
    confidence numeric,
    provisional boolean DEFAULT false,
    baseline_source character varying(20),
    evaluated_weeks integer[],
    recent_weeks integer[],
    baseline_weeks integer[],
    recent_games integer,
    baseline_games integer,
    coverage_fraction numeric,
    reasons text,
    risks text,
    evidence jsonb,
    calculated_at timestamp without time zone DEFAULT now(),
    run_id bigint
);


--
-- Name: weekly_breakout_scores_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE IF NOT EXISTS public.weekly_breakout_scores_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: weekly_breakout_scores_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.weekly_breakout_scores_id_seq OWNED BY public.weekly_breakout_scores.id;


--
-- Name: yahoo_oauth_tokens; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE IF NOT EXISTS public.yahoo_oauth_tokens (
    guid text NOT NULL,
    access_token text NOT NULL,
    refresh_token text NOT NULL,
    expires_at timestamp with time zone NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL
);


--
-- Name: account_auth_identities id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.account_auth_identities ALTER COLUMN id SET DEFAULT nextval('public.account_auth_identities_id_seq'::regclass);


--
-- Name: accounts id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.accounts ALTER COLUMN id SET DEFAULT nextval('public.accounts_id_seq'::regclass);


--
-- Name: autopilot_audit id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.autopilot_audit ALTER COLUMN id SET DEFAULT nextval('public.autopilot_audit_id_seq'::regclass);


--
-- Name: autopilot_notify_queue id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.autopilot_notify_queue ALTER COLUMN id SET DEFAULT nextval('public.autopilot_notify_queue_id_seq'::regclass);


--
-- Name: autopilot_plans id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.autopilot_plans ALTER COLUMN id SET DEFAULT nextval('public.autopilot_plans_id_seq'::regclass);


--
-- Name: autopilot_settings id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.autopilot_settings ALTER COLUMN id SET DEFAULT nextval('public.autopilot_settings_id_seq'::regclass);


--
-- Name: autopilot_waiver_cascades id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.autopilot_waiver_cascades ALTER COLUMN id SET DEFAULT nextval('public.autopilot_waiver_cascades_id_seq'::regclass);


--
-- Name: autopilot_watchdog_notices id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.autopilot_watchdog_notices ALTER COLUMN id SET DEFAULT nextval('public.autopilot_watchdog_notices_id_seq'::regclass);


--
-- Name: breakout_opportunity_scores id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.breakout_opportunity_scores ALTER COLUMN id SET DEFAULT nextval('public.breakout_opportunity_scores_id_seq'::regclass);


--
-- Name: draft_adp_picks id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.draft_adp_picks ALTER COLUMN id SET DEFAULT nextval('public.draft_adp_picks_id_seq'::regclass);


--
-- Name: email_delivery_events id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.email_delivery_events ALTER COLUMN id SET DEFAULT nextval('public.email_delivery_events_id_seq'::regclass);


--
-- Name: fantasy_provider_connections id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.fantasy_provider_connections ALTER COLUMN id SET DEFAULT nextval('public.fantasy_provider_connections_id_seq'::regclass);


--
-- Name: league_subscriptions id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.league_subscriptions ALTER COLUMN id SET DEFAULT nextval('public.league_subscriptions_id_seq'::regclass);


--
-- Name: market_snapshots id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.market_snapshots ALTER COLUMN id SET DEFAULT nextval('public.market_snapshots_id_seq'::regclass);


--
-- Name: matchup_moments id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.matchup_moments ALTER COLUMN id SET DEFAULT nextval('public.matchup_moments_id_seq'::regclass);


--
-- Name: pro_league_slots id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.pro_league_slots ALTER COLUMN id SET DEFAULT nextval('public.pro_league_slots_id_seq'::regclass);


--
-- Name: pro_trials id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.pro_trials ALTER COLUMN id SET DEFAULT nextval('public.pro_trials_id_seq'::regclass);


--
-- Name: projected_opportunity id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.projected_opportunity ALTER COLUMN id SET DEFAULT nextval('public.projected_opportunity_id_seq'::regclass);


--
-- Name: prospect_accuracy_reports id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.prospect_accuracy_reports ALTER COLUMN id SET DEFAULT nextval('public.prospect_accuracy_reports_id_seq'::regclass);


--
-- Name: prospect_class_archive id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.prospect_class_archive ALTER COLUMN id SET DEFAULT nextval('public.prospect_class_archive_id_seq'::regclass);


--
-- Name: prospect_reference_population id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.prospect_reference_population ALTER COLUMN id SET DEFAULT nextval('public.prospect_reference_population_id_seq'::regclass);


--
-- Name: rookie_mock_draft_entries id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.rookie_mock_draft_entries ALTER COLUMN id SET DEFAULT nextval('public.rookie_mock_draft_entries_id_seq'::regclass);


--
-- Name: rookie_prospect_source_data id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.rookie_prospect_source_data ALTER COLUMN id SET DEFAULT nextval('public.rookie_prospect_source_data_id_seq'::regclass);


--
-- Name: roster_changes id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.roster_changes ALTER COLUMN id SET DEFAULT nextval('public.roster_changes_id_seq'::regclass);


--
-- Name: trade_intel_assets id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.trade_intel_assets ALTER COLUMN id SET DEFAULT nextval('public.trade_intel_assets_id_seq'::regclass);


--
-- Name: trade_intel_packages id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.trade_intel_packages ALTER COLUMN id SET DEFAULT nextval('public.trade_intel_packages_id_seq'::regclass);


--
-- Name: trade_intel_trades id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.trade_intel_trades ALTER COLUMN id SET DEFAULT nextval('public.trade_intel_trades_id_seq'::regclass);


--
-- Name: user_league_subscriptions id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.user_league_subscriptions ALTER COLUMN id SET DEFAULT nextval('public.user_league_subscriptions_id_seq'::regclass);


--
-- Name: user_leagues id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.user_leagues ALTER COLUMN id SET DEFAULT nextval('public.user_leagues_id_seq'::regclass);


--
-- Name: user_subscriptions id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.user_subscriptions ALTER COLUMN id SET DEFAULT nextval('public.user_subscriptions_id_seq'::regclass);


--
-- Name: vacated_opportunity id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.vacated_opportunity ALTER COLUMN id SET DEFAULT nextval('public.vacated_opportunity_id_seq'::regclass);


--
-- Name: weekly_breakout_runs id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.weekly_breakout_runs ALTER COLUMN id SET DEFAULT nextval('public.weekly_breakout_runs_id_seq'::regclass);


--
-- Name: weekly_breakout_scores id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.weekly_breakout_scores ALTER COLUMN id SET DEFAULT nextval('public.weekly_breakout_scores_id_seq'::regclass);


--
-- Name: account_auth_identities account_auth_identities_auth_provider_auth_provider_subject_key; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.account_auth_identities
        ADD CONSTRAINT account_auth_identities_auth_provider_auth_provider_subject_key UNIQUE (auth_provider, auth_provider_subject);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: account_auth_identities account_auth_identities_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.account_auth_identities
        ADD CONSTRAINT account_auth_identities_pkey PRIMARY KEY (id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: account_league_visits account_league_visits_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.account_league_visits
        ADD CONSTRAINT account_league_visits_pkey PRIMARY KEY (account_id, platform, league_id, season);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: account_notification_preferences account_notification_preferences_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.account_notification_preferences
        ADD CONSTRAINT account_notification_preferences_pkey PRIMARY KEY (account_id, channel, notification_type);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: accounts accounts_apple_sub_key; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.accounts
        ADD CONSTRAINT accounts_apple_sub_key UNIQUE (apple_sub);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: accounts accounts_email_key; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.accounts
        ADD CONSTRAINT accounts_email_key UNIQUE (email);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: accounts accounts_google_sub_key; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.accounts
        ADD CONSTRAINT accounts_google_sub_key UNIQUE (google_sub);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: accounts accounts_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.accounts
        ADD CONSTRAINT accounts_pkey PRIMARY KEY (id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: adp_snapshots adp_snapshots_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.adp_snapshots
        ADD CONSTRAINT adp_snapshots_pkey PRIMARY KEY (source, season, player_id, draft_type, qb_format);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: autopilot_account_state autopilot_account_state_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.autopilot_account_state
        ADD CONSTRAINT autopilot_account_state_pkey PRIMARY KEY (account_id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: autopilot_audit autopilot_audit_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.autopilot_audit
        ADD CONSTRAINT autopilot_audit_pkey PRIMARY KEY (id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: autopilot_notify_queue autopilot_notify_queue_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.autopilot_notify_queue
        ADD CONSTRAINT autopilot_notify_queue_pkey PRIMARY KEY (id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: autopilot_plans autopilot_plans_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.autopilot_plans
        ADD CONSTRAINT autopilot_plans_pkey PRIMARY KEY (id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: autopilot_settings autopilot_settings_account_id_platform_league_id_season_key; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.autopilot_settings
        ADD CONSTRAINT autopilot_settings_account_id_platform_league_id_season_key UNIQUE (account_id, platform, league_id, season);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: autopilot_settings autopilot_settings_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.autopilot_settings
        ADD CONSTRAINT autopilot_settings_pkey PRIMARY KEY (id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: autopilot_waiver_cascades autopilot_waiver_cascades_account_id_platform_league_id_sea_key; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.autopilot_waiver_cascades
        ADD CONSTRAINT autopilot_waiver_cascades_account_id_platform_league_id_sea_key UNIQUE (account_id, platform, league_id, season, scoring_period, gap_slot_id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: autopilot_waiver_cascades autopilot_waiver_cascades_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.autopilot_waiver_cascades
        ADD CONSTRAINT autopilot_waiver_cascades_pkey PRIMARY KEY (id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: autopilot_watchdog_notices autopilot_watchdog_notices_account_id_platform_league_id_se_key; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.autopilot_watchdog_notices
        ADD CONSTRAINT autopilot_watchdog_notices_account_id_platform_league_id_se_key UNIQUE (account_id, platform, league_id, season, scoring_period, window_start);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: autopilot_watchdog_notices autopilot_watchdog_notices_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.autopilot_watchdog_notices
        ADD CONSTRAINT autopilot_watchdog_notices_pkey PRIMARY KEY (id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: breakout_opportunity_scores breakout_opportunity_scores_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.breakout_opportunity_scores
        ADD CONSTRAINT breakout_opportunity_scores_pkey PRIMARY KEY (id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: breakout_opportunity_scores breakout_opportunity_scores_player_id_season_as_of_date_key; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.breakout_opportunity_scores
        ADD CONSTRAINT breakout_opportunity_scores_player_id_season_as_of_date_key UNIQUE (player_id, season, as_of_date);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: draft_adp_drafts draft_adp_drafts_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.draft_adp_drafts
        ADD CONSTRAINT draft_adp_drafts_pkey PRIMARY KEY (draft_id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: draft_adp_picks draft_adp_picks_draft_id_pick_no_key; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.draft_adp_picks
        ADD CONSTRAINT draft_adp_picks_draft_id_pick_no_key UNIQUE (draft_id, pick_no);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: draft_adp_picks draft_adp_picks_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.draft_adp_picks
        ADD CONSTRAINT draft_adp_picks_pkey PRIMARY KEY (id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: draft_adp draft_adp_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.draft_adp
        ADD CONSTRAINT draft_adp_pkey PRIMARY KEY (player_id, draft_type, season, is_superflex, num_teams);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: email_delivery_events email_delivery_events_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.email_delivery_events
        ADD CONSTRAINT email_delivery_events_pkey PRIMARY KEY (id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: email_suppressions email_suppressions_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.email_suppressions
        ADD CONSTRAINT email_suppressions_pkey PRIMARY KEY (email);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: fantasy_provider_connections fantasy_provider_connections_account_id_provider_connection_key; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.fantasy_provider_connections
        ADD CONSTRAINT fantasy_provider_connections_account_id_provider_connection_key UNIQUE (account_id, provider, connection_method);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: fantasy_provider_connections fantasy_provider_connections_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.fantasy_provider_connections
        ADD CONSTRAINT fantasy_provider_connections_pkey PRIMARY KEY (id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: historical_prospect_grades historical_prospect_grades_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.historical_prospect_grades
        ADD CONSTRAINT historical_prospect_grades_pkey PRIMARY KEY (player_id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: league_rules league_rules_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.league_rules
        ADD CONSTRAINT league_rules_pkey PRIMARY KEY (platform, league_id, season);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: league_subscriptions league_subscriptions_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.league_subscriptions
        ADD CONSTRAINT league_subscriptions_pkey PRIMARY KEY (id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: luck_index luck_index_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.luck_index
        ADD CONSTRAINT luck_index_pkey PRIMARY KEY (league_id, season, roster_id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: market_consensus market_consensus_canonical_player_id_season_week_context_st_key; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.market_consensus
        ADD CONSTRAINT market_consensus_canonical_player_id_season_week_context_st_key UNIQUE NULLS NOT DISTINCT (canonical_player_id, season, week, context, stat_type);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: market_projections market_projections_canonical_player_id_season_week_context_key; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.market_projections
        ADD CONSTRAINT market_projections_canonical_player_id_season_week_context_key UNIQUE NULLS NOT DISTINCT (canonical_player_id, season, week, context);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: market_snapshots market_snapshots_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.market_snapshots
        ADD CONSTRAINT market_snapshots_pkey PRIMARY KEY (id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: market_snapshots market_snapshots_provider_provider_event_id_provider_player_key; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.market_snapshots
        ADD CONSTRAINT market_snapshots_provider_provider_event_id_provider_player_key UNIQUE (provider, provider_event_id, provider_player_id, stat_type, sportsbook, observed_at);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: market_team_environments market_team_environments_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.market_team_environments
        ADD CONSTRAINT market_team_environments_pkey PRIMARY KEY (season, team);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: matchup_moments matchup_moments_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.matchup_moments
        ADD CONSTRAINT matchup_moments_pkey PRIMARY KEY (id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: pending_provider_connections pending_provider_connections_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.pending_provider_connections
        ADD CONSTRAINT pending_provider_connections_pkey PRIMARY KEY (token_hash);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: player_current_team player_current_team_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.player_current_team
        ADD CONSTRAINT player_current_team_pkey PRIMARY KEY (player_id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: player_external_ids player_external_ids_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.player_external_ids
        ADD CONSTRAINT player_external_ids_pkey PRIMARY KEY (provider, provider_player_id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: player_values player_values_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.player_values
        ADD CONSTRAINT player_values_pkey PRIMARY KEY (player_id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: player_weekly_metrics player_weekly_metrics_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.player_weekly_metrics
        ADD CONSTRAINT player_weekly_metrics_pkey PRIMARY KEY (player_id, season, week);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: playoff_odds playoff_odds_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.playoff_odds
        ADD CONSTRAINT playoff_odds_pkey PRIMARY KEY (league_id, season, week, roster_id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: power_rank_history power_rank_history_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.power_rank_history
        ADD CONSTRAINT power_rank_history_pkey PRIMARY KEY (league_id, season, week, owner_key);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: pro_league_slots pro_league_slots_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.pro_league_slots
        ADD CONSTRAINT pro_league_slots_pkey PRIMARY KEY (id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: pro_trials pro_trials_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.pro_trials
        ADD CONSTRAINT pro_trials_pkey PRIMARY KEY (id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: pro_trials pro_trials_user_key_key; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.pro_trials
        ADD CONSTRAINT pro_trials_user_key_key UNIQUE (user_key);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: projected_opportunity projected_opportunity_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.projected_opportunity
        ADD CONSTRAINT projected_opportunity_pkey PRIMARY KEY (id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: projected_opportunity projected_opportunity_player_id_season_key; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.projected_opportunity
        ADD CONSTRAINT projected_opportunity_player_id_season_key UNIQUE (player_id, season);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: prospect_accuracy_reports prospect_accuracy_reports_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.prospect_accuracy_reports
        ADD CONSTRAINT prospect_accuracy_reports_pkey PRIMARY KEY (id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: prospect_accuracy_reports prospect_accuracy_reports_report_year_draft_class_year_posi_key; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.prospect_accuracy_reports
        ADD CONSTRAINT prospect_accuracy_reports_report_year_draft_class_year_posi_key UNIQUE (report_year, draft_class_year, "position", tier);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: prospect_board_snapshots prospect_board_snapshots_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.prospect_board_snapshots
        ADD CONSTRAINT prospect_board_snapshots_pkey PRIMARY KEY (source, snapshot_date, player_key);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: prospect_class_archive prospect_class_archive_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.prospect_class_archive
        ADD CONSTRAINT prospect_class_archive_pkey PRIMARY KEY (id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: prospect_class_archive prospect_class_archive_position_draft_class_year_player_nam_key; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.prospect_class_archive
        ADD CONSTRAINT prospect_class_archive_position_draft_class_year_player_nam_key UNIQUE ("position", draft_class_year, player_name);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: prospect_nfl_outcomes prospect_nfl_outcomes_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.prospect_nfl_outcomes
        ADD CONSTRAINT prospect_nfl_outcomes_pkey PRIMARY KEY (player_id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: prospect_reference_population prospect_reference_population_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.prospect_reference_population
        ADD CONSTRAINT prospect_reference_population_pkey PRIMARY KEY (id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: prospect_reference_population prospect_reference_population_position_draft_class_year_pla_key; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.prospect_reference_population
        ADD CONSTRAINT prospect_reference_population_position_draft_class_year_pla_key UNIQUE ("position", draft_class_year, player_name);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: prospect_v5_model_artifact prospect_v5_model_artifact_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.prospect_v5_model_artifact
        ADD CONSTRAINT prospect_v5_model_artifact_pkey PRIMARY KEY (id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: redzone_plays redzone_plays_pidmig_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.redzone_plays
        ADD CONSTRAINT redzone_plays_pidmig_pkey PRIMARY KEY (season, game_id, play_id, pid);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: role_snapshots role_snapshots_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.role_snapshots
        ADD CONSTRAINT role_snapshots_pkey PRIMARY KEY (platform, league_id, season, week);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: rookie_active_class rookie_active_class_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.rookie_active_class
        ADD CONSTRAINT rookie_active_class_pkey PRIMARY KEY (draft_class_year);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: rookie_mock_draft_consensus rookie_mock_draft_consensus_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.rookie_mock_draft_consensus
        ADD CONSTRAINT rookie_mock_draft_consensus_pkey PRIMARY KEY (player_id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: rookie_mock_draft_entries rookie_mock_draft_entries_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.rookie_mock_draft_entries
        ADD CONSTRAINT rookie_mock_draft_entries_pkey PRIMARY KEY (id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: rookie_prospect_athleticism rookie_prospect_athleticism_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.rookie_prospect_athleticism
        ADD CONSTRAINT rookie_prospect_athleticism_pkey PRIMARY KEY (player_id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: rookie_prospect_pbp_derived rookie_prospect_pbp_derived_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.rookie_prospect_pbp_derived
        ADD CONSTRAINT rookie_prospect_pbp_derived_pkey PRIMARY KEY (player_id, season);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: rookie_prospect_pbp_game_logs rookie_prospect_pbp_game_logs_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.rookie_prospect_pbp_game_logs
        ADD CONSTRAINT rookie_prospect_pbp_game_logs_pkey PRIMARY KEY (player_id, season);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: rookie_prospect_recruiting rookie_prospect_recruiting_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.rookie_prospect_recruiting
        ADD CONSTRAINT rookie_prospect_recruiting_pkey PRIMARY KEY (player_id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: rookie_prospect_source_data rookie_prospect_source_data_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.rookie_prospect_source_data
        ADD CONSTRAINT rookie_prospect_source_data_pkey PRIMARY KEY (id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: rookie_prospect_source_data rookie_prospect_source_data_player_id_season_source_key; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.rookie_prospect_source_data
        ADD CONSTRAINT rookie_prospect_source_data_player_id_season_source_key UNIQUE (player_id, season, source);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: rookie_prospect_target_zone_coverage rookie_prospect_target_zone_coverage_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.rookie_prospect_target_zone_coverage
        ADD CONSTRAINT rookie_prospect_target_zone_coverage_pkey PRIMARY KEY (player_id, season);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: rookie_prospect_target_zone_team_totals rookie_prospect_target_zone_team_totals_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.rookie_prospect_target_zone_team_totals
        ADD CONSTRAINT rookie_prospect_target_zone_team_totals_pkey PRIMARY KEY (season, team);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: rookie_prospect_target_zones rookie_prospect_target_zones_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.rookie_prospect_target_zones
        ADD CONSTRAINT rookie_prospect_target_zones_pkey PRIMARY KEY (player_id, season, depth, direction);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: rookie_prospect_wepa rookie_prospect_wepa_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.rookie_prospect_wepa
        ADD CONSTRAINT rookie_prospect_wepa_pkey PRIMARY KEY (player_id, season, wepa_type);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: rookie_prospects rookie_prospects_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.rookie_prospects
        ADD CONSTRAINT rookie_prospects_pkey PRIMARY KEY (player_id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: rookie_rankings rookie_rankings_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.rookie_rankings
        ADD CONSTRAINT rookie_rankings_pkey PRIMARY KEY (player_id, draft_class_year);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: rookie_team_context rookie_team_context_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.rookie_team_context
        ADD CONSTRAINT rookie_team_context_pkey PRIMARY KEY (school, season);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: rookie_value_history rookie_value_history_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.rookie_value_history
        ADD CONSTRAINT rookie_value_history_pkey PRIMARY KEY (player_id, snapshot_date);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: roster_changes roster_changes_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.roster_changes
        ADD CONSTRAINT roster_changes_pkey PRIMARY KEY (id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: roster_changes roster_changes_player_id_old_team_new_team_season_key; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.roster_changes
        ADD CONSTRAINT roster_changes_player_id_old_team_new_team_season_key UNIQUE (player_id, old_team, new_team, season);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: team_play_volume team_play_volume_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.team_play_volume
        ADD CONSTRAINT team_play_volume_pkey PRIMARY KEY (season, team);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: trade_intel_assets trade_intel_assets_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.trade_intel_assets
        ADD CONSTRAINT trade_intel_assets_pkey PRIMARY KEY (id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: trade_intel_leagues trade_intel_leagues_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.trade_intel_leagues
        ADD CONSTRAINT trade_intel_leagues_pkey PRIMARY KEY (league_id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: trade_intel_packages trade_intel_packages_anchor_player_id_package_key_season_key; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.trade_intel_packages
        ADD CONSTRAINT trade_intel_packages_anchor_player_id_package_key_season_key UNIQUE (anchor_player_id, package_key, season);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: trade_intel_packages trade_intel_packages_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.trade_intel_packages
        ADD CONSTRAINT trade_intel_packages_pkey PRIMARY KEY (id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: trade_intel_player_stats trade_intel_player_stats_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.trade_intel_player_stats
        ADD CONSTRAINT trade_intel_player_stats_pkey PRIMARY KEY (player_id, season, league_format);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: trade_intel_trades trade_intel_trades_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.trade_intel_trades
        ADD CONSTRAINT trade_intel_trades_pkey PRIMARY KEY (id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: trade_intel_trades trade_intel_trades_transaction_id_key; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.trade_intel_trades
        ADD CONSTRAINT trade_intel_trades_transaction_id_key UNIQUE (transaction_id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: trade_intel_users trade_intel_users_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.trade_intel_users
        ADD CONSTRAINT trade_intel_users_pkey PRIMARY KEY (user_id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: pro_league_slots unique_pro_league_slot; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.pro_league_slots
        ADD CONSTRAINT unique_pro_league_slot UNIQUE (user_id, platform, league_id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: user_league_subscriptions user_league_subscriptions_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.user_league_subscriptions
        ADD CONSTRAINT user_league_subscriptions_pkey PRIMARY KEY (id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: user_league_subscriptions user_league_subscriptions_user_id_platform_league_id_key; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.user_league_subscriptions
        ADD CONSTRAINT user_league_subscriptions_user_id_platform_league_id_key UNIQUE (user_id, platform, league_id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: user_leagues user_leagues_account_id_platform_league_id_season_key; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.user_leagues
        ADD CONSTRAINT user_leagues_account_id_platform_league_id_season_key UNIQUE (account_id, platform, league_id, season);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: user_leagues user_leagues_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.user_leagues
        ADD CONSTRAINT user_leagues_pkey PRIMARY KEY (id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: user_subscriptions user_subscriptions_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.user_subscriptions
        ADD CONSTRAINT user_subscriptions_pkey PRIMARY KEY (id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: user_subscriptions user_subscriptions_user_id_platform_key; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.user_subscriptions
        ADD CONSTRAINT user_subscriptions_user_id_platform_key UNIQUE (user_id, platform);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: vacated_opportunity vacated_opportunity_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.vacated_opportunity
        ADD CONSTRAINT vacated_opportunity_pkey PRIMARY KEY (id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: vacated_opportunity vacated_opportunity_team_position_season_key; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.vacated_opportunity
        ADD CONSTRAINT vacated_opportunity_team_position_season_key UNIQUE (team, "position", season);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: weekly_breakout_runs weekly_breakout_runs_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.weekly_breakout_runs
        ADD CONSTRAINT weekly_breakout_runs_pkey PRIMARY KEY (id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: weekly_breakout_runs weekly_breakout_runs_season_as_of_week_scoring_version_key; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.weekly_breakout_runs
        ADD CONSTRAINT weekly_breakout_runs_season_as_of_week_scoring_version_key UNIQUE (season, as_of_week, scoring_version);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: weekly_breakout_scores weekly_breakout_scores_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.weekly_breakout_scores
        ADD CONSTRAINT weekly_breakout_scores_pkey PRIMARY KEY (id);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: weekly_breakout_scores weekly_breakout_scores_player_id_season_as_of_week_scoring__key; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.weekly_breakout_scores
        ADD CONSTRAINT weekly_breakout_scores_player_id_season_as_of_week_scoring__key UNIQUE (player_id, season, as_of_week, scoring_version);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: yahoo_oauth_tokens yahoo_oauth_tokens_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.yahoo_oauth_tokens
        ADD CONSTRAINT yahoo_oauth_tokens_pkey PRIMARY KEY (guid);
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: account_notification_preferences_type_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS account_notification_preferences_type_idx ON public.account_notification_preferences USING btree (notification_type, enabled);


--
-- Name: email_delivery_events_account_week_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS email_delivery_events_account_week_idx ON public.email_delivery_events USING btree (account_id, email_type, iso_week);


--
-- Name: email_delivery_events_email_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS email_delivery_events_email_idx ON public.email_delivery_events USING btree (email);


--
-- Name: email_delivery_events_message_id_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS email_delivery_events_message_id_idx ON public.email_delivery_events USING btree (provider_message_id);


--
-- Name: fantasy_provider_connections_account_provider_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS fantasy_provider_connections_account_provider_idx ON public.fantasy_provider_connections USING btree (account_id, provider, connection_method);


--
-- Name: idx_adp_snapshots_lookup; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_adp_snapshots_lookup ON public.adp_snapshots USING btree (source, season, draft_type, qb_format);


--
-- Name: idx_adp_snapshots_player; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_adp_snapshots_player ON public.adp_snapshots USING btree (player_id);


--
-- Name: idx_autopilot_audit_league; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_autopilot_audit_league ON public.autopilot_audit USING btree (account_id, platform, league_id, season, created_at DESC);


--
-- Name: idx_autopilot_cascades_league; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_autopilot_cascades_league ON public.autopilot_waiver_cascades USING btree (account_id, platform, league_id, season, status);


--
-- Name: idx_autopilot_notify_queue_league; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_autopilot_notify_queue_league ON public.autopilot_notify_queue USING btree (account_id, platform, league_id, season, created_at);


--
-- Name: idx_autopilot_plans_league; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_autopilot_plans_league ON public.autopilot_plans USING btree (account_id, platform, league_id, season, status);


--
-- Name: idx_autopilot_settings_account; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_autopilot_settings_account ON public.autopilot_settings USING btree (account_id);


--
-- Name: idx_board_snapshots_year_player; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_board_snapshots_year_player ON public.prospect_board_snapshots USING btree (draft_year, player_key, snapshot_date);


--
-- Name: idx_breakout_scores_date; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_breakout_scores_date ON public.breakout_opportunity_scores USING btree (as_of_date);


--
-- Name: idx_breakout_scores_player; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_breakout_scores_player ON public.breakout_opportunity_scores USING btree (player_id);


--
-- Name: idx_breakout_scores_position_score; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_breakout_scores_position_score ON public.breakout_opportunity_scores USING btree ("position", breakout_opportunity_score DESC);


--
-- Name: idx_breakout_scores_season; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_breakout_scores_season ON public.breakout_opportunity_scores USING btree (season);


--
-- Name: idx_breakout_scores_season_score; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_breakout_scores_season_score ON public.breakout_opportunity_scores USING btree (season, breakout_opportunity_score DESC);


--
-- Name: idx_breakout_scores_ui_query; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_breakout_scores_ui_query ON public.breakout_opportunity_scores USING btree (season, "position", breakout_opportunity_score DESC) WHERE (breakout_opportunity_score >= (40)::numeric);


--
-- Name: idx_draft_adp_drafts_format; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_draft_adp_drafts_format ON public.draft_adp_drafts USING btree (league_format) WHERE (league_format IS NOT NULL);


--
-- Name: idx_draft_adp_drafts_league; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_draft_adp_drafts_league ON public.draft_adp_drafts USING btree (league_id);


--
-- Name: idx_draft_adp_drafts_season; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_draft_adp_drafts_season ON public.draft_adp_drafts USING btree (season);


--
-- Name: idx_draft_adp_drafts_season_started; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_draft_adp_drafts_season_started ON public.draft_adp_drafts USING btree (season, draft_started_at DESC NULLS LAST);


--
-- Name: idx_draft_adp_drafts_segment; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_draft_adp_drafts_segment ON public.draft_adp_drafts USING btree (draft_type, is_superflex, num_teams);


--
-- Name: idx_draft_adp_drafts_started; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_draft_adp_drafts_started ON public.draft_adp_drafts USING btree (draft_started_at) WHERE (draft_started_at IS NOT NULL);


--
-- Name: idx_draft_adp_drafts_type_sf; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_draft_adp_drafts_type_sf ON public.draft_adp_drafts USING btree (draft_type, is_superflex);


--
-- Name: idx_draft_adp_lookup; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_draft_adp_lookup ON public.draft_adp USING btree (draft_type, season, is_superflex, num_teams);


--
-- Name: idx_draft_adp_picks_draft; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_draft_adp_picks_draft ON public.draft_adp_picks USING btree (draft_id);


--
-- Name: idx_draft_adp_picks_player; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_draft_adp_picks_player ON public.draft_adp_picks USING btree (player_id);


--
-- Name: idx_draft_adp_picks_player_draft; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_draft_adp_picks_player_draft ON public.draft_adp_picks USING btree (player_id, draft_id);


--
-- Name: idx_external_ids_canonical; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_external_ids_canonical ON public.player_external_ids USING btree (canonical_player_id, provider);


--
-- Name: idx_hpg_position_score; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_hpg_position_score ON public.historical_prospect_grades USING btree ("position", prospect_score);


--
-- Name: idx_hpg_sleeper; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_hpg_sleeper ON public.historical_prospect_grades USING btree (sleeper_id) WHERE (sleeper_id IS NOT NULL);


--
-- Name: idx_hpg_year; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_hpg_year ON public.historical_prospect_grades USING btree (draft_class_year);


--
-- Name: idx_league_subs_expires_at; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_league_subs_expires_at ON public.league_subscriptions USING btree (expires_at);


--
-- Name: idx_league_subs_league_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_league_subs_league_id ON public.league_subscriptions USING btree (league_id);


--
-- Name: idx_luck_index_league; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_luck_index_league ON public.luck_index USING btree (league_id, season);


--
-- Name: idx_luck_index_tier; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_luck_index_tier ON public.luck_index USING btree (luck_tier);


--
-- Name: idx_market_consensus_context; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_market_consensus_context ON public.market_consensus USING btree (season, week, context, calculated_at DESC);


--
-- Name: idx_market_consensus_rolling; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_market_consensus_rolling ON public.market_consensus USING btree (season, context, canonical_player_id, stat_type, week, calculated_at DESC);


--
-- Name: idx_market_projections_read; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_market_projections_read ON public.market_projections USING btree (season, week, context, canonical_player_id);


--
-- Name: idx_market_snapshots_read; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_market_snapshots_read ON public.market_snapshots USING btree (season, week, canonical_player_id, stat_type, observed_at DESC);


--
-- Name: idx_market_team_environment_freshness; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_market_team_environment_freshness ON public.market_team_environments USING btree (season, observed_at DESC);


--
-- Name: idx_matchup_moments_lookup; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_matchup_moments_lookup ON public.matchup_moments USING btree (league_id, season, week, matchup_key, observed_at);


--
-- Name: idx_par_report; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_par_report ON public.prospect_accuracy_reports USING btree (report_year);


--
-- Name: idx_pca_position; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_pca_position ON public.prospect_class_archive USING btree ("position");


--
-- Name: idx_pca_year; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_pca_year ON public.prospect_class_archive USING btree (draft_class_year);


--
-- Name: idx_player_current_team_updated; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_player_current_team_updated ON public.player_current_team USING btree (updated_at DESC);


--
-- Name: idx_player_values_last_updated; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_player_values_last_updated ON public.player_values USING btree (last_updated);


--
-- Name: idx_player_values_position; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_player_values_position ON public.player_values USING btree ("position");


--
-- Name: idx_playoff_odds_league_season; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_playoff_odds_league_season ON public.playoff_odds USING btree (league_id, season, week);


--
-- Name: idx_playoff_odds_team; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_playoff_odds_team ON public.playoff_odds USING btree (roster_id);


--
-- Name: idx_pno_hit; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_pno_hit ON public.prospect_nfl_outcomes USING btree (is_hit) WHERE is_hit;


--
-- Name: idx_pno_position; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_pno_position ON public.prospect_nfl_outcomes USING btree ("position");


--
-- Name: idx_pno_year; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_pno_year ON public.prospect_nfl_outcomes USING btree (draft_class_year);


--
-- Name: idx_pro_league_slots_league; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_pro_league_slots_league ON public.pro_league_slots USING btree (platform, league_id);


--
-- Name: idx_pro_league_slots_user; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_pro_league_slots_user ON public.pro_league_slots USING btree (user_id, platform);


--
-- Name: idx_pro_trials_account_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_pro_trials_account_id ON public.pro_trials USING btree (account_id);


--
-- Name: idx_pro_trials_ends_at; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_pro_trials_ends_at ON public.pro_trials USING btree (trial_ends_at);


--
-- Name: idx_projected_opportunity_player_season; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_projected_opportunity_player_season ON public.projected_opportunity USING btree (player_id, season);


--
-- Name: idx_projected_opportunity_season_position; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_projected_opportunity_season_position ON public.projected_opportunity USING btree (season, "position");


--
-- Name: idx_projected_opportunity_season_score; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_projected_opportunity_season_score ON public.projected_opportunity USING btree (season, breakout_score DESC);


--
-- Name: idx_projected_opportunity_ui_query; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_projected_opportunity_ui_query ON public.projected_opportunity USING btree (season, "position", breakout_score DESC) WHERE (breakout_score >= (30)::numeric);


--
-- Name: idx_prp_position; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_prp_position ON public.prospect_reference_population USING btree ("position");


--
-- Name: idx_prp_year; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_prp_year ON public.prospect_reference_population USING btree (draft_class_year);


--
-- Name: idx_pv_calibrated; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_pv_calibrated ON public.player_values USING btree (calibrated_value_1qb DESC NULLS LAST);


--
-- Name: idx_pv_redraft; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_pv_redraft ON public.player_values USING btree (redraft_value_1qb DESC NULLS LAST);


--
-- Name: idx_pwm_season_player_week; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_pwm_season_player_week ON public.player_weekly_metrics USING btree (season, player_id, week);


--
-- Name: idx_pwm_season_week; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_pwm_season_week ON public.player_weekly_metrics USING btree (season, week);


--
-- Name: idx_redzone_plays_game_seq; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_redzone_plays_game_seq ON public.redzone_plays USING btree (season, game_id, seq);


--
-- Name: idx_redzone_plays_observed; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_redzone_plays_observed ON public.redzone_plays USING btree (observed_at);


--
-- Name: idx_redzone_plays_td_seen; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_redzone_plays_td_seen ON public.redzone_plays USING btree (season, observed_at) WHERE is_td;


--
-- Name: idx_redzone_plays_week; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_redzone_plays_week ON public.redzone_plays USING btree (season, week);


--
-- Name: idx_rmde_player; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_rmde_player ON public.rookie_mock_draft_entries USING btree (player_id, draft_class_year);


--
-- Name: idx_rookie_recruiting_class; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_rookie_recruiting_class ON public.rookie_prospect_recruiting USING btree (draft_class_year);


--
-- Name: idx_rookie_team_context_school; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_rookie_team_context_school ON public.rookie_team_context USING btree (school, season);


--
-- Name: idx_rookie_wepa_player; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_rookie_wepa_player ON public.rookie_prospect_wepa USING btree (player_id);


--
-- Name: idx_roster_changes_change_type_season; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_roster_changes_change_type_season ON public.roster_changes USING btree (change_type, season);


--
-- Name: idx_roster_changes_player_season; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_roster_changes_player_season ON public.roster_changes USING btree (player_id, season);


--
-- Name: idx_roster_changes_season_team_position; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_roster_changes_season_team_position ON public.roster_changes USING btree (season, new_team, "position");


--
-- Name: idx_rp_class; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_rp_class ON public.rookie_prospects USING btree (draft_class_year);


--
-- Name: idx_rp_draft_confirmed; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_rp_draft_confirmed ON public.rookie_prospects USING btree (draft_class_year, draft_confirmed) WHERE (draft_confirmed = true);


--
-- Name: idx_rp_position; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_rp_position ON public.rookie_prospects USING btree ("position");


--
-- Name: idx_rpsd_player; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_rpsd_player ON public.rookie_prospect_source_data USING btree (player_id);


--
-- Name: idx_rpsd_season; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_rpsd_season ON public.rookie_prospect_source_data USING btree (season);


--
-- Name: idx_rr_class_rank; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_rr_class_rank ON public.rookie_rankings USING btree (draft_class_year, overall_rank);


--
-- Name: idx_rvh_date; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_rvh_date ON public.rookie_value_history USING btree (snapshot_date);


--
-- Name: idx_team_play_volume_generated_at; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_team_play_volume_generated_at ON public.team_play_volume USING btree (season, generated_at DESC);


--
-- Name: idx_tia_player; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_tia_player ON public.trade_intel_assets USING btree (player_id);


--
-- Name: idx_tia_resolved_player; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_tia_resolved_player ON public.trade_intel_assets USING btree (resolved_player_id) WHERE (resolved_player_id IS NOT NULL);


--
-- Name: idx_tia_roster; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_tia_roster ON public.trade_intel_assets USING btree (pick_roster_id) WHERE (pick_roster_id IS NOT NULL);


--
-- Name: idx_tia_trade; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_tia_trade ON public.trade_intel_assets USING btree (trade_id);


--
-- Name: idx_tia_type; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_tia_type ON public.trade_intel_assets USING btree (asset_type);


--
-- Name: idx_til_crawl; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_til_crawl ON public.trade_intel_leagues USING btree (crawl_enabled, last_crawled_at);


--
-- Name: idx_til_last_trade_at; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_til_last_trade_at ON public.trade_intel_leagues USING btree (last_trade_at DESC NULLS LAST);


--
-- Name: idx_til_season; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_til_season ON public.trade_intel_leagues USING btree (season);


--
-- Name: idx_til_sf; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_til_sf ON public.trade_intel_leagues USING btree (is_superflex);


--
-- Name: idx_til_velocity_pick; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_til_velocity_pick ON public.trade_intel_leagues USING btree (league_type, last_trade_at DESC NULLS LAST, last_crawled_at NULLS FIRST) INCLUDE (league_id, season, last_crawled_week) WHERE (crawl_enabled = true);


--
-- Name: idx_tip_anchor; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_tip_anchor ON public.trade_intel_packages USING btree (anchor_player_id, season);


--
-- Name: idx_tips_season; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_tips_season ON public.trade_intel_player_stats USING btree (season);


--
-- Name: idx_tips_trade_count; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_tips_trade_count ON public.trade_intel_player_stats USING btree (trade_count_7d DESC);


--
-- Name: idx_tips_trend; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_tips_trend ON public.trade_intel_player_stats USING btree (market_trend_1qb DESC NULLS LAST);


--
-- Name: idx_tips_weighted; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_tips_weighted ON public.trade_intel_player_stats USING btree (weighted_market_value_1qb DESC NULLS LAST);


--
-- Name: idx_tit_created; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_tit_created ON public.trade_intel_trades USING btree (created_at);


--
-- Name: idx_tit_league; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_tit_league ON public.trade_intel_trades USING btree (league_id);


--
-- Name: idx_tit_season_created; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_tit_season_created ON public.trade_intel_trades USING btree (season, created_at DESC NULLS LAST, id DESC);


--
-- Name: idx_tit_season_week; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_tit_season_week ON public.trade_intel_trades USING btree (season, week);


--
-- Name: idx_tiu_seeded; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_tiu_seeded ON public.trade_intel_users USING btree (last_seeded_at NULLS FIRST);


--
-- Name: idx_user_league_subs_expires; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_user_league_subs_expires ON public.user_league_subscriptions USING btree (expires_at);


--
-- Name: idx_user_league_subs_league; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_user_league_subs_league ON public.user_league_subscriptions USING btree (platform, league_id);


--
-- Name: idx_user_league_subs_lookup; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_user_league_subs_lookup ON public.user_league_subscriptions USING btree (user_id, platform, league_id);


--
-- Name: idx_user_league_subs_stripe; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_user_league_subs_stripe ON public.user_league_subscriptions USING btree (stripe_subscription_id);


--
-- Name: idx_user_subs_expires_at; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_user_subs_expires_at ON public.user_subscriptions USING btree (expires_at);


--
-- Name: idx_user_subs_user_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_user_subs_user_id ON public.user_subscriptions USING btree (user_id);


--
-- Name: idx_vacated_opportunity_season; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_vacated_opportunity_season ON public.vacated_opportunity USING btree (season);


--
-- Name: idx_vacated_opportunity_team_position_season; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_vacated_opportunity_team_position_season ON public.vacated_opportunity USING btree (team, "position", season);


--
-- Name: idx_yahoo_oauth_tokens_expires; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS idx_yahoo_oauth_tokens_expires ON public.yahoo_oauth_tokens USING btree (expires_at);


--
-- Name: league_subscriptions_platform_league_uidx; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX IF NOT EXISTS league_subscriptions_platform_league_uidx ON public.league_subscriptions USING btree (platform, league_id);


--
-- Name: pending_provider_connections_expires_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX IF NOT EXISTS pending_provider_connections_expires_idx ON public.pending_provider_connections USING btree (expires_at);


--
-- Name: uq_mock_entry_per_analyst; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX IF NOT EXISTS uq_mock_entry_per_analyst ON public.rookie_mock_draft_entries USING btree (player_id, source_name, mock_date, COALESCE(analyst_name, ''::text));


--
-- Name: uq_tia_verified_pick_resolution; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX IF NOT EXISTS uq_tia_verified_pick_resolution ON public.trade_intel_assets USING btree (provider, trade_id, pick_season, pick_round, pick_roster_id) WHERE ((asset_type = 'pick'::text) AND (pick_roster_id IS NOT NULL));


--
-- Name: uq_wbr_snapshot_version; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX IF NOT EXISTS uq_wbr_snapshot_version ON public.weekly_breakout_runs USING btree (season, as_of_week, scoring_version);


--
-- Name: uq_wbs_snapshot_player_version; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX IF NOT EXISTS uq_wbs_snapshot_player_version ON public.weekly_breakout_scores USING btree (player_id, season, as_of_week, scoring_version);


--
-- Name: league_subscriptions update_league_subscriptions_updated_at; Type: TRIGGER; Schema: public; Owner: -
--

DROP TRIGGER IF EXISTS update_league_subscriptions_updated_at ON public.league_subscriptions;
CREATE TRIGGER update_league_subscriptions_updated_at BEFORE UPDATE ON public.league_subscriptions FOR EACH ROW EXECUTE FUNCTION public.update_updated_at_column();


--
-- Name: user_league_subscriptions update_user_league_subscriptions_updated_at; Type: TRIGGER; Schema: public; Owner: -
--

DROP TRIGGER IF EXISTS update_user_league_subscriptions_updated_at ON public.user_league_subscriptions;
CREATE TRIGGER update_user_league_subscriptions_updated_at BEFORE UPDATE ON public.user_league_subscriptions FOR EACH ROW EXECUTE FUNCTION public.update_updated_at_column();


--
-- Name: user_subscriptions update_user_subscriptions_updated_at; Type: TRIGGER; Schema: public; Owner: -
--

DROP TRIGGER IF EXISTS update_user_subscriptions_updated_at ON public.user_subscriptions;
CREATE TRIGGER update_user_subscriptions_updated_at BEFORE UPDATE ON public.user_subscriptions FOR EACH ROW EXECUTE FUNCTION public.update_updated_at_column();


--
-- Name: account_auth_identities account_auth_identities_account_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.account_auth_identities
        ADD CONSTRAINT account_auth_identities_account_id_fkey FOREIGN KEY (account_id) REFERENCES public.accounts(id) ON DELETE CASCADE;
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: account_league_visits account_league_visits_account_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.account_league_visits
        ADD CONSTRAINT account_league_visits_account_id_fkey FOREIGN KEY (account_id) REFERENCES public.accounts(id) ON DELETE CASCADE;
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: account_notification_preferences account_notification_preferences_account_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.account_notification_preferences
        ADD CONSTRAINT account_notification_preferences_account_id_fkey FOREIGN KEY (account_id) REFERENCES public.accounts(id) ON DELETE CASCADE;
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: draft_adp_picks draft_adp_picks_draft_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.draft_adp_picks
        ADD CONSTRAINT draft_adp_picks_draft_id_fkey FOREIGN KEY (draft_id) REFERENCES public.draft_adp_drafts(draft_id) ON DELETE CASCADE;
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: email_delivery_events email_delivery_events_account_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.email_delivery_events
        ADD CONSTRAINT email_delivery_events_account_id_fkey FOREIGN KEY (account_id) REFERENCES public.accounts(id) ON DELETE SET NULL;
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: fantasy_provider_connections fantasy_provider_connections_account_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.fantasy_provider_connections
        ADD CONSTRAINT fantasy_provider_connections_account_id_fkey FOREIGN KEY (account_id) REFERENCES public.accounts(id) ON DELETE CASCADE;
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: prospect_nfl_outcomes prospect_nfl_outcomes_player_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.prospect_nfl_outcomes
        ADD CONSTRAINT prospect_nfl_outcomes_player_id_fkey FOREIGN KEY (player_id) REFERENCES public.historical_prospect_grades(player_id) ON DELETE CASCADE;
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: rookie_mock_draft_consensus rookie_mock_draft_consensus_player_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.rookie_mock_draft_consensus
        ADD CONSTRAINT rookie_mock_draft_consensus_player_id_fkey FOREIGN KEY (player_id) REFERENCES public.rookie_prospects(player_id) ON DELETE CASCADE;
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: rookie_mock_draft_entries rookie_mock_draft_entries_player_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.rookie_mock_draft_entries
        ADD CONSTRAINT rookie_mock_draft_entries_player_id_fkey FOREIGN KEY (player_id) REFERENCES public.rookie_prospects(player_id) ON DELETE CASCADE;
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: rookie_prospect_athleticism rookie_prospect_athleticism_player_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.rookie_prospect_athleticism
        ADD CONSTRAINT rookie_prospect_athleticism_player_id_fkey FOREIGN KEY (player_id) REFERENCES public.rookie_prospects(player_id) ON DELETE CASCADE;
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: rookie_prospect_source_data rookie_prospect_source_data_player_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.rookie_prospect_source_data
        ADD CONSTRAINT rookie_prospect_source_data_player_id_fkey FOREIGN KEY (player_id) REFERENCES public.rookie_prospects(player_id) ON DELETE CASCADE;
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: trade_intel_assets trade_intel_assets_trade_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.trade_intel_assets
        ADD CONSTRAINT trade_intel_assets_trade_id_fkey FOREIGN KEY (trade_id) REFERENCES public.trade_intel_trades(id) ON DELETE CASCADE;
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: trade_intel_trades trade_intel_trades_league_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.trade_intel_trades
        ADD CONSTRAINT trade_intel_trades_league_id_fkey FOREIGN KEY (league_id) REFERENCES public.trade_intel_leagues(league_id) ON DELETE CASCADE;
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: user_leagues user_leagues_account_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.user_leagues
        ADD CONSTRAINT user_leagues_account_id_fkey FOREIGN KEY (account_id) REFERENCES public.accounts(id) ON DELETE CASCADE;
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- Name: user_leagues user_leagues_provider_connection_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

DO $$
BEGIN
    ALTER TABLE ONLY public.user_leagues
        ADD CONSTRAINT user_leagues_provider_connection_id_fkey FOREIGN KEY (provider_connection_id) REFERENCES public.fantasy_provider_connections(id) ON DELETE SET NULL;
EXCEPTION WHEN duplicate_object OR duplicate_table OR invalid_table_definition THEN NULL;
END
$$;


--
-- PostgreSQL database dump complete
--

-- =====================================================================
-- SEED DATA (class (c) from the audit: reference rows a fresh database
-- actually needs, lifted verbatim from the archived migrations).
-- =====================================================================

-- The pg_dump header above pins search_path to '' (all schema objects
-- in the dump are fully qualified). The seed statements below use the
-- unqualified names from their source migrations, so restore the
-- normal search_path first.
SET search_path = public;

-- From 005_rookie_system.sql: active draft classes.
INSERT INTO rookie_active_class (draft_class_year, is_active, offseason_start, draft_date, season_start, season_end, notes)
VALUES
    (2025, FALSE, '2025-02-01', '2025-04-24', '2025-09-04', '2026-01-11',
     '2025 class played their rookie NFL season Sep 2025 – Jan 2026'),
    (2026, TRUE,  '2026-02-01', '2026-04-23', '2026-09-10', '2027-01-10',
     '2026 class — upcoming draft, pre-draft evaluation window active')
ON CONFLICT (draft_class_year) DO NOTHING;

-- From 013_historical_prospect_grades.sql: historical prospect identity
-- rows (159 rows; grades are filled in later by the grading pipeline).
insert into historical_prospect_grades (player_id, name, position, draft_class_year, school, actual_pick, actual_round, actual_nfl_team)
values
  ('HIST_2016_JARED_GOFF',        'Jared Goff',          'QB', 2016, 'California',       1, 1, 'LAR'),
  ('HIST_2016_CARSON_WENTZ',      'Carson Wentz',        'QB', 2016, 'North Dakota St',  2, 1, 'PHI'),
  ('HIST_2016_EZEKIEL_ELLIOTT',   'Ezekiel Elliott',     'RB', 2016, 'Ohio State',       4, 1, 'DAL'),
  ('HIST_2016_COREY_COLEMAN',     'Corey Coleman',       'WR', 2016, 'Baylor',          15, 1, 'CLE'),
  ('HIST_2016_WILL_FULLER',       'Will Fuller',         'WR', 2016, 'Notre Dame',      21, 1, 'HOU'),
  ('HIST_2016_JOSH_DOCTSON',      'Josh Doctson',        'WR', 2016, 'TCU',             22, 1, 'WAS'),
  ('HIST_2016_LAQUON_TREADWELL',  'Laquon Treadwell',    'WR', 2016, 'Ole Miss',        23, 1, 'MIN'),
  ('HIST_2016_HUNTER_HENRY',      'Hunter Henry',        'TE', 2016, 'Arkansas',        35, 2, 'SD'),
  ('HIST_2016_DERRICK_HENRY',     'Derrick Henry',       'RB', 2016, 'Alabama',         45, 2, 'TEN'),
  ('HIST_2016_MICHAEL_THOMAS',    'Michael Thomas',      'WR', 2016, 'Ohio State',      47, 2, 'NO'),
  ('HIST_2016_TYLER_BOYD',        'Tyler Boyd',          'WR', 2016, 'Pittsburgh',      55, 2, 'CIN'),

  -- 2017
  ('HIST_2017_MITCHELL_TRUBISKY', 'Mitchell Trubisky',   'QB', 2017, 'North Carolina',   2, 1, 'CHI'),
  ('HIST_2017_LEONARD_FOURNETTE', 'Leonard Fournette',   'RB', 2017, 'LSU',              4, 1, 'JAX'),
  ('HIST_2017_COREY_DAVIS',       'Corey Davis',         'WR', 2017, 'Western Michigan', 5, 1, 'TEN'),
  ('HIST_2017_MIKE_WILLIAMS',     'Mike Williams',       'WR', 2017, 'Clemson',          7, 1, 'LAC'),
  ('HIST_2017_CHRISTIAN_MCCAFFREY','Christian McCaffrey','RB', 2017, 'Stanford',         8, 1, 'CAR'),
  ('HIST_2017_JOHN_ROSS',         'John Ross',           'WR', 2017, 'Washington',       9, 1, 'CIN'),
  ('HIST_2017_PATRICK_MAHOMES',   'Patrick Mahomes',     'QB', 2017, 'Texas Tech',      10, 1, 'KC'),
  ('HIST_2017_DESHAUN_WATSON',    'Deshaun Watson',      'QB', 2017, 'Clemson',         12, 1, 'HOU'),
  ('HIST_2017_OJ_HOWARD',         'O.J. Howard',         'TE', 2017, 'Alabama',         19, 1, 'TB'),
  ('HIST_2017_EVAN_ENGRAM',       'Evan Engram',         'TE', 2017, 'Ole Miss',        23, 1, 'NYG'),
  ('HIST_2017_DAVID_NJOKU',       'David Njoku',         'TE', 2017, 'Miami',           29, 1, 'CLE'),
  ('HIST_2017_DALVIN_COOK',       'Dalvin Cook',         'RB', 2017, 'Florida State',   41, 2, 'MIN'),
  ('HIST_2017_JOE_MIXON',         'Joe Mixon',           'RB', 2017, 'Oklahoma',        48, 2, 'CIN'),
  ('HIST_2017_JUJU_SMITH_SCHUSTER','JuJu Smith-Schuster','WR', 2017, 'USC',             62, 2, 'PIT'),
  ('HIST_2017_ALVIN_KAMARA',      'Alvin Kamara',        'RB', 2017, 'Tennessee',       67, 3, 'NO'),
  ('HIST_2017_COOPER_KUPP',       'Cooper Kupp',         'WR', 2017, 'Eastern Washington',69,3,'LAR')
ON CONFLICT (player_id) DO NOTHING;

insert into historical_prospect_grades (player_id, name, position, draft_class_year, school, actual_pick, actual_round, actual_nfl_team)
values
  ('HIST_2018_SAQUON_BARKLEY',   'Saquon Barkley',    'RB', 2018, 'Penn State',     2, 1, 'NYG'),
  ('HIST_2018_JOSH_ALLEN',       'Josh Allen',         'QB', 2018, 'Wyoming',        7, 1, 'BUF'),
  ('HIST_2018_BAKER_MAYFIELD',   'Baker Mayfield',     'QB', 2018, 'Oklahoma',       1, 1, 'CLE'),
  ('HIST_2018_LAMAR_JACKSON',    'Lamar Jackson',      'QB', 2018, 'Louisville',    32, 1, 'BAL'),
  ('HIST_2018_SAM_DARNOLD',      'Sam Darnold',        'QB', 2018, 'USC',            3, 1, 'NYJ'),
  ('HIST_2018_NICK_CHUBB',       'Nick Chubb',         'RB', 2018, 'Georgia',       35, 2, 'CLE'),
  ('HIST_2018_SONY_MICHEL',      'Sony Michel',        'RB', 2018, 'Georgia',       31, 1, 'NE'),
  ('HIST_2018_KERRYON_JOHNSON',  'Kerryon Johnson',    'RB', 2018, 'Auburn',        43, 2, 'DET'),
  ('HIST_2018_CALVIN_RIDLEY',    'Calvin Ridley',      'WR', 2018, 'Alabama',       26, 1, 'ATL'),
  ('HIST_2018_DJ_MOORE',         'D.J. Moore',         'WR', 2018, 'Maryland',      24, 1, 'CAR'),
  ('HIST_2018_COURTLAND_SUTTON', 'Courtland Sutton',   'WR', 2018, 'SMU',           40, 2, 'DEN'),
  ('HIST_2018_MIKE_GESICKI',     'Mike Gesicki',       'TE', 2018, 'Penn State',    42, 2, 'MIA')
ON CONFLICT (player_id) DO NOTHING;

insert into historical_prospect_grades (player_id, name, position, draft_class_year, school, actual_pick, actual_round, actual_nfl_team)
values
  ('HIST_2019_KYLER_MURRAY',      'Kyler Murray',      'QB', 2019, 'Oklahoma',       1, 1, 'ARI'),
  ('HIST_2019_DWAYNE_HASKINS',    'Dwayne Haskins',    'QB', 2019, 'Ohio State',    15, 1, 'WAS'),
  ('HIST_2019_DANIEL_JONES',      'Daniel Jones',      'QB', 2019, 'Duke',           6, 1, 'NYG'),
  ('HIST_2019_DREW_LOCK',         'Drew Lock',         'QB', 2019, 'Missouri',      42, 2, 'DEN'),
  ('HIST_2019_JOSH_JACOBS',       'Josh Jacobs',       'RB', 2019, 'Alabama',       24, 1, 'LV'),
  ('HIST_2019_MILES_SANDERS',     'Miles Sanders',     'RB', 2019, 'Penn State',    53, 2, 'PHI'),
  ('HIST_2019_DAVID_MONTGOMERY',  'David Montgomery',  'RB', 2019, 'Iowa State',    73, 3, 'CHI'),
  ('HIST_2019_DARRELL_HENDERSON', 'Darrell Henderson', 'RB', 2019, 'Memphis',       70, 3, 'LAR'),
  ('HIST_2019_AJ_BROWN',          'A.J. Brown',        'WR', 2019, 'Ole Miss',      51, 2, 'TEN'),
  ('HIST_2019_DK_METCALF',        'D.K. Metcalf',      'WR', 2019, 'Ole Miss',      64, 2, 'SEA'),
  ('HIST_2019_DEEBO_SAMUEL',      'Deebo Samuel',      'WR', 2019, 'South Carolina',36, 2, 'SF'),
  ('HIST_2019_TERRY_MCLAURIN',    'Terry McLaurin',    'WR', 2019, 'Ohio State',    76, 3, 'WAS'),
  ('HIST_2019_TJ_HOCKENSON',      'T.J. Hockenson',    'TE', 2019, 'Iowa',           8, 1, 'DET'),
  ('HIST_2019_NOAH_FANT',         'Noah Fant',         'TE', 2019, 'Iowa',          20, 1, 'DEN')
ON CONFLICT (player_id) DO NOTHING;

insert into historical_prospect_grades (player_id, name, position, draft_class_year, school, actual_pick, actual_round, actual_nfl_team)
values
  ('HIST_2020_JOE_BURROW',             'Joe Burrow',              'QB', 2020, 'LSU',           1, 1, 'CIN'),
  ('HIST_2020_TUA_TAGOVAILOA',         'Tua Tagovailoa',          'QB', 2020, 'Alabama',       5, 1, 'MIA'),
  ('HIST_2020_JUSTIN_HERBERT',         'Justin Herbert',          'QB', 2020, 'Oregon',        6, 1, 'LAC'),
  ('HIST_2020_JONATHAN_TAYLOR',        'Jonathan Taylor',         'RB', 2020, 'Wisconsin',    41, 2, 'IND'),
  ('HIST_2020_DANDRE_SWIFT',           'D''Andre Swift',          'RB', 2020, 'Georgia',      35, 2, 'DET'),
  ('HIST_2020_CLYDE_EDWARDS_HELAIRE',  'Clyde Edwards-Helaire',   'RB', 2020, 'LSU',          32, 1, 'KC'),
  ('HIST_2020_CAM_AKERS',              'Cam Akers',               'RB', 2020, 'Florida State',52, 2, 'LAR'),
  ('HIST_2020_AJ_DILLON',             'A.J. Dillon',              'RB', 2020, 'Boston College',62, 2, 'GB'),
  ('HIST_2020_CEEDEE_LAMB',            'CeeDee Lamb',             'WR', 2020, 'Oklahoma',     17, 1, 'DAL'),
  ('HIST_2020_JUSTIN_JEFFERSON',       'Justin Jefferson',        'WR', 2020, 'LSU',          22, 1, 'MIN'),
  ('HIST_2020_JERRY_JEUDY',            'Jerry Jeudy',             'WR', 2020, 'Alabama',      15, 1, 'DEN'),
  ('HIST_2020_TEE_HIGGINS',            'Tee Higgins',             'WR', 2020, 'Clemson',      33, 2, 'CIN'),
  ('HIST_2020_HENRY_RUGGS',            'Henry Ruggs III',         'WR', 2020, 'Alabama',      12, 1, 'LV'),
  ('HIST_2020_BRANDON_AIYUK',          'Brandon Aiyuk',           'WR', 2020, 'Arizona State',25, 1, 'SF')
ON CONFLICT (player_id) DO NOTHING;

insert into historical_prospect_grades (player_id, name, position, draft_class_year, school, actual_pick, actual_round, actual_nfl_team)
values
  ('HIST_2021_TREVOR_LAWRENCE',  'Trevor Lawrence',  'QB', 2021, 'Clemson',        1, 1, 'JAX'),
  ('HIST_2021_JUSTIN_FIELDS',    'Justin Fields',    'QB', 2021, 'Ohio State',    11, 1, 'CHI'),
  ('HIST_2021_ZACH_WILSON',      'Zach Wilson',      'QB', 2021, 'BYU',            2, 1, 'NYJ'),
  ('HIST_2021_TREY_LANCE',       'Trey Lance',       'QB', 2021, 'NDSU',           3, 1, 'SF'),
  ('HIST_2021_NAJEE_HARRIS',     'Najee Harris',     'RB', 2021, 'Alabama',       24, 1, 'PIT'),
  ('HIST_2021_TRAVIS_ETIENNE',   'Travis Etienne',   'RB', 2021, 'Clemson',       25, 1, 'JAX'),
  ('HIST_2021_JAVONTE_WILLIAMS', 'Javonte Williams', 'RB', 2021, 'North Carolina',35, 2, 'DEN'),
  ('HIST_2021_MICHAEL_CARTER',   'Michael Carter',   'RB', 2021, 'North Carolina',107,4, 'NYJ'),
  ('HIST_2021_JAMARR_CHASE',    'Ja''Marr Chase',    'WR', 2021, 'LSU',            5, 1, 'CIN'),
  ('HIST_2021_JAYLEN_WADDLE',    'Jaylen Waddle',    'WR', 2021, 'Alabama',        6, 1, 'MIA'),
  ('HIST_2021_DEVONTA_SMITH',    'DeVonta Smith',    'WR', 2021, 'Alabama',       10, 1, 'PHI'),
  ('HIST_2021_RASHOD_BATEMAN',   'Rashod Bateman',   'WR', 2021, 'Minnesota',     27, 1, 'BAL'),
  ('HIST_2021_KYLE_PITTS',       'Kyle Pitts',       'TE', 2021, 'Florida',        4, 1, 'ATL'),
  ('HIST_2021_PAT_FREIERMUTH',   'Pat Freiermuth',   'TE', 2021, 'Penn State',    55, 2, 'PIT'),
  ('HIST_2021_AMON_RA_ST_BROWN', 'Amon-Ra St. Brown','WR', 2021, 'USC',           112, 4, 'DET'),
  ('HIST_2021_ELIJAH_MOORE',     'Elijah Moore',     'WR', 2021, 'Ole Miss',       34, 2, 'NYJ'),
  ('HIST_2020_DARNELL_MOONEY',   'Darnell Mooney',   'WR', 2020, 'Tulane',        173, 5, 'CHI'),
  ('HIST_2020_GABRIEL_DAVIS',    'Gabriel Davis',    'WR', 2020, 'UCF',           128, 4, 'BUF')
ON CONFLICT (player_id) DO NOTHING;

insert into historical_prospect_grades (player_id, name, position, draft_class_year, school, actual_pick, actual_round, actual_nfl_team)
values
  ('HIST_2022_KENNY_PICKETT',      'Kenny Pickett',      'QB', 2022, 'Pittsburgh',     20, 1, 'PIT'),
  ('HIST_2022_DESMOND_RIDDER',     'Desmond Ridder',     'QB', 2022, 'Cincinnati',     74, 3, 'ATL'),
  ('HIST_2022_BREECE_HALL',        'Breece Hall',        'RB', 2022, 'Iowa State',     36, 2, 'NYJ'),
  ('HIST_2022_DAMEON_PIERCE',      'Dameon Pierce',      'RB', 2022, 'Florida',       107, 4, 'HOU'),
  ('HIST_2022_ISAIAH_SPILLER',     'Isaiah Spiller',     'RB', 2022, 'Texas A&M',     123, 4, 'LAC'),
  ('HIST_2022_RACHAAD_WHITE',      'Rachaad White',      'RB', 2022, 'Arizona State',  91, 3, 'TB'),
  ('HIST_2022_GARRETT_WILSON',     'Garrett Wilson',     'WR', 2022, 'Ohio State',     10, 1, 'NYJ'),
  ('HIST_2022_CHRIS_OLAVE',        'Chris Olave',        'WR', 2022, 'Ohio State',     11, 1, 'NO'),
  ('HIST_2022_DRAKE_LONDON',       'Drake London',       'WR', 2022, 'USC',             8, 1, 'ATL'),
  ('HIST_2022_TREYLON_BURKS',      'Treylon Burks',      'WR', 2022, 'Arkansas',       18, 1, 'TEN'),
  ('HIST_2022_GEORGE_PICKENS',     'George Pickens',     'WR', 2022, 'Georgia',        52, 2, 'PIT'),
  ('HIST_2022_CHRISTIAN_WATSON',   'Christian Watson',   'WR', 2022, 'NDSU',           34, 2, 'GB'),
  ('HIST_2022_JAHAN_DOTSON',       'Jahan Dotson',       'WR', 2022, 'Penn State',     16, 1, 'WAS'),
  ('HIST_2022_TREY_MCBRIDE',       'Trey McBride',       'TE', 2022, 'Colorado State', 35, 2, 'ARI'),
  ('HIST_2022_GREG_DULCICH',       'Greg Dulcich',       'TE', 2022, 'UCLA',           80, 3, 'DEN')
ON CONFLICT (player_id) DO NOTHING;

insert into historical_prospect_grades (player_id, name, position, draft_class_year, school, actual_pick, actual_round, actual_nfl_team)
values
  ('HIST_2023_BRYCE_YOUNG',           'Bryce Young',            'QB', 2023, 'Alabama',        1, 1, 'CAR'),
  ('HIST_2023_CJ_STROUD',             'C.J. Stroud',            'QB', 2023, 'Ohio State',      2, 1, 'HOU'),
  ('HIST_2023_ANTHONY_RICHARDSON',    'Anthony Richardson',     'QB', 2023, 'Florida',         4, 1, 'IND'),
  ('HIST_2023_WILL_LEVIS',            'Will Levis',             'QB', 2023, 'Kentucky',       33, 2, 'TEN'),
  ('HIST_2023_BIJAN_ROBINSON',        'Bijan Robinson',         'RB', 2023, 'Texas',           8, 1, 'ATL'),
  ('HIST_2023_ZACH_CHARBONNET',       'Zach Charbonnet',        'RB', 2023, 'UCLA',           52, 2, 'SEA'),
  ('HIST_2023_ROSCHON_JOHNSON',       'Roschon Johnson',        'RB', 2023, 'Texas',          115, 4, 'CHI'),
  ('HIST_2023_TANK_BIGSBY',           'Tank Bigsby',            'RB', 2023, 'Auburn',          88, 3, 'JAX'),
  ('HIST_2023_JAXON_SMITH_NJIGBA',    'Jaxon Smith-Njigba',     'WR', 2023, 'Ohio State',     20, 1, 'SEA'),
  ('HIST_2023_JORDAN_ADDISON',        'Jordan Addison',         'WR', 2023, 'USC',            23, 1, 'MIN'),
  ('HIST_2023_ZAY_FLOWERS',           'Zay Flowers',            'WR', 2023, 'Boston College', 22, 1, 'BAL'),
  ('HIST_2023_QUENTIN_JOHNSTON',      'Quentin Johnston',       'WR', 2023, 'TCU',            21, 1, 'LAC'),
  ('HIST_2023_RASHEE_RICE',           'Rashee Rice',            'WR', 2023, 'SMU',            55, 2, 'KC'),
  ('HIST_2023_JAYLIN_HYATT',          'Jaylin Hyatt',           'WR', 2023, 'Tennessee',      71, 3, 'NYG'),
  ('HIST_2023_SAM_LAPORTA',           'Sam LaPorta',            'TE', 2023, 'Iowa',           34, 2, 'DET'),
  ('HIST_2023_MICHAEL_MAYER',         'Michael Mayer',          'TE', 2023, 'Notre Dame',     35, 2, 'LV'),
  ('HIST_2023_DEVON_ACHANE',          'DeVon Achane',           'RB', 2023, 'Texas A&M',      84, 3, 'MIA'),
  ('HIST_2023_JOSH_DOWNS',            'Josh Downs',             'WR', 2023, 'North Carolina', 79, 3, 'IND'),
  ('HIST_2023_TYJAE_SPEARS',          'Tyjae Spears',           'RB', 2023, 'Tulane',         81, 3, 'TEN'),
  ('HIST_2023_MARVIN_MIMS',           'Marvin Mims Jr',         'WR', 2023, 'Oklahoma',       63, 2, 'DEN')
ON CONFLICT (player_id) DO NOTHING;

insert into historical_prospect_grades (player_id, name, position, draft_class_year, school, actual_pick, actual_round, actual_nfl_team)
values
  ('HIST_2024_CALEB_WILLIAMS',     'Caleb Williams',      'QB', 2024, 'USC',              1, 1, 'CHI'),
  ('HIST_2024_DRAKE_MAYE',         'Drake Maye',          'QB', 2024, 'North Carolina',   3, 1, 'NE'),
  ('HIST_2024_JAYDEN_DANIELS',     'Jayden Daniels',      'QB', 2024, 'LSU',              2, 1, 'WAS'),
  ('HIST_2024_JJ_MCCARTHY',        'J.J. McCarthy',       'QB', 2024, 'Michigan',        10, 1, 'MIN'),
  ('HIST_2024_BO_NIX',             'Bo Nix',              'QB', 2024, 'Oregon',           12, 1, 'DEN'),
  ('HIST_2024_MARVIN_HARRISON_JR', 'Marvin Harrison Jr',  'WR', 2024, 'Ohio State',       4, 1, 'ARI'),
  ('HIST_2024_MALIK_NABERS',       'Malik Nabers',        'WR', 2024, 'LSU',              6, 1, 'NYG'),
  ('HIST_2024_ROME_ODUNZE',        'Rome Odunze',         'WR', 2024, 'Washington',       9, 1, 'CHI'),
  ('HIST_2024_BRIAN_THOMAS_JR',    'Brian Thomas Jr',     'WR', 2024, 'LSU',             23, 1, 'JAX'),
  ('HIST_2024_LADD_MCCONKEY',      'Ladd McConkey',       'WR', 2024, 'Georgia',         34, 2, 'LAC'),
  ('HIST_2024_XAVIER_WORTHY',      'Xavier Worthy',       'WR', 2024, 'Texas',           28, 1, 'KC'),
  ('HIST_2024_KEON_COLEMAN',       'Keon Coleman',        'WR', 2024, 'Florida State',   33, 2, 'BUF'),
  ('HIST_2024_ADONAI_MITCHELL',    'Adonai Mitchell',     'WR', 2024, 'Texas',           52, 2, 'IND'),
  ('HIST_2024_RICKY_PEARSALL',     'Ricky Pearsall',      'WR', 2024, 'Florida',         31, 1, 'SF'),
  ('HIST_2024_JONATHON_BROOKS',    'Jonathon Brooks',     'RB', 2024, 'Texas',           46, 2, 'CAR'),
  ('HIST_2024_BUCKY_IRVING',       'Bucky Irving',        'RB', 2024, 'Oregon',         125, 4, 'TB'),
  ('HIST_2024_TREY_BENSON',        'Trey Benson',         'RB', 2024, 'Florida State',   93, 3, 'ARI'),
  ('HIST_2024_BLAKE_CORUM',        'Blake Corum',         'RB', 2024, 'Michigan',        86, 3, 'LAR'),
  ('HIST_2024_BROCK_BOWERS',       'Brock Bowers',        'TE', 2024, 'Georgia',         13, 1, 'LV'),
  ('HIST_2024_BEN_SINNOTT',        'Ben Sinnott',         'TE', 2024, 'Kansas State',    61, 2, 'WAS')
ON CONFLICT (player_id) DO NOTHING;

insert into historical_prospect_grades (player_id, name, position, draft_class_year, school, actual_pick, actual_round, actual_nfl_team)
values
  ('HIST_2025_CAM_WARD',           'Cam Ward',            'QB', 2025, 'Miami',           1, 1, 'TEN'),
  ('HIST_2025_SHEDEUR_SANDERS',    'Shedeur Sanders',     'QB', 2025, 'Colorado',        5, 1, 'CLE'),
  ('HIST_2025_DILLON_GABRIEL',     'Dillon Gabriel',      'QB', 2025, 'Oregon',         94, 3, 'LAR'),
  ('HIST_2025_JALEN_MILROE',       'Jalen Milroe',        'QB', 2025, 'Alabama',        76, 3, 'SEA'),
  ('HIST_2025_ASHTON_JEANTY',      'Ashton Jeanty',       'RB', 2025, 'Boise State',    9,  1, 'LV'),
  ('HIST_2025_OMARION_HAMPTON',    'Omarion Hampton',     'RB', 2025, 'North Carolina', 22, 1, 'LAC'),
  ('HIST_2025_QUINSHON_JUDKINS',   'Quinshon Judkins',    'RB', 2025, 'Ohio State',     37, 2, 'NE'),
  ('HIST_2025_TREVEYON_HENDERSON', 'TreVeyon Henderson',  'RB', 2025, 'Ohio State',     40, 2, 'NE'),
  ('HIST_2025_DYLAN_SAMPSON',      'Dylan Sampson',       'RB', 2025, 'Tennessee',     119, 4, 'PIT'),
  ('HIST_2025_TETAIROA_MCMILLAN',  'Tetairoa McMillan',   'WR', 2025, 'Arizona',         8, 1, 'CAR'),
  ('HIST_2025_TRAVIS_HUNTER',      'Travis Hunter',       'WR', 2025, 'Colorado',        2, 1, 'JAX'),
  ('HIST_2025_LUTHER_BURDEN_III',  'Luther Burden III',   'WR', 2025, 'Missouri',       47, 2, 'CHI'),
  ('HIST_2025_EMEKA_EGBUKA',       'Emeka Egbuka',        'WR', 2025, 'Ohio State',     33, 1, 'TB'),
  ('HIST_2025_TRE_HARRIS',         'Tre Harris',          'WR', 2025, 'Mississippi',    45, 2, 'LAC'),
  ('HIST_2025_MATTHEW_GOLDEN',     'Matthew Golden',      'WR', 2025, 'Texas',          23, 1, 'GB'),
  ('HIST_2025_COLSTON_LOVELAND',   'Colston Loveland',    'TE', 2025, 'Michigan',       10, 1, 'CHI'),
  ('HIST_2025_TYLER_WARREN',       'Tyler Warren',        'TE', 2025, 'Penn State',     16, 1, 'IND'),
  ('HIST_2025_HAROLD_FANNIN_JR',   'Harold Fannin Jr',    'TE', 2025, 'Bowling Green',  49, 2, 'CLE'),
  ('HIST_2025_MASON_TAYLOR',       'Mason Taylor',        'TE', 2025, 'LSU',            42, 2, 'NYJ')
ON CONFLICT (player_id) DO NOTHING;
