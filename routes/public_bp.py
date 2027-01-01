"""
Public / static-content routes (no league context required).

Routes: /privacy, /support, /faq, /contact, /about, /terms, /sw.js, /ads.txt
Also handles the league-context variants: /<platform>/<season>/<league_id>/...
"""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Optional

from flask import Blueprint, Response, send_file, request

from extensions import limiter

from routes.guides_content import (
    GUIDE_AUTHOR_NAME,
    GUIDE_AUTHOR_URL,
    GUIDE_CATEGORY_CHIPS,
    GUIDE_CATEGORY_ORDER,
    GUIDE_ORDER as _GUIDE_ORDER,
    GUIDES,
    guide_body_with_section_ids,
    guide_read_minutes,
    guide_tool_link,
)

public_bp = Blueprint("public", __name__)

# Public support inbox (also used as the VAPID contact identity elsewhere).
# Override with CONTACT_EMAIL in the environment if the mailbox changes.
_CONTACT_EMAIL = os.environ.get("CONTACT_EMAIL", "admin@brfantasy.com").strip()


def _seo_origin() -> str:
    """Canonical https origin for robots/sitemap URLs.

    Always the www origin: the site serves on www (apex 301s to www at
    Render). Prefers PRIMARY_DOMAIN so the sitemap advertises canonical URLs
    even when crawled via the onrender.com host; falls back to the request
    origin (https-correct behind the proxy via ProxyFix), www-normalized for
    bare domains.
    """
    pd = os.environ.get("PRIMARY_DOMAIN", "").strip().lower()
    if pd.startswith("www."):
        pd = pd[4:]
    if pd:
        return f"https://www.{pd}"
    try:
        host = (request.host or "").split(":")[0].lower()
    except Exception:
        host = ""
    if host and host.count(".") == 1 and not host.startswith("www."):
        host = "www." + host
    return f"https://{host}" if host else request.host_url.rstrip("/")


def _render(title: str, league_id: Optional[str], active: str, body: str,
            platform: Optional[str] = None, season: Optional[int] = None,
            description: str = "", canonical: Optional[str] = None,
            lite_signed_in: bool = False) -> str:
    # Late import avoids circular dependency at module load time.
    from app import render_page
    return render_page(title, league_id, active, body, platform, season,
                       description=description, canonical=canonical,
                       lite_js=True, lite_signed_in=lite_signed_in)


# ── Weekly-email unsubscribe (signed, no login) ───────────────────────────────

@public_bp.route("/email/unsubscribe", methods=["GET", "POST"])
def email_unsubscribe():
    """One-click unsubscribe. The token is an HMAC over the account id (and
    notification type for non-weekly mail), so no login is needed.

    GET renders a confirmation page (the link in the email body). POST is the
    RFC 8058 one-click path a mail client hits from the List-Unsubscribe header;
    it just performs the opt-out and returns a bare 200."""
    from flask import request as _req
    from utils.weekly_email import verify_unsub_token, unsubscribe
    token = _req.args.get("token", "") or (_req.form.get("token", "") if _req.method == "POST" else "")
    verified = verify_unsub_token(token)
    account_id = verified[0] if verified else None
    ntype = verified[1] if verified else "weekly_digest"

    if _req.method == "POST":
        if account_id is not None:
            unsubscribe(account_id, ntype)
        return ("", 200)

    if account_id is None:
        msg = ("<h2 style='margin:0 0 8px;'>Link expired or invalid</h2>"
               "<p style='color:var(--text-muted);font-size:15px;'>We couldn't verify "
               "this unsubscribe link. You can manage email preferences from your "
               "account settings.</p>")
    elif unsubscribe(account_id, ntype):
        if ntype == "onboarding":
            detail = (
                "You won't receive signup or PRO welcome emails. "
                "Weekly digest emails are unchanged -- use the link in a digest "
                "footer to opt out of those separately."
            )
        else:
            detail = (
                "You won't receive any more weekly digest emails. You can "
                "re-enable them anytime from your account settings."
            )
        msg = ("<h2 style='margin:0 0 8px;'>You're unsubscribed</h2>"
               f"<p style='color:var(--text-muted);font-size:15px;'>{detail}</p>")
    else:
        msg = ("<h2 style='margin:0 0 8px;'>Something went wrong</h2>"
               "<p style='color:var(--text-muted);font-size:15px;'>We couldn't update "
               "your preferences right now. Please try again later.</p>")
    body = (
        "<div class='card central' style='max-width:520px;margin:40px auto;'>"
        f"<div class='card-body' style='padding:28px 24px;text-align:center;'>{msg}</div></div>"
    )
    return _render("Email preferences", None, "", body)


@public_bp.route("/webhooks/brevo/email", methods=["POST"])
def brevo_email_webhook():
    """Brevo transactional events (delivered/opened/clicked/bounce/spam).

    Auth is a shared secret (query ``secret``, ``X-Brevo-Webhook-Secret``, or
    ``Authorization: Bearer``). Configure ``BREVO_WEBHOOK_SECRET`` and the same
    token on the Brevo webhook. The weekly send does not depend on this endpoint.
    """
    import hmac as _hmac
    from flask import jsonify, request as _req
    secret = (os.environ.get("BREVO_WEBHOOK_SECRET") or "").strip()
    if not secret:
        return jsonify({
            "ok": False,
            "error": "webhook_unconfigured",
            "detail": "Set BREVO_WEBHOOK_SECRET and configure the same token on the Brevo webhook.",
        }), 503
    provided = (
        (_req.args.get("secret") or "")
        or (_req.headers.get("X-Brevo-Webhook-Secret") or "")
    )
    auth = _req.headers.get("Authorization") or ""
    if auth.lower().startswith("bearer "):
        provided = provided or auth.split(None, 1)[-1].strip()
    if not provided or not _hmac.compare_digest(provided, secret):
        return jsonify({"ok": False, "error": "unauthorized"}), 401
    payload = _req.get_json(silent=True)
    events = payload if isinstance(payload, list) else [payload] if isinstance(payload, dict) else []
    from utils.email_events import apply_webhook_payload
    results = [apply_webhook_payload(ev) for ev in events if ev]
    return jsonify({"ok": True, "processed": len(results)})


# ── Service worker ────────────────────────────────────────────────────────────

@public_bp.route("/sw.js")
def service_worker():
    # Serve the boot-built worker (content-derived CACHE_NAME, see
    # utils/sw_cache.py); served_sw_path falls back to the template.
    from utils.sw_cache import served_sw_path

    resp = send_file(served_sw_path(), mimetype="application/javascript")
    # SW must revalidate promptly so deploys aren't stuck behind CDN/browser cache.
    resp.headers["Cache-Control"] = "no-cache"
    return resp


# ── Ads.txt ───────────────────────────────────────────────────────────────────

@public_bp.route("/ads.txt")
def ads_txt():
    """Authorized digital sellers file for AdSense.

    Served as a tiny in-memory Response (not send_file) with a long public
    Cache-Control so Cloudflare/CDN can keep serving it even when the origin
    is slow -- ads.txt timeouts are a common AdSense crawl failure.
    """
    ads_file = Path(__file__).resolve().parents[1] / "ads.txt"
    if ads_file.exists():
        body = ads_file.read_text(encoding="utf-8")
    else:
        body = "# ads.txt - Add your ad network credentials here\n"
    resp = Response(body, mimetype="text/plain; charset=utf-8")
    resp.headers["Cache-Control"] = "public, max-age=86400"
    return resp


# ── Robots.txt ────────────────────────────────────────────────────────────────

@public_bp.route("/robots.txt")
def robots_txt():
    base = _seo_origin()
    # Explicitly allow AdSense / AdsBot crawlers so Cloudflare-managed blocks
    # or over-broad Disallow rules never starve ad inventory evaluation.
    body = (
        "User-agent: Mediapartners-Google\n"
        "Allow: /\n"
        "\n"
        "User-agent: AdsBot-Google\n"
        "Allow: /\n"
        "\n"
        "User-agent: *\n"
        "Allow: /\n"
        "Disallow: /api/\n"
        "Disallow: /set-viewer\n"
        "Disallow: /logout\n"
        "\n"
        f"Sitemap: {base}/sitemap.xml\n"
    )
    resp = Response(body, mimetype="text/plain; charset=utf-8")
    resp.headers["Cache-Control"] = "public, max-age=3600"
    return resp


# ── Sitemap.xml ───────────────────────────────────────────────────────────────

@public_bp.route("/sitemap.xml")
def sitemap_xml():
    from app import get_nfl_state
    from datetime import datetime
    base = _seo_origin()
    nfl_state = get_nfl_state() or {}
    season = int(nfl_state.get("season") or datetime.now().year)

    # Static pages always indexed. The sitemap lists only substantive
    # content pages: the /players duplicate of the value chart, the
    # /trade-intel redirect, and the JS-shell pages whose
    # server-rendered body is a loading state (/nfl-teams, /breakouts,
    # /trade-database) are deliberately NOT listed -- they are
    # the bulk of what AdSense's "Low value content" finding pointed at.
    # Those pages stay live and reachable; they are just not submitted.
    # The per-player trade-value pages left that exclusion on
    # 2026-12-25 (owner's call): the pages carry substantive per-player
    # content (values in both formats, trend prose, FAQ, similar-player
    # links), the value chart and rankings boards link to them, and the
    # Tier 2 noindex came off the served page, so the indexable set is
    # submitted below like every other content page.
    # /prospects left this exclusion when its top 50 rows began
    # server-rendering: the served HTML now carries real names and
    # grades, so it is submitted like the other rankings boards.
    # /metrics is submitted on the same basis: its served HTML carries
    # the full metric catalog and glossary (every metric named and
    # described), not just a loading state.
    static_urls = [
        ("", "1.0", "daily"),
        ("/trade", "0.9", "daily"),
        ("/dynasty-trade-value-chart", "0.9", "weekly"),
        ("/top-movers", "0.8", "weekly"),
        ("/rankings/dynasty", "0.8", "weekly"),
        ("/rankings/dynasty-qb", "0.8", "weekly"),
        ("/rankings/dynasty-rb", "0.8", "weekly"),
        ("/rankings/dynasty-wr", "0.8", "weekly"),
        ("/rankings/dynasty-te", "0.8", "weekly"),
        ("/rankings/rest-of-season", "0.8", "weekly"),
        ("/rankings/rest-of-season-qb", "0.8", "weekly"),
        ("/rankings/rest-of-season-rb", "0.8", "weekly"),
        ("/rankings/rest-of-season-wr", "0.8", "weekly"),
        ("/rankings/rest-of-season-te", "0.8", "weekly"),
        ("/rankings/rest-of-season-def", "0.8", "weekly"),
        ("/rankings/rest-of-season-k", "0.8", "weekly"),
        ("/prospects", "0.8", "weekly"),
        ("/metrics", "0.8", "weekly"),
        ("/compare", "0.7", "weekly"),
        ("/pricing", "0.6", "monthly"),
        ("/privacy", "0.3", "monthly"),
        ("/faq", "0.4", "monthly"),
        ("/support", "0.4", "monthly"),
        ("/contact", "0.3", "monthly"),
        ("/about", "0.4", "monthly"),
        ("/terms", "0.3", "monthly"),
        ("/guides", "0.7", "monthly"),
        ("/glossary", "0.6", "monthly"),
    ]

    # Guide articles (original long-form content), each with its own
    # per-article updated date as lastmod.
    for _slug in _GUIDE_ORDER:
        _updated = (GUIDES.get(_slug) or {}).get("updated") or ""
        static_urls.append((f"/guides/{_slug}", "0.6", "monthly", _updated))

    # Player trade-value pages: exactly the population the player-page
    # route can serve. The slug index is built from the live value
    # table (real players with a positive value; no picks, kickers or
    # defenses, and slug collisions resolve to the higher-valued
    # player), so every URL listed here resolves to a real page.
    # Fail-soft: a slug-index failure skips this block rather than
    # taking the whole sitemap down.
    try:
        from app import get_player_slug_index
        for _slug in sorted(get_player_slug_index() or {}):
            static_urls.append((f"/player/{_slug}/trade-value", "0.5", "weekly"))
    except Exception:
        pass

    import xml.etree.ElementTree as ET
    urlset = ET.Element("urlset", xmlns="http://www.sitemaps.org/schemas/sitemap/0.9")
    for _entry in static_urls:
        path, priority, changefreq = _entry[0], _entry[1], _entry[2]
        lastmod = _entry[3] if len(_entry) > 3 else ""
        url_el = ET.SubElement(urlset, "url")
        ET.SubElement(url_el, "loc").text = base + path
        if lastmod:
            ET.SubElement(url_el, "lastmod").text = lastmod
        ET.SubElement(url_el, "priority").text = priority
        ET.SubElement(url_el, "changefreq").text = changefreq

    xml_bytes = ET.tostring(urlset, encoding="unicode", xml_declaration=False)
    body = '<?xml version="1.0" encoding="UTF-8"?>\n' + xml_bytes
    return body, 200, {
        "Content-Type": "application/xml; charset=utf-8",
        "Cache-Control": "public, max-age=3600",
    }


# ── Privacy ───────────────────────────────────────────────────────────────────

@public_bp.route("/privacy")
@public_bp.route("/<platform>/<int:season>/<league_id>/privacy")
def privacy_page(platform: Optional[str] = None, season: Optional[int] = None,
                 league_id: Optional[str] = None):
    body = """
        <div class="static-page">
          <div class="static-card-page">

            <h1 class="static-hero-title">Privacy Policy</h1>
            <p class="static-page-meta">Last updated: September 25, 2026</p>
            <div class="static-section">
              <div class="static-section-title">What We Collect</div>
              <p>
                We process the league IDs, usernames, team names, rosters, scores, and other
                league information you ask us to load from Sleeper, ESPN, Yahoo, MFL, or
                Fleaflicker. If you create
                an account, we also process your email address, account identifier, linked leagues,
                and subscription status. We do not receive your platform password or full payment
                card number; authentication and payment details are handled by the relevant login
                provider and payment processor.
              </p>
            </div>

            <div class="static-section">
              <div class="static-section-title">How We Use Information</div>
              <p>
                We use this information to provide and secure the service, remember your settings,
                operate subscriptions, answer support requests, measure site performance, and
                improve aggregate fantasy-football analytics. We do not sell your personal
                information.
              </p>
            </div>

            <div class="static-section">
              <div class="static-section-title">Data Storage</div>
              <p>
                League data is cached temporarily on the server to improve performance.
                You may request removal at any time via the Contact page.
              </p>
            </div>

            <div class="static-section">
              <div class="static-section-title">Trade Analytics</div>
              <p>
                When you enter your Sleeper username, your connected league IDs and Sleeper
                user ID may be used to improve trade value accuracy across the platform.
                This data is not sold or shared with third parties.
              </p>
            </div>

            <div class="static-section">
              <div class="static-section-title">Advertising</div>
              <p>
                This site displays advertisements through Google AdSense. Google and its partners
                may use cookies, web beacons, IP addresses, or similar technologies to deliver,
                limit, personalize, and measure ads. Google's use of advertising cookies may enable
                it and its partners to serve ads based on your visits to this site and other sites.
                Ad units are labeled &ldquo;Advertisement&rdquo; so they are distinguishable from
                editorial content and navigation.
              </p>
              <p style="margin-top:8px;">
                You can manage personalized advertising in
                <a href="https://myadcenter.google.com/" target="_blank" rel="noopener noreferrer">Google's My Ad Center</a>,
                opt out of personalized ads at
                <a href="https://adssettings.google.com/" target="_blank" rel="noopener noreferrer">adssettings.google.com</a>,
                and learn how Google uses data on partner sites in
                <a href="https://policies.google.com/technologies/partner-sites" target="_blank" rel="noopener noreferrer">Google's partner-sites policy</a>.
                In regions where consent is required, advertising is configured to rely on a
                Google-certified consent management platform. The consent message itself is
                configured and published in AdSense Privacy &amp; messaging; it is not supplied
                by this website's application code.
              </p>
            </div>

            <div class="static-section">
              <div class="static-section-title">Cookies</div>
              <p>
                Essential cookies maintain your login session, subscription access, preferences,
                and security. Where required, the consent message powered by Google Funding Choices
                and configured in Privacy &amp; messaging controls lets you accept,
                reject, or manage non-essential advertising cookies. Availability of that
                control depends on the message being published in the site's AdSense account.
                You can also clear cookies in your browser.
                Disabling essential cookies may prevent account features from working.
              </p>
            </div>

            <div class="static-section">
              <div class="static-section-title">Service Providers &amp; Retention</div>
              <p>
                We share information only as needed with providers that host the site, authenticate
                accounts, process payments, deliver notifications, monitor errors, and provide
                advertising or analytics. They process information under their own terms and privacy
                policies. We retain account and transaction records while needed to provide the
                service and meet legal obligations; cached league data and logs are retained only as
                long as reasonably needed for performance, security, and analytics.
              </p>
            </div>

            <div class="static-section">
              <div class="static-section-title">Children's Privacy</div>
              <p>
                BR Fantasy is intended for adults who manage fantasy football leagues. It is not
                directed at children, and we do not knowingly collect personal information from
                anyone under 18. If you believe a minor has provided information to us,
                contact us and we will delete it.
              </p>
            </div>

            <div class="static-section">
              <div class="static-section-title">Your Choices</div>
              <p>
                You may ask us to access, correct, or delete information associated with your
                account or league. You may unlink a league, cancel a subscription, change cookie
                choices, or opt out of personalized advertising. Requests can be made through the
                <a href="/contact">Contact page</a>; we may need to verify that you control the
                relevant account or league.
              </p>
            </div>

            <div class="static-section">
              <div class="static-section-title">Third-Party Links</div>
              <p>
                Our site may contain links to external websites. We are not responsible
                for the privacy practices or content of these third-party sites.
              </p>
            </div>

            <div class="highlight-box">
              Have questions or want your league data removed?
              Reach out using the Contact page.
            </div>

          </div>
        </div>
        """
    return _render(
        "BR Fantasy Privacy", league_id or None, "privacy", body, platform, season,
        description="How BR Fantasy collects, uses, and protects your account and league data.",
    )


# ── Support ───────────────────────────────────────────────────────────────────

@public_bp.route("/support")
@public_bp.route("/<platform>/<int:season>/<league_id>/support")
def support_page(platform: Optional[str] = None, season: Optional[int] = None,
                 league_id: Optional[str] = None):
    email = _CONTACT_EMAIL
    body = f"""
        <div class="static-page">
          <div class="static-card-page">
            <h1 class="static-hero-title">Support the Site</h1>

            <div class="static-section">
              <div class="static-section-title">Need Help?</div>
              <p>
                For account access, league linking, billing, or a number that
                looks wrong, start with the <a href="/faq">FAQ</a>. If it does
                not cover it, email us at
                <a href="mailto:{email}">{email}</a> or use the
                <a href="/contact">Contact</a> page. Including your league ID,
                the platform it is on, and the page you were on gets you a
                faster answer.
              </p>
            </div>

            <div class="static-section">
              <div class="static-section-title">1. Direct Support</div>
              <p>
                If you find the dashboard helpful for your league, you can support
                ongoing development and hosting costs.
              </p>
              <p style="margin-top:6px;">
                <a
                  class="link-pill"
                  href="https://buymeacoffee.com/brfantasy"
                  target="_blank"
                  rel="noopener noreferrer"
                >
                  Make a donation
                </a>
              </p>
            </div>

            <div class="static-section">
              <div class="static-section-title">2. Go Premium</div>
              <p>
                Premium unlocks AI-powered insights, breakout candidate rankings, advanced
                metrics, and a trade intelligence database. Every plan is personal:
                it covers your own account in the leagues you unlock, not your
                league mates.
              </p>
              <p style="margin-top:8px;">
                See the plans and subscribe on the <a href="/pricing">Pricing</a> page,
                or reach out on the <a href="/contact">Contact</a> page with any questions.
              </p>
            </div>

            <div class="static-section">
              <div class="static-section-title">3. Share With Your League</div>
              <p>
                Honestly one of the best ways to support this is just using it.
                Share the link with your league mates, show the dashboards on stream,
                or use the matchup previews in your weekly recaps.
              </p>
            </div>

            <div class="static-section">
              <div class="static-section-title">4. Follow & Subscribe</div>
              <div style="display:flex; gap:10px; flex-wrap:wrap;">
                <a class="link-pill" href="https://youtube.com/@hoodiekj" target="_blank" rel="noopener">
                  <img src="/static/images/youtube-brands-solid.png" style="width:16px;height:16px;" alt="">
                  YouTube
                </a>
                <a class="link-pill" href="https://twitch.tv/hoodiekj1" target="_blank" rel="noopener">
                  <img src="/static/images/twitch-brands-solid.png" style="width:16px;height:16px;" alt="">
                  Twitch
                </a>
                <a class="link-pill" href="https://x.com/brfantasyhq" target="_blank" rel="noopener">
                  <img src="/static/images/x-twitter-brands-solid.png" style="width:16px;height:16px;" alt="">
                  Twitter/X
                </a>
              </div>
            </div>

            <div class="highlight-box">
              Every bit of support helps keep the site online and evolving for future seasons.
              Thanks for using BR Fantasy.
            </div>
          </div>
        </div>
        """
    return _render(
        "BR Fantasy Support", league_id or None, "support", body, platform, season,
        description="Get help with BR Fantasy: account access, league linking, billing, and feature questions.",
    )


# ── FAQ ───────────────────────────────────────────────────────────────────────

# FAQ content lives in one data structure so the on-page accordion and the
# FAQPage structured data are always generated from the same source (no drift).
# Answers may contain inline links; the JSON-LD uses a plain-text version.
FAQ_SECTIONS = [
    ("General", [
        ("What is the BR Fantasy Dashboard?",
         "It's a custom fantasy football dashboard for Sleeper, ESPN, Yahoo, MFL, "
         "and Fleaflicker leagues. Connect your league and you get ScoreZone live "
         "scoring, Start/Sit rankings for your roster, waiver targets, trade values "
         "and Trade Intel, the Front Office Report, Weekly Wrapped recaps, dynasty "
         "prospect grades, and power rankings, all built from your league's data."),
        ("What do I need to use it?",
         "BR Fantasy works with Sleeper, ESPN, Yahoo, MFL, and Fleaflicker leagues. "
         "Connect yours from the home screen: depending on the platform, paste your "
         "league link or league ID, enter your username, or connect your account, "
         "and the dashboard will fetch public data for that league."),
        ("Does this change anything in my fantasy league?",
         "By default, no. The dashboard is read-only: it reads public data from "
         "your league's API and never modifies your league, rosters, or settings. "
         "The one exception is Autopilot, an opt-in PRO feature for ESPN leagues. "
         "Only if you turn Autopilot on "
         "for a league does anything change: it sets your lineup there in the "
         "mode you choose for that league (Off, Approve, or Auto), and you keep "
         "a kill switch and protected players. With Autopilot off, which is the "
         "default, nothing in your league is ever changed."),
    ]),
    ("Rankings &amp; Values", [
        ("How are dynasty trade values calculated?",
         "Values come from a hybrid model that blends consensus market data with recent "
         "production, age curves, and opportunity metrics, recalculated daily. For a full "
         'breakdown, read <a href="/guides/dynasty-trade-value">How Dynasty Trade Value '
         'Works</a>, or browse the live <a href="/rankings/dynasty">dynasty rankings</a>.'),
        ("Do values change for Superflex leagues?",
         "Yes, significantly. Quarterbacks are far more valuable in Superflex. The "
         'rankings and <a href="/trade">trade calculator</a> adjust to your format, and '
         '<a href="/guides/superflex-vs-1qb">this guide</a> explains why the same player can '
         "have two very different values."),
        ("How often are rankings updated?",
         "Player values and rankings are recalculated daily so they reflect the latest "
         'usage, injuries, and market movement. The <a href="/top-movers">top movers</a> '
         "page highlights the biggest risers and fallers."),
        ("What do the fantasy terms on the site mean?",
         'Every abbreviation and strategy term - ADP, Superflex, TE Premium, Zero-RB, '
         'and more - is defined in plain English in the <a href="/glossary">fantasy '
         "football glossary</a>."),
    ]),
    ("Data &amp; Privacy", [
        ("What data do you store?",
         "Some league data may be cached temporarily so pages load quickly "
         "(rosters, users, scores, projections, etc.). We do not store your "
         "password or payment information. See the Privacy Policy for more details."),
        ("Can I have my league data removed?",
         "Yes. Use the Contact page to send your league ID and which platform "
         "it is on, and request removal. We'll clear cached data for that league."),
    ]),
    ("Premium / Ads / Support", [
        ("Is there a premium or ad-free mode?",
         "Yes. PRO adds Autopilot (ESPN leagues), Trade Intel and AI trade "
         "analysis, the Front Office Report, the Breakout Engine, and "
         "playoff-impact simulations. Every plan is personal: PRO covers you in "
         "the leagues you unlock, not your league mates. Starter is $10 a year "
         "for PRO in 1 league. All-Pro is $30 a year for up to 5 leagues, and "
         "Hall of Fame is $50 a year for every league you play. Monthly billing "
         "is available on every plan. You can "
         '<a href="/pro-trial/start">try PRO free for 7 days</a>, no card '
         "required, one trial per account. See the Pricing page for the full "
         "plan comparison."),
        ("What is Autopilot?",
         "Autopilot is a PRO feature that sets your ESPN lineup for you using "
         "the site's start/sit scores, and it works waiver pickups for bye and "
         "injury coverage gaps. You control each league separately: Off, "
         "Approve (it builds the lineup and you confirm it before it is set), "
         "or Auto (it sets the lineup on schedule). It is available to all PRO "
         "members with an ESPN league."),
        ("How can I support the site?",
         "You can support the project through a premium subscription, donations, "
         "or by sharing the site with your league mates. "
         "Visit the Support page for options."),
    ]),
    ("Issues &amp; Feedback", [
        ("The numbers look wrong - what should I do?",
         "First, hit the refresh button on the nav to clear cached data for your "
         "league. If something still looks off, send a message via the Contact "
         "page with your league ID and a short description of the issue."),
        ("Can I request new features?",
         "Absolutely. This project is built for fantasy degenerates. "
         "Drop your ideas on the Contact page and they might make it onto the roadmap."),
    ]),
]


def _faq_plain(html_answer: str) -> str:
    """Strip inline tags/entities for the JSON-LD acceptedAnswer text."""
    import re
    txt = re.sub(r"<[^>]+>", "", html_answer)
    txt = (txt.replace("&mdash;", "-").replace("&amp;", "&")
              .replace("&lt;", "<").replace("&gt;", ">"))
    return re.sub(r"\s+", " ", txt).strip()


@public_bp.route("/faq")
@public_bp.route("/<platform>/<int:season>/<league_id>/faq")
def faq_page(platform: Optional[str] = None, season: Optional[int] = None,
             league_id: Optional[str] = None):
    import json

    sections_html = []
    first = True
    for section, items in FAQ_SECTIONS:
        rows = []
        for q, a in items:
            open_attr = " open" if first else ""
            first = False
            rows.append(
                f'<details class="faq-item"{open_attr}>'
                f'<summary>{q}</summary><p>{a}</p></details>'
            )
        sections_html.append(
            '<div class="static-section">'
            f'<div class="static-section-title">{section}</div>'
            + "".join(rows) + "</div>"
        )

    # FAQPage structured data, built from the same source as the accordion so it
    # can never drift from what's on the page. Escape '<' so an answer's link can
    # never break out of the <script> block.
    faq_ld = {
        "@context": "https://schema.org",
        "@type": "FAQPage",
        "mainEntity": [
            {
                "@type": "Question",
                "name": _faq_plain(q),
                "acceptedAnswer": {"@type": "Answer", "text": _faq_plain(a)},
            }
            for _section, items in FAQ_SECTIONS for q, a in items
        ],
    }
    jsonld = (
        '<script type="application/ld+json">'
        + json.dumps(faq_ld, separators=(",", ":")).replace("<", "\\u003c")
        + "</script>"
    )

    body = (
        '<div class="static-page"><div class="static-card-page">'
        '<h1 class="static-hero-title">FAQ</h1>'
        + "".join(sections_html)
        + jsonld
        + "</div></div>"
    )
    return _render(
        "BR Fantasy FAQ", league_id or None, "faq", body, platform, season,
        description="Answers to common questions about BR Fantasy Football: how "
                    "dynasty trade values are calculated, Superflex scoring, data "
                    "privacy, and more.",
    )


# ── Contact ───────────────────────────────────────────────────────────────────

@public_bp.route("/contact")
@public_bp.route("/<platform>/<int:season>/<league_id>/contact")
def contact_page(platform: Optional[str] = None, season: Optional[int] = None,
                 league_id: Optional[str] = None):
    email = _CONTACT_EMAIL
    body = f"""
        <div class="static-page">
          <div class="static-card-page">

            <h1 class="static-hero-title">Contact</h1>

            <div class="static-section">
              <div class="static-section-title">Reach us</div>
              <p>
                Found an error or have a suggestion? Send it to us on X at
                <a href="https://x.com/brfantasyhq" target="_blank" rel="noopener">@brfantasyhq</a>.
                That is where errors, corrections, and suggestions should go. Email is best for
                privacy requests and account issues: write to us at
                <a href="mailto:{email}">{email}</a>.
                Discord works for product questions too.
              </p>

              <div style="display:flex; flex-wrap:wrap; gap:10px; margin-top:12px;">
                <a class="contact-social-pill" href="mailto:{email}">
                  Email {email}
                </a>
                <a class="contact-social-pill" href="https://discord.gg/7aZrs7qfur" target="_blank" rel="noopener">
                  <img src="/static/images/discord-brands-solid.png" style="width:16px;height:16px;" alt="">
                  Join Discord
                </a>
                <a class="contact-social-pill" href="https://youtube.com/@hoodiekj" target="_blank" rel="noopener">
                  <img src="/static/images/youtube-brands-solid.png" style="width:16px;height:16px;" alt="">
                  YouTube
                </a>
                <a class="contact-social-pill" href="https://x.com/brfantasyhq" target="_blank" rel="noopener">
                  <img src="/static/images/x-twitter-brands-solid.png" style="width:16px;height:16px;" alt="">
                  X / Twitter @brfantasyhq
                </a>
              </div>
            </div>

            <div class="static-section">
              <div class="static-section-title">What to include</div>
              <ul style="margin-left:20px; font-size:15px;">
                <li>Your league ID (and the platform it is on)</li>
                <li>Which page you were on</li>
                <li>What wasn't working or looked incorrect</li>
                <li>Screenshots if possible</li>
              </ul>
            </div>

            <div class="highlight-box">
              Feedback helps shape future features - thanks for helping improve BR Fantasy.
            </div>

          </div>
        </div>
        """
    return _render(
        "BR Fantasy Contact", league_id or None, "contact", body, platform, season,
        description="Contact the BR Fantasy team with feedback, bug reports, or partnership questions.",
    )


# ── About ─────────────────────────────────────────────────────────────────────

@public_bp.route("/about")
@public_bp.route("/<platform>/<int:season>/<league_id>/about")
def about_page(platform: Optional[str] = None, season: Optional[int] = None,
               league_id: Optional[str] = None):
    body = """
        <div class="static-page">
          <div class="static-card-page">

            <h1 class="static-hero-title">About BR Fantasy</h1>

            <div class="static-section">
              <div class="static-section-title">What Is This?</div>
              <p>
                BR Fantasy is a custom fantasy football dashboard built on top of public
                league data from Sleeper, ESPN, Yahoo, MFL, and Fleaflicker. It transforms
                raw league stats into power rankings,
                weekly matchup previews, trade analysis, graphs, standings, and more, 
                all in one place.
              </p>
            </div>

            <div class="static-section">
              <div class="static-section-title">How It Started</div>
              <p>
                As commissioner of a new dynasty league with my friends, I wanted to make it more
                fun. So I started making spreadsheets with weekly stats, showing who scored
                the most, which teams were actually good, and who was trash.
              </p>
              <p style="margin-top:8px;">
                My league mates started interacting way more. We'd talk about someone getting
                carried by Puka because he scored 40, not just that they won. The trash talk got
                better. People wanted to see the data. It made the whole thing feel less like
                &ldquo;check your lineup&rdquo; and more like an actual community.
              </p>
              <p style="margin-top:8px;">
                I was making weekly recap videos, and by Week 8 I was 1&ndash;7, getting abused in
                the chat for being so bad. Every week I'd argue I was getting hosed. Then I ran it
                back 6&ndash;0 and made the playoffs. These videos and the website made the whole
                season better than anything I'd played before.
              </p>
              <p style="margin-top:8px;">
                I liked doing it so much that I just kept expanding it, more graphs, value
                tracking, recaps. Basically built out everything I was doing manually into an
                actual website.
              </p>
            </div>

            <div class="static-section">
              <div class="static-section-title">Why It's Public</div>
              <p>
                I figured other commissioners might want this too, so I made it accessible. If
                you're running a league and want to show people what's actually happening beyond
                just scores, try it, it's free. If you have feedback or ideas, let me know
                on the <a href="/contact">Contact</a> page.
              </p>
              <p style="margin-top:8px;">
                I'm
                <a href="https://youtube.com/@hoodiekj" target="_blank" rel="noopener">hoodiekj</a>,
                a fantasy football player and developer who wanted better tools than the major
                platforms provide. I write the
                <a href="/guides">strategy guides</a> and build and maintain BR Fantasy myself.
              </p>
            </div>

            <div class="static-section">
              <div class="static-section-title">Features</div>
              <ul style="margin-left:20px; font-size:15px; line-height:1.8;">
                <li>ScoreZone live scoring for every game that matters</li>
                <li>Start/Sit rankings and waiver targets for your roster</li>
                <li>Autopilot lineup and waiver management for ESPN leagues (PRO)</li>
                <li>Power rankings &amp; weekly performance scoring</li>
                <li>Matchup previews with projected scores</li>
                <li>Roster &amp; trade intelligence, with trade values and Trade Intel</li>
                <li>Weekly Wrapped recaps and dynasty prospect grades</li>
                <li>Dynasty breakout candidate rankings</li>
                <li>Full standings, graphs, and historical data</li>
                <li>Trade database powered by real league activity</li>
              </ul>
            </div>

            <div class="static-section">
              <div class="static-section-title">How Our Values Are Calculated</div>
              <p>
                Dynasty and redraft player values are produced by a hybrid model that blends
                consensus market data with recent on-field production, age and positional aging
                curves, and opportunity metrics like target share and snap counts. Values are
                recalculated daily and calibrated against the broader dynasty market, with
                guardrails that prevent any single noisy input from over- or under-rating a player.
                The result is a calibrated estimate of what a player is actually worth in
                league-to-league trades, not just who scores the most points.
              </p>
              <p style="margin-top:8px;">
                Want to understand the numbers? Our <a href="/guides">strategy guides</a> explain
                <a href="/guides/dynasty-trade-value">how dynasty trade value works</a>,
                <a href="/guides/superflex-vs-1qb">why Superflex changes everything</a>, and
                <a href="/guides/reading-advanced-metrics">how to read advanced metrics</a>.
              </p>
            </div>

            <div class="static-section">
              <div class="static-section-title">Supported Platforms</div>
              <p>
                BR Fantasy works with <strong>Sleeper</strong>, <strong>ESPN</strong>,
                <strong>Yahoo</strong>, <strong>MFL</strong>, and <strong>Fleaflicker</strong>
                leagues. It supports dynasty, keeper, and redraft
                formats, in both single-quarterback and Superflex configurations, values and
                tools adjust automatically to your league's settings.
              </p>
            </div>

            <div class="static-section">
              <div class="static-section-title">Free vs Premium</div>
              <p>
                The core dashboards, ScoreZone, Start/Sit, rankings, and the trade
                calculator are free. Premium unlocks Autopilot for ESPN leagues,
                AI-powered trade analysis and Trade Intel, the Front Office Report,
                the breakout candidate engine, playoff-impact simulations, and the
                gated Advanced Metrics set. See the
                <a href="/pricing">Pricing</a> page for details.
              </p>
            </div>

            <div class="static-section">
              <div class="static-section-title">Data Sources</div>
              <p>
                League data comes from the platform a manager connects, including Sleeper,
                ESPN, Yahoo, MFL, and Fleaflicker. Player pages and tools also use cached NFL
                statistics, projection feeds, and market-value datasets available to BR Fantasy.
                A displayed projection, market value, and completed-game statistic are different
                measures; labels identify the season and basis where those distinctions matter.
              </p>
            </div>

            <div class="static-section">
              <div class="static-section-title">Editorial Standards &amp; Corrections</div>
              <p>
                Guides, explanations, rankings, and model commentary are created for BR Fantasy,
                not copied or automatically republished from other sites. Analysis distinguishes
                measured league data from projections and opinion, and methodology is explained
                wherever a model-generated value is presented. Rankings and automated outputs may
                change when their underlying feeds and calculations are refreshed; no ranking or
                projection is a guarantee.
              </p>
              <p style="margin-top:8px;">
                If you spot an inaccurate statistic, broken source, or unclear recommendation,
                report the page and issue through <a href="/contact">Contact</a>. Material errors
                are corrected as soon as they can be verified.
              </p>
            </div>

            <div class="highlight-box">
              Questions, feedback, or feature ideas? Reach out on the
              <a href="/contact">Contact</a> page.
            </div>

          </div>
        </div>
        """
    return _render(
        "About BR Fantasy", league_id or None, "about", body, platform, season,
        description="About BR Fantasy: dynasty trade values, advanced metrics, and multi-platform league tools.",
    )


# ── Offensive-line rankings ─────────────────────────────────────────────────

def _oline_index_color(v):
    """Green (good) -> red (bad) for a 0-100 index."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "#6b7280"
    # 0 -> red (0deg), 100 -> green (130deg)
    hue = max(0, min(130, int(v * 1.3)))
    return f"hsl({hue}, 62%, 42%)"


@public_bp.route("/oline-rankings")
@public_bp.route("/oline-rankings/<int:season>")
def oline_rankings_page(season: Optional[int] = None):
    """Public offensive-line unit rankings, derived from open nflverse
    play-by-play (no licensed data). Reads the cron-built ratings (database
    first, cache/ file fallback) and renders a sortable-by-link table;
    degrades to an explanatory empty state before the first build."""
    import json as _json
    from datetime import datetime as _dt
    from app import _oline_rank_table as _table

    metric = (request.args.get("metric") or "composite").strip()
    if metric not in ("composite", "pass_block", "run_block"):
        metric = "composite"

    # Pick the season: explicit path arg, else the newest stored season
    # (database first, then the cache/ files), else now.
    if season is None:
        newest = None
        try:
            from dashboard_services.oline_store import (
                newest_oline_season as _db_newest_oline,
            )

            newest = _db_newest_oline()
        except Exception:
            newest = None
        if newest is None:
            try:
                for fn in os.listdir("cache"):
                    if fn.startswith("oline_ratings_s") and fn.endswith(".json"):
                        yr = int(fn[len("oline_ratings_s"):-len(".json")])
                        newest = yr if newest is None else max(newest, yr)
            except Exception:
                newest = None
        season = newest or _dt.now().year

    rows = _table(season, metric)
    generated = ""
    try:
        from dashboard_services.oline_store import (
            load_oline_ratings as _db_load_oline,
        )

        _row = _db_load_oline(season)
        if _row and _row.get("generated_at"):
            generated = _row["generated_at"][:10]
    except Exception:
        _row = None
    if not generated:
        try:
            path = os.path.join("cache", f"oline_ratings_s{season}.json")
            if os.path.exists(path):
                generated = (_json.load(open(path)).get("generated_at") or "")[:10]
        except Exception:
            generated = ""

    labels = {"composite": "Overall", "pass_block": "Pass Block", "run_block": "Run Block"}
    tabs = "".join(
        f'<a href="/oline-rankings/{season}?metric={m}" '
        f'class="static-section-title" style="display:inline-block;margin-right:14px;'
        f'padding:4px 10px;border-radius:8px;text-decoration:none;'
        f'{"background:#1f2937;color:#fff;" if m == metric else "color:#6b7280;"}">'
        f'{lbl}</a>'
        for m, lbl in labels.items()
    )

    if not rows:
        body = f"""
        <div class="static-page"><div class="static-card-page">
          <h1 class="static-hero-title">Offensive Line Rankings</h1>
          <p class="page-head-sub">Season {season}</p>
          <div class="static-section">
            <p>Rankings for {season} aren't built yet. They're generated from public
            play-by-play data by the daily update during the season. Check back after
            the next build.</p>
          </div>
        </div></div>"""
        return _render("Offensive Line Rankings", None, "", body,
                       description="NFL offensive line unit rankings from public play-by-play data.")

    def _cell(v, is_index=True, pct=False):
        if v is None:
            return '<td style="padding:6px 10px;color:#9ca3af;">--</td>'
        if is_index:
            return (f'<td style="padding:6px 10px;font-weight:600;'
                    f'color:{_oline_index_color(v)};">{v:.0f}</td>')
        suffix = "%" if pct else ""
        return f'<td style="padding:6px 10px;color:#374151;">{v}{suffix}</td>'

    trs = []
    for r in rows:
        trs.append(
            "<tr style='border-top:1px solid #e5e7eb;'>"
            f"<td style='padding:6px 10px;color:#9ca3af;'>{r['rank']}</td>"
            f"<td style='padding:6px 10px;font-weight:600;'>{r['team']}</td>"
            + _cell(r.get('composite')) + _cell(r.get('pass_block')) + _cell(r.get('run_block'))
            + _cell(r.get('pressure_rate'), is_index=False, pct=True)
            + _cell(r.get('sack_rate'), is_index=False, pct=True)
            + _cell(r.get('line_yards'), is_index=False)
            + "</tr>"
        )

    body = f"""
    <style>
      .pub-oline-table thead th:nth-child(2),.pub-oline-table tbody td:nth-child(2){{
        position:sticky;left:0;z-index:2;background:var(--card-soft);
        border-right:1px solid #e5e7eb;
      }}
      .pub-oline-table thead th:nth-child(2){{z-index:3;}}
    </style>
    <div class="static-page"><div class="static-card-page">
      <h1 class="static-hero-title">Offensive Line Rankings</h1>
      <p class="page-head-sub">Season {season}{" &middot; updated " + generated if generated else ""}</p>
      <div class="static-section">
        <div style="margin-bottom:10px;">{tabs}</div>
        <div style="overflow-x:auto;">
        <table class="pub-oline-table" style="border-collapse:collapse;width:100%;font-size:15px;">
          <thead><tr style="text-align:left;color:#6b7280;font-size:13px;text-transform:uppercase;">
            <th style="padding:6px 10px;">#</th><th style="padding:6px 10px;">Team</th>
            <th style="padding:6px 10px;">Overall</th><th style="padding:6px 10px;">Pass</th>
            <th style="padding:6px 10px;">Run</th><th style="padding:6px 10px;">Pressure%</th>
            <th style="padding:6px 10px;">Sack%</th><th style="padding:6px 10px;">Line Yds</th>
          </tr></thead>
          <tbody>{"".join(trs)}</tbody>
        </table>
        </div>
      </div>
      <div class="static-section">
        <p>Unit ratings on a 0&ndash;100 scale (100 = best), derived entirely from
        public nflverse play-by-play. No licensed grades. Pass block blends
        opponent-adjusted pressure and sack rate (residualised for the QB's time to
        throw); run block uses opponent-adjusted Adjusted Line Yards. These are
        directional <em>unit</em> tiers, not per-lineman grades.</p>
      </div>
    </div></div>"""
    return _render("Offensive Line Rankings", None, "", body,
                   description="NFL offensive line unit rankings (pass block, run block) "
                               "from public play-by-play data.")


# ── Terms ─────────────────────────────────────────────────────────────────────

@public_bp.route("/terms")
@public_bp.route("/<platform>/<int:season>/<league_id>/terms")
def terms_page(platform: Optional[str] = None, season: Optional[int] = None,
               league_id: Optional[str] = None):
    body = """
        <div class="static-page">
          <div class="static-card-page">

            <h1 class="static-hero-title">Terms of Service</h1>
            <p class="static-page-meta">Last updated: August 25, 2026</p>

            <div class="static-section">
              <div class="static-section-title">Acceptance of Terms</div>
              <p>
                By accessing or using BR Fantasy, you agree to be bound by these Terms
                of Service. If you do not agree to these terms, please do not use the site.
              </p>
            </div>

            <div class="static-section">
              <div class="static-section-title">Use of the Service</div>
              <p>
                BR Fantasy is provided for personal, non-commercial use. You agree not to
                misuse the service, attempt to gain unauthorized access to any part of the
                system, or use automated tools to scrape or overload the site.
              </p>
            </div>

            <div class="static-section">
              <div class="static-section-title">Data &amp; Privacy</div>
              <p>
                By using this site you acknowledge that league data entered (such as
                Sleeper league IDs and usernames) may be cached and used to improve
                platform-wide features like trade analytics. See the
                <a href="/privacy">Privacy Policy</a> for full details.
              </p>
            </div>

            <div class="static-section">
              <div class="static-section-title">Intellectual Property</div>
              <p>
                All original code, design, and content on BR Fantasy are the property of
                their respective creators. Sleeper&reg; is a registered trademark of
                Sleeper Inc. and is not affiliated with BR Fantasy. The NFL and its
                member clubs are not affiliated with, and do not endorse, BR Fantasy.
              </p>
            </div>

            <div class="static-section">
              <div class="static-section-title">Advertising</div>
              <p>
                Free pages may display third-party advertisements labeled
                &ldquo;Advertisement.&rdquo; Ads are provided by Google AdSense and its partners
                under their own terms. Premium subscriptions remove ads for covered accounts.
                Do not click ads except to visit an advertiser you are genuinely interested in;
                we never ask users to click ads or offer incentives for doing so.
              </p>
            </div>

            <div class="static-section">
              <div class="static-section-title">Subscriptions</div>
              <p>
                BR Fantasy PRO is billed monthly or annually, depending on the
                interval you choose at checkout: $1.49, $4.49, or $7.49 per month,
                or $10, $30, or $50 per year, depending on your plan. Your
                subscription renews automatically at the then-current price for
                the interval you chose until you cancel. You can cancel anytime
                through the subscription management link in your account.
                Canceling stops future renewals, and your PRO access continues
                until the end of the current term.
              </p>
              <p>
                Charges are non-refundable except as required by law. If you
                cancel during a term, you keep PRO access for the remainder of that
                term but are not refunded for it.
              </p>
            </div>

            <div class="static-section">
              <div class="static-section-title">Disclaimer of Warranties</div>
              <p>
                BR Fantasy is provided &ldquo;as is&rdquo; without warranties of any kind.
                Projections, rankings, and trade values are for informational purposes only
                and do not constitute financial or sports betting advice. We make no
                guarantees about the accuracy, reliability, or availability of the service.
              </p>
            </div>

            <div class="static-section">
              <div class="static-section-title">Limitation of Liability</div>
              <p>
                BR Fantasy and its operators shall not be liable for any indirect,
                incidental, or consequential damages arising from your use of the site.
                Your use of BR Fantasy is at your own risk.
              </p>
            </div>

            <div class="static-section">
              <div class="static-section-title">Changes to These Terms</div>
              <p>
                We reserve the right to update these Terms at any time. Continued use of
                the site after changes are posted constitutes acceptance of the new Terms.
              </p>
            </div>

            <div class="highlight-box">
              Questions about these terms? Reach out on the
              <a href="/contact">Contact</a> page.
            </div>

          </div>
        </div>
        """
    return _render(
        "BR Fantasy Terms", league_id or None, "terms", body, platform, season,
        description="Terms of use for the BR Fantasy football analytics dashboard and tools.",
    )


# ── Guides ──────────────────────────────────────────────────────────────────────
# Original, long-form strategy content lives in routes/guides_content.py so this
# module stays routing, not a 14-article anthology. Each guide is unique
# editorial copy that search engines and AdSense reviewers can crawl without a
# league login.

def _guides_base(platform, season, league_id):
    """Path prefix so guide links keep league context when present."""
    if league_id and platform and season:
        return f"/{platform}/{season}/{league_id}"
    return ""


# Targets a guide links to that exist ONLY unscoped (routes/seo_pages_bp.py
# registers no league variants of the trade value chart or the rankings
# pages). Prefixing one with the league base 404s for in-app readers, so
# guide links to them render bare in both contexts. Every other tool a
# guide links to (trade calculator, glossary, metrics, prospects) has a
# scoped variant and keeps the reader's league context.
_UNSCOPED_ONLY_GUIDE_TARGETS = ("/dynasty-trade-value-chart",)


def _guide_link(base: str, path: str) -> str:
    """Href for a guide's link to a tool/board page: league-prefix the
    path only when the target actually has a league-scoped route."""
    if not base:
        return path
    if path in _UNSCOPED_ONLY_GUIDE_TARGETS or path.startswith("/rankings/"):
        return path
    return f"{base}{path}"


def _guide_date_long(iso_date: str) -> str:
    """'2026-10-02' -> 'Oct 2, 2026' for guide date lines."""
    from datetime import datetime

    try:
        parsed = datetime.strptime((iso_date or "").strip(), "%Y-%m-%d")
    except (TypeError, ValueError):
        return iso_date or ""
    return f"{parsed.strftime('%b')} {parsed.day}, {parsed.year}"


def _guide_chip(category: str, full: bool = False) -> str:
    """Category chip: short label on index cards, full name on articles."""
    label, color = GUIDE_CATEGORY_CHIPS.get(category, (category, "#94a3b8"))
    text = category if full else label
    return (
        f'<span class="guide-chip" style="background:{color};">{text}</span>'
    )


# Scoped styles for the guides index + article header (category chips,
# grouped card grid, numbered chapter list). Kept with the routes that render
# them so the guides template carries no dashboard.css dependency.
_GUIDE_STYLE = """
<style>
.guide-grid{display:grid;grid-template-columns:1fr 1fr;gap:12px;}
@media(max-width:760px){.guide-grid{grid-template-columns:1fr;}}
.guide-card{display:block;text-decoration:none;border:1px solid var(--border);
  border-radius:12px;padding:16px 18px;background:var(--card);}
.guide-card:hover{border-color:var(--accent);}
.guide-card-top{display:flex;align-items:center;gap:8px;margin-bottom:8px;}
.guide-chip{font-size:10.5px;font-weight:800;letter-spacing:.05em;
  text-transform:uppercase;padding:3px 8px;border-radius:6px;color:#0b1220;}
.guide-date{margin-left:auto;font-size:12px;color:var(--text-subtle);
  font-weight:600;white-space:nowrap;}
.guide-card-title{font-size:16.5px;font-weight:800;color:var(--text);
  line-height:1.25;margin-bottom:5px;}
.guide-card-sum{margin:0;font-size:14px;color:var(--text-muted);line-height:1.5;}
.guide-card-meta{display:flex;gap:10px;flex-wrap:wrap;margin-top:10px;
  font-size:12.5px;color:var(--text-subtle);font-weight:600;}
.guide-cathead{display:flex;align-items:center;gap:10px;margin:26px 0 12px;}
.guide-cathead h3{font-size:15px;font-weight:800;letter-spacing:.03em;
  text-transform:uppercase;color:var(--text);margin:0;}
.guide-cathead i{flex:1;height:1px;background:var(--border);}
.guide-article-head{border-bottom:1px solid var(--border);
  padding-bottom:18px;margin-bottom:6px;}
.guide-dates{font-size:12.5px;color:var(--text-subtle);font-weight:600;}
/* Article head top row: the category chip is one unbreakable label
   (flex:none + nowrap, so it never wraps mid-word and grows taller
   than the dates), and the dates keep their right alignment beside it.
   On narrow phones the dates drop to a tidy line of their own under
   the chip instead of squeezing it. */
.guide-article-head .guide-card-top{flex-wrap:wrap;row-gap:6px;}
.guide-article-head .guide-chip{flex:none;white-space:nowrap;}
.guide-article-head .guide-dates{margin-left:auto;}
@media(max-width:560px){
  .guide-article-head .guide-dates{flex:1 1 100%;margin-left:0;}}
/* One shared table style for guide articles. Bodies opt in with
   class="guide-table" inside a .guide-table-scroll wrapper: cells get
   even padding and hairline dividers, headers sit on one baseline,
   numeric columns (.num) right-align in tabular figures, and the wide
   columns carry min widths (.col-main / .col-text) so on a phone the
   wrapper scrolls sideways instead of crushing the text column. */
.guide-table-scroll{overflow-x:auto;-webkit-overflow-scrolling:touch;
  margin:2px 0 14px;}
.guide-table{border-collapse:collapse;width:100%;font-size:14px;}
.guide-table th{font-size:12.5px;font-weight:700;text-align:left;
  vertical-align:bottom;color:var(--text-muted);white-space:nowrap;
  padding:8px 10px;border-bottom:1px solid var(--border);}
.guide-table td{padding:8px 10px;vertical-align:top;text-align:left;
  border-bottom:1px solid var(--border);}
.guide-table .num{text-align:right;white-space:nowrap;
  font-variant-numeric:tabular-nums;}
.guide-table .col-main{min-width:168px;}
.guide-table .col-text{min-width:230px;}
.guide-table .col-keep{white-space:nowrap;}
/* Panic Meter board: the article form of the graphic's board, one
   shared component (never per-row inline styles). Each player is a
   full-width row that fits a phone with no sideways scrolling: name
   and score on the first line, the graphic's ten-segment meter on
   the second, the evidence line under it, hairline between players.
   Tier colors are the graphic's own palette: the band word carries
   the full tier color, filled segments carry that color softened
   28% toward white (the graphic's fill treatment), unfilled
   segments are #e2e8f0, and score numerals stay navy #122d4b. */
.guide-board{margin:2px 0 14px;}
.guide-board .pm-row{padding:12px 2px 14px;
  border-bottom:1px solid var(--border);}
.guide-board .pm-row:first-child{padding-top:2px;}
.guide-board .pm-head{display:flex;align-items:flex-start;gap:12px;}
.guide-board .pm-id{flex:1;min-width:0;}
.guide-board .pm-name{font-size:15px;font-weight:700;color:var(--text);
  line-height:1.3;}
.guide-board .pm-pos{font-size:12.5px;font-weight:600;
  color:var(--text-subtle);white-space:nowrap;}
.guide-board .pm-score{flex:none;text-align:right;}
.guide-board .pm-num{font-size:24px;font-weight:800;line-height:1;
  color:#122d4b;font-variant-numeric:tabular-nums;}
.guide-board .pm-band{font-size:11px;font-weight:800;letter-spacing:.06em;
  text-transform:uppercase;margin-top:3px;white-space:nowrap;}
.guide-board .pm-meter{display:flex;gap:3px;margin:9px 0 8px;}
.guide-board .pm-seg{flex:1;height:8px;border-radius:2px;
  background:#e2e8f0;}
.guide-board .pm-line{font-size:14px;line-height:1.5;color:var(--text);
  margin:0;}
.guide-board .pm-relax .pm-band{color:#16a34a;}
.guide-board .pm-relax .pm-seg.on{background:#57bd7d;}
.guide-board .pm-monitor .pm-band{color:#65a30d;}
.guide-board .pm-monitor .pm-seg.on{background:#90bd51;}
.guide-board .pm-worry .pm-band{color:#d97706;}
.guide-board .pm-worry .pm-seg.on{background:#e49d4c;}
.guide-board .pm-panic .pm-band{color:#ea580c;}
.guide-board .pm-panic .pm-seg.on{background:#f08750;}
.guide-board .pm-fullpanic .pm-band{color:#dc2626;}
.guide-board .pm-fullpanic .pm-seg.on{background:#e66363;}
/* Dynasty Outlook player cards: the article form of the Outlook
   card. Photo on top, a navy name bar under it carrying the name in
   white and the player's full-line numbers (the same Pts/g and
   Expected/g the article's own table prints) in the graphic's light
   blue, then the headline section and the case inside the card. The
   full-lines table takes a navy header in the same language, and a
   poll strip in the graphic's dark navy closes the article: its
   "WHO YOU TAKING?" tagline is the series' own sky. */
.do-card{border:1px solid var(--border);border-radius:12px;
  overflow:hidden;margin:14px 0 18px;background:var(--card);}
.do-card .guide-photo{border-radius:0;margin:0;}
.do-namebar{display:flex;align-items:baseline;gap:6px 10px;
  flex-wrap:wrap;background:#122d4b;padding:10px 14px;}
.do-name{color:#fff;font-size:16px;font-weight:800;line-height:1.25;}
.do-nums{margin-left:auto;flex:none;color:#cde4fc;font-size:12.5px;
  font-weight:700;white-space:nowrap;font-variant-numeric:tabular-nums;}
.do-body{padding:2px 14px 6px;}
.do-body .static-section-title{margin-top:12px;}
.guide-table.do-table th{background:#122d4b;color:#fff;}
.do-poll{background:#0d2137;border-radius:12px;padding:14px 16px;
  margin:16px 0;}
.do-poll-q{color:#38bdf8;font-size:15px;font-weight:800;
  letter-spacing:.04em;text-transform:uppercase;}
.do-poll-names{color:#fff;font-size:15px;font-weight:700;margin-top:2px;}
.do-poll-note{color:#cde4fc;font-size:12.5px;line-height:1.45;
  margin-top:4px;}
/* Trade Windows verdict groups: the board's group header and verdict
   label, in the graphic's own verdict colors (BUY green #16a34a,
   SELL rose #e11d48, HOLD slate #64748b, from the series builder).
   A colored tick and caps group title on the left, the filled
   verdict label on the right, directly over each group section. */
.tw-group{display:flex;align-items:center;gap:10px;margin:20px 0 0;}
.tw-tick{flex:none;width:4px;height:20px;border-radius:2px;}
.tw-group-label{font-size:12px;font-weight:800;letter-spacing:.07em;
  text-transform:uppercase;color:var(--text);}
.tw-verdict{margin-left:auto;flex:none;font-size:11px;font-weight:800;
  letter-spacing:.06em;text-transform:uppercase;color:#fff;
  padding:3px 8px;border-radius:var(--radius-sm);}
.tw-buy .tw-tick{background:#16a34a;}
.tw-buy .tw-verdict{background:#16a34a;}
.tw-sell .tw-tick{background:#e11d48;}
.tw-sell .tw-verdict{background:#e11d48;}
.tw-hold .tw-tick{background:#64748b;}
.tw-hold .tw-verdict{background:#64748b;}
.tw-trap .tw-tick{background:#122d4b;}
.tw-trap .tw-verdict{background:#122d4b;}
/* Poll matchup blocks (Tate trade polls): each poll's two packages
   as a versus pairing, the way the thread presented them. Shared
   block, navy VS badge, no verdict and no results: the polls were
   the verdict and they belonged to the readers. */
.poll-vs{border:1px solid var(--border);border-radius:12px;
  background:var(--card);padding:12px 14px;margin:10px 0;}
.poll-vs-head{font-size:11px;font-weight:800;letter-spacing:.07em;
  text-transform:uppercase;color:var(--text-subtle);margin-bottom:8px;}
.poll-vs-sides{display:flex;align-items:center;gap:10px;}
.poll-side{flex:1;font-size:14.5px;font-weight:700;line-height:1.35;
  color:var(--text);}
.poll-side.right{text-align:right;}
.poll-vs-badge{flex:none;font-size:11px;font-weight:800;color:#fff;
  background:#122d4b;border-radius:var(--radius-sm);padding:3px 7px;}
/* Guide poll voting UI: injected hidden next to the static poll strip
   (Outlook) / versus blocks (Tate) and revealed by the poll script,
   which hides the static fallback. Same visual language as the
   blocks it replaces: dark navy + sky for the strip, the light card
   treatment for versus polls. Results show percentages only. */
.guide-article-page [hidden]{display:none!important;}
.guide-poll-ui{margin-top:12px;}
.gp-q{font-size:15px;font-weight:800;letter-spacing:.04em;
  text-transform:uppercase;}
.gp-strip .gp-q{color:#38bdf8;}
.gp-vs .gp-q{color:var(--text);font-size:13.5px;}
.gp-opts{display:flex;flex-wrap:wrap;gap:8px;margin-top:8px;}
.gp-opt{flex:1 1 auto;font:inherit;font-size:14px;font-weight:700;
  padding:9px 13px;border-radius:var(--radius-sm);cursor:pointer;
  text-align:center;}
.gp-strip .gp-opt{background:rgba(255,255,255,.08);color:#fff;
  border:1px solid rgba(205,228,252,.35);}
.gp-strip .gp-opt:hover{border-color:#38bdf8;}
.gp-vs .gp-opt{background:var(--card-soft);color:var(--text);
  border:1px solid var(--border);}
.gp-vs .gp-opt:hover{border-color:#122d4b;}
.gp-opt:disabled{opacity:.55;cursor:default;}
.gp-row{margin-top:9px;}
.gp-row-top{display:flex;justify-content:space-between;gap:10px;
  font-size:13.5px;font-weight:600;}
.gp-strip .gp-row-top{color:#fff;}
.gp-vs .gp-row-top{color:var(--text);}
.gp-row-pct{font-variant-numeric:tabular-nums;font-weight:800;}
.gp-bar{height:6px;border-radius:3px;margin-top:4px;overflow:hidden;}
.gp-strip .gp-bar{background:rgba(255,255,255,.16);}
.gp-vs .gp-bar{background:#e2e8f0;}
.gp-fill{height:100%;border-radius:3px;}
.gp-strip .gp-fill{background:#38bdf8;}
.gp-vs .gp-fill{background:#122d4b;}
.gp-pick .gp-row-label{font-weight:800;}
/* One photo template for every article photo, featured and
   per-player alike: bodies use class="guide-photo" and never inline
   photo styles, so radius, margins and width stay uniform across
   guides. Block display kills the inline-image baseline gap so photo
   spacing matches the section rhythm. */
.guide-article-page .guide-photo{display:block;width:100%;height:auto;
  border-radius:12px;margin:6px 0 14px;}
.guide-toc{margin-top:16px;border-top:1px solid var(--border);}
.guide-toc-label{font-size:11px;font-weight:800;letter-spacing:.08em;
  text-transform:uppercase;color:var(--text-subtle);padding:10px 2px 2px;}
.guide-toc-row{display:flex;align-items:center;gap:10px;padding:9px 8px;
  text-decoration:none;border-bottom:1px solid var(--border);
  border-radius:var(--radius-sm);}
.guide-toc-row:hover{background:var(--card-soft);}
.guide-toc-num{font-size:12px;font-weight:700;color:var(--text-subtle);
  font-variant-numeric:tabular-nums;min-width:20px;}
.guide-toc-title{flex:1;font-size:14px;font-weight:600;color:var(--text);}
.guide-toc-arrow{font-size:13px;font-weight:700;color:var(--spinner);}
/* Prev/next footer: one hairline frame only (no card border/background
   on top of it). Each link is its own flex row segment: the arrow is a
   fixed flex item so it can never wrap onto a line of its own, and the
   next link keeps margin-left:auto in the stylesheet (not inline), so
   when it wraps under the previous link on a phone it stays
   right-aligned instead of falling back to the left edge. */
.guide-prevnext{display:flex;flex-wrap:wrap;gap:10px 20px;
  border-top:1px solid var(--border);padding-top:14px;margin-top:24px;}
.guide-pn-link{display:flex;align-items:flex-start;gap:6px;
  text-decoration:none;min-width:0;max-width:100%;}
.guide-pn-prev{flex:1 1 auto;}
.guide-pn-next{flex:0 1 auto;margin-left:auto;text-align:right;}
.guide-pn-arrow{flex:none;font-weight:700;}
.guide-pn-title{flex:0 1 auto;min-width:0;font-weight:600;}
/* Chapter jumps smooth-scroll only on guide article pages: the rule keys
   off the article wrapper, so the rest of the app keeps instant jumps.
   The reduced-motion block in dashboard.css still wins via !important. */
html:has(.guide-article-page){scroll-behavior:smooth;}
.guide-article-page .static-section-title{scroll-margin-top:72px;}
@media(min-width:1025px){
  .guide-article-page .static-section-title{scroll-margin-top:81px;}}
.guide-article-page .static-section-title:target{
  animation:guide-sec-flash 1.2s ease-out;}
@keyframes guide-sec-flash{
  0%{background-color:rgba(56,189,248,.16);}
  100%{background-color:transparent;}}
.guide-catnav{position:sticky;top:8px;z-index:6;display:flex;gap:6px;
  flex-wrap:wrap;padding:8px 0;background:var(--bg);}
.guide-catnav a{font-size:12.5px;font-weight:700;color:var(--accent);
  text-decoration:none;border:1px solid var(--border);border-radius:var(--radius-pill);
  padding:5px 11px;background:var(--card-soft);}
/* End-of-article CTA: one shared block on every guide article. The
   guide's paired tool/board (GUIDE_TOOL_LINKS in guides_content) plus
   the standing trial line, in the card grammar the index cards use. */
.guide-cta{border:1px solid var(--border);border-radius:12px;
  background:var(--card);padding:16px 18px;margin-top:24px;}
.guide-cta-title{font-size:15px;font-weight:800;color:var(--text);
  margin:0 0 4px;}
.guide-cta-line{font-size:14px;color:var(--text-muted);line-height:1.55;
  margin:0;}
.guide-cta-line + .guide-cta-line{margin-top:6px;}
.guide-cta-line a{font-weight:700;}
.guide-cat-anchor{display:block;height:0;scroll-margin-top:72px;}
</style>
"""


# ── Guide page caching + photo attributes ────────────────────────────────────
# Guide HTML is static between deploys, but it used to ride the generic
# guest-page cache policy (120s, no ETag): every repeat visit re-downloaded
# the full ~140 KB document and re-parsed it, and the service worker's
# navigation race could then paint a cached shell and reload the page under
# the reader. The anonymous guide responses get a content-hash ETag with
# conditional-request support and deploy-scale lifetimes instead. The gate
# is the header render_page already set: only a response it deemed publicly
# cacheable (fully anonymous, no league chrome, no soft-nav payload) is
# upgraded to the public lifetimes.
#
# The personalised variants (signed-in and/or league-scoped) used to keep
# render_page's no-store, so every in-app visit re-downloaded the full
# document. They now get the same content-hash ETag under a private,
# no-cache policy instead: the browser may store the page in its own
# cache but must revalidate, and because the ETag hashes the exact bytes
# served, a revalidation answers 304 only when the document (chrome and
# all) is byte-identical. Shared caches never store a private response.

def _cacheable_guide_response(resp):
    try:
        cc = resp.headers.get("Cache-Control", "")
    except AttributeError:
        return resp
    if cc.startswith("public"):
        resp.set_etag(hashlib.sha256(resp.get_data()).hexdigest())
        resp.headers["Cache-Control"] = (
            "public, max-age=3600, stale-while-revalidate=86400"
        )
        resp.headers["CDN-Cache-Control"] = (
            "public, max-age=86400, stale-while-revalidate=604800"
        )
        return resp.make_conditional(request)
    if getattr(resp, "status_code", None) == 200:
        try:
            data = resp.get_data()
        except Exception:
            return resp
        if data:
            resp.set_etag(hashlib.sha256(data).hexdigest())
            resp.headers["Cache-Control"] = "private, no-cache"
            resp.headers.pop("Pragma", None)
            return resp.make_conditional(request)
    return resp


_GUIDE_PHOTO_RE = re.compile(
    r'<img class="guide-photo" src="(/static/images/guides/[^"]+)"'
)
_GUIDE_PHOTO_DIMS: dict = {}


def _guide_photo_dims(src: str):
    """(width, height) of a guide photo on disk, read once and cached.

    Returns None when the file is missing/unreadable so the caller just
    skips the dimension attributes instead of failing the page.
    """
    if src in _GUIDE_PHOTO_DIMS:
        return _GUIDE_PHOTO_DIMS[src]
    dims = None
    try:
        from PIL import Image

        path = Path(__file__).resolve().parents[1] / src.lstrip("/")
        with Image.open(path) as im:
            dims = im.size
    except Exception:
        dims = None
    _GUIDE_PHOTO_DIMS[src] = dims
    return dims


def _guide_photo_attrs(body_html: str) -> str:
    """Give article photos their loading behaviour at render time.

    The featured (first) photo is the LCP candidate: eager + high fetch
    priority. Every later photo is below the fold: lazy + async decode so
    it stops competing with the article text on load. All of them carry
    their real width/height so the browser reserves the box and the page
    does not shift as each photo lands.
    """
    seen = 0

    def _sub(m: "re.Match") -> str:
        nonlocal seen
        seen += 1
        src = m.group(1)
        attrs = ""
        dims = _guide_photo_dims(src)
        if dims:
            attrs += f' width="{dims[0]}" height="{dims[1]}"'
        if seen == 1:
            attrs += ' fetchpriority="high"'
        else:
            attrs += ' loading="lazy" decoding="async"'
        return f'<img class="guide-photo" src="{src}"{attrs}'

    return _GUIDE_PHOTO_RE.sub(_sub, body_html)


@public_bp.route("/guides")
@public_bp.route("/<platform>/<int:season>/<league_id>/guides")
def guides_index(platform: Optional[str] = None, season: Optional[int] = None,
                 league_id: Optional[str] = None):
    base = _guides_base(platform, season, league_id)

    def _card(slug: str) -> str:
        g = GUIDES[slug]
        category = g.get("category") or "Guides"
        published = _guide_date_long(g.get("published") or "")
        updated = _guide_date_long(g.get("updated") or "")
        minutes = guide_read_minutes(g.get("body") or "")
        return f"""
            <a class="guide-card" href="{base}/guides/{slug}">
              <div class="guide-card-top">{_guide_chip(category)}
                <span class="guide-date">Updated {updated}</span></div>
              <div class="guide-card-title">{g['title']}</div>
              <p class="guide-card-sum">{g['summary']}</p>
              <div class="guide-card-meta"><span>{minutes} min read</span>
                <span>Published {published}</span></div>
            </a>
        """

    def _cat_anchor(category: str) -> str:
        return "guide-cat-" + category.lower().replace(" ", "-")

    # Latest strip: the 3 newest articles by published date; ties keep
    # GUIDE_ORDER order so the strip is deterministic. Weekly editions
    # (a week number in the slug) expire out of the strip once their
    # week has passed, so a last-week edition never leads in the new
    # week; an expired weekly still renders in its category section
    # below. The lead is simply the newest non-expired article.
    _cur_season, _cur_week = _nfl_season_week()

    def _latest_eligible(slug: str) -> bool:
        edition = _guide_weekly_edition(slug)
        if edition is None:
            return True
        return not _weekly_edition_expired(
            edition[0], edition[1], _cur_season, _cur_week)

    latest_slugs = [
        slug for _i, slug in sorted(
            ((i, s) for i, s in enumerate(_GUIDE_ORDER) if _latest_eligible(s)),
            key=lambda p: ((GUIDES[p[1]].get("published") or ""), -p[0]),
            reverse=True,
        )[:3]
    ]
    # The current Panic Meter board joins the Latest strip once the
    # engine has frozen one (snapshot check only: the index never
    # generates a board). The card points at the newest FROZEN board,
    # which is not always the metrics store's latest week: the store
    # rolls to the next week as soon as its games start, while the
    # current board is still the previous week's edition. The old
    # gate asked only about the store's week, so the Week 16 board
    # vanished from this index the moment the store reached Week 17,
    # even though its article stayed live at its own URL.
    #
    # The board leads only while its week is the live NFL week: the
    # store rolling ahead in data does not expire it (Sleeper's week
    # is still the board's week then), but once the NFL week itself
    # rolls past the board's week, the edition is last week's and
    # leaves the strip; the article stays live at its own URL and
    # the newest non-expired guide leads instead.
    panic_card = ""
    try:
        from dashboard_services import claims_history as _ch
        from dashboard_services import panic_meter as _panic
        _pseason = _panic_season()
        _pwk = _panic.current_board_week(_pseason) if _pseason else None
        _frozen_wk = (_ch.latest_panic_board_week(_pseason, _pwk)
                      if _pseason else None)
        if _frozen_wk and not _weekly_edition_expired(
                _pseason, _frozen_wk, _cur_season, _cur_week):
            _pg = _panic.guide_for_week(_pseason, _frozen_wk)
            if _pg:
                panic_card = f"""
            <a class="guide-card" href="{base}/guides/panic-meter-week-{_frozen_wk}">
              <div class="guide-card-top">{_guide_chip(_pg.get("category") or "Guides")}
                <span class="guide-date">Updated {_guide_date_long(_pg.get("updated") or "")}</span></div>
              <div class="guide-card-title">{_pg['title']}</div>
              <p class="guide-card-sum">{_pg['summary']}</p>
              <div class="guide-card-meta"><span>{guide_read_minutes(_pg.get("body") or "")} min read</span>
                <span>Published {_guide_date_long(_pg.get("published") or "")}</span></div>
            </a>
        """
    except Exception:
        panic_card = ""
    latest_html = f"""
            <div class="guide-cathead"><h3>Latest</h3><i></i></div>
            <div class="guide-grid">{panic_card}{''.join(_card(slug) for slug in latest_slugs)}</div>
        """

    # Every guide appears exactly once on the index: the Latest strip
    # already carries its 3 cards, so category sections exclude them.
    latest_set = set(latest_slugs)

    def _category_members(category: str):
        return [
            slug for slug in _GUIDE_ORDER
            if (GUIDES[slug].get("category") or "Guides") == category
            and slug not in latest_set
        ]

    # Sticky category chip nav: one chip per rendered category, each
    # jumping to that category section's anchor. A category whose guides
    # are all in the Latest strip renders no section (and no chip): its
    # guides are still on the page, once, in Latest.
    rendered_categories = [
        category for category in GUIDE_CATEGORY_ORDER
        if _category_members(category)
    ]
    catnav_html = (
        '<nav class="guide-catnav">'
        + "".join(
            f'<a href="#{_cat_anchor(category)}">{category}</a>'
            for category in rendered_categories
        )
        + "</nav>"
    )

    # One section per rendered category, in GUIDE_CATEGORY_ORDER; guides
    # keep their GUIDE_ORDER order inside a group, and any category
    # outside the known order falls back to the plain "Guides" grouping.
    groups = []
    for category in rendered_categories:
        members = _category_members(category)
        cards = "".join(_card(slug) for slug in members)
        groups.append(f"""
            <span class="guide-cat-anchor" id="{_cat_anchor(category)}"></span>
            <div class="guide-cathead"><h3>{category}</h3><i></i></div>
            <div class="guide-grid">{cards}</div>
        """)
    body = f"""
        {_GUIDE_STYLE}
        <div class="static-page">
          <div class="static-card-page">
            <h1 class="static-hero-title">Dynasty &amp; Fantasy Football Guides</h1>
            <div class="static-section">
              <p>
                Original strategy writing from BR Fantasy: how dynasty trade values are built,
                why Superflex prices quarterbacks so differently from 1QB, how to read
                target share and snap counts, and how to rebuild, contend, and draft without
                copying a generic cheat sheet. These are full articles, not tool captions.
              </p>
              <p style="margin-top:8px;">
                Pair them with live <a href="{_guide_link(base, '/rankings/dynasty')}">dynasty rankings</a>, the
                <a href="{_guide_link(base, '/dynasty-trade-value-chart')}">trade value chart</a>, and the
                <a href="{_guide_link(base, '/trade')}">trade calculator</a>. Keep the
                <a href="{_guide_link(base, '/glossary')}">glossary</a> handy for any unfamiliar terms. No
                account is required to read the guides or use the public rankings.
              </p>
            </div>
            {catnav_html}
            {latest_html}
            {''.join(groups)}
          </div>
        </div>
    """
    return _cacheable_guide_response(_render(
        "Dynasty Fantasy Football Guides", league_id or None, "guides", body, platform, season,
        description="Free original dynasty fantasy football guides covering trade value, "
                    "Superflex, advanced metrics, rebuilds, startups, and the waiver wire.",
        lite_signed_in=True,
    ))


# ── Guide poll voting ────────────────────────────────────────────────────────
# The script below drives the hidden .guide-poll-ui containers that
# routes.guide_polls.inject_poll_ui places next to the static poll
# blocks. It is emitted only on guide pages that carry polls. Vanilla
# JS, no dependencies: reveal the UI, hide the static fallback, fetch
# results, vote on tap, then render percentages only.

_GUIDE_POLL_SCRIPT = """
<script>
(function () {
  var boxes = document.querySelectorAll('[data-guide-poll]');
  if (!boxes.length) return;
  boxes.forEach(function (box) {
    var id = box.getAttribute('data-guide-poll');
    var opts = box.querySelector('.gp-opts');
    var res = box.querySelector('.gp-results');
    var host = box.closest('.do-poll,.poll-vs');
    box.hidden = false;
    if (host) {
      var sels = host.classList.contains('do-poll')
        ? '.do-poll-q,.do-poll-names' : '.poll-vs-sides';
      host.querySelectorAll(sels).forEach(function (el) { el.hidden = true; });
    }
    function render(data) {
      if (!data || !data.voted) return false;
      opts.hidden = true;
      res.hidden = false;
      res.innerHTML = '';
      (data.options || []).forEach(function (o) {
        var pct = (data.percentages && data.percentages[o.key]) || 0;
        var row = document.createElement('div');
        row.className = 'gp-row' + (data.your_pick === o.key ? ' gp-pick' : '');
        var top = document.createElement('div');
        top.className = 'gp-row-top';
        var lab = document.createElement('span');
        lab.className = 'gp-row-label';
        lab.textContent = o.label + (data.your_pick === o.key ? ' \\u00b7 Your pick' : '');
        var pc = document.createElement('span');
        pc.className = 'gp-row-pct';
        pc.textContent = pct + '%';
        top.appendChild(lab);
        top.appendChild(pc);
        var bar = document.createElement('div');
        bar.className = 'gp-bar';
        var fill = document.createElement('div');
        fill.className = 'gp-fill';
        fill.style.width = pct + '%';
        bar.appendChild(fill);
        row.appendChild(top);
        row.appendChild(bar);
        res.appendChild(row);
      });
      return true;
    }
    function setBusy(busy) {
      opts.querySelectorAll('button').forEach(function (b) { b.disabled = busy; });
    }
    fetch('/api/guide-polls/' + encodeURIComponent(id) + '/results',
      { credentials: 'same-origin' })
      .then(function (r) { return r.json(); })
      .then(render)
      .catch(function () {});
    opts.querySelectorAll('button[data-option]').forEach(function (btn) {
      btn.addEventListener('click', function () {
        setBusy(true);
        fetch('/api/guide-polls/' + encodeURIComponent(id) + '/vote', {
          method: 'POST',
          credentials: 'same-origin',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ option: btn.getAttribute('data-option') })
        })
          .then(function (r) { return r.json(); })
          .then(function (d) { if (!render(d)) setBusy(false); })
          .catch(function () { setBusy(false); });
      });
    });
  });
})();
</script>
"""


@public_bp.route("/api/guide-polls/<poll_id>/results", methods=["GET"])
@limiter.limit("60 per minute")
def guide_poll_results(poll_id: str):
    """Current results for one guide poll: percentages only, plus the
    caller's own pick when their browser has voted. No counts."""
    from flask import jsonify
    from routes.guide_polls import (
        VOTER_COOKIE, get_poll, results_payload,
    )
    poll = get_poll(poll_id)
    if poll is None:
        return jsonify({"ok": False, "error": "unknown_poll"}), 404
    payload = results_payload(poll, request.cookies.get(VOTER_COOKIE))
    return jsonify({"ok": True, **payload})


@public_bp.route("/api/guide-polls/<poll_id>/vote", methods=["POST"])
@limiter.limit("30 per minute")
def guide_poll_vote(poll_id: str):
    """Cast one vote. The poll registry is the only source of valid
    polls/options; a first vote sets the voter cookie, and the storage
    layer dedupes on (poll, token), so a repeat vote just returns the
    current results. The cookie dedupe is the core abuse control, with
    the rate limit above as a backstop."""
    from flask import jsonify
    from routes.guide_polls import (
        VOTER_COOKIE, VOTER_COOKIE_MAX_AGE, get_poll, new_voter_token,
        option_keys, cast_vote, results_payload,
    )
    poll = get_poll(poll_id)
    if poll is None:
        return jsonify({"ok": False, "error": "unknown_poll"}), 404
    body = request.get_json(silent=True) or {}
    option = body.get("option") or request.form.get("option") or ""
    if option not in option_keys(poll):
        return jsonify({"ok": False, "error": "unknown_option"}), 400
    token = request.cookies.get(VOTER_COOKIE)
    fresh_token = not token
    if fresh_token:
        token = new_voter_token()
    try:
        cast_vote(poll_id, option, token)
    except RuntimeError:
        return jsonify({"ok": False, "error": "storage_unavailable"}), 503
    resp = jsonify({"ok": True, **results_payload(poll, token)})
    if fresh_token:
        resp.set_cookie(
            VOTER_COOKIE, token, max_age=VOTER_COOKIE_MAX_AGE,
            httponly=True, samesite="Lax", path="/",
            secure=request.is_secure,
        )
    return resp


def _panic_season() -> Optional[int]:
    """The season the Panic Meter engine boards for: the live NFL
    state's season, when Sleeper answers."""
    try:
        from app import get_nfl_state
        state = get_nfl_state() or {}
        season = state.get("season")
        return int(season) if season else None
    except Exception:
        return None


def _nfl_season_week() -> tuple[Optional[int], Optional[int]]:
    """(season, week) from the live NFL state: the same Sleeper state
    _panic_season reads for the season. (None, None) when the state
    does not answer, so callers can fail open."""
    try:
        from app import get_nfl_state
        state = get_nfl_state() or {}
        season = state.get("season")
        week = state.get("week")
        return (
            int(season) if season else None,
            int(week) if week else None,
        )
    except Exception:
        return (None, None)


def _weekly_edition_expired(
    edition_season: Optional[int],
    edition_week: Optional[int],
    current_season: Optional[int],
    current_week: Optional[int],
) -> bool:
    """A weekly guide edition expires from the /guides Latest strip
    once its week has passed: an edition from an older season is
    always past; in the current season, any week before the live NFL
    week is past. Unknown state never expires anything, so the index
    keeps its previous behavior when Sleeper does not answer."""
    if edition_week is None or current_season is None or current_week is None:
        return False
    if edition_season is not None:
        if edition_season < current_season:
            return True
        if edition_season > current_season:
            return False
    return edition_week < current_week


_WEEKLY_GUIDE_SLUG_RE = re.compile(r"-week-(\d+)$")


def _guide_weekly_edition(slug: str) -> Optional[tuple[Optional[int], int]]:
    """(season, week) for a weekly guide edition, else None.

    Weekly editions carry their week in the slug (``...-week-9``). A
    static guide's season is the season its published date belongs
    to: the NFL season runs Sep-Feb, so a Jan/Feb date belongs to the
    season that started the previous fall."""
    m = _WEEKLY_GUIDE_SLUG_RE.search(slug or "")
    if not m:
        return None
    published = (GUIDES.get(slug) or {}).get("published") or ""
    season = None
    try:
        year, month = int(published[:4]), int(published[5:7])
        season = year - 1 if month <= 2 else year
    except (ValueError, IndexError):
        season = None
    return (season, int(m.group(1)))


@public_bp.route("/guides/<slug>")
@public_bp.route("/<platform>/<int:season>/<league_id>/guides/<slug>")
def guide_page(slug: str, platform: Optional[str] = None, season: Optional[int] = None,
               league_id: Optional[str] = None):
    g = GUIDES.get(slug)
    base = _guides_base(platform, season, league_id)
    if not g and (slug == "panic-meter-latest" or slug.startswith("panic-meter-week-")):
        # Panic Meter boards for new weeks are generated by the engine
        # (dashboard_services.panic_meter) and frozen on first read;
        # the hand-authored Week 9 edition stays in GUIDES above. The
        # method guide is untouched.
        from flask import redirect
        try:
            from dashboard_services import panic_meter as _panic
            _season = _panic_season()
            if _season:
                if slug == "panic-meter-latest":
                    _wk = _panic.current_board_week(_season)
                    if _wk:
                        return redirect(f"{base}/guides/panic-meter-week-{_wk}")
                else:
                    _wk = int(slug.rsplit("-", 1)[1])
                    g = _panic.guide_for_week(_season, _wk)
        except Exception:
            g = None
    if not g:
        # Unknown slug → send them to the index rather than 404 into a dead end.
        from flask import redirect
        return redirect(f"{base}/guides")

    # Previous/next links keep crawlers (and readers) moving through the section.
    idx = _GUIDE_ORDER.index(slug) if slug in _GUIDE_ORDER else -1
    nav_links = []
    if idx > 0:
        prev_slug = _GUIDE_ORDER[idx - 1]
        nav_links.append(
            f'<a class="guide-pn-link guide-pn-prev" href="{base}/guides/{prev_slug}">'
            f'<span class="guide-pn-arrow" aria-hidden="true">&larr;</span>'
            f'<span class="guide-pn-title">{GUIDES[prev_slug]["title"]}</span></a>'
        )
    if 0 <= idx < len(_GUIDE_ORDER) - 1:
        next_slug = _GUIDE_ORDER[idx + 1]
        nav_links.append(
            f'<a class="guide-pn-link guide-pn-next" href="{base}/guides/{next_slug}">'
            f'<span class="guide-pn-title">{GUIDES[next_slug]["title"]}</span>'
            f'<span class="guide-pn-arrow" aria-hidden="true">&rarr;</span></a>'
        )
    nav_html = ""
    if nav_links:
        nav_html = (
            '<nav class="guide-prevnext" aria-label="More guides">'
            + "".join(nav_links) + "</nav>"
        )

    published = g.get("published") or ""
    updated = g.get("updated") or published
    category = g.get("category") or "Guides"
    minutes = guide_read_minutes(g.get("body") or "")

    # Shared end-of-article CTA: the guide's paired live tool/board
    # (guide metadata, one pairing per guide) plus the trial line, so
    # a reader who lands from search has a next step into the product.
    _tool_href, _tool_label = guide_tool_link(slug)
    # Playoff-window guides also point at the in-season decision board:
    # the checklist's own steps are waiver and start/sit moves, so its
    # footer carries that board next to its paired ROS pairing. The
    # waivers board exists only inside a league (there is no unscoped
    # /waivers route), so the line renders only in league context; the
    # paired ROS CTA above is the public reader's next step.
    _extra_tool_line = ""
    if slug == "fantasy-playoff-checklist" and base:
        _extra_tool_line = f"""
              <p class="guide-cta-line">
                For this week's moves, open the
                <a href="{base}/waivers?tab=startsit">waivers and start/sit board</a>.
              </p>"""
    cta_html = f"""
            <div class="guide-cta">
              <p class="guide-cta-title">Put this to work</p>
              <p class="guide-cta-line">
                See the live <a href="{_guide_link(base, _tool_href)}">{_tool_label}</a>.
              </p>{_extra_tool_line}
              <p class="guide-cta-line">
                <a href="/pro-trial/start">Try PRO free for 7 days</a>, no card required.
              </p>
            </div>
    """
    body_html, sections = guide_body_with_section_ids(g.get("body") or "")

    # Reader polls (Dynasty Outlook strips, Tate versus blocks): inject
    # the hidden voting UI next to each static poll block. Guides
    # without polls render exactly as before, script included.
    from routes.guide_polls import GUIDE_POLLS, inject_poll_ui
    body_html = inject_poll_ui(slug, body_html)
    body_html = _guide_photo_attrs(body_html)
    poll_script = _GUIDE_POLL_SCRIPT if slug in GUIDE_POLLS else ""

    from html import escape as _escape

    toc_html = ""
    if sections:
        rows = "".join(
            f'<a class="guide-toc-row" href="#guide-sec-{anchor}">'
            f'<span class="guide-toc-num">{i:02d}</span>'
            f'<span class="guide-toc-title">{_escape(title)}</span>'
            f'<span class="guide-toc-arrow" aria-hidden="true">&darr;</span></a>'
            for i, (anchor, title) in enumerate(sections, start=1)
        )
        toc_html = (
            '<nav class="guide-toc" aria-label="In this guide">'
            '<div class="guide-toc-label">In this guide</div>'
            f"{rows}</nav>"
        )
    dates_line = (
        f"Published {_guide_date_long(published)}"
        f" &middot; Updated {_guide_date_long(updated)}"
    )
    article_head = f"""
        <div class="guide-article-head">
          <div class="guide-card-top" style="margin-bottom:10px;">
            {_guide_chip(category, full=True)}
            <span class="guide-dates">{dates_line}</span>
          </div>
          <h1 class="static-hero-title">{g['title']}</h1>
          <p class="guide-byline">By <a href="{GUIDE_AUTHOR_URL}" target="_blank" rel="noopener">{GUIDE_AUTHOR_NAME}</a>, founder of BR Fantasy &middot; {minutes} min read</p>
          {toc_html}
        </div>
    """

    import json
    origin = _seo_origin()
    article_url = f"{origin}{base}/guides/{slug}"
    article_ld = {
        "@context": "https://schema.org",
        "@type": "Article",
        "headline": g["title"],
        "description": g.get("summary") or "",
        "datePublished": published,
        "dateModified": updated,
        "author": {
            "@type": "Person",
            "name": GUIDE_AUTHOR_NAME,
            "url": GUIDE_AUTHOR_URL,
        },
        "publisher": {
            "@type": "Organization",
            "name": "BR Fantasy",
            "logo": {"@type": "ImageObject", "url": f"{origin}/static/BR_Logo.png?v=6c0c4828"},
        },
        "mainEntityOfPage": article_url,
    }
    breadcrumb_ld = {
        "@context": "https://schema.org",
        "@type": "BreadcrumbList",
        "itemListElement": [
            {"@type": "ListItem", "position": 1, "name": "Home", "item": f"{origin}/"},
            {"@type": "ListItem", "position": 2, "name": "Guides", "item": f"{origin}{base}/guides"},
            {"@type": "ListItem", "position": 3, "name": g["title"], "item": article_url},
        ],
    }

    def _ld_script(obj: dict) -> str:
        return (
            '<script type="application/ld+json">'
            + json.dumps(obj, separators=(",", ":")).replace("<", "\\u003c")
            + "</script>"
        )

    jsonld = _ld_script(article_ld) + _ld_script(breadcrumb_ld)

    body = f"""
        {_GUIDE_STYLE}
        <div class="static-page guide-article-page">
          <div class="static-card-page">
            <p style="margin:0 0 6px;font-size:13px;">
              <a href="{base}/guides">&larr; All guides</a>
            </p>
            {article_head}
            <div class="static-section">
              {body_html}
            </div>
            <div class="guide-author-block" style="margin-top:22px;padding-top:16px;border-top:1px solid var(--border);">
              <p style="margin:0 0 6px;font-weight:700;">About the author</p>
              <p style="margin:0;color:var(--text-muted);font-size:14px;line-height:1.7;">
                <a href="{GUIDE_AUTHOR_URL}" target="_blank" rel="noopener">{GUIDE_AUTHOR_NAME}</a>
                is the founder of BR Fantasy. He builds the site, maintains the
                models behind its values and grades, and writes every guide here.
                More about how the site works is on the
                <a href="/about">About page</a>.
              </p>
            </div>
            <footer class="guide-article-footer">
            {cta_html}
            {nav_html}
            </footer>
            {poll_script}
            {jsonld}
          </div>
        </div>
    """
    return _cacheable_guide_response(_render(
        f"{g['title']} | BR Fantasy", league_id or None, "guides", body,
        platform, season, description=g.get("summary") or "",
        lite_signed_in=True,
    ))


# ── Glossary ─────────────────────────────────────────────────────────────────
# Plain-English definitions for the dynasty/redraft vocabulary used across the
# site. Each term is unique crawlable content and a long-tail search magnet
# ("what is superflex", "te premium meaning"), and links back into the tools.

GLOSSARY = [
    ("Average Draft Position", "ADP",
     "The average slot a player is taken across many drafts. It's a quick read on "
     "consensus value and tells you roughly when you'll have to reach to get a player."),
    ("Superflex", "SF",
     'A lineup with a flex spot that can start a quarterback, so most teams start two '
     'QBs. It makes passers dramatically more valuable than in 1QB leagues - see '
     '<a href="/guides/superflex-vs-1qb">Superflex vs 1QB</a>.'),
    ("TE Premium", "TEP",
     "Scoring that gives tight ends extra points per reception (often +0.5 PPR). It "
     "lifts every TE's value and widens the gap between the elite tier and everyone else."),
    ("Points Per Reception", "PPR",
     "A scoring format that awards points for each catch (1.0 in full PPR, 0.5 in half). "
     "It boosts high-volume receivers and pass-catching running backs."),
    ("Value Over Replacement", "VOR",
     "How much better a player is than a freely available replacement at his position. "
     "It's the idea behind why scarce positions are drafted earlier than raw points suggest."),
    ("Taxi Squad", None,
     "A reserve area for rookies and young players that keeps them off your active roster "
     "without exposing them to waivers - a dynasty tool for stashing developmental talent."),
    ("Zero-RB", None,
     "A draft strategy that intentionally fades running back early to load up on receivers, "
     "then attacks RB value later in the draft and on the waiver wire."),
    ("Hero-RB", None,
     "A middle-ground strategy: take one elite running back early, then pivot to receivers "
     "and fill the rest of the backfield with upside later."),
    ("Handcuff", None,
     "The backup who would inherit a starter's workload if he got hurt. Handcuffing your "
     "own bell-cow RB insures his weekly volume against injury."),
    ("Bell-Cow", None,
     "A running back who dominates his team's touches - carries, goal-line work, and "
     "passing-down snaps. The most valuable and rarest RB archetype."),
    ("Startup Draft", None,
     "The initial draft that stocks a brand-new dynasty league from the entire player pool, "
     "veterans and rookies together, before any rookie-only drafts happen."),
    ("Rookie Draft", None,
     'A dynasty-only draft held each offseason for that year\'s incoming rookies. See '
     '<a href="/guides/rookie-draft-strategy">rookie draft strategy</a>.'),
    ("Target Share", None,
     "The percentage of a team's passing targets that go to one player. It's one of the "
     "stickiest signals of real receiving opportunity and future production."),
    ("Snap Share", None,
     "The percentage of a team's offensive snaps a player is on the field for. High snap "
     "share signals a secure role even when the box score is quiet."),
    ("Air Yards", None,
     "The total downfield distance of the passes thrown a receiver's way, whether caught or "
     "not. It measures how a player is used and hints at scoring upside."),
    ("Red Zone", "RZ",
     "The area inside an opponent's 20-yard line, where touchdowns are scored. Red-zone "
     "targets and carries are premium opportunities that drive fantasy points."),
    ("Consistency", None,
     "How reliably a player hits his projection week to week. A consistent floor is worth "
     "more to a contender than a boom-or-bust profile with the same average."),
    ("Buy Low / Sell High", None,
     'Trading for a player when his value dips below his true worth, or dealing one away '
     'while the market overrates him. See <a href="/guides/buy-low-sell-high">buy low, '
     "sell high</a>."),
    ("Contending vs Rebuilding", None,
     "The two dynasty modes: a contender trades youth and picks for win-now production; a "
     "rebuilder does the opposite, banking young players and draft capital for later."),
    ("Draft Capital", None,
     "The rookie picks a team controls, treated as a tradeable asset. Future first-round "
     "picks are dynasty currency for both rebuilds and win-now upgrades."),
    ("Dynasty", None,
     "A league format where you keep your entire roster year over year, drafting only "
     "rookies each offseason. It rewards long-term roster building over single-season luck."),
    ("Redraft", None,
     "The classic format where every team drafts a brand-new roster from scratch each season. "
     "Nothing carries over, so only this year's production matters."),
    ("Keeper", None,
     "A hybrid format where you retain a small number of players between seasons, usually at "
     "a draft-pick cost, then redraft the rest."),
    ("Waiver Wire", None,
     "The pool of unrostered players and the rules for claiming them. Waiver priority or a "
     "FAAB budget decides who wins contested adds."),
    ("Free Agent Acquisition Budget", "FAAB",
     "A season-long budget you bid against to claim waiver players, instead of a simple "
     "priority order. Spending it well is a real in-season edge."),
    ("Strength of Schedule", "SOS",
     "How hard a player's or team's upcoming matchups are. It matters most for streaming "
     "decisions and for playoff-week planning."),
    ("Regression", None,
     "The tendency for unsustainable stats (like an extreme touchdown rate) to drift back "
     "toward the norm. Spotting it early is how you sell high before the market catches on."),
    ("Ceiling / Floor", None,
     "A player's best realistic week (ceiling) and worst (floor). Tournaments reward ceiling; "
     "cash and must-win weeks reward a high floor."),
    ("Breakout", None,
     'A young player poised to leap to a new tier of production. Our '
     '<a href="/breakouts">breakouts</a> model flags candidates before the market does.'),
    ("Sleeper", None,
     "A player being drafted well below his upside - low cost, high potential payoff. "
     "(Not to be confused with the Sleeper league platform.)"),
]


@public_bp.route("/glossary")
@public_bp.route("/<platform>/<int:season>/<league_id>/glossary")
def glossary_page(platform: Optional[str] = None, season: Optional[int] = None,
                  league_id: Optional[str] = None):
    import json

    terms = sorted(GLOSSARY, key=lambda t: t[0].lower())

    cards = []
    for term, abbr, definition in terms:
        abbr_html = f'<span class="gloss-abbr">{abbr}</span>' if abbr else ""
        cards.append(
            '<div class="gloss-term">'
            f'<h2 class="gloss-name">{term}{abbr_html}</h2>'
            f'<p class="gloss-def">{definition}</p>'
            "</div>"
        )

    # DefinedTermSet structured data -- each entry is a DefinedTerm. Plain-text
    # descriptions; escape '<' so a definition's link can't break the <script>.
    def _plain(s: str) -> str:
        import re
        s = re.sub(r"<[^>]+>", "", s).replace("&mdash;", "-").replace("&amp;", "&")
        return re.sub(r"\s+", " ", s).strip()

    term_set = {
        "@context": "https://schema.org",
        "@type": "DefinedTermSet",
        "name": "Fantasy Football Glossary",
        "hasDefinedTerm": [
            {"@type": "DefinedTerm", "name": (f"{t} ({a})" if a else t),
             "description": _plain(d)}
            for t, a, d in terms
        ],
    }
    jsonld = (
        '<script type="application/ld+json">'
        + json.dumps(term_set, separators=(",", ":")).replace("<", "\\u003c")
        + "</script>"
    )

    body = (
        '<div class="static-page"><div class="static-card-page">'
        '<h1 class="static-hero-title">Fantasy Football Glossary</h1>'
        '<div class="static-section">'
        '<p>Plain-English definitions for the dynasty and redraft terms you\'ll see '
        'across the site. New to a concept? Pair these with our free '
        '<a href="/guides">strategy guides</a> and live '
        '<a href="/rankings/dynasty">dynasty rankings</a>.</p>'
        "</div>"
        f'<div class="gloss-grid">{"".join(cards)}</div>'
        + jsonld
        + "</div></div>"
    )
    return _render(
        "Fantasy Football Glossary | BR Fantasy", league_id or None, "glossary",
        body, platform, season,
        description="Plain-English definitions of dynasty and redraft fantasy "
                    "football terms - ADP, Superflex, TE Premium, Zero-RB, FAAB, "
                    "target share, and more.",
    )
