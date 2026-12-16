"""Mock-draft scrapers fetch over plain HTTP first (2026-12-16).

Stage 4's two scrapers were Playwright-only. From the dev VM both
die identically — Page.goto: net::ERR_TUNNEL_CONNECTION_FAILED —
because the egress proxy refuses Chromium's CONNECT tunnels while
serving plain HTTP (curl/requests) fine; that is why the 2027 class
stored zero scraped mock entries. The CBS hub page is
server-rendered, so the board-snapshot mechanism (requests + the
same parser) works there; FantasyPros consensus values are
JS-injected ('N/A' placeholders in the static HTML), so its
requests fetch parses empty and Playwright remains the path.

Pinned here: the CBS scrape returns parsed picks from a requests
fetch without launching a browser; a failed/empty requests fetch
falls back to the Playwright path; the FantasyPros round parser
distinguishes no-table (None) from a table whose consensus cells
are still placeholders (empty list).

Synthetic fixtures only; no network, no DB.
"""

import pytest

pytest.importorskip("playwright")
pytest.importorskip("requests")

from data_building.rookie_pipeline import mock_draft_scraper as scraper


CBS_HUB_HTML = """
<html><body>
<div data-component="draftTable">
  <section class="MockDraft-column">
    <div class="MockDraft-author">
      <a class="HeadshotAndName-link">Test Analyst</a>
    </div>
    <table class="table-base"><tbody>
      <tr>
        <td class="cell-rank">5</td><td class="cell-trade"></td><td></td>
        <td class="cell-player-info">
          <a class="cell-bold-text">Jackson Harris</a>
          <div class="player-details">WR \u2022 LSU</div>
        </td>
        <td>WR</td>
      </tr>
      <tr>
        <td class="cell-rank">6</td><td class="cell-trade"></td><td></td>
        <td class="cell-player-info">
          <a class="cell-bold-text">Some Tackle</a>
          <div class="player-details">OT \u2022 LSU</div>
        </td>
        <td>OT</td>
      </tr>
    </tbody></table>
  </section>
</div>
</body></html>
"""

FP_TABLE_HTML = """
<html><body>
<table class="mock-table">
  <tr><th>Pick</th><th>Team</th><th>Consensus</th></tr>
  <tr><td>Team A</td><td>Fernando MendozaQB, IND100%</td><td></td></tr>
  <tr><td>Team B</td><td>N/A</td><td></td></tr>
</table>
</body></html>
"""

FP_PLACEHOLDER_HTML = """
<html><body>
<table class="mock-table">
  <tr><th>Pick</th><th>Team</th><th>Consensus</th></tr>
  <tr><td>Team A</td><td>N/A</td><td></td></tr>
</table>
</body></html>
"""


class _Resp:
    def __init__(self, text):
        self.text = text

    def raise_for_status(self):
        pass


def _no_browser(monkeypatch):
    def _boom(*args, **kwargs):
        raise AssertionError("Playwright must not launch when requests succeeds")

    monkeypatch.setattr(scraper, "sync_playwright", _boom)


def test_cbs_scrape_uses_requests_without_a_browser(monkeypatch):
    monkeypatch.setattr(
        scraper.requests, "get", lambda url, **kw: _Resp(CBS_HUB_HTML))
    _no_browser(monkeypatch)

    picks = scraper.scrape_individual_mocks(2027)

    assert len(picks) == 1  # the OT row is filtered as a non-skill position
    pick = picks[0]
    assert pick["player_name"] == "Jackson Harris"
    assert pick["position"] == "WR"
    assert pick["projected_pick"] == 5
    assert pick["projected_round"] == 1
    assert pick["analyst_name"] == "Test Analyst"
    assert pick["source"] == "CBS Sports"


def test_cbs_scrape_falls_back_to_playwright_when_requests_fails(monkeypatch):
    def _fail(url, **kw):
        raise RuntimeError("connect error")

    monkeypatch.setattr(scraper.requests, "get", _fail)
    monkeypatch.setattr(scraper.time, "sleep", lambda s: None)

    class _Boom:
        def __enter__(self):
            raise scraper.PlaywrightError("tunnel failed")

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(scraper, "sync_playwright", lambda: _Boom())

    assert scraper.scrape_individual_mocks(2027) == []


def test_fp_round_parser_reads_a_rendered_table():
    picks = scraper._parse_fantasypros_round(FP_TABLE_HTML, 1)
    assert picks is not None and len(picks) == 1
    assert picks[0]["player_name"] == "Fernando Mendoza"
    assert picks[0]["projected_pick"] == 1
    assert picks[0]["projected_round"] == 1


def test_fp_round_parser_distinguishes_placeholders_from_no_table():
    # Table present but consensus still 'N/A' (pre-render): empty list,
    # so the caller falls back to Playwright instead of retrying forever.
    assert scraper._parse_fantasypros_round(FP_PLACEHOLDER_HTML, 1) == []
    # No table at all: None.
    assert scraper._parse_fantasypros_round("<html></html>", 1) is None


def test_fp_round_scrape_uses_requests_when_values_are_server_rendered(monkeypatch):
    monkeypatch.setattr(
        scraper.requests, "get", lambda url, **kw: _Resp(FP_TABLE_HTML))
    _no_browser(monkeypatch)

    picks = scraper._scrape_round_with_retry(1, "https://example.invalid/fp")

    assert len(picks) == 1
    assert picks[0]["player_name"] == "Fernando Mendoza"
