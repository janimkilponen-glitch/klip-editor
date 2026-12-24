"""Basket.fi and Sportradar Connect data ingestion and fallback PBP text parser.

Basket.fi's statistics widget (`basket.fi/sarjat/tilastopalvelu/`) fetches match
lists and metadata via the WordPress REST proxy:
    https://basket.fi/wp-json/basket/v1/pena-api/api/v1/...

Individual match Play-by-Play (Otteluseuranta) feeds are served by Sportradar
Connect Embeddable UI (website ID 322):
    https://embed-api.eui.connect.sportradar.com/v1/embed/322/fixture_detail

This module supports:
1. Fetching division match schedules directly from a Basket.fi division URL.
2. Fetching structured Play-by-Play JSON for any played match without a browser.
3. Parsing copy-pasted Play-by-Play text as a reliable offline/fallback path.
4. Exporting and loading events in the standardized JSON/CSV schema.
"""

from __future__ import annotations

import base64
import json
import re
import zlib
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import pandas as pd
import requests

DEFAULT_TEAM_NAME = "Oulun NMKY"
DEFAULT_DIVISION_URL = (
    "https://basket.fi/sarjat/tilastopalvelu/"
    "?gs_tab=overview&gs_view=statistics"
    "&gs_division=a5b927e3-07e6-50de-8a6c-ea413ca78b46"
    "&gs_season=eb665274-76f7-5c29-a8ec-1856e386b4e2"
)

BASKET_PENA_API_BASE = "https://basket.fi/wp-json/basket/v1/pena-api"
SPORTRADAR_EMBED_BASES = (
    "https://embed-api.eui.connect.sportradar.com/v1/embed/322",
    "https://eapi.web.prod.cloud.atriumsports.com/v1/embed/322",
)

REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
}

EVENT_COLUMNS = [
    "period",
    "game_clock",
    "video_timestamp",
    "team",
    "player_number",
    "player_name",
    "event_type",
    "description",
    "verified_status",
]

# Core coaching event types shown by default in filtering UI
PRIMARY_EVENT_TYPES = [
    "shot",
    "rebound",
    "turnover",
    "steal",
    "assist",
    "foul",
    "block",
]

UUID_RE = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)

ISO_CLOCK_RE = re.compile(
    r"^PT(?:(?P<hours>\d+)H)?(?:(?P<minutes>\d+)M)?(?:(?P<seconds>\d+(?:\.\d+)?)S)?$",
    re.IGNORECASE,
)


def empty_events_df() -> pd.DataFrame:
    """Return an empty DataFrame matching the standardized event schema."""
    return pd.DataFrame(columns=EVENT_COLUMNS)


def encode_sportradar_state(payload: dict[str, Any]) -> str:
    """Encode a Sportradar Connect widget state dict using zlib + base64url."""
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    compressed = zlib.compress(raw)
    return base64.urlsafe_b64encode(compressed).decode("ascii").rstrip("=")


def decode_sportradar_state(token: str) -> dict[str, Any]:
    """Decode a Sportradar Connect `~w=f~<token>` state string into a dict."""
    cleaned = token.strip()
    if "~" in cleaned:
        cleaned = cleaned.split("~")[-1]
    padding = "=" * ((4 - len(cleaned) % 4) % 4)
    compressed = base64.urlsafe_b64decode(cleaned + padding)
    try:
        raw = zlib.decompress(compressed)
    except zlib.error:
        raw = zlib.decompress(compressed, -zlib.MAX_WBITS)
    return json.loads(raw.decode("utf-8"))


def strip_canonical_prefix(identifier: str | None) -> str:
    """Strip Sportradar canonical prefixes like `sr:game:` from an ID."""
    if not identifier:
        return ""
    return str(identifier).split(":")[-1].strip()


def parse_basket_url(url_or_id: str) -> dict[str, str]:
    """Extract division, season, game, and fixture identifiers from a URL or ID.

    Supports:
    - Basket.fi statistics URL (`gs_division`, `gs_season`, `gs_game`)
    - Basket.fi live URL (`/live/?~w=f~<base64_state>`)
    - Sportradar canonical game ID (`sr:game:<uuid>`)
    - Raw UUID (treated as `fixture_id`)
    """
    text = (url_or_id or "").strip()
    result: dict[str, str] = {
        "division": "",
        "season": "",
        "game_public_id": "",
        "fixture_id": "",
        "season_canonical_id": "",
    }
    if not text:
        return result

    if text.startswith("sr:game:"):
        result["fixture_id"] = strip_canonical_prefix(text)
        return result

    if UUID_RE.fullmatch(text):
        result["fixture_id"] = text
        return result

    parsed = urlparse(text)
    query = parse_qs(parsed.query)

    result["division"] = (query.get("gs_division") or query.get("division") or [""])[0]
    result["season"] = (query.get("gs_season") or query.get("season") or [""])[0]
    result["game_public_id"] = (query.get("gs_game") or query.get("game") or [""])[0]

    if "fixtureId" in query:
        result["fixture_id"] = query["fixtureId"][0]

    live_token = (query.get("~w") or query.get("state") or [""])[0]
    if live_token:
        try:
            decoded = decode_sportradar_state(live_token)
            if decoded.get("f"):
                result["fixture_id"] = str(decoded["f"])
            if decoded.get("s"):
                result["season_canonical_id"] = str(decoded["s"])
        except Exception:
            pass

    return result


def parse_iso_clock(clock_str: str | None) -> str:
    """Convert ISO-8601 duration (`PT9M2S`) or `M:SS` string to `MM:SS`."""
    if not clock_str:
        return "00:00"
    raw = str(clock_str).strip()

    mmss_match = re.match(r"^(\d{1,2}):(\d{2})(?:\.\d+)?$", raw)
    if mmss_match:
        minutes = int(mmss_match.group(1))
        seconds = int(mmss_match.group(2))
        return f"{minutes:02d}:{seconds:02d}"

    iso_match = ISO_CLOCK_RE.match(raw)
    if iso_match:
        hours = int(iso_match.group("hours") or 0)
        minutes = int(iso_match.group("minutes") or 0) + hours * 60
        seconds = int(float(iso_match.group("seconds") or 0))
        return f"{minutes:02d}:{seconds:02d}"

    return "00:00"


def normalize_period(raw_period: Any) -> int:
    """Normalize Sportradar/FIBA period IDs into sequential integers (1-4, 5=OT1...)."""
    if raw_period is None:
        return 1
    if isinstance(raw_period, int):
        # Sportradar Connect encodes OT1 as 11, OT2 as 12, etc.
        if raw_period >= 11:
            return 4 + (raw_period - 10)
        return max(1, raw_period)

    text = str(raw_period).strip().upper()
    if text.isdigit():
        return normalize_period(int(text))

    ot_match = re.search(r"(?:OT|JE|JATKOAIKA|OVERTIME)\s*(\d*)", text)
    if ot_match:
        ot_num = int(ot_match.group(1)) if ot_match.group(1) else 1
        return 4 + ot_num

    q_match = re.search(r"(\d+)", text)
    if q_match:
        return normalize_period(int(q_match.group(1)))

    return 1


def _request_json(url: str, timeout: int = 20) -> dict[str, Any]:
    """Perform an HTTP GET request and return parsed JSON."""
    response = requests.get(url, headers=REQUEST_HEADERS, timeout=timeout)
    response.raise_for_status()
    return response.json()


def fetch_division_matches(
    division_url_or_id: str,
    season_id: str | None = None,
    team_filter: str | None = DEFAULT_TEAM_NAME,
    played_only: bool = True,
    timeout: int = 20,
) -> list[dict[str, Any]]:
    """Fetch matches for a Basket.fi division and season.

    Args:
        division_url_or_id: Full Basket.fi URL or competition public UUID.
        season_id: Season public UUID (optional if present in URL).
        team_filter: Case-insensitive team substring filter (e.g. "Oulun NMKY").
        played_only: If True, return only confirmed/scored matches.
        timeout: HTTP request timeout in seconds.

    Returns:
        List of normalized match metadata dictionaries sorted newest-first.
    """
    parsed = parse_basket_url(division_url_or_id)
    comp_id = parsed["division"] or division_url_or_id.strip()
    seas_id = season_id or parsed["season"]

    if not comp_id or not seas_id:
        raise ValueError(
            "Both division ID (gs_division) and season ID (gs_season) are required."
        )

    url = (
        f"{BASKET_PENA_API_BASE}/api/v1/competitions/{comp_id}"
        f"/seasons/{seas_id}/games"
    )
    payload = _request_json(url, timeout=timeout)
    raw_games = payload.get("games") or []

    matches: list[dict[str, Any]] = []
    team_needle = (team_filter or "").strip().lower()

    for game in raw_games:
        home_team = game.get("team_a_name_fi") or game.get("team_a_name_en") or ""
        away_team = game.get("team_b_name_fi") or game.get("team_b_name_en") or ""

        if team_needle:
            if (
                team_needle not in home_team.lower()
                and team_needle not in away_team.lower()
            ):
                continue

        score_a = game.get("score_a")
        score_b = game.get("score_b")
        status = str(game.get("status") or "").upper()
        is_played = (
            score_a is not None
            and score_b is not None
            and status in {"CONFIRMED", "FINISHED", "FINAL", "COMPLETE", "ENDED"}
        )

        if played_only and not is_played:
            continue

        iso_time = str(game.get("time") or "")
        date_str = iso_time[:10] if len(iso_time) >= 10 else ""
        time_str = iso_time[11:16] if len(iso_time) >= 16 else ""

        game_public_id = str(game.get("game_public_id") or "")
        game_canonical_id = str(game.get("game_canonical_id") or "")
        fixture_id = strip_canonical_prefix(game_canonical_id)
        arena = (game.get("arena_name_fi") or game.get("arena_name_en") or "").strip()

        score_label = f"{score_a}-{score_b}" if is_played else "vs"
        display_label = f"{date_str} | {home_team} {score_label} {away_team}"
        if arena:
            display_label += f" ({arena})"

        match_url = (
            f"https://basket.fi/sarjat/tilastopalvelu/"
            f"?gs_view=game-details&gs_division={comp_id}"
            f"&gs_season={seas_id}&gs_game={game_public_id}"
        )

        matches.append(
            {
                "game_public_id": game_public_id,
                "game_canonical_id": game_canonical_id,
                "fixture_id": fixture_id,
                "competition_public_id": comp_id,
                "season_public_id": seas_id,
                "date": date_str,
                "time": time_str,
                "home_team": home_team,
                "away_team": away_team,
                "home_score": score_a,
                "away_score": score_b,
                "status": status,
                "is_played": is_played,
                "arena": arena,
                "overtime": bool(game.get("overtime")),
                "label": display_label,
                "match_url": match_url,
            }
        )

    matches.sort(key=lambda item: (item["date"], item["time"]), reverse=True)
    return matches


def resolve_match_to_fixture(
    match_url_or_id: str,
    division_id: str | None = None,
    season_id: str | None = None,
    timeout: int = 20,
) -> tuple[str, str | None, dict[str, Any]]:
    """Resolve a Basket.fi match URL, live URL, or ID into a Sportradar fixture UUID."""
    parsed = parse_basket_url(match_url_or_id)

    if parsed["fixture_id"]:
        return (
            parsed["fixture_id"],
            parsed["season_canonical_id"] or None,
            {"source_url": match_url_or_id},
        )

    game_public_id = parsed["game_public_id"]
    comp_id = parsed["division"] or (division_id or "")
    seas_id = parsed["season"] or (season_id or "")

    if game_public_id and comp_id and seas_id:
        url = (
            f"{BASKET_PENA_API_BASE}/api/v1/competitions/{comp_id}"
            f"/seasons/{seas_id}/games/{game_public_id}"
        )
        game = _request_json(url, timeout=timeout)
        fixture_id = strip_canonical_prefix(game.get("game_canonical_id"))
        season_canonical_id = strip_canonical_prefix(game.get("season_canonical_id"))
        if not fixture_id:
            raise ValueError("Match metadata does not contain a Sportradar game ID.")
        return fixture_id, season_canonical_id or None, game

    raise ValueError(
        "Could not resolve match URL. Provide a Basket.fi game URL containing "
        "`gs_division`, `gs_season`, and `gs_game`, a `basket.fi/live/?~w=f~...` URL, "
        "or a Sportradar fixture UUID."
    )


def _fetch_sportradar_endpoint(query_string: str, timeout: int = 20) -> dict[str, Any]:
    """Try primary and fallback Sportradar Connect embed API hosts."""
    last_error: Exception | None = None
    for base in SPORTRADAR_EMBED_BASES:
        url = f"{base}/fixture_detail?{query_string}"
        try:
            return _request_json(url, timeout=timeout)
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f"Failed to fetch Sportradar fixture detail: {last_error}")


def classify_api_event(event_type_raw: str | None, event_subtype: str | None) -> str:
    """Map Sportradar `eventType` values to normalized coaching categories."""
    etype = (event_type_raw or "").strip().lower()
    if etype in {"2pt", "3pt", "freethrow", "free_throw", "shot"}:
        return "shot"
    if etype == "rebound":
        return "rebound"
    if etype == "turnover":
        return "turnover"
    if etype == "steal":
        return "steal"
    if etype == "assist":
        return "assist"
    if etype == "foul":
        return "foul"
    if etype == "block":
        return "block"
    if etype == "substitution":
        return "substitution"
    if etype in {"timeout", "time_out"}:
        return "timeout"
    if etype in {"jumpball", "jump_ball"}:
        return "jump_ball"
    return "other"


def format_event_description(
    event_type_raw: str | None,
    event_subtype: str | None,
    success: bool | None,
    fallback_desc: str | None,
    language: str = "en",
) -> str:
    """Create a concise basketball event description in English (`en`) or Finnish (`fi`)."""
    etype = (event_type_raw or "").strip().lower()
    sub = (event_subtype or "").strip().lower()
    desc = (fallback_desc or "").strip()

    if language == "fi":
        return format_finnish_description(etype, sub, success, desc)

    outcome = ""
    if success is True:
        outcome = " (made)"
    elif success is False:
        outcome = " (missed)"

    shot_sub_map = {
        "layup": "layup",
        "drivinglayup": "driving layup",
        "reverselayup": "reverse layup",
        "jumpshot": "jump shot",
        "pullupjumpshot": "pull-up jump shot",
        "floatingjumpshot": "floater",
        "turnaroundjumpshot": "turnaround jump shot",
        "fadeaway": "fadeaway",
        "hookshot": "hook shot",
        "tipin": "tip-in",
        "dunk": "dunk",
        "alleyoop": "alley-oop",
    }

    if etype == "2pt":
        return f"2pt {shot_sub_map.get(sub, 'shot')}{outcome}"
    if etype == "3pt":
        return f"3pt {shot_sub_map.get(sub, 'shot')}{outcome}"
    if etype == "freethrow":
        ft_match = re.search(r"(\d+)\s*of\s*(\d+)", desc, re.IGNORECASE)
        if ft_match:
            return f"Free throw {ft_match.group(1)}/{ft_match.group(2)}{outcome}"
        return f"Free throw{outcome}"
    if etype == "rebound":
        if "off" in sub:
            return "Offensive rebound"
        if "def" in sub:
            return "Defensive rebound"
        return "Rebound"
    if etype == "assist":
        return "Assist"
    if etype == "steal":
        return "Steal"
    if etype == "block":
        return "Block"
    if etype == "turnover":
        to_map = {
            "badpass": "Turnover (bad pass)",
            "ballhandling": "Turnover (ball handling)",
            "travel": "Turnover (traveling)",
            "outofbounds": "Turnover (out of bounds)",
            "doubledribble": "Turnover (double dribble)",
            "offensive": "Turnover (offensive foul)",
            "8sec": "Turnover (8 seconds)",
            "24sec": "Turnover (24 seconds)",
            "3sec": "Turnover (3 seconds)",
            "5sec": "Turnover (5 seconds)",
            "backcourt": "Turnover (backcourt)",
        }
        return to_map.get(sub, "Turnover")
    if etype == "foul":
        foul_map = {
            "personal": "Personal foul",
            "drawn": "Foul drawn",
            "offensive": "Offensive foul",
            "unsportsmanlike": "Unsportsmanlike foul",
            "technical": "Technical foul",
        }
        return foul_map.get(sub, "Foul")
    if etype == "substitution":
        if sub == "in":
            return "Substitution in"
        if sub == "out":
            return "Substitution out"
        return "Substitution"
    if etype == "timeout":
        return "Timeout"
    if etype == "jumpball":
        if sub == "won":
            return "Jump ball won"
        if sub == "lost":
            return "Jump ball lost"
        return "Jump ball"

    return desc or etype or "Event"


def format_finnish_description(
    event_type_raw: str | None,
    event_subtype: str | None,
    success: bool | None,
    fallback_desc: str | None,
) -> str:
    """Create a concise, coach-friendly Finnish event description from API fields."""
    etype = (event_type_raw or "").strip().lower()
    sub = (event_subtype or "").strip().lower()
    desc = (fallback_desc or "").strip()

    outcome = ""
    if success is True:
        outcome = " (sisään)"
    elif success is False:
        outcome = " (ohi)"

    shot_sub_map = {
        "layup": "layup",
        "drivinglayup": "ajo layup",
        "reverselayup": "kääntölayup",
        "jumpshot": "hyppyheitto",
        "pullupjumpshot": "pysäytyshyppyheitto",
        "floatingjumpshot": "floater",
        "turnaroundjumpshot": "kääntöhyppyheitto",
        "fadeaway": "fadeaway",
        "hookshot": "koukkuheitto",
        "tipin": "tippaus",
        "dunk": "donkki",
        "alleyoop": "alley-oop",
    }

    if etype == "2pt":
        sub_fi = shot_sub_map.get(sub, "heitto")
        return f"2p {sub_fi}{outcome}"
    if etype == "3pt":
        sub_fi = shot_sub_map.get(sub, "heitto")
        return f"3p {sub_fi}{outcome}"
    if etype == "freethrow":
        ft_match = re.search(r"(\d+)\s*of\s*(\d+)", desc, re.IGNORECASE)
        if ft_match:
            return f"Vapaaheitto {ft_match.group(1)}/{ft_match.group(2)}{outcome}"
        return f"Vapaaheitto{outcome}"
    if etype == "rebound":
        if "off" in sub:
            return "Hyökkäyslevypallo"
        if "def" in sub:
            return "Puolustuslevypallo"
        return "Levypallo"
    if etype == "assist":
        return "Syöttö"
    if etype == "steal":
        return "Riisto"
    if etype == "block":
        return "Torjunta"
    if etype == "turnover":
        to_map = {
            "badpass": "Menetys (harhasyöttö)",
            "ballhandling": "Menetys (pallonkäsittely)",
            "travel": "Menetys (askelvirhe)",
            "outofbounds": "Menetys (yli rajan)",
            "doubledribble": "Menetys (kaksoiskuljetus)",
            "offensive": "Menetys (hyökkääjän virhe)",
            "8sec": "Menetys (8 sekuntia)",
            "24sec": "Menetys (24 sekuntia)",
            "3sec": "Menetys (3 sekuntia)",
            "5sec": "Menetys (5 sekuntia)",
            "backcourt": "Menetys (palautus)",
        }
        return to_map.get(sub, "Menetys")
    if etype == "foul":
        foul_map = {
            "personal": "Henkilökohtainen virhe",
            "drawn": "Hankittu virhe",
            "offensive": "Hyökkääjän virhe",
            "unsportsmanlike": "Epäurheilijamainen virhe",
            "technical": "Tekninen virhe",
        }
        return foul_map.get(sub, "Virhe")
    if etype == "substitution":
        if sub == "in":
            return "Vaihto sisään"
        if sub == "out":
            return "Vaihto ulos"
        return "Vaihto"
    if etype == "timeout":
        return "Aikalisä"
    if etype == "jumpball":
        if sub == "won":
            return "Kiistapallo voitettu"
        if sub == "lost":
            return "Kiistapallo hävitty"
        return "Kiistapallo"

    return desc or etype or "Tapahtuma"


def fetch_play_by_play(
    fixture_id: str,
    season_canonical_id: str | None = None,
    team_filter: str | None = DEFAULT_TEAM_NAME,
    include_non_action: bool = False,
    language: str = "en",
    timeout: int = 20,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch Play-by-Play events for a Sportradar fixture ID.

    Args:
        fixture_id: Sportradar fixture UUID (without `sr:game:` prefix).
        season_canonical_id: Optional Sportradar season UUID. If omitted,
            it is resolved automatically from the fixture summary tabs.
        team_filter: If provided, filter events to teams matching this substring.
        include_non_action: Include substitutions, timeouts, and jump balls if True.
        timeout: HTTP timeout in seconds.

    Returns:
        Tuple of `(events_df, match_info)` where `events_df` conforms to
        `EVENT_COLUMNS`.
    """
    clean_fid = strip_canonical_prefix(fixture_id)
    if not clean_fid:
        raise ValueError("A valid fixture_id is required.")

    pbp_state: str | None = None
    if season_canonical_id:
        pbp_state = encode_sportradar_state(
            {
                "s": strip_canonical_prefix(season_canonical_id),
                "l": "en-EN",
                "z": "pbp",
                "f": clean_fid,
            }
        )
    else:
        summary_resp = _fetch_sportradar_endpoint(
            f"fixtureId={clean_fid}", timeout=timeout
        )
        tabs = (summary_resp.get("data") or {}).get("tabs") or []
        for tab in tabs:
            if tab.get("sub") == "pbp" and tab.get("link"):
                link = str(tab["link"])
                pbp_state = link.split("~")[-1]
                break
        if not pbp_state:
            season_id = (summary_resp.get("data") or {}).get("seasonId") or ""
            pbp_state = encode_sportradar_state(
                {"s": season_id, "l": "en-EN", "z": "pbp", "f": clean_fid}
            )

    pbp_resp = _fetch_sportradar_endpoint(f"state={pbp_state}", timeout=timeout)
    data = pbp_resp.get("data") or {}

    banner = data.get("banner") or {}
    fixture_banner = banner.get("fixture") or {}
    competitors = fixture_banner.get("competitors") or []

    team_map: dict[str, str] = {}
    home_team = ""
    away_team = ""
    home_score = ""
    away_score = ""
    for comp in competitors:
        ent_id = str(comp.get("entityId") or "")
        name = str(comp.get("name") or "")
        if ent_id:
            team_map[ent_id] = name
        if comp.get("isHome"):
            home_team = name
            home_score = str(comp.get("score") or "")
        else:
            away_team = name
            away_score = str(comp.get("score") or "")

    fixture_meta = data.get("fixture") or {}
    period_data = data.get("periodData") or []

    rows: list[dict[str, Any]] = []
    team_needle = (team_filter or "").strip().lower()

    for period_block in period_data:
        period_num = normalize_period(period_block.get("periodId"))
        events = period_block.get("events") or []

        for event in events:
            entity_id = str(event.get("entityId") or "")
            team_name = team_map.get(entity_id, "")

            if team_needle and team_needle not in team_name.lower():
                continue

            event_type = classify_api_event(
                event.get("eventType"), event.get("eventSubType")
            )
            if not include_non_action and event_type in {
                "substitution",
                "timeout",
                "jump_ball",
            }:
                continue

            player_number = str(event.get("bib") or "").strip()
            player_name = str(event.get("name") or "").strip()
            if not player_name:
                player_name = "Joukkue" if language == "fi" else "Team"

            description = format_event_description(
                event.get("eventType"),
                event.get("eventSubType"),
                event.get("success"),
                event.get("desc"),
                language=language,
            )

            rows.append(
                {
                    "period": period_num,
                    "game_clock": parse_iso_clock(event.get("clock")),
                    "video_timestamp": "",
                    "team": team_name,
                    "player_number": player_number,
                    "player_name": player_name,
                    "event_type": event_type,
                    "description": description,
                    "verified_status": "pending",
                }
            )

    df = pd.DataFrame(rows, columns=EVENT_COLUMNS) if rows else empty_events_df()

    match_info = {
        "fixture_id": clean_fid,
        "competition": (banner.get("competition") or {}).get("name") or "",
        "home_team": home_team,
        "away_team": away_team,
        "home_score": home_score,
        "away_score": away_score,
        "start_time_local": fixture_meta.get("startTimeLocal") or "",
        "venue": fixture_meta.get("venue") or "",
        "periods": [normalize_period(p.get("periodId")) for p in period_data],
        "teams": list(team_map.values()),
    }
    return df, match_info


# ---------------------------------------------------------------------------
# Fallback regex parser for copy-pasted Play-by-Play logs
# ---------------------------------------------------------------------------

PERIOD_HEADER_RE = re.compile(
    r"^(?:"
    r"(?:Q|P|PERIOD|ERÄ|NELJÄNNES)\s*\.?\s*(?P<q1>\d+)"
    r"|(?P<q2>\d+)\.?\s*(?:ERÄ|NELJÄNNES|PERIOD|QUARTER)"
    r"|(?:OT|JE|JATKOAIKA|OVERTIME)\s*(?P<ot>\d*)"
    r")\b",
    re.IGNORECASE,
)

CLOCK_SEARCH_RE = re.compile(r"\b(?P<clock>\d{1,2}:\d{2})(?:\.\d+)?\b")
SCORE_TOKEN_RE = re.compile(r"\b\d{1,3}\s*[-–]\s*\d{1,3}\b")

# Match player formats such as:
#   "#9 Elsa Jussila", "66 Enni Maajaakkola", "Elsa Jussila (#9)", "Elsa Jussila (9)"
PLAYER_HASH_FIRST_RE = re.compile(
    r"#(?P<num>\d{1,3})\s+(?P<name>[A-ZÅÄÖa-zåäö][A-ZÅÄÖa-zåäö\-']+(?:\s+[A-ZÅÄÖa-zåäö\-']+){0,2})"
)
PLAYER_NUM_FIRST_RE = re.compile(
    r"(?:^|[\t|,;:]\s*|\s)(?P<num>\d{1,2})\s+(?P<name>[A-ZÅÄÖ][A-Za-zÅÄÖåäö\-']+(?:\s+[A-ZÅÄÖa-zåäö\-']+){1,2})"
)
PLAYER_PAREN_NUM_RE = re.compile(
    r"(?P<name>[A-ZÅÄÖa-zåäö][A-ZÅÄÖa-zåäö\-']+(?:\s+[A-ZÅÄÖa-zåäö\-']+){1,2})\s*\(#?(?P<num>\d{1,3})\)"
)

EVENT_KEYWORD_RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "shot",
        re.compile(
            r"\b(?:2pt|3pt|2p|3p|layup|jump\s*shot|dunk|floater|hook|free\s*throw|"
            r"freethrow|vapaaheitto|heitto|kori|donkki|tippaus|pelitilanneheitto)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "rebound",
        re.compile(
            r"\b(?:rebound|levypallo|hyökkäyslevypallo|puolustuslevypallo|reb)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "assist",
        re.compile(r"\b(?:assist|syöttö|korisyöttö|ast)\b", re.IGNORECASE),
    ),
    (
        "steal",
        re.compile(r"\b(?:steal|riisto|stl)\b", re.IGNORECASE),
    ),
    (
        "turnover",
        re.compile(
            r"\b(?:turnover|menetys|pallonmenetys|harhasyöttö|askelvirhe|kaksoiskuljetus|to)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "foul",
        re.compile(
            r"\b(?:foul|virhe|henkilökohtainen\s+virhe|tekninen\s+virhe|epäurheilijamainen)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "block",
        re.compile(r"\b(?:block|torjunta|blokki|blk)\b", re.IGNORECASE),
    ),
    (
        "substitution",
        re.compile(r"\b(?:substitution|vaihto|sisään|ulos)\b", re.IGNORECASE),
    ),
    (
        "timeout",
        re.compile(r"\b(?:time\s*out|aikalisä)\b", re.IGNORECASE),
    ),
    (
        "jump_ball",
        re.compile(r"\b(?:jump\s*ball|jumpball|kiistapallo|aloitusheitto)\b", re.IGNORECASE),
    ),
]


def classify_text_event(text: str) -> str:
    """Classify a free-text play-by-play description into a canonical event type."""
    for event_type, pattern in EVENT_KEYWORD_RULES:
        if pattern.search(text):
            return event_type
    return "other"


def _extract_period_from_line(line: str) -> int | None:
    """Return period integer if the line is a period header, otherwise None."""
    match = PERIOD_HEADER_RE.match(line.strip())
    if not match:
        return None
    if match.group("q1"):
        return int(match.group("q1"))
    if match.group("q2"):
        return int(match.group("q2"))
    ot_val = match.group("ot")
    return 4 + (int(ot_val) if ot_val else 1)


def _extract_player(text: str) -> tuple[str, str, str]:
    """Extract `(player_number, player_name, remaining_text)` from an event line."""
    for pattern in (PLAYER_HASH_FIRST_RE, PLAYER_PAREN_NUM_RE, PLAYER_NUM_FIRST_RE):
        match = pattern.search(text)
        if match:
            num = match.group("num").strip()
            name = " ".join(match.group("name").strip().split())
            # Guard against falsely matching action phrases like "2 pt" or "3 pt"
            if name.lower().startswith(("pt", "p ", "p.", "of ")):
                continue
            remainder = (text[: match.start()] + " " + text[match.end() :]).strip()
            return num, name, re.sub(r"\s+", " ", remainder)
    return "", "", text


def parse_pasted_pbp(
    raw_text: str,
    default_team: str = DEFAULT_TEAM_NAME,
    team_filter: str | None = DEFAULT_TEAM_NAME,
    include_non_action: bool = False,
    language: str = "en",
) -> pd.DataFrame:
    """Parse copy-pasted Play-by-Play text into the standardized event DataFrame.

    Handles both single-line tab/space-separated logs and multi-line blocks
    copied directly from Basket.fi / Sportradar Connect browser views.
    """
    if not raw_text or not raw_text.strip():
        return empty_events_df()

    lines = [line.strip() for line in raw_text.splitlines()]
    current_period = 1
    current_clock: str | None = None
    buffered_entries: list[tuple[int, str, str]] = []

    idx = 0
    while idx < len(lines):
        line = lines[idx]
        idx += 1
        if not line:
            continue

        # Check standalone period headers (e.g., "Q1", "2. erä", "Period 3", "OT1")
        if len(line) <= 35:
            header_period = _extract_period_from_line(line)
            if header_period is not None and not CLOCK_SEARCH_RE.search(line):
                current_period = header_period
                continue

        # Also support inline period prefix like "Q1 09:02 ..." or "1. erä 09:02 ..."
        inline_period = _extract_period_from_line(line)
        if inline_period is not None:
            current_period = inline_period
            line = PERIOD_HEADER_RE.sub("", line, count=1).strip(" -|:\t")

        clock_match = CLOCK_SEARCH_RE.search(line)
        if clock_match:
            clock_val = parse_iso_clock(clock_match.group("clock"))
            after_clock = (
                line[: clock_match.start()] + " " + line[clock_match.end() :]
            ).strip()
            after_clock = SCORE_TOKEN_RE.sub("", after_clock).strip(" -|:\t")

            if after_clock:
                buffered_entries.append((current_period, clock_val, after_clock))
                current_clock = clock_val
            else:
                # Multi-line copy-paste format: clock on its own line, event on next line(s)
                current_clock = clock_val
                collected: list[str] = []
                while idx < len(lines):
                    nxt = lines[idx]
                    if not nxt:
                        idx += 1
                        if collected:
                            break
                        continue
                    if CLOCK_SEARCH_RE.search(nxt) or (
                        len(nxt) <= 35 and _extract_period_from_line(nxt) is not None
                    ):
                        break
                    if SCORE_TOKEN_RE.fullmatch(nxt):
                        idx += 1
                        continue
                    collected.append(nxt)
                    idx += 1
                    if len(collected) >= 3:
                        break
                if collected:
                    buffered_entries.append(
                        (current_period, clock_val, " ".join(collected))
                    )
        elif current_clock is not None and not SCORE_TOKEN_RE.fullmatch(line):
            # Continuation event sharing the same timestamp
            buffered_entries.append((current_period, current_clock, line))

    if not buffered_entries:
        raise ValueError(
            "No play-by-play rows with a game clock (MM:SS) were found."
        )

    rows: list[dict[str, Any]] = []
    team_needle = (team_filter or "").strip().lower()
    default_team_lower = default_team.strip().lower()

    # Track whether explicit team names appear anywhere in the pasted text
    any_explicit_team = any(
        default_team_lower in entry_text.lower() for _, _, entry_text in buffered_entries
    )
    recognized_entries = 0

    for period_num, clock_val, entry_text in buffered_entries:
        cleaned = re.sub(r"\s+", " ", entry_text).strip()
        if not cleaned:
            continue

        # Detect team name if present in the entry
        detected_team = ""
        if default_team_lower and default_team_lower in cleaned.lower():
            detected_team = default_team
            cleaned = re.sub(
                re.escape(default_team), "", cleaned, flags=re.IGNORECASE
            ).strip(" -|:,;\t")
        elif not any_explicit_team:
            # When the browser view omitted team labels, attribute to default_team
            detected_team = default_team

        player_num, player_name, desc_remainder = _extract_player(cleaned)
        description = desc_remainder.strip(" -|:,;\t") or cleaned
        event_type = classify_text_event(description + " " + cleaned)

        if not include_non_action and event_type in {
            "substitution",
            "timeout",
            "jump_ball",
        }:
            continue

        # Reject free-form noise such as "12:34 something else": a row must
        # contain a recognized basketball action or an explicit player.
        if event_type == "other" and not player_num and not player_name:
            continue
        recognized_entries += 1

        if team_needle and any_explicit_team:
            if team_needle not in detected_team.lower():
                continue

        if not player_name:
            player_name = "Joukkue" if language == "fi" else "Team"

        rows.append(
            {
                "period": period_num,
                "game_clock": clock_val,
                "video_timestamp": "",
                "team": detected_team or default_team,
                "player_number": player_num,
                "player_name": player_name,
                "event_type": event_type,
                "description": description,
                "verified_status": "pending",
            }
        )

    if recognized_entries == 0:
        raise ValueError("No recognized play-by-play events were found in the text.")
    return pd.DataFrame(rows, columns=EVENT_COLUMNS) if rows else empty_events_df()


def validate_events_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate an imported events table before normalizing its schema.

    Raises ValueError when any canonical `EVENT_COLUMNS` column is missing or
    when the table has no rows, so wrong-column CSV/JSON files are rejected
    instead of silently creating bogus event columns.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError("Imported events data is not a table.")
    missing = [col for col in EVENT_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required event columns: {', '.join(missing)}."
        )
    if df.empty:
        raise ValueError("No events found in the file.")
    return df


def ensure_event_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize a DataFrame to match `EVENT_COLUMNS`."""
    out = df.copy()
    for col in EVENT_COLUMNS:
        if col not in out.columns:
            out[col] = "pending" if col == "verified_status" else ""
    out["period"] = out["period"].apply(normalize_period)
    out["game_clock"] = out["game_clock"].astype(str).apply(parse_iso_clock)
    out["video_timestamp"] = out["video_timestamp"].fillna("").astype(str)
    out["team"] = out["team"].fillna("").astype(str)
    out["player_number"] = out["player_number"].fillna("").astype(str)
    out["player_name"] = out["player_name"].fillna("").astype(str)
    out["event_type"] = out["event_type"].fillna("other").astype(str)
    out["description"] = out["description"].fillna("").astype(str)
    out["verified_status"] = (
        out["verified_status"].replace("", "pending").fillna("pending").astype(str)
    )
    extra_cols = [c for c in out.columns if c not in EVENT_COLUMNS]
    return out[EVENT_COLUMNS + extra_cols]


def save_events_json(df: pd.DataFrame, file_path: str | Path) -> Path:
    """Save events DataFrame to a UTF-8 JSON file."""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean_df = ensure_event_schema(df)
    records = clean_df.to_dict(orient="records")
    path.write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return path


def save_events_csv(df: pd.DataFrame, file_path: str | Path) -> Path:
    """Save events DataFrame to a UTF-8 CSV file (with BOM for Excel compatibility)."""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean_df = ensure_event_schema(df)
    clean_df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def load_events_file(file_path: str | Path) -> pd.DataFrame:
    """Load events from a previously saved JSON or CSV file."""
    path = Path(file_path)
    suffix = path.suffix.lower()
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        return ensure_event_schema(validate_events_dataframe(pd.DataFrame(data)))
    if suffix == ".csv":
        return ensure_event_schema(
            validate_events_dataframe(pd.read_csv(path, dtype=str))
        )
    raise ValueError(f"Unsupported file format: {suffix}. Use .json or .csv.")
