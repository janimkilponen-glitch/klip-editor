"""Streamlit web application for Oulun NMKY basketball video analysis.

Workflow order:
1. Full-game YouTube cut (optional) — trim halftime/quarter breaks from raw video
2. Match data (Basket.fi / Paste) — ingest play-by-play events
3. Clock synchronization — map game clock to raw or trimmed video timestamps
4. Highlights & YouTube Chapters — export chapters and player highlight reels

Supports end-user selectable UI language (English default, Finnish optional)
via a sidebar segmented control synced with URL query parameters.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import webbrowser
import zlib
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.ai_coach import (
    AVAILABLE_COACH_MODELS,
    DEFAULT_GEMINI_COACH_MODEL,
    CoachPreset,
    GameFlowAnalysis,
    PeriodBoundary,
    StoppageInterval,
    build_coaching_prompt,
    build_condensed_game_clips,
    coaching_events_to_df,
    delete_gemini_file,
    downsample_video_for_ai,
    estimate_analysis_cost,
    find_reusable_optimized_video,
    get_model_badge,
    get_or_create_optimized_video,
    query_ai_coach,
    query_ai_game_flow,
    upload_video_to_gemini,
)
from src.analytics import event_id, player_summary, shot_chart_data
from src.file_browser import (
    browser_roots,
    list_directory,
    resolve_start_directory,
)
from src.i18n import (
    DEFAULT_LANGUAGE,
    LANGUAGE_LABELS,
    SUPPORTED_LANGUAGES,
    get_column_labels,
    get_event_type_labels,
    get_shot_result_labels,
    get_shot_zone_labels,
    get_stats_column_labels,
    language_from_query_value,
    normalize_language,
    t,
)
from src.scraper import (
    DEFAULT_DIVISION_URL,
    DEFAULT_TEAM_NAME,
    PRIMARY_EVENT_TYPES,
    empty_events_df,
    ensure_event_schema,
    fetch_division_matches,
    fetch_play_by_play,
    load_events_file,
    parse_pasted_pbp,
    resolve_match_to_fixture,
    save_events_csv,
    save_events_json,
    validate_events_dataframe,
)
from src.project import ProjectState, apply_state, collect_state, load_project, save_project
from src.runtime_config import (
    data_dir,
    output_dir as configured_output_dir,
    output_dir_override,
    videos_dir,
    youtube_upload_enabled,
)
from src.session_store import (
    clear_youtube_token,
    load_autosave,
    load_settings,
    load_youtube_token,
    persistence_enabled,
    save_autosave,
    save_settings,
    save_youtube_token,
)
from src.sync import build_sync_configs, format_hms, parse_hms, synchronize_events
from src.vision_sync import (
    ScoreboardCrop,
    VisionRateLimitError,
    VisionSyncError,
    build_crop_filter,
    observation_to_dict,
    proposal_from_dict,
    proposal_to_dict,
    propose_sync_checkpoints,
    resolve_api_key,
    scan_video_for_clocks,
)
from src.video_processor import (
    ClipSpec,
    build_clip_specs,
    build_full_game_clips,
    build_full_game_filename,
    build_highlight_filename,
    check_ffmpeg,
    compute_trimmed_period_anchors,
    create_highlight_reel,
    extract_thumbnail,
    generate_full_game_youtube_chapters,
    generate_youtube_chapters,
    probe_video,
    sanitize_filename,
)
from src.youtube_upload import (
    YouTubeError,
    default_youtube_description,
    default_youtube_title,
    ensure_valid_access_token,
    exchange_code_for_tokens,
    fetch_channel_info,
    has_oauth_credentials,
    metadata_errors,
    resolve_oauth_client,
    revoke_token,
    start_loopback_auth_session,
    upload_video_youtube,
)

DATA_DIR = data_dir()
DATA_DIR.mkdir(parents=True, exist_ok=True)


def _video_path_placeholder(lang: str) -> str:
    """Placeholder for video path inputs, reflecting a configured server folder."""
    base = videos_dir()
    if base is not None:
        return str(base / "2026-09-26_Oulun_NMKY_vs_Kouvot.mp4")
    return t("video_path_placeholder", lang)


def _output_dir_placeholder(lang: str) -> str:
    """Placeholder for output folder inputs, reflecting a configured server folder."""
    override = output_dir_override()
    if override is not None:
        return str(override)
    return t("output_dir_placeholder", lang)


@st.cache_data(ttl=3600)
def cached_ffmpeg_check() -> tuple[bool, str]:
    """Cache the FFmpeg `-version` subprocess call for one hour."""
    return check_ffmpeg()


@st.cache_data(ttl=3600, max_entries=100, show_spinner=False)
def cached_thumbnail(
    video_path: str,
    at_sec: float,
    cache_dir: str,
    source_mtime: float,
    crop_filter: str | None = None,
) -> str:
    """Create (once) and return the path of a clip thumbnail image.

    `source_mtime` is part of the key so replacing a file at the same path does
    not keep serving stale frames from an earlier recording.
    """
    crop_tag = (
        f"_{zlib.crc32(crop_filter.encode('utf-8')) & 0xFFFFFFFF:08x}"
        if crop_filter
        else ""
    )
    destination = Path(cache_dir) / (
        f"thumb_{sanitize_filename(Path(video_path).stem)}"
        f"_{int(max(0.0, at_sec))}_{int(max(0.0, source_mtime) * 1000)}{crop_tag}.jpg"
    )
    if not destination.is_file():
        extract_thumbnail(
            video_path, at_sec, destination, crop_filter=crop_filter
        )
    return str(destination)

SOURCE_MODES: tuple[str, ...] = ("division", "match_url", "paste", "file", "ai_coach")
PERIOD_NUMBERS: tuple[int, ...] = (1, 2, 3, 4, 5, 6)

# UI-only session keys that are NOT part of ProjectState but should survive a
# browser refresh via the local autosave file. API keys are handled separately
# (opt-in local settings) and never appear in this list.
AUTOSAVE_EXTRA_KEYS: tuple[str, ...] = (
    # Tab 1 — full-game cut, AI game-flow & export settings
    "fg_video_meta",
    "fg_video_status_msg",
    "fg_ai_pre_tipoff",
    "fg_ai_pre_tipoff_in",
    "fg_ai_cut_timeouts",
    "fg_ai_cut_timeouts_in",
    "fg_ai_model",
    "fg_ai_model_select",
    "fg_ai_status_msg",
    "fg_phase1_completed",
    "fg_output_filename_in",
    "fg_toggle_include_events",
    "fg_toggle_stream_copy",
    "fg_forward_source",
    "fg_forward_auto_sync",
    "fg_handoff_msg",
    # Tab 1 — optional YouTube upload metadata (never credentials or tokens).
    # The *_saved keys mirror the text widgets into plain session keys so edits
    # survive runs where the card is hidden (e.g. temporary period validation
    # errors), because Streamlit drops widget state for unrendered widgets.
    "fg_youtube_title_in",
    "fg_youtube_description_in",
    "fg_youtube_title_saved",
    "fg_youtube_description_saved",
    "fg_youtube_title_manual",
    "fg_youtube_description_manual",
    "fg_auto_upload_youtube",
    "fg_youtube_last_upload",
    # Tab 2 — ingestion & AI coach options
    "source_mode",
    "ingest_only_nmky",
    "ingest_non_action",
    "division_url_input",
    "only_nmky_matches",
    "played_only_matches",
    "single_match_url_input",
    "selected_match_idx",
    "paste_pbp_area",
    "export_file_slug",
    "ai_coach_preset",
    "ai_coach_team",
    "ai_coach_team_input",
    "ai_coach_players",
    "ai_coach_players_input",
    "ai_coach_custom_query",
    "ai_coach_custom_input",
    "ai_coach_model",
    "ai_coach_model_select",
    "ai_coach_downsample",
    "ai_coach_downsample_check",
    # Tab 3 — sync & auto-sync options
    "clock_scale_in",
    "auto_sync_video_path_in",
    "auto_sync_preview_sec",
    "auto_sync_observations",
    "auto_sync_proposals",
    "auto_sync_status_msg",
    "sync_copy_msg",
    "sync_forward_source",
    "sync_forward_auto_sync",
    # Tab 4 — filters, preview & export settings
    "video_meta",
    "video_status_msg",
    "filter_players",
    "filter_event_types",
    "ingest_verified_only",
    "clip_pre_roll",
    "clip_post_roll",
    "clip_preview_toggle",
    "stats_expander",
    "toggle_shift_chapters",
    "toggle_include_intro",
    "toggle_merge_overlaps",
    "toggle_stream_copy",
    "output_filename_in",
    "output_filename_manual",
    "fg_output_filename_manual",
)

_HTML_LANG_JS = """
export default function(component) {
  const { data } = component;
  const lang = (data && data.lang) || 'en';
  try {
    const doc = (window.parent && window.parent.document) || document;
    doc.documentElement.setAttribute('lang', lang);
  } catch (err) {
    document.documentElement.setAttribute('lang', lang);
  }
}
"""

_HTML_LANG_COMPONENT = st.components.v2.component(
    "klip_html_lang_sync", html="<div></div>", js=_HTML_LANG_JS
)


def _sync_document_language(lang: str) -> None:
    """Keep the page's `<html lang>` attribute in sync with the UI language."""
    try:
        _HTML_LANG_COMPONENT(
            key="html_lang_sync", data={"lang": lang}, default={}
        )
    except Exception:
        pass


def _game_flow_to_serializable(flow: Any) -> dict[str, Any] | None:
    """Serialize a GameFlowAnalysis (or plain dict) for local autosave."""
    if isinstance(flow, GameFlowAnalysis):
        return flow.to_dict()
    if isinstance(flow, dict):
        return flow
    return None


def _game_flow_from_serializable(raw: Any) -> GameFlowAnalysis | None:
    """Rebuild a GameFlowAnalysis from the autosave JSON structure."""
    if not isinstance(raw, dict):
        return None
    periods: list[PeriodBoundary] = []
    for item in raw.get("periods") or []:
        if not isinstance(item, dict):
            continue
        try:
            periods.append(
                PeriodBoundary(
                    period=int(item.get("period") or 0),
                    start_timestamp=str(item.get("start_timestamp") or ""),
                    end_timestamp=str(item.get("end_timestamp") or ""),
                )
            )
        except (TypeError, ValueError):
            continue
    stoppages: list[StoppageInterval] = []
    for item in raw.get("stoppages") or []:
        if not isinstance(item, dict):
            continue
        raw_period = item.get("period")
        try:
            period = int(raw_period) if raw_period is not None else None
        except (TypeError, ValueError):
            period = None
        stoppages.append(
            StoppageInterval(
                stoppage_type=str(item.get("stoppage_type") or ""),
                start_timestamp=str(item.get("start_timestamp") or ""),
                end_timestamp=str(item.get("end_timestamp") or ""),
                period=period,
                description=str(item.get("description") or ""),
            )
        )
    tipoff = str(raw.get("tipoff_timestamp") or "")
    if not (tipoff or periods or stoppages):
        return None
    return GameFlowAnalysis(
        tipoff_timestamp=tipoff, periods=periods, stoppages=stoppages
    )


def _collect_autosave_extras() -> dict[str, Any]:
    """Return JSON-safe UI extras for the autosave file (never API keys)."""
    extras: dict[str, Any] = {}
    for key in AUTOSAVE_EXTRA_KEYS:
        if "api_key" in key.lower() or key not in st.session_state:
            continue
        value = st.session_state[key]
        if key == "fg_game_flow":
            value = _game_flow_to_serializable(value)
        try:
            json.dumps(value)
        except (TypeError, ValueError):
            continue
        extras[key] = value
    return extras


def _restore_session_snapshot() -> None:
    """Restore the previous local autosave once when a new browser session starts."""
    payload = load_autosave()
    if not payload:
        return
    project_payload = payload.get("project")
    if not isinstance(project_payload, dict):
        return
    try:
        project = ProjectState.from_dict(project_payload)
    except (ValueError, TypeError, KeyError):
        return
    apply_state(st.session_state, project)

    extras = payload.get("extras")
    if isinstance(extras, dict):
        for key in AUTOSAVE_EXTRA_KEYS:
            if key not in extras or "api_key" in key.lower():
                continue
            value = extras[key]
            if key == "fg_game_flow":
                flow = _game_flow_from_serializable(value)
                if flow is not None:
                    st.session_state["fg_game_flow"] = flow
                continue
            if value is None or isinstance(value, (str, int, float, bool, list, dict)):
                st.session_state[key] = value

    saved_at = str(payload.get("saved_at") or "")
    if saved_at:
        st.session_state["session_restored_at"] = saved_at


def _snapshot_initial_api_keys() -> None:
    """Remember API key inputs at the start of a script run for change detection."""
    st.session_state["_run_initial_api_keys"] = [
        str(st.session_state.get("gemini_api_key") or ""),
        str(st.session_state.get("ai_coach_api_key") or ""),
        str(st.session_state.get("auto_sync_api_key") or ""),
    ]


def _effective_api_key_for_persistence() -> str:
    """Return the API key the user most recently entered in any widget."""
    current = [
        str(st.session_state.get("gemini_api_key") or ""),
        str(st.session_state.get("ai_coach_api_key") or ""),
        str(st.session_state.get("auto_sync_api_key") or ""),
    ]
    initial = st.session_state.get("_run_initial_api_keys")
    if not isinstance(initial, (list, tuple)) or len(initial) != 3:
        return current[0] or current[1] or current[2]
    initial_list = [str(value or "") for value in initial]
    if current == initial_list:
        return current[0] or current[1] or current[2]
    # Sidebar and Tab 1 key inputs update all three session keys in lockstep.
    if current[0] == current[1] == current[2]:
        return current[0]
    # Tab 2 writes only `ai_coach_api_key`; Tab 3 writes only `auto_sync_api_key`.
    # `gemini_api_key` is checked last because the sidebar writes all three.
    for index in (1, 2, 0):
        if current[index] != initial_list[index]:
            return current[index]
    return current[0] or current[1] or current[2]


def _persist_session_snapshot() -> None:
    """Autosave the working session and (optionally) the remembered API key."""
    if not persistence_enabled():
        return
    remember = bool(st.session_state.get("remember_api_key", True))
    active_key = _effective_api_key_for_persistence()
    if youtube_upload_enabled():
        save_settings(
            remember,
            active_key if remember else "",
            remember_youtube_client=bool(
                st.session_state.get("remember_youtube_client", True)
            ),
            youtube_client_id=str(st.session_state.get("youtube_client_id") or ""),
            youtube_client_secret=str(
                st.session_state.get("youtube_client_secret") or ""
            ),
        )
        # The YouTube refresh token is opt-in local device storage only; it is
        # never part of the autosave snapshot or project manifest.
        youtube_auth = st.session_state.get("youtube_auth")
        if bool(st.session_state.get("youtube_stay_connected", True)):
            if isinstance(youtube_auth, dict) and (
                youtube_auth.get("refresh_token") or youtube_auth.get("access_token")
            ):
                save_youtube_token(youtube_auth)
        else:
            clear_youtube_token()
    else:
        # Upload is disabled in this deployment: keep the API-key preference
        # only and leave any previously saved YouTube client values untouched.
        save_settings(remember, active_key if remember else "")
    try:
        project = collect_state(st.session_state).to_dict()
    except Exception:
        project = ProjectState().to_dict()
    save_autosave(project, _collect_autosave_extras())


def init_session_state() -> None:
    """Initialize Streamlit session state keys on first run."""
    default_out = str(configured_output_dir())
    persistence_on = persistence_enabled()
    youtube_enabled = youtube_upload_enabled()
    settings = (
        load_settings()
        if persistence_on
        else {
            "remember_api_key": True,
            "api_key": "",
            "remember_youtube_client": True,
            "youtube_client_id": "",
            "youtube_client_secret": "",
        }
    )
    saved_api_key = (
        str(settings.get("api_key") or "").strip()
        if settings.get("remember_api_key", True)
        else ""
    )
    default_api_key = saved_api_key or os.environ.get("GEMINI_API_KEY", "")
    defaults: dict[str, Any] = {
        "division_url": DEFAULT_DIVISION_URL,
        "division_matches": [],
        "events_df": empty_events_df(),
        "raw_events_df": empty_events_df(),
        "match_info": {},
        # Tab 1 (Full-game cut) state
        "fg_video_path_in": "",
        "fg_video_meta": None,
        "fg_video_status_msg": None,
        "fg_output_dir_in": default_out,
        "fg_pre_pad": 3.0,
        "fg_post_pad": 5.0,
        "full_game_output_path": "",
        "fg_handoff_msg": None,
        "fg_game_flow": None,
        "fg_ai_pre_tipoff": 15.0,
        "fg_ai_pre_tipoff_in": 15.0,
        "fg_ai_cut_timeouts": True,
        "fg_ai_status_msg": None,
        # Optional Phase 1 YouTube upload (always unlisted). Credentials and
        # tokens live only in session state + opt-in local files, never autosave.
        # Deployments with upload disabled (the Unraid image by default) do not
        # load or expose YouTube credentials at all.
        "youtube_auth": (
            load_youtube_token() if (persistence_on and youtube_enabled) else None
        ),
        "youtube_stay_connected": True,
        "remember_youtube_client": (
            bool(settings.get("remember_youtube_client", True))
            if youtube_enabled
            else False
        ),
        "youtube_client_id": (
            str(settings.get("youtube_client_id") or "") if youtube_enabled else ""
        ),
        "youtube_client_secret": (
            str(settings.get("youtube_client_secret") or "") if youtube_enabled else ""
        ),
        "youtube_status_msg": None,
        "youtube_cancel_event": threading.Event(),
        "youtube_upload_active": False,
        "fg_youtube_title_in": "",
        "fg_youtube_description_in": "",
        "fg_youtube_title_saved": "",
        "fg_youtube_description_saved": "",
        "fg_youtube_title_manual": False,
        "fg_youtube_description_manual": False,
        "fg_auto_upload_youtube": False,
        "fg_youtube_last_upload": None,
        "_yt_pending_auth": None,
        # Tab 3 (Clock synchronization) state
        "clock_scale": 1.0,
        "sync_copy_msg": None,
        "sync_footage_source": "",
        # Tab 4 (Highlights & Chapters) state
        "video_path_in": "",
        "video_meta": None,
        "video_status_msg": None,
        "output_dir_in": default_out,
        # Project manifest state
        "project_dir_in": "",
        "project_status_msg": None,
        # Local persistence / API key settings (key is opt-in and never in project JSON)
        "remember_api_key": bool(settings.get("remember_api_key", True)),
        "session_restored_at": "",
        "output_filename_in": "",
        "output_filename_manual": False,
        "fg_output_filename_in": "",
        "fg_output_filename_manual": False,
        "_browser_open": False,
        "_last_lang_synced_to_url": None,
        # Automatic scoreboard clock sync state
        "gemini_api_key": default_api_key,
        "auto_sync_api_key": default_api_key,
        "auto_sync_crop_x": 0.0,
        "auto_sync_crop_y": 0.0,
        "auto_sync_crop_w": 1.0,
        "auto_sync_crop_h": 0.25,
        "auto_sync_interval": 30,
        "auto_sync_period_count": 4,
        "auto_sync_preview_sec": 300.0,
        "auto_sync_video_path_in": "",
        "auto_sync_observations": [],
        "auto_sync_proposals": [],
        "auto_sync_status_msg": None,
        # AI Smart Coach state
        "ai_coach_api_key": default_api_key,
        "ai_coach_preset": "tactical_pnr",
        "ai_coach_model": DEFAULT_GEMINI_COACH_MODEL,
        "ai_coach_team": DEFAULT_TEAM_NAME,
        "ai_coach_players": "3, 8",
        "ai_coach_custom_query": "",
        "ai_coach_downsample": True,
        "ai_coach_status_msg": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    # Initialize independent Tab 1 (raw full-game) and Tab 3 (sync) period widget keys
    for period in PERIOD_NUMBERS:
        st.session_state.setdefault(f"fg_p{period}_start_in", "")
        st.session_state.setdefault(f"fg_p{period}_end_in", "")
        st.session_state.setdefault(
            f"sync_p{period}_start_in", "00:00:00" if period == 1 else ""
        )
        st.session_state.setdefault(f"sync_p{period}_end_in", "")
        for checkpoint_index in range(1, 4):
            st.session_state.setdefault(
                f"checkpoint_p{period}_{checkpoint_index}_clock", ""
            )
            st.session_state.setdefault(
                f"checkpoint_p{period}_{checkpoint_index}_video", ""
            )
    st.session_state.setdefault("timestamp_overrides", {})
    st.session_state.setdefault("render_cancel_event", threading.Event())
    st.session_state.setdefault("auto_sync_cancel_event", threading.Event())

    # Restore the previous session once per new browser session (e.g. after F5).
    if not st.session_state.get("_session_bootstrapped"):
        st.session_state["_session_bootstrapped"] = True
        if persistence_on:
            _restore_session_snapshot()
    _snapshot_initial_api_keys()


def _sync_auto_filename(key: str, manual_key: str, default_value: str) -> None:
    """Seed a filename text input, refreshing stale auto-generated names.

    If the user has not manually edited the field (or restored a legacy session
    without the manual flag), the freshly computed default replaces any stored
    value so the filename follows the current filters/match.
    """
    if not bool(st.session_state.get(manual_key, False)):
        st.session_state[key] = default_value


def _mark_filename_manual(
    key: str, manual_key: str, auto_value_key: str
) -> None:
    """`on_change` callback recording whether the user edited a filename."""
    current = str(st.session_state.get(key) or "").strip()
    auto_value = str(st.session_state.get(auto_value_key) or "").strip()
    st.session_state[manual_key] = bool(current and current != auto_value)


def _get_period_dict(prefix: str, boundary: str) -> dict[int, str]:
    """Read `{period: 'HH:MM:SS'}` from keyed period inputs for `fg` or `sync`."""
    return {
        p: str(st.session_state.get(f"{prefix}_p{p}_{boundary}_in") or "").strip()
        for p in PERIOD_NUMBERS
    }


def _collect_checkpoints() -> dict[int, list[tuple[str, str]]]:
    """Read up to three `(game clock, video timestamp)` pairs per period."""
    checkpoints: dict[int, list[tuple[str, str]]] = {}
    for period in PERIOD_NUMBERS:
        pairs: list[tuple[str, str]] = []
        for index in range(1, 4):
            clock = str(
                st.session_state.get(f"checkpoint_p{period}_{index}_clock") or ""
            ).strip()
            video = str(
                st.session_state.get(f"checkpoint_p{period}_{index}_video") or ""
            ).strip()
            if clock or video:
                pairs.append((clock, video))
        if pairs:
            checkpoints[period] = pairs
    return checkpoints


def _timestamp_overrides() -> dict[str, float]:
    """Return the manual per-event timestamp offsets from session state."""
    raw = st.session_state.get("timestamp_overrides") or {}
    return {str(key): float(value) for key, value in dict(raw).items()}


def _has_any_fg_timestamps() -> bool:
    """Return True if Tab 1 has at least one period start timestamp entered."""
    starts = _get_period_dict("fg", "start")
    return any(bool(starts[p]) for p in PERIOD_NUMBERS)


def _has_complete_fg_period() -> bool:
    """Return True if Tab 1 has at least one complete start+end period pair."""
    starts = _get_period_dict("fg", "start")
    ends = _get_period_dict("fg", "end")
    return any(bool(starts[p] and ends[p]) for p in PERIOD_NUMBERS)


def format_player_option(row: pd.Series, lang: str) -> str:
    """Build `#Number Player Name` label for player multiselect filters."""
    num = str(row.get("player_number") or "").strip()
    name = str(row.get("player_name") or "").strip() or t("team_player_fallback", lang)
    return f"#{num} {name}" if num else name


def apply_team_filter(
    df: pd.DataFrame, only_nmky: bool, team_name: str = DEFAULT_TEAM_NAME
) -> pd.DataFrame:
    """Filter an events DataFrame to the configured team if requested.

    Returns an empty DataFrame (with the original schema) when no event matches
    the team; it never falls back to showing all teams silently.
    """
    if df.empty or not only_nmky:
        return df.copy()
    needle = team_name.strip().lower()
    mask = df["team"].fillna("").str.lower().str.contains(needle, regex=False)
    return df[mask].reset_index(drop=True)


def build_default_match_slug(match_info: dict[str, Any]) -> str:
    """Create a filename-safe slug for saving match JSON/CSV files."""
    home = str(match_info.get("home_team") or "").strip()
    away = str(match_info.get("away_team") or "").strip()
    date_part = str(match_info.get("start_time_local") or "")[:10]
    if not date_part:
        date_part = datetime.now().strftime("%Y-%m-%d")
    if home and away:
        return sanitize_filename(f"{date_part}_{home}_vs_{away}")
    return sanitize_filename(f"{date_part}_oulun_nmky_match")


# ---------------------------------------------------------------------------
# Widget callbacks (run before widget instantiation on rerun)
# ---------------------------------------------------------------------------


def _probe_into_state(
    path_str: str, meta_key: str, status_key: str, lang: str
) -> bool:
    """Inspect `path_str` via ffprobe and store result in session state."""
    try:
        meta = probe_video(path_str)
        st.session_state[meta_key] = meta
        st.session_state[status_key] = (
            "success",
            t(
                "probe_ok",
                lang,
                duration=meta["duration_hms"],
                width=meta["width"],
                height=meta["height"],
                codec=meta["video_codec"],
                size_mb=meta["size_mb"],
            ),
        )
        return True
    except Exception as exc:
        st.session_state[meta_key] = None
        st.session_state[status_key] = ("error", t("probe_error", lang, error=exc))
        return False


def _handle_probe_video(
    path_key: str, meta_key: str, status_key: str, lang: str
) -> None:
    """Callback to inspect a video path input with ffprobe."""
    current_path = str(st.session_state.get(path_key) or "").strip()
    _probe_into_state(current_path, meta_key, status_key, lang)


def _open_file_browser(
    lang: str,
    kind: str,
    target: dict[str, Any],
    initial_path: str | None = None,
    title_key: str | None = None,
) -> None:
    """Open the in-app server-side file browser dialog."""
    fallback = None
    if kind == "video":
        # Container/LAN deployments point this at the recordings volume;
        # otherwise the picker keeps its original home-folder fallback.
        video_start = videos_dir()
        if video_start is not None:
            fallback = str(video_start)
    else:
        # Output pickers and project save/load start in the output folder
        # (``/output`` in the container image).
        fallback = str(configured_output_dir())
    default_titles = {
        "video": "browse_video_dialog_title",
        "folder": "browse_folder_dialog_title",
        "json": "project_load_dialog_title",
    }
    st.session_state["_browser_open"] = True
    st.session_state["_browser_kind"] = kind
    st.session_state["_browser_target"] = dict(target)
    st.session_state["_browser_title_key"] = title_key or default_titles.get(
        kind, "browse_video_dialog_title"
    )
    st.session_state["_browser_cwd"] = str(
        resolve_start_directory(initial_path, fallback)
    )
    st.session_state.pop("browser_path_input", None)
    st.session_state.pop("_browser_nav", None)


def _close_file_browser() -> None:
    """Close the in-app file browser dialog and clear its transient state."""
    st.session_state["_browser_open"] = False
    for key in (
        "_browser_kind",
        "_browser_target",
        "_browser_title_key",
        "_browser_cwd",
        "_browser_nav",
        "browser_path_input",
    ):
        st.session_state.pop(key, None)


def _apply_browser_file(path: str, lang: str) -> None:
    """Apply a clicked file from the browser dialog to the pending target."""
    target = dict(st.session_state.get("_browser_target") or {})
    kind = str(st.session_state.get("_browser_kind") or "video")
    if kind == "video":
        path_key = str(target.get("path_key") or "")
        meta_key = str(target.get("meta_key") or "")
        status_key = str(target.get("status_key") or "")
        if not path_key:
            return
        st.session_state[path_key] = path
        _probe_into_state(path, meta_key, status_key, lang)
    elif kind == "json":
        _load_project_from_path(path, lang)


def _apply_browser_folder(folder: str, lang: str) -> None:
    """Apply the selected folder from the browser dialog to the pending target."""
    target = dict(st.session_state.get("_browser_target") or {})
    if target.get("action") == "save_project":
        _save_project_to_dir(folder, lang)
        return
    dir_key = str(target.get("dir_key") or "")
    if dir_key:
        st.session_state[dir_key] = folder


def _browser_dialog_body(lang: str) -> None:
    """Render the modal folder/file picker contents."""
    target = dict(st.session_state.get("_browser_target") or {})
    kind = str(st.session_state.get("_browser_kind") or "video")
    cwd = str(
        st.session_state.get("_browser_cwd")
        or resolve_start_directory(None, None)
    )
    pending_nav = st.session_state.pop("_browser_nav", None)
    if pending_nav is not None:
        st.session_state["browser_path_input"] = pending_nav
    elif "browser_path_input" not in st.session_state:
        st.session_state["browser_path_input"] = cwd
    st.caption(t("file_browser_hint", lang))

    roots = browser_roots()
    if roots:
        st.caption(t("file_browser_roots_label", lang))
        root_cols = st.columns(min(len(roots), 6))
        for idx, root in enumerate(roots[:6]):
            if root_cols[idx].button(
                root["label"],
                key=f"browser_root_{idx}",
                width="stretch",
            ):
                st.session_state["_browser_cwd"] = root["path"]
                st.session_state["_browser_nav"] = root["path"]
                st.rerun()

    try:
        listing = list_directory(cwd, kind)
    except Exception as exc:
        st.error(t("file_browser_error", lang, error=exc))
        listing = None

    if listing is not None:
        parent = listing["parent"]
        nav1, nav2, nav3 = st.columns([5, 1, 1], vertical_alignment="bottom")
        with nav1:
            path_input = st.text_input(
                t("file_browser_path_label", lang), key="browser_path_input"
            )
        with nav2:
            go_clicked = st.button(
                t("file_browser_go", lang),
                key="browser_go_btn",
                width="stretch",
            )
        with nav3:
            up_clicked = st.button(
                t("file_browser_parent", lang),
                icon=":material/arrow_upward:",
                key="browser_parent_btn",
                width="stretch",
                disabled=not parent,
            )

        if go_clicked:
            new_path = resolve_start_directory(str(path_input or "").strip() or cwd, cwd)
            st.session_state["_browser_cwd"] = str(new_path)
            st.session_state["_browser_nav"] = str(new_path)
            st.rerun()
        if up_clicked and parent:
            st.session_state["_browser_cwd"] = parent
            st.session_state["_browser_nav"] = parent
            st.rerun()

        with st.container(height=320, border=True):
            if not listing["dirs"] and not listing["files"]:
                st.caption(t("file_browser_empty", lang))
            for idx, entry in enumerate(listing["dirs"]):
                if st.button(
                    f":material/folder: {entry['name']}",
                    key=f"browser_dir_{idx}",
                    width="stretch",
                ):
                    st.session_state["_browser_cwd"] = entry["path"]
                    st.session_state["_browser_nav"] = entry["path"]
                    st.rerun()
            for idx, entry in enumerate(listing["files"]):
                icon = (
                    ":material/description:"
                    if kind == "json"
                    else ":material/movie:"
                )
                if st.button(
                    f"{icon} {entry['name']}",
                    key=f"browser_file_{idx}",
                    width="stretch",
                ):
                    _apply_browser_file(entry["path"], lang)
                    _close_file_browser()
                    st.rerun()

    action_cols = st.columns(2)
    with action_cols[0]:
        if kind == "folder":
            if st.button(
                t("file_browser_select_folder", lang),
                type="primary",
                icon=":material/check:",
                key="browser_select_folder_btn",
                width="stretch",
            ):
                selected = str(st.session_state.get("_browser_cwd") or cwd)
                _apply_browser_folder(selected, lang)
                _close_file_browser()
                st.rerun()
        else:
            if st.button(
                t("file_browser_cancel", lang),
                key="browser_cancel_btn",
                width="stretch",
            ):
                _close_file_browser()
                st.rerun()
    with action_cols[1]:
        if kind == "folder":
            if st.button(
                t("file_browser_cancel", lang),
                key="browser_cancel_btn",
                width="stretch",
            ):
                _close_file_browser()
                st.rerun()


def _render_file_browser(lang: str) -> None:
    """Mount the file browser modal when opened by a Browse button."""
    if not st.session_state.get("_browser_open"):
        return
    title_key = str(
        st.session_state.get("_browser_title_key") or "browse_video_dialog_title"
    )

    @st.dialog(
        t(title_key, lang),
        width="large",
        dismissible=True,
        on_dismiss=_close_file_browser,
    )
    def _dialog() -> None:
        _browser_dialog_body(lang)

    _dialog()


def _handle_browse_video(
    path_key: str, meta_key: str, status_key: str, lang: str
) -> None:
    """Callback to open the server-side video picker dialog."""
    _open_file_browser(
        lang,
        "video",
        {
            "path_key": path_key,
            "meta_key": meta_key,
            "status_key": status_key,
            "lang": lang,
        },
        initial_path=str(st.session_state.get(path_key) or ""),
        title_key="browse_video_dialog_title",
    )


def _handle_browse_output_dir(
    dir_key: str, status_key: str, lang: str
) -> None:
    """Callback to open the server-side folder picker for video output."""
    _open_file_browser(
        lang,
        "folder",
        {"dir_key": dir_key, "status_key": status_key, "lang": lang},
        initial_path=str(st.session_state.get(dir_key) or ""),
        title_key="browse_folder_dialog_title",
    )


def _save_project_to_dir(selected: str, lang: str) -> None:
    """Write the current project manifest into `selected`."""
    st.session_state["project_dir_in"] = selected
    try:
        slug = build_default_match_slug(st.session_state["match_info"])
        path = Path(selected) / f"{sanitize_filename(slug)}_project.json"
        saved = save_project(collect_state(st.session_state), path)
    except Exception as exc:
        st.session_state["project_status_msg"] = (
            "error",
            t("project_save_error", lang, error=exc),
        )
        return
    st.session_state["project_status_msg"] = (
        "success",
        t("project_saved", lang, path=str(saved)),
    )


def _handle_save_project(lang: str) -> None:
    """Callback to choose a folder and save the full editing session."""
    _open_file_browser(
        lang,
        "folder",
        {"action": "save_project", "lang": lang},
        initial_path=str(st.session_state.get("project_dir_in") or ""),
        title_key="project_save_dialog_title",
    )


def _load_project_from_path(selected: str, lang: str) -> None:
    """Restore a saved project manifest and re-synchronize its events."""
    st.session_state["project_dir_in"] = str(Path(selected).parent)
    try:
        project = load_project(selected)
        apply_state(st.session_state, project)
    except (ValueError, OSError) as exc:
        st.session_state["project_status_msg"] = (
            "error",
            t("project_load_error", lang, error=exc),
        )
        return

    st.session_state["output_filename_manual"] = False
    st.session_state["fg_output_filename_manual"] = False
    events_df: pd.DataFrame = st.session_state["events_df"]
    synced_count = 0
    if not events_df.empty:
        try:
            configs = build_sync_configs(
                period_starts=_get_period_dict("sync", "start"),
                period_ends=_get_period_dict("sync", "end"),
                clock_scale=float(st.session_state.get("clock_scale") or 1.0),
                checkpoints_by_period=_collect_checkpoints(),
            )
            if configs:
                synced_df = synchronize_events(
                    events_df, configs, overrides=_timestamp_overrides()
                )
                st.session_state["events_df"] = synced_df
                synced_count = int(
                    (synced_df["video_timestamp"].astype(str).str.strip() != "").sum()
                )
        except Exception as exc:
            st.session_state["project_status_msg"] = (
                "error",
                t("sync_error", lang, error=exc),
            )
            return

    st.session_state["project_status_msg"] = (
        "success",
        t("project_loaded", lang, count=len(events_df), synced=synced_count),
    )


def _handle_load_project(lang: str) -> None:
    """Callback to open the server-side project (.json) picker dialog."""
    _open_file_browser(
        lang,
        "json",
        {"lang": lang},
        initial_path=str(st.session_state.get("project_dir_in") or ""),
        title_key="project_load_dialog_title",
    )


def _handle_cancel_render() -> None:
    """Set the cancellation event shared with the active FFmpeg render."""
    event = st.session_state.get("render_cancel_event")
    if event is not None:
        event.set()


def _handle_cancel_auto_sync() -> None:
    """Set the cancellation event checked between frames during clock scan."""
    event = st.session_state.get("auto_sync_cancel_event")
    if event is not None:
        event.set()


def _meta_matches_path(meta: Any, path: str) -> bool:
    """Return True when stored video metadata belongs to `path`.

    Two different videos can share the same basename (e.g. a raw recording and
    its trimmed full-game output), so the stored `path` must also match.
    """
    if not isinstance(meta, dict) or not path:
        return False
    if str(meta.get("filename") or "") != Path(path).name:
        return False
    meta_path = str(meta.get("path") or "").strip()
    if not meta_path:
        return True
    try:
        return Path(meta_path) == Path(path)
    except (OSError, ValueError):
        return False


def _resolve_auto_sync_video() -> tuple[str, dict[str, Any] | None]:
    """Resolve the active video path and matching metadata for clock scanning."""
    explicit = str(st.session_state.get("auto_sync_video_path_in") or "").strip()
    video_in = str(st.session_state.get("video_path_in") or "").strip()
    fg_in = str(st.session_state.get("fg_video_path_in") or "").strip()
    fg_out = str(st.session_state.get("full_game_output_path") or "").strip()
    source = str(st.session_state.get("sync_footage_source") or "").strip()

    video_meta = st.session_state.get("video_meta")
    fg_meta = st.session_state.get("fg_video_meta")

    def _meta_for(path: str) -> dict[str, Any] | None:
        if not path:
            return None
        if path == video_in:
            return video_meta if _meta_matches_path(video_meta, path) else None
        if path == fg_in:
            return fg_meta if _meta_matches_path(fg_meta, path) else None
        return None

    if explicit:
        return explicit, _meta_for(explicit)
    if source == "trimmed":
        chosen = video_in or fg_out or fg_in
    elif source == "raw":
        chosen = fg_in or video_in
    else:
        chosen = video_in or fg_in or fg_out
    return chosen, _meta_for(chosen)


def _resolve_sidebar_video(lang: str) -> tuple[str, dict[str, Any] | None]:
    """Return the active video path/metadata shown in the sidebar.

    `video_path_in` (Tab 4 / AI Coach source) is primary. If the stored metadata
    is missing or belongs to a different file (e.g. after restoring an autosave),
    the file is probed lazily so the sidebar never shows another video's stats.
    """
    chosen, meta = _resolve_auto_sync_video()
    if not chosen:
        return "", None
    if _meta_matches_path(meta, chosen):
        return chosen, meta

    video_in = str(st.session_state.get("video_path_in") or "").strip()
    fg_in = str(st.session_state.get("fg_video_path_in") or "").strip()
    meta_key: str | None = None
    if chosen == video_in:
        meta_key = "video_meta"
    elif chosen == fg_in:
        meta_key = "fg_video_meta"

    if Path(chosen).is_file():
        try:
            probed = probe_video(chosen)
        except Exception:
            probed = None
        if probed is not None:
            if meta_key:
                st.session_state[meta_key] = probed
            return chosen, probed
    return chosen, None


def _handle_forward_from_fg(
    lang: str, source_widget_key: str, auto_sync_key: str, msg_key: str
) -> None:
    """Forward either trimmed or raw timestamps & video from Tab 1 to Tabs 3 & 4."""
    chosen_mode = st.session_state.get(source_widget_key) or "trimmed"
    starts = _get_period_dict("fg", "start")
    ends = _get_period_dict("fg", "end")

    if chosen_mode == "trimmed":
        fg_meta = st.session_state.get("fg_video_meta")
        vid_dur = fg_meta["duration_sec"] if fg_meta else None
        try:
            clips = build_full_game_clips(
                period_starts=starts,
                period_ends=ends,
                pre_padding=float(st.session_state.get("fg_pre_pad") or 0.0),
                post_padding=float(st.session_state.get("fg_post_pad") or 0.0),
                video_duration=vid_dur,
                language=lang,
            )
        except ValueError as exc:
            st.session_state[msg_key] = ("error", str(exc))
            return

        if not clips:
            st.session_state[msg_key] = (
                "warning",
                t("fg_trimmed_needs_start_end", lang),
            )
            return

        trimmed_starts, trimmed_ends = compute_trimmed_period_anchors(
            starts, ends, clips
        )
        for period in PERIOD_NUMBERS:
            st.session_state[f"sync_p{period}_start_in"] = trimmed_starts.get(
                period, ""
            )
            st.session_state[f"sync_p{period}_end_in"] = trimmed_ends.get(period, "")

        st.session_state["sync_footage_source"] = "trimmed"
        fg_out = str(st.session_state.get("full_game_output_path") or "").strip()
        if fg_out and Path(fg_out).is_file():
            st.session_state["video_path_in"] = fg_out
            _probe_into_state(fg_out, "video_meta", "video_status_msg", lang)
            level = "success"
            base_msg = t("fg_handoff_trimmed_done", lang)
        else:
            level = "info"
            base_msg = t("fg_handoff_trimmed_ts_only", lang)
    else:
        for period in PERIOD_NUMBERS:
            st.session_state[f"sync_p{period}_start_in"] = starts[period]
            st.session_state[f"sync_p{period}_end_in"] = ends[period]

        st.session_state["sync_footage_source"] = "raw"
        fg_raw = str(st.session_state.get("fg_video_path_in") or "").strip()
        if fg_raw:
            st.session_state["video_path_in"] = fg_raw
            if st.session_state.get("fg_video_meta"):
                st.session_state["video_meta"] = st.session_state["fg_video_meta"]
                st.session_state["video_status_msg"] = st.session_state.get(
                    "fg_video_status_msg"
                )
            elif Path(fg_raw).is_file():
                _probe_into_state(fg_raw, "video_meta", "video_status_msg", lang)
            level = "success"
            base_msg = t("fg_handoff_raw_done", lang)
        else:
            level = "success"
            base_msg = t("fg_handoff_raw_ts_only", lang)

    # Optionally re-synchronize loaded play-by-play events right away
    events_df: pd.DataFrame = st.session_state["events_df"]
    if st.session_state.get(auto_sync_key, True) and not events_df.empty:
        try:
            configs = build_sync_configs(
                period_starts=_get_period_dict("sync", "start"),
                period_ends=_get_period_dict("sync", "end"),
                clock_scale=float(st.session_state.get("clock_scale") or 1.0),
                checkpoints_by_period=_collect_checkpoints(),
            )
            if configs:
                synced_df = synchronize_events(
                    events_df, configs, overrides=_timestamp_overrides()
                )
                st.session_state["events_df"] = synced_df
                synced_count = int(
                    (synced_df["video_timestamp"].astype(str).str.strip() != "").sum()
                )
                base_msg += t(
                    "fg_handoff_synced_suffix",
                    lang,
                    synced=synced_count,
                    total=len(synced_df),
                )
        except Exception as exc:
            st.session_state[msg_key] = ("error", t("sync_error", lang, error=exc))
            return

    st.session_state[msg_key] = (level, base_msg)


def _render_forward_card(
    lang: str,
    title_key: str,
    button_key_label: str,
    source_widget_key: str,
    auto_sync_key: str,
    button_key: str,
    msg_key: str,
) -> None:
    """Render unified 'Forward from Trimmed vs Raw footage' control card."""
    source_labels = {
        "trimmed": t("fg_source_trimmed", lang),
        "raw": t("fg_source_raw", lang),
    }
    default_source = "trimmed" if _has_complete_fg_period() else "raw"

    with st.container(border=True):
        st.markdown(f"**{t(title_key, lang)}**")
        f_col1, f_col2 = st.columns([1.4, 1.4], vertical_alignment="bottom")
        with f_col1:
            st.segmented_control(
                t("fg_forward_source_label", lang),
                options=["trimmed", "raw"],
                default=default_source,
                format_func=lambda code: source_labels[code],
                key=source_widget_key,
                width="stretch",
            )
        with f_col2:
            st.button(
                t(button_key_label, lang),
                type="secondary",
                icon=":material/fast_forward:",
                width="stretch",
                on_click=_handle_forward_from_fg,
                args=(lang, source_widget_key, auto_sync_key, msg_key),
                key=button_key,
            )

        if not st.session_state["events_df"].empty:
            st.toggle(
                t("fg_forward_auto_sync", lang),
                value=True,
                key=auto_sync_key,
            )

        _render_alert(st.session_state.get(msg_key))


def _handle_use_fg_video_in_export(lang: str) -> None:
    """Switch Tab 4's source video to the full-game cut created in Tab 1."""
    fg_out = str(st.session_state.get("full_game_output_path") or "").strip()
    if not fg_out:
        return
    st.session_state["video_path_in"] = fg_out
    if _probe_into_state(fg_out, "video_meta", "video_status_msg", lang):
        st.session_state["video_status_msg"] = (
            "success",
            t("export_fg_video_applied", lang, filename=Path(fg_out).name),
        )


def _render_alert(msg: tuple[str, str] | None) -> None:
    """Display a `(level, text)` tuple stored in session state."""
    if not msg:
        return
    kind, text = msg
    if kind == "success":
        st.success(text)
    elif kind == "warning":
        st.warning(text)
    elif kind == "info":
        st.info(text)
    else:
        st.error(text)


# ---------------------------------------------------------------------------
# Sidebar & Tabs
# ---------------------------------------------------------------------------


def render_sidebar() -> tuple[str, bool, str]:
    """Render sidebar with language selector, FFmpeg status, and match summary."""
    ffmpeg_ok, ffmpeg_info = cached_ffmpeg_check()

    restore_lang = st.session_state.pop("_lang_pending_restore", None)
    if restore_lang in SUPPORTED_LANGUAGES:
        st.session_state["lang"] = restore_lang

    # Sync the language selector with `?lang=` manually so the URL always uses
    # stable codes (`en` / `fi`); legacy `?lang=Suomi` / `?lang=English` work too.
    url_lang = language_from_query_value(st.query_params.get("lang"))
    current_lang = normalize_language(st.session_state.get("lang"))
    last_synced = st.session_state.get("_last_lang_synced_to_url")
    if url_lang is not None and url_lang != current_lang and url_lang != last_synced:
        st.session_state["lang"] = url_lang
        current_lang = url_lang

    lang = current_lang
    with st.sidebar:
        with st.popover(
            t("settings_btn", lang),
            icon=":material/settings:",
            help=t(
                "settings_help" if youtube_upload_enabled() else "settings_help_no_youtube",
                lang,
            ),
        ):
            selected_lang = st.segmented_control(
                t("language_label", lang),
                options=list(SUPPORTED_LANGUAGES),
                default=DEFAULT_LANGUAGE,
                format_func=lambda code: LANGUAGE_LABELS[code],
                key="lang",
                width="stretch",
            )
            if selected_lang in SUPPORTED_LANGUAGES:
                lang = selected_lang
            else:
                lang = normalize_language(
                    st.session_state.get("_last_lang_synced_to_url") or DEFAULT_LANGUAGE
                )
                st.session_state["_lang_pending_restore"] = lang

            st.caption(t("language_change_hint", lang))
            st.divider()
            curr_key = (
                st.session_state.get("gemini_api_key")
                or st.session_state.get("ai_coach_api_key")
                or st.session_state.get("auto_sync_api_key")
                or ""
            )
            sidebar_key = st.text_input(
                t("ai_coach_api_key_label", lang),
                value=curr_key,
                type="password",
                help=t("ai_coach_api_key_help", lang),
                key="sidebar_gemini_key_input",
            )
            if sidebar_key != curr_key:
                st.session_state["gemini_api_key"] = sidebar_key
                st.session_state["ai_coach_api_key"] = sidebar_key
                st.session_state["auto_sync_api_key"] = sidebar_key
            st.checkbox(
                t("remember_api_key_label", lang),
                key="remember_api_key",
                help=t("remember_api_key_help", lang),
            )

            if youtube_upload_enabled():
                st.divider()
                st.markdown(f"**{t('yt_setup_expander', lang)}**")
                st.caption(t("yt_setup_instructions", lang))
                st.text_input(
                    t("yt_client_id_label", lang),
                    key="youtube_client_id",
                    placeholder="1234567890-abc.apps.googleusercontent.com",
                )
                st.text_input(
                    t("yt_client_secret_label", lang),
                    key="youtube_client_secret",
                    type="password",
                )
                st.checkbox(
                    t("yt_remember_client_label", lang),
                    value=bool(st.session_state.get("remember_youtube_client", True)),
                    key="yt_remember_client_chk",
                    on_change=_sync_youtube_remember_client,
                    help=t("yt_remember_client_help", lang),
                )
                if str(os.environ.get("YOUTUBE_CLIENT_ID") or "").strip() or str(
                    os.environ.get("YOUTUBE_CLIENT_SECRET") or ""
                ).strip():
                    st.caption(t("yt_setup_env_active", lang))

            st.divider()
            st.markdown(f"**{t('system_status', lang)}**")
            if ffmpeg_ok:
                st.success(t("ffmpeg_ok", lang))
                st.caption(ffmpeg_info)
            else:
                st.error(t("ffmpeg_missing", lang))
                st.caption(ffmpeg_info)

        if (
            st.query_params.get("lang") != lang
            or st.session_state.get("_last_lang_synced_to_url") != lang
        ):
            try:
                st.query_params["lang"] = lang
            except Exception:
                pass
            st.session_state["_last_lang_synced_to_url"] = lang
        _sync_document_language(lang)

        st.title(":material/sports_basketball: Oulun NMKY")
        st.caption(t("sidebar_subtitle", lang))
        if not ffmpeg_ok:
            st.error(t("ffmpeg_missing", lang))
        st.divider()

        st.subheader(t("active_match", lang))
        df: pd.DataFrame = st.session_state["events_df"]
        info: dict[str, Any] = st.session_state["match_info"]

        if info.get("home_team") or info.get("away_team"):
            score_txt = ""
            if info.get("home_score") != "" and info.get("away_score") != "":
                score_txt = f" ({info.get('home_score')}–{info.get('away_score')})"
            st.markdown(
                f"**{info.get('home_team', '')} – {info.get('away_team', '')}**{score_txt}"
            )
            if info.get("venue"):
                st.caption(t("venue_label", lang, venue=info["venue"]))
        else:
            st.caption(t("no_match_loaded", lang))

        total_events = len(df)
        synced_events = (
            int((df["video_timestamp"].astype(str).str.strip() != "").sum())
            if not df.empty
            else 0
        )
        col_a, col_b = st.columns(2)
        col_a.metric(t("metric_events", lang), total_events)
        col_b.metric(t("metric_synced", lang), synced_events)

        active_video, active_meta = _resolve_sidebar_video(lang)
        if active_video:
            st.divider()
            st.subheader(t("selected_video", lang))
            st.caption(
                t(
                    "video_file_caption",
                    lang,
                    filename=(active_meta or {}).get("filename")
                    or Path(active_video).name,
                )
            )
            st.caption(t("video_path_caption", lang, path=active_video))
            if active_meta:
                st.caption(
                    t(
                        "video_meta_caption",
                        lang,
                        duration=active_meta["duration_hms"],
                        width=active_meta["width"],
                        height=active_meta["height"],
                        codec=active_meta["video_codec"],
                        size_mb=active_meta["size_mb"],
                    )
                )

        st.divider()
        st.subheader(t("project_section", lang))
        with st.container(border=True):
            st.caption(t("project_caption", lang))
            save_col, load_col = st.columns(2, vertical_alignment="bottom")
            with save_col:
                st.button(
                    t("btn_save_project", lang),
                    icon=":material/save:",
                    width="stretch",
                    key="btn_save_project",
                    on_click=_handle_save_project,
                    args=(lang,),
                )
            with load_col:
                st.button(
                    t("btn_load_project", lang),
                    icon=":material/folder_open:",
                    width="stretch",
                    key="btn_load_project",
                    on_click=_handle_load_project,
                    args=(lang,),
                )
            if st.session_state.get("session_restored_at"):
                st.caption(
                    t(
                        "autosave_restored_caption",
                        lang,
                        time=str(st.session_state["session_restored_at"]).replace(
                            "T", " "
                        ),
                    )
                )
            _render_alert(st.session_state.get("project_status_msg"))

    return lang, ffmpeg_ok, ffmpeg_info


def _render_video_source_picker(
    lang: str,
    path_key: str,
    meta_key: str,
    status_key: str,
    browse_key: str,
    probe_key: str,
) -> str:
    """Render video path input + Browse + Inspect row."""
    v_col1, v_col2, v_col3 = st.columns([3.2, 0.9, 1.1], vertical_alignment="bottom")
    with v_col1:
        video_path_input = st.text_input(
            t("video_path_label", lang),
            placeholder=_video_path_placeholder(lang),
            key=path_key,
            persist_state="session",
        )
    with v_col2:
        st.button(
            t("btn_browse", lang),
            icon=":material/folder_open:",
            width="stretch",
            on_click=_handle_browse_video,
            args=(path_key, meta_key, status_key, lang),
            key=browse_key,
        )
    with v_col3:
        st.button(
            t("btn_probe_video", lang),
            icon=":material/video_file:",
            width="stretch",
            on_click=_handle_probe_video,
            args=(path_key, meta_key, status_key, lang),
            key=probe_key,
        )

    _render_alert(st.session_state.get(status_key))
    return video_path_input


# ---------------------------------------------------------------------------
# Optional Phase 1 YouTube upload (always unlisted)
# ---------------------------------------------------------------------------

_YT_METADATA_ERROR_KEYS: dict[str, str] = {
    "title_empty": "yt_meta_err_title_empty",
    "title_too_long": "yt_meta_err_title_too_long",
    "title_angle_brackets": "yt_meta_err_title_angle_brackets",
    "description_too_long": "yt_meta_err_description_too_long",
    "description_angle_brackets": "yt_meta_err_description_angle_brackets",
}


def _youtube_error_message(lang: str, exc: Exception) -> str:
    """Map a ``YouTubeError.code`` to a localized, user-facing message."""
    code = str(getattr(exc, "code", "") or "")
    if code == "config":
        return t("yt_error_config", lang)
    if code == "auth_denied":
        return t("yt_error_auth_denied", lang)
    if code == "auth_timeout":
        return t("yt_error_auth_timeout", lang)
    if code == "auth_state":
        return t("yt_error_auth_state", lang)
    if code == "auth_expired":
        return t("yt_error_auth_expired", lang)
    if code == "network":
        return t("yt_error_network", lang, error=exc)
    if code == "quota":
        return t("yt_error_quota", lang, error=exc)
    if code == "file_missing":
        return t("yt_error_file_missing", lang)
    if code == "upload_session_expired":
        return t("yt_error_session_expired", lang)
    if code.startswith("auth"):
        return t("yt_error_auth", lang, error=exc)
    return t("yt_upload_error", lang, error=exc)


def _sync_youtube_remember_client() -> None:
    """Mirror the 'remember client credentials' checkbox into plain session state.

    The plain ``remember_youtube_client`` key (not a widget key) is the source of
    truth used by persistence, so a temporary card hide can never reset the
    opt-out back to the saved default.
    """
    st.session_state["remember_youtube_client"] = bool(
        st.session_state.get("yt_remember_client_chk", True)
    )


def _sync_youtube_stay_connected() -> None:
    """Mirror the 'stay connected' checkbox into plain session state."""
    st.session_state["youtube_stay_connected"] = bool(
        st.session_state.get("yt_stay_connected_chk", True)
    )


def _sync_youtube_auto_upload() -> None:
    """Mirror the one-click 'upload after rendering' checkbox into plain state."""
    st.session_state["fg_auto_upload_youtube"] = bool(
        st.session_state.get("yt_auto_upload_chk", False)
    )


def _youtube_connected() -> bool:
    """Return True when the session holds a YouTube OAuth token."""
    auth = st.session_state.get("youtube_auth")
    return isinstance(auth, dict) and bool(
        auth.get("refresh_token") or auth.get("access_token")
    )


def _close_pending_youtube_auth() -> None:
    """Close and forget a pending manual-open loopback OAuth session."""
    pending = st.session_state.get("_yt_pending_auth")
    if pending is not None:
        try:
            pending.close()
        except Exception:
            pass
    st.session_state["_yt_pending_auth"] = None


def _finish_youtube_connect(lang: str, client: Any, session: Any) -> None:
    """Wait for the loopback callback, exchange the code and store the token."""
    try:
        with st.spinner(t("yt_spinner_waiting", lang)):
            code = session.wait_for_code(timeout=session.remaining())
        tokens = exchange_code_for_tokens(client, code, session.redirect_uri)
        auth: dict[str, Any] = {
            "refresh_token": str(tokens.get("refresh_token") or ""),
            "access_token": str(tokens.get("access_token") or ""),
            "expires_at": time.time() + float(tokens.get("expires_in") or 3600.0),
            "scope": str(tokens.get("scope") or ""),
            "channel_title": "",
            "channel_id": "",
        }
        if not auth["refresh_token"]:
            raise YouTubeError(
                "Google did not return a refresh token. Remove this app's access at "
                "https://myaccount.google.com/permissions and connect again.",
                code="auth_failed",
            )
        try:
            info = fetch_channel_info(auth["access_token"])
            auth["channel_title"] = str(info.get("title") or "")
            auth["channel_id"] = str(info.get("id") or "")
        except Exception:
            # The channel name is cosmetic; the upload scope still works without it.
            pass
        st.session_state["youtube_auth"] = auth
        st.session_state["_yt_pending_auth"] = None
        if auth["channel_title"]:
            st.session_state["youtube_status_msg"] = (
                "success",
                t("yt_connect_success", lang, channel=auth["channel_title"]),
            )
        else:
            st.session_state["youtube_status_msg"] = (
                "success",
                t("yt_connect_success_no_channel", lang),
            )
    except YouTubeError as exc:
        st.session_state["youtube_status_msg"] = (
            "error",
            _youtube_error_message(lang, exc),
        )
    except Exception as exc:
        st.session_state["youtube_status_msg"] = (
            "error",
            t("yt_upload_error", lang, error=exc),
        )
    finally:
        try:
            session.close()
        except Exception:
            pass
    # Persist right away: st.rerun() aborts this run before main()'s final save.
    try:
        _persist_session_snapshot()
    except Exception:
        pass
    st.rerun()


def _start_youtube_connect(lang: str) -> None:
    """Open Google sign-in in the system browser and listen on loopback.

    If the system browser cannot be opened automatically, the pending session is
    kept so the card can show a manual "Open Google sign-in" link + finish button.
    """
    _close_pending_youtube_auth()
    try:
        client = resolve_oauth_client(
            str(st.session_state.get("youtube_client_id") or ""),
            str(st.session_state.get("youtube_client_secret") or ""),
        )
        session = start_loopback_auth_session(client)
    except YouTubeError as exc:
        st.session_state["youtube_status_msg"] = (
            "error",
            _youtube_error_message(lang, exc),
        )
        return
    try:
        opened = bool(webbrowser.open(session.auth_url, new=2))
    except Exception:
        opened = False
    if not opened:
        st.session_state["_yt_pending_auth"] = session
        st.session_state["youtube_status_msg"] = (
            "info",
            t("yt_manual_open_hint", lang),
        )
        st.rerun()
    _finish_youtube_connect(lang, client, session)


def _handle_youtube_disconnect(lang: str) -> None:
    """Revoke the grant (best-effort), clear the session and delete the local token."""
    _close_pending_youtube_auth()
    auth = st.session_state.get("youtube_auth")
    if isinstance(auth, dict):
        token_to_revoke = str(
            auth.get("refresh_token") or auth.get("access_token") or ""
        ).strip()
        if token_to_revoke:
            try:
                revoke_token(token_to_revoke)
            except Exception:
                pass
    st.session_state["youtube_auth"] = None
    clear_youtube_token()
    st.session_state["youtube_status_msg"] = ("info", t("yt_disconnected", lang))


def _run_youtube_upload_flow(
    lang: str,
    file_path: Path,
    title: str,
    description: str,
    progress_bar: Any,
    status_placeholder: Any,
    cancel_event: threading.Event,
) -> None:
    """Refresh the token if needed and upload the rendered MP4 as unlisted.

    Outcome is stored in ``youtube_status_msg``; ``youtube_upload_active`` is
    cleared on normal completion but intentionally left True if Streamlit
    interrupts this run (cancel click / rerun), so ``_handle_cancel_upload`` can
    report the cancellation on the next run.
    """
    st.session_state["youtube_upload_active"] = True

    def on_progress(fraction: float, message: str) -> None:
        progress_bar.progress(min(1.0, max(0.0, float(fraction))), text=message)
        status_placeholder.caption(message)

    try:
        client = resolve_oauth_client(
            str(st.session_state.get("youtube_client_id") or ""),
            str(st.session_state.get("youtube_client_secret") or ""),
        )
        auth = ensure_valid_access_token(st.session_state.get("youtube_auth"), client)
        st.session_state["youtube_auth"] = auth
        if bool(st.session_state.get("youtube_stay_connected", True)):
            save_youtube_token(auth)
        result = upload_video_youtube(
            video_path=file_path,
            title=title,
            description=description,
            access_token=str(auth.get("access_token") or ""),
            progress_callback=on_progress,
            cancel_event=cancel_event,
            language=lang,
        )
    except YouTubeError as exc:
        code = str(exc.code)
        if code.startswith("auth"):
            st.session_state["youtube_auth"] = None
            clear_youtube_token()
        if code == "cancelled":
            st.session_state["youtube_status_msg"] = (
                "info",
                t("yt_upload_cancelled", lang),
            )
        else:
            st.session_state["youtube_status_msg"] = (
                "error",
                _youtube_error_message(lang, exc),
            )
    except Exception as exc:
        st.session_state["youtube_status_msg"] = (
            "error",
            t("yt_upload_error", lang, error=exc),
        )
    else:
        result = dict(result)
        result["uploaded_at"] = datetime.now().isoformat(timespec="seconds")
        st.session_state["youtube_status_msg"] = ("success", result)
        st.session_state["fg_youtube_last_upload"] = {
            "video_id": str(result.get("video_id") or ""),
            "url": str(result.get("url") or ""),
            "title": str(result.get("title") or ""),
            "uploaded_at": result["uploaded_at"],
            "privacy_status": str(result.get("privacy_status") or "unlisted"),
        }
    st.session_state["youtube_upload_active"] = False


def _maybe_auto_upload_youtube(
    lang: str,
    result_path: Path,
    default_title: str,
    default_description: str,
) -> None:
    """One-click render+upload: upload right after a successful render if opted in."""
    if not youtube_upload_enabled():
        return
    if not bool(st.session_state.get("fg_auto_upload_youtube", False)):
        return
    title = str(st.session_state.get("fg_youtube_title_in") or "").strip() or default_title
    description = str(st.session_state.get("fg_youtube_description_in") or "")
    if not description.strip():
        description = default_description
    if not (
        _youtube_connected()
        and has_oauth_credentials(
            str(st.session_state.get("youtube_client_id") or ""),
            str(st.session_state.get("youtube_client_secret") or ""),
        )
    ):
        st.session_state["youtube_status_msg"] = (
            "warning",
            t("yt_auto_upload_skipped_not_connected", lang),
        )
        return
    if metadata_errors(title, description):
        st.session_state["youtube_status_msg"] = (
            "warning",
            t("yt_auto_upload_skipped_invalid_metadata", lang),
        )
        return
    cancel_event = threading.Event()
    st.session_state["youtube_cancel_event"] = cancel_event
    progress_bar = st.progress(0.0, text=t("yt_progress_preparing", lang))
    status_placeholder = st.empty()
    _run_youtube_upload_flow(
        lang,
        result_path,
        title,
        description,
        progress_bar,
        status_placeholder,
        cancel_event,
    )


def _handle_cancel_upload(lang: str) -> None:
    """Cancel an in-flight YouTube upload between chunks (or note the interrupt)."""
    event = st.session_state.get("youtube_cancel_event")
    if event is not None:
        event.set()
    if bool(st.session_state.get("youtube_upload_active", False)):
        st.session_state["youtube_status_msg"] = ("info", t("yt_upload_cancelled", lang))
        st.session_state["youtube_upload_active"] = False


def _render_youtube_status(lang: str) -> None:
    """Render the latest YouTube connect/upload status or last-upload link."""
    status = st.session_state.get("youtube_status_msg")
    shown_upload_result = False
    if isinstance(status, (tuple, list)) and len(status) == 2:
        kind, payload = status
        if kind == "success" and isinstance(payload, dict):
            shown_upload_result = True
            st.success(
                t("yt_upload_success", lang, title=str(payload.get("title") or ""))
            )
            url = str(payload.get("url") or "").strip()
            studio_url = str(payload.get("studio_url") or "").strip()
            if url:
                links = [f"[{t('yt_video_link_label', lang)}]({url})"]
                if studio_url:
                    links.append(f"[{t('yt_studio_link_label', lang)}]({studio_url})")
                st.markdown(" · ".join(links))
            st.caption(t("yt_unlisted_reminder", lang))
        elif kind == "success":
            st.success(str(payload))
        elif kind == "error":
            st.error(str(payload))
        elif kind == "warning":
            st.warning(str(payload))
        elif kind == "info":
            st.info(str(payload))
    last_upload = st.session_state.get("fg_youtube_last_upload")
    if (
        not shown_upload_result
        and isinstance(last_upload, dict)
        and str(last_upload.get("url") or "").strip()
    ):
        st.caption(
            t(
                "yt_last_upload_caption",
                lang,
                title=str(last_upload.get("title") or ""),
                url=str(last_upload.get("url") or ""),
            )
        )


def _render_youtube_upload_section(
    lang: str,
    default_title: str,
    default_description: str,
) -> None:
    """Optional Phase 1 card: connect YouTube and upload the rendered MP4 unlisted."""
    # Any upload interrupted by an earlier rerun is no longer active on render.
    st.session_state["youtube_upload_active"] = False

    st.divider()
    st.subheader(f":material/smart_display: {t('yt_section_title', lang)}")
    st.caption(t("yt_section_caption", lang))

    ui_client_id = str(st.session_state.get("youtube_client_id") or "").strip()
    ui_client_secret = str(st.session_state.get("youtube_client_secret") or "").strip()
    creds_configured = has_oauth_credentials(ui_client_id, ui_client_secret)
    connected = _youtube_connected()

    if not creds_configured and not connected:
        st.caption(t("yt_setup_missing_hint", lang))

    _render_youtube_status(lang)

    if connected:
        auth = st.session_state.get("youtube_auth") or {}
        channel = (
            str(auth.get("channel_title") or "").strip()
            if isinstance(auth, dict)
            else ""
        )
        status_txt = (
            t("yt_connected_as", lang, channel=channel)
            if channel
            else t("yt_connected", lang)
        )
        conn_col1, conn_col2 = st.columns([3, 1], vertical_alignment="center")
        with conn_col1:
            st.success(f":material/check_circle: {status_txt}")
        with conn_col2:
            if st.button(
                t("yt_btn_disconnect", lang),
                icon=":material/logout:",
                width="stretch",
                key="yt_btn_disconnect",
            ):
                _handle_youtube_disconnect(lang)
                st.rerun()
        st.checkbox(
            t("yt_stay_connected_label", lang),
            value=bool(st.session_state.get("youtube_stay_connected", True)),
            key="yt_stay_connected_chk",
            on_change=_sync_youtube_stay_connected,
            help=t("yt_stay_connected_help", lang),
        )
    else:
        pending = st.session_state.get("_yt_pending_auth")
        if pending is not None:
            st.link_button(
                t("yt_btn_open_google_signin", lang),
                pending.auth_url,
                icon=":material/open_in_new:",
            )
            pend_col1, pend_col2 = st.columns(2)
            finish_clicked = pend_col1.button(
                t("yt_btn_finish_connect", lang),
                type="primary",
                width="stretch",
                key="yt_btn_finish_connect",
            )
            cancel_clicked = pend_col2.button(
                t("yt_btn_cancel_connect", lang),
                width="stretch",
                key="yt_btn_cancel_connect",
            )
            if finish_clicked:
                try:
                    client = resolve_oauth_client(
                        str(st.session_state.get("youtube_client_id") or ""),
                        str(st.session_state.get("youtube_client_secret") or ""),
                    )
                except YouTubeError as exc:
                    _close_pending_youtube_auth()
                    st.session_state["youtube_status_msg"] = (
                        "error",
                        _youtube_error_message(lang, exc),
                    )
                    st.rerun()
                _finish_youtube_connect(lang, client, pending)
            if cancel_clicked:
                _close_pending_youtube_auth()
                st.session_state["youtube_status_msg"] = None
                st.rerun()
        elif st.button(
            t("yt_btn_connect", lang),
            type="primary",
            icon=":material/link:",
            disabled=not creds_configured,
            key="yt_btn_connect",
        ):
            _start_youtube_connect(lang)

    # Editable metadata: follows the match/chapters until the user edits it.
    st.session_state["_fg_yt_title_auto"] = default_title
    st.session_state["_fg_yt_description_auto"] = default_description
    # Streamlit drops widget state for widgets that were not rendered on a run
    # (for example while period timestamps show a validation error and the card
    # is hidden). When the card returns, the widget can come back empty even
    # though the manual flag is set; re-seed manual edits from their plain
    # shadow keys so they are not lost. (A deliberately cleared field resets its
    # manual flag, so "manual + empty" only happens after such a reset.)
    for _meta_key, _manual_key, _saved_key in (
        ("fg_youtube_title_in", "fg_youtube_title_manual", "fg_youtube_title_saved"),
        (
            "fg_youtube_description_in",
            "fg_youtube_description_manual",
            "fg_youtube_description_saved",
        ),
    ):
        _saved_val = str(st.session_state.get(_saved_key) or "")
        if (
            bool(st.session_state.get(_manual_key, False))
            and not str(st.session_state.get(_meta_key) or "").strip()
            and _saved_val.strip()
        ):
            st.session_state[_meta_key] = _saved_val
    _sync_auto_filename("fg_youtube_title_in", "fg_youtube_title_manual", default_title)
    _sync_auto_filename(
        "fg_youtube_description_in",
        "fg_youtube_description_manual",
        default_description,
    )
    # Clamp restored values before creating capped widgets (never raise on load).
    title_value = str(st.session_state.get("fg_youtube_title_in") or "")
    if len(title_value) > 100:
        st.session_state["fg_youtube_title_in"] = title_value[:100]
    desc_value = str(st.session_state.get("fg_youtube_description_in") or "")
    if len(desc_value) > 5000:
        st.session_state["fg_youtube_description_in"] = desc_value[:5000]

    yt_title = st.text_input(
        t("yt_title_label", lang),
        key="fg_youtube_title_in",
        max_chars=100,
        on_change=_mark_filename_manual,
        args=("fg_youtube_title_in", "fg_youtube_title_manual", "_fg_yt_title_auto"),
    )
    yt_description = st.text_area(
        t("yt_description_label", lang),
        key="fg_youtube_description_in",
        height=220,
        max_chars=5000,
        on_change=_mark_filename_manual,
        args=(
            "fg_youtube_description_in",
            "fg_youtube_description_manual",
            "_fg_yt_description_auto",
        ),
    )
    st.session_state["fg_youtube_title_saved"] = str(yt_title or "")
    st.session_state["fg_youtube_description_saved"] = str(yt_description or "")
    yt_errors = metadata_errors(str(yt_title or ""), str(yt_description or ""))
    for err_code in yt_errors:
        err_key = _YT_METADATA_ERROR_KEYS.get(err_code)
        if err_key:
            st.error(t(err_key, lang))
    st.caption(t("yt_privacy_note", lang))

    st.checkbox(
        t("yt_auto_upload_label", lang),
        value=bool(st.session_state.get("fg_auto_upload_youtube", False)),
        key="yt_auto_upload_chk",
        on_change=_sync_youtube_auto_upload,
        help=t("yt_auto_upload_help", lang),
    )

    output_path_txt = str(st.session_state.get("full_game_output_path") or "").strip()
    output_path = Path(output_path_txt) if output_path_txt else None
    output_ready = bool(output_path and output_path.is_file())
    if not output_ready:
        st.info(t("yt_render_first_hint", lang))

    st.button(
        t("yt_btn_cancel_upload", lang),
        icon=":material/cancel:",
        width="content",
        key="yt_btn_cancel_upload",
        on_click=_handle_cancel_upload,
        args=(lang,),
    )
    upload_clicked = st.button(
        t("yt_btn_upload", lang),
        type="primary",
        icon=":material/cloud_upload:",
        disabled=not (connected and creds_configured and output_ready and not yt_errors),
        key="yt_btn_upload",
    )
    if upload_clicked and output_path is not None:
        upload_cancel = threading.Event()
        st.session_state["youtube_cancel_event"] = upload_cancel
        upload_progress = st.progress(0.0, text=t("yt_progress_preparing", lang))
        upload_status = st.empty()
        _run_youtube_upload_flow(
            lang,
            output_path,
            str(yt_title or "").strip(),
            str(yt_description or ""),
            upload_progress,
            upload_status,
            upload_cancel,
        )
        # Rerun so the card header shows the result/link (and refreshed status).
        st.rerun()


def render_tab_full_game(lang: str, ffmpeg_ok: bool) -> None:
    """Tab 1 (optional): Whole-game YouTube export removing halftime & breaks."""
    st.header(t("fg_header", lang))
    st.write(t("fg_description", lang))

    if not ffmpeg_ok:
        st.error(t("video_ffmpeg_error", lang))
        return

    video_path_input = _render_video_source_picker(
        lang=lang,
        path_key="fg_video_path_in",
        meta_key="fg_video_meta",
        status_key="fg_video_status_msg",
        browse_key="fg_btn_browse_video",
        probe_key="fg_btn_probe_video",
    )

    fg_meta = st.session_state["fg_video_meta"]
    video_duration = fg_meta["duration_sec"] if fg_meta else None

    st.divider()
    st.subheader(f":material/auto_awesome: {t('fg_ai_section_title', lang)}")
    st.caption(t("fg_ai_section_caption", lang))

    active_key = resolve_api_key(
        st.session_state.get("gemini_api_key")
        or st.session_state.get("ai_coach_api_key")
        or st.session_state.get("auto_sync_api_key")
    )
    if not active_key:
        st.caption(t("api_key_settings_hint", lang))

    c_m1, c_m2 = st.columns([1.5, 1], vertical_alignment="bottom")
    phase1_models = [m for m in AVAILABLE_COACH_MODELS if m["phase"] in ("phase1", "both")]
    p1_labels = {
        m["id"]: f"{m['name']} ({get_model_badge(m, lang)})" for m in phase1_models
    }
    with c_m1:
        st.session_state["fg_ai_model"] = st.selectbox(
            t("ai_coach_model_label", lang),
            options=[m["id"] for m in phase1_models],
            format_func=lambda mid: p1_labels.get(mid, mid),
            index=0,
            key="fg_ai_model_select",
        )
    with c_m2:
        if video_duration and video_duration > 0:
            c_info = estimate_analysis_cost(
                video_duration, st.session_state.get("fg_ai_model", DEFAULT_GEMINI_COACH_MODEL)
            )
            c_str = (
                t("ai_coach_cost_free_eligible", lang, cost=c_info["est_cost_usd"])
                if c_info["free_tier_eligible"]
                else t("ai_coach_cost_paid_only", lang, cost=c_info["est_cost_usd"])
            )
            st.caption(f":material/payments: **{c_str}** (~{c_info['est_tokens']:,} tokens)")

    c_ai1, c_ai2, c_ai3 = st.columns([1, 1.2, 1], vertical_alignment="bottom")
    with c_ai1:
        pre_tipoff_val = st.number_input(
            t("fg_ai_pre_tipoff_label", lang),
            min_value=0.0,
            max_value=120.0,
            step=5.0,
            key="fg_ai_pre_tipoff_in",
        )
        st.session_state["fg_ai_pre_tipoff"] = pre_tipoff_val
    with c_ai2:
        cut_timeouts_val = st.checkbox(
            t("fg_ai_cut_timeouts_label", lang),
            value=bool(st.session_state.get("fg_ai_cut_timeouts", True)),
            key="fg_ai_cut_timeouts_in",
        )
        st.session_state["fg_ai_cut_timeouts"] = cut_timeouts_val
    with c_ai3:
        btn_ai_detect = st.button(
            t("btn_fg_auto_detect", lang),
            type="primary",
            icon=":material/auto_awesome:",
            disabled=not bool(st.session_state.get("fg_video_path_in")),
            key="btn_fg_auto_detect",
        )

    if btn_ai_detect:
        video_p = st.session_state.get("fg_video_path_in", "").strip()
        key_to_use = resolve_api_key(
            active_key
            or st.session_state.get("gemini_api_key")
            or st.session_state.get("ai_coach_api_key")
            or st.session_state.get("auto_sync_api_key")
        )
        if not key_to_use:
            st.error(t("ai_coach_warn_no_api_key", lang))
        elif not video_p:
            st.warning(t("ai_coach_warn_no_video", lang))
        else:
            prog_box = st.empty()
            prog_bar = st.progress(0.0)
            temp_down_f: Path | None = None
            up_name: str | None = None
            try:
                target_p = Path(video_p)
                if st.session_state.get("ai_coach_downsample", True):
                    prog_box.info(t("ai_coach_running", lang, status="Optimizing video for AI"))
                    prog_bar.progress(0.15)
                    target_p, was_reused = get_or_create_optimized_video(
                        video_path=video_p,
                        target_fps=1.0,
                        max_dimension=1280,
                        progress_callback=lambda p: prog_bar.progress(0.15 + p * 0.25),
                    )
                    temp_down_f = target_p
                    if was_reused:
                        prog_box.info(t("ai_coach_reused_video_badge", lang))
                        prog_bar.progress(0.40)

                prog_box.info(t("ai_coach_running", lang, status="Uploading video to Google AI"))
                prog_bar.progress(0.45)
                upload_res = upload_video_to_gemini(
                    video_path=target_p,
                    api_key=key_to_use,
                    progress_callback=lambda msg, fr: prog_bar.progress(0.45 + fr * 0.30),
                )
                up_name = upload_res["name"]
                f_uri = upload_res["uri"]

                chosen_m = st.session_state.get("fg_ai_model", DEFAULT_GEMINI_COACH_MODEL)
                prog_box.info(t("ai_coach_running", lang, status=f"{chosen_m} analyzing game flow"))
                prog_bar.progress(0.80)

                flow_result = query_ai_game_flow(
                    file_uri=f_uri,
                    api_key=key_to_use,
                    team_name=st.session_state.get("ai_coach_team", DEFAULT_TEAM_NAME),
                    model=chosen_m,
                    language=lang,
                )

                prog_bar.progress(1.0)
                prog_box.empty()

                st.session_state["fg_game_flow"] = flow_result
                st.session_state["fg_phase1_completed"] = True

                # Auto-populate period inputs
                tip_sec = parse_hms(flow_result.tipoff_timestamp) if flow_result.tipoff_timestamp else None
                for p_item in flow_result.periods:
                    num = p_item.period
                    if num == 1 and tip_sec is not None:
                        s_str = format_hms(max(0.0, tip_sec - float(pre_tipoff_val)))
                    else:
                        s_str = p_item.start_timestamp
                    st.session_state[f"fg_p{num}_start_in"] = s_str
                    st.session_state[f"fg_p{num}_end_in"] = p_item.end_timestamp

                tip_label = flow_result.tipoff_timestamp or "N/A"
                start_label = (
                    format_hms(max(0.0, (tip_sec or 0.0) - float(pre_tipoff_val))) if tip_sec else "N/A"
                )
                st.session_state["fg_ai_status_msg"] = (
                    "success",
                    t(
                        "fg_ai_success",
                        lang,
                        tipoff=tip_label,
                        start=start_label,
                        periods=len(flow_result.periods),
                        timeouts=len(flow_result.stoppages),
                    ),
                )
                st.rerun()

            except Exception as exc:
                prog_box.empty()
                st.error(t("ai_coach_error", lang, error=exc))
            finally:
                if up_name and key_to_use:
                    delete_gemini_file(up_name, key_to_use)
                # Keep target_p cached so Phase 2 can reuse it without re-downsampling

    if st.session_state.get("fg_ai_status_msg"):
        status_kind, status_txt = st.session_state["fg_ai_status_msg"]
        if status_kind == "success":
            c_succ, c_clear = st.columns([3, 1])
            with c_succ:
                st.success(status_txt)
            with c_clear:
                if st.button(t("btn_clear_fg_ai", lang), key="btn_clear_fg_ai"):
                    st.session_state["fg_game_flow"] = None
                    st.session_state["fg_ai_status_msg"] = None
                    st.session_state["fg_phase1_completed"] = False
                    st.rerun()

            if st.session_state.get("fg_phase1_completed"):
                st.info(f":material/lightbulb: {t('ai_coach_phase1_complete_callout', lang)}")
        else:
            st.error(status_txt)

    st.divider()
    st.subheader(t("fg_periods_subheader", lang))
    st.caption(t("fg_periods_caption", lang))

    for period, start_key, end_key in (
        (1, "p1_start", "p1_end"),
        (2, "p2_start", "p2_end"),
        (3, "p3_start", "p3_end"),
        (4, "p4_start", "p4_end"),
    ):
        c_start, c_end = st.columns(2)
        c_start.text_input(
            t(start_key, lang),
            placeholder="00:05:00",
            key=f"fg_p{period}_start_in",
            persist_state="session",
        )
        c_end.text_input(
            t(end_key, lang),
            placeholder="00:22:30",
            key=f"fg_p{period}_end_in",
            persist_state="session",
        )

    has_ot_vals = any(
        str(st.session_state.get(f"fg_p{p}_start_in") or "").strip()
        or str(st.session_state.get(f"fg_p{p}_end_in") or "").strip()
        for p in (5, 6)
    )
    with st.expander(t("ot_expander", lang), expanded=has_ot_vals):
        for period, start_key, end_key in (
            (5, "ot1_start", "ot1_end"),
            (6, "ot2_start", "ot2_end"),
        ):
            c_start, c_end = st.columns(2)
            c_start.text_input(
                t(start_key, lang),
                key=f"fg_p{period}_start_in",
                persist_state="session",
            )
            c_end.text_input(
                t(end_key, lang),
                key=f"fg_p{period}_end_in",
                persist_state="session",
            )

    pad_col1, pad_col2 = st.columns(2)
    with pad_col1:
        pre_pad = st.number_input(
            t("fg_pre_pad_label", lang),
            min_value=0.0,
            max_value=30.0,
            step=1.0,
            key="fg_pre_pad",
            persist_state="session",
        )
    with pad_col2:
        post_pad = st.number_input(
            t("fg_post_pad_label", lang),
            min_value=0.0,
            max_value=30.0,
            step=1.0,
            key="fg_post_pad",
            persist_state="session",
        )

    fg_starts = _get_period_dict("fg", "start")
    fg_ends = _get_period_dict("fg", "end")

    clips = []
    period_error: str | None = None
    try:
        active_flow = st.session_state.get("fg_game_flow")
        if active_flow and st.session_state.get("fg_ai_cut_timeouts", True):
            clips = build_condensed_game_clips(
                game_flow=active_flow,
                pre_tipoff_sec=float(st.session_state.get("fg_ai_pre_tipoff", 15.0)),
                cut_timeouts=True,
                video_duration=video_duration,
                language=lang,
            )
        else:
            clips = build_full_game_clips(
                period_starts=fg_starts,
                period_ends=fg_ends,
                pre_padding=float(pre_pad),
                post_padding=float(post_pad),
                video_duration=video_duration,
                language=lang,
            )
    except ValueError as exc:
        period_error = str(exc)

    if period_error:
        st.error(period_error)
        if _has_any_fg_timestamps():
            _render_forward_card(
                lang=lang,
                title_key="fg_handoff_title",
                button_key_label="fg_btn_forward",
                source_widget_key="fg_forward_source",
                auto_sync_key="fg_forward_auto_sync",
                button_key="fg_btn_forward",
                msg_key="fg_handoff_msg",
            )
        return

    if not clips:
        st.info(t("fg_need_periods", lang))
        if _has_any_fg_timestamps():
            _render_forward_card(
                lang=lang,
                title_key="fg_handoff_title",
                button_key_label="fg_btn_forward",
                source_widget_key="fg_forward_source",
                auto_sync_key="fg_forward_auto_sync",
                button_key="fg_btn_forward",
                msg_key="fg_handoff_msg",
            )
        return

    kept_total = sum(c.duration_sec for c in clips)
    raw_span = (
        video_duration
        if video_duration and video_duration > 0
        else (clips[-1].end_sec - clips[0].start_sec)
    )
    removed_total = max(0.0, raw_span - kept_total)

    m1, m2, m3 = st.columns(3)
    m1.metric(t("fg_summary_metrics_periods", lang), len(clips))
    m2.metric(t("fg_summary_metrics_kept", lang), format_hms(kept_total))
    m3.metric(t("fg_summary_metrics_removed", lang), format_hms(removed_total))

    st.subheader(t("fg_preview_subheader", lang))
    preview_rows = []
    running_yt = 0.0
    for c in clips:
        preview_rows.append(
            {
                t("clip_col_period", lang): c.label,
                t("clip_col_start", lang): format_hms(c.start_sec),
                t("clip_col_end", lang): format_hms(c.end_sec),
                t("clip_col_duration", lang): format_hms(c.duration_sec),
                t("fg_col_trimmed_start", lang): format_hms(running_yt),
            }
        )
        running_yt += c.duration_sec
    st.dataframe(
        pd.DataFrame(preview_rows),
        width="stretch",
        hide_index=True,
        alt=t("fg_preview_alt", lang),
    )

    # Quarter-level (and optionally remapped event) YouTube Chapters
    st.divider()
    st.subheader(t("fg_chapters_subheader", lang))

    events_df: pd.DataFrame = st.session_state["events_df"]
    has_synced_events = (
        not events_df.empty
        and (events_df["video_timestamp"].astype(str).str.strip() != "").any()
    )

    include_events = False
    if has_synced_events:
        include_events = st.toggle(
            t("fg_toggle_include_events", lang),
            value=False,
            key="fg_toggle_include_events",
        )

    fg_chapters = generate_full_game_youtube_chapters(
        kept_clips=clips,
        synced_df=events_df if include_events else None,
        include_events=include_events,
        pre_roll_offset=5.0,
        language=lang,
    )
    st.code(fg_chapters, language="text")

    match_info = st.session_state["match_info"]
    match_label = (
        f"{match_info.get('home_team', '')}_vs_{match_info.get('away_team', '')}"
        if match_info.get("away_team")
        else (Path(video_path_input).stem if video_path_input.strip() else "")
    )
    default_fg_filename = build_full_game_filename(match_label, language=lang)
    default_yt_title = default_youtube_title(
        match_info,
        fallback_stem=(
            Path(video_path_input).stem
            if video_path_input.strip()
            else match_label.replace("_vs_", " - ")
        ),
        language=lang,
    )
    default_yt_description = default_youtube_description(
        match_info, fg_chapters, language=lang
    )

    st.download_button(
        t("fg_btn_download_chapters", lang),
        data=fg_chapters.encode("utf-8"),
        file_name=default_fg_filename.replace(".mp4", "_chapters.txt"),
        mime="text/plain",
        icon=":material/download:",
        key="fg_btn_download_chapters",
    )

    # Output folder, filename, stream-copy toggle & render button
    st.divider()
    o_col1, o_col2, o_col3 = st.columns([2.2, 0.8, 2.0], vertical_alignment="bottom")
    with o_col1:
        output_dir_input = st.text_input(
            t("output_dir_label", lang),
            placeholder=_output_dir_placeholder(lang),
            key="fg_output_dir_in",
            persist_state="session",
        )
    with o_col2:
        st.button(
            t("btn_browse", lang),
            icon=":material/folder_open:",
            width="stretch",
            on_click=_handle_browse_output_dir,
            args=("fg_output_dir_in", "fg_video_status_msg", lang),
            key="fg_btn_browse_output_dir",
        )
    with o_col3:
        st.session_state["_fg_output_filename_auto"] = default_fg_filename
        _sync_auto_filename(
            "fg_output_filename_in",
            "fg_output_filename_manual",
            default_fg_filename,
        )
        fg_output_filename = st.text_input(
            t("output_filename_label", lang),
            key="fg_output_filename_in",
            on_change=_mark_filename_manual,
            args=(
                "fg_output_filename_in",
                "fg_output_filename_manual",
                "_fg_output_filename_auto",
            ),
        )
        if not fg_output_filename.lower().endswith(".mp4"):
            fg_output_filename += ".mp4"

    fg_stream_copy = st.toggle(
        t("toggle_stream_copy", lang),
        value=True,
        help=t("stream_copy_help", lang),
        key="fg_toggle_stream_copy",
    )

    st.button(
        t("btn_cancel_render", lang),
        icon=":material/cancel:",
        width="content",
        key="fg_btn_cancel_render",
        on_click=_handle_cancel_render,
    )
    if st.button(
        t("fg_btn_create_video", lang),
        type="primary",
        icon=":material/movie:",
        disabled=not (clips and video_path_input.strip() and output_dir_input.strip()),
        key="fg_btn_create_video",
    ):
        cancel_event = threading.Event()
        st.session_state["render_cancel_event"] = cancel_event
        output_path = Path(output_dir_input) / fg_output_filename
        progress_bar = st.progress(0.0, text=t("progress_starting", lang))
        status_placeholder = st.empty()

        def on_progress(fraction: float, message: str) -> None:
            progress_bar.progress(min(1.0, max(0.0, fraction)), text=message)
            status_placeholder.caption(message)

        try:
            result_path = create_highlight_reel(
                video_path=video_path_input,
                clips=clips,
                output_path=output_path,
                reencode=not fg_stream_copy,
                progress_callback=on_progress,
                language=lang,
                cancel_event=cancel_event,
            )
            st.session_state["full_game_output_path"] = str(result_path)
            size_mb = round(result_path.stat().st_size / (1024 * 1024), 1)
            st.success(
                t("fg_video_created", lang, path=result_path, size_mb=size_mb)
            )
            if (
                youtube_upload_enabled()
                and bool(st.session_state.get("fg_auto_upload_youtube", False))
            ):
                _maybe_auto_upload_youtube(
                    lang, result_path, default_yt_title, default_yt_description
                )
        except Exception as exc:
            st.error(t("highlight_error", lang, error=exc))

    # Optional Phase 1 YouTube upload (always unlisted); hidden in container
    # deployments until a remote-browser OAuth flow is available.
    if youtube_upload_enabled():
        _render_youtube_upload_section(lang, default_yt_title, default_yt_description)

    # Handoff section: forward either trimmed or raw timestamps & video to Tabs 3 & 4
    _render_forward_card(
        lang=lang,
        title_key="fg_handoff_title",
        button_key_label="fg_btn_forward",
        source_widget_key="fg_forward_source",
        auto_sync_key="fg_forward_auto_sync",
        button_key="fg_btn_forward",
        msg_key="fg_handoff_msg",
    )


def _localized_import_error(exc: Exception, lang: str) -> str:
    """Translate import/validation errors into a user-facing localized message."""
    message = str(exc).strip()
    prefix = "Missing required event columns: "
    if message.startswith(prefix):
        columns = message[len(prefix) :].rstrip(".")
        return t("import_invalid_columns", lang, columns=columns)
    if message in {
        "No events found in the file.",
        "Imported events data is not a table.",
    }:
        return t("import_empty_events", lang)
    if message.startswith("No play-by-play rows") or message.startswith(
        "No recognized play-by-play"
    ):
        return t("import_no_valid_events", lang)
    return t("file_read_error", lang, error=message)


def _read_uploaded_events(uploaded: Any) -> pd.DataFrame:
    """Read and validate an uploaded JSON/CSV events file."""
    name = str(getattr(uploaded, "name", "") or "")
    if name.lower().endswith(".json"):
        raw = pd.read_json(uploaded)
    else:
        raw = pd.read_csv(uploaded, dtype=str)
    validate_events_dataframe(raw)
    return ensure_event_schema(raw)


def _apply_import_payload(payload: dict[str, Any]) -> None:
    """Replace the loaded match with a staged import and refresh the UI."""
    st.session_state["raw_events_df"] = payload["raw"]
    st.session_state["events_df"] = payload["events"]
    st.session_state["match_info"] = dict(payload.get("match_info") or {})
    source_sig = str(payload.get("source_sig") or "")
    if source_sig:
        st.session_state["_declined_upload_id"] = source_sig
    st.session_state.pop("pending_import", None)
    st.session_state["ingestion_flash_msg"] = ("success", str(payload.get("msg") or ""))
    st.rerun()


def _stage_import(
    events: pd.DataFrame,
    raw: pd.DataFrame,
    match_info: dict[str, Any],
    success_msg: str,
    *,
    source_sig: str = "",
) -> None:
    """Apply an import immediately, or ask for confirmation if data is loaded."""
    payload = {
        "events": events,
        "raw": raw,
        "match_info": dict(match_info or {}),
        "msg": success_msg,
        "source_sig": source_sig,
    }
    current = st.session_state.get("events_df")
    if isinstance(current, pd.DataFrame) and not current.empty:
        st.session_state["pending_import"] = payload
        # Rerun so the confirmation banner (rendered at the top of the tab)
        # appears immediately after the import action.
        st.rerun()
    _apply_import_payload(payload)


def render_tab_ingestion(lang: str) -> None:
    """Tab 2: Basket.fi live ingestion, fallback PBP text parser, and JSON/CSV I/O."""
    st.header(t("ingestion_header", lang))

    pending_import = st.session_state.get("pending_import")
    if isinstance(pending_import, dict):
        current_count = len(st.session_state["events_df"])
        with st.container(border=True):
            st.warning(t("confirm_replace_title", lang))
            st.caption(
                t("confirm_replace_warning", lang, count=current_count)
            )
            conf_col1, conf_col2 = st.columns(2)
            if conf_col1.button(
                t("btn_confirm_replace", lang),
                type="primary",
                icon=":material/check:",
                key="btn_confirm_replace",
                width="stretch",
            ):
                _apply_import_payload(dict(st.session_state.get("pending_import") or {}))
            if conf_col2.button(
                t("btn_cancel_replace", lang),
                icon=":material/close:",
                key="btn_cancel_replace",
                width="stretch",
            ):
                cancelled = st.session_state.pop("pending_import", None)
                if isinstance(cancelled, dict) and cancelled.get("source_sig"):
                    st.session_state["_declined_upload_id"] = str(
                        cancelled["source_sig"]
                    )
                st.rerun()

    _render_alert(st.session_state.pop("ingestion_flash_msg", None))

    mode_labels = {
        "division": t("mode_division", lang),
        "match_url": t("mode_match_url", lang),
        "paste": t("mode_paste", lang),
        "file": t("mode_file", lang),
        "ai_coach": t("mode_ai_coach", lang),
    }

    selected_mode = st.segmented_control(
        t("source_mode_label", lang),
        options=list(SOURCE_MODES),
        default="division",
        format_func=lambda m: mode_labels[m],
        key="source_mode",
    )
    source_mode = selected_mode or "division"

    col_opt1, col_opt2 = st.columns(2)
    with col_opt1:
        only_nmky_events = st.toggle(
            t("toggle_only_nmky_events", lang),
            value=True,
            key="ingest_only_nmky",
        )
    with col_opt2:
        include_non_action = st.toggle(
            t("toggle_non_action", lang),
            value=False,
            key="ingest_non_action",
        )

    team_filter = DEFAULT_TEAM_NAME if only_nmky_events else None

    if source_mode == "division":
        div_url = st.text_input(
            t("division_url_label", lang),
            value=st.session_state["division_url"],
            key="division_url_input",
        )
        st.session_state["division_url"] = div_url

        c1, c2, c3 = st.columns([1.2, 1.2, 1], vertical_alignment="bottom")
        with c1:
            only_nmky_matches = st.toggle(
                t("toggle_only_nmky_matches", lang),
                value=True,
                key="only_nmky_matches",
            )
        with c2:
            played_only = st.toggle(
                t("toggle_played_only", lang),
                value=True,
                key="played_only_matches",
            )
        with c3:
            fetch_list_btn = st.button(
                t("btn_fetch_matches", lang),
                type="primary",
                icon=":material/search:",
                width="stretch",
                key="btn_fetch_matches",
            )

        if fetch_list_btn:
            with st.spinner(t("spinner_fetch_matches", lang)):
                try:
                    matches = fetch_division_matches(
                        div_url,
                        team_filter=DEFAULT_TEAM_NAME if only_nmky_matches else None,
                        played_only=played_only,
                    )
                    st.session_state["division_matches"] = matches
                    if matches:
                        st.success(t("matches_found", lang, count=len(matches)))
                    else:
                        st.warning(t("matches_none", lang))
                except Exception as exc:
                    st.error(t("fetch_matches_error", lang, error=exc))

        matches = st.session_state["division_matches"]
        if matches:
            labels = [m["label"] for m in matches]
            selected_idx = st.selectbox(
                t("select_match_label", lang),
                options=range(len(labels)),
                format_func=lambda idx: labels[idx],
                key="selected_match_idx",
            )
            chosen = matches[selected_idx]

            if st.button(
                t("btn_fetch_pbp", lang),
                type="primary",
                icon=":material/download:",
                key="btn_fetch_pbp",
            ):
                with st.spinner(t("spinner_fetch_pbp", lang)):
                    try:
                        raw_df, info = fetch_play_by_play(
                            fixture_id=chosen["fixture_id"],
                            team_filter=None,
                            include_non_action=include_non_action,
                            language=lang,
                        )
                        events_df_loaded = apply_team_filter(raw_df, only_nmky_events)
                        _stage_import(
                            events_df_loaded,
                            raw_df,
                            info,
                            t(
                                "pbp_loaded",
                                lang,
                                shown=len(events_df_loaded),
                                total=len(raw_df),
                            ),
                        )
                    except Exception as exc:
                        st.error(t("pbp_fetch_error", lang, error=exc))

    elif source_mode == "match_url":
        match_url = st.text_input(
            t("match_url_label", lang),
            placeholder=t("match_url_placeholder", lang),
            key="single_match_url_input",
        )
        if st.button(
            t("btn_fetch_single", lang),
            type="primary",
            icon=":material/download:",
            key="btn_fetch_single",
        ):
            if not match_url.strip():
                st.warning(t("warn_empty_url", lang))
            else:
                with st.spinner(t("spinner_resolve_pbp", lang)):
                    try:
                        fid, season_cid, _ = resolve_match_to_fixture(match_url)
                        raw_df, info = fetch_play_by_play(
                            fixture_id=fid,
                            season_canonical_id=season_cid,
                            team_filter=None,
                            include_non_action=include_non_action,
                            language=lang,
                        )
                        events_df_loaded = apply_team_filter(raw_df, only_nmky_events)
                        _stage_import(
                            events_df_loaded,
                            raw_df,
                            info,
                            t(
                                "single_loaded",
                                lang,
                                count=len(events_df_loaded),
                            ),
                        )
                    except Exception as exc:
                        st.error(t("single_fetch_error", lang, error=exc))

    elif source_mode == "paste":
        st.info(t("paste_info", lang))
        raw_text = st.text_area(
            t("paste_area_label", lang),
            height=240,
            placeholder=t("paste_placeholder", lang),
            key="paste_pbp_area",
        )
        if st.button(
            t("btn_parse_text", lang),
            type="primary",
            icon=":material/subject:",
            key="btn_parse_text",
        ):
            if not raw_text.strip():
                st.warning(t("warn_empty_text", lang))
            else:
                try:
                    parsed_df = parse_pasted_pbp(
                        raw_text,
                        default_team=DEFAULT_TEAM_NAME,
                        team_filter=team_filter,
                        include_non_action=include_non_action,
                        language=lang,
                    )
                except ValueError as exc:
                    st.error(_localized_import_error(exc, lang))
                    parsed_df = None
                if parsed_df is not None:
                    if parsed_df.empty:
                        st.warning(t("warn_no_parsed_events", lang))
                    else:
                        _stage_import(
                            parsed_df,
                            parsed_df,
                            {
                                "home_team": DEFAULT_TEAM_NAME,
                                "away_team": t("text_import_away", lang),
                            },
                            t("parsed_success", lang, count=len(parsed_df)),
                        )

    elif source_mode == "file":
        uploaded = st.file_uploader(
            t("file_uploader_label", lang),
            type=["json", "csv"],
            key="events_file_uploader",
        )
        if uploaded is not None:
            upload_sig = (
                f"{getattr(uploaded, 'file_id', '') or uploaded.name}:"
                f"{getattr(uploaded, 'size', '')}"
            )
            pending_now = st.session_state.get("pending_import")
            already_pending = (
                isinstance(pending_now, dict)
                and str(pending_now.get("source_sig") or "") == upload_sig
            )
            declined = (
                st.session_state.get("_declined_upload_id") == upload_sig
                and not st.session_state["events_df"].empty
            )
            if not already_pending and not declined:
                try:
                    loaded_df = _read_uploaded_events(uploaded)
                    _stage_import(
                        loaded_df,
                        loaded_df,
                        {"home_team": Path(uploaded.name).stem},
                        t("file_loaded", lang, count=len(loaded_df), name=uploaded.name),
                        source_sig=upload_sig,
                    )
                except Exception as exc:
                    st.error(_localized_import_error(exc, lang))

        saved_files = sorted(
            list(DATA_DIR.glob("*.json")) + list(DATA_DIR.glob("*.csv")),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if saved_files:
            chosen_file = st.selectbox(
                t("saved_files_label", lang),
                options=saved_files,
                format_func=lambda p: p.name,
                key="saved_file_select",
            )
            if st.button(t("btn_load_saved", lang), key="btn_load_saved"):
                try:
                    loaded_df = load_events_file(chosen_file)
                    _stage_import(
                        loaded_df,
                        loaded_df,
                        {"home_team": chosen_file.stem},
                        t("file_loaded_simple", lang, count=len(loaded_df)),
                    )
                except Exception as exc:
                    st.error(_localized_import_error(exc, lang))

    elif source_mode == "ai_coach":
        st.subheader(f":material/smart_toy: {t('ai_coach_header', lang)}")
        st.caption(t("ai_coach_caption", lang))

        video_path = (
            st.session_state.get("video_path_in", "").strip()
            or st.session_state.get("fg_video_path_in", "").strip()
        )
        meta = st.session_state.get("video_meta") if video_path else None

        if not video_path:
            st.warning(t("ai_coach_warn_no_video", lang))
            c_pick1, _ = st.columns([1, 2])
            with c_pick1:
                if st.button(t("btn_browse", lang), icon=":material/folder_open:", key="btn_pick_ai_video"):
                    _open_file_browser(
                        lang,
                        "video",
                        {
                            "path_key": "video_path_in",
                            "meta_key": "video_meta",
                            "status_key": "video_status_msg",
                            "lang": lang,
                        },
                        initial_path=str(
                            st.session_state.get("video_path_in") or ""
                        ),
                        title_key="browse_video_dialog_title",
                    )
        else:
            if meta:
                st.caption(
                    t(
                        "video_meta_caption",
                        lang,
                        duration=meta["duration_hms"],
                        width=meta["width"],
                        height=meta["height"],
                        codec=meta["video_codec"],
                        size_mb=meta["size_mb"],
                    )
                )
            else:
                st.caption(t("video_file_caption", lang, filename=Path(video_path).name))

        c_p1, c_p2 = st.columns([1.5, 1])
        with c_p1:
            preset_labels = {
                "tactical_pnr": t("ai_coach_preset_pnr", lang),
                "player_spotlight": t("ai_coach_preset_players", lang),
                "highlights": t("ai_coach_preset_highlights", lang),
                "custom": t("ai_coach_preset_custom", lang),
            }
            selected_preset = st.selectbox(
                t("ai_coach_preset_label", lang),
                options=list(preset_labels.keys()),
                format_func=lambda k: preset_labels[k],
                key="ai_coach_preset",
            )
        with c_p2:
            st.session_state["ai_coach_team"] = st.text_input(
                t("ai_coach_team_label", lang),
                value=st.session_state.get("ai_coach_team", DEFAULT_TEAM_NAME),
                key="ai_coach_team_input",
            )

        if selected_preset == "player_spotlight":
            st.session_state["ai_coach_players"] = st.text_input(
                t("ai_coach_players_label", lang),
                value=st.session_state.get("ai_coach_players", "3, 8"),
                key="ai_coach_players_input",
            )
        elif selected_preset == "custom":
            st.session_state["ai_coach_custom_query"] = st.text_area(
                t("ai_coach_custom_query_label", lang),
                value=st.session_state.get("ai_coach_custom_query", ""),
                height=100,
                key="ai_coach_custom_input",
            )

        st.subheader(f":material/psychology: {t('ai_coach_model_label', lang)}")

        all_models = AVAILABLE_COACH_MODELS
        model_format = {
            m["id"]: f"{m['name']} ({get_model_badge(m, lang)}) — ${m['cost_per_1m']:.2f} / 1M tokens"
            for m in all_models
        }

        # Check video duration for estimate
        probe_dur = None
        if meta and meta.get("duration_sec"):
            probe_dur = meta["duration_sec"]
        elif video_path:
            try:
                probe_dur = probe_video(video_path).get("duration_sec")
            except Exception:
                pass

        c_mod1, c_mod2 = st.columns([1.6, 1], vertical_alignment="top")
        with c_mod1:
            current_model_idx = 0
            curr_model_val = st.session_state.get("ai_coach_model", DEFAULT_GEMINI_COACH_MODEL)
            model_ids = [m["id"] for m in all_models]
            if curr_model_val in model_ids:
                current_model_idx = model_ids.index(curr_model_val)

            selected_model_id = st.selectbox(
                t("ai_coach_model_label", lang),
                options=model_ids,
                format_func=lambda mid: model_format.get(mid, mid),
                index=current_model_idx,
                key="ai_coach_model_select",
                help=t("ai_coach_model_help", lang),
            )
            st.session_state["ai_coach_model"] = selected_model_id

            chosen_info = next((m for m in all_models if m["id"] == selected_model_id), all_models[0])
            desc_text = chosen_info["description_fi"] if lang == "fi" else chosen_info["description_en"]
            st.caption(f":material/info: {desc_text}")

        with c_mod2:
            if probe_dur and probe_dur > 0:
                cost_data = estimate_analysis_cost(probe_dur, selected_model_id)
                cost_str = (
                    t("ai_coach_cost_free_eligible", lang, cost=cost_data["est_cost_usd"])
                    if cost_data["free_tier_eligible"]
                    else t("ai_coach_cost_paid_only", lang, cost=cost_data["est_cost_usd"])
                )
                dur_str = format_hms(probe_dur)
                st.info(
                    f":material/payments: **{t('ai_coach_model_cost_label', lang)}**\n\n"
                    f"**{cost_str}**\n\n"
                    f"~{cost_data['est_tokens']:,} tokens for {dur_str}"
                )

        if (
            video_path
            and find_reusable_optimized_video(video_path, target_fps=1.0, max_dimension=1280)
            is not None
        ):
            st.caption(f":material/check_circle: **{t('ai_coach_reused_video_badge', lang)}**")

        with st.expander(t("advanced_settings", lang), expanded=False):
            st.session_state["ai_coach_downsample"] = st.checkbox(
                t("ai_coach_downsample_toggle", lang),
                value=st.session_state.get("ai_coach_downsample", True),
                key="ai_coach_downsample_check",
            )

        run_btn = st.button(
            t("btn_run_ai_coach", lang),
            type="primary",
            icon=":material/smart_toy:",
            disabled=not bool(video_path),
            key="btn_run_ai_coach",
        )

        if run_btn:
            key_to_use = resolve_api_key(st.session_state.get("ai_coach_api_key"))
            if not key_to_use:
                st.error(t("ai_coach_warn_no_api_key", lang))
            elif not video_path:
                st.warning(t("ai_coach_warn_no_video", lang))
            else:
                progress_placeholder = st.empty()
                progress_bar = st.progress(0.0)
                temp_downsample_file: Path | None = None
                uploaded_file_name: str | None = None

                try:
                    target_upload_path = Path(video_path)
                    if st.session_state.get("ai_coach_downsample", True):
                        progress_placeholder.info(
                            t("ai_coach_running", lang, status="Optimizing video for cloud")
                        )
                        progress_bar.progress(0.15)
                        target_upload_path, was_reused = get_or_create_optimized_video(
                            video_path=video_path,
                            target_fps=1.0,
                            max_dimension=1280,
                            progress_callback=lambda p: progress_bar.progress(0.15 + p * 0.25),
                        )
                        temp_downsample_file = target_upload_path
                        if was_reused:
                            progress_placeholder.info(t("ai_coach_reused_video_badge", lang))
                            progress_bar.progress(0.40)

                    progress_placeholder.info(
                        t("ai_coach_running", lang, status="Uploading video to Google AI")
                    )
                    progress_bar.progress(0.45)

                    def _upload_cb(msg: str, frac: float) -> None:
                        progress_placeholder.info(t("ai_coach_running", lang, status=msg))
                        progress_bar.progress(0.45 + frac * 0.30)

                    upload_res = upload_video_to_gemini(
                        video_path=target_upload_path,
                        api_key=key_to_use,
                        progress_callback=_upload_cb,
                    )
                    uploaded_file_name = upload_res["name"]
                    file_uri = upload_res["uri"]

                    chosen_coach_model = st.session_state.get(
                        "ai_coach_model", DEFAULT_GEMINI_COACH_MODEL
                    )
                    progress_placeholder.info(
                        t(
                            "ai_coach_running",
                            lang,
                            status=f"{chosen_coach_model} analyzing tactical nuances",
                        )
                    )
                    progress_bar.progress(0.80)

                    target_players = [
                        p.strip()
                        for p in st.session_state.get("ai_coach_players", "3, 8").split(",")
                        if p.strip()
                    ]
                    prompt = build_coaching_prompt(
                        preset=selected_preset,
                        team_name=st.session_state.get("ai_coach_team", DEFAULT_TEAM_NAME),
                        target_players=target_players,
                        custom_query=st.session_state.get("ai_coach_custom_query", ""),
                        language=lang,
                    )

                    events = query_ai_coach(
                        file_uri=file_uri,
                        api_key=key_to_use,
                        prompt=prompt,
                        model=chosen_coach_model,
                    )

                    progress_bar.progress(1.0)
                    progress_placeholder.empty()

                    if not events:
                        st.warning(t("warn_no_parsed_events", lang))
                    else:
                        events_df = coaching_events_to_df(events)
                        st.session_state["raw_events_df"] = events_df
                        st.session_state["events_df"] = events_df
                        st.session_state["match_info"] = {
                            "home_team": st.session_state.get("ai_coach_team", DEFAULT_TEAM_NAME),
                            "away_team": f"{selected_preset.replace('_', ' ').title()}",
                        }
                        st.session_state["ingestion_flash_msg"] = (
                            "success",
                            t("ai_coach_success", lang, count=len(events_df)),
                        )
                        st.rerun()

                except Exception as exc:
                    progress_placeholder.empty()
                    st.error(t("ai_coach_error", lang, error=exc))
                finally:
                    if uploaded_file_name and key_to_use:
                        delete_gemini_file(uploaded_file_name, key_to_use)
                    # Keep optimized video cached for subsequent queries on this match

    # Event preview, team re-filtering, and JSON/CSV export
    df: pd.DataFrame = st.session_state["events_df"]
    raw_df: pd.DataFrame = st.session_state["raw_events_df"]

    if not raw_df.empty:
        st.divider()
        st.subheader(t("events_table_subheader", lang))

        if st.button(t("btn_refresh_team_filter", lang), key="btn_refresh_team_filter"):
            st.session_state["events_df"] = apply_team_filter(raw_df, only_nmky_events)
            df = st.session_state["events_df"]

        col_labels = get_column_labels(lang)
        event_type_labels = get_event_type_labels(lang)

        edited_df = st.data_editor(
            df,
            width="stretch",
            num_rows="dynamic",
            alt=t("events_table_alt", lang),
            column_config={
                "period": st.column_config.NumberColumn(
                    col_labels["period"], min_value=1, max_value=10, step=1
                ),
                "game_clock": st.column_config.TextColumn(col_labels["game_clock"]),
                "video_timestamp": st.column_config.TextColumn(
                    col_labels["video_timestamp"]
                ),
                "team": st.column_config.TextColumn(col_labels["team"]),
                "player_number": st.column_config.TextColumn(
                    col_labels["player_number"]
                ),
                "player_name": st.column_config.TextColumn(col_labels["player_name"]),
                "event_type": st.column_config.SelectboxColumn(
                    col_labels["event_type"], options=list(event_type_labels.keys())
                ),
                "description": st.column_config.TextColumn(col_labels["description"]),
                "verified_status": st.column_config.SelectboxColumn(
                    t("status_col_label", lang),
                    options=["pending", "verified", "rejected", "ai_coach"],
                ),
                "sub_type": st.column_config.TextColumn(col_labels.get("sub_type", "Subtype")),
                "outcome": st.column_config.TextColumn(col_labels.get("outcome", "Outcome")),
                "category": st.column_config.TextColumn(col_labels.get("category", "Category")),
                "video_end_timestamp": st.column_config.TextColumn(
                    col_labels.get("video_end_timestamp", "End time")
                ),
            },
            key="events_editor",
        )
        st.session_state["events_df"] = ensure_event_schema(edited_df)

        st.subheader(t("save_subheader", lang))
        default_slug = build_default_match_slug(st.session_state["match_info"])
        file_slug = st.text_input(
            t("file_slug_label", lang),
            value=default_slug,
            key="export_file_slug",
        )
        c_save1, c_save2 = st.columns(2)
        with c_save1:
            if st.button(
                t("btn_save_json", lang),
                icon=":material/save:",
                width="stretch",
                key="btn_save_json",
            ):
                out_path = save_events_json(
                    st.session_state["events_df"],
                    DATA_DIR / f"{sanitize_filename(file_slug)}.json",
                )
                st.success(t("saved_to", lang, path=out_path))
        with c_save2:
            if st.button(
                t("btn_save_csv", lang),
                icon=":material/save:",
                width="stretch",
                key="btn_save_csv",
            ):
                out_path = save_events_csv(
                    st.session_state["events_df"],
                    DATA_DIR / f"{sanitize_filename(file_slug)}.csv",
                )
                st.success(t("saved_to", lang, path=out_path))


def render_tab_sync(lang: str) -> None:
    """Tab 3: Period clock-to-video synchronization."""
    # Apply any staged auto-sync proposals before period/checkpoint widgets mount.
    pending_auto_apply = st.session_state.pop("auto_sync_pending_apply", None)
    if pending_auto_apply:
        for key, value in pending_auto_apply.items():
            st.session_state[key] = value

    st.header(t("sync_header", lang))

    # Optional one-click import of trimmed or raw timestamps & video from Tab 1
    if _has_any_fg_timestamps():
        _render_forward_card(
            lang=lang,
            title_key="sync_copy_banner",
            button_key_label="sync_btn_forward",
            source_widget_key="sync_forward_source",
            auto_sync_key="sync_forward_auto_sync",
            button_key="sync_btn_forward",
            msg_key="sync_copy_msg",
        )

    active_source = st.session_state.get("sync_footage_source")
    if active_source == "trimmed":
        st.caption(t("sync_active_source_trimmed", lang))
    elif active_source == "raw":
        st.caption(t("sync_active_source_raw", lang))

    df: pd.DataFrame = st.session_state["events_df"]
    if df.empty:
        st.info(t("sync_need_data", lang))
        return

    st.markdown(t("sync_instructions", lang))

    present_periods = sorted(int(p) for p in df["period"].unique())
    has_ot = any(p > 4 for p in present_periods) or any(
        str(st.session_state.get(f"sync_p{p}_start_in") or "").strip() for p in (5, 6)
    )
    has_any_ends = any(
        str(st.session_state.get(f"sync_p{p}_end_in") or "").strip()
        for p in PERIOD_NUMBERS
    )
    has_any_checkpoints = any(
        str(st.session_state.get(f"checkpoint_p{p}_{i}_clock") or "").strip()
        or str(st.session_state.get(f"checkpoint_p{p}_{i}_video") or "").strip()
        for p in present_periods
        for i in (1, 2, 3)
    )

    col1, col2, col3, col4 = st.columns(4)
    for col, period, label_key in (
        (col1, 1, "p1_start"),
        (col2, 2, "p2_start"),
        (col3, 3, "p3_start"),
        (col4, 4, "p4_start"),
    ):
        col.text_input(
            t(label_key, lang),
            key=f"sync_p{period}_start_in",
            persist_state="session",
        )

    with st.expander(t("ot_expander", lang), expanded=has_ot):
        ot1, ot2 = st.columns(2)
        for col, period, label_key in ((ot1, 5, "ot1_start"), (ot2, 6, "ot2_start")):
            col.text_input(
                t(label_key, lang),
                key=f"sync_p{period}_start_in",
                persist_state="session",
            )

    with st.expander(t("advanced_sync_expander", lang), expanded=has_any_ends):
        st.caption(t("advanced_sync_caption", lang))
        e1, e2, e3, e4 = st.columns(4)
        for col, period, label_key in (
            (e1, 1, "p1_end"),
            (e2, 2, "p2_end"),
            (e3, 3, "p3_end"),
            (e4, 4, "p4_end"),
        ):
            col.text_input(
                t(label_key, lang),
                key=f"sync_p{period}_end_in",
                persist_state="session",
            )

        eo1, eo2 = st.columns(2)
        for col, period, label_key in ((eo1, 5, "ot1_end"), (eo2, 6, "ot2_end")):
            col.text_input(
                t(label_key, lang),
                key=f"sync_p{period}_end_in",
                persist_state="session",
            )

        clock_scale = st.number_input(
            t("clock_scale_label", lang),
            min_value=0.5,
            max_value=3.0,
            value=float(st.session_state["clock_scale"]),
            step=0.05,
            help=t("clock_scale_help", lang),
            key="clock_scale_in",
        )
        st.session_state["clock_scale"] = clock_scale

    def run_sync() -> pd.DataFrame | None:
        """Rebuild configs from current widgets and store synchronized events."""
        active_video, active_meta = _resolve_auto_sync_video()
        video_duration = (
            float(active_meta["duration_sec"])
            if active_meta and active_meta.get("duration_sec")
            else None
        )
        try:
            configs = build_sync_configs(
                period_starts=_get_period_dict("sync", "start"),
                period_ends=_get_period_dict("sync", "end"),
                clock_scale=float(st.session_state["clock_scale"]),
                checkpoints_by_period=_collect_checkpoints(),
                video_duration=video_duration,
            )
        except ValueError as exc:
            st.error(t("sync_error", lang, error=exc))
            return None
        if not configs:
            st.warning(t("warn_need_period_start", lang))
            return None
        synced_df = synchronize_events(
            df, configs, overrides=_timestamp_overrides()
        )
        st.session_state["events_df"] = synced_df
        return synced_df

    with st.expander(t("auto_sync_expander", lang), expanded=False):
        st.caption(t("auto_sync_caption", lang))

        st.text_input(
            t("auto_sync_video_label", lang),
            placeholder=_video_path_placeholder(lang),
            key="auto_sync_video_path_in",
            persist_state="session",
        )
        active_video, active_meta = _resolve_auto_sync_video()
        if active_video:
            st.caption(t("auto_sync_active_video_caption", lang, path=active_video))
        else:
            st.info(t("auto_sync_no_video", lang))

        effective_api_key = resolve_api_key(
            st.session_state.get("gemini_api_key")
            or st.session_state.get("ai_coach_api_key")
            or st.session_state.get("auto_sync_api_key")
        )
        if not effective_api_key:
            st.info(t("auto_sync_no_key_info", lang))

        st.subheader(t("auto_sync_crop_subheader", lang))
        cx1, cx2, cx3, cx4 = st.columns(4)
        crop_x = cx1.number_input(
            t("auto_sync_crop_x", lang),
            min_value=0.0,
            max_value=0.95,
            step=0.05,
            key="auto_sync_crop_x",
            persist_state="session",
        )
        crop_y = cx2.number_input(
            t("auto_sync_crop_y", lang),
            min_value=0.0,
            max_value=0.95,
            step=0.05,
            key="auto_sync_crop_y",
            persist_state="session",
        )
        crop_w = cx3.number_input(
            t("auto_sync_crop_w", lang),
            min_value=0.05,
            max_value=1.0,
            step=0.05,
            key="auto_sync_crop_w",
            persist_state="session",
        )
        crop_h = cx4.number_input(
            t("auto_sync_crop_h", lang),
            min_value=0.05,
            max_value=1.0,
            step=0.05,
            key="auto_sync_crop_h",
            persist_state="session",
        )

        sc1, sc2 = st.columns(2)
        sample_interval = sc1.number_input(
            t("auto_sync_interval_label", lang),
            min_value=15,
            max_value=120,
            step=5,
            key="auto_sync_interval",
            persist_state="session",
        )
        expected_periods = sc2.number_input(
            t("auto_sync_period_count_label", lang),
            min_value=1,
            max_value=6,
            step=1,
            key="auto_sync_period_count",
            persist_state="session",
        )

        crop_obj = ScoreboardCrop(crop_x, crop_y, crop_w, crop_h)
        max_preview_sec = (
            max(10.0, float(active_meta["duration_sec"]))
            if active_meta and active_meta.get("duration_sec")
            else 7200.0
        )
        if float(st.session_state.get("auto_sync_preview_sec") or 0.0) > max_preview_sec:
            st.session_state["auto_sync_preview_sec"] = max_preview_sec

        preview_sec = st.slider(
            t("auto_sync_preview_sec_label", lang),
            min_value=0.0,
            max_value=max_preview_sec,
            step=5.0,
            key="auto_sync_preview_sec",
        )

        if active_video and Path(active_video).is_file():
            try:
                source_mtime = Path(active_video).stat().st_mtime
                cache_dir = Path(tempfile.gettempdir()) / "onmky_thumbnails"
                cache_dir.mkdir(parents=True, exist_ok=True)
                preview_img = cached_thumbnail(
                    active_video,
                    float(preview_sec),
                    str(cache_dir),
                    source_mtime,
                    crop_filter=build_crop_filter(crop_obj),
                )
                st.image(
                    preview_img,
                    width="content",
                    alt=t("auto_sync_preview_alt", lang),
                )
            except Exception as exc:
                st.caption(t("auto_sync_preview_error", lang, error=exc))

        act1, act2 = st.columns([2, 1], vertical_alignment="bottom")
        with act1:
            scan_clicked = st.button(
                t("auto_sync_scan_btn", lang),
                type="secondary",
                icon=":material/visibility:",
                width="stretch",
                disabled=not (bool(effective_api_key) and bool(active_video.strip())),
                key="auto_sync_scan_btn",
            )
        with act2:
            st.button(
                t("auto_sync_cancel_btn", lang),
                icon=":material/cancel:",
                width="stretch",
                help=t("auto_sync_cancel_help", lang),
                key="auto_sync_cancel_btn",
                on_click=_handle_cancel_auto_sync,
            )

        if scan_clicked:
            cancel_event = threading.Event()
            st.session_state["auto_sync_cancel_event"] = cancel_event
            progress_bar = st.progress(0.0, text=t("auto_sync_progress", lang))
            status_slot = st.empty()

            def on_scan_progress(fraction: float, message: str) -> None:
                progress_bar.progress(min(1.0, max(0.0, fraction)), text=message)
                status_slot.caption(message)

            try:
                observations = scan_video_for_clocks(
                    active_video,
                    sample_interval_sec=float(sample_interval),
                    crop=crop_obj,
                    api_key=effective_api_key,
                    cancel_event=cancel_event,
                    progress_callback=on_scan_progress,
                    language=lang,
                )
                st.session_state["auto_sync_observations"] = [
                    observation_to_dict(obs) for obs in observations
                ]
                proposals = propose_sync_checkpoints(
                    observations, period_count=int(expected_periods)
                )
                st.session_state["auto_sync_proposals"] = [
                    proposal_to_dict(prop) for prop in proposals
                ]
                if cancel_event.is_set():
                    st.session_state["auto_sync_status_msg"] = (
                        "warning",
                        t("auto_sync_cancelled", lang),
                    )
                elif not proposals:
                    st.session_state["auto_sync_status_msg"] = (
                        "warning",
                        t("auto_sync_scan_empty", lang),
                    )
                else:
                    st.session_state["auto_sync_status_msg"] = (
                        "success",
                        t(
                            "auto_sync_scan_done",
                            lang,
                            observations=len(observations),
                            periods=len(proposals),
                        ),
                    )
            except VisionRateLimitError:
                st.session_state["auto_sync_status_msg"] = (
                    "error",
                    t("auto_sync_rate_limit_error", lang),
                )
            except (VisionSyncError, RuntimeError, FileNotFoundError, OSError, ValueError) as exc:
                st.session_state["auto_sync_status_msg"] = (
                    "error",
                    t("auto_sync_scan_error", lang, error=exc),
                )

        _render_alert(st.session_state.get("auto_sync_status_msg"))

        stored_proposals = st.session_state.get("auto_sync_proposals") or []
        if stored_proposals:
            st.subheader(t("auto_sync_review_subheader", lang))
            review_rows: list[dict[str, Any]] = []
            for item in stored_proposals:
                prop = proposal_from_dict(item)
                cps = list(prop.checkpoints[:3])
                while len(cps) < 3:
                    cps.append(("", ""))
                review_rows.append(
                    {
                        "apply": True,
                        "period": prop.period,
                        "start_video": prop.start_video,
                        "end_video": prop.end_video,
                        "cp1_clock": cps[0][0],
                        "cp1_video": cps[0][1],
                        "cp2_clock": cps[1][0],
                        "cp2_video": cps[1][1],
                        "cp3_clock": cps[2][0],
                        "cp3_video": cps[2][1],
                        "notes": "; ".join(prop.warnings),
                    }
                )

            review_df = pd.DataFrame(review_rows)
            edited_review = st.data_editor(
                review_df,
                width="stretch",
                hide_index=True,
                alt=t("auto_sync_review_alt", lang),
                column_config={
                    "apply": st.column_config.CheckboxColumn(
                        t("auto_sync_col_apply", lang), default=True
                    ),
                    "period": st.column_config.NumberColumn(
                        t("auto_sync_col_period", lang),
                        min_value=1,
                        max_value=6,
                        step=1,
                    ),
                    "start_video": st.column_config.TextColumn(
                        t("auto_sync_col_start", lang)
                    ),
                    "end_video": st.column_config.TextColumn(
                        t("auto_sync_col_end", lang)
                    ),
                    "cp1_clock": st.column_config.TextColumn(
                        t("auto_sync_col_cp1_clock", lang)
                    ),
                    "cp1_video": st.column_config.TextColumn(
                        t("auto_sync_col_cp1_video", lang)
                    ),
                    "cp2_clock": st.column_config.TextColumn(
                        t("auto_sync_col_cp2_clock", lang)
                    ),
                    "cp2_video": st.column_config.TextColumn(
                        t("auto_sync_col_cp2_video", lang)
                    ),
                    "cp3_clock": st.column_config.TextColumn(
                        t("auto_sync_col_cp3_clock", lang)
                    ),
                    "cp3_video": st.column_config.TextColumn(
                        t("auto_sync_col_cp3_video", lang)
                    ),
                    "notes": st.column_config.TextColumn(
                        t("auto_sync_col_notes", lang), disabled=True
                    ),
                },
                key="auto_sync_review_editor",
            )

            rev_col1, rev_col2 = st.columns(2)
            if rev_col1.button(
                t("auto_sync_apply_btn", lang),
                type="primary",
                icon=":material/check:",
                width="stretch",
                key="auto_sync_apply_btn",
            ):
                pending_apply: dict[str, Any] = {}
                validation_error: str | None = None
                for _, r in edited_review.iterrows():
                    if not bool(r.get("apply")):
                        continue
                    try:
                        p = int(r["period"])
                        if p not in PERIOD_NUMBERS:
                            continue
                        start_val = str(r.get("start_video") or "").strip()
                        end_val = str(r.get("end_video") or "").strip()
                        cp_pairs: list[tuple[str, str]] = []
                        for cp_idx in (1, 2, 3):
                            c_val = str(r.get(f"cp{cp_idx}_clock") or "").strip()
                            v_val = str(r.get(f"cp{cp_idx}_video") or "").strip()
                            if c_val or v_val:
                                cp_pairs.append((c_val, v_val))
                        build_sync_configs(
                            period_starts={p: start_val},
                            period_ends={p: end_val},
                            clock_scale=float(st.session_state["clock_scale"]),
                            checkpoints_by_period={p: cp_pairs},
                        )
                        pending_apply[f"sync_p{p}_start_in"] = start_val
                        pending_apply[f"sync_p{p}_end_in"] = end_val
                        for cp_idx in (1, 2, 3):
                            c_val, v_val = (
                                cp_pairs[cp_idx - 1]
                                if cp_idx <= len(cp_pairs)
                                else ("", "")
                            )
                            pending_apply[f"checkpoint_p{p}_{cp_idx}_clock"] = c_val
                            pending_apply[f"checkpoint_p{p}_{cp_idx}_video"] = v_val
                    except ValueError as exc:
                        validation_error = str(exc)
                        break

                if validation_error is not None:
                    st.error(t("sync_error", lang, error=validation_error))
                elif pending_apply:
                    st.session_state["auto_sync_pending_apply"] = pending_apply
                    st.session_state["auto_sync_status_msg"] = (
                        "success",
                        t("auto_sync_applied_msg", lang),
                    )
                    st.rerun()

            if rev_col2.button(
                t("auto_sync_clear_btn", lang),
                icon=":material/clear:",
                width="stretch",
                key="auto_sync_clear_btn",
            ):
                st.session_state["auto_sync_observations"] = []
                st.session_state["auto_sync_proposals"] = []
                st.session_state["auto_sync_status_msg"] = None
                st.rerun()

    with st.expander(t("checkpoint_expander", lang), expanded=False):
        st.caption(t("checkpoint_caption", lang))
        for period in present_periods:
            st.caption(t("checkpoint_period_label", lang, period=period))
            for index in (1, 2, 3):
                clock_col, video_col = st.columns(2)
                clock_col.text_input(
                    t("checkpoint_clock_header", lang),
                    placeholder="09:30",
                    key=f"checkpoint_p{period}_{index}_clock",
                )
                video_col.text_input(
                    t("checkpoint_video_header", lang),
                    placeholder="00:12:30",
                    key=f"checkpoint_p{period}_{index}_video",
                )

    overrides = _timestamp_overrides()
    with st.expander(t("override_expander", lang), expanded=bool(overrides)):
        st.caption(t("override_caption", lang))
        event_keys = [event_id(row) for _, row in df.iterrows()]
        selected_key = st.selectbox(
            t("override_event_select", lang),
            options=event_keys,
            format_func=lambda key: " / ".join(key.split("|")[:5]),
            key="override_event_select",
        )
        offset = st.number_input(
            t("override_offset_label", lang),
            min_value=-300.0,
            max_value=300.0,
            value=float(overrides.get(selected_key, 0.0)),
            step=1.0,
            key=f"override_offset_{selected_key}",
        )
        apply_col, clear_col = st.columns(2)
        if apply_col.button(t("btn_apply_override", lang), key="btn_apply_override"):
            overrides[selected_key] = float(offset)
            st.session_state["timestamp_overrides"] = overrides
            if run_sync() is not None:
                st.success(t("override_applied", lang))
        if clear_col.button(t("btn_clear_overrides", lang), key="btn_clear_overrides"):
            st.session_state["timestamp_overrides"] = {}
            if run_sync() is not None:
                st.success(t("override_cleared", lang))

    if st.button(
        t("btn_sync", lang),
        type="primary",
        icon=":material/sync:",
        key="btn_sync_clocks",
    ):
        synced_df = run_sync()
        if synced_df is not None:
            synced_count = int(
                (synced_df["video_timestamp"].astype(str).str.strip() != "").sum()
            )
            st.success(
                t(
                    "sync_success",
                    lang,
                    synced=synced_count,
                    total=len(synced_df),
                )
            )

    current_df: pd.DataFrame = st.session_state["events_df"]
    active_overrides = {
        key for key, value in _timestamp_overrides().items() if abs(value) > 1e-9
    }
    display_df = current_df.copy()
    display_df[t("override_badge_column", lang)] = [
        t("override_badge", lang) if event_id(row) in active_overrides else ""
        for _, row in display_df.iterrows()
    ]
    st.subheader(t("synced_table_subheader", lang))
    st.caption(t("verified_sync_hint", lang))
    st.dataframe(
        display_df.rename(columns=get_column_labels(lang)),
        width="stretch",
        hide_index=True,
        alt=t("synced_table_alt", lang),
    )


def filter_events_selection(
    working: pd.DataFrame,
    selected_players: list[str] | None,
    selected_types: list[str] | None,
) -> pd.DataFrame:
    """Filter a working events frame by player labels and event types.

    `working` must contain `_player_label` and `event_type` columns. Empty or
    missing selections mean "no restriction" (empty event types = all types).
    """
    filtered = working
    if selected_players:
        filtered = filtered[filtered["_player_label"].isin(selected_players)]
    if selected_types:
        filtered = filtered[filtered["event_type"].isin(selected_types)]
    return filtered


def render_filtered_selection(
    df: pd.DataFrame, lang: str
) -> tuple[pd.DataFrame, list[str], float, float]:
    """Shared filtering controls for players, event types, pre-roll, and post-roll."""
    working = df.copy()
    working["_player_label"] = working.apply(
        lambda row: format_player_option(row, lang), axis=1
    )

    available_players = sorted(
        working["_player_label"].unique(),
        key=lambda label: (
            int(label.split()[0][1:])
            if label.startswith("#") and label.split()[0][1:].isdigit()
            else 999,
            label,
        ),
    )

    event_labels = get_event_type_labels(lang)
    unique_types = set(working["event_type"].unique())
    available_types = [et for et in event_labels if et in unique_types] + [
        et for et in unique_types if et and et not in event_labels
    ]
    default_types = [et for et in PRIMARY_EVENT_TYPES if et in available_types]
    if not default_types:
        default_types = available_types

    c1, c2 = st.columns(2)
    with c1:
        selected_players = st.multiselect(
            t("filter_players_label", lang),
            options=available_players,
            default=[],
            placeholder=t("multiselect_placeholder", lang),
            key="filter_players",
        )
    with c2:
        selected_types = st.multiselect(
            t("filter_event_types_label", lang),
            options=available_types,
            default=default_types,
            placeholder=t("multiselect_placeholder", lang),
            format_func=lambda et: event_labels.get(et, et),
            key="filter_event_types",
        )

    c3, c4 = st.columns(2)
    with c3:
        pre_roll = st.number_input(
            t("pre_roll_label", lang),
            min_value=0.0,
            max_value=30.0,
            value=7.0,
            step=1.0,
            key="clip_pre_roll",
        )
    with c4:
        post_roll = st.number_input(
            t("post_roll_label", lang),
            min_value=1.0,
            max_value=30.0,
            value=4.0,
            step=1.0,
            key="clip_post_roll",
        )

    filtered = filter_events_selection(
        working, selected_players, selected_types
    )

    filtered = filtered.drop(columns=["_player_label"]).reset_index(drop=True)
    return filtered, selected_players, float(pre_roll), float(post_roll)


@st.fragment
def render_clip_preview(clips: list[ClipSpec], video_path: str, lang: str) -> None:
    """Show one thumbnail per clip and optionally play a 3-second preview."""
    st.subheader(t("clip_preview_header", lang))
    if not clips:
        st.caption(t("clip_preview_no_clips", lang))
        return
    if not video_path.strip():
        st.caption(t("clip_preview_no_video", lang))
        return

    source_path = Path(video_path)
    source_mtime = source_path.stat().st_mtime if source_path.is_file() else 0.0
    cache_dir = Path(tempfile.gettempdir()) / "onmky_thumbnails"
    cache_dir.mkdir(parents=True, exist_ok=True)
    columns = st.columns(min(4, len(clips)))

    for index, clip in enumerate(clips):
        with columns[index % len(columns)]:
            try:
                thumbnail = cached_thumbnail(
                    video_path, clip.start_sec, str(cache_dir), source_mtime
                )
                st.image(
                    thumbnail,
                    width="stretch",
                    alt=t("clip_preview_thumb_alt", lang),
                )
            except Exception as exc:
                st.caption(t("clip_preview_thumb_error", lang, error=exc))
            st.caption(
                t(
                    "clip_preview_caption",
                    lang,
                    period=clip.period,
                    clock=clip.game_clock,
                    start=format_hms(clip.start_sec),
                )
            )

    if st.toggle(t("clip_preview_toggle", lang), key="clip_preview_toggle"):
        first = clips[0]
        preview_spec = ClipSpec(
            start_sec=first.start_sec,
            end_sec=min(
                first.end_sec, first.start_sec + 3.0
            ),
            event_sec=first.event_sec,
            period=first.period,
            game_clock=first.game_clock,
            label=first.label,
        )
        preview_dir = Path(tempfile.gettempdir()) / "onmky_preview"
        preview_path = preview_dir / "preview.mp4"
        try:
            create_highlight_reel(
                video_path=video_path,
                clips=[preview_spec],
                output_path=preview_path,
                reencode=True,
                language=lang,
            )
            st.video(str(preview_path), alt=t("clip_preview_video_alt", lang))
        except Exception as exc:
            st.error(t("clip_preview_error", lang, error=exc))


def render_statistics(df: pd.DataFrame, lang: str) -> None:
    """Render a collapsed expander with player totals and an approximate shot chart."""
    stats = st.expander(
        t("stats_expander", lang),
        expanded=False,
        key="stats_expander",
        on_change="rerun",
    )
    if not stats.open:
        return

    with stats:
        if df.empty:
            st.info(t("stats_no_events", lang))
            return

        team = (
            DEFAULT_TEAM_NAME
            if st.session_state.get("ingest_only_nmky", True)
            else None
        )
        labels = get_stats_column_labels(lang)
        zone_labels = get_shot_zone_labels(lang)
        result_labels = get_shot_result_labels(lang)

        summary = player_summary(
            df,
            team=team,
            unknown_player_label=t("stats_unknown_player", lang),
        )
        st.subheader(t("stats_player_summary_header", lang))
        if summary.empty:
            st.info(t("stats_no_events", lang))
        else:
            st.dataframe(
                summary.rename(columns=labels),
                width="stretch",
                hide_index=True,
                alt=t("stats_summary_alt", lang),
            )

        st.subheader(t("stats_shot_chart_header", lang))
        st.caption(t("stats_shot_chart_note", lang))
        chart = shot_chart_data(df, team=team)
        if chart.empty:
            st.info(t("stats_no_shots", lang))
            return

        display = chart.copy()
        display["zone"] = display["zone"].map(zone_labels).fillna(display["zone"])
        display["result"] = display["result"].map(result_labels).fillna(
            display["result"]
        )
        display = display.rename(columns=labels)
        st.scatter_chart(
            display,
            x=labels["x"],
            y=labels["y"],
            color=labels["result"],
            height=340,
            alt=t("stats_shot_chart_alt", lang),
        )


def render_tab_chapters_and_video(lang: str, ffmpeg_ok: bool) -> None:
    """Tab 4: Filtering, YouTube Chapters, and Highlight MP4 generation."""
    st.header(t("export_header", lang))
    df: pd.DataFrame = st.session_state["events_df"]

    if df.empty:
        st.info(t("sync_need_data", lang))
        return

    synced_only = df[df["video_timestamp"].astype(str).str.strip() != ""].copy()
    if synced_only.empty:
        st.warning(t("export_need_sync", lang))
        return

    filtered_df, selected_players, pre_roll, post_roll = render_filtered_selection(
        synced_only, lang
    )
    st.caption(
        t(
            "selected_events_caption",
            lang,
            shown=len(filtered_df),
            total=len(synced_only),
        )
    )
    render_statistics(filtered_df, lang)

    if filtered_df.empty:
        st.warning(t("warn_no_filtered_events", lang))
        return

    # Output 1: YouTube Chapters
    st.divider()
    st.subheader(t("chapters_subheader", lang))

    ch_col1, ch_col2 = st.columns(2)
    with ch_col1:
        shift_chapters = st.toggle(
            t("toggle_shift_chapters", lang, seconds=int(pre_roll)),
            value=True,
            help=t("shift_chapters_help", lang),
            key="toggle_shift_chapters",
        )
    with ch_col2:
        include_intro = st.toggle(
            t("toggle_include_intro", lang),
            value=True,
            key="toggle_include_intro",
        )

    chapters_text = generate_youtube_chapters(
        filtered_df,
        pre_roll_offset=pre_roll if shift_chapters else 0.0,
        include_intro_chapter=include_intro,
        intro_label=t("intro_chapter_label", lang),
        language=lang,
    )

    st.code(chapters_text, language="text")
    st.caption(
        t(
            "chapters_budget_caption",
            lang,
            count=len(chapters_text.splitlines()),
            chars=len(chapters_text),
        )
    )
    chapter_suffix = "_youtube_luvut" if lang == "fi" else "_youtube_chapters"
    st.download_button(
        t("btn_download_chapters", lang),
        data=chapters_text.encode("utf-8"),
        file_name=sanitize_filename(
            build_highlight_filename(selected_players, language=lang).replace(
                ".mp4", chapter_suffix
            )
        )
        + ".txt",
        mime="text/plain",
        icon=":material/download:",
        key="btn_download_chapters",
    )

    # Output 2: Highlight MP4 Video Compilation
    st.divider()
    st.subheader(t("video_subheader", lang))

    if not ffmpeg_ok:
        st.error(t("video_ffmpeg_error", lang))
        return

    # Quick-switch banner if a full-game cut was created in Tab 1
    fg_out = str(st.session_state.get("full_game_output_path") or "").strip()
    if fg_out and Path(fg_out).is_file():
        if str(st.session_state.get("video_path_in") or "").strip() != fg_out:
            with st.container(border=True):
                b1, b2 = st.columns([3, 1.5], vertical_alignment="center")
                b1.markdown(
                    t("export_fg_video_ready", lang, filename=Path(fg_out).name)
                )
                b2.button(
                    t("export_btn_use_fg_video", lang),
                    icon=":material/video_library:",
                    width="stretch",
                    on_click=_handle_use_fg_video_in_export,
                    args=(lang,),
                    key="btn_use_fg_video_export",
                )

    video_path_input = _render_video_source_picker(
        lang=lang,
        path_key="video_path_in",
        meta_key="video_meta",
        status_key="video_status_msg",
        browse_key="btn_browse_video",
        probe_key="btn_probe_video",
    )

    video_meta = st.session_state["video_meta"]
    video_duration = video_meta["duration_sec"] if video_meta else None

    o_col1, o_col2, o_col3 = st.columns([2.2, 0.8, 2.0], vertical_alignment="bottom")
    with o_col1:
        output_dir_input = st.text_input(
            t("output_dir_label", lang),
            placeholder=_output_dir_placeholder(lang),
            key="output_dir_in",
            persist_state="session",
        )
    with o_col2:
        st.button(
            t("btn_browse", lang),
            icon=":material/folder_open:",
            width="stretch",
            on_click=_handle_browse_output_dir,
            args=("output_dir_in", "video_status_msg", lang),
            key="btn_browse_output_dir",
        )
    with o_col3:
        match_info = st.session_state["match_info"]
        match_label = (
            f"{match_info.get('home_team', '')}_vs_{match_info.get('away_team', '')}"
            if match_info.get("away_team")
            else ""
        )
        default_filename = build_highlight_filename(
            selected_players, match_label, language=lang
        )
        st.session_state["_output_filename_auto"] = default_filename
        _sync_auto_filename(
            "output_filename_in", "output_filename_manual", default_filename
        )
        output_filename = st.text_input(
            t("output_filename_label", lang),
            key="output_filename_in",
            on_change=_mark_filename_manual,
            args=(
                "output_filename_in",
                "output_filename_manual",
                "_output_filename_auto",
            ),
        )
        if not output_filename.lower().endswith(".mp4"):
            output_filename += ".mp4"

    p_col1, p_col2 = st.columns(2)
    with p_col1:
        merge_overlaps = st.toggle(
            t("toggle_merge_overlaps", lang),
            value=True,
            key="toggle_merge_overlaps",
        )
    with p_col2:
        use_stream_copy = st.toggle(
            t("toggle_stream_copy", lang),
            value=True,
            help=t("stream_copy_help", lang),
            key="toggle_stream_copy",
        )

    clips = build_clip_specs(
        filtered_df,
        pre_roll=pre_roll,
        post_roll=post_roll,
        video_duration=video_duration,
        merge_overlaps=merge_overlaps,
        language=lang,
    )

    total_highlight_sec = sum(c.duration_sec for c in clips)
    st.markdown(
        t(
            "clips_summary",
            lang,
            count=len(clips),
            duration=format_hms(total_highlight_sec),
        )
    )

    if clips:
        preview_rows = [
            {
                t("clip_col_index", lang): i,
                t("clip_col_period", lang): c.period,
                t("clip_col_clock", lang): c.game_clock,
                t("clip_col_start", lang): format_hms(c.start_sec),
                t("clip_col_end", lang): format_hms(c.end_sec),
                t("clip_col_duration", lang): round(c.duration_sec, 1),
                t("clip_col_events", lang): c.label,
            }
            for i, c in enumerate(clips, start=1)
        ]
        with st.expander(t("preview_clips_expander", lang), expanded=False):
            st.dataframe(
                pd.DataFrame(preview_rows),
                width="stretch",
                hide_index=True,
                alt=t("preview_clips_alt", lang),
            )

    render_clip_preview(clips, video_path_input, lang)

    st.button(
        t("btn_cancel_render", lang),
        icon=":material/cancel:",
        width="content",
        key="btn_cancel_render",
        on_click=_handle_cancel_render,
    )
    if st.button(
        t("btn_create_highlight", lang),
        type="primary",
        icon=":material/movie:",
        disabled=not (clips and video_path_input.strip() and output_dir_input.strip()),
        key="btn_create_highlight",
    ):
        cancel_event = threading.Event()
        st.session_state["render_cancel_event"] = cancel_event
        output_path = Path(output_dir_input) / output_filename
        progress_bar = st.progress(0.0, text=t("progress_starting", lang))
        status_placeholder = st.empty()

        def on_progress(fraction: float, message: str) -> None:
            progress_bar.progress(min(1.0, max(0.0, fraction)), text=message)
            status_placeholder.caption(message)

        try:
            result_path = create_highlight_reel(
                video_path=video_path_input,
                clips=clips,
                output_path=output_path,
                reencode=not use_stream_copy,
                progress_callback=on_progress,
                language=lang,
                cancel_event=cancel_event,
            )
            size_mb = round(result_path.stat().st_size / (1024 * 1024), 1)
            st.success(
                t("highlight_created", lang, path=result_path, size_mb=size_mb)
            )
        except Exception as exc:
            st.error(t("highlight_error", lang, error=exc))


def main() -> None:
    """Application entrypoint."""
    st.set_page_config(
        page_title="Oulun NMKY – Video Analysis",
        page_icon=":material/sports_basketball:",
        layout="wide",
    )
    init_session_state()
    lang, ffmpeg_ok, _ = render_sidebar()

    # Persist early in the run (right after the sidebar) so filter/sidebar
    # changes survive a refresh even while slow tab rendering (thumbnails) runs.
    _persist_session_snapshot()

    # While the file picker is open, render only the dialog (fast navigation).
    if st.session_state.get("_browser_open"):
        _render_file_browser(lang)
        return

    st.title(f":material/sports_basketball: {t('app_title', lang)}")
    st.caption(t("app_caption", lang))

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            t("tab_full_game", lang),
            t("tab_ingestion", lang),
            t("tab_sync", lang),
            t("tab_export", lang),
        ]
    )

    with tab1:
        render_tab_full_game(lang, ffmpeg_ok=ffmpeg_ok)
    with tab2:
        render_tab_ingestion(lang)
    with tab3:
        render_tab_sync(lang)
    with tab4:
        render_tab_chapters_and_video(lang, ffmpeg_ok=ffmpeg_ok)

    # Mount the server-side file/folder picker when a Browse button opened it.
    _render_file_browser(lang)

    # Snapshot the working session after every rerun so F5 / a restart resumes.
    _persist_session_snapshot()


if __name__ == "__main__":
    main()
