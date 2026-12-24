"""AI Smart Coaching Assistant module for basketball action and tactical recognition.

Uses Gemini 3.8 Flash (or configured multimodal vision model) to recognize
basketball events directly from video:
- Tactical sets (e.g. Pick-and-roll defense coverages: Drop, Switch, Hedge, Blitz, Ice)
- Player spotlights (e.g. Steals, Offensive Rebounds, Scoring, Contests for #3, #8, etc.)
- Game highlights (3-pointers, dunks, blocks, fast breaks, buzzer beaters)
- Custom coach queries

Events are parsed and converted to canonical event DataFrames compatible with
`src/video_processor.py` for instant highlight compilation and YouTube chapters.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import pandas as pd
import requests

from src.scraper import EVENT_COLUMNS
from src.sync import format_hms, parse_hms
from src.video_processor import find_ffmpeg_binary, probe_video

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_COACH_MODEL = "gemini-3.8-flash"
GEMINI_GENERATE_URL_TEMPLATE = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)
GEMINI_FILES_UPLOAD_URL = "https://generativelanguage.googleapis.com/upload/v1beta/files"
GEMINI_FILES_GET_URL = "https://generativelanguage.googleapis.com/v1beta/{name}"
GEMINI_FILES_DELETE_URL = "https://generativelanguage.googleapis.com/v1beta/{name}"

AVAILABLE_COACH_MODELS: list[dict[str, Any]] = [
    {
        "id": "gemini-3.8-flash",
        "name": "Gemini 3.8 Flash",
        "badge": "Recommended / Fast",
        "badge_fi": "Suositeltu / Nopea",
        "cost_per_1m": 0.75,
        "free_tier": True,
        "phase": "both",
        "description_en": "Fast, highly intelligent and vision-optimized. Ideal for game flow, timeouts, and standard highlights.",
        "description_fi": "Nopea, älykäs ja videolle optimoitu. Ihanteellinen peliajan, aikalisien ja ottelutoimintojen tunnistukseen.",
    },
    {
        "id": "gemini-3.5-flash-lite",
        "name": "Gemini 3.5 Flash-Lite",
        "badge": "Lowest Cost / Ultra-Fast",
        "badge_fi": "Edullisin / Erittäin nopea",
        "cost_per_1m": 0.30,
        "free_tier": True,
        "phase": "phase1",
        "description_en": "Ultra-lightweight and fastest. Best budget choice for Phase 1 period boundaries and timeout detection.",
        "description_fi": "Erittäin kevyt ja nopea. Edullisin vaihtoehto vaiheen 1 peliajan ja aikalisien tunnistukseen.",
    },
    {
        "id": "gemini-flash-latest",
        "name": "Gemini Flash Latest",
        "badge": "Auto-Updating Flash",
        "badge_fi": "Päivittyvä Flash",
        "cost_per_1m": 0.75,
        "free_tier": True,
        "phase": "phase1",
        "description_en": "Always points to the newest stable Flash multimodal model.",
        "description_fi": "Osoittaa aina uusimpaan vakaaseen Flash-videomalliin.",
    },
    {
        "id": "gemini-pro-latest",
        "name": "Gemini Pro Latest",
        "badge": "Deep Tactical Pro",
        "badge_fi": "Syvä taktinen Pro",
        "cost_per_1m": 2.00,
        "free_tier": False,
        "phase": "phase2",
        "description_en": "High-intelligence reasoning for subtle basketball nuances: pick-and-roll defense (drop, switch, hedge), off-ball screens, help rotations.",
        "description_fi": "Huipputason päättelykyky taktisiin hienouksiin: skriinipuolustus (drop, switch, hedge), heittotilojen luonti, apupuolustus.",
    },
    {
        "id": "gemini-3.1-pro-preview",
        "name": "Gemini 3.1 Pro",
        "badge": "Advanced Pro",
        "badge_fi": "Edistynyt Pro",
        "cost_per_1m": 2.00,
        "free_tier": False,
        "phase": "phase2",
        "description_en": "Advanced reasoning pro model for detailed tactical breakdown and multi-player action tracking.",
        "description_fi": "Edistynyt Pro-päättelymalli yksityiskohtaiseen taktiikka-analyysiin ja useamman pelaajan toimintaseurantaan.",
    },
    {
        "id": "gemini-4-neon",
        "name": "Gemini 4 Neon",
        "badge": "Flagship SOTA Nuance",
        "badge_fi": "Huippuluokan SOTA",
        "cost_per_1m": 3.00,
        "free_tier": False,
        "phase": "phase2",
        "description_en": "State-of-the-art flagship multimodal reasoning for maximum tactical depth, defensive schemes, and player recognition.",
        "description_fi": "Huippuluokan lippulaivamalli maksimaaliseen taktiseen syvyyteen, puolustuskuvioihin ja pelaajatunnistukseen.",
    },
]


def get_model_badge(model: Mapping[str, Any], language: str = "en") -> str:
    """Return the localized short badge for a coach model entry."""
    if str(language).lower().startswith("fi"):
        return str(model.get("badge_fi") or model.get("badge") or "")
    return str(model.get("badge") or "")


def estimate_analysis_cost(
    duration_sec: float,
    model_id: str = DEFAULT_GEMINI_COACH_MODEL,
    target_fps: float = 1.0,
) -> dict[str, Any]:
    """Calculate estimated token count and USD cost for analyzing video of duration_sec."""
    tokens_per_second = 260.0 * target_fps
    prompt_overhead_tokens = 2500
    est_tokens = int(max(0.0, duration_sec) * tokens_per_second + prompt_overhead_tokens)

    model_info = next((m for m in AVAILABLE_COACH_MODELS if m["id"] == model_id), None)
    cost_per_1m = model_info["cost_per_1m"] if model_info else 0.15
    free_tier = model_info["free_tier"] if model_info else True

    est_cost_usd = (est_tokens / 1_000_000.0) * cost_per_1m

    return {
        "duration_sec": duration_sec,
        "est_tokens": est_tokens,
        "est_cost_usd": est_cost_usd,
        "free_tier_eligible": free_tier,
        "cost_per_1m": cost_per_1m,
        "model_id": model_id,
        "model_name": model_info["name"] if model_info else model_id,
    }


def _optimized_video_cache_dir() -> Path:
    temp_dir = Path(tempfile.gettempdir()) / "opencode_ai_coach"
    temp_dir.mkdir(parents=True, exist_ok=True)
    return temp_dir


def optimized_video_cache_key(
    video_path: str | Path, target_fps: float = 1.0, max_dimension: int = 1280
) -> str:
    """Return a stable fingerprint for a source video + optimization settings.

    Including path, size, mtime, fps and dimension prevents a cached clip from a
    different (e.g. trimmed) video with the same basename being reused.
    """
    in_p = Path(video_path).resolve()
    st = in_p.stat()
    payload = "|".join(
        (
            str(in_p),
            str(st.st_size),
            str(st.st_mtime_ns),
            f"{float(target_fps):.3f}",
            str(int(max_dimension)),
        )
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def optimized_video_cache_path(
    video_path: str | Path, target_fps: float = 1.0, max_dimension: int = 1280
) -> Path:
    """Return the deterministic cache path for an optimized video."""
    in_p = Path(video_path).resolve()
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", in_p.stem).strip("_")[:60] or "video"
    key = optimized_video_cache_key(in_p, target_fps, max_dimension)
    return _optimized_video_cache_dir() / f"opt_{stem}_{key}.mp4"


def _is_valid_optimized_video(path: Path) -> bool:
    """Return True when `path` is a readable video with real content."""
    try:
        if not path.is_file() or path.stat().st_size < 256:
            return False
        meta = probe_video(path)
    except Exception:
        return False
    try:
        return float(meta.get("duration_sec") or 0.0) > 0.0 and int(
            meta.get("width") or 0
        ) > 0
    except (TypeError, ValueError):
        return False


def find_reusable_optimized_video(
    video_path: str | Path, target_fps: float = 1.0, max_dimension: int = 1280
) -> Path | None:
    """Return the cached optimized video for `video_path` if it is still valid."""
    in_p = Path(video_path).resolve()
    if not in_p.is_file():
        return None
    try:
        out_p = optimized_video_cache_path(in_p, target_fps, max_dimension)
    except OSError:
        return None
    if _is_valid_optimized_video(out_p):
        return out_p
    return None


def get_or_create_optimized_video(
    video_path: str | Path,
    target_fps: float = 1.0,
    max_dimension: int = 1280,
    cancel_event: threading.Event | None = None,
    progress_callback: Callable[[float], None] | None = None,
) -> tuple[Path, bool]:
    """Return path to an optimized (1 fps) video, reusing a valid cached copy.

    The cache key includes the resolved path, file size, mtime and optimization
    settings, and cached files are validated with `probe_video` before reuse.
    Legacy `opt_fg_{stem}.mp4` files are ignored.

    Returns (optimized_path, was_reused).
    """
    in_p = Path(video_path).resolve()
    reusable = find_reusable_optimized_video(in_p, target_fps, max_dimension)
    if reusable is not None:
        if progress_callback:
            progress_callback(1.0)
        return reusable, True

    out_p = optimized_video_cache_path(in_p, target_fps, max_dimension)
    downsampled = downsample_video_for_ai(
        input_path=in_p,
        output_path=out_p,
        target_fps=target_fps,
        max_dimension=max_dimension,
        cancel_event=cancel_event,
        progress_callback=progress_callback,
    )
    return downsampled, False

_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*(?P<body>.*?)\s*```\s*$",
    re.DOTALL | re.IGNORECASE,
)


class AICoachError(RuntimeError):
    """Base error raised by AI Coach operations."""


class AICoachConfigError(AICoachError):
    """Raised when configuration or input files are missing."""


class AICoachUploadError(AICoachError):
    """Raised when uploading video to Google Files API fails."""


class AICoachInferenceError(AICoachError):
    """Raised when Gemini generation fails or returns an error status."""


class AICoachTimeoutError(AICoachError):
    """Raised when an API or processing step exceeds the configured timeout."""


class AICoachCancelledError(AICoachError):
    """Raised when an operation is cancelled by the user."""


class CoachPreset(str, Enum):
    """Supported coaching analysis presets."""

    TACTICAL_PNR = "tactical_pnr"
    PLAYER_SPOTLIGHT = "player_spotlight"
    HIGHLIGHTS = "highlights"
    CUSTOM = "custom"


@dataclass
class CoachingEvent:
    """Represents a single tactical or player event recognized from video."""

    video_timestamp: str
    video_end_timestamp: str = ""
    period: int | None = None
    game_clock: str = ""
    team: str = "Oulun NMKY"
    player_number: str = ""
    player_name: str = ""
    category: str = "tactical"
    event_type: str = "pnr_defense"
    sub_type: str = ""
    outcome: str = ""
    description: str = ""
    verified_status: str = "ai_coach"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


COACHING_RESPONSE_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "video_timestamp": {
                "type": "string",
                "description": "Start timestamp of the action in HH:MM:SS or MM:SS format.",
            },
            "video_end_timestamp": {
                "type": "string",
                "description": "End timestamp of the action in HH:MM:SS or MM:SS format.",
            },
            "period": {
                "type": "integer",
                "description": "Quarter (1-4) or overtime (5+) if known, else null.",
            },
            "team": {
                "type": "string",
                "description": "Team name or jersey shade (e.g. Oulun NMKY, White, Dark).",
            },
            "player_number": {
                "type": "string",
                "description": "Jersey number if identifiable (e.g. '3', '8'), else empty string.",
            },
            "player_name": {
                "type": "string",
                "description": "Player name or role (e.g. '#3 Guard', 'Big man'), else empty string.",
            },
            "category": {
                "type": "string",
                "enum": ["tactical", "scoring", "rebound", "defense", "turnover"],
            },
            "event_type": {
                "type": "string",
                "description": "Specific action, e.g. pnr_defense, steal, offensive_rebound, 3pt_made, block.",
            },
            "sub_type": {
                "type": "string",
                "description": "Coverage or technique: drop, switch, hedge, blitz, under, ice, floater, putback.",
            },
            "outcome": {
                "type": "string",
                "description": "Result of the play: e.g. Defensive Stop, Points Allowed, Foul, Bucket, Turnover.",
            },
            "description": {
                "type": "string",
                "description": "Concise coaching description explaining what happened.",
            },
        },
        "required": ["video_timestamp", "category", "event_type", "description"],
    },
}


def build_coaching_prompt(
    preset: CoachPreset | str,
    team_name: str = "Oulun NMKY",
    target_players: Sequence[str] | None = None,
    custom_query: str = "",
    language: str = "en",
) -> str:
    """Build the structured coaching prompt according to preset and target options."""
    preset_val = preset.value if isinstance(preset, CoachPreset) else str(preset)
    lang_instruction = (
        "Write all event descriptions and outcomes in Finnish."
        if language == "fi"
        else "Write all event descriptions and outcomes in English."
    )

    if preset_val == CoachPreset.TACTICAL_PNR.value:
        return (
            f"You are a professional basketball video coordinator and scout analyzing game film. "
            f"The team of interest is '{team_name}'. {lang_instruction}\n"
            f"Analyze the entire video and detect every ball screen / pick-and-roll (P&R) action "
            f"executed against {team_name}'s defense.\n"
            f"For each pick-and-roll sequence:\n"
            f"1. video_timestamp: Time when the screen is set or ball-handler initiates action.\n"
            f"2. video_end_timestamp: Time when the play finishes (shot, pass out, foul, or stop).\n"
            f"3. category: 'tactical'\n"
            f"4. event_type: 'pnr_defense'\n"
            f"5. sub_type: Identify the defensive scheme used by {team_name}: 'drop', 'switch', 'hedge', 'blitz', 'under', or 'ice'.\n"
            f"6. outcome: 'Defensive Stop', 'Points Allowed', 'Shooting Foul', 'Turnover Forced', etc.\n"
            f"7. player_number: Identify jersey numbers of the involved defenders (e.g. guard & big) if visible.\n"
            f"8. description: Detailed coaching explanation of defender positioning, execution, and rotation."
        )

    if preset_val == CoachPreset.PLAYER_SPOTLIGHT.value:
        players_str = ", ".join(f"#{p.strip('#')}" for p in (target_players or ["3", "8"]))
        return (
            f"You are a professional basketball video analyst. {lang_instruction}\n"
            f"Focus on {team_name} player(s): {players_str}.\n"
            f"Detect all key basketball actions involving these specific players:\n"
            f"- Defensive steals, deflections, on-ball contests, and blocks\n"
            f"- Offensive and defensive rebounds (specifically flag offensive rebounds and putbacks)\n"
            f"- Field goal attempts (made and missed layups, floaters, 2pt, and 3pt shots)\n"
            f"- Assists and high-impact passes\n"
            f"For each detected action:\n"
            f"1. video_timestamp & video_end_timestamp: Exact start and finish timestamps.\n"
            f"2. player_number: The player's jersey number.\n"
            f"3. category: 'defense', 'rebound', 'scoring', or 'tactical'.\n"
            f"4. event_type: 'steal', 'offensive_rebound', 'defensive_rebound', '3pt_made', 'assist', etc.\n"
            f"5. description: Clear coaching note on the player's execution, effort, and positioning."
        )

    if preset_val == CoachPreset.HIGHLIGHTS.value:
        return (
            f"You are an expert sports highlight editor. {lang_instruction}\n"
            f"Analyze this basketball game for {team_name} and identify all game highlights:\n"
            f"- Made three-point shots (catch-and-shoot, off-dribble, deep threes)\n"
            f"- Dunks, acrobatic layups, and and-one finishes\n"
            f"- Highlight blocks, steals leading to fast-break points\n"
            f"- Buzzer beaters or clutch end-of-quarter possessions\n"
            f"For each highlight:\n"
            f"1. video_timestamp & video_end_timestamp: Tight bounds around the play (include build-up).\n"
            f"2. player_number: Jersey number of the key player if visible.\n"
            f"3. event_type: '3pt_made', 'dunk', 'fast_break', 'block', 'steal', etc.\n"
            f"4. description: Exciting, descriptive title of the play for YouTube chapters."
        )

    # Custom prompt
    query = custom_query.strip() or "Detect key basketball plays and tactical sequences."
    return (
        f"You are a professional basketball video coordinator. {lang_instruction}\n"
        f"Team: {team_name}.\n"
        f"Task: {query}\n"
        f"Return all identified events with exact video timestamps matching the schema."
    )


def downsample_video_for_ai(
    input_path: str | Path,
    output_path: str | Path,
    target_fps: float = 1.0,
    max_dimension: int = 1280,
    crf: int = 32,
    cancel_event: threading.Event | None = None,
    progress_callback: Callable[[float], None] | None = None,
) -> Path:
    """Downsample a full-size match video into a compact AI-optimized video.

    Reduces 2.5 GB games down to ~50-150 MB at 1 fps and 720p without audio,
    making cloud upload fast (10-30s) while preserving full visual clarity for AI.
    """
    in_p = Path(input_path).resolve()
    out_p = Path(output_path).resolve()
    if not in_p.is_file():
        raise AICoachConfigError(f"Input video file not found: {in_p}")

    ffmpeg = find_ffmpeg_binary("ffmpeg")
    if not ffmpeg:
        raise AICoachConfigError("FFmpeg binary not found on system PATH.")

    out_p.parent.mkdir(parents=True, exist_ok=True)

    # Filter: scale so longest side is max_dimension, downsample to target_fps
    vf = f"scale='min({max_dimension},iw)':-2,fps={target_fps}"

    total_sec = 0.0
    try:
        meta = probe_video(in_p)
        total_sec = float(meta.get("duration_sec", 0.0))
    except Exception:
        total_sec = 0.0

    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(in_p),
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        str(crf),
        "-an",  # Strip audio for ultra-compact payload
        "-progress",
        "pipe:1",
        "-nostats",
        str(out_p),
    ]

    with tempfile.TemporaryFile() as stderr_file:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=stderr_file,
            text=True,
            bufsize=1,
        )

        try:
            if proc.stdout:
                for line in proc.stdout:
                    if cancel_event is not None and cancel_event.is_set():
                        proc.terminate()
                        try:
                            proc.wait(timeout=3)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                        if out_p.exists():
                            out_p.unlink(missing_ok=True)
                        raise AICoachCancelledError("Video downsampling cancelled by user.")

                    line_s = line.strip()
                    if total_sec > 0:
                        if line_s.startswith("out_time_us="):
                            try:
                                us = int(line_s.split("=", 1)[1])
                                sec = us / 1_000_000.0
                                if progress_callback is not None:
                                    progress_callback(min(0.99, max(0.01, sec / total_sec)))
                            except (ValueError, IndexError):
                                pass
                        elif line_s.startswith("out_time="):
                            try:
                                val = line_s.split("=", 1)[1].strip()
                                sec = parse_hms(val)
                                if progress_callback is not None:
                                    progress_callback(min(0.99, max(0.01, sec / total_sec)))
                            except Exception:
                                pass
                    elif progress_callback is not None:
                        progress_callback(0.5)

            proc.wait()

            if cancel_event is not None and cancel_event.is_set():
                if out_p.exists():
                    out_p.unlink(missing_ok=True)
                raise AICoachCancelledError("Video downsampling cancelled by user.")

            if proc.returncode != 0:
                stderr_file.seek(0)
                err_bytes = stderr_file.read()
                err_msg = err_bytes.decode("utf-8", errors="replace") if err_bytes else "Unknown error"
                raise AICoachError(f"FFmpeg downsample failed (exit code {proc.returncode}): {err_msg[-400:]}")

        finally:
            if proc.poll() is None:
                proc.kill()

    if not out_p.is_file() or out_p.stat().st_size == 0:
        raise AICoachError("FFmpeg finished but output video file was not created or is empty.")

    if progress_callback is not None:
        progress_callback(1.0)

    return out_p


def upload_video_to_gemini(
    video_path: str | Path,
    api_key: str,
    display_name: str = "basketball_match",
    timeout: float = 600.0,
    cancel_event: threading.Event | None = None,
    progress_callback: Callable[[str, float], None] | None = None,
    session: Any = None,
) -> dict[str, Any]:
    """Upload a video file to Google Files API using resumable protocol.

    Polls until file state becomes 'ACTIVE'. Returns file metadata dictionary
    containing 'name', 'uri', and 'mimeType'.
    """
    path = Path(video_path).resolve()
    if not path.is_file():
        raise AICoachConfigError(f"Video file to upload does not exist: {path}")

    file_size = path.stat().st_size
    if file_size == 0:
        raise AICoachConfigError(f"Video file is empty: {path}")

    http = session if session is not None else requests

    if progress_callback:
        progress_callback("Initiating upload...", 0.05)

    # Step 1: Start resumable upload session
    init_headers = {
        "x-goog-api-key": api_key.strip(),
        "X-Goog-Upload-Protocol": "resumable",
        "X-Goog-Upload-Command": "start",
        "X-Goog-Upload-Header-Content-Length": str(file_size),
        "X-Goog-Upload-Header-Content-Type": "video/mp4",
        "Content-Type": "application/json",
    }
    init_payload = {"file": {"display_name": display_name}}

    try:
        init_res = http.post(
            GEMINI_FILES_UPLOAD_URL,
            headers=init_headers,
            json=init_payload,
            timeout=30.0,
        )
    except requests.RequestException as exc:
        raise AICoachUploadError(f"Failed to initiate file upload session: {exc}") from exc

    if init_res.status_code != 200:
        raise AICoachUploadError(
            f"Google Files API rejected upload start (HTTP {init_res.status_code}): {init_res.text[:300]}"
        )

    upload_url = init_res.headers.get("x-goog-upload-url")
    if not upload_url:
        raise AICoachUploadError("Upload URL missing from Google Files API response headers.")

    if cancel_event and cancel_event.is_set():
        raise AICoachCancelledError("Upload cancelled before data transfer.")

    # Step 2: Upload binary data
    if progress_callback:
        progress_callback("Uploading video bytes to Google AI Studio...", 0.20)

    upload_headers = {
        "Content-Length": str(file_size),
        "X-Goog-Upload-Offset": "0",
        "X-Goog-Upload-Command": "upload, finalize",
    }

    try:
        with open(path, "rb") as f:
            upload_res = http.post(
                upload_url,
                headers=upload_headers,
                data=f,
                timeout=timeout,
            )
    except requests.RequestException as exc:
        raise AICoachUploadError(f"Video data upload failed: {exc}") from exc

    if upload_res.status_code not in (200, 201):
        raise AICoachUploadError(
            f"Video upload failed (HTTP {upload_res.status_code}): {upload_res.text[:300]}"
        )

    try:
        upload_data = upload_res.json()
        file_meta = upload_data.get("file", upload_data)
        file_name = file_meta["name"]  # e.g. "files/abc123"
        file_uri = file_meta.get("uri", "")
    except (KeyError, ValueError, json.JSONDecodeError) as exc:
        raise AICoachUploadError(f"Malformed JSON from upload response: {upload_res.text[:300]}") from exc

    # Step 3: Wait for file processing (state -> ACTIVE)
    if progress_callback:
        progress_callback("Google AI is processing video frames...", 0.75)

    get_url = GEMINI_FILES_GET_URL.format(name=file_name)
    get_headers = {"x-goog-api-key": api_key.strip()}

    start_wait = time.time()
    max_wait = 360.0  # 6 minutes max processing wait
    poll_interval = 3.0

    while time.time() - start_wait < max_wait:
        if cancel_event and cancel_event.is_set():
            delete_gemini_file(file_name, api_key, session=session)
            raise AICoachCancelledError("Cancelled while waiting for video processing.")

        time.sleep(poll_interval)
        try:
            status_res = http.get(get_url, headers=get_headers, timeout=20.0)
        except requests.RequestException:
            continue

        if status_res.status_code == 200:
            status_meta = status_res.json()
            state = status_meta.get("state")
            if state == "ACTIVE":
                if progress_callback:
                    progress_callback("Video is ready for AI analysis!", 1.0)
                return {
                    "name": file_name,
                    "uri": status_meta.get("uri") or file_uri,
                    "mime_type": status_meta.get("mimeType", "video/mp4"),
                }
            if state == "FAILED":
                err = status_meta.get("error", {})
                raise AICoachUploadError(f"Google video processing failed: {err}")

    raise AICoachTimeoutError(f"Timed out waiting for video file {file_name} to become ACTIVE.")


def delete_gemini_file(
    file_name: str,
    api_key: str,
    session: Any = None,
) -> bool:
    """Delete a temporary video file from Google Files API storage."""
    if not file_name or not api_key:
        return False
    url = GEMINI_FILES_DELETE_URL.format(name=file_name)
    headers = {"x-goog-api-key": api_key.strip()}
    http = session if session is not None else requests
    try:
        res = http.delete(url, headers=headers, timeout=15.0)
        return res.status_code in (200, 204)
    except requests.RequestException:
        logger.warning("Failed to delete Gemini temporary file: %s", file_name, exc_info=True)
        return False


def query_ai_coach(
    file_uri: str,
    api_key: str,
    prompt: str,
    model: str = DEFAULT_GEMINI_COACH_MODEL,
    mime_type: str = "video/mp4",
    timeout: float = 480.0,
    session: Any = None,
) -> list[dict[str, Any]]:
    """Send video reference and coaching prompt to Gemini and return parsed event objects.

    Uses Gemini 3.8 Flash with `responseMimeType: application/json` and `responseSchema`.
    """
    key = api_key.strip()
    if not key:
        raise AICoachConfigError("Gemini API key is required.")

    model_id = (model or DEFAULT_GEMINI_COACH_MODEL).strip()
    url = GEMINI_GENERATE_URL_TEMPLATE.format(model=model_id)

    headers = {
        "x-goog-api-key": key,
        "Content-Type": "application/json",
    }

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {
                        "file_data": {
                            "mime_type": mime_type,
                            "file_uri": file_uri,
                        }
                    },
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
            "responseSchema": COACHING_RESPONSE_SCHEMA,
        },
    }

    http = session if session is not None else requests
    try:
        response = http.post(url, headers=headers, json=payload, timeout=timeout)
    except requests.Timeout as exc:
        raise AICoachTimeoutError(f"Gemini coaching query timed out ({timeout}s).") from exc
    except requests.RequestException as exc:
        raise AICoachInferenceError(f"Gemini API request failed: {exc}") from exc

    if response.status_code == 429:
        raise AICoachInferenceError("Gemini API rate limit exceeded (HTTP 429). Please wait a moment.")
    if response.status_code >= 500:
        raise AICoachInferenceError(f"Gemini server error (HTTP {response.status_code}).")
    if response.status_code != 200:
        raise AICoachInferenceError(
            f"Gemini API returned error (HTTP {response.status_code}): {response.text[:400]}"
        )

    try:
        resp_json = response.json()
    except Exception as exc:
        raise AICoachInferenceError(f"Failed to decode Gemini response JSON: {exc}") from exc

    return parse_ai_coach_response(resp_json)


def parse_ai_coach_response(payload: Mapping[str, Any] | Sequence[Any]) -> list[dict[str, Any]]:
    """Parse and normalize the JSON response returned by the AI Coach.

    Extracts items from the Gemini candidate structure and ensures timestamps,
    event categories, and descriptions are valid.
    """
    raw_list: Any = None

    if isinstance(payload, Mapping) and "candidates" in payload:
        try:
            cand_text = payload["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError, TypeError) as exc:
            raise AICoachInferenceError(f"Gemini response candidate text is missing: {exc}") from exc

        if not isinstance(cand_text, str) or not cand_text.strip():
            return []

        match = _CODE_FENCE_RE.match(cand_text)
        cleaned_text = match.group("body").strip() if match else cand_text.strip()
        try:
            raw_list = json.loads(cleaned_text)
        except json.JSONDecodeError as exc:
            raise AICoachInferenceError(f"Gemini candidate text is not valid JSON: {exc}") from exc
    elif isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
        raw_list = payload
    else:
        raise AICoachInferenceError(f"Unexpected response structure: {type(payload)}")

    if not isinstance(raw_list, list):
        return []

    validated_events: list[dict[str, Any]] = []
    for item in raw_list:
        if not isinstance(item, dict):
            continue

        raw_ts = str(item.get("video_timestamp") or "").strip()
        if not raw_ts:
            continue

        try:
            sec = parse_hms(raw_ts)
            norm_ts = format_hms(sec)
        except Exception:
            # Fallback if invalid format
            norm_ts = raw_ts

        raw_end_ts = str(item.get("video_end_timestamp") or "").strip()
        norm_end_ts = ""
        if raw_end_ts:
            try:
                end_sec = parse_hms(raw_end_ts)
                norm_end_ts = format_hms(end_sec)
            except Exception:
                norm_end_ts = raw_end_ts

        raw_period = item.get("period")
        period_val: int | None = None
        if raw_period is not None:
            try:
                period_val = int(raw_period)
                if not (1 <= period_val <= 10):
                    period_val = None
            except (ValueError, TypeError):
                period_val = None

        validated_events.append(
            {
                "video_timestamp": norm_ts,
                "video_end_timestamp": norm_end_ts,
                "period": period_val if period_val is not None else 1,
                "game_clock": str(item.get("game_clock") or ""),
                "team": str(item.get("team") or "Oulun NMKY"),
                "player_number": str(item.get("player_number") or "").strip("#"),
                "player_name": str(item.get("player_name") or ""),
                "category": str(item.get("category") or "tactical"),
                "event_type": str(item.get("event_type") or "pnr_defense"),
                "sub_type": str(item.get("sub_type") or ""),
                "outcome": str(item.get("outcome") or ""),
                "description": str(item.get("description") or ""),
                "verified_status": "ai_coach",
            }
        )

    # Sort strictly by timestamp
    def _sort_key(e: dict[str, Any]) -> float:
        try:
            return parse_hms(e["video_timestamp"])
        except Exception:
            return 0.0

    validated_events.sort(key=_sort_key)
    return validated_events


def coaching_events_to_df(events: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Convert raw coaching event dictionaries into a canonical DataFrame."""
    if not events:
        df = pd.DataFrame(columns=EVENT_COLUMNS)
        # Add extra coaching columns
        df["video_end_timestamp"] = pd.Series(dtype=str)
        df["category"] = pd.Series(dtype=str)
        df["sub_type"] = pd.Series(dtype=str)
        df["outcome"] = pd.Series(dtype=str)
        return df

    df = pd.DataFrame(list(events))

    # Ensure all canonical EVENT_COLUMNS exist
    for col in EVENT_COLUMNS:
        if col not in df.columns:
            df[col] = ""

    # Ensure coaching-specific columns exist
    for col in ("video_end_timestamp", "category", "sub_type", "outcome"):
        if col not in df.columns:
            df[col] = ""

    # Sort columns cleanly with canonical columns first
    ordered_cols = EVENT_COLUMNS + [
        c for c in ("video_end_timestamp", "category", "sub_type", "outcome") if c not in EVENT_COLUMNS
    ]
    other_cols = [c for c in df.columns if c not in ordered_cols]
    return df[ordered_cols + other_cols]


@dataclass
class PeriodBoundary:
    """Start and end video timestamps for a quarter or overtime period."""

    period: int
    start_timestamp: str
    end_timestamp: str


@dataclass
class StoppageInterval:
    """A dead-time segment (timeout, quarter break, halftime, or prolonged delay)."""

    stoppage_type: str  # "timeout", "halftime", "quarter_break", "delay"
    start_timestamp: str
    end_timestamp: str
    period: int | None = None
    description: str = ""


@dataclass
class GameFlowAnalysis:
    """Timeline decomposition of a match into active play and dead-time."""

    tipoff_timestamp: str
    periods: list[PeriodBoundary] = field(default_factory=list)
    stoppages: list[StoppageInterval] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tipoff_timestamp": self.tipoff_timestamp,
            "periods": [asdict(p) for p in self.periods],
            "stoppages": [asdict(s) for s in self.stoppages],
        }


GAME_FLOW_SCHEMA = {
    "type": "object",
    "properties": {
        "tipoff_timestamp": {
            "type": "string",
            "description": "Exact video timestamp (HH:MM:SS or MM:SS) of the opening tip-off / jump ball in Q1.",
        },
        "periods": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "period": {
                        "type": "integer",
                        "description": "Period number: 1 for Q1, 2 for Q2, 3 for Q3, 4 for Q4, 5+ for OT.",
                    },
                    "start_timestamp": {
                        "type": "string",
                        "description": "Start timestamp of this period in HH:MM:SS format.",
                    },
                    "end_timestamp": {
                        "type": "string",
                        "description": "End timestamp of this period in HH:MM:SS format.",
                    },
                },
                "required": ["period", "start_timestamp", "end_timestamp"],
            },
        },
        "stoppages": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "stoppage_type": {
                        "type": "string",
                        "enum": ["timeout", "halftime", "quarter_break", "delay"],
                    },
                    "period": {"type": "integer"},
                    "start_timestamp": {"type": "string"},
                    "end_timestamp": {"type": "string"},
                    "description": {"type": "string"},
                },
                "required": ["stoppage_type", "start_timestamp", "end_timestamp"],
            },
        },
    },
    "required": ["tipoff_timestamp", "periods"],
}


def build_game_flow_prompt(team_name: str = "Oulun NMKY", language: str = "en") -> str:
    """Build prompt to detect tipoff, period boundaries, and timeouts."""
    lang_instruction = (
        "Kirjoita kaikki kuvaukset suomeksi."
        if language == "fi"
        else "Write all descriptions in English."
    )
    return (
        f"You are a professional basketball video analyst analyzing full match footage ({team_name}). "
        f"{lang_instruction}\n"
        f"Identify the game flow timeline and all dead-time windows to create a condensed, dead-time-free replay:\n"
        f"1. tipoff_timestamp: The exact video timestamp (HH:MM:SS) of the opening jump ball / tip-off in Quarter 1.\n"
        f"2. periods: For each quarter (1 to 4, plus any OT), give the exact start_timestamp and end_timestamp (horn/buzzer).\n"
        f"3. stoppages: Identify all timeouts (30s or 60s team timeouts where play stops and teams gather at benches/huddles), "
        f"halftime, quarter breaks, and major delays (injuries/equipment), with start_timestamp and end_timestamp.\n"
        f"Return strictly valid JSON matching the schema."
    )


def parse_game_flow_response(payload: Mapping[str, Any]) -> GameFlowAnalysis:
    """Parse and validate Gemini's game flow JSON response."""
    raw_dict: Any = None
    if isinstance(payload, Mapping) and "candidates" in payload:
        try:
            cand_text = payload["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError, TypeError) as exc:
            raise AICoachInferenceError(f"Gemini response candidate text is missing: {exc}") from exc

        if not isinstance(cand_text, str) or not cand_text.strip():
            raise AICoachInferenceError("Gemini candidate text is empty.")

        match = _CODE_FENCE_RE.match(cand_text)
        cleaned_text = match.group("body").strip() if match else cand_text.strip()
        try:
            raw_dict = json.loads(cleaned_text)
        except json.JSONDecodeError as exc:
            raise AICoachInferenceError(f"Gemini candidate text is not valid JSON: {exc}") from exc
    elif isinstance(payload, Mapping):
        raw_dict = payload
    else:
        raise AICoachInferenceError(f"Unexpected response structure: {type(payload)}")

    if not isinstance(raw_dict, dict):
        raise AICoachInferenceError("Game flow payload must be a JSON object.")

    raw_tipoff = str(raw_dict.get("tipoff_timestamp") or "").strip()
    try:
        norm_tipoff = format_hms(parse_hms(raw_tipoff)) if raw_tipoff else ""
    except Exception:
        norm_tipoff = raw_tipoff

    periods: list[PeriodBoundary] = []
    for p in raw_dict.get("periods") or []:
        if not isinstance(p, dict):
            continue
        try:
            num = int(p.get("period") or 1)
            s_ts = format_hms(parse_hms(str(p.get("start_timestamp") or "")))
            e_ts = format_hms(parse_hms(str(p.get("end_timestamp") or "")))
            periods.append(PeriodBoundary(period=num, start_timestamp=s_ts, end_timestamp=e_ts))
        except Exception:
            continue
    periods.sort(key=lambda item: item.period)

    stoppages: list[StoppageInterval] = []
    for s in raw_dict.get("stoppages") or []:
        if not isinstance(s, dict):
            continue
        try:
            stype = str(s.get("stoppage_type") or "timeout")
            s_ts = format_hms(parse_hms(str(s.get("start_timestamp") or "")))
            e_ts = format_hms(parse_hms(str(s.get("end_timestamp") or "")))
            per = int(s["period"]) if s.get("period") is not None else None
            desc = str(s.get("description") or "")
            stoppages.append(
                StoppageInterval(
                    stoppage_type=stype,
                    start_timestamp=s_ts,
                    end_timestamp=e_ts,
                    period=per,
                    description=desc,
                )
            )
        except Exception:
            continue
    stoppages.sort(key=lambda item: parse_hms(item.start_timestamp))

    return GameFlowAnalysis(
        tipoff_timestamp=norm_tipoff,
        periods=periods,
        stoppages=stoppages,
    )


def query_ai_game_flow(
    file_uri: str,
    api_key: str,
    team_name: str = "Oulun NMKY",
    model: str = DEFAULT_GEMINI_COACH_MODEL,
    mime_type: str = "video/mp4",
    timeout: float = 480.0,
    language: str = "en",
    session: Any = None,
) -> GameFlowAnalysis:
    """Query Gemini to detect the opening tip-off, periods, and timeouts."""
    key = api_key.strip()
    if not key:
        raise AICoachConfigError("Gemini API key is required.")

    model_id = (model or DEFAULT_GEMINI_COACH_MODEL).strip()
    url = GEMINI_GENERATE_URL_TEMPLATE.format(model=model_id)

    headers = {
        "x-goog-api-key": key,
        "Content-Type": "application/json",
    }

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": build_game_flow_prompt(team_name=team_name, language=language)},
                    {
                        "file_data": {
                            "mime_type": mime_type,
                            "file_uri": file_uri,
                        }
                    },
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
            "responseSchema": GAME_FLOW_SCHEMA,
        },
    }

    http = session if session is not None else requests
    try:
        response = http.post(url, headers=headers, json=payload, timeout=timeout)
    except requests.Timeout as exc:
        raise AICoachTimeoutError(f"Gemini game flow query timed out ({timeout}s).") from exc
    except requests.RequestException as exc:
        raise AICoachInferenceError(f"Gemini API request failed: {exc}") from exc

    if response.status_code != 200:
        raise AICoachInferenceError(
            f"Gemini API returned error (HTTP {response.status_code}): {response.text[:400]}"
        )

    try:
        resp_json = response.json()
    except Exception as exc:
        raise AICoachInferenceError(f"Failed to decode Gemini response JSON: {exc}") from exc

    return parse_game_flow_response(resp_json)


def build_condensed_game_clips(
    game_flow: GameFlowAnalysis | Mapping[str, Any],
    pre_tipoff_sec: float = 15.0,
    cut_timeouts: bool = True,
    stoppage_pad_before: float = 2.0,
    stoppage_pad_after: float = 2.0,
    video_duration: float | None = None,
    language: str = "en",
) -> list[Any]:
    """Build ordered ClipSpec segments starting 15s before tip-off with timeouts and breaks removed.

    Returns a list of ClipSpec objects ready for `create_highlight_reel`.
    """
    from src.video_processor import ClipSpec, format_period_label

    if isinstance(game_flow, Mapping):
        flow = parse_game_flow_response(game_flow)
    else:
        flow = game_flow

    if not flow.periods:
        return []

    tipoff_sec: float | None = None
    if flow.tipoff_timestamp:
        try:
            tipoff_sec = parse_hms(flow.tipoff_timestamp)
        except Exception:
            tipoff_sec = None

    clips: list[ClipSpec] = []

    for p in flow.periods:
        try:
            p_start = parse_hms(p.start_timestamp)
            p_end = parse_hms(p.end_timestamp)
        except Exception:
            continue

        if p_end <= p_start:
            continue

        # Period 1 starts `pre_tipoff_sec` (e.g. 15s) before the tip-off
        if p.period == 1 and tipoff_sec is not None:
            effective_start = max(0.0, tipoff_sec - max(0.0, float(pre_tipoff_sec)))
        else:
            effective_start = max(0.0, p_start - 2.0)

        effective_end = p_end + 2.0
        if video_duration and video_duration > 0:
            if effective_start >= video_duration:
                continue
            effective_end = min(video_duration, effective_end)
            if effective_end <= effective_start:
                continue

        label = format_period_label(p.period, language=language)

        if not cut_timeouts:
            clips.append(
                ClipSpec(
                    start_sec=effective_start,
                    end_sec=effective_end,
                    event_sec=p_start,
                    period=p.period,
                    game_clock="10:00" if p.period <= 4 else "05:00",
                    label=label,
                    event_count=1,
                    descriptions=[label],
                )
            )
            continue

        # Find timeouts and delays that occur strictly within this period's span
        period_stoppages = [
            s
            for s in flow.stoppages
            if s.stoppage_type in ("timeout", "delay")
            and parse_hms(s.start_timestamp) >= effective_start
            and parse_hms(s.end_timestamp) <= effective_end
            and parse_hms(s.end_timestamp) > parse_hms(s.start_timestamp)
        ]
        period_stoppages.sort(key=lambda s: parse_hms(s.start_timestamp))

        curr_start = effective_start
        for stop in period_stoppages:
            stop_start = parse_hms(stop.start_timestamp)
            stop_end = parse_hms(stop.end_timestamp)

            # Segment before the stoppage
            seg_end = min(effective_end, stop_start + max(0.0, float(stoppage_pad_before)))
            if seg_end > curr_start + 1.0:
                clips.append(
                    ClipSpec(
                        start_sec=curr_start,
                        end_sec=seg_end,
                        event_sec=curr_start,
                        period=p.period,
                        game_clock="10:00" if p.period <= 4 else "05:00",
                        label=label,
                        event_count=1,
                        descriptions=[label],
                    )
                )

            # Advance current play start to after the stoppage
            curr_start = max(curr_start, stop_end - max(0.0, float(stoppage_pad_after)))

        # Final segment of the period after last stoppage
        if curr_start < effective_end - 1.0:
            clips.append(
                ClipSpec(
                    start_sec=curr_start,
                    end_sec=effective_end,
                    event_sec=curr_start,
                    period=p.period,
                    game_clock="10:00" if p.period <= 4 else "05:00",
                    label=label,
                    event_count=1,
                    descriptions=[label],
                )
            )

    return clips

