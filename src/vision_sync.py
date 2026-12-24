"""Automatic scoreboard clock vision reader and checkpoint proposer.

Uses FFmpeg (via `extract_thumbnail`) to sample cropped scoreboard frames and
queries the Gemini REST API (`requests` only) to read visible FIBA countdown
clocks. Proposes validated, monotonically ordered sync checkpoints for human
review without modifying `EVENT_COLUMNS` or applying changes automatically.
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import tempfile
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

import requests

from src.sync import (
    DEFAULT_OVERTIME_LENGTH_SEC,
    DEFAULT_REGULATION_LENGTH_SEC,
    build_sync_configs,
    format_hms,
    parse_game_clock,
    parse_hms,
)
from src.video_processor import extract_thumbnail, probe_video

DEFAULT_GEMINI_MODEL = "gemini-4-neon"
GEMINI_API_URL_TEMPLATE = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)

_COLON_CLOCK_RE = re.compile(r"^(?P<m>\d{1,2}):(?P<s>\d{2})(?:\.\d+)?$")
_DOT_CLOCK_RE = re.compile(r"^(?P<m>\d{1,2})\.(?P<s>\d{2})$")
_ISO_CLOCK_RE = re.compile(
    r"^PT(?:(?P<m>\d{1,2})M)?(?:(?P<s>\d{1,2})(?:\.\d+)?S)?$",
    re.IGNORECASE,
)
_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*(?P<body>.*?)\s*```\s*$",
    re.DOTALL | re.IGNORECASE,
)


class VisionSyncError(RuntimeError):
    """Base error raised by scoreboard vision scanning and parsing."""


class VisionConfigError(VisionSyncError):
    """Raised when required local inputs (API key or frame file) are missing."""


class VisionRateLimitError(VisionSyncError):
    """Raised when the Gemini API returns HTTP 429 (rate limited)."""


class VisionServerError(VisionSyncError):
    """Raised when the Gemini API returns an HTTP 5xx server error."""


class VisionTimeoutError(VisionSyncError):
    """Raised when a Gemini API request times out."""


class VisionResponseError(VisionSyncError):
    """Raised when the Gemini API returns an invalid status or malformed JSON."""


@dataclass
class ScoreboardCrop:
    """Normalized ``0..1`` crop rectangle targeting the video scoreboard."""

    x: float = 0.0
    y: float = 0.0
    w: float = 1.0
    h: float = 0.25

    def __post_init__(self) -> None:
        self.x = max(0.0, min(0.99, float(self.x)))
        self.y = max(0.0, min(0.99, float(self.y)))
        self.w = max(0.01, min(1.0 - self.x, float(self.w)))
        self.h = max(0.01, min(1.0 - self.y, float(self.h)))


@dataclass
class ClockObservation:
    """Scoreboard clock reading sampled at one timestamp in the match video."""

    video_sec: float
    video_timestamp: str
    period: int | None
    game_clock: str | None
    confidence: float
    clock_running: bool | None = None
    raw_text: str = ""


@dataclass
class ProposedPeriodSync:
    """Proposed period boundaries and up to three checkpoints for human review."""

    period: int
    start_video: str
    end_video: str
    checkpoints: list[tuple[str, str]]
    observation_count: int
    warnings: list[str] = field(default_factory=list)


def observation_to_dict(observation: ClockObservation) -> dict[str, Any]:
    """Convert a `ClockObservation` to a JSON/session-state dictionary."""
    return asdict(observation)


def observation_from_dict(data: Mapping[str, Any]) -> ClockObservation:
    """Reconstruct a `ClockObservation` from a serialized dictionary."""
    raw_period = data.get("period")
    raw_clock = data.get("game_clock")
    raw_running = data.get("clock_running")
    return ClockObservation(
        video_sec=float(data.get("video_sec") or 0.0),
        video_timestamp=str(data.get("video_timestamp") or ""),
        period=int(raw_period) if raw_period is not None else None,
        game_clock=str(raw_clock) if raw_clock is not None else None,
        confidence=float(data.get("confidence") or 0.0),
        clock_running=bool(raw_running) if raw_running is not None else None,
        raw_text=str(data.get("raw_text") or ""),
    )


def proposal_to_dict(proposal: ProposedPeriodSync) -> dict[str, Any]:
    """Convert a `ProposedPeriodSync` to a JSON/session-state dictionary."""
    payload = asdict(proposal)
    payload["checkpoints"] = [
        [str(clock), str(video)] for clock, video in proposal.checkpoints
    ]
    return payload


def proposal_from_dict(data: Mapping[str, Any]) -> ProposedPeriodSync:
    """Reconstruct a `ProposedPeriodSync` from a serialized dictionary."""
    checkpoints: list[tuple[str, str]] = []
    for pair in data.get("checkpoints") or []:
        if isinstance(pair, (list, tuple)) and len(pair) >= 2:
            checkpoints.append((str(pair[0]), str(pair[1])))
    return ProposedPeriodSync(
        period=int(data["period"]),
        start_video=str(data.get("start_video") or ""),
        end_video=str(data.get("end_video") or ""),
        checkpoints=checkpoints,
        observation_count=int(data.get("observation_count") or 0),
        warnings=[str(w) for w in (data.get("warnings") or [])],
    )


def resolve_api_key(explicit_key: str | None = None) -> str:
    """Return the Gemini API key from in-memory UI input or ``GEMINI_API_KEY``.

    Never writes the key to disk, logs, or ``ProjectState``.
    """
    cleaned = (explicit_key or "").strip()
    if cleaned:
        return cleaned
    return (os.environ.get("GEMINI_API_KEY") or "").strip()


def build_crop_filter(crop: ScoreboardCrop) -> str:
    """Build an FFmpeg ``crop=...`` filter string from normalized coordinates."""
    normalized = ScoreboardCrop(crop.x, crop.y, crop.w, crop.h)
    return (
        f"crop=iw*{normalized.w:.6f}:ih*{normalized.h:.6f}"
        f":iw*{normalized.x:.6f}:ih*{normalized.y:.6f}"
    )


def _normalize_clock_value(
    raw_clock: Any, period: int | None = None
) -> str | None:
    """Normalize a clock value into ``MM:SS``, validating seconds and period bounds."""
    if not isinstance(raw_clock, str):
        return None
    cleaned = raw_clock.strip()
    if not cleaned:
        return None

    minutes: int | None = None
    seconds: int | None = None

    colon_match = _COLON_CLOCK_RE.match(cleaned)
    if colon_match:
        minutes = int(colon_match.group("m"))
        seconds = int(colon_match.group("s"))
    else:
        dot_match = _DOT_CLOCK_RE.match(cleaned)
        if dot_match:
            minutes = int(dot_match.group("m"))
            seconds = int(dot_match.group("s"))
        else:
            iso_match = _ISO_CLOCK_RE.match(cleaned)
            if iso_match and (
                iso_match.group("m") is not None or iso_match.group("s") is not None
            ):
                minutes = int(iso_match.group("m") or 0)
                seconds = int(iso_match.group("s") or 0)

    if minutes is None or seconds is None:
        return None
    if not (0 <= seconds < 60):
        return None

    max_seconds = 300 if (period is not None and period >= 5) else 600
    total_seconds = minutes * 60 + seconds
    if not (0 < total_seconds <= max_seconds):
        return None

    return f"{minutes:02d}:{seconds:02d}"


def _strip_code_fences(text: str) -> str:
    """Strip optional Markdown code fences around a JSON string."""
    match = _CODE_FENCE_RE.match(text)
    if match:
        return match.group("body").strip()
    return text.strip()


def parse_gemini_clock_response(payload: dict[str, Any]) -> dict[str, Any]:
    """Parse and validate a Gemini scoreboard response or decoded clock JSON.

    Accepts either the full Gemini ``generateContent`` JSON envelope
    (extracting ``candidates[0].content.parts[0].text`` and stripping optional
    markdown fences) or an already-parsed clock dict. Validates seconds < 60,
    total clock in ``(0, 10:00]`` for Q1–Q4 or ``(0, 05:00]`` for OT, and
    clamps ``confidence`` to ``0.0..1.0``.
    """
    if not isinstance(payload, Mapping):
        raise VisionResponseError("Gemini response payload must be a dictionary.")

    parsed: Any
    if "candidates" in payload:
        try:
            candidate_text = payload["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError, TypeError) as exc:
            raise VisionResponseError(
                "Gemini response is missing candidate text."
            ) from exc
        if not isinstance(candidate_text, str) or not candidate_text.strip():
            raise VisionResponseError("Gemini candidate text is empty.")
        try:
            parsed = json.loads(_strip_code_fences(candidate_text))
        except json.JSONDecodeError as exc:
            raise VisionResponseError(
                "Gemini candidate text is not valid JSON."
            ) from exc
    else:
        parsed = dict(payload)

    if not isinstance(parsed, Mapping):
        raise VisionResponseError("Decoded Gemini JSON must be an object.")
    if not any(
        key in parsed for key in ("game_clock", "period", "confidence", "clock_running")
    ):
        raise VisionResponseError(
            "Decoded Gemini JSON is missing expected scoreboard fields."
        )

    raw_period = parsed.get("period")
    period_val: int | None = None
    if raw_period is not None:
        if isinstance(raw_period, bool):
            raise VisionResponseError("Invalid boolean 'period' in Gemini JSON.")
        if isinstance(raw_period, int):
            period_val = raw_period
        elif isinstance(raw_period, str) and raw_period.strip().isdigit():
            period_val = int(raw_period.strip())
        else:
            raise VisionResponseError("Invalid 'period' value in Gemini JSON.")
        if not (1 <= period_val <= 10):
            period_val = None

    raw_confidence = parsed.get("confidence", 0.0)
    if isinstance(raw_confidence, bool) or not isinstance(raw_confidence, (int, float)):
        raise VisionResponseError("Invalid 'confidence' value in Gemini JSON.")
    confidence_val = max(0.0, min(1.0, float(raw_confidence)))

    raw_running = parsed.get("clock_running")
    if raw_running is None:
        clock_running_val: bool | None = None
    elif isinstance(raw_running, bool):
        clock_running_val = raw_running
    else:
        raise VisionResponseError("Invalid 'clock_running' value in Gemini JSON.")

    raw_clock = parsed.get("game_clock")
    if raw_clock is not None and not isinstance(raw_clock, str):
        raise VisionResponseError("Invalid 'game_clock' type in Gemini JSON.")
    normalized_clock = (
        _normalize_clock_value(raw_clock, period=period_val)
        if isinstance(raw_clock, str)
        else None
    )

    return {
        "period": period_val,
        "game_clock": normalized_clock,
        "confidence": confidence_val,
        "clock_running": clock_running_val,
    }


def _build_scoreboard_prompt(language: str = "en") -> str:
    """Build the strict JSON-only scoreboard extraction prompt."""
    lang_hint = (
        "Scoreboard period labels may be in Finnish (for example '1. erä', 'JE') or English."
        if language == "fi"
        else "Scoreboard period labels may be in English or Finnish (for example 'Q1', '1. erä', 'OT')."
    )
    return (
        "Read the basketball scoreboard countdown clock from this video frame. "
        f"{lang_hint} "
        "Regulation quarters count down from 10:00 to 00:00 (periods 1-4) and overtime "
        "counts down from 05:00 to 00:00 (periods 5+). Ignore shot clocks and team scores. "
        "Return ONLY JSON matching this schema with no extra text: "
        '{"period": 1|null, "game_clock": "MM:SS"|null, "confidence": 0.0, "clock_running": true|false|null}'
    )


def query_gemini_scoreboard(
    image_path: str | Path,
    api_key: str,
    model: str = DEFAULT_GEMINI_MODEL,
    timeout: float = 20,
    session: Any = None,
    language: str = "en",
) -> dict[str, Any]:
    """Read a scoreboard JPEG via the Gemini REST API and return parsed clock fields.

    Sends the API key exclusively in the ``x-goog-api-key`` header (never in the
    URL query string) and requests ``responseMimeType: "application/json"`` inside
    ``generationConfig``. Raises typed ``VisionSyncError`` subclasses on failure.
    """
    key = resolve_api_key(api_key)
    if not key:
        raise VisionConfigError("Gemini API key is required.")

    path = Path(image_path)
    if not path.is_file():
        raise VisionConfigError(f"Frame image file not found: {path}")
    image_bytes = path.read_bytes()
    if not image_bytes:
        raise VisionConfigError(f"Frame image file is empty: {path}")

    model_id = (model or DEFAULT_GEMINI_MODEL).strip()
    url = GEMINI_API_URL_TEMPLATE.format(model=model_id)
    headers = {
        "x-goog-api-key": key,
        "Content-Type": "application/json",
    }
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": _build_scoreboard_prompt(language)},
                    {
                        "inline_data": {
                            "mime_type": "image/jpeg",
                            "data": base64.b64encode(image_bytes).decode("ascii"),
                        }
                    },
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.0,
            "responseMimeType": "application/json",
        },
    }

    http_client = session if session is not None else requests
    try:
        response = http_client.post(
            url, headers=headers, json=payload, timeout=timeout
        )
    except requests.Timeout as exc:
        raise VisionTimeoutError("Gemini API request timed out.") from exc
    except requests.RequestException as exc:
        raise VisionSyncError(
            f"Gemini API request failed: {exc.__class__.__name__}"
        ) from exc

    status_code = getattr(response, "status_code", None)
    if status_code == 429:
        raise VisionRateLimitError("Gemini API rate limit exceeded (HTTP 429).")
    if isinstance(status_code, int) and 500 <= status_code < 600:
        raise VisionServerError(f"Gemini API server error (HTTP {status_code}).")
    if status_code != 200:
        raise VisionResponseError(f"Gemini API returned HTTP {status_code}.")

    try:
        response_json = response.json()
    except Exception as exc:
        raise VisionResponseError("Gemini API returned invalid JSON.") from exc

    parsed = parse_gemini_clock_response(response_json)
    try:
        raw_text = response_json["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError, TypeError):
        raw_text = ""
    parsed["raw_text"] = str(raw_text or "")
    return parsed


def scan_video_for_clocks(
    video_path: str | Path,
    sample_interval_sec: float = 30.0,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    crop: ScoreboardCrop | tuple[float, float, float, float] | None = None,
    api_key: str = "",
    model: str = DEFAULT_GEMINI_MODEL,
    cancel_event: threading.Event | None = None,
    progress_callback: Callable[[float, str], None] | None = None,
    language: str = "en",
    session: Any = None,
) -> list[ClockObservation]:
    """Sample frames across ``video_path`` and read each scoreboard via Gemini.

    This loop is synchronous: ``cancel_event`` can only be observed BETWEEN
    steps (before probing, before each FFmpeg call, and before each API call)
    and cannot preempt an already in-flight FFmpeg or HTTP call from a
    same-session button click.
    """
    if cancel_event is not None and cancel_event.is_set():
        return []

    step = float(sample_interval_sec)
    if step <= 0.0:
        raise ValueError("sample_interval_sec must be greater than 0.")

    resolved_key = resolve_api_key(api_key)
    if not resolved_key:
        raise VisionConfigError("Gemini API key is required.")

    crop_filter: str | None = None
    if crop is not None:
        crop_obj = (
            crop
            if isinstance(crop, ScoreboardCrop)
            else ScoreboardCrop(crop[0], crop[1], crop[2], crop[3])
        )
        crop_filter = build_crop_filter(crop_obj)

    if end_sec is None:
        meta = probe_video(video_path)
        scan_end = float(meta.get("duration_sec") or 0.0)
    else:
        scan_end = float(end_sec)

    scan_start = max(0.0, float(start_sec))
    if scan_end <= scan_start:
        return []

    sample_times: list[float] = []
    cur = scan_start
    while cur < scan_end:
        sample_times.append(cur)
        cur += step

    if not sample_times:
        return []

    observations: list[ClockObservation] = []
    total = len(sample_times)
    work_dir = Path(tempfile.mkdtemp(prefix="onmky_clock_scan_"))

    try:
        for idx, sec in enumerate(sample_times):
            if cancel_event is not None and cancel_event.is_set():
                break

            if progress_callback is not None:
                msg = (
                    f"Luetaan pelikelloa {idx + 1}/{total} ({format_hms(sec)})..."
                    if language == "fi"
                    else f"Scanning scoreboard {idx + 1}/{total} ({format_hms(sec)})..."
                )
                progress_callback(idx / total, msg)

            frame_path = work_dir / f"frame_{idx:04d}.jpg"
            extract_thumbnail(
                video_path,
                sec,
                frame_path,
                width=480,
                crop_filter=crop_filter,
                cancel_event=cancel_event,
            )

            if cancel_event is not None and cancel_event.is_set():
                break

            parsed = query_gemini_scoreboard(
                frame_path,
                api_key=resolved_key,
                model=model,
                session=session,
                language=language,
            )
            observations.append(
                ClockObservation(
                    video_sec=float(sec),
                    video_timestamp=format_hms(sec),
                    period=parsed["period"],
                    game_clock=parsed["game_clock"],
                    confidence=parsed["confidence"],
                    clock_running=parsed["clock_running"],
                    raw_text=parsed.get("raw_text", ""),
                )
            )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    if progress_callback is not None and (
        cancel_event is None or not cancel_event.is_set()
    ):
        done_msg = (
            "Pelikellon skannaus valmis."
            if language == "fi"
            else "Scoreboard scan complete."
        )
        progress_callback(1.0, done_msg)

    return observations


def _assign_periods(
    valid_items: list[tuple[ClockObservation, str, float]],
    period_count: int,
) -> dict[int, list[tuple[ClockObservation, str, float]]]:
    """Assign observations to periods using Gemini's period plus monotonic fallback.

    `valid_items` are sorted ascending by `video_sec`, each containing
    `(observation, normalized_clock, remaining_seconds)`.
    """
    grouped: dict[int, list[tuple[ClockObservation, str, float]]] = {}
    current_period = 1
    prev_remaining: float | None = None

    for obs, clock_str, remaining in valid_items:
        assigned: int
        if obs.period is not None and 1 <= obs.period <= period_count:
            if obs.period >= current_period:
                assigned = obs.period
            elif prev_remaining is not None and remaining > prev_remaining + 60.0:
                # Clock reset upward while Gemini misread the period number backward.
                assigned = min(period_count, current_period + 1)
            else:
                assigned = current_period
        else:
            if prev_remaining is not None and remaining > prev_remaining + 60.0:
                assigned = min(period_count, current_period + 1)
            else:
                assigned = current_period

        current_period = assigned
        prev_remaining = remaining
        grouped.setdefault(assigned, []).append((obs, clock_str, remaining))

    return grouped


def _longest_decreasing_chain(
    items: list[tuple[ClockObservation, str, float]],
) -> list[tuple[float, str, float, float]]:
    """Return longest strictly decreasing clock chain vs increasing `video_sec`.

    Deduplicates identical `video_sec` by keeping highest confidence, then
    solves Longest Strictly Decreasing Subsequence on `remaining` (tie-broken by
    total confidence) to remove OCR outliers and stopped-clock duplicates.
    """
    if not items:
        return []

    by_video: dict[float, tuple[float, str, float, float]] = {}
    for obs, clock_str, remaining in items:
        key = float(obs.video_sec)
        cand = (key, clock_str, remaining, float(obs.confidence))
        if key not in by_video or cand[3] > by_video[key][3]:
            by_video[key] = cand

    ordered = sorted(by_video.values(), key=lambda entry: entry[0])
    n = len(ordered)
    dp: list[tuple[int, float, int]] = [
        (1, ordered[i][3], -1) for i in range(n)
    ]

    for i in range(n):
        vid_i, _, rem_i, conf_i = ordered[i]
        for j in range(i):
            vid_j, _, rem_j, _ = ordered[j]
            if vid_i > vid_j and rem_i < rem_j:
                cand_len = dp[j][0] + 1
                cand_conf = dp[j][1] + conf_i
                if (cand_len, cand_conf) > (dp[i][0], dp[i][1]):
                    dp[i] = (cand_len, cand_conf, j)

    best_idx = max(range(n), key=lambda idx: (dp[idx][0], dp[idx][1]))
    chain: list[tuple[float, str, float, float]] = []
    cur = best_idx
    while cur != -1:
        chain.append(ordered[cur])
        cur = dp[cur][2]
    chain.reverse()
    return chain


def propose_sync_checkpoints(
    observations: list[ClockObservation],
    period_count: int = 4,
    min_confidence: float = 0.6,
    max_checkpoints_per_period: int = 3,
    regulation_length_sec: float = DEFAULT_REGULATION_LENGTH_SEC,
    overtime_length_sec: float = DEFAULT_OVERTIME_LENGTH_SEC,
) -> list[ProposedPeriodSync]:
    """Filter raw clock observations into validated `ProposedPeriodSync` entries.

    Drops low-confidence (`< min_confidence`) and unparseable readings, assigns
    periods with a monotonic temporal fallback, removes out-of-order/duplicate
    clocks, estimates `start_video`/`end_video`, picks at most 3 well-spaced
    interior checkpoints (`00:00 < clock < period_len` and `start < video < end`),
    and validates each period through `build_sync_configs()`.
    """
    if not observations or period_count <= 0:
        return []

    cap = min(3, max(0, int(max_checkpoints_per_period)))
    sorted_obs = sorted(observations, key=lambda o: float(o.video_sec))

    valid_items: list[tuple[ClockObservation, str, float]] = []
    for obs in sorted_obs:
        if float(obs.confidence) < float(min_confidence):
            continue
        if not isinstance(obs.game_clock, str):
            continue
        norm_clock = _normalize_clock_value(obs.game_clock, period=obs.period)
        if norm_clock is None:
            continue
        remaining = parse_game_clock(norm_clock)
        valid_items.append((obs, norm_clock, remaining))

    if not valid_items:
        return []

    grouped = _assign_periods(valid_items, int(period_count))
    proposals: list[ProposedPeriodSync] = []

    for period in sorted(grouped.keys()):
        raw_items = grouped[period]
        period_len = (
            float(regulation_length_sec)
            if period <= 4
            else float(overtime_length_sec)
        )
        # Re-filter against this period's exact duration in case period was inferred.
        period_items = [
            (obs, clock_str, rem)
            for obs, clock_str, rem in raw_items
            if 0.0 < rem <= period_len
        ]
        chain = _longest_decreasing_chain(period_items)
        if not chain:
            continue

        warnings: list[str] = []
        dropped_count = len(period_items) - len(chain)
        if dropped_count > 0:
            warnings.append(
                f"Ignored {dropped_count} out-of-order or duplicate clock reading(s)."
            )

        first_vid, _, first_rem, _ = chain[0]
        last_vid, _, last_rem, _ = chain[-1]

        if len(chain) >= 2 and (first_rem - last_rem) > 0:
            rate = (last_vid - first_vid) / (first_rem - last_rem)
            rate = max(0.5, min(2.5, rate))
        else:
            rate = 1.25
            warnings.append(
                "Only one usable reading in this period; start/end times are estimated."
            )

        est_start = max(0.0, first_vid - (period_len - first_rem) * rate)
        if est_start >= first_vid and first_vid >= 1.0:
            est_start = first_vid - 1.0

        est_end = last_vid + last_rem * rate
        if est_end <= last_vid:
            est_end = last_vid + 1.0

        start_hms = format_hms(est_start)
        end_hms = format_hms(est_end)
        start_parsed = parse_hms(start_hms) or 0.0
        end_parsed = parse_hms(end_hms) or (start_parsed + 1.0)
        if end_parsed <= start_parsed:
            end_hms = format_hms(start_parsed + 1.0)
            end_parsed = start_parsed + 1.0

        # Keep only strictly interior checkpoints compatible with build_sync_configs().
        interior: list[tuple[float, str]] = []
        last_vid_hms = ""
        for vid_sec, clock_str, rem, _ in chain:
            if not (0.0 < rem < period_len):
                continue
            vid_hms = format_hms(vid_sec)
            vid_parsed = parse_hms(vid_hms)
            if vid_parsed is None:
                continue
            if not (start_parsed < vid_parsed < end_parsed):
                continue
            if vid_hms == last_vid_hms:
                continue
            interior.append((vid_parsed, clock_str))
            last_vid_hms = vid_hms

        selected_pairs: list[tuple[str, str]] = []
        if cap > 0 and interior:
            if len(interior) <= cap:
                chosen = interior
            elif cap == 1:
                chosen = [interior[len(interior) // 2]]
            else:
                idxs: list[int] = []
                last_idx = len(interior) - 1
                for step in range(cap):
                    idx = int(round(step * last_idx / (cap - 1)))
                    if idx not in idxs:
                        idxs.append(idx)
                chosen = [interior[idx] for idx in idxs]
            selected_pairs = [(clock_str, format_hms(vid_sec)) for vid_sec, clock_str in chosen]

        # Final guard: verify compatibility with build_sync_configs().
        try:
            build_sync_configs(
                period_starts={period: start_hms},
                period_ends={period: end_hms},
                regulation_length_sec=regulation_length_sec,
                overtime_length_sec=overtime_length_sec,
                checkpoints_by_period={period: selected_pairs},
            )
        except ValueError as exc:
            warnings.append(f"Adjusted checkpoints to satisfy sync rules: {exc}")
            selected_pairs = []
            build_sync_configs(
                period_starts={period: start_hms},
                period_ends={period: end_hms},
                regulation_length_sec=regulation_length_sec,
                overtime_length_sec=overtime_length_sec,
            )

        proposals.append(
            ProposedPeriodSync(
                period=period,
                start_video=start_hms,
                end_video=end_hms,
                checkpoints=selected_pairs,
                observation_count=len(chain),
                warnings=warnings,
            )
        )

    return proposals
