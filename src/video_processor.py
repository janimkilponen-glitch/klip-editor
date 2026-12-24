"""Lightweight FFmpeg video cutting, highlight compilation, and YouTube Chapters.

Optimized for a Windows laptop without a dedicated GPU working against large
(~2.5 GB) match videos stored on an Unraid NAS over 2.5GbE SMB:
- Uses fast keyframe input seeking (`-ss` before `-i`) and stream copy (`-c copy`)
  by default to avoid heavy CPU re-encoding.
- Writes intermediate clip segments to a local temporary directory (SSD) rather
  than performing repeated random writes across the SMB network share.
- Copies the finished concatenated `.mp4` once to the target output directory.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from src.i18n import translate_event_description
from src.sync import format_hms, format_youtube_timestamp, parse_hms

YOUTUBE_MAX_DESCRIPTION_CHARS = 5000
YOUTUBE_MAX_CHAPTER_LABEL_CHARS = 80
_JPEG_COMPAT_FORMAT_FILTER = "format=yuvj420p"


@dataclass
class ClipSpec:
    """Represents one video segment to extract for a highlight compilation."""

    start_sec: float
    end_sec: float
    event_sec: float
    period: int
    game_clock: str
    label: str
    event_count: int = 1
    descriptions: list[str] = field(default_factory=list)

    @property
    def duration_sec(self) -> float:
        return max(0.5, self.end_sec - self.start_sec)


def find_ffmpeg_binary(name: str = "ffmpeg") -> str | None:
    """Locate `ffmpeg` or `ffprobe` on PATH or in common Windows install folders."""
    found = shutil.which(name)
    if found:
        return found

    # Fallback check for fresh winget/Gyan installs before terminal PATH refresh
    local_app = os.environ.get("LOCALAPPDATA", "")
    candidates = [
        Path(local_app) / "Microsoft" / "WinGet" / "Links" / f"{name}.exe",
        Path("C:/ffmpeg/bin") / f"{name}.exe",
        Path("C:/Program Files/ffmpeg/bin") / f"{name}.exe",
        Path("C:/ProgramData/chocolatey/bin") / f"{name}.exe",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)

    # Search WinGet packages folder if installed via Gyan.FFmpeg
    winget_pkgs = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
    if winget_pkgs.is_dir():
        for match in winget_pkgs.glob(f"*FFmpeg*/**/bin/{name}.exe"):
            if match.is_file():
                return str(match)

    return None


def check_ffmpeg() -> tuple[bool, str]:
    """Check whether FFmpeg is installed and return `(available, version_or_error)`."""
    ffmpeg_bin = find_ffmpeg_binary("ffmpeg")
    if not ffmpeg_bin:
        return False, "FFmpeg not found on PATH."
    try:
        proc = subprocess.run(
            [ffmpeg_bin, "-version"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0:
            first_line = (proc.stdout or "").splitlines()[0].strip()
            return True, first_line
        return False, (proc.stderr or "FFmpeg returned an error.").strip()
    except Exception as exc:
        return False, str(exc)


def extract_thumbnail(
    video_path: str | Path,
    at_sec: float,
    out_path: str | Path,
    width: int = 320,
    crop_filter: str | None = None,
    cancel_event: threading.Event | None = None,
) -> Path:
    """Extract one scaled JPEG frame from `video_path` at `at_sec`.

    Uses fast input seeking so a thumbnail can be produced without reading the
    whole multi-gigabyte match video from the NAS. When `crop_filter` is
    provided, it is prepended to the `-vf` chain before scaling. When
    `cancel_event` is provided, FFmpeg execution polls it for cancellation.
    """
    src = Path(video_path)
    if not src.is_file():
        raise FileNotFoundError(f"Video file not found: {src}")

    ffmpeg_bin = find_ffmpeg_binary("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("FFmpeg executable not found.")

    scale_filter = f"scale={max(1, int(width))}:-2"
    # Normalize to full-range JPEG pixels; FFmpeg 9+ rejects non-full-range YUV
    # frames when writing MJPEG unless `-strict unofficial` is also passed.
    base_filter = f"{crop_filter},{scale_filter}" if crop_filter else scale_filter
    vf_chain = f"{base_filter},{_JPEG_COMPAT_FORMAT_FILTER}"

    destination = Path(out_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{max(0.0, float(at_sec)):.3f}",
        "-i",
        str(src),
        "-frames:v",
        "1",
        "-vf",
        vf_chain,
        "-strict",
        "unofficial",
        str(destination),
    ]
    if cancel_event is not None:
        if cancel_event.is_set():
            raise RuntimeError("Thumbnail extraction cancelled.")
        returncode, _, stderr = _run_ffmpeg_command(
            cmd, cancel_event, "Thumbnail extraction cancelled."
        )
    else:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        returncode, stderr = proc.returncode, proc.stderr or ""

    if returncode != 0 or not destination.is_file() or destination.stat().st_size == 0:
        raise RuntimeError(
            f"FFmpeg thumbnail extraction failed: {_summarize_ffmpeg_error(stderr)}"
        )
    return destination


def _summarize_ffmpeg_error(stderr: str, max_chars: int = 160) -> str:
    """Return a short single-line summary of FFmpeg stderr for UI display."""
    lines = [line.strip() for line in str(stderr or "").splitlines() if line.strip()]
    summary = lines[-1] if lines else "Unknown FFmpeg error."
    summary = re.sub(r"\s+", " ", summary).strip()
    if len(summary) > max_chars:
        summary = summary[: max_chars - 1].rstrip() + "…"
    return summary


def probe_video(video_path: str | Path) -> dict[str, Any]:
    """Inspect a local or SMB video file with `ffprobe` and return metadata."""
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    ffprobe_bin = find_ffmpeg_binary("ffprobe")
    if not ffprobe_bin:
        raise RuntimeError("ffprobe executable not found.")

    proc = subprocess.run(
        [
            ffprobe_bin,
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {proc.stderr.strip()}")

    info = json.loads(proc.stdout)
    fmt = info.get("format") or {}
    streams = info.get("streams") or []

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), {})
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), {})

    duration_sec = float(fmt.get("duration") or 0.0)
    size_bytes = int(fmt.get("size") or path.stat().st_size)

    fps_raw = str(video_stream.get("avg_frame_rate") or "0/1")
    fps = 0.0
    if "/" in fps_raw:
        num_s, den_s = fps_raw.split("/", 1)
        if float(den_s) > 0:
            fps = round(float(num_s) / float(den_s), 2)

    return {
        "path": str(path),
        "filename": path.name,
        "duration_sec": duration_sec,
        "duration_hms": format_hms(duration_sec),
        "size_mb": round(size_bytes / (1024 * 1024), 1),
        "width": int(video_stream.get("width") or 0),
        "height": int(video_stream.get("height") or 0),
        "video_codec": str(video_stream.get("codec_name") or "unknown"),
        "audio_codec": str(audio_stream.get("codec_name") or "none"),
        "fps": fps,
    }


def format_event_chapter_label(row: pd.Series, language: str = "en") -> str:
    """Format `#Number Player: Description` for YouTube Chapters and clip labels."""
    num = str(row.get("player_number") or "").strip()
    fallback_team = "Joukkue" if language == "fi" else "Team"
    player = str(row.get("player_name") or "").strip() or fallback_team
    event_type = str(row.get("event_type") or "").strip()
    raw_desc = str(row.get("description") or event_type).strip()
    if language == "fi":
        desc = translate_event_description(raw_desc, event_type, "fi")
    else:
        desc = raw_desc
    prefix = f"#{num} {player}" if num else player
    return f"{prefix}: {desc}"


YOUTUBE_MIN_CHAPTER_SEC = 10.0
YOUTUBE_MIN_CHAPTER_COUNT = 3


def enforce_youtube_chapter_rules(
    entries: list[tuple[int, str]],
    first_label: str | None = None,
) -> list[tuple[int, str]]:
    """Apply YouTube chapter rules to `(second, label)` entries.

    - the first chapter always starts at 0 (using `first_label` when supplied);
    - a chapter shorter than 10 seconds is merged into the previous one;
    - the first chapter is never dropped, and at least three chapters are kept
      whenever the source data contains three or more distinct timestamps.
    """
    if not entries:
        return []

    ordered = sorted(entries, key=lambda item: item[0])
    if first_label is not None:
        combined = first_label
        for sec, label in ordered:
            if sec == 0 and label not in combined:
                combined = f"{combined} / {label}"
        ordered = [(0, combined)] + [
            (sec, label) for sec, label in ordered if sec > 0
        ]
    else:
        ordered[0] = (0, ordered[0][1])

    target_count = min(YOUTUBE_MIN_CHAPTER_COUNT, len(ordered))
    result: list[tuple[int, str]] = []
    for sec, label in ordered:
        if result and sec - result[-1][0] < YOUTUBE_MIN_CHAPTER_SEC:
            if len(result) >= target_count:
                previous_sec, previous_label = result[-1]
                combined = (
                    previous_label
                    if label in previous_label
                    else f"{previous_label} / {label}"
                )
                result[-1] = (previous_sec, combined)
                continue
        result.append((sec, label))
    return result


def _truncate_chapter_label(
    label: str, max_chars: int = YOUTUBE_MAX_CHAPTER_LABEL_CHARS
) -> str:
    """Shorten a chapter label on a word boundary to keep lines readable."""
    text = re.sub(r"\s+", " ", str(label or "")).strip()
    if max_chars <= 1 or len(text) <= max_chars:
        return text
    trimmed = text[: max_chars - 1].rstrip()
    space = trimmed.rfind(" ")
    if space > max_chars // 2:
        trimmed = trimmed[:space].rstrip()
    return trimmed + "…"


def _format_chapter_block(
    entries: list[tuple[float, str]],
    use_hours: bool,
    max_chars: int = YOUTUBE_MAX_DESCRIPTION_CHARS,
    max_label_chars: int = YOUTUBE_MAX_CHAPTER_LABEL_CHARS,
) -> str:
    """Render chapters while respecting YouTube's 5,000-character description cap.

    Labels are shortened first. If the block is still too long, the chapter list
    is evenly sampled (always keeping the first and last chapter) until it fits.
    """
    prepared = [
        (sec, _truncate_chapter_label(label, max_label_chars))
        for sec, label in entries
    ]

    def _render(items: list[tuple[float, str]]) -> str:
        return "\n".join(
            f"{format_youtube_timestamp(float(sec), force_hours=use_hours)} - {label}"
            for sec, label in items
        )

    total = len(prepared)
    if total == 0:
        return ""
    target = total
    rendered = ""
    while True:
        if target >= total:
            subset = prepared
        else:
            step = (total - 1) / max(1, target - 1)
            indices = sorted({int(round(i * step)) for i in range(target)})
            subset = [prepared[idx] for idx in indices if 0 <= idx < total]
        rendered = _render(subset)
        if len(rendered) <= max_chars:
            return rendered
        if target <= min(3, total):
            return rendered[:max_chars].rstrip()
        target = max(3, min(target - 1, int(target * 0.9)))


def generate_youtube_chapters(
    df: pd.DataFrame,
    pre_roll_offset: float = 0.0,
    include_intro_chapter: bool = True,
    intro_label: str | None = None,
    language: str = "en",
) -> str:
    """Generate a formatted YouTube Chapters text block from synchronized events.

    Format: `MM:SS - #Number Player: Event` (switches to `H:MM:SS` if any
    chapter reaches >= 1 hour). The first chapter starts at 0 and chapters
    shorter than 10 seconds are merged into the previous one.
    """
    resolved_intro = (
        intro_label
        if intro_label is not None
        else ("Ottelun alku" if language == "fi" else "Game start")
    )
    entries: list[tuple[float, str]] = []

    for _, row in df.iterrows():
        raw_ts = str(row.get("video_timestamp") or "").strip()
        if not raw_ts:
            continue
        try:
            sec = parse_hms(raw_ts)
        except ValueError:
            continue
        if sec is None:
            continue
        chapter_sec = max(0.0, sec - max(0.0, float(pre_roll_offset)))
        entries.append((chapter_sec, format_event_chapter_label(row, language=language)))

    if not entries:
        return ""

    entries.sort(key=lambda item: item[0])

    # Determine whether H:MM:SS format is needed across the block
    max_sec = max(item[0] for item in entries)
    use_hours = max_sec >= 3600.0

    # Combine events falling on the exact same second to keep YouTube chapters valid
    grouped: list[tuple[int, list[str]]] = []
    for sec, label in entries:
        sec_int = int(round(sec))
        if grouped and grouped[-1][0] == sec_int:
            if label not in grouped[-1][1]:
                grouped[-1][1].append(label)
        else:
            grouped.append((sec_int, [label]))

    grouped_entries = [
        (sec_int, " / ".join(labels)) for sec_int, labels in grouped
    ]
    valid_entries = enforce_youtube_chapter_rules(
        grouped_entries,
        first_label=resolved_intro if include_intro_chapter else None,
    )
    return _format_chapter_block(valid_entries, use_hours)


def build_clip_specs(
    df: pd.DataFrame,
    pre_roll: float = 7.0,
    post_roll: float = 4.0,
    video_duration: float | None = None,
    merge_overlaps: bool = True,
    merge_gap: float = 1.0,
    language: str = "en",
) -> list[ClipSpec]:
    """Convert filtered synchronized events into ordered `ClipSpec` segments.

    When `merge_overlaps` is True, clips that overlap or sit within `merge_gap`
    seconds of each other are merged into a single seamless clip so highlight
    videos never repeat footage (e.g., offensive rebound followed by putback).
    """
    raw_clips: list[ClipSpec] = []

    for _, row in df.iterrows():
        raw_ts = str(row.get("video_timestamp") or "").strip()
        if not raw_ts:
            continue
        try:
            event_sec = parse_hms(raw_ts)
        except ValueError:
            continue
        if event_sec is None:
            continue

        start_sec = max(0.0, event_sec - max(0.0, float(pre_roll)))
        end_sec = event_sec + max(0.5, float(post_roll))
        if video_duration and video_duration > 0:
            if start_sec >= video_duration:
                continue
            end_sec = min(video_duration, end_sec)
            if end_sec <= start_sec:
                continue

        label = format_event_chapter_label(row, language=language)
        raw_clips.append(
            ClipSpec(
                start_sec=start_sec,
                end_sec=end_sec,
                event_sec=event_sec,
                period=int(row.get("period") or 1),
                game_clock=str(row.get("game_clock") or "00:00"),
                label=label,
                event_count=1,
                descriptions=[label],
            )
        )

    raw_clips.sort(key=lambda c: (c.start_sec, c.end_sec))
    if not merge_overlaps or len(raw_clips) <= 1:
        return raw_clips

    merged: list[ClipSpec] = [raw_clips[0]]
    for clip in raw_clips[1:]:
        prev = merged[-1]
        if clip.start_sec <= prev.end_sec + max(0.0, float(merge_gap)):
            prev.end_sec = max(prev.end_sec, clip.end_sec)
            prev.event_count += clip.event_count
            for desc in clip.descriptions:
                if desc not in prev.descriptions:
                    prev.descriptions.append(desc)
            prev.label = " / ".join(prev.descriptions)
        else:
            merged.append(clip)

    return merged


def sanitize_filename(name: str) -> str:
    """Produce a Windows/SMB-safe filename stem."""
    cleaned = re.sub(r'[<>:"/\\|?*]+', "_", name.strip())
    cleaned = re.sub(r"\s+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("._")
    return cleaned or "kooste"


def build_highlight_filename(
    players: list[str],
    match_label: str = "",
    language: str = "en",
) -> str:
    """Build a descriptive default `.mp4` filename for a highlight compilation."""
    parts = ["Oulun_NMKY"]
    if len(players) == 1:
        parts.append(players[0])
    elif len(players) > 1:
        suffix = f"{len(players)}_pelaajaa" if language == "fi" else f"{len(players)}_players"
        parts.append(suffix)
    else:
        parts.append("joukkue" if language == "fi" else "team")

    if match_label:
        parts.append(match_label[:35])

    parts.append("kooste" if language == "fi" else "highlights")
    return sanitize_filename("_".join(parts)) + ".mp4"


def format_period_label(period: int, language: str = "en") -> str:
    """Return a human-readable period label (`Period 1` / `1. erä`, `OT 1` / `1. jatkoaika`)."""
    if period <= 4:
        return f"{period}. erä" if language == "fi" else f"Period {period}"
    ot_num = period - 4
    return f"{ot_num}. jatkoaika" if language == "fi" else f"OT {ot_num}"


def build_full_game_filename(
    match_label: str = "",
    language: str = "en",
) -> str:
    """Build a descriptive default `.mp4` filename for a trimmed full-game video."""
    parts = [match_label[:45]] if match_label else ["Oulun_NMKY"]
    parts.append("koko_ottelu" if language == "fi" else "full_game")
    return sanitize_filename("_".join(parts)) + ".mp4"


def build_full_game_clips(
    period_starts: dict[int, str],
    period_ends: dict[int, str],
    pre_padding: float = 3.0,
    post_padding: float = 5.0,
    video_duration: float | None = None,
    language: str = "en",
) -> list[ClipSpec]:
    """Build ordered `ClipSpec` segments covering only active game periods.

    Removes pre-game dead time, quarter breaks, halftime, and post-game footage.
    Each included period must have both a start and an end timestamp (`end > start`).
    """
    clips: list[ClipSpec] = []
    all_periods = sorted(set(period_starts.keys()) | set(period_ends.keys()))

    parsed_periods: list[tuple[int, float, float, str, str]] = []
    for period in all_periods:
        start_raw = str(period_starts.get(period) or "").strip()
        end_raw = str(period_ends.get(period) or "").strip()
        if not start_raw and not end_raw:
            continue
        if not start_raw or not end_raw:
            raise ValueError(
                f"Period {period} requires both start and end timestamps."
            )

        start_sec = parse_hms(start_raw)
        end_sec = parse_hms(end_raw)
        if start_sec is None or end_sec is None:
            continue
        if end_sec <= start_sec:
            raise ValueError(
                f"Period {period} end time ({end_raw}) must be after start time ({start_raw})."
            )
        parsed_periods.append((int(period), start_sec, end_sec, start_raw, end_raw))

    # Reject out-of-order or overlapping game periods instead of silently
    # truncating them; only padding overlap between consecutive periods is
    # resolved below.
    for prev, current in zip(parsed_periods, parsed_periods[1:]):
        prev_p, prev_start, prev_end, prev_start_raw, prev_end_raw = prev
        p, start_sec, _end_sec, start_raw, _end_raw = current
        if start_sec <= prev_start:
            raise ValueError(
                f"Period {p} start time ({start_raw}) must be after period "
                f"{prev_p} start time ({prev_start_raw})."
            )
        if start_sec < prev_end:
            raise ValueError(
                f"Period {p} start time ({start_raw}) overlaps period "
                f"{prev_p} end time ({prev_end_raw})."
            )

    if video_duration and video_duration > 0:
        for p, start_sec, end_sec, start_raw, end_raw in parsed_periods:
            if start_sec > video_duration + 0.05 or end_sec > video_duration + 0.05:
                raise ValueError(
                    f"Period {p} timestamps ({start_raw}–{end_raw}) exceed the video "
                    f"duration ({format_hms(video_duration)})."
                )

    for period, start_sec, end_sec, _start_raw, _end_raw in parsed_periods:
        padded_start = max(0.0, start_sec - max(0.0, float(pre_padding)))
        padded_end = end_sec + max(0.0, float(post_padding))
        if video_duration and video_duration > 0:
            padded_end = min(video_duration, padded_end)
            if padded_end <= padded_start:
                continue

        # Avoid overlapping footage if padding reaches into the previous period
        if clips and padded_start < clips[-1].end_sec:
            midpoint = (clips[-1].end_sec + padded_start) / 2.0
            clips[-1].end_sec = max(clips[-1].start_sec + 0.5, midpoint)
            padded_start = clips[-1].end_sec

        label = format_period_label(int(period), language=language)
        clips.append(
            ClipSpec(
                start_sec=padded_start,
                end_sec=padded_end,
                event_sec=start_sec,
                period=int(period),
                game_clock="10:00" if int(period) <= 4 else "05:00",
                label=label,
                event_count=1,
                descriptions=[label],
            )
        )

    clips.sort(key=lambda c: c.start_sec)
    return clips


def remap_timestamp_to_trimmed_timeline(
    raw_sec: float,
    kept_clips: list[ClipSpec],
    edge_tolerance: float = 10.0,
) -> float | None:
    """Map a raw-video timestamp (seconds) onto the trimmed full-game video timeline."""
    offset = 0.0
    for clip in kept_clips:
        if clip.start_sec <= raw_sec <= clip.end_sec:
            return offset + (raw_sec - clip.start_sec)
        if clip.start_sec - edge_tolerance <= raw_sec < clip.start_sec:
            return offset
        if clip.end_sec < raw_sec <= clip.end_sec + edge_tolerance:
            return offset + clip.duration_sec
        offset += clip.duration_sec
    return None


def compute_trimmed_period_anchors(
    period_starts: dict[int, str],
    period_ends: dict[int, str],
    kept_clips: list[ClipSpec],
) -> tuple[dict[int, str], dict[int, str]]:
    """Compute exact period start and end timestamps (`HH:MM:SS`) in the trimmed video.

    Accounts for pre/post padding on each kept period clip so clock synchronization
    applied to the trimmed full-game `.mp4` aligns accurately to tip-off and buzzers.
    """
    trimmed_starts: dict[int, str] = {}
    trimmed_ends: dict[int, str] = {}
    offset = 0.0

    for clip in kept_clips:
        p = clip.period
        raw_start = parse_hms(period_starts.get(p))
        raw_end = parse_hms(period_ends.get(p))

        if raw_start is not None:
            t_start = offset + max(0.0, raw_start - clip.start_sec)
        else:
            t_start = offset

        if raw_end is not None:
            t_end = offset + min(clip.duration_sec, max(0.0, raw_end - clip.start_sec))
        else:
            t_end = offset + clip.duration_sec

        if p not in trimmed_starts:
            trimmed_starts[p] = format_hms(t_start)
        trimmed_ends[p] = format_hms(max(parse_hms(trimmed_starts[p]) + 1.0, t_end))
        offset += clip.duration_sec

    return trimmed_starts, trimmed_ends


def generate_full_game_youtube_chapters(
    kept_clips: list[ClipSpec],
    synced_df: pd.DataFrame | None = None,
    include_events: bool = False,
    pre_roll_offset: float = 5.0,
    language: str = "en",
) -> str:
    """Generate YouTube Chapters for a trimmed full-game video (no halftime/breaks).

    Always adds a chapter at the exact start of each kept period (starting at 00:00).
    When `include_events` is True and `synced_df` is supplied, remaps synchronized
    play-by-play events onto the trimmed video timeline as well. Chapters shorter
    than 10 seconds are merged into the previous one, while keeping at least
    three chapters when the source data allows it.
    """
    if not kept_clips:
        return ""

    entries: list[tuple[float, str]] = []
    cumulative = 0.0
    for clip in kept_clips:
        entries.append((cumulative, clip.label))
        cumulative += clip.duration_sec

    if include_events and synced_df is not None and not synced_df.empty:
        for _, row in synced_df.iterrows():
            raw_ts = str(row.get("video_timestamp") or "").strip()
            if not raw_ts:
                continue
            try:
                raw_sec = parse_hms(raw_ts)
            except ValueError:
                continue
            if raw_sec is None:
                continue
            remapped = remap_timestamp_to_trimmed_timeline(raw_sec, kept_clips)
            if remapped is None:
                continue
            chapter_sec = max(0.0, remapped - max(0.0, float(pre_roll_offset)))
            entries.append((chapter_sec, format_event_chapter_label(row, language=language)))

    entries.sort(key=lambda item: item[0])
    total_duration = sum(c.duration_sec for c in kept_clips)
    use_hours = total_duration >= 3600.0

    grouped: list[tuple[int, list[str]]] = []
    for sec, label in entries:
        sec_int = int(round(sec))
        if grouped and grouped[-1][0] == sec_int:
            if label not in grouped[-1][1]:
                grouped[-1][1].append(label)
        else:
            grouped.append((sec_int, [label]))

    grouped_entries = [
        (sec_int, " / ".join(labels)) for sec_int, labels in grouped
    ]
    valid_entries = enforce_youtube_chapter_rules(grouped_entries)
    return _format_chapter_block(valid_entries, use_hours)


def _escape_concat_path(path: Path) -> str:
    """Escape a file path for FFmpeg's concat demuxer list file."""
    posix_path = path.resolve().as_posix()
    return posix_path.replace("'", "'\\''")


def _run_ffmpeg_command(
    cmd: list[str],
    cancel_event: threading.Event | None = None,
    cancel_message: str = "Render cancelled.",
) -> tuple[int, str, str]:
    """Run FFmpeg while polling `cancel_event` and terminate it on cancellation."""
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    while True:
        try:
            stdout, stderr = proc.communicate(timeout=0.1)
            break
        except subprocess.TimeoutExpired:
            if cancel_event is not None and cancel_event.is_set():
                proc.terminate()
                try:
                    proc.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.communicate()
                raise RuntimeError(cancel_message)
    return proc.returncode, stdout or "", stderr or ""


def create_highlight_reel(
    video_path: str | Path,
    clips: list[ClipSpec],
    output_path: str | Path,
    reencode: bool = False,
    temp_dir: str | Path | None = None,
    progress_callback: Callable[[float, str], None] | None = None,
    language: str = "en",
    cancel_event: threading.Event | None = None,
) -> Path:
    """Cut clips from `video_path` and concatenate them into one `.mp4` file.

    Args:
        video_path: Path to source match video (local or SMB share).
        clips: Ordered list of `ClipSpec` objects to extract.
        output_path: Destination `.mp4` file path (local or SMB share).
        reencode: If False (default), uses fast `-c copy` stream copy. If True,
            re-encodes segments with fast `libx264 -preset veryfast` for exact cuts.
        temp_dir: Optional base directory for local temporary clip segments.
        progress_callback: Optional `callback(fraction_0_to_1, status_message)`.
        language: Language code used for progress and cancellation messages.
        cancel_event: Optional `threading.Event`; when set, FFmpeg is terminated
            and a localized `RuntimeError` is raised. Temporary files are always
            removed in the `finally` block.

    Returns:
        Path to the created highlight `.mp4` file.
    """
    if not clips:
        raise ValueError("No clips selected for highlight generation.")

    src_path = Path(video_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"Source video not found: {src_path}")

    ffmpeg_bin = find_ffmpeg_binary("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("FFmpeg executable not found.")

    dst_path = Path(output_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    work_dir = Path(
        tempfile.mkdtemp(
            prefix="onmky_clips_",
            dir=str(temp_dir) if temp_dir else None,
        )
    )

    cancel_message = (
        "Renderointi peruttu." if language == "fi" else "Render cancelled."
    )

    def _check_cancel() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError(cancel_message)

    try:
        segment_paths: list[Path] = []
        total_steps = len(clips) + 2  # cut clips + concat + copy to output

        _check_cancel()
        for idx, clip in enumerate(clips, start=1):
            _check_cancel()
            if progress_callback:
                msg = (
                    f"Leikataan klippiä {idx}/{len(clips)} ({format_hms(clip.start_sec)})..."
                    if language == "fi"
                    else f"Cutting clip {idx}/{len(clips)} ({format_hms(clip.start_sec)})..."
                )
                progress_callback((idx - 1) / total_steps, msg)

            seg_path = work_dir / f"seg_{idx:04d}.mp4"
            cmd = [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{clip.start_sec:.3f}",
                "-i",
                str(src_path),
                "-t",
                f"{clip.duration_sec:.3f}",
                "-map",
                "0:v:0",
                "-map",
                "0:a?",
            ]

            if reencode:
                cmd.extend(
                    [
                        "-c:v",
                        "libx264",
                        "-preset",
                        "veryfast",
                        "-crf",
                        "23",
                        "-c:a",
                        "aac",
                        "-b:a",
                        "128k",
                        "-movflags",
                        "+faststart",
                    ]
                )
            else:
                cmd.extend(
                    [
                        "-c",
                        "copy",
                        "-avoid_negative_ts",
                        "make_zero",
                    ]
                )

            cmd.append(str(seg_path))
            _check_cancel()
            returncode, _, stderr = _run_ffmpeg_command(
                cmd, cancel_event, cancel_message
            )
            if returncode != 0:
                raise RuntimeError(
                    f"FFmpeg failed while cutting clip {idx}: {stderr.strip()}"
                )
            if seg_path.is_file() and seg_path.stat().st_size > 0:
                segment_paths.append(seg_path)

        if not segment_paths:
            raise RuntimeError("No valid video segments were produced by FFmpeg.")

        _check_cancel()
        if progress_callback:
            msg = (
                f"Yhdistetään {len(segment_paths)} klippiä yhdeksi MP4-videoksi..."
                if language == "fi"
                else f"Concatenating {len(segment_paths)} clips into one MP4..."
            )
            progress_callback(len(clips) / total_steps, msg)

        local_merged = work_dir / "merged_output.mp4"

        if len(segment_paths) == 1:
            shutil.copy2(segment_paths[0], local_merged)
        else:
            concat_file = work_dir / "concat_list.txt"
            concat_lines = [
                f"file '{_escape_concat_path(seg)}'" for seg in segment_paths
            ]
            concat_file.write_text("\n".join(concat_lines), encoding="utf-8")

            concat_cmd = [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_file),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(local_merged),
            ]
            returncode, _, stderr = _run_ffmpeg_command(
                concat_cmd, cancel_event, cancel_message
            )
            if returncode != 0:
                raise RuntimeError(f"FFmpeg concat failed: {stderr.strip()}")

        if progress_callback:
            msg = (
                f"Tallennetaan koostevideo kohteeseen {dst_path.name}..."
                if language == "fi"
                else f"Saving highlight video to {dst_path.name}..."
            )
            progress_callback((len(clips) + 1) / total_steps, msg)

        _check_cancel()
        shutil.copy2(local_merged, dst_path)

        if progress_callback:
            done_msg = "Koostevideo valmis!" if language == "fi" else "Highlight video ready!"
            progress_callback(1.0, done_msg)

        return dst_path
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
