"""Game clock to video timestamp synchronization utilities.

Maps basketball game clocks (counting down from 10:00 to 00:00 in regular
periods and 05:00 to 00:00 in overtime) onto raw match video timestamps
(`HH:MM:SS`) via per-period linear interpolation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from src.analytics import event_id

DEFAULT_REGULATION_LENGTH_SEC = 600.0  # 10:00 FIBA period
DEFAULT_OVERTIME_LENGTH_SEC = 300.0  # 05:00 FIBA overtime

HMS_RE = re.compile(
    r"^(?:(?P<h>\d+):)?(?P<m>\d+):(?P<s>\d{1,2}(?:\.\d+)?)$"
)


@dataclass
class PeriodSyncConfig:
    """Synchronization anchor points for a single game period.

    Attributes:
        period: Period number (1-4 for regulation, 5+ for overtime).
        start_seconds: Video timestamp in seconds when the period starts (clock full).
        end_seconds: Optional video timestamp in seconds when the period ends (00:00).
            When provided and greater than `start_seconds`, events are interpolated
            linearly across `[start_seconds, end_seconds]` to compensate for clock
            stoppages (fouls, free throws, timeouts).
        period_length_seconds: Nominal game clock duration (600s for Q1-Q4, 300s for OT).
        clock_scale: Linear real-time stretch factor used only when `end_seconds` is None
            (1.0 = exact 1:1 game-clock seconds; e.g. 1.5 = 15 real min per 10 game min).
        checkpoints: Optional intra-period anchors as `(game_clock, video_seconds)`
            pairs. When present, mapping follows a piecewise-linear path through
            the period start anchor, these checkpoints and the period end anchor.
    """

    period: int
    start_seconds: float
    end_seconds: float | None = None
    period_length_seconds: float = DEFAULT_REGULATION_LENGTH_SEC
    clock_scale: float = 1.0
    checkpoints: list[tuple[str, float]] = field(default_factory=list)
    next_period_start_seconds: float | None = None


def default_period_length(period: int) -> float:
    """Return standard FIBA period duration in seconds (10 min Q1-Q4, 5 min OT)."""
    return DEFAULT_REGULATION_LENGTH_SEC if period <= 4 else DEFAULT_OVERTIME_LENGTH_SEC


def parse_hms(timestamp_str: str | None) -> float | None:
    """Parse `HH:MM:SS` or `MM:SS` string into total seconds.

    Returns None for empty strings. Raises ValueError for invalid formats.
    """
    if timestamp_str is None:
        return None
    raw = str(timestamp_str).strip()
    if not raw:
        return None

    match = HMS_RE.match(raw)
    if not match:
        raise ValueError(
            f"Invalid timestamp '{raw}'. Expected format HH:MM:SS or MM:SS."
        )

    hours_group = match.group("h")
    hours = int(hours_group or 0)
    minutes = int(match.group("m"))
    seconds = float(match.group("s"))

    if seconds >= 60:
        raise ValueError(
            f"Seconds must be < 60 in timestamp '{raw}'."
        )
    if hours_group is not None and minutes >= 60:
        raise ValueError(
            f"Minutes must be < 60 when hours are provided in timestamp '{raw}'."
        )

    return hours * 3600.0 + minutes * 60.0 + seconds


def format_hms(seconds: float | None) -> str:
    """Format non-negative seconds as `HH:MM:SS`."""
    if seconds is None:
        return ""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def format_youtube_timestamp(seconds: float, force_hours: bool = False) -> str:
    """Format seconds for YouTube Chapters (`MM:SS`, or `H:MM:SS` if >= 1 hour)."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0 or force_hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def parse_game_clock(clock_str: str | None) -> float:
    """Parse basketball game clock (`MM:SS`, counting down) into remaining seconds."""
    if not clock_str:
        return 0.0
    raw = str(clock_str).strip()
    match = re.match(r"^(\d{1,2}):(\d{2})(?:\.\d+)?$", raw)
    if not match:
        raise ValueError(f"Invalid game clock '{raw}'. Expected MM:SS.")
    minutes = int(match.group(1))
    seconds = int(match.group(2))
    return float(minutes * 60 + seconds)


def build_sync_configs(
    period_starts: dict[int, str],
    period_ends: dict[int, str] | None = None,
    clock_scale: float = 1.0,
    regulation_length_sec: float = DEFAULT_REGULATION_LENGTH_SEC,
    overtime_length_sec: float = DEFAULT_OVERTIME_LENGTH_SEC,
    checkpoints_by_period: dict[int, list[tuple[str, str]]] | None = None,
    video_duration: float | None = None,
) -> dict[int, PeriodSyncConfig]:
    """Build validated `PeriodSyncConfig` entries from string timestamp inputs.

    `checkpoints_by_period` maps a period to `(game_clock, video_timestamp)`
    string pairs. Game clocks must strictly decrease and video timestamps must
    strictly increase; every checkpoint must lie inside the period's anchors.

    Period start timestamps must increase with the period number and may not
    overlap the previous period's explicit end. When `video_duration` (seconds)
    is supplied, all anchors must lie inside the video.
    """
    configs: dict[int, PeriodSyncConfig] = {}
    ends = period_ends or {}

    parsed_starts: dict[int, float] = {}
    for period, start_str in period_starts.items():
        parsed = parse_hms(start_str)
        if parsed is not None:
            parsed_starts[int(period)] = parsed

    parsed_ends: dict[int, float] = {}
    for period, end_str in ends.items():
        parsed_end = parse_hms(end_str)
        if parsed_end is not None:
            parsed_ends[int(period)] = parsed_end

    ordered_starts = sorted(parsed_starts.items())
    for (prev_p, prev_start), (cur_p, cur_start) in zip(
        ordered_starts, ordered_starts[1:]
    ):
        if cur_start <= prev_start:
            raise ValueError(
                f"Period {cur_p} start time ({period_starts.get(cur_p)}) must be after "
                f"period {prev_p} start time ({period_starts.get(prev_p)})."
            )
        prev_end = parsed_ends.get(prev_p)
        if prev_end is not None and cur_start < prev_end:
            raise ValueError(
                f"Period {cur_p} start time ({period_starts.get(cur_p)}) overlaps "
                f"period {prev_p} end time ({ends.get(prev_p)})."
            )

    if video_duration and video_duration > 0:
        for p_int, start_sec in ordered_starts:
            if start_sec > video_duration + 0.05:
                raise ValueError(
                    f"Period {p_int} start time ({period_starts.get(p_int)}) exceeds "
                    f"the video duration ({format_hms(video_duration)})."
                )
        for p_int, end_sec in sorted(parsed_ends.items()):
            if end_sec > video_duration + 0.05:
                raise ValueError(
                    f"Period {p_int} end time ({ends.get(p_int)}) exceeds "
                    f"the video duration ({format_hms(video_duration)})."
                )

    for period, start_str in period_starts.items():
        p_int = int(period)
        start_sec = parsed_starts.get(p_int)
        if start_sec is None:
            continue

        end_sec = parsed_ends.get(p_int)
        if end_sec is not None and end_sec <= start_sec:
            raise ValueError(
                f"Period {period} end time ({ends.get(period)}) must be after "
                f"start time ({start_str})."
            )

        later_starts = [
            s for p_other, s in parsed_starts.items() if p_other > p_int and s > start_sec
        ]
        next_period_start = min(later_starts) if later_starts else None

        period_len = (
            regulation_length_sec if p_int <= 4 else overtime_length_sec
        )
        scale = max(0.1, float(clock_scale))

        # Game clocks stop during whistles, so an omitted period end must not be
        # capped at a 1:1 10:00 duration. Bound checkpoints by explicit end and/or
        # the next period's start timestamp when available.
        if end_sec is not None and next_period_start is not None:
            upper_bound: float | None = min(end_sec, next_period_start)
        elif end_sec is not None:
            upper_bound = end_sec
        elif next_period_start is not None:
            upper_bound = next_period_start
        else:
            upper_bound = None

        parsed_checkpoints: list[tuple[str, float]] = []
        previous_remaining = float("inf")
        previous_video = -float("inf")
        for clock_str, video_str in (checkpoints_by_period or {}).get(p_int, []) or []:
            remaining = parse_game_clock(clock_str)
            video_sec = parse_hms(video_str)
            if video_sec is None:
                raise ValueError(
                    f"Period {period} checkpoint {clock_str!r} has no video timestamp."
                )
            if (
                video_duration
                and video_duration > 0
                and video_sec > video_duration + 0.05
            ):
                raise ValueError(
                    f"Period {period} checkpoint video {video_str!r} exceeds the video "
                    f"duration ({format_hms(video_duration)})."
                )
            if not 0.0 < remaining < period_len:
                raise ValueError(
                    f"Period {period} checkpoint clock {clock_str!r} must be inside "
                    f"00:00 and {format_hms(period_len)}."
                )
            if upper_bound is not None:
                if not start_sec <= video_sec <= upper_bound:
                    raise ValueError(
                        f"Period {period} checkpoint video {video_str!r} must be between "
                        f"{start_str} and {format_hms(upper_bound)}."
                    )
            elif video_sec < start_sec:
                raise ValueError(
                    f"Period {period} checkpoint video {video_str!r} must be at or after "
                    f"{start_str}."
                )
            if remaining >= previous_remaining:
                raise ValueError(
                    f"Period {period} checkpoint game clocks must strictly decrease."
                )
            if video_sec <= previous_video:
                raise ValueError(
                    f"Period {period} checkpoint video timestamps must strictly increase."
                )
            parsed_checkpoints.append((str(clock_str).strip(), video_sec))
            previous_remaining = remaining
            previous_video = video_sec

        configs[p_int] = PeriodSyncConfig(
            period=p_int,
            start_seconds=start_sec,
            end_seconds=end_sec,
            period_length_seconds=period_len,
            clock_scale=scale,
            checkpoints=parsed_checkpoints,
            next_period_start_seconds=next_period_start,
        )

    return configs


def map_clock_to_video_seconds(
    period: int,
    game_clock: str,
    sync_configs: dict[int, PeriodSyncConfig],
) -> float | None:
    """Map a single `(period, game_clock)` pair to a video timestamp in seconds.

    Without checkpoints this is the original linear interpolation between the
    period start anchor and either the end anchor or the clock-scale estimate.
    With checkpoints, the mapping follows a sorted piecewise-linear path from
    the start anchor through the checkpoints to the end anchor.
    """
    cfg = sync_configs.get(int(period))
    if cfg is None:
        return None

    points: list[tuple[float, float]] = [
        (cfg.period_length_seconds, cfg.start_seconds)
    ]
    checkpoint_points = sorted(
        ((parse_game_clock(clock), video_seconds) for clock, video_seconds in cfg.checkpoints),
        key=lambda pair: pair[0],
        reverse=True,
    )
    points.extend(checkpoint_points)

    if cfg.end_seconds is not None and cfg.end_seconds > cfg.start_seconds:
        end_seconds = cfg.end_seconds
    elif checkpoint_points:
        # Extrapolate forward from the last checkpoint using the observed pace so
        # stopped-clock periods never interpolate backward toward a 1:1 estimate.
        prev_clock, prev_video = points[-2]
        last_clock, last_video = points[-1]
        game_span = prev_clock - last_clock
        rate = (last_video - prev_video) / game_span if game_span > 0 else cfg.clock_scale
        end_seconds = last_video + last_clock * max(0.1, rate)
        if (
            cfg.next_period_start_seconds is not None
            and cfg.next_period_start_seconds > last_video
        ):
            end_seconds = min(end_seconds, cfg.next_period_start_seconds)
    else:
        end_seconds = cfg.start_seconds + cfg.period_length_seconds * cfg.clock_scale
        if (
            cfg.next_period_start_seconds is not None
            and cfg.next_period_start_seconds > cfg.start_seconds
        ):
            end_seconds = min(end_seconds, cfg.next_period_start_seconds)

    points.append((0.0, end_seconds))
    points.sort(key=lambda pair: pair[0], reverse=True)

    remaining = max(
        0.0,
        min(cfg.period_length_seconds, parse_game_clock(game_clock)),
    )
    for (high_clock, high_video), (low_clock, low_video) in zip(points, points[1:]):
        if low_clock <= remaining <= high_clock:
            span = high_clock - low_clock
            if span <= 0:
                continue
            fraction = (high_clock - remaining) / span
            return high_video + fraction * (low_video - high_video)

    # Defensive fallback for degenerate floating-point cases.
    return points[-1][1]


def synchronize_events(
    df: pd.DataFrame,
    sync_configs: dict[int, PeriodSyncConfig],
    overrides: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Populate `video_timestamp` (`HH:MM:SS`) for all events with configured periods.

    `overrides` maps a stable `event_id()` to an offset in seconds, applied after
    clock mapping. Existing two-argument calls keep their original behaviour.
    """
    out = df.copy()
    if out.empty:
        return out

    offsets = overrides or {}
    timestamps: list[str] = []
    sort_keys: list[tuple[int, float, int]] = []

    for idx, row in out.iterrows():
        period = int(row["period"])
        clock = str(row["game_clock"])
        sec = map_clock_to_video_seconds(period, clock, sync_configs)
        if sec is None:
            timestamps.append("")
            sort_keys.append((1, float(period) * 100000.0, int(idx)))
        else:
            sec += float(offsets.get(event_id(row), 0.0))
            timestamps.append(format_hms(sec))
            sort_keys.append((0, sec, int(idx)))

    out["video_timestamp"] = timestamps
    out["_sort_key"] = sort_keys
    out = out.sort_values("_sort_key").drop(columns=["_sort_key"]).reset_index(drop=True)
    return out
