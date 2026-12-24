"""Versioned project manifests for saving and restoring a full editing session.

A manifest stores the match data, synchronized events, period anchors, video
paths and export settings in one JSON file under `projects/`. It never changes
the canonical event schema: events are stored as plain records conforming to
`EVENT_COLUMNS` and normalized through `ensure_event_schema()` on load.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from src.scraper import EVENT_COLUMNS, ensure_event_schema

PROJECT_VERSION = 1
PERIOD_NUMBERS: tuple[int, ...] = (1, 2, 3, 4, 5, 6)
ANCHOR_PREFIXES: tuple[str, ...] = ("fg", "sync")
ANCHOR_BOUNDARIES: tuple[str, ...] = ("start", "end")
CHECKPOINT_BOUNDARY = "checkpoints"
ALL_BOUNDARIES: tuple[str, ...] = ANCHOR_BOUNDARIES + (CHECKPOINT_BOUNDARY,)
DEFAULT_AUTO_SYNC_SETTINGS: dict[str, Any] = {
    "crop_x": 0.0,
    "crop_y": 0.0,
    "crop_w": 1.0,
    "crop_h": 0.25,
    "sample_interval_sec": 30,
    "period_count": 4,
}


def _normalize_auto_sync_settings(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return validated auto-sync settings merged with defaults (never includes API keys)."""
    source = raw if isinstance(raw, Mapping) else {}
    return {
        "crop_x": float(source.get("crop_x", DEFAULT_AUTO_SYNC_SETTINGS["crop_x"])),
        "crop_y": float(source.get("crop_y", DEFAULT_AUTO_SYNC_SETTINGS["crop_y"])),
        "crop_w": float(source.get("crop_w", DEFAULT_AUTO_SYNC_SETTINGS["crop_w"])),
        "crop_h": float(source.get("crop_h", DEFAULT_AUTO_SYNC_SETTINGS["crop_h"])),
        "sample_interval_sec": int(
            source.get(
                "sample_interval_sec",
                DEFAULT_AUTO_SYNC_SETTINGS["sample_interval_sec"],
            )
        ),
        "period_count": int(
            source.get("period_count", DEFAULT_AUTO_SYNC_SETTINGS["period_count"])
        ),
    }


def _df_to_records(df: Any) -> list[dict[str, Any]]:
    """Convert an events DataFrame into JSON-safe records (NaN → empty string)."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        return []
    clean = df.copy()
    for column in clean.columns:
        clean[column] = clean[column].apply(
            lambda value: "" if pd.isna(value) else value
        )
    return clean.to_dict(orient="records")


def _records_to_df(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Rebuild a canonical events DataFrame from manifest records."""
    # Fill missing keys up front so pandas keeps object dtype; otherwise
    # ensure_event_schema() would fillna("") on float NaN columns (Pandas4Warning).
    complete = [
        {column: row.get(column, "pending" if column == "verified_status" else "")
         for column in EVENT_COLUMNS}
        for row in records
    ]
    frame = pd.DataFrame(complete, columns=EVENT_COLUMNS)
    return ensure_event_schema(frame)


@dataclass
class ProjectState:
    """Serializable snapshot of everything a user needs to resume an edit."""

    version: int = PROJECT_VERSION
    saved_at: str = ""
    match_info: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    raw_events: list[dict[str, Any]] = field(default_factory=list)
    division_url: str = ""
    division_matches: list[dict[str, Any]] = field(default_factory=list)
    # `period_anchors["sync"]["checkpoints"]` holds `{period: [(clock, video), ...]}`.
    period_anchors: dict[str, dict[str, Any]] = field(
        default_factory=lambda: {
            prefix: {boundary: {} for boundary in ALL_BOUNDARIES}
            for prefix in ANCHOR_PREFIXES
        }
    )
    clock_scale: float = 1.0
    timestamp_overrides: dict[str, float] = field(default_factory=dict)
    footage_source: str = ""
    video_path_in: str = ""
    fg_video_path_in: str = ""
    full_game_output_path: str = ""
    output_dir_in: str = ""
    fg_output_dir_in: str = ""
    fg_pre_pad: float = 3.0
    fg_post_pad: float = 5.0
    pre_roll: float = 7.0
    post_roll: float = 4.0
    filters: dict[str, Any] = field(
        default_factory=lambda: {
            "players": [],
            "event_types": [],
            "verified_only": False,
        }
    )
    auto_sync_settings: dict[str, Any] = field(
        default_factory=lambda: dict(DEFAULT_AUTO_SYNC_SETTINGS)
    )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict; integer period keys become strings."""
        anchors: dict[str, dict[str, Any]] = {}
        for prefix, boundaries in self.period_anchors.items():
            converted: dict[str, Any] = {}
            for boundary, values in boundaries.items():
                if boundary == CHECKPOINT_BOUNDARY:
                    converted[boundary] = {
                        str(period): [
                            [str(clock), str(video)] for clock, video in pairs
                        ]
                        for period, pairs in values.items()
                    }
                else:
                    converted[boundary] = {
                        str(period): str(value or "") for period, value in values.items()
                    }
            anchors[prefix] = converted
        return {
            "version": self.version,
            "saved_at": self.saved_at,
            "match_info": dict(self.match_info),
            "events": self.events,
            "raw_events": self.raw_events,
            "division_url": self.division_url,
            "division_matches": self.division_matches,
            "period_anchors": anchors,
            "clock_scale": float(self.clock_scale),
            "timestamp_overrides": dict(self.timestamp_overrides),
            "footage_source": self.footage_source,
            "video_path_in": self.video_path_in,
            "fg_video_path_in": self.fg_video_path_in,
            "full_game_output_path": self.full_game_output_path,
            "output_dir_in": self.output_dir_in,
            "fg_output_dir_in": self.fg_output_dir_in,
            "fg_pre_pad": float(self.fg_pre_pad),
            "fg_post_pad": float(self.fg_post_pad),
            "pre_roll": float(self.pre_roll),
            "post_roll": float(self.post_roll),
            "filters": dict(self.filters),
            "auto_sync_settings": _normalize_auto_sync_settings(self.auto_sync_settings),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ProjectState:
        """Build a state from a manifest, tolerating missing optional keys."""
        if not isinstance(payload, Mapping):
            raise ValueError("Project file must contain a JSON object.")

        version = payload.get("version", PROJECT_VERSION)
        if not isinstance(version, int) or version < 1:
            raise ValueError(f"Invalid project version: {version!r}.")
        if version > PROJECT_VERSION:
            raise ValueError(
                f"Unsupported project version {version} "
                f"(this app supports up to {PROJECT_VERSION})."
            )

        anchors_raw = payload.get("period_anchors") or {}
        if not isinstance(anchors_raw, Mapping):
            anchors_raw = {}
        period_anchors: dict[str, dict[str, Any]] = {}
        for prefix in ANCHOR_PREFIXES:
            boundaries_raw = anchors_raw.get(prefix) or {}
            if not isinstance(boundaries_raw, Mapping):
                boundaries_raw = {}
            boundaries: dict[str, Any] = {}
            for boundary in ALL_BOUNDARIES:
                values_raw = boundaries_raw.get(boundary) or {}
                if not isinstance(values_raw, Mapping):
                    values_raw = {}
                if boundary == CHECKPOINT_BOUNDARY:
                    parsed: dict[int, list[tuple[str, str]]] = {}
                    for key, pairs in values_raw.items():
                        if not str(key).isdigit() or int(key) not in PERIOD_NUMBERS:
                            continue
                        clean_pairs: list[tuple[str, str]] = []
                        for pair in pairs or []:
                            if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                                clean_pairs.append((str(pair[0]), str(pair[1])))
                        if clean_pairs:
                            parsed[int(key)] = clean_pairs
                    boundaries[boundary] = parsed
                else:
                    boundaries[boundary] = {
                        int(key): str(value or "")
                        for key, value in values_raw.items()
                        if str(key).isdigit() and int(key) in PERIOD_NUMBERS
                    }
            period_anchors[prefix] = boundaries

        filters_raw = payload.get("filters") or {}
        if not isinstance(filters_raw, Mapping):
            filters_raw = {}
        filters: dict[str, Any] = {
            "players": list(filters_raw.get("players") or []),
            "event_types": list(filters_raw.get("event_types") or []),
            "verified_only": bool(filters_raw.get("verified_only", False)),
        }

        events = payload.get("events") or []
        raw_events = payload.get("raw_events") or []
        overrides_raw = payload.get("timestamp_overrides") or {}
        if not isinstance(overrides_raw, Mapping):
            overrides_raw = {}
        return cls(
            version=version,
            saved_at=str(payload.get("saved_at") or ""),
            match_info=dict(payload.get("match_info") or {}),
            events=[dict(row) for row in events if isinstance(row, Mapping)],
            raw_events=[dict(row) for row in raw_events if isinstance(row, Mapping)],
            division_url=str(payload.get("division_url") or ""),
            division_matches=list(payload.get("division_matches") or []),
            period_anchors=period_anchors,
            clock_scale=float(payload.get("clock_scale") or 1.0),
            timestamp_overrides={
                str(key): float(value) for key, value in overrides_raw.items()
            },
            footage_source=str(payload.get("footage_source") or ""),
            video_path_in=str(payload.get("video_path_in") or ""),
            fg_video_path_in=str(payload.get("fg_video_path_in") or ""),
            full_game_output_path=str(payload.get("full_game_output_path") or ""),
            output_dir_in=str(payload.get("output_dir_in") or ""),
            fg_output_dir_in=str(payload.get("fg_output_dir_in") or ""),
            fg_pre_pad=float(payload.get("fg_pre_pad", 3.0)),
            fg_post_pad=float(payload.get("fg_post_pad", 5.0)),
            pre_roll=float(payload.get("pre_roll", 7.0)),
            post_roll=float(payload.get("post_roll", 4.0)),
            filters=filters,
            auto_sync_settings=_normalize_auto_sync_settings(
                payload.get("auto_sync_settings")
            ),
        )


def collect_state(state: Mapping[str, Any]) -> ProjectState:
    """Collect a ProjectState from a Streamlit session-state mapping."""
    period_anchors = {
        prefix: {
            boundary: {
                period: str(
                    state.get(f"{prefix}_p{period}_{boundary}_in") or ""
                ).strip()
                for period in PERIOD_NUMBERS
            }
            for boundary in ANCHOR_BOUNDARIES
        }
        for prefix in ANCHOR_PREFIXES
    }
    checkpoints: dict[int, list[tuple[str, str]]] = {}
    for period in PERIOD_NUMBERS:
        pairs: list[tuple[str, str]] = []
        for index in range(1, 4):
            clock = str(state.get(f"checkpoint_p{period}_{index}_clock") or "").strip()
            video = str(state.get(f"checkpoint_p{period}_{index}_video") or "").strip()
            if clock or video:
                pairs.append((clock, video))
        if pairs:
            checkpoints[period] = pairs
    period_anchors["sync"][CHECKPOINT_BOUNDARY] = checkpoints

    overrides_raw = state.get("timestamp_overrides") or {}
    return ProjectState(
        match_info=dict(state.get("match_info") or {}),
        events=_df_to_records(state.get("events_df")),
        raw_events=_df_to_records(state.get("raw_events_df")),
        division_url=str(state.get("division_url") or ""),
        division_matches=list(state.get("division_matches") or []),
        period_anchors=period_anchors,
        clock_scale=float(state.get("clock_scale") or 1.0),
        timestamp_overrides={
            str(key): float(value) for key, value in dict(overrides_raw).items()
        },
        footage_source=str(state.get("sync_footage_source") or ""),
        video_path_in=str(state.get("video_path_in") or ""),
        fg_video_path_in=str(state.get("fg_video_path_in") or ""),
        full_game_output_path=str(state.get("full_game_output_path") or ""),
        output_dir_in=str(state.get("output_dir_in") or ""),
        fg_output_dir_in=str(state.get("fg_output_dir_in") or ""),
        fg_pre_pad=float(state.get("fg_pre_pad") or 0.0),
        fg_post_pad=float(state.get("fg_post_pad") or 0.0),
        pre_roll=float(state.get("clip_pre_roll") or 0.0),
        post_roll=float(state.get("clip_post_roll") or 0.0),
        filters={
            "players": list(state.get("filter_players") or []),
            "event_types": list(state.get("filter_event_types") or []),
            "verified_only": bool(state.get("ingest_verified_only", False)),
        },
        auto_sync_settings=_normalize_auto_sync_settings(
            {
                "crop_x": state.get("auto_sync_crop_x", DEFAULT_AUTO_SYNC_SETTINGS["crop_x"]),
                "crop_y": state.get("auto_sync_crop_y", DEFAULT_AUTO_SYNC_SETTINGS["crop_y"]),
                "crop_w": state.get("auto_sync_crop_w", DEFAULT_AUTO_SYNC_SETTINGS["crop_w"]),
                "crop_h": state.get("auto_sync_crop_h", DEFAULT_AUTO_SYNC_SETTINGS["crop_h"]),
                "sample_interval_sec": state.get(
                    "auto_sync_interval",
                    DEFAULT_AUTO_SYNC_SETTINGS["sample_interval_sec"],
                ),
                "period_count": state.get(
                    "auto_sync_period_count",
                    DEFAULT_AUTO_SYNC_SETTINGS["period_count"],
                ),
            }
        ),
    )


def apply_state(state: dict[str, Any], project: ProjectState) -> None:
    """Apply a ProjectState to a mutable session-state dict."""
    events_df = _records_to_df(project.events)
    state["events_df"] = events_df
    state["raw_events_df"] = (
        _records_to_df(project.raw_events)
        if project.raw_events
        else events_df.copy()
    )
    state["match_info"] = dict(project.match_info)
    state["division_url"] = project.division_url
    state["division_matches"] = list(project.division_matches)

    for prefix in ANCHOR_PREFIXES:
        boundaries = project.period_anchors.get(prefix) or {}
        for boundary in ANCHOR_BOUNDARIES:
            values = boundaries.get(boundary) or {}
            for period in PERIOD_NUMBERS:
                state[f"{prefix}_p{period}_{boundary}_in"] = str(values.get(period, ""))

    sync_checkpoints = (
        project.period_anchors.get("sync", {}).get(CHECKPOINT_BOUNDARY) or {}
    )
    for period in PERIOD_NUMBERS:
        pairs = list(sync_checkpoints.get(period) or [])
        for index in range(1, 4):
            clock, video = pairs[index - 1] if index <= len(pairs) else ("", "")
            state[f"checkpoint_p{period}_{index}_clock"] = str(clock)
            state[f"checkpoint_p{period}_{index}_video"] = str(video)

    state["clock_scale"] = float(project.clock_scale)
    state["clock_scale_in"] = float(project.clock_scale)
    state["timestamp_overrides"] = dict(project.timestamp_overrides)
    state["sync_footage_source"] = project.footage_source
    state["video_path_in"] = project.video_path_in
    state["fg_video_path_in"] = project.fg_video_path_in
    state["full_game_output_path"] = project.full_game_output_path
    state["output_dir_in"] = project.output_dir_in
    state["fg_output_dir_in"] = project.fg_output_dir_in
    state["fg_pre_pad"] = float(project.fg_pre_pad)
    state["fg_post_pad"] = float(project.fg_post_pad)
    state["clip_pre_roll"] = float(project.pre_roll)
    state["clip_post_roll"] = float(project.post_roll)
    state["filter_players"] = list(project.filters.get("players") or [])
    state["filter_event_types"] = list(project.filters.get("event_types") or [])
    state["ingest_verified_only"] = bool(project.filters.get("verified_only", False))
    auto = _normalize_auto_sync_settings(project.auto_sync_settings)
    state["auto_sync_crop_x"] = float(auto["crop_x"])
    state["auto_sync_crop_y"] = float(auto["crop_y"])
    state["auto_sync_crop_w"] = float(auto["crop_w"])
    state["auto_sync_crop_h"] = float(auto["crop_h"])
    state["auto_sync_interval"] = int(auto["sample_interval_sec"])
    state["auto_sync_period_count"] = int(auto["period_count"])


def save_project(state: ProjectState, file_path: str | Path) -> Path:
    """Write a UTF-8 project manifest and return the created path."""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = state.to_dict()
    payload["saved_at"] = datetime.now().isoformat(timespec="seconds")
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return path


def load_project(file_path: str | Path) -> ProjectState:
    """Read and validate a project manifest."""
    path = Path(file_path)
    if not path.is_file():
        raise ValueError(f"Project file not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid project JSON in {path.name}: {exc}") from exc
    return ProjectState.from_dict(payload)
