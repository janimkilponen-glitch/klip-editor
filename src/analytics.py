"""Derived basketball analytics helpers.

Event identity is shared with synchronization so manual timestamp overrides
stay stable across reloads. The helpers in this module return *copies* with
derived columns; they never modify the canonical event schema.
"""

from __future__ import annotations

import re
import zlib
from typing import Any, Mapping

import pandas as pd

EVENT_ID_COLUMNS: tuple[str, ...] = (
    "period",
    "game_clock",
    "team",
    "player_number",
    "event_type",
    "description",
)

SUMMARY_COLUMNS: tuple[str, ...] = (
    "player",
    "events",
    "points",
    "field_goals",
    "field_goal_attempts",
    "fg_pct",
    "threes_made",
    "three_attempts",
    "free_throws_made",
    "free_throw_attempts",
    "assists",
    "rebounds",
    "steals",
    "blocks",
    "turnovers",
    "fouls",
)

CHART_COLUMNS: tuple[str, ...] = (
    "x",
    "y",
    "zone",
    "result",
    "player",
    "period",
    "game_clock",
    "description",
)

_MADE_RE = re.compile(r"(\(made\)|\bmade\b|\(sisään\)|\bsisään\b|\bsisaan\b)", re.IGNORECASE)
_MISSED_RE = re.compile(r"(\(missed\)|\bmissed\b|\bmiss\b|\(ohi\)|\bohi\b)", re.IGNORECASE)
_FREE_THROW_RE = re.compile(r"(free\s*throw|vapaaheitto)", re.IGNORECASE)
_THREE_RE = re.compile(r"(\b3pt\b|\b3p\b|three[\s-]?point)", re.IGNORECASE)
_RIM_RE = re.compile(
    r"(layup|dunk|tip[\s-]?in|alley[\s-]?oop|ajo\s+layup|kääntölayup|donkki|tippaus)",
    re.IGNORECASE,
)
_MID_RANGE_RE = re.compile(
    r"(jump[\s-]?shot|hyppyheitto|pull[\s-]?up|pysäytys|floater|hook|"
    r"turnaround|fadeaway|koukkuheitto)",
    re.IGNORECASE,
)


def event_id(row: Mapping[str, Any]) -> str:
    """Return a deterministic identity string for an event.

    The canonical fields are joined with `|`. Including the team avoids
    collisions between identical actions by both sides at the same clock time.
    """
    return "|".join(str(row.get(column) or "") for column in EVENT_ID_COLUMNS)


def _stable_fraction(seed: str) -> float:
    """Return a deterministic 0..1 value for a seed (CRC32, not Python hash)."""
    return (zlib.crc32(seed.encode("utf-8")) & 0xFFFFFFFF) / 0xFFFFFFFF


def _shot_zone(description: str) -> str:
    """Infer an approximate shot zone from an English or Finnish description."""
    text = description.lower()
    if _FREE_THROW_RE.search(text):
        return "free_throw"
    if _THREE_RE.search(text):
        return "three_point"
    if _RIM_RE.search(text):
        return "rim"
    if _MID_RANGE_RE.search(text):
        return "mid_range"
    # A shot without a more specific description is treated as mid-range.
    return "mid_range"


def _shot_result(description: str) -> str:
    """Return `Made`, `Missed`, or `Unknown` from a localized description."""
    text = description.lower()
    if _MISSED_RE.search(text):
        return "Missed"
    if _MADE_RE.search(text):
        return "Made"
    return "Unknown"


def _chart_coordinates(zone: str, identity: str) -> tuple[float, float]:
    """Return deterministic approximate half-court coordinates in feet."""
    fx = _stable_fraction(f"{identity}|x")
    fy = _stable_fraction(f"{identity}|y")

    if zone == "free_throw":
        return round(-2.0 + 4.0 * fx, 2), round(14.0 + 2.0 * fy, 2)
    if zone == "rim":
        return round(-6.0 + 12.0 * fx, 2), round(1.0 + 4.0 * fy, 2)
    if zone == "three_point":
        if fx < 0.30:
            x = -22.0 + 2.0 * (fx / 0.30)
        elif fx < 0.60:
            x = 22.0 - 2.0 * ((fx - 0.30) / 0.30)
        else:
            x = -20.0 + 40.0 * ((fx - 0.60) / 0.40)
        return round(x, 2), round(23.0 + 5.0 * fy, 2)
    # Mid-range, including generic two-point shot descriptions.
    return round(-18.0 + 36.0 * fx, 2), round(8.0 + 10.0 * fy, 2)


def enrich_events(df: pd.DataFrame, team: str | None = None) -> pd.DataFrame:
    """Return a copy of `df` with derived, non-canonical analytics columns.

    Derived columns: `event_id`, `player_label`, `points`, `shot_zone`,
    `shot_result`, `field_goal_attempt`, `field_goal_made`,
    `three_point_attempt`, `three_point_made`, `free_throw_attempt`,
    `free_throw_made`, `chart_x`, and `chart_y`.
    """
    out = df.copy()
    if team and "team" in out.columns:
        out = out[out["team"].astype(str) == team].copy()

    identities: list[str] = []
    player_labels: list[str] = []
    descriptions: list[str] = []
    zones: list[str] = []
    results: list[str] = []
    coordinates: list[tuple[float, float]] = []

    for _, row in out.iterrows():
        identity = event_id(row)
        number = str(row.get("player_number") or "").strip()
        name = str(row.get("player_name") or "").strip()
        if number and name:
            player = f"#{number} {name}"
        else:
            player = name or number or "Team"

        description = str(row.get("description") or "").strip()
        event_type = str(row.get("event_type") or "").strip().lower()
        text = f"{description} {event_type}"
        zone = _shot_zone(text) if event_type == "shot" else ""
        result = _shot_result(text) if event_type == "shot" else ""
        coords = _chart_coordinates(zone, identity) if zone else (0.0, 0.0)

        identities.append(identity)
        player_labels.append(player)
        descriptions.append(description)
        zones.append(zone)
        results.append(result)
        coordinates.append(coords)

    out["event_id"] = identities
    out["player_label"] = player_labels
    out["shot_zone"] = zones
    out["shot_result"] = results
    out["chart_x"] = [point[0] for point in coordinates]
    out["chart_y"] = [point[1] for point in coordinates]

    is_shot = out["event_type"].astype(str).str.strip().str.lower() == "shot"
    is_free_throw = out["shot_zone"].eq("free_throw")
    is_field_goal = is_shot & ~is_free_throw
    made = out["shot_result"].eq("Made")
    is_three = out["shot_zone"].eq("three_point")

    out["field_goal_attempt"] = is_field_goal
    out["field_goal_made"] = is_field_goal & made
    out["three_point_attempt"] = is_field_goal & is_three
    out["three_point_made"] = is_field_goal & is_three & made
    out["free_throw_attempt"] = is_shot & is_free_throw
    out["free_throw_made"] = is_shot & is_free_throw & made

    out["points"] = (
        out["field_goal_made"].astype(int) * 2
        + out["three_point_made"].astype(int)
        + out["free_throw_made"].astype(int)
    )
    return out


def _percentage(made: int, attempted: int) -> str:
    """Format a percentage, or a dash when there are no attempts."""
    return f"{made / attempted * 100:.1f}%" if attempted else "-"


def player_summary(
    df: pd.DataFrame,
    team: str | None = None,
    unknown_player_label: str = "Team",
) -> pd.DataFrame:
    """Aggregate one row per player from `df` without changing canonical events."""
    enriched = enrich_events(df, team=team)
    if enriched.empty:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)

    if unknown_player_label != "Team":
        enriched["player_label"] = enriched["player_label"].replace(
            "Team", unknown_player_label
        )

    rows: list[dict[str, Any]] = []
    for player, group in enriched.groupby("player_label", sort=False):
        fg_att = int(group["field_goal_attempt"].sum())
        fg_made = int(group["field_goal_made"].sum())
        three_att = int(group["three_point_attempt"].sum())
        three_made = int(group["three_point_made"].sum())
        ft_att = int(group["free_throw_attempt"].sum())
        ft_made = int(group["free_throw_made"].sum())
        event_types = group["event_type"].astype(str).str.strip().str.lower()

        rows.append(
            {
                "player": str(player),
                "events": int(len(group)),
                "points": int(group["points"].sum()),
                "field_goals": fg_made,
                "field_goal_attempts": fg_att,
                "fg_pct": _percentage(fg_made, fg_att),
                "threes_made": three_made,
                "three_attempts": three_att,
                "free_throws_made": ft_made,
                "free_throw_attempts": ft_att,
                "assists": int(event_types.eq("assist").sum()),
                "rebounds": int(event_types.eq("rebound").sum()),
                "steals": int(event_types.eq("steal").sum()),
                "blocks": int(event_types.eq("block").sum()),
                "turnovers": int(event_types.eq("turnover").sum()),
                "fouls": int(event_types.eq("foul").sum()),
            }
        )

    summary = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
    return summary.sort_values(["points", "player"], ascending=[False, True]).reset_index(
        drop=True
    )


def shot_chart_data(df: pd.DataFrame, team: str | None = None) -> pd.DataFrame:
    """Return field-goal attempts with deterministic approximate court positions."""
    enriched = enrich_events(df, team=team)
    attempts = enriched[enriched["field_goal_attempt"]].copy()
    if attempts.empty:
        return pd.DataFrame(columns=CHART_COLUMNS)

    chart = pd.DataFrame(
        {
            "x": attempts["chart_x"].astype(float),
            "y": attempts["chart_y"].astype(float),
            "zone": attempts["shot_zone"].astype(str),
            "result": attempts["shot_result"].astype(str),
            "player": attempts["player_label"].astype(str),
            "period": attempts["period"].astype(str),
            "game_clock": attempts["game_clock"].astype(str),
            "description": attempts["description"].astype(str),
        }
    )
    return chart[list(CHART_COLUMNS)].reset_index(drop=True)
