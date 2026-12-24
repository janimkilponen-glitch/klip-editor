"""Automated tests for Basket.fi ingestion, PBP parsing, sync, chapters, and FFmpeg."""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator
from unittest.mock import patch

import pandas as pd
import pytest

from src.analytics import enrich_events, event_id, player_summary, shot_chart_data
from src.vision_sync import (
    ClockObservation,
    DEFAULT_GEMINI_MODEL,
    ProposedPeriodSync,
    ScoreboardCrop,
    VisionRateLimitError,
    VisionResponseError,
    VisionTimeoutError,
    build_crop_filter,
    observation_from_dict,
    observation_to_dict,
    parse_gemini_clock_response,
    proposal_from_dict,
    proposal_to_dict,
    propose_sync_checkpoints,
    query_gemini_scoreboard,
    resolve_api_key,
    scan_video_for_clocks,
)
from src.scraper import (
    DEFAULT_DIVISION_URL,
    DEFAULT_TEAM_NAME,
    EVENT_COLUMNS,
    decode_sportradar_state,
    encode_sportradar_state,
    fetch_division_matches,
    fetch_play_by_play,
    load_events_file,
    parse_basket_url,
    parse_iso_clock,
    parse_pasted_pbp,
    save_events_csv,
    save_events_json,
)
from src.project import ProjectState, apply_state, collect_state, load_project, save_project
from src.sync import (
    build_sync_configs,
    format_hms,
    map_clock_to_video_seconds,
    parse_game_clock,
    parse_hms,
    synchronize_events,
)
from src.video_processor import (
    build_clip_specs,
    build_full_game_clips,
    check_ffmpeg,
    compute_trimmed_period_anchors,
    create_highlight_reel,
    enforce_youtube_chapter_rules,
    extract_thumbnail,
    find_ffmpeg_binary,
    generate_full_game_youtube_chapters,
    generate_youtube_chapters,
    probe_video,
    remap_timestamp_to_trimmed_timeline,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def _load_fixture(name: str) -> dict[str, Any]:
    """Load a captured API response from tests/fixtures/."""
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


@contextmanager
def patched_basket_fi_responses() -> Iterator[None]:
    """Replace scraper HTTP helpers with captured offline responses."""
    divisions = _load_fixture("divisions_sample.json")
    pbp = _load_fixture("pbp_sample.json")

    def fake_request_json(url: str, timeout: int = 20) -> dict[str, Any]:
        assert "/games" in url, f"Unexpected Basket.fi URL: {url}"
        return divisions

    def fake_sportradar(query_string: str, timeout: int = 20) -> dict[str, Any]:
        if query_string.startswith("fixtureId="):
            return pbp["summary"]
        if query_string.startswith("state="):
            return pbp["detail"]
        raise AssertionError(f"Unexpected Sportradar query: {query_string}")

    with (
        patch("src.scraper._request_json", side_effect=fake_request_json),
        patch("src.scraper._fetch_sportradar_endpoint", side_effect=fake_sportradar),
    ):
        yield


def test_state_roundtrip_and_url_parsing() -> None:
    payload = {
        "s": "47140700-a8ea-11f1-894f-07b4fc70fc71",
        "l": "en-EN",
        "z": "pbp",
        "f": "f96bd8a7-a8ef-11f1-97a3-a9de013d7b12",
    }
    token = encode_sportradar_state(payload)
    assert decode_sportradar_state(token) == payload

    live_url = f"https://basket.fi/live/?~w=f~{token}"
    parsed = parse_basket_url(live_url)
    assert parsed["fixture_id"] == payload["f"]
    assert parsed["season_canonical_id"] == payload["s"]

    div_parsed = parse_basket_url(DEFAULT_DIVISION_URL)
    assert div_parsed["division"] == "a5b927e3-07e6-50de-8a6c-ea413ca78b46"
    assert div_parsed["season"] == "eb665274-76f7-5c29-a8ec-1856e386b4e2"


def test_parse_iso_clock() -> None:
    assert parse_iso_clock("PT10M0S") == "10:00"
    assert parse_iso_clock("PT9M2S") == "09:02"
    assert parse_iso_clock("PT45S") == "00:45"
    assert parse_iso_clock("8:05") == "08:05"


def test_parse_pasted_pbp_single_and_multiline() -> None:
    sample_text = """
    1. erä
    09:49  0 - 0  Oulun NMKY  #66 Enni Maajaakkola  Torjunta
    09:02  3 - 0  Oulun NMKY  #9 Elsa Jussila  3pt Jump Shot made
    08:48  Kouvot  #6 Sesilia Suninen  Turnover
    08:48  Oulun NMKY  #66 Enni Maajaakkola  Steal
    2. erä
    07:30
    15 - 12
    Oulun NMKY #28 Elisa Alaluusua
    Defensive Rebound
    OT1
    04:10  58 - 58  Oulun NMKY  #31 Essina Mäkinen  2p layup (sisään)
    """
    df = parse_pasted_pbp(sample_text, team_filter=DEFAULT_TEAM_NAME)
    assert list(df.columns) == EVENT_COLUMNS
    assert len(df) == 5
    assert list(df["period"]) == [1, 1, 1, 2, 5]
    assert list(df["event_type"]) == ["block", "shot", "steal", "rebound", "shot"]
    assert list(df["player_number"]) == ["66", "9", "66", "28", "31"]
    assert all(df["verified_status"] == "pending")


def test_clock_sync_and_youtube_chapters() -> None:
    df = pd.DataFrame(
        [
            {
                "period": 1,
                "game_clock": "09:00",
                "video_timestamp": "",
                "team": "Oulun NMKY",
                "player_number": "9",
                "player_name": "Elsa Jussila",
                "event_type": "shot",
                "description": "3p hyppyheitto (sisään)",
                "verified_status": "pending",
            },
            {
                "period": 2,
                "game_clock": "05:00",
                "video_timestamp": "",
                "team": "Oulun NMKY",
                "player_number": "66",
                "player_name": "Enni Maajaakkola",
                "event_type": "steal",
                "description": "Riisto",
                "verified_status": "pending",
            },
        ]
    )

    configs = build_sync_configs(
        period_starts={1: "00:05:00", 2: "00:25:00"},
        period_ends={2: "00:45:00"},
    )
    synced = synchronize_events(df, configs)
    # Q1: 09:00 remaining -> 1:00 elapsed -> 00:06:00
    assert synced.loc[0, "video_timestamp"] == "00:06:00"
    # Q2: 05:00 remaining -> halfway between 00:25:00 and 00:45:00 -> 00:35:00
    assert synced.loc[1, "video_timestamp"] == "00:35:00"

    # OT1 check (5-minute period)
    ot_cfg = build_sync_configs(period_starts={5: "01:30:00"})
    assert format_hms(map_clock_to_video_seconds(5, "04:00", ot_cfg)) == "01:31:00"

    chapters = generate_youtube_chapters(
        synced, pre_roll_offset=7.0, include_intro_chapter=True, language="en"
    )
    lines = chapters.splitlines()
    assert lines[0] == "00:00 - Game start"
    assert lines[1] == "05:53 - #9 Elsa Jussila: 3p hyppyheitto (sisään)"
    assert lines[2] == "34:53 - #66 Enni Maajaakkola: Riisto"

    chapters_fi = generate_youtube_chapters(
        synced, pre_roll_offset=7.0, include_intro_chapter=True, language="fi"
    )
    assert chapters_fi.splitlines()[0] == "00:00 - Ottelun alku"


def test_parse_hms_accepts_minutes_over_59() -> None:
    # AI models sometimes emit MM:SS with >59 minutes instead of H:MM:SS.
    assert parse_hms("69:46") == 4186.0
    assert parse_hms("105:20") == 6320.0
    assert format_hms(parse_hms("69:46")) == "01:09:46"
    # Canonical H:MM:SS still works and must keep minutes < 60.
    assert parse_hms("01:09:46") == 4186.0
    assert parse_hms("12:34") == 754.0
    assert parse_hms("") is None
    assert parse_hms(None) is None


def test_parse_hms_rejects_invalid_components() -> None:
    with pytest.raises(ValueError):
        parse_hms("12:75")
    with pytest.raises(ValueError):
        parse_hms("00:75:00")
    with pytest.raises(ValueError):
        parse_hms("not-a-timestamp")


def test_generate_youtube_chapters_tolerates_out_of_range_timestamps() -> None:
    # Regression: a '69:46' timestamp used to crash chapter generation.
    df = pd.DataFrame(
        [
            {
                "event_type": "3p",
                "shot_result": "made",
                "period": 3,
                "game_clock": "04:00",
                "video_timestamp": "69:46",
                "player_name": "Test Player",
                "player_number": "9",
                "team": "Oulun NMKY",
                "description": "3p hyppyheitto (sisään)",
            },
            {
                "event_type": "steal",
                "period": 4,
                "game_clock": "02:00",
                "video_timestamp": "12:75",  # invalid on purpose -> skipped
                "player_name": "Test Player",
                "player_number": "9",
                "team": "Oulun NMKY",
                "description": "Riisto",
            },
        ]
    )

    chapters = generate_youtube_chapters(df, pre_roll_offset=0.0, language="en")
    assert "1:09:46" in chapters
    # The invalid row is skipped instead of raising.
    assert "Riisto" not in chapters


def test_sync_checkpoints_piecewise_mapping() -> None:
    configs = build_sync_configs(
        period_starts={1: "00:05:00", 2: "00:25:00"},
        period_ends={2: "00:45:00"},
        checkpoints_by_period={
            1: [("08:00", "00:07:00"), ("05:00", "00:09:00")],
            2: [("05:00", "00:35:00")],
        },
    )

    assert format_hms(map_clock_to_video_seconds(2, "05:00", configs)) == "00:35:00"
    assert format_hms(map_clock_to_video_seconds(2, "10:00", configs)) == "00:25:00"
    assert format_hms(map_clock_to_video_seconds(2, "00:00", configs)) == "00:45:00"
    assert format_hms(map_clock_to_video_seconds(2, "02:30", configs)) == "00:40:00"
    # Two checkpoints without an end anchor: midpoint of the 08:00 -> 05:00 segment.
    assert format_hms(map_clock_to_video_seconds(1, "06:30", configs)) == "00:08:00"

    plain = build_sync_configs(
        period_starts={1: "00:05:00", 2: "00:25:00"}, period_ends={2: "00:45:00"}
    )
    assert format_hms(map_clock_to_video_seconds(1, "09:00", plain)) == "00:06:00"
    assert format_hms(map_clock_to_video_seconds(2, "05:00", plain)) == "00:35:00"


def test_sync_checkpoint_validation() -> None:
    with pytest.raises(ValueError, match="Period 2 checkpoint game clocks"):
        build_sync_configs(
            period_starts={2: "00:25:00"},
            period_ends={2: "00:45:00"},
            checkpoints_by_period={2: [("05:00", "00:35:00"), ("06:00", "00:37:00")]},
        )
    with pytest.raises(ValueError, match="Period 1 checkpoint video timestamps"):
        build_sync_configs(
            period_starts={1: "00:05:00"},
            checkpoints_by_period={1: [("08:00", "00:07:00"), ("05:00", "00:06:00")]},
        )
    with pytest.raises(ValueError, match="Period 1 checkpoint clock"):
        build_sync_configs(
            period_starts={1: "00:05:00"},
            checkpoints_by_period={1: [("11:00", "00:07:00")]},
        )
    # Stoppage-stretched checkpoint past 10:00 is allowed up to next period start.
    stretched = build_sync_configs(
        period_starts={1: "00:00:22", 2: "00:21:00"},
        checkpoints_by_period={1: [("00:30", "00:19:48")]},
    )
    assert format_hms(map_clock_to_video_seconds(1, "00:30", stretched)) == "00:19:48"
    # Extrapolation past 00:30 moves forward (between 00:19:48 and 00:21:00), never backward.
    late_q1 = map_clock_to_video_seconds(1, "00:15", stretched)
    assert late_q1 is not None and (19 * 60 + 48) < late_q1 <= (21 * 60)

    # Checkpoint past the next period's start is rejected.
    with pytest.raises(ValueError, match="between 00:00:22 and 00:21:00"):
        build_sync_configs(
            period_starts={1: "00:00:22", 2: "00:21:00"},
            checkpoints_by_period={1: [("00:30", "00:21:30")]},
        )

    # Without an explicit end or next period start, stretched checkpoints are also valid.
    single_period = build_sync_configs(
        period_starts={1: "00:00:22"},
        checkpoints_by_period={1: [("00:30", "00:19:48")]},
    )
    assert format_hms(map_clock_to_video_seconds(1, "00:30", single_period)) == "00:19:48"


def test_sync_overrides_applied_and_cleared() -> None:
    df = pd.DataFrame(
        [
            {
                "period": 1,
                "game_clock": "09:00",
                "video_timestamp": "",
                "team": "Oulun NMKY",
                "player_number": "9",
                "player_name": "Elsa Jussila",
                "event_type": "shot",
                "description": "3p jump shot (made)",
                "verified_status": "pending",
            }
        ],
        columns=EVENT_COLUMNS,
    )
    configs = build_sync_configs(period_starts={1: "00:05:00"})
    key = event_id(df.iloc[0])

    nudged = synchronize_events(df, configs, overrides={key: 15.0})
    assert nudged.loc[0, "video_timestamp"] == "00:06:15"
    reset = synchronize_events(df, configs, overrides={})
    assert reset.loc[0, "video_timestamp"] == "00:06:00"
    assert event_id(df.iloc[0]) == key
    changed = df.iloc[0].to_dict()
    changed["description"] = "2p jump shot (missed)"
    assert event_id(changed) != key


def test_youtube_chapter_rules() -> None:
    merged = enforce_youtube_chapter_rules(
        [(0, "A"), (20, "B"), (30, "C"), (33, "D"), (50, "E")]
    )
    assert merged == [(0, "A"), (20, "B"), (30, "C / D"), (50, "E")]

    normalized = enforce_youtube_chapter_rules([(12, "X"), (30, "Y")])
    assert normalized[0] == (0, "X")

    with_intro = enforce_youtube_chapter_rules(
        [(0, "Event at zero"), (20, "B"), (35, "C")], first_label="Game start"
    )
    assert with_intro[0] == (0, "Game start / Event at zero")
    assert len(with_intro) == 3


def test_build_clip_specs_uses_language() -> None:
    df = pd.DataFrame(
        [
            {
                "period": 1,
                "game_clock": "09:50",
                "video_timestamp": "00:00:10",
                "team": "Oulun NMKY",
                "player_number": "",
                "player_name": "",
                "event_type": "shot",
                "description": "3p hyppyheitto (sisään)",
                "verified_status": "pending",
            }
        ],
        columns=EVENT_COLUMNS,
    )
    english = build_clip_specs(df, language="en")
    finnish = build_clip_specs(df, language="fi")
    assert english[0].label.startswith("Team:")
    assert finnish[0].label.startswith("Joukkue:")


def test_full_game_clips_and_remapped_chapters() -> None:
    starts = {1: "00:05:00", 2: "00:25:00", 3: "00:55:00", 4: "01:15:00"}
    ends = {1: "00:20:00", 2: "00:40:00", 3: "01:10:00", 4: "01:30:00"}

    clips = build_full_game_clips(
        period_starts=starts,
        period_ends=ends,
        pre_padding=0.0,
        post_padding=0.0,
        language="en",
    )
    assert len(clips) == 4
    # Each period is 15 minutes (900s) -> 60 minutes total (3600s)
    assert sum(c.duration_sec for c in clips) == 3600.0

    # 00:55:00 (start of Q3 after 15-min halftime) maps to 00:30:00 (1800s) in trimmed video!
    assert remap_timestamp_to_trimmed_timeline(55 * 60.0, clips) == 1800.0
    # 00:47:00 (middle of halftime) is removed -> None
    assert remap_timestamp_to_trimmed_timeline(47 * 60.0, clips) is None

    synced_df = pd.DataFrame(
        [
            {
                "period": 1,
                "game_clock": "09:00",
                "video_timestamp": "00:06:00",
                "team": "Oulun NMKY",
                "player_number": "9",
                "player_name": "Elsa Jussila",
                "event_type": "shot",
                "description": "3pt jump shot (made)",
                "verified_status": "pending",
            },
            {
                "period": 3,
                "game_clock": "09:00",
                "video_timestamp": "00:56:00",
                "team": "Oulun NMKY",
                "player_number": "66",
                "player_name": "Enni Maajaakkola",
                "event_type": "steal",
                "description": "Steal",
                "verified_status": "pending",
            },
        ]
    )

    # Quarter-only chapters
    q_chapters = generate_full_game_youtube_chapters(clips, include_events=False, language="en")
    q_lines = q_chapters.splitlines()
    assert q_lines == [
        "0:00:00 - Period 1",
        "0:15:00 - Period 2",
        "0:30:00 - Period 3",
        "0:45:00 - Period 4",
    ]

    # With remapped play-by-play events (5s pre-roll)
    full_chapters = generate_full_game_youtube_chapters(
        clips, synced_df=synced_df, include_events=True, pre_roll_offset=5.0, language="en"
    )
    assert "0:00:55 - #9 Elsa Jussila: 3pt jump shot (made)" in full_chapters
    assert "0:30:55 - #66 Enni Maajaakkola: Steal" in full_chapters


def test_compute_trimmed_period_anchors_with_padding() -> None:
    starts = {1: "00:05:00", 2: "00:25:00"}
    ends = {1: "00:20:00", 2: "00:40:00"}
    clips = build_full_game_clips(starts, ends, pre_padding=3.0, post_padding=5.0)
    # Each kept clip is 3s + 900s + 5s = 908s (15:08)
    t_starts, t_ends = compute_trimmed_period_anchors(starts, ends, clips)
    assert t_starts == {1: "00:00:03", 2: "00:15:11"}
    assert t_ends == {1: "00:15:03", 2: "00:30:11"}


def test_app_full_game_tab_standalone(tmp_path: Path) -> None:
    from unittest.mock import patch
    from streamlit.testing.v1 import AppTest

    app_file = Path(__file__).resolve().parent.parent / "app.py"
    fake_raw_mp4 = tmp_path / "Oulun_NMKY_raw.mp4"
    fake_raw_mp4.write_bytes(b"raw")
    fake_fg_mp4 = tmp_path / "Oulun_NMKY_full_game.mp4"
    fake_fg_mp4.write_bytes(b"trimmed")

    def fake_probe(path_arg: str | Path) -> dict:
        p = Path(path_arg)
        return {
            "path": str(p),
            "filename": p.name,
            "duration_sec": 3600.0 if "raw" in p.name else 1936.0,
            "duration_hms": "01:00:00" if "raw" in p.name else "00:32:16",
            "size_mb": 1200.0 if "raw" in p.name else 420.0,
            "width": 1920,
            "height": 1080,
            "video_codec": "h264",
            "audio_codec": "aac",
            "fps": 30.0,
        }

    with patch("src.video_processor.probe_video", side_effect=fake_probe):
        at = AppTest.from_file(app_file, default_timeout=20).run()
        assert not at.exception

        # Works standalone without Basket.fi data: fill raw video + Q1 & Q2 start/end in Tab 1
        at.text_input(key="fg_video_path_in").set_value(str(fake_raw_mp4)).run()
        at.text_input(key="fg_p1_start_in").set_value("00:02:00").run()
        at.text_input(key="fg_p1_end_in").set_value("00:18:00").run()
        at.text_input(key="fg_p2_start_in").set_value("00:21:00").run()
        at.text_input(key="fg_p2_end_in").set_value("00:37:00").run()
        assert not at.exception

        # Full-game chapters generated automatically in Tab 1
        assert any("00:00 - Period 1" in c.value for c in at.code)

        # Simulate trimmed full-game MP4 created, forward TRIMMED footage & timestamps
        at.session_state["full_game_output_path"] = str(fake_fg_mp4)
        at.segmented_control(key="fg_forward_source").set_value("trimmed").run()
        at.button(key="fg_btn_forward").click().run()
        assert not at.exception
        assert at.session_state["sync_p1_start_in"] == "00:00:03"
        assert at.session_state["sync_p1_end_in"] == "00:16:03"
        assert at.session_state["sync_p2_start_in"] == "00:16:11"
        assert at.session_state["sync_p2_end_in"] == "00:32:11"
        assert at.session_state["video_path_in"] == str(fake_fg_mp4)
        assert at.session_state["sync_footage_source"] == "trimmed"

        # Switch selector to RAW footage and forward -> restores raw timestamps AND raw video!
        at.segmented_control(key="fg_forward_source").set_value("raw").run()
        at.button(key="fg_btn_forward").click().run()
        assert not at.exception
        assert at.session_state["sync_p1_start_in"] == "00:02:00"
        assert at.session_state["sync_p1_end_in"] == "00:18:00"
        assert at.session_state["sync_p2_start_in"] == "00:21:00"
        assert at.session_state["sync_p2_end_in"] == "00:37:00"
        assert at.session_state["video_path_in"] == str(fake_raw_mp4)
        assert at.session_state["sync_footage_source"] == "raw"


def test_app_browse_video_and_output_folder(tmp_path: Path) -> None:
    from unittest.mock import patch
    from streamlit.testing.v1 import AppTest

    app_file = Path(__file__).resolve().parent.parent / "app.py"
    videos_dir = tmp_path / "videos"
    videos_dir.mkdir()
    picked_video = videos_dir / "game1.mp4"
    picked_video.write_bytes(b"x" * 16)
    output_dir = tmp_path / "highlights"
    output_dir.mkdir()

    synced_sample = pd.DataFrame(
        [
            {
                "period": 1,
                "game_clock": "09:00",
                "video_timestamp": "00:05:00",
                "team": "Oulun NMKY",
                "player_number": "9",
                "player_name": "Elsa Jussila",
                "event_type": "shot",
                "description": "3pt jump shot (made)",
                "verified_status": "pending",
            }
        ]
    )
    fake_meta = {
        "path": str(picked_video),
        "filename": "game1.mp4",
        "duration_sec": 7200.0,
        "duration_hms": "02:00:00",
        "size_mb": 2450.0,
        "width": 1920,
        "height": 1080,
        "video_codec": "h264",
        "audio_codec": "aac",
        "fps": 30.0,
    }

    with patch("src.video_processor.probe_video", return_value=fake_meta):
        at = AppTest.from_file(app_file, default_timeout=20)
        at.session_state["events_df"] = synced_sample
        at.session_state["raw_events_df"] = synced_sample
        at.run()
        assert not at.exception

        # Server-side browser dialog: navigate to the folder, click the video.
        at.button(key="btn_browse_video").click().run()
        assert not at.exception
        assert at.session_state["_browser_open"] is True
        # The path box is prefilled with the folder currently being browsed.
        assert (
            at.text_input(key="browser_path_input").value
            == at.session_state["_browser_cwd"]
        )
        at.text_input(key="browser_path_input").set_value(str(videos_dir)).run()
        at.button(key="browser_go_btn").click().run()
        assert not at.exception
        assert at.session_state["_browser_cwd"] == str(videos_dir)
        assert at.text_input(key="browser_path_input").value == str(videos_dir)
        at.button(key="browser_file_0").click().run()
        assert not at.exception
        assert at.session_state["_browser_open"] is False
        assert at.text_input(key="video_path_in").value == str(picked_video)
        assert at.session_state["video_meta"]["filename"] == "game1.mp4"

        # Folder picker: navigate and choose the current folder.
        at.button(key="btn_browse_output_dir").click().run()
        assert not at.exception
        assert (
            at.text_input(key="browser_path_input").value
            == at.session_state["_browser_cwd"]
        )
        at.text_input(key="browser_path_input").set_value(str(output_dir)).run()
        at.button(key="browser_go_btn").click().run()
        assert not at.exception
        assert at.text_input(key="browser_path_input").value == str(output_dir)
        at.button(key="browser_select_folder_btn").click().run()
        assert not at.exception
        assert at.session_state["_browser_open"] is False
        assert at.text_input(key="output_dir_in").value == str(output_dir)

        # Cancel closes the dialog without changing the path.
        at.button(key="btn_browse_output_dir").click().run()
        at.button(key="browser_cancel_btn").click().run()
        assert not at.exception
        assert at.session_state["_browser_open"] is False
        assert at.text_input(key="output_dir_in").value == str(output_dir)


def test_app_language_switcher() -> None:
    from streamlit.testing.v1 import AppTest

    app_file = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_file, default_timeout=20).run()
    assert not at.exception
    # Defaults to English
    assert any("Basketball video analysis" in title.value for title in at.title)

    # Switch to Finnish via sidebar segmented control
    at.segmented_control(key="lang").set_value("fi").run()
    assert not at.exception
    assert any("Koripallon videoanalyysi" in title.value for title in at.title)

    # Switch back to English
    at.segmented_control(key="lang").set_value("en").run()
    assert not at.exception
    assert any("Basketball video analysis" in title.value for title in at.title)


def test_app_team_filter_empty_shows_no_events() -> None:
    from streamlit.testing.v1 import AppTest

    app_file = Path(__file__).resolve().parent.parent / "app.py"
    opponent_only = pd.DataFrame(
        [
            {
                "period": 1,
                "game_clock": "08:48",
                "video_timestamp": "",
                "team": "Kouvot",
                "player_number": "6",
                "player_name": "Sesilia Suninen",
                "event_type": "turnover",
                "description": "Turnover",
                "verified_status": "pending",
            }
        ],
        columns=EVENT_COLUMNS,
    )

    at = AppTest.from_file(app_file, default_timeout=20)
    at.session_state["raw_events_df"] = opponent_only
    at.session_state["events_df"] = opponent_only
    at.run()
    assert not at.exception

    at.button(key="btn_refresh_team_filter").click().run()
    assert not at.exception
    assert at.session_state["events_df"].empty
    assert at.data_editor[0].value.empty


def test_json_csv_roundtrip(tmp_path: Path) -> None:
    df = parse_pasted_pbp(
        "Q1\n09:02 Oulun NMKY #9 Elsa Jussila 3p hyppyheitto (sisään)",
        team_filter=DEFAULT_TEAM_NAME,
    )
    json_path = save_events_json(df, tmp_path / "events.json")
    csv_path = save_events_csv(df, tmp_path / "events.csv")

    from_json = load_events_file(json_path)
    from_csv = load_events_file(csv_path)

    assert list(from_json.columns) == EVENT_COLUMNS
    assert list(from_csv.columns) == EVENT_COLUMNS
    assert len(from_json) == 1
    assert len(from_csv) == 1
    assert from_csv.loc[0, "player_number"] == "9"


def _sample_events_df() -> pd.DataFrame:
    """Two canonical events used by project-manifest tests."""
    return pd.DataFrame(
        [
            {
                "period": 1,
                "game_clock": "09:00",
                "video_timestamp": "00:06:00",
                "team": "Oulun NMKY",
                "player_number": "9",
                "player_name": "Elsa Jussila",
                "event_type": "shot",
                "description": "3p jump shot (made)",
                "verified_status": "verified",
            },
            {
                "period": 2,
                "game_clock": "05:00",
                "video_timestamp": "",
                "team": "Kouvot",
                "player_number": "6",
                "player_name": "Sesilia Suninen",
                "event_type": "turnover",
                "description": "Turnover",
                "verified_status": "pending",
            },
        ],
        columns=EVENT_COLUMNS,
    )


def test_project_roundtrip(tmp_path: Path) -> None:
    events = _sample_events_df()
    state: dict[str, Any] = {
        "events_df": events,
        "raw_events_df": events.copy(),
        "match_info": {
            "home_team": "Oulun NMKY",
            "away_team": "Kouvot",
            "venue": "Ouluhalli",
        },
        "division_url": "https://basket.fi/example",
        "division_matches": [{"fixture_id": "abc", "label": "2026-11-28 | Game"}],
        "clock_scale": 1.25,
        "sync_footage_source": "trimmed",
        "video_path_in": r"\\UNRAID\videos\cut.mp4",
        "fg_video_path_in": r"\\UNRAID\videos\raw.mp4",
        "full_game_output_path": r"\\UNRAID\videos\full.mp4",
        "output_dir_in": str(tmp_path),
        "fg_output_dir_in": str(tmp_path),
        "fg_pre_pad": 3.0,
        "fg_post_pad": 5.0,
        "clip_pre_roll": 7.0,
        "clip_post_roll": 4.0,
        "timestamp_overrides": {"event-1": 3.5},
        "filter_players": ["#9 Elsa Jussila"],
        "filter_event_types": ["shot", "steal"],
    }
    for period in range(1, 7):
        state[f"fg_p{period}_start_in"] = f"00:0{period}:00" if period <= 4 else ""
        state[f"fg_p{period}_end_in"] = f"00:0{period}:30" if period <= 4 else ""
        state[f"sync_p{period}_start_in"] = f"00:0{period}:05" if period <= 4 else ""
        state[f"sync_p{period}_end_in"] = ""
    state["checkpoint_p1_1_clock"] = "05:00"
    state["checkpoint_p1_1_video"] = "00:12:30"

    saved = save_project(collect_state(state), tmp_path / "project.json")
    assert saved.is_file()
    loaded = load_project(saved)
    assert loaded.version == 1
    assert loaded.saved_at
    assert loaded.match_info["venue"] == "Ouluhalli"
    assert loaded.clock_scale == 1.25
    assert loaded.period_anchors["fg"]["start"][1] == "00:01:00"
    assert loaded.period_anchors["fg"]["end"][1] == "00:01:30"
    assert loaded.period_anchors["sync"]["checkpoints"][1] == [("05:00", "00:12:30")]
    assert loaded.timestamp_overrides == {"event-1": 3.5}
    assert loaded.filters["players"] == ["#9 Elsa Jussila"]

    restored: dict[str, Any] = {}
    apply_state(restored, loaded)
    pd.testing.assert_frame_equal(
        restored["events_df"].reset_index(drop=True), events.reset_index(drop=True)
    )
    assert restored["sync_p1_start_in"] == "00:01:05"
    assert restored["checkpoint_p1_1_clock"] == "05:00"
    assert restored["checkpoint_p1_1_video"] == "00:12:30"
    assert restored["timestamp_overrides"] == {"event-1": 3.5}
    assert restored["video_path_in"] == r"\\UNRAID\videos\cut.mp4"
    assert restored["filter_event_types"] == ["shot", "steal"]
    assert restored["clip_post_roll"] == 4.0


def test_project_missing_optional_keys(tmp_path: Path) -> None:
    path = tmp_path / "minimal.json"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "events": [
                    {
                        "period": 1,
                        "game_clock": "09:00",
                        "event_type": "shot",
                        "description": "3p",
                        "team": "Oulun NMKY",
                        "player_number": "9",
                        "player_name": "Elsa Jussila",
                        "verified_status": "pending",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    project = load_project(path)
    assert project.saved_at == ""
    assert project.clock_scale == 1.0
    assert project.pre_roll == 7.0
    assert project.post_roll == 4.0
    assert project.period_anchors == {
        "fg": {"start": {}, "end": {}, "checkpoints": {}},
        "sync": {"start": {}, "end": {}, "checkpoints": {}},
    }
    assert project.timestamp_overrides == {}

    restored: dict[str, Any] = {}
    apply_state(restored, project)
    assert len(restored["events_df"]) == 1
    assert restored["events_df"].iloc[0]["event_type"] == "shot"


def test_project_unknown_version(tmp_path: Path) -> None:
    path = tmp_path / "future.json"
    path.write_text(json.dumps({"version": 99}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported project version"):
        load_project(path)


def test_project_corrupt_json(tmp_path: Path) -> None:
    path = tmp_path / "broken.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid project JSON"):
        load_project(path)


def test_app_save_and_load_project(tmp_path: Path) -> None:
    from streamlit.testing.v1 import AppTest

    app_file = Path(__file__).resolve().parent.parent / "app.py"
    events = _sample_events_df()
    saved_paths: list[Path] = []

    at = AppTest.from_file(app_file, default_timeout=20)
    at.session_state["events_df"] = events
    at.session_state["raw_events_df"] = events.copy()
    at.session_state["match_info"] = {
        "home_team": "Oulun NMKY",
        "away_team": "Kouvot",
        "venue": "Ouluhalli",
    }
    at.session_state["fg_p1_start_in"] = "00:05:00"
    at.session_state["fg_p1_end_in"] = "00:20:00"
    at.session_state["sync_p1_start_in"] = "00:00:00"
    at.run()
    assert not at.exception

    at.segmented_control(key="lang").set_value("fi").run()
    assert not at.exception
    assert at.button(key="btn_save_project").label == "Tallenna projekti"
    assert at.button(key="btn_load_project").label == "Avaa projekti"
    at.segmented_control(key="lang").set_value("en").run()

    # Save: server-side folder picker navigated to tmp_path.
    at.button(key="btn_save_project").click().run()
    assert not at.exception
    assert at.session_state["_browser_open"] is True
    at.text_input(key="browser_path_input").set_value(str(tmp_path)).run()
    at.button(key="browser_go_btn").click().run()
    at.button(key="browser_select_folder_btn").click().run()
    assert not at.exception
    assert at.session_state["_browser_open"] is False
    candidates = sorted(tmp_path.glob("*_project.json"))
    assert len(candidates) == 1
    saved_paths.append(candidates[0])
    assert at.session_state["project_status_msg"][0] == "success"

    # Load in a fresh session: server-side JSON picker navigated to tmp_path.
    at2 = AppTest.from_file(app_file, default_timeout=20)
    at2.run()
    assert at2.session_state["events_df"].empty
    at2.button(key="btn_load_project").click().run()
    assert not at2.exception
    assert at2.session_state["_browser_open"] is True
    at2.text_input(key="browser_path_input").set_value(str(tmp_path)).run()
    at2.button(key="browser_go_btn").click().run()
    at2.button(key="browser_file_0").click().run()
    assert not at2.exception
    assert at2.session_state["_browser_open"] is False
    assert len(at2.session_state["events_df"]) == 2
    assert at2.session_state["fg_p1_start_in"] == "00:05:00"
    assert at2.session_state["fg_p1_end_in"] == "00:20:00"
    assert at2.session_state["sync_p1_start_in"] == "00:00:00"
    assert at2.session_state["match_info"]["venue"] == "Ouluhalli"
    assert at2.session_state["project_status_msg"][0] == "success"


def test_app_sync_checkpoint_and_override() -> None:
    from streamlit.testing.v1 import AppTest

    app_file = Path(__file__).resolve().parent.parent / "app.py"
    events = _sample_events_df()
    event_key = event_id(events.iloc[0])

    at = AppTest.from_file(app_file, default_timeout=20)
    at.session_state["events_df"] = events
    at.session_state["sync_p1_start_in"] = "00:00:00"
    at.run()
    assert not at.exception
    assert at.button(key="btn_cancel_render").label == "Cancel render"

    at.text_input(key="checkpoint_p1_1_clock").set_value("09:00")
    at.text_input(key="checkpoint_p1_1_video").set_value("00:02:00")
    at.run()
    assert not at.exception
    at.button(key="btn_sync_clocks").click().run()
    assert not at.exception
    assert at.session_state["events_df"].iloc[0]["video_timestamp"] == "00:02:00"

    at.selectbox(key="override_event_select").select(event_key)
    at.number_input(key=f"override_offset_{event_key}").set_value(5.0)
    at.button(key="btn_apply_override").click().run()
    assert not at.exception
    assert at.session_state["events_df"].iloc[0]["video_timestamp"] == "00:02:05"
    assert at.session_state["timestamp_overrides"] == {event_key: 5.0}

    at.button(key="btn_clear_overrides").click().run()
    assert not at.exception
    assert at.session_state["timestamp_overrides"] == {}
    assert at.session_state["events_df"].iloc[0]["video_timestamp"] == "00:02:00"

    at.segmented_control(key="lang").set_value("fi").run()
    assert not at.exception
    assert at.button(key="btn_cancel_render").label == "Peruuta renderointi"


def test_i18n_keys_complete() -> None:
    from src import i18n

    assert set(i18n.TRANSLATIONS["en"]) == set(i18n.TRANSLATIONS["fi"])
    for catalog in (
        i18n.EVENT_TYPE_LABELS,
        i18n.COLUMN_LABELS,
        i18n.STATS_COLUMN_LABELS,
        i18n.SHOT_ZONE_LABELS,
        i18n.SHOT_RESULT_LABELS,
    ):
        assert set(catalog["en"]) == set(catalog["fi"])

    t_call = re.compile(r"\bt\(\s*['\"]([^'\"]+)['\"]")
    project_root = Path(__file__).resolve().parent.parent
    source_files = [project_root / "app.py"]
    source_files.extend(sorted((project_root / "src").glob("*.py")))
    used_keys: set[str] = set()
    for source in source_files:
        if source.name == "i18n.py":
            continue
        used_keys.update(t_call.findall(source.read_text(encoding="utf-8")))

    assert used_keys, "No t() keys found — check the regex/source paths."
    missing_en = sorted(used_keys - set(i18n.TRANSLATIONS["en"]))
    missing_fi = sorted(used_keys - set(i18n.TRANSLATIONS["fi"]))
    assert not missing_en, f"Missing English translations: {missing_en}"
    assert not missing_fi, f"Missing Finnish translations: {missing_fi}"


def test_apply_team_filter_returns_empty_when_no_match() -> None:
    from app import apply_team_filter

    df = pd.DataFrame(
        [
            {
                "period": 1,
                "game_clock": "09:00",
                "video_timestamp": "",
                "team": "Oulun NMKY",
                "player_number": "9",
                "player_name": "Elsa Jussila",
                "event_type": "shot",
                "description": "3p jump shot (made)",
                "verified_status": "pending",
            },
            {
                "period": 1,
                "game_clock": "08:30",
                "video_timestamp": "",
                "team": "Kouvot",
                "player_number": "6",
                "player_name": "Sesilia Suninen",
                "event_type": "turnover",
                "description": "Turnover",
                "verified_status": "pending",
            },
        ],
        columns=EVENT_COLUMNS,
    )

    filtered = apply_team_filter(df, only_nmky=True, team_name="Team that did not play")
    assert filtered.empty
    assert list(filtered.columns) == EVENT_COLUMNS

    matching = apply_team_filter(df, only_nmky=True)
    assert len(matching) == 1
    assert matching.iloc[0]["team"] == "Oulun NMKY"


def test_basket_fi_division_and_pbp_offline() -> None:
    with patched_basket_fi_responses():
        matches = fetch_division_matches(
            DEFAULT_DIVISION_URL, team_filter=DEFAULT_TEAM_NAME, played_only=True
        )
        assert len(matches) >= 1
        first_match = matches[0]
        assert first_match["fixture_id"]

        df, info = fetch_play_by_play(
            fixture_id=first_match["fixture_id"], team_filter=DEFAULT_TEAM_NAME
        )
    assert list(df.columns) == EVENT_COLUMNS
    assert len(df) > 20
    assert info["home_team"] and info["away_team"]
    assert all(df["verified_status"] == "pending")


@pytest.mark.live
@pytest.mark.skipif(
    os.environ.get("RUN_LIVE_TESTS") != "1",
    reason="Set RUN_LIVE_TESTS=1 to run the real Basket.fi / Sportradar smoke test.",
)
def test_basket_fi_live_smoke() -> None:
    matches = fetch_division_matches(
        DEFAULT_DIVISION_URL, team_filter=DEFAULT_TEAM_NAME, played_only=True
    )
    assert matches
    df, info = fetch_play_by_play(
        fixture_id=matches[0]["fixture_id"], team_filter=DEFAULT_TEAM_NAME
    )
    assert list(df.columns) == EVENT_COLUMNS
    assert not df.empty
    assert info["home_team"] and info["away_team"]


def test_ffmpeg_cut_and_concat(tmp_path: Path) -> None:
    ffmpeg_ok, _ = check_ffmpeg()
    if not ffmpeg_ok:
        pytest.skip("FFmpeg not installed")

    ffmpeg_bin = find_ffmpeg_binary("ffmpeg")
    assert ffmpeg_bin is not None

    # Generate a lightweight 30-second synthetic test MP4 with audio and 1s keyframes
    source_mp4 = tmp_path / "synthetic_game.mp4"
    gen_cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc=duration=30:size=320x180:rate=25",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=30",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-g",
        "25",
        "-c:a",
        "aac",
        str(source_mp4),
    ]
    subprocess.run(gen_cmd, check=True)

    meta = probe_video(source_mp4)
    assert meta["duration_sec"] >= 29.0
    assert meta["width"] == 320
    assert meta["height"] == 180

    thumbnail = extract_thumbnail(source_mp4, 8.0, tmp_path / "thumb.jpg", width=160)
    assert thumbnail.is_file()
    assert thumbnail.stat().st_size > 0

    events_df = pd.DataFrame(
        [
            {
                "period": 1,
                "game_clock": "09:50",
                "video_timestamp": "00:00:08",
                "team": "Oulun NMKY",
                "player_number": "9",
                "player_name": "Elsa Jussila",
                "event_type": "shot",
                "description": "3p hyppyheitto (sisään)",
                "verified_status": "pending",
            },
            {
                "period": 1,
                "game_clock": "09:35",
                "video_timestamp": "00:00:22",
                "team": "Oulun NMKY",
                "player_number": "9",
                "player_name": "Elsa Jussila",
                "event_type": "steal",
                "description": "Riisto",
                "verified_status": "pending",
            },
        ]
    )

    clips = build_clip_specs(
        events_df,
        pre_roll=3.0,
        post_roll=2.0,
        video_duration=meta["duration_sec"],
        merge_overlaps=True,
    )
    assert len(clips) == 2

    out_mp4 = tmp_path / "highlight.mp4"
    produced = create_highlight_reel(
        video_path=source_mp4,
        clips=clips,
        output_path=out_mp4,
        reencode=False,
    )
    assert produced.is_file()
    out_meta = probe_video(produced)
    assert out_meta["duration_sec"] >= 8.0

    # Cancellation is checked between clips and inside each FFmpeg subprocess.
    cancelled_path = tmp_path / "cancelled.mp4"
    cancel_event = threading.Event()

    def cancel_during_render(_fraction: float, _message: str) -> None:
        cancel_event.set()

    with pytest.raises(RuntimeError, match="Render cancelled"):
        create_highlight_reel(
            video_path=source_mp4,
            clips=clips,
            output_path=cancelled_path,
            reencode=False,
            progress_callback=cancel_during_render,
            cancel_event=cancel_event,
        )
    assert not cancelled_path.exists()

    already_cancelled = threading.Event()
    already_cancelled.set()
    with pytest.raises(RuntimeError, match="Renderointi peruttu"):
        create_highlight_reel(
            video_path=source_mp4,
            clips=clips,
            output_path=cancelled_path,
            reencode=False,
            language="fi",
            cancel_event=already_cancelled,
        )
    assert not cancelled_path.exists()


def _analytics_events_df() -> pd.DataFrame:
    """Known shots and actions for deterministic analytics assertions."""
    return pd.DataFrame(
        [
            {
                "period": 1,
                "game_clock": "09:02",
                "video_timestamp": "00:06:00",
                "team": "Oulun NMKY",
                "player_number": "9",
                "player_name": "Elsa Jussila",
                "event_type": "shot",
                "description": "3pt jump shot (made)",
                "verified_status": "verified",
            },
            {
                "period": 1,
                "game_clock": "08:48",
                "video_timestamp": "00:06:20",
                "team": "Oulun NMKY",
                "player_number": "9",
                "player_name": "Elsa Jussila",
                "event_type": "shot",
                "description": "2p layup (missed)",
                "verified_status": "pending",
            },
            {
                "period": 1,
                "game_clock": "08:30",
                "video_timestamp": "00:06:40",
                "team": "Oulun NMKY",
                "player_number": "9",
                "player_name": "Elsa Jussila",
                "event_type": "shot",
                "description": "Free throw (made)",
                "verified_status": "pending",
            },
            {
                "period": 1,
                "game_clock": "08:20",
                "video_timestamp": "00:06:52",
                "team": "Oulun NMKY",
                "player_number": "66",
                "player_name": "Enni Maajaakkola",
                "event_type": "assist",
                "description": "Assist",
                "verified_status": "pending",
            },
            {
                "period": 2,
                "game_clock": "07:30",
                "video_timestamp": "00:35:00",
                "team": "Kouvot",
                "player_number": "6",
                "player_name": "Sesilia Suninen",
                "event_type": "shot",
                "description": "3pt jump shot (made)",
                "verified_status": "pending",
            },
        ],
        columns=EVENT_COLUMNS,
    )


def test_enrich_events_derives_shot_columns_without_mutation() -> None:
    df = _analytics_events_df()
    before = df.copy()
    enriched = enrich_events(df)

    assert list(df.columns) == EVENT_COLUMNS
    pd.testing.assert_frame_equal(df, before)
    assert list(enriched["player_label"]) == [
        "#9 Elsa Jussila",
        "#9 Elsa Jussila",
        "#9 Elsa Jussila",
        "#66 Enni Maajaakkola",
        "#6 Sesilia Suninen",
    ]
    assert list(enriched["shot_zone"])[:3] == [
        "three_point",
        "rim",
        "free_throw",
    ]
    assert list(enriched["shot_result"])[:3] == ["Made", "Missed", "Made"]
    assert list(enriched["points"]) == [3, 0, 1, 0, 3]
    assert bool(enriched.iloc[0]["field_goal_attempt"])
    assert bool(enriched.iloc[0]["three_point_made"])
    assert not bool(enriched.iloc[1]["field_goal_made"])
    assert bool(enriched.iloc[2]["free_throw_made"])
    assert not bool(enriched.iloc[2]["field_goal_attempt"])
    assert enriched.iloc[3]["points"] == 0


def test_player_summary_aggregates_and_filters_team() -> None:
    df = _analytics_events_df()
    summary = player_summary(df)

    assert list(summary.columns) == [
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
    ]
    assert list(summary["player"]) == [
        "#9 Elsa Jussila",
        "#6 Sesilia Suninen",
        "#66 Enni Maajaakkola",
    ]
    jussila = summary.iloc[0]
    assert jussila["points"] == 4
    assert jussila["field_goals"] == 1
    assert jussila["field_goal_attempts"] == 2
    assert jussila["fg_pct"] == "50.0%"
    assert jussila["threes_made"] == 1
    assert jussila["free_throws_made"] == 1

    filtered = player_summary(df, team="Oulun NMKY")
    assert set(filtered["player"]) == {"#9 Elsa Jussila", "#66 Enni Maajaakkola"}
    assert int(filtered["points"].sum()) == 4
    assert player_summary(df, team="Team that did not play").empty
    assert player_summary(pd.DataFrame(columns=EVENT_COLUMNS)).empty


def test_shot_chart_data_excludes_free_throws_and_is_deterministic() -> None:
    df = _analytics_events_df()
    chart = shot_chart_data(df)
    assert list(chart.columns) == [
        "x",
        "y",
        "zone",
        "result",
        "player",
        "period",
        "game_clock",
        "description",
    ]
    assert len(chart) == 3
    assert set(chart["zone"]) == {"three_point", "rim"}
    assert list(chart["result"]) == ["Made", "Missed", "Made"]
    pd.testing.assert_frame_equal(chart, shot_chart_data(df))

    opp = shot_chart_data(df, team="Kouvot")
    assert len(opp) == 1
    assert opp.iloc[0]["player"] == "#6 Sesilia Suninen"
    assert shot_chart_data(df, team="Team that did not play").empty
    assert shot_chart_data(pd.DataFrame(columns=EVENT_COLUMNS)).empty


def test_app_statistics_expander_localized() -> None:
    from streamlit.testing.v1 import AppTest

    app_file = Path(__file__).resolve().parent.parent / "app.py"
    events = _analytics_events_df()
    at = AppTest.from_file(app_file, default_timeout=20)
    at.session_state["events_df"] = events
    at.session_state["stats_expander"] = True
    at.run()
    assert not at.exception
    assert at.expander(key="stats_expander")
    assert any("Player summary" in item.value for item in at.subheader)
    assert any("Shot chart" in item.value for item in at.subheader)

    at.segmented_control(key="lang").set_value("fi").run()
    assert not at.exception
    assert any("Pelaajatilastot" in item.value for item in at.subheader)
    assert any("Heittokartta" in item.value for item in at.subheader)


def test_parse_gemini_clock_response_variants() -> None:
    # Valid direct JSON dict
    parsed = parse_gemini_clock_response(
        {
            "period": 1,
            "game_clock": "09:42",
            "confidence": 0.91,
            "clock_running": True,
        }
    )
    assert parsed == {
        "period": 1,
        "game_clock": "09:42",
        "confidence": 0.91,
        "clock_running": True,
    }

    # Gemini API envelope with markdown code fences and Finnish dot notation
    fenced_envelope = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": (
                                "```json\n"
                                '{"period": 2, "game_clock": "00:45", '
                                '"confidence": 1.8, "clock_running": false}\n'
                                "```"
                            )
                        }
                    ]
                }
            }
        ]
    }
    fenced = parse_gemini_clock_response(fenced_envelope)
    assert fenced == {
        "period": 2,
        "game_clock": "00:45",
        "confidence": 1.0,  # clamped to <= 1.0
        "clock_running": False,
    }

    # Missing / null clock + negative confidence clamping
    null_clock = parse_gemini_clock_response(
        {"period": 3, "game_clock": None, "confidence": -0.5, "clock_running": None}
    )
    assert null_clock["game_clock"] is None
    assert null_clock["confidence"] == 0.0

    # Invalid out-of-range clock "12:30" and invalid seconds "09:75"
    out_of_range = parse_gemini_clock_response(
        {"period": 1, "game_clock": "12:30", "confidence": 0.9}
    )
    assert out_of_range["game_clock"] is None

    bad_seconds = parse_gemini_clock_response(
        {"period": 1, "game_clock": "09:75", "confidence": 0.9}
    )
    assert bad_seconds["game_clock"] is None

    # Overtime (> 05:00 rejected, <= 05:00 accepted)
    assert (
        parse_gemini_clock_response(
            {"period": 5, "game_clock": "06:00", "confidence": 0.9}
        )["game_clock"]
        is None
    )
    assert (
        parse_gemini_clock_response(
            {"period": 5, "game_clock": "04:55", "confidence": 0.9}
        )["game_clock"]
        == "04:55"
    )

    # Malformed candidate JSON raises VisionResponseError
    with pytest.raises(VisionResponseError):
        parse_gemini_clock_response(
            {"candidates": [{"content": {"parts": [{"text": "{bad-json"}]}}]}
        )


def test_query_gemini_scoreboard_mocked_and_errors(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    import base64
    import requests as req_lib

    frame_file = tmp_path / "scoreboard.jpg"
    jpeg_bytes = b"\xff\xd8\xff\xe0test-jpeg-data"
    frame_file.write_bytes(jpeg_bytes)

    secret_key = "super-secret-vision-key-do-not-log"
    monkeypatch.setenv("GEMINI_API_KEY", "env-fallback-key")
    assert resolve_api_key(secret_key) == secret_key
    assert resolve_api_key("") == "env-fallback-key"

    class FakeResponse:
        def __init__(self, status_code: int, body: Any) -> None:
            self.status_code = status_code
            self._body = body

        def json(self) -> Any:
            return self._body

    class FakeSession:
        def __init__(self, outcome: Any) -> None:
            self.outcome = outcome
            self.calls: list[dict[str, Any]] = []

        def post(self, url: str, **kwargs: Any) -> Any:
            self.calls.append({"url": url, **kwargs})
            if isinstance(self.outcome, Exception):
                raise self.outcome
            return self.outcome

    ok_body = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": json.dumps(
                                {
                                    "period": 1,
                                    "game_clock": "08:15",
                                    "confidence": 0.96,
                                    "clock_running": True,
                                }
                            )
                        }
                    ]
                }
            }
        ]
    }
    session = FakeSession(FakeResponse(200, ok_body))
    with caplog.at_level("DEBUG"):
        parsed = query_gemini_scoreboard(
            frame_file, secret_key, model=DEFAULT_GEMINI_MODEL, session=session
        )

    assert len(session.calls) == 1
    call = session.calls[0]
    assert DEFAULT_GEMINI_MODEL in call["url"]
    assert secret_key not in call["url"]
    assert call["headers"]["x-goog-api-key"] == secret_key
    assert call["json"]["generationConfig"]["responseMimeType"] == "application/json"
    inline = call["json"]["contents"][0]["parts"][1]["inline_data"]
    assert base64.b64decode(inline["data"]) == jpeg_bytes
    assert parsed["game_clock"] == "08:15"
    assert parsed["period"] == 1
    assert secret_key not in json.dumps(parsed)
    assert secret_key not in caplog.text

    # HTTP 429 rate limit
    rate_session = FakeSession(FakeResponse(429, {"error": "rate limit"}))
    with pytest.raises(VisionRateLimitError) as rate_exc:
        query_gemini_scoreboard(frame_file, secret_key, session=rate_session)
    assert secret_key not in str(rate_exc.value)

    # Timeout handling
    timeout_session = FakeSession(req_lib.Timeout("timed out"))
    with pytest.raises(VisionTimeoutError) as to_exc:
        query_gemini_scoreboard(frame_file, secret_key, session=timeout_session)
    assert secret_key not in str(to_exc.value)


def test_propose_sync_checkpoints_monotonic_and_capped() -> None:
    observations = [
        # Period 1 with noise, low-confidence, duplicate clock, and an OCR outlier
        ClockObservation(60.0, "00:01:00", 1, "09:50", 0.95),
        ClockObservation(120.0, "00:02:00", 1, "08:50", 0.94),
        ClockObservation(180.0, "00:03:00", 1, "01:10", 0.85),  # OCR outlier
        ClockObservation(240.0, "00:04:00", 1, "07:20", 0.92),
        ClockObservation(300.0, "00:05:00", 1, "07:20", 0.90),  # duplicate stopped clock
        ClockObservation(360.0, "00:06:00", 1, "06:00", 0.40),  # low confidence
        ClockObservation(420.0, "00:07:00", 1, "05:30", 0.91),
        ClockObservation(540.0, "00:09:00", 1, "04:05", 0.93),
        ClockObservation(720.0, "00:12:00", 1, "02:15", 0.88),
        ClockObservation(840.0, "00:14:00", 1, "01:05", 0.90),
        # Period 2 with a missing period label (falls back monotonically) & bump outlier
        ClockObservation(1320.0, "00:22:00", 2, "08:40", 0.90),
        ClockObservation(1560.0, "00:26:00", None, "06:10", 0.89),
        ClockObservation(1700.0, "00:28:20", 2, "07:00", 0.80),  # non-monotonic bump
        ClockObservation(1920.0, "00:32:00", 2, "02:30", 0.92),
        ClockObservation(2100.0, "00:35:00", 2, "00:45", 0.94),
    ]

    proposals = propose_sync_checkpoints(
        observations, period_count=4, min_confidence=0.6, max_checkpoints_per_period=3
    )
    assert [p.period for p in proposals] == [1, 2]

    starts: dict[int, str] = {}
    ends: dict[int, str] = {}
    checkpoints_by_period: dict[int, list[tuple[str, str]]] = {}

    for proposal in proposals:
        assert 1 <= len(proposal.checkpoints) <= 3
        clocks = [parse_game_clock(c) for c, _ in proposal.checkpoints]
        videos = [v for _, v in proposal.checkpoints]
        assert all(c_hi > c_lo for c_hi, c_lo in zip(clocks, clocks[1:]))
        assert all(v_lo < v_hi for v_lo, v_hi in zip(videos, videos[1:]))
        starts[proposal.period] = proposal.start_video
        ends[proposal.period] = proposal.end_video
        checkpoints_by_period[proposal.period] = proposal.checkpoints

    configs = build_sync_configs(
        period_starts=starts,
        period_ends=ends,
        checkpoints_by_period=checkpoints_by_period,
    )
    assert len(configs[1].checkpoints) <= 3
    assert len(configs[2].checkpoints) <= 3


def test_scan_video_for_clocks_cancellation_and_cleanup(tmp_path: Path) -> None:
    fake_video = tmp_path / "match.mp4"
    fake_video.write_bytes(b"fake")

    created_dirs: list[Path] = []
    real_mkdtemp = __import__("tempfile").mkdtemp

    def tracking_mkdtemp(*args: Any, **kwargs: Any) -> str:
        path = Path(real_mkdtemp(*args, **kwargs))
        created_dirs.append(path)
        return str(path)

    cancel_event = threading.Event()
    query_calls = 0

    def fake_extract(
        video_path: str | Path,
        at_sec: float,
        out_path: str | Path,
        width: int = 320,
        crop_filter: str | None = None,
        cancel_event: Any = None,
    ) -> Path:
        dest = Path(out_path)
        dest.write_bytes(b"\xff\xd8\xff\xe0frame")
        return dest

    def fake_query(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal query_calls
        query_calls += 1
        cancel_event.set()
        return {
            "period": 1,
            "game_clock": "09:30",
            "confidence": 0.9,
            "clock_running": True,
            "raw_text": '{"period": 1, "game_clock": "09:30", "confidence": 0.9}',
        }

    # 1. Pre-set event stops immediately without probing or calling Gemini
    preset = threading.Event()
    preset.set()
    with (
        patch("src.vision_sync.probe_video", side_effect=AssertionError("Should not probe")),
        patch("src.vision_sync.extract_thumbnail", side_effect=AssertionError("Should not extract")),
        patch("src.vision_sync.query_gemini_scoreboard", side_effect=AssertionError("Should not query")),
    ):
        assert (
            scan_video_for_clocks(
                fake_video, api_key="test-key", cancel_event=preset
            )
            == []
        )

    # 2. Mid-scan cancellation stops after first reading and removes temp dir
    with (
        patch("src.vision_sync.tempfile.mkdtemp", side_effect=tracking_mkdtemp),
        patch("src.vision_sync.probe_video", return_value={"duration_sec": 120.0}),
        patch("src.vision_sync.extract_thumbnail", side_effect=fake_extract),
        patch("src.vision_sync.query_gemini_scoreboard", side_effect=fake_query),
    ):
        observations = scan_video_for_clocks(
            fake_video,
            sample_interval_sec=30.0,
            crop=ScoreboardCrop(0.1, 0.0, 0.8, 0.2),
            api_key="test-key",
            cancel_event=cancel_event,
        )

    assert query_calls == 1
    assert len(observations) == 1
    assert observations[0].game_clock == "09:30"
    assert len(created_dirs) == 1
    assert not created_dirs[0].exists()


def test_extract_thumbnail_crop_filter_backward_compat(tmp_path: Path) -> None:
    fake_video = tmp_path / "game.mp4"
    fake_video.write_bytes(b"video")
    recorded_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> Any:
        recorded_cmds.append(cmd)
        Path(cmd[-1]).write_bytes(b"\xff\xd8\xff\xe0thumb")

        class Proc:
            returncode = 0
            stderr = ""

        return Proc()

    with (
        patch("src.video_processor.find_ffmpeg_binary", return_value="ffmpeg"),
        patch("src.video_processor.subprocess.run", side_effect=fake_run),
    ):
        out1 = extract_thumbnail(fake_video, 10.0, tmp_path / "default.jpg")
        crop_str = build_crop_filter(ScoreboardCrop(0.25, 0.0, 0.5, 0.2))
        out2 = extract_thumbnail(
            fake_video, 10.0, tmp_path / "cropped.jpg", crop_filter=crop_str
        )

    assert out1.is_file() and out2.is_file()
    vf_default = recorded_cmds[0][recorded_cmds[0].index("-vf") + 1]
    vf_cropped = recorded_cmds[1][recorded_cmds[1].index("-vf") + 1]
    assert vf_default == "scale=320:-2,format=yuvj420p"
    assert vf_cropped.startswith("crop=")
    assert vf_cropped.endswith(",scale=320:-2,format=yuvj420p")
    # FFmpeg 9+ requires `-strict unofficial` for full-range MJPEG output.
    for cmd in recorded_cmds:
        idx = cmd.index("-strict")
        assert cmd[idx + 1] == "unofficial"


def test_extract_thumbnail_error_summary_is_single_line(tmp_path: Path) -> None:
    from src.video_processor import _summarize_ffmpeg_error

    fake_video = tmp_path / "game.mp4"
    fake_video.write_bytes(b"video")

    class Proc:
        returncode = -22
        stderr = (
            "[mjpeg @ 000001] Non full-range YUV is non-standard, use -strict unofficial\n"
            "[vost#0:0 @ 000002] Error while opening encoder\n"
            "Conversion failed!\n"
        )

    with (
        patch("src.video_processor.find_ffmpeg_binary", return_value="ffmpeg"),
        patch("src.video_processor.subprocess.run", return_value=Proc()),
    ):
        with pytest.raises(RuntimeError) as exc_info:
            extract_thumbnail(fake_video, 5308.0, tmp_path / "thumb.jpg")

    message = str(exc_info.value)
    assert message == "FFmpeg thumbnail extraction failed: Conversion failed!"
    assert "\n" not in message
    long_summary = _summarize_ffmpeg_error("x" * 500, max_chars=40)
    assert len(long_summary) <= 40 and long_summary.endswith("…")


def test_vision_state_roundtrip() -> None:
    obs = ClockObservation(
        video_sec=125.0,
        video_timestamp="00:02:05",
        period=1,
        game_clock="08:15",
        confidence=0.92,
        clock_running=True,
        raw_text='{"game_clock":"08:15"}',
    )
    obs_dict = observation_to_dict(obs)
    assert isinstance(obs_dict, dict)
    assert observation_from_dict(obs_dict) == obs

    prop = ProposedPeriodSync(
        period=1,
        start_video="00:00:10",
        end_video="00:15:30",
        checkpoints=[("08:15", "00:02:05"), ("04:10", "00:08:20")],
        observation_count=5,
        warnings=["Sample warning"],
    )
    prop_dict = proposal_to_dict(prop)
    assert isinstance(prop_dict, dict)
    assert proposal_from_dict(prop_dict) == prop


def test_app_auto_sync_no_key_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    from streamlit.testing.v1 import AppTest

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    app_file = Path(__file__).resolve().parent.parent / "app.py"
    events = _sample_events_df()
    # Clear pre-filled timestamp on event 0 to verify manual sync populates it.
    events.loc[0, "video_timestamp"] = ""

    at = AppTest.from_file(app_file, default_timeout=20)
    at.session_state["events_df"] = events
    at.session_state["sync_p1_start_in"] = "00:00:00"
    at.run()
    assert not at.exception

    assert any(
        "Add a Gemini API key in Settings (gear icon at the top of the sidebar)"
        in msg.value
        for msg in at.info
    )
    assert at.button(key="auto_sync_scan_btn").disabled is True

    # Manual checkpoints + btn_sync_clocks continue to work with zero errors.
    at.text_input(key="checkpoint_p1_1_clock").set_value("09:00")
    at.text_input(key="checkpoint_p1_1_video").set_value("00:02:00")
    at.button(key="btn_sync_clocks").click().run()
    assert not at.exception
    assert at.session_state["events_df"].iloc[0]["video_timestamp"] == "00:02:00"


def test_app_auto_sync_review_apply_mocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from streamlit.testing.v1 import AppTest

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    app_file = Path(__file__).resolve().parent.parent / "app.py"
    fake_video = tmp_path / "match.mp4"
    fake_video.write_bytes(b"fake")

    events = _sample_events_df()
    events.loc[:, "video_timestamp"] = ""

    fixture_observations = [
        ClockObservation(60.0, "00:01:00", 1, "09:30", 0.95, True),
        ClockObservation(120.0, "00:02:00", 1, "09:00", 0.96, True),
        ClockObservation(300.0, "00:05:00", 1, "06:00", 0.94, True),
        ClockObservation(480.0, "00:08:00", 1, "02:30", 0.93, True),
        ClockObservation(1260.0, "00:21:00", 2, "09:00", 0.94, True),
        ClockObservation(1560.0, "00:26:00", 2, "05:00", 0.95, True),
        ClockObservation(1860.0, "00:31:00", 2, "01:30", 0.92, True),
    ]

    with patch(
        "src.vision_sync.scan_video_for_clocks", return_value=fixture_observations
    ):
        at = AppTest.from_file(app_file, default_timeout=20)
        at.session_state["events_df"] = events
        at.session_state["video_path_in"] = str(fake_video)
        at.session_state["auto_sync_api_key"] = "fake-test-key"
        at.run()
        assert not at.exception
        assert at.button(key="auto_sync_scan_btn").disabled is False

        # 1. Scan scoreboard -> review table renders, events_df remains untouched
        at.button(key="auto_sync_scan_btn").click().run()
        assert not at.exception
        assert len(at.session_state["auto_sync_proposals"]) == 2
        review_editor = at.get("data_editor")
        assert any(ed.key == "auto_sync_review_editor" for ed in review_editor)
        assert all(
            ts == "" for ts in at.session_state["events_df"]["video_timestamp"]
        )

        # 2. Apply proposals -> populates sync anchors & checkpoints, still leaves events_df untouched
        at.button(key="auto_sync_apply_btn").click().run()
        assert not at.exception
        assert at.session_state["sync_p1_start_in"] != ""
        assert at.session_state["checkpoint_p1_1_clock"] != ""
        assert at.session_state["checkpoint_p1_1_video"] != ""
        assert all(
            ts == "" for ts in at.session_state["events_df"]["video_timestamp"]
        )

        # 3. Click Synchronize timestamps -> events_df updates with synced timestamps
        at.button(key="btn_sync_clocks").click().run()
        assert not at.exception
        synced = at.session_state["events_df"]
        assert synced.iloc[0]["video_timestamp"] != ""
        assert synced.iloc[1]["video_timestamp"] != ""


def test_auto_sync_finnish_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    from streamlit.testing.v1 import AppTest

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    app_file = Path(__file__).resolve().parent.parent / "app.py"
    events = _sample_events_df()

    at = AppTest.from_file(app_file, default_timeout=20)
    at.session_state["events_df"] = events
    at.run()
    assert not at.exception

    at.segmented_control(key="lang").set_value("fi").run()
    assert not at.exception
    assert at.button(key="auto_sync_scan_btn").label == "Skannaa pelikellot"
    assert at.button(key="auto_sync_cancel_btn").label == "Peruuta skannaus"
    assert any(
        "Lisää Gemini API -avain Asetuksiin (rataskuvake sivupalkin yläreunassa)"
        in msg.value
        for msg in at.info
    )


def test_project_auto_sync_settings_roundtrip(tmp_path: Path) -> None:
    secret_key = "secret-gemini-key-must-never-persist"
    state: dict[str, Any] = {
        "events_df": _sample_events_df(),
        "raw_events_df": _sample_events_df(),
        "auto_sync_api_key": secret_key,
        "auto_sync_crop_x": 0.15,
        "auto_sync_crop_y": 0.05,
        "auto_sync_crop_w": 0.70,
        "auto_sync_crop_h": 0.20,
        "auto_sync_interval": 45,
        "auto_sync_period_count": 5,
    }
    saved = save_project(collect_state(state), tmp_path / "project_auto.json")
    raw_json = saved.read_text(encoding="utf-8")
    assert secret_key not in raw_json

    loaded = load_project(saved)
    assert loaded.auto_sync_settings == {
        "crop_x": 0.15,
        "crop_y": 0.05,
        "crop_w": 0.70,
        "crop_h": 0.20,
        "sample_interval_sec": 45,
        "period_count": 5,
    }

    restored: dict[str, Any] = {}
    apply_state(restored, loaded)
    assert restored["auto_sync_crop_x"] == 0.15
    assert restored["auto_sync_crop_y"] == 0.05
    assert restored["auto_sync_crop_w"] == 0.70
    assert restored["auto_sync_crop_h"] == 0.20
    assert restored["auto_sync_interval"] == 45
    assert restored["auto_sync_period_count"] == 5
    assert "auto_sync_api_key" not in restored

    # Old v1 manifests missing `auto_sync_settings` load with defaults.
    legacy_path = tmp_path / "legacy_v1.json"
    legacy_path.write_text(json.dumps({"version": 1, "events": []}), encoding="utf-8")
    legacy_loaded = load_project(legacy_path)
    assert legacy_loaded.auto_sync_settings == {
        "crop_x": 0.0,
        "crop_y": 0.0,
        "crop_w": 1.0,
        "crop_h": 0.25,
        "sample_interval_sec": 30,
        "period_count": 4,
    }
