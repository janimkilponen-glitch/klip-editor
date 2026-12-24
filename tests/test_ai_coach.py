"""Tests for AI Coach video analysis, prompt generation, parsing, and dataframes."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.ai_coach import (
    AVAILABLE_COACH_MODELS,
    DEFAULT_GEMINI_COACH_MODEL,
    AICoachCancelledError,
    AICoachConfigError,
    AICoachError,
    AICoachInferenceError,
    AICoachUploadError,
    CoachPreset,
    build_coaching_prompt,
    coaching_events_to_df,
    delete_gemini_file,
    downsample_video_for_ai,
    estimate_analysis_cost,
    get_or_create_optimized_video,
    parse_ai_coach_response,
    query_ai_coach,
    upload_video_to_gemini,
)
from src.scraper import EVENT_COLUMNS


def test_build_coaching_prompt_pnr() -> None:
    prompt_en = build_coaching_prompt(
        CoachPreset.TACTICAL_PNR, team_name="Oulun NMKY", language="en"
    )
    assert "ball screen / pick-and-roll" in prompt_en
    assert "Oulun NMKY" in prompt_en
    assert "drop" in prompt_en
    assert "English" in prompt_en

    prompt_fi = build_coaching_prompt(
        CoachPreset.TACTICAL_PNR, team_name="Oulun NMKY", language="fi"
    )
    assert "Finnish" in prompt_fi


def test_build_coaching_prompt_players() -> None:
    prompt = build_coaching_prompt(
        CoachPreset.PLAYER_SPOTLIGHT,
        team_name="Oulun NMKY",
        target_players=["3", "8"],
        language="en",
    )
    assert "#3" in prompt
    assert "#8" in prompt
    assert "steals" in prompt.lower()
    assert "offensive" in prompt.lower()


def test_build_coaching_prompt_highlights() -> None:
    prompt = build_coaching_prompt(CoachPreset.HIGHLIGHTS, team_name="Oulun NMKY")
    assert "three-point" in prompt.lower()
    assert "dunks" in prompt.lower()


def test_build_coaching_prompt_custom() -> None:
    prompt = build_coaching_prompt(
        CoachPreset.CUSTOM,
        team_name="Oulun NMKY",
        custom_query="Find all 2-3 zone defenses",
    )
    assert "Find all 2-3 zone defenses" in prompt


def test_parse_ai_coach_response_candidates() -> None:
    raw_json = [
        {
            "video_timestamp": "00:14:22",
            "video_end_timestamp": "00:14:35",
            "period": 1,
            "team": "Oulun NMKY",
            "player_number": "3",
            "category": "defense",
            "event_type": "steal",
            "sub_type": "passing_lane",
            "outcome": "Fast break points",
            "description": "Steal by #3 in passing lane leading to layup.",
        },
        {
            "video_timestamp": "1:25",
            "period": 2,
            "team": "Opponent",
            "player_number": "15",
            "category": "tactical",
            "event_type": "pnr_defense",
            "sub_type": "drop",
            "outcome": "Defensive Stop",
            "description": "Drop coverage forces contested pull-up miss.",
        },
    ]

    envelope = {
        "candidates": [
            {
                "content": {
                    "parts": [{"text": f"```json\n{json.dumps(raw_json)}\n```"}]
                }
            }
        ]
    }

    parsed = parse_ai_coach_response(envelope)
    assert len(parsed) == 2
    # Verify timestamp normalization ("1:25" -> "00:01:25")
    assert parsed[0]["video_timestamp"] == "00:01:25"
    assert parsed[1]["video_timestamp"] == "00:14:22"
    assert parsed[1]["player_number"] == "3"
    assert parsed[1]["event_type"] == "steal"
    assert parsed[0]["sub_type"] == "drop"


def test_parse_ai_coach_response_invalid() -> None:
    envelope = {
        "candidates": [
            {
                "content": {
                    "parts": [{"text": "not a json string"}]
                }
            }
        ]
    }
    with pytest.raises(AICoachInferenceError):
        parse_ai_coach_response(envelope)


def test_coaching_events_to_df() -> None:
    events = [
        {
            "video_timestamp": "00:10:00",
            "video_end_timestamp": "00:10:15",
            "period": 1,
            "team": "Oulun NMKY",
            "player_number": "8",
            "player_name": "Test Player",
            "category": "rebound",
            "event_type": "offensive_rebound",
            "sub_type": "putback",
            "outcome": "Score",
            "description": "Offensive rebound and putback finish.",
            "verified_status": "ai_coach",
        }
    ]
    df = coaching_events_to_df(events)
    for col in EVENT_COLUMNS:
        assert col in df.columns
    assert "video_end_timestamp" in df.columns
    assert "category" in df.columns
    assert "sub_type" in df.columns
    assert "outcome" in df.columns
    assert len(df) == 1
    assert df.iloc[0]["player_number"] == "8"


def test_upload_video_to_gemini_flow(tmp_path: Path) -> None:
    dummy_video = tmp_path / "dummy.mp4"
    dummy_video.write_bytes(b"dummy video content")

    fake_session = MagicMock()

    # Step 1 response (resumable start)
    resp1 = MagicMock()
    resp1.status_code = 200
    resp1.headers = {"x-goog-upload-url": "https://upload.example.com/session123"}

    # Step 2 response (upload complete)
    resp2 = MagicMock()
    resp2.status_code = 200
    resp2.json.return_value = {
        "file": {
            "name": "files/sample_video_123",
            "uri": "https://generativelanguage.googleapis.com/v1beta/files/sample_video_123",
            "state": "ACTIVE",
        }
    }

    # Step 3 response (polling status)
    resp3 = MagicMock()
    resp3.status_code = 200
    resp3.json.return_value = {
        "name": "files/sample_video_123",
        "uri": "https://generativelanguage.googleapis.com/v1beta/files/sample_video_123",
        "state": "ACTIVE",
    }

    fake_session.post.side_effect = [resp1, resp2]
    fake_session.get.return_value = resp3

    result = upload_video_to_gemini(
        video_path=dummy_video,
        api_key="fake-test-key",
        session=fake_session,
    )

    assert result["name"] == "files/sample_video_123"
    assert result["uri"] == "https://generativelanguage.googleapis.com/v1beta/files/sample_video_123"


def test_delete_gemini_file() -> None:
    fake_session = MagicMock()
    resp = MagicMock()
    resp.status_code = 200
    fake_session.delete.return_value = resp

    ok = delete_gemini_file("files/test1234", "fake-key", session=fake_session)
    assert ok is True


def test_query_ai_coach(tmp_path: Path) -> None:
    fake_session = MagicMock()
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": json.dumps(
                                [
                                    {
                                        "video_timestamp": "00:05:10",
                                        "category": "tactical",
                                        "event_type": "pnr_defense",
                                        "description": "Drop coverage contest.",
                                    }
                                ]
                            )
                        }
                    ]
                }
            }
        ]
    }
    fake_session.post.return_value = resp

    events = query_ai_coach(
        file_uri="https://files.example.com/test",
        api_key="fake-key",
        prompt="Analyze P&R",
        model=DEFAULT_GEMINI_COACH_MODEL,
        session=fake_session,
    )
    assert len(events) == 1
    assert events[0]["event_type"] == "pnr_defense"
    assert events[0]["video_timestamp"] == "00:05:10"


def test_coaching_events_flow_to_video_processor() -> None:
    from src.video_processor import build_clip_specs, generate_youtube_chapters

    events = [
        {
            "video_timestamp": "00:05:10",
            "video_end_timestamp": "00:05:22",
            "period": 1,
            "team": "Oulun NMKY",
            "player_number": "3",
            "player_name": "Guard 3",
            "category": "defense",
            "event_type": "steal",
            "sub_type": "passing_lane",
            "outcome": "Fast break",
            "description": "Steal by #3 in passing lane.",
            "verified_status": "ai_coach",
        },
        {
            "video_timestamp": "00:12:40",
            "video_end_timestamp": "00:12:55",
            "period": 2,
            "team": "Oulun NMKY",
            "player_number": "8",
            "player_name": "Forward 8",
            "category": "rebound",
            "event_type": "offensive_rebound",
            "sub_type": "putback",
            "outcome": "Score",
            "description": "Offensive rebound and putback.",
            "verified_status": "ai_coach",
        },
    ]

    df = coaching_events_to_df(events)

    # Chapters generation
    chapters = generate_youtube_chapters(df, pre_roll_offset=5.0)
    assert "00:00" in chapters
    assert "#3 Guard 3: Steal by #3 in passing lane." in chapters

    # Clip specs building
    clips = build_clip_specs(df, pre_roll=5.0, post_roll=4.0)
    assert len(clips) == 2
    assert clips[0].event_sec == 310.0
    assert clips[1].event_sec == 760.0


def test_game_flow_parsing_and_condensed_clips() -> None:
    from src.ai_coach import (
        GameFlowAnalysis,
        PeriodBoundary,
        StoppageInterval,
        build_condensed_game_clips,
        build_game_flow_prompt,
        parse_game_flow_response,
    )

    prompt = build_game_flow_prompt("Oulun NMKY", language="en")
    assert "tipoff_timestamp" in prompt
    assert "stoppages" in prompt

    raw_response = {
        "tipoff_timestamp": "00:05:00",
        "periods": [
            {"period": 1, "start_timestamp": "00:05:00", "end_timestamp": "00:20:00"},
            {"period": 2, "start_timestamp": "00:25:00", "end_timestamp": "00:40:00"},
        ],
        "stoppages": [
            {
                "stoppage_type": "timeout",
                "period": 1,
                "start_timestamp": "00:10:00",
                "end_timestamp": "00:11:30",
                "description": "60s timeout",
            },
            {
                "stoppage_type": "halftime",
                "period": None,
                "start_timestamp": "00:40:00",
                "end_timestamp": "00:55:00",
                "description": "Halftime break",
            },
        ],
    }

    flow = parse_game_flow_response(raw_response)
    assert flow.tipoff_timestamp == "00:05:00"
    assert len(flow.periods) == 2
    assert len(flow.stoppages) == 2

    # Build clips with pre_tipoff_sec=15.0 and cut_timeouts=True
    clips = build_condensed_game_clips(
        flow,
        pre_tipoff_sec=15.0,
        cut_timeouts=True,
        stoppage_pad_before=2.0,
        stoppage_pad_after=2.0,
    )

    # Period 1 should be split into 2 clips (before and after the timeout)
    # Period 2 should be 1 clip
    # Total clips = 3
    assert len(clips) == 3

    # Clip 1 starts 15s before tip-off: 00:05:00 (300s) - 15s = 285s (00:04:45)
    assert clips[0].start_sec == 285.0
    # Timeout is at 00:10:00 (600s), with 2s pad before -> 602s
    assert clips[0].end_sec == 602.0

    # Clip 2 resumes after timeout: 00:11:30 (690s) - 2s pad after -> 688s
    assert clips[1].start_sec == 688.0
    # Period 1 ends at 00:20:00 (1200s) + 2s pad -> 1202s
    assert clips[1].end_sec == 1202.0

    # Between Clip 2 (ends 1202s) and Clip 3 (Period 2 starts at 00:25:00 - 2s = 1498s),
    # the 5-minute quarter break is completely removed!
    assert clips[2].start_sec == 1498.0


def test_downsample_video_for_ai_file_not_found(tmp_path: Path) -> None:
    non_existent = tmp_path / "missing.mp4"
    out_file = tmp_path / "out.mp4"
    with pytest.raises(AICoachConfigError, match="Input video file not found"):
        downsample_video_for_ai(non_existent, out_file)


def test_downsample_video_for_ai_progress_and_success(tmp_path: Path) -> None:
    in_video = tmp_path / "input.mp4"
    in_video.write_bytes(b"dummy video content")
    out_video = tmp_path / "out.mp4"

    progress_vals: list[float] = []

    mock_stdout_lines = [
        "out_time_us=50000000\n",
        "out_time=00:00:50.000000\n",
        "progress=continue\n",
        "out_time_us=100000000\n",
        "progress=end\n",
    ]

    mock_proc = MagicMock()
    mock_proc.stdout = iter(mock_stdout_lines)
    mock_proc.returncode = 0
    mock_proc.poll.return_value = 0
    mock_proc.wait.return_value = 0

    def fake_wait():
        out_video.write_bytes(b"downsampled video")
        return 0

    mock_proc.wait.side_effect = fake_wait

    with (
        patch("src.ai_coach.find_ffmpeg_binary", return_value="ffmpeg"),
        patch("src.ai_coach.probe_video", return_value={"duration_sec": 100.0}),
        patch("src.ai_coach.subprocess.Popen", return_value=mock_proc) as mock_popen,
    ):
        result = downsample_video_for_ai(
            input_path=in_video,
            output_path=out_video,
            progress_callback=progress_vals.append,
        )

        assert result == out_video.resolve()
        assert out_video.is_file()
        assert len(progress_vals) > 0
        assert 1.0 in progress_vals
        mock_popen.assert_called_once()


def test_available_coach_models_structure() -> None:
    assert len(AVAILABLE_COACH_MODELS) >= 4
    model_ids = [m["id"] for m in AVAILABLE_COACH_MODELS]
    assert "gemini-3.8-flash" in model_ids
    assert "gemini-pro-latest" in model_ids
    assert DEFAULT_GEMINI_COACH_MODEL == "gemini-3.8-flash"
    for m in AVAILABLE_COACH_MODELS:
        assert m["cost_per_1m"] > 0
        assert "description_en" in m
        assert "description_fi" in m
        assert "badge_fi" in m and m["badge_fi"]


def test_get_model_badge_localized() -> None:
    from src.ai_coach import get_model_badge

    model = AVAILABLE_COACH_MODELS[0]
    assert get_model_badge(model, "en") == model["badge"]
    assert get_model_badge(model, "fi") == model["badge_fi"]
    assert get_model_badge({"badge": "Only EN"}, "fi") == "Only EN"


def test_estimate_analysis_cost() -> None:
    # 6000 seconds (~100 minutes)
    flash_cost = estimate_analysis_cost(6000.0, "gemini-3.8-flash")
    assert flash_cost["est_tokens"] > 1_500_000
    assert flash_cost["est_cost_usd"] < 2.0
    assert flash_cost["free_tier_eligible"] is True

    pro_cost = estimate_analysis_cost(6000.0, "gemini-pro-latest")
    assert pro_cost["est_tokens"] == flash_cost["est_tokens"]
    assert pro_cost["est_cost_usd"] >= 3.0
    assert pro_cost["free_tier_eligible"] is False


def test_get_or_create_optimized_video_reuse(tmp_path: Path, monkeypatch) -> None:
    cache_dir = tmp_path / "opt_cache"
    cache_dir.mkdir()
    monkeypatch.setattr("src.ai_coach._optimized_video_cache_dir", lambda: cache_dir)
    source_vid = tmp_path / "raw_game.mp4"
    source_vid.write_bytes(b"dummy source video")

    fake_meta = {"duration_sec": 120.0, "width": 1280, "height": 720}

    with (
        patch("src.ai_coach.downsample_video_for_ai") as mock_downsample,
        patch("src.ai_coach.probe_video", return_value=fake_meta) as mock_probe,
    ):
        def fake_downsample(input_path, output_path, **kwargs):
            Path(output_path).write_bytes(b"x" * 512)
            return Path(output_path)

        mock_downsample.side_effect = fake_downsample

        # First call downsamples
        opt_path, was_reused = get_or_create_optimized_video(source_vid)
        assert opt_path.is_file()
        assert was_reused is False
        assert mock_downsample.call_count == 1

        # Second call immediately reuses existing file (after probing it)
        opt_path2, was_reused2 = get_or_create_optimized_video(source_vid)
        assert opt_path2 == opt_path
        assert was_reused2 is True
        assert mock_downsample.call_count == 1  # Not called again
        assert mock_probe.called


def test_optimized_video_cache_rejects_stale_and_corrupt_entries(
    tmp_path: Path, monkeypatch
) -> None:
    from src.ai_coach import (
        find_reusable_optimized_video,
        optimized_video_cache_path,
    )

    cache_dir = tmp_path / "opt_cache"
    cache_dir.mkdir()
    monkeypatch.setattr("src.ai_coach._optimized_video_cache_dir", lambda: cache_dir)
    fake_meta = {"duration_sec": 120.0, "width": 1280, "height": 720}
    raw_dir = tmp_path / "raw"
    trim_dir = tmp_path / "trim"
    raw_dir.mkdir()
    trim_dir.mkdir()
    # Same basename in two folders, different file content/size: must not collide.
    raw_vid = raw_dir / "ONMKY_-_HNMKY_full_game.mp4"
    trim_vid = trim_dir / "ONMKY_-_HNMKY_full_game.mp4"
    raw_vid.write_bytes(b"a" * 2048)
    trim_vid.write_bytes(b"b" * 1024)

    with patch("src.ai_coach.probe_video", return_value=fake_meta):
        raw_cache = optimized_video_cache_path(raw_vid)
        trim_cache = optimized_video_cache_path(trim_vid)
        assert raw_cache != trim_cache
        assert raw_cache.name != "opt_fg_ONMKY_-_HNMKY_full_game.mp4"

        raw_cache.write_bytes(b"x" * 512)
        assert find_reusable_optimized_video(raw_vid) == raw_cache
        # Cache built from the trimmed video is never reused for the raw source.
        assert find_reusable_optimized_video(trim_vid) is None

        # A tiny/corrupt cache file is rejected even if probe is patched.
        trim_cache.write_bytes(b"broken")  # < 256 bytes
        assert find_reusable_optimized_video(trim_vid) is None

    # Failing probe rejects a cache file with plausible size as well.
    with patch("src.ai_coach.probe_video", side_effect=RuntimeError("bad")):
        assert find_reusable_optimized_video(raw_vid) is None

    # Legacy `opt_fg_{stem}.mp4` files are ignored entirely.
    with patch("src.ai_coach.probe_video", return_value=fake_meta):
        legacy = raw_cache.parent / f"opt_fg_{raw_vid.stem}.mp4"
        legacy.write_bytes(b"z" * 512)
        assert legacy != raw_cache
        assert find_reusable_optimized_video(raw_vid) == raw_cache


def test_optimized_video_cache_regenerates_on_invalid_probe(
    tmp_path: Path, monkeypatch
) -> None:
    cache_dir = tmp_path / "opt_cache"
    cache_dir.mkdir()
    monkeypatch.setattr("src.ai_coach._optimized_video_cache_dir", lambda: cache_dir)
    source_vid = tmp_path / "raw_game.mp4"
    source_vid.write_bytes(b"dummy source video")

    with (
        patch("src.ai_coach.downsample_video_for_ai") as mock_downsample,
        patch("src.ai_coach.probe_video", side_effect=[RuntimeError("corrupt"), {"duration_sec": 5.0, "width": 640, "height": 360}]),
    ):
        def fake_downsample(input_path, output_path, **kwargs):
            Path(output_path).write_bytes(b"x" * 512)
            return Path(output_path)

        mock_downsample.side_effect = fake_downsample
        # Place a stale/valid-looking cache file first.
        from src.ai_coach import optimized_video_cache_path

        stale = optimized_video_cache_path(source_vid)
        stale.write_bytes(b"y" * 512)

        regenerated, was_reused = get_or_create_optimized_video(source_vid)
        assert was_reused is False
        assert regenerated == stale
        assert mock_downsample.call_count == 1




