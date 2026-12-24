"""Tests for local autosave and the opt-in remembered API key."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src import session_store
from src.scraper import EVENT_COLUMNS


def test_session_store_roundtrip(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("KLIP_EDITOR_STATE_DIR", str(tmp_path))
    assert session_store.local_state_dir() == tmp_path

    session_store.save_settings(True, "key-123")
    assert session_store.load_saved_api_key() == "key-123"
    assert session_store.settings_path().is_file()

    # Turning the opt-in off clears the stored key.
    session_store.save_settings(False, "key-123")
    assert session_store.load_saved_api_key() == ""
    assert session_store.load_settings() == {
        "remember_api_key": False,
        "api_key": "",
        "remember_youtube_client": True,
        "youtube_client_id": "",
        "youtube_client_secret": "",
    }

    session_store.save_autosave(
        {"version": 1, "events": []}, {"fg_ai_model": "test-model"}
    )
    loaded = session_store.load_autosave()
    assert loaded is not None
    assert loaded["project"] == {"version": 1, "events": []}
    assert loaded["extras"] == {"fg_ai_model": "test-model"}

    # Corrupt or unknown-version autosave files are ignored safely.
    session_store.autosave_path().write_text("{not json", encoding="utf-8")
    assert session_store.load_autosave() is None
    session_store.autosave_path().write_text(
        '{"version": 99, "project": {}}', encoding="utf-8"
    )
    assert session_store.load_autosave() is None


def test_game_flow_autosave_roundtrip() -> None:
    from app import _game_flow_from_serializable, _game_flow_to_serializable
    from src.ai_coach import GameFlowAnalysis, PeriodBoundary, StoppageInterval

    flow = GameFlowAnalysis(
        tipoff_timestamp="00:00:30",
        periods=[PeriodBoundary(1, "00:00:15", "00:16:00")],
        stoppages=[
            StoppageInterval("timeout", "00:05:00", "00:05:30", 1, "home timeout")
        ],
    )
    raw = _game_flow_to_serializable(flow)
    assert raw is not None
    rebuilt = _game_flow_from_serializable(raw)
    assert rebuilt == flow
    assert _game_flow_from_serializable({}) is None
    assert _game_flow_to_serializable(None) is None


def test_app_autosave_and_api_key_survive_new_session(
    tmp_path: Path, monkeypatch
) -> None:
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("KLIP_EDITOR_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("KLIP_EDITOR_AUTOSAVE", "1")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    app_file = Path(__file__).resolve().parent.parent / "app.py"
    secret_key = "secret-test-key-never-in-autosave"
    event_row = {
        "period": 1,
        "game_clock": "09:00",
        "video_timestamp": "",
        "team": "Oulun NMKY",
        "player_number": "9",
        "player_name": "Elsa Jussila",
        "event_type": "shot",
        "description": "3pt jump shot (made)",
        "verified_status": "pending",
    }

    # First browser session: load events, enter key, edit settings.
    at = AppTest.from_file(app_file, default_timeout=20)
    events = pd.DataFrame([event_row], columns=EVENT_COLUMNS)
    at.session_state["events_df"] = events
    at.session_state["raw_events_df"] = events
    at.run()
    assert not at.exception

    at.text_input(key="sidebar_gemini_key_input").set_value(secret_key).run()
    assert not at.exception
    assert at.checkbox(key="remember_api_key").value is True
    at.text_input(key="fg_video_path_in").set_value(
        str(tmp_path / "match.mp4")
    ).run()
    at.text_input(key="fg_p1_start_in").set_value("00:01:23").run()
    at.number_input(key="fg_pre_pad").set_value(7.0).run()
    at.segmented_control(key="source_mode").set_value("paste").run()
    at.text_area(key="paste_pbp_area").set_value("Q1 09:00 paste sample").run()
    assert not at.exception

    # Autosave holds the project + UI extras but never the API key.
    autosave_text = session_store.autosave_path().read_text(encoding="utf-8")
    assert secret_key not in autosave_text
    assert "period_anchors" in autosave_text
    assert "00:01:23" in autosave_text
    # The opt-in local settings file keeps the key for the next browser session.
    assert secret_key in session_store.settings_path().read_text(encoding="utf-8")

    # Second browser session (simulates F5 / new tab): everything is restored.
    at2 = AppTest.from_file(app_file, default_timeout=20).run()
    assert not at2.exception
    assert at2.session_state["gemini_api_key"] == secret_key
    assert at2.text_input(key="sidebar_gemini_key_input").value == secret_key
    assert at2.session_state["fg_video_path_in"] == str(tmp_path / "match.mp4")
    assert at2.text_input(key="fg_p1_start_in").value == "00:01:23"
    assert at2.number_input(key="fg_pre_pad").value == 7.0
    assert at2.session_state["source_mode"] == "paste"
    assert at2.session_state["paste_pbp_area"] == "Q1 09:00 paste sample"
    assert at2.session_state["session_restored_at"]
    assert len(at2.session_state["events_df"]) == 1
    assert at2.session_state["events_df"].iloc[0]["player_name"] == "Elsa Jussila"

    # Unchecking "Remember API key" removes the key from local settings.
    at2.checkbox(key="remember_api_key").uncheck().run()
    assert not at2.exception
    assert session_store.load_saved_api_key() == ""
    assert secret_key not in session_store.settings_path().read_text(encoding="utf-8")

    # A third session no longer receives the key, but still restores the match.
    at3 = AppTest.from_file(app_file, default_timeout=20).run()
    assert not at3.exception
    assert at3.session_state["gemini_api_key"] == ""
    assert at3.text_input(key="fg_p1_start_in").value == "00:01:23"
    assert len(at3.session_state["events_df"]) == 1
