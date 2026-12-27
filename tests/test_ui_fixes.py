"""Regression tests for browser-UI audit fixes.

Covers the in-app server-side file browser, import validation + replacement
confirmation, localized descriptions/chapters with YouTube's description cap,
volume/timestamp validation, auto-updating output filenames, event filtering
and language URL/label behavior.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from src import file_browser, i18n
from src.scraper import (
    EVENT_COLUMNS,
    load_events_file,
    parse_pasted_pbp,
    save_events_csv,
    save_events_json,
    validate_events_dataframe,
)
from src.sync import build_sync_configs
from src.video_processor import (
    YOUTUBE_MAX_CHAPTER_LABEL_CHARS,
    YOUTUBE_MAX_DESCRIPTION_CHARS,
    _truncate_chapter_label,
    build_full_game_clips,
    format_event_chapter_label,
    generate_full_game_youtube_chapters,
    generate_youtube_chapters,
)

APP_FILE = Path(__file__).resolve().parent.parent / "app.py"


def _events_frame() -> pd.DataFrame:
    return pd.DataFrame(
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
            },
            {
                "period": 1,
                "game_clock": "08:30",
                "video_timestamp": "00:05:10",
                "team": "Oulun NMKY",
                "player_number": "7",
                "player_name": "Aino Laine",
                "event_type": "shot",
                "description": "2pt layup (missed)",
                "verified_status": "pending",
            },
        ],
        columns=EVENT_COLUMNS,
    )


def _has_state(at, key: str) -> bool:
    try:
        at.session_state[key]
        return True
    except KeyError:
        return False


# ---------------------------------------------------------------------------
# i18n helpers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("en", "en"),
        ("EN", "en"),
        ("English", "en"),
        ("english", "en"),
        ("fi", "fi"),
        ("FI", "fi"),
        ("Suomi", "fi"),
        ("suomi", "fi"),
        ("Finnish", "fi"),
        (["fi"], "fi"),
        (("en",), "en"),
        (None, None),
        ("", None),
        ("deutsch", None),
        ([], None),
    ],
)
def test_language_from_query_value(value, expected) -> None:
    assert i18n.language_from_query_value(value) == expected


def test_translate_event_description_english_unchanged() -> None:
    assert (
        i18n.translate_event_description("3pt jump shot (made)", "shot", "en")
        == "3pt jump shot (made)"
    )
    assert (
        i18n.translate_event_description("Defensive rebound", "rebound", "en")
        == "Defensive rebound"
    )


@pytest.mark.parametrize(
    ("english", "event_type", "expected"),
    [
        ("Defensive rebound", "rebound", "Puolustuslevypallo"),
        ("Offensive rebound", "rebound", "Hyökkäyslevypallo"),
        ("3pt jump shot (made)", "shot", "3 pisteen hyppyheitto (sisään)"),
        ("2pt layup (missed)", "shot", "2 pisteen layup (ohi)"),
        ("Turnover (ball handling)", "turnover", "Menetys (pallon käsittely)"),
        ("Personal foul", "foul", "Henkilökohtainen virhe"),
        ("Foul drawn", "foul", "Virheen hankinta"),
        ("Free throw 1/2 (made)", "foul", "Vapaaheitto 1/2 (sisään)"),
        ("Steal", "steal", "Riisto"),
        ("Assist", "assist", "Syöttö"),
        ("Block", "block", "Torjunta"),
    ],
)
def test_translate_event_description_finnish(
    english: str, event_type: str, expected: str
) -> None:
    assert i18n.translate_event_description(english, event_type, "fi") == expected


def test_translate_event_description_falls_back_to_localized_event_type() -> None:
    assert (
        i18n.translate_event_description("Some unknown phrase", "rebound", "fi")
        == i18n.EVENT_TYPE_LABELS["fi"]["rebound"]
    )
    assert (
        i18n.translate_event_description("Some unknown phrase", "unknown", "fi")
        == "Some unknown phrase"
    )
    assert (
        i18n.translate_event_description("", "shot", "fi")
        == i18n.EVENT_TYPE_LABELS["fi"]["shot"]
    )


def test_format_event_chapter_label_localizes_finnish() -> None:
    row = pd.Series(
        {
            "player_number": "9",
            "player_name": "Elsa Jussila",
            "event_type": "shot",
            "description": "3pt jump shot (made)",
        }
    )
    assert (
        format_event_chapter_label(row, "en")
        == "#9 Elsa Jussila: 3pt jump shot (made)"
    )
    assert (
        format_event_chapter_label(row, "fi")
        == "#9 Elsa Jussila: 3 pisteen hyppyheitto (sisään)"
    )

    team_only = pd.Series(
        {
            "player_number": "",
            "player_name": "",
            "event_type": "rebound",
            "description": "Defensive rebound",
        }
    )
    assert format_event_chapter_label(team_only, "fi") == "Joukkue: Puolustuslevypallo"


# ---------------------------------------------------------------------------
# YouTube chapter truncation + description cap
# ---------------------------------------------------------------------------


def test_truncate_chapter_label_word_boundary_and_limits() -> None:
    short = "#9 Elsa Jussila: 2pt layup (made)"
    assert _truncate_chapter_label(short) == short

    long_label = "#9 Elsa Jussila: " + "very long description " * 10
    cut = _truncate_chapter_label(long_label, max_chars=40)
    assert len(cut) <= 40
    assert cut.endswith("…")
    assert "\n" not in cut
    assert cut.startswith("#9 Elsa Jussila:")

    collapsed = _truncate_chapter_label("Line one\n   line two\tthree")
    assert collapsed == "Line one line two three"
    assert _truncate_chapter_label("abcdefghij", max_chars=5) == "abcd…"


def test_generate_youtube_chapters_caps_length_and_truncates_labels() -> None:
    rows: list[dict[str, object]] = []
    for i in range(400):
        sec = i * 10
        ts = f"{sec // 3600:02d}:{(sec % 3600) // 60:02d}:{sec % 60:02d}"
        rows.append(
            {
                "video_timestamp": ts,
                "player_number": str(i % 30),
                "player_name": f"Player Number {i} With A Long Name",
                "event_type": "shot",
                "description": (
                    "3pt jump shot (made) with an extremely long extra description "
                    "that keeps going and going and going"
                ),
            }
        )
    df = pd.DataFrame(rows)
    chapters = generate_youtube_chapters(
        df, include_intro_chapter=False, language="en"
    )
    assert chapters
    assert len(chapters) <= YOUTUBE_MAX_DESCRIPTION_CHARS
    lines = chapters.splitlines()
    assert len(lines) >= 3
    assert lines[0].startswith("0:00:00 - ")
    # The last chapter is always kept by the sampling strategy.
    assert lines[-1].startswith("1:06:30 - ")
    for line in lines:
        timestamp, _, label = line.partition(" - ")
        assert timestamp and label
        assert len(label) <= YOUTUBE_MAX_CHAPTER_LABEL_CHARS
        assert len(line) <= 10 + 3 + YOUTUBE_MAX_CHAPTER_LABEL_CHARS


def test_generate_full_game_youtube_chapters_respects_cap() -> None:
    starts = {1: "00:01:00", 2: "00:21:00", 3: "00:41:00", 4: "01:01:00"}
    ends = {1: "00:20:00", 2: "00:40:00", 3: "01:00:00", 4: "01:20:00"}
    clips = build_full_game_clips(
        starts, ends, pre_padding=0.0, post_padding=0.0, video_duration=5000.0
    )
    assert len(clips) == 4

    rows: list[dict[str, object]] = []
    for i in range(350):
        clip = clips[i % len(clips)]
        raw_sec = clip.start_sec + 5 + (i * 3) % int(clip.duration_sec - 10)
        ts = f"{int(raw_sec) // 3600:02d}:{(int(raw_sec) % 3600) // 60:02d}:{int(raw_sec) % 60:02d}"
        rows.append(
            {
                "video_timestamp": ts,
                "player_number": str(i % 20),
                "player_name": f"Player {i}",
                "event_type": "shot",
                "description": "2pt layup (made) " + "extra words " * 15,
            }
        )
    chapters = generate_full_game_youtube_chapters(
        clips,
        pd.DataFrame(rows),
        include_events=True,
        pre_roll_offset=0.0,
        language="fi",
    )
    assert chapters
    assert len(chapters) <= YOUTUBE_MAX_DESCRIPTION_CHARS
    lines = chapters.splitlines()
    assert len(lines) >= 3
    assert lines[0].startswith("0:00:00 - ")
    for line in lines:
        _, _, label = line.partition(" - ")
        assert len(label) <= YOUTUBE_MAX_CHAPTER_LABEL_CHARS
    # Finnish localization is applied to event labels in full-game chapters too.
    assert "pisteen" in chapters


# ---------------------------------------------------------------------------
# Timestamp / period validation
# ---------------------------------------------------------------------------


def test_build_full_game_clips_rejects_overlap_out_of_order_and_overflow() -> None:
    with pytest.raises(ValueError, match="overlaps"):
        build_full_game_clips(
            {1: "00:10:00", 2: "00:15:00"},
            {1: "00:20:00", 2: "00:30:00"},
        )
    with pytest.raises(ValueError, match="must be after"):
        build_full_game_clips(
            {1: "00:20:00", 2: "00:10:00"},
            {1: "00:30:00", 2: "00:40:00"},
        )
    with pytest.raises(ValueError, match="exceed the video duration"):
        build_full_game_clips(
            {1: "00:10:00"},
            {1: "00:20:00"},
            video_duration=600.0,
        )
    with pytest.raises(ValueError, match="requires both start and end"):
        build_full_game_clips({1: "00:10:00"}, {})

    # Padding is clamped to the probed video duration.
    clips = build_full_game_clips(
        {1: "00:00:10"},
        {1: "00:00:20"},
        pre_padding=0.0,
        post_padding=30.0,
        video_duration=40.0,
    )
    assert len(clips) == 1
    assert clips[0].end_sec == 40.0


def test_build_sync_configs_rejects_unordered_overlap_and_overflow() -> None:
    with pytest.raises(ValueError, match="must be after"):
        build_sync_configs({1: "00:20:00", 2: "00:10:00"})
    with pytest.raises(ValueError, match="overlaps"):
        build_sync_configs(
            {1: "00:10:00", 2: "00:20:00"},
            {1: "00:25:00", 2: "00:35:00"},
        )
    with pytest.raises(ValueError, match="exceeds the video duration"):
        build_sync_configs({1: "00:10:00"}, video_duration=300.0)
    with pytest.raises(ValueError, match="exceeds the video duration"):
        build_sync_configs(
            {1: "00:10:00"}, {1: "00:20:00"}, video_duration=900.0
        )
    with pytest.raises(ValueError, match="exceeds the video duration"):
        build_sync_configs(
            {1: "00:10:00"},
            {1: "00:40:00"},
            checkpoints_by_period={1: [("05:00", "00:50:00")]},
            video_duration=1800.0,
        )

    configs = build_sync_configs(
        {1: "00:10:00", 2: "00:40:00", 3: "01:10:00", 4: "01:35:00"},
        {1: "00:35:00", 2: "01:05:00", 3: "01:30:00", 4: "02:00:00"},
        video_duration=7200.0,
    )
    assert set(configs) == {1, 2, 3, 4}


# ---------------------------------------------------------------------------
# Paste / file import validation
# ---------------------------------------------------------------------------


def test_parse_pasted_pbp_rejects_garbage_and_skips_noise() -> None:
    with pytest.raises(ValueError, match="No play-by-play rows"):
        parse_pasted_pbp("this is not play by play data")

    with pytest.raises(ValueError, match="No recognized play-by-play events"):
        parse_pasted_pbp("Q1 10:00 completely unrelated chatter")

    df = parse_pasted_pbp(
        "Q1 10:00 completely unrelated chatter\n"
        "Q1 09:30 #9 Elsa Jussila 2pt layup (made)"
    )
    assert len(df) == 1
    assert df.iloc[0]["player_name"] == "Elsa Jussila"
    assert df.iloc[0]["event_type"] == "shot"


def test_validate_events_dataframe_rejects_invalid_imports() -> None:
    valid = _events_frame()
    assert validate_events_dataframe(valid) is valid

    with pytest.raises(ValueError, match="Missing required event columns"):
        validate_events_dataframe(pd.DataFrame([{"foo": "bar"}]))
    with pytest.raises(ValueError, match="No events found"):
        validate_events_dataframe(pd.DataFrame(columns=EVENT_COLUMNS))
    with pytest.raises(ValueError, match="not a table"):
        validate_events_dataframe({"period": 1})  # type: ignore[arg-type]


def test_load_events_file_rejects_garbage_and_wrong_schema(tmp_path: Path) -> None:
    garbage_json = tmp_path / "garbage.json"
    garbage_json.write_text(json.dumps([{"hello": "world"}]), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing required event columns"):
        load_events_file(garbage_json)

    broken_json = tmp_path / "broken.json"
    broken_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        load_events_file(broken_json)

    wrong_csv = tmp_path / "wrong.csv"
    wrong_csv.write_text("foo,bar\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing required event columns"):
        load_events_file(wrong_csv)

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text(",".join(EVENT_COLUMNS) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="No events found"):
        load_events_file(empty_csv)

    # Valid files still load.
    df = _events_frame()
    json_path = save_events_json(df, tmp_path / "ok.json")
    csv_path = save_events_csv(df, tmp_path / "ok.csv")
    assert len(load_events_file(json_path)) == 2
    assert len(load_events_file(csv_path)) == 2


class _UploadedFile:
    """Minimal Streamlit UploadedFile stand-in for pd.read_json/read_csv."""

    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._buffer = io.BytesIO(data)

    def read(self, *args, **kwargs):
        return self._buffer.read(*args, **kwargs)

    def seek(self, *args, **kwargs):
        return self._buffer.seek(*args, **kwargs)


def test_read_uploaded_events_validates_before_normalizing() -> None:
    from app import _read_uploaded_events

    df = _events_frame()
    json_bytes = df.to_json(orient="records").encode("utf-8")
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    assert len(_read_uploaded_events(_UploadedFile("events.json", json_bytes))) == 2
    assert len(_read_uploaded_events(_UploadedFile("events.csv", csv_bytes))) == 2

    bad_bytes = json.dumps([{"hello": "world"}]).encode("utf-8")
    with pytest.raises(ValueError, match="Missing required event columns"):
        _read_uploaded_events(_UploadedFile("bad.json", bad_bytes))
    with pytest.raises(ValueError, match="Missing required event columns"):
        _read_uploaded_events(_UploadedFile("bad.csv", b"foo,bar\n1,2\n"))


def test_localized_import_error_maps_validation_messages() -> None:
    from app import _localized_import_error

    missing_en = _localized_import_error(
        ValueError("Missing required event columns: foo, bar."), "en"
    )
    assert "foo, bar" in missing_en
    assert _localized_import_error(
        ValueError("Missing required event columns: foo."), "fi"
    ) == i18n.t("import_invalid_columns", "fi", columns="foo")
    assert _localized_import_error(
        ValueError("No events found in the file."), "en"
    ) == i18n.t("import_empty_events", "en")
    assert _localized_import_error(
        ValueError("No play-by-play rows with a game clock (MM:SS) were found."),
        "en",
    ) == i18n.t("import_no_valid_events", "en")
    assert _localized_import_error(
        ValueError("No recognized play-by-play events were found in the text."),
        "fi",
    ) == i18n.t("import_no_valid_events", "fi")
    assert _localized_import_error(RuntimeError("boom"), "en") == i18n.t(
        "file_read_error", "en", error="boom"
    )


# ---------------------------------------------------------------------------
# Server-side file browser helpers
# ---------------------------------------------------------------------------


def test_resolve_start_directory(tmp_path: Path) -> None:
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)
    file_path = nested / "clip.mp4"
    file_path.write_bytes(b"x")

    assert file_browser.resolve_start_directory(str(nested)) == nested
    assert file_browser.resolve_start_directory(str(file_path)) == nested
    missing = nested / "does_not_exist" / "deeper"
    assert file_browser.resolve_start_directory(str(missing)) == nested
    assert file_browser.resolve_start_directory("", str(tmp_path)) == tmp_path
    assert (
        file_browser.resolve_start_directory("", str(tmp_path / "missing" / "x"))
        == tmp_path
    )
    assert file_browser.resolve_start_directory(None, None) == Path.home()


def test_list_directory_modes_and_errors(tmp_path: Path) -> None:
    (tmp_path / "Clips").mkdir()
    (tmp_path / "archive").mkdir()
    (tmp_path / "b_game.MP4").write_bytes(b"x")
    (tmp_path / "a_game.mov").write_bytes(b"x")
    (tmp_path / "notes.txt").write_text("hi", encoding="utf-8")
    (tmp_path / "match.JSON").write_text("[]", encoding="utf-8")
    (tmp_path / "project.json").write_text("{}", encoding="utf-8")

    listing = file_browser.list_directory(tmp_path, "video")
    assert listing["path"] == str(tmp_path)
    assert listing["parent"] == str(tmp_path.parent)
    assert [d["name"] for d in listing["dirs"]] == ["archive", "Clips"]
    assert [f["name"] for f in listing["files"]] == ["a_game.mov", "b_game.MP4"]

    json_listing = file_browser.list_directory(tmp_path, "json")
    assert [f["name"] for f in json_listing["files"]] == [
        "match.JSON",
        "project.json",
    ]

    folder_listing = file_browser.list_directory(tmp_path, "folder")
    assert [d["name"] for d in folder_listing["dirs"]] == ["archive", "Clips"]
    assert folder_listing["files"] == []

    with pytest.raises(NotADirectoryError):
        file_browser.list_directory(tmp_path / "missing")
    with pytest.raises(NotADirectoryError):
        file_browser.list_directory(tmp_path / "notes.txt")


def test_browser_roots_includes_home() -> None:
    roots = file_browser.browser_roots()
    assert roots
    assert roots[0]["path"] == str(Path.home())


# ---------------------------------------------------------------------------
# App helpers + UI flows
# ---------------------------------------------------------------------------


def test_filter_events_selection_treats_empty_as_all() -> None:
    from app import filter_events_selection

    working = pd.DataFrame(
        [
            {"_player_label": "#9 Elsa Jussila", "event_type": "shot", "x": 1},
            {"_player_label": "#9 Elsa Jussila", "event_type": "rebound", "x": 2},
            {"_player_label": "#7 Aino Laine", "event_type": "shot", "x": 3},
        ]
    )
    assert len(filter_events_selection(working, [], [])) == 3
    assert len(filter_events_selection(working, None, None)) == 3
    assert len(filter_events_selection(working, [], ["shot"])) == 2
    assert len(filter_events_selection(working, ["#9 Elsa Jussila"], [])) == 2
    both = filter_events_selection(working, ["#9 Elsa Jussila"], ["shot"])
    assert both["x"].tolist() == [1]


def test_autosave_extras_include_manual_filename_flags_without_api_key() -> None:
    from app import AUTOSAVE_EXTRA_KEYS

    assert "output_filename_manual" in AUTOSAVE_EXTRA_KEYS
    assert "fg_output_filename_manual" in AUTOSAVE_EXTRA_KEYS
    assert "gemini_api_key" not in AUTOSAVE_EXTRA_KEYS


def test_app_output_filename_auto_updates_and_respects_manual_edits() -> None:
    from streamlit.testing.v1 import AppTest

    events = _events_frame()
    at = AppTest.from_file(APP_FILE, default_timeout=30)
    at.session_state["events_df"] = events
    at.session_state["raw_events_df"] = events.copy()
    at.session_state["match_info"] = {
        "home_team": "Oulun NMKY",
        "away_team": "Kouvot",
    }
    at.run()
    assert not at.exception
    auto_default = at.text_input(key="output_filename_in").value
    assert auto_default == at.session_state["_output_filename_auto"]

    # A stale auto-generated filename from a legacy session self-heals.
    at.session_state["output_filename_in"] = "STALE_#5_Leila_Möttönen.mp4"
    at.run()
    assert not at.exception
    assert at.text_input(key="output_filename_in").value == auto_default
    assert at.session_state["output_filename_manual"] is False

    # Filtering by a player regenerates the automatic filename.
    at.multiselect(key="filter_players").set_value(["#9 Elsa Jussila"]).run()
    assert not at.exception
    with_player = at.text_input(key="output_filename_in").value
    assert "#9_Elsa_Jussila" in with_player
    assert with_player != auto_default

    # A manual edit is preserved across later filter changes.
    at.text_input(key="output_filename_in").set_value("my_custom_name.mp4").run()
    assert not at.exception
    assert at.session_state["output_filename_manual"] is True
    at.multiselect(key="filter_players").set_value(["#7 Aino Laine"]).run()
    assert not at.exception
    assert at.text_input(key="output_filename_in").value == "my_custom_name.mp4"
    assert at.session_state["output_filename_manual"] is True

    # Resetting the manual flag restores automatic naming for the new filter.
    at.session_state["output_filename_manual"] = False
    at.run()
    assert not at.exception
    assert "#7_Aino_Laine" in at.text_input(key="output_filename_in").value


def test_app_pending_import_confirmation_flow() -> None:
    from streamlit.testing.v1 import AppTest

    events = _events_frame()
    at = AppTest.from_file(APP_FILE, default_timeout=30)
    at.session_state["events_df"] = events
    at.session_state["raw_events_df"] = events.copy()
    at.session_state["match_info"] = {
        "home_team": "Oulun NMKY",
        "away_team": "Kouvot",
    }
    at.run()
    at.segmented_control(key="source_mode").set_value("paste").run()
    at.text_area(key="paste_pbp_area").set_value(
        "Q1 09:00 #4 Test Player 2pt layup (made)"
    ).run()
    at.button(key="btn_parse_text").click().run()
    assert not at.exception

    # Existing events are kept and a confirmation banner appears immediately.
    assert _has_state(at, "pending_import")
    assert len(at.session_state["events_df"]) == 2
    assert at.button(key="btn_confirm_replace")
    assert at.button(key="btn_cancel_replace")
    assert any(
        "Replace the currently loaded events" in warning.value
        for warning in at.warning
    )

    # Cancel keeps the current events and clears the pending import.
    at.button(key="btn_cancel_replace").click().run()
    assert not at.exception
    assert not _has_state(at, "pending_import")
    assert len(at.session_state["events_df"]) == 2

    # Confirm replaces the events and shows the success flash message.
    at.button(key="btn_parse_text").click().run()
    assert not at.exception
    assert _has_state(at, "pending_import")
    at.button(key="btn_confirm_replace").click().run()
    assert not at.exception
    assert not _has_state(at, "pending_import")
    assert len(at.session_state["events_df"]) == 1
    assert at.session_state["events_df"].iloc[0]["player_name"] == "Test Player"
    assert any("Parsed 1 events" in message.value for message in at.success)

    # Garbage pasted text is rejected with a clear localized error and does not
    # replace the loaded events.
    at.text_area(key="paste_pbp_area").set_value(
        "this is not play-by-play data"
    ).run()
    at.button(key="btn_parse_text").click().run()
    assert not at.exception
    assert any(
        "No valid play-by-play events were found" in error.value
        for error in at.error
    )
    assert len(at.session_state["events_df"]) == 1


def test_app_language_query_param_sync_and_legacy_values() -> None:
    from streamlit.testing.v1 import AppTest

    events = _events_frame()
    at = AppTest.from_file(APP_FILE, default_timeout=30)
    at.query_params["lang"] = "fi"
    at.session_state["events_df"] = events
    at.run()
    assert not at.exception
    assert at.segmented_control(key="lang").value == "fi"
    assert any("Koripallon videoanalyysi" in title.value for title in at.title)
    assert at.query_params["lang"] == "fi"

    # Switching language writes the stable code to the URL.
    at.segmented_control(key="lang").set_value("en").run()
    assert not at.exception
    assert at.query_params["lang"] == "en"
    assert any("Basketball video analysis" in title.value for title in at.title)

    # Legacy display-label URLs are normalized to the stable code.
    at2 = AppTest.from_file(APP_FILE, default_timeout=30)
    at2.query_params["lang"] = "Suomi"
    at2.session_state["events_df"] = events
    at2.run()
    assert not at2.exception
    assert at2.segmented_control(key="lang").value == "fi"
    assert at2.query_params["lang"] == "fi"


def test_sidebar_video_matches_active_path_not_stale_meta(tmp_path: Path) -> None:
    from streamlit.testing.v1 import AppTest

    game = tmp_path / "game.mp4"
    game.write_bytes(b"x" * 16)
    fresh_meta = {
        "path": str(game),
        "filename": "game.mp4",
        "duration_sec": 120.0,
        "duration_hms": "00:02:00",
        "size_mb": 1.0,
        "width": 1280,
        "height": 720,
        "video_codec": "h264",
        "audio_codec": "aac",
        "fps": 30.0,
    }
    # Same basename in a different folder must still be treated as stale.
    stale_meta = dict(fresh_meta, path="C:/old/game.mp4")

    with patch("src.video_processor.probe_video", return_value=fresh_meta) as probe:
        at = AppTest.from_file(APP_FILE, default_timeout=30)
        events = _events_frame()
        at.session_state["events_df"] = events
        at.session_state["raw_events_df"] = events.copy()
        at.session_state["fg_video_path_in"] = str(game)
        at.session_state["fg_video_meta"] = None
        at.session_state["video_meta"] = stale_meta
        at.run()
        assert not at.exception
        probe.assert_called()
        assert at.session_state["fg_video_meta"]["path"] == str(game)
        assert at.session_state["fg_video_meta"]["filename"] == "game.mp4"
        captions = "\n".join(item.value for item in at.caption)
        assert str(game) in captions
        assert "game.mp4" in captions


def test_meta_matches_path_same_basename_different_folder(tmp_path: Path) -> None:
    from app import _meta_matches_path

    raw = tmp_path / "raw" / "ONMKY_-_HNMKY_full_game.mp4"
    trimmed = tmp_path / "trimmed" / "ONMKY_-_HNMKY_full_game.mp4"
    raw.parent.mkdir()
    trimmed.parent.mkdir()
    raw.write_bytes(b"a")
    trimmed.write_bytes(b"b")
    meta_raw = {"filename": raw.name, "path": str(raw)}

    assert _meta_matches_path(meta_raw, str(raw)) is True
    assert _meta_matches_path(meta_raw, str(trimmed)) is False
    assert _meta_matches_path(None, str(raw)) is False
    assert _meta_matches_path({"filename": raw.name}, str(raw)) is True
    assert _meta_matches_path({"filename": "other.mp4", "path": str(raw)}, str(raw)) is False


def _block_children(node) -> list:
    children = getattr(node, "children", None) or {}
    return list(children.values()) if isinstance(children, dict) else list(children)


def _find_popover(node):
    if getattr(node, "type", None) == "popover":
        return node
    for child in _block_children(node):
        found = _find_popover(child)
        if found is not None:
            return found
    return None


def _collect_widget_keys(node, *, block_type: str, inside: bool) -> set[str]:
    if getattr(node, "type", None) == block_type:
        inside = True
    found: set[str] = set()
    if inside:
        key = getattr(node, "key", None)
        if key:
            found.add(str(key))
    for child in _block_children(node):
        found |= _collect_widget_keys(child, block_type=block_type, inside=inside)
    return found


def _collect_texts(node, *, skip_block_type: str | None = None) -> list[str]:
    if skip_block_type is not None and getattr(node, "type", None) == skip_block_type:
        return []
    out: list[str] = []
    value = getattr(node, "value", None)
    if isinstance(value, str):
        out.append(value)
    for child in _block_children(node):
        out.extend(_collect_texts(child, skip_block_type=skip_block_type))
    return out


def test_sidebar_settings_popover_hides_keys_language_and_system_status(
    monkeypatch,
) -> None:
    from streamlit.testing.v1 import AppTest

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    at = AppTest.from_file(APP_FILE, default_timeout=30)
    events = _events_frame()
    at.session_state["events_df"] = events
    at.session_state["raw_events_df"] = events.copy()
    at.run()
    assert not at.exception

    popover = _find_popover(at._tree)
    assert popover is not None
    all_keys = _collect_widget_keys(at._tree, block_type="__none__", inside=True)
    popover_keys = _collect_widget_keys(at._tree, block_type="popover", inside=False)
    outside_keys = all_keys - popover_keys
    hidden_keys = {
        "lang",
        "sidebar_gemini_key_input",
        "remember_api_key",
        "youtube_client_id",
        "youtube_client_secret",
        "yt_remember_client_chk",
    }
    assert hidden_keys <= popover_keys
    assert not (hidden_keys & outside_keys)
    # Duplicate API key fields in Tabs 1, 3 and 4 are gone; only Settings holds keys.
    for removed_key in (
        "fg_gemini_key_in",
        "auto_sync_api_key",
        "ai_coach_api_key_input",
    ):
        assert removed_key not in all_keys
    key_like_inputs = [
        w for w in at.text_input if w.label in ("Gemini API Key", "OAuth Client Secret")
    ]
    assert {w.key for w in key_like_inputs} == {
        "sidebar_gemini_key_input",
        "youtube_client_secret",
    }

    popover_texts = "\n".join(_collect_texts(popover))
    outside_texts = "\n".join(_collect_texts(at._tree, skip_block_type="popover"))
    assert "FFmpeg available" in popover_texts
    assert "FFmpeg available" not in outside_texts
    assert "Language changes take effect immediately." in popover_texts
    assert "Language changes take effect immediately." not in outside_texts
    assert "YouTube API setup" in popover_texts
    assert "YouTube API setup" not in outside_texts
    # Tabs point to Settings instead of rendering their own API key inputs.
    assert "Add your Gemini API key in Settings" in outside_texts
    assert "Add a Gemini API key in Settings" in outside_texts

    # Entering the key in the popover updates every tab and removes the hints.
    at.text_input(key="sidebar_gemini_key_input").set_value("test-key-123").run()
    assert not at.exception
    assert at.session_state["gemini_api_key"] == "test-key-123"
    assert at.session_state["ai_coach_api_key"] == "test-key-123"
    assert at.session_state["auto_sync_api_key"] == "test-key-123"
    outside_after = "\n".join(_collect_texts(at._tree, skip_block_type="popover"))
    assert "Add your Gemini API key in Settings" not in outside_after
    assert "Add a Gemini API key in Settings" not in outside_after

    # Finnish translations still apply inside the popover.
    at.segmented_control(key="lang").set_value("fi").run()
    assert not at.exception
    popover_texts_fi = "\n".join(_collect_texts(_find_popover(at._tree)))
    assert "Kielen vaihto tulee voimaan heti." in popover_texts_fi
    assert "YouTube API -asetukset" in popover_texts_fi
    assert "Järjestelmän tila" in popover_texts_fi
    assert "FFmpeg käytettävissä" in popover_texts_fi


def test_ai_coach_mode_keeps_advanced_settings_without_api_key_input(
    monkeypatch,
) -> None:
    from streamlit.testing.v1 import AppTest

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    at = AppTest.from_file(APP_FILE, default_timeout=30)
    events = _events_frame()
    at.session_state["events_df"] = events
    at.session_state["raw_events_df"] = events.copy()
    at.run()
    at.segmented_control(key="source_mode").set_value("ai_coach").run()
    assert not at.exception
    expander_labels = [str(e.label) for e in at.expander]
    assert "Advanced settings" in expander_labels
    assert "System status" not in expander_labels
    assert not any(w.key == "ai_coach_api_key_input" for w in at.text_input)
    assert not any(w.key == "fg_gemini_key_in" for w in at.text_input)
    assert any(c.key == "ai_coach_downsample_check" for c in at.checkbox)
    # The key input is only in the sidebar Settings popover.
    all_keys = _collect_widget_keys(at._tree, block_type="__none__", inside=True)
    popover_keys = _collect_widget_keys(at._tree, block_type="popover", inside=False)
    assert "sidebar_gemini_key_input" in popover_keys
    assert "sidebar_gemini_key_input" not in (all_keys - popover_keys)
