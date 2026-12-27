"""Tests for the first-phase Docker/Unraid packaging.

Covers the environment overrides used by the container image, hiding YouTube
upload UI when upload is disabled, path defaults and the shipped Unraid assets.
No Docker daemon is required.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from src import runtime_config, session_store

ROOT = Path(__file__).resolve().parent.parent
APP_FILE = ROOT / "app.py"
TEMPLATE_FILE = ROOT / "unraid" / "klip-editor.xml"


@pytest.fixture(autouse=True)
def _clean_runtime_env(monkeypatch):
    for name in (
        "KLIP_EDITOR_STATE_DIR",
        "KLIP_EDITOR_DATA_DIR",
        "KLIP_EDITOR_OUTPUT_DIR",
        "KLIP_EDITOR_VIDEOS_DIR",
        "KLIP_EDITOR_AUTOSAVE",
        "KLIP_EDITOR_YOUTUBE_ENABLED",
        "GEMINI_API_KEY",
        "YOUTUBE_CLIENT_ID",
        "YOUTUBE_CLIENT_SECRET",
    ):
        monkeypatch.delenv(name, raising=False)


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


# ---------------------------------------------------------------------------
# Runtime configuration
# ---------------------------------------------------------------------------


def test_runtime_config_defaults_preserve_windows_behaviour() -> None:
    assert runtime_config.data_dir() == Path("data")
    assert runtime_config.output_dir_override() is None
    assert runtime_config.output_dir() == Path.cwd() / "output"
    assert runtime_config.videos_dir() is None
    assert runtime_config.youtube_upload_enabled() is True


def test_runtime_config_path_overrides(tmp_path: Path, monkeypatch) -> None:
    data = tmp_path / "data"
    output = tmp_path / "output"
    videos = tmp_path / "videos"
    monkeypatch.setenv("KLIP_EDITOR_DATA_DIR", str(data))
    monkeypatch.setenv("KLIP_EDITOR_OUTPUT_DIR", str(output))
    monkeypatch.setenv("KLIP_EDITOR_VIDEOS_DIR", str(videos))

    assert runtime_config.data_dir() == data
    assert runtime_config.output_dir_override() == output
    assert runtime_config.output_dir() == output
    assert runtime_config.videos_dir() == videos


@pytest.mark.parametrize(
    "raw", ["0", "false", "FALSE", "no", "off", " off ", "disabled", " Disabled ", "DISABLED"]
)
def test_youtube_flag_accepts_false_values(raw: str, monkeypatch) -> None:
    monkeypatch.setenv("KLIP_EDITOR_YOUTUBE_ENABLED", raw)
    assert runtime_config.youtube_upload_enabled() is False


@pytest.mark.parametrize(
    "raw", ["1", "true", "YES", "on", " 1 ", "enabled", " Enabled ", "ENABLED"]
)
def test_youtube_flag_accepts_true_values(raw: str, monkeypatch) -> None:
    monkeypatch.setenv("KLIP_EDITOR_YOUTUBE_ENABLED", raw)
    assert runtime_config.youtube_upload_enabled() is True


@pytest.mark.parametrize("raw", ["disabled", " Disabled ", "DISABLED"])
def test_env_flag_disabled_overrides_true_default(raw: str, monkeypatch) -> None:
    monkeypatch.setenv("TEST_RUNTIME_FLAG", raw)
    assert runtime_config.env_flag("TEST_RUNTIME_FLAG", default=True) is False


def test_env_flag_falls_back_for_empty_or_unknown_values(monkeypatch) -> None:
    monkeypatch.setenv("TEST_RUNTIME_FLAG", "   ")
    assert runtime_config.env_flag("TEST_RUNTIME_FLAG", default=True) is True
    assert runtime_config.env_flag("TEST_RUNTIME_FLAG", default=False) is False
    monkeypatch.setenv("TEST_RUNTIME_FLAG", "maybe")
    assert runtime_config.env_flag("TEST_RUNTIME_FLAG", default=True) is True
    assert runtime_config.env_flag("TEST_RUNTIME_FLAG", default=False) is False


# ---------------------------------------------------------------------------
# Shipped Unraid / Docker assets
# ---------------------------------------------------------------------------


def test_unraid_template_matches_first_phase_paths_and_flags() -> None:
    root = ET.parse(TEMPLATE_FILE).getroot()
    assert root.tag == "Container"
    assert root.findtext("Network") == "bridge"
    assert root.findtext("Privileged") == "false"
    assert root.findtext("Repository") == (
        "ghcr.io/janimkilponen-glitch/klip-editor:latest"
    )
    assert root.findtext("Registry") == (
        "https://github.com/janimkilponen-glitch/klip-editor/pkgs/container/klip-editor"
    )
    for tag in ("Support", "Project", "Icon", "TemplateURL"):
        assert "janimkilponen-glitch" in (root.findtext(tag) or "")
        assert "your-github-user" not in (root.findtext(tag) or "")
    template_text = TEMPLATE_FILE.read_text(encoding="utf-8")
    assert "your-github-user" not in template_text
    readme_text = (ROOT / "unraid" / "README.md").read_text(encoding="utf-8")
    assert "ghcr.io/janimkilponen-glitch/klip-editor:latest" in readme_text
    assert "your-github-user" not in readme_text
    assert "[PORT:8501]" in (root.findtext("WebUI") or "")
    assert (TEMPLATE_FILE.parent / "klip-editor.png").read_bytes().startswith(
        b"\x89PNG\r\n\x1a\n"
    )

    configs = {node.attrib["Target"]: node for node in root.findall("Config")}
    expected_paths = {
        "/state": ("rw", "/mnt/user/appdata/klip-editor"),
        "/data": ("rw", "/mnt/user/appdata/klip-editor/data"),
        "/scratch": ("rw", "/mnt/user/appdata/klip-editor/scratch"),
        "/videos": ("ro", "/mnt/user/basketball/download"),
        "/output": ("rw", "/mnt/user/basketball/output"),
    }
    for target, (mode, host_path) in expected_paths.items():
        node = configs[target]
        assert node.attrib["Type"] == "Path"
        assert node.attrib["Mode"] == mode
        assert node.text == host_path

    assert configs["8501"].attrib["Type"] == "Port"
    assert configs["8501"].attrib["Default"] == "8501"
    expected_env = {
        "KLIP_EDITOR_STATE_DIR": "/state",
        "KLIP_EDITOR_DATA_DIR": "/data",
        "KLIP_EDITOR_OUTPUT_DIR": "/output",
        "KLIP_EDITOR_VIDEOS_DIR": "/videos",
        "KLIP_EDITOR_YOUTUBE_ENABLED": "0",
        "TMPDIR": "/scratch",
        "PUID": "99",
        "PGID": "100",
    }
    for target, value in expected_env.items():
        node = configs[target]
        assert node.attrib["Type"] == "Variable"
        assert node.text == value


def test_container_files_are_linux_ready() -> None:
    entrypoint = (ROOT / "docker-entrypoint.sh").read_bytes()
    assert entrypoint.startswith(b"#!/bin/sh\n")
    assert b"\r\n" not in entrypoint
    assert b"gosu" in entrypoint

    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM python:3.12-slim" in dockerfile
    assert "ffmpeg" in dockerfile
    assert "KLIP_EDITOR_STATE_DIR=/state" in dockerfile
    assert "KLIP_EDITOR_DATA_DIR=/data" in dockerfile
    assert "KLIP_EDITOR_OUTPUT_DIR=/output" in dockerfile
    assert "KLIP_EDITOR_VIDEOS_DIR=/videos" in dockerfile
    assert "KLIP_EDITOR_YOUTUBE_ENABLED=0" in dockerfile
    assert "TMPDIR=/scratch" in dockerfile
    assert "_stcore/health" in dockerfile
    assert "--server.address=0.0.0.0" in dockerfile

    workflow = (ROOT / ".github" / "workflows" / "publish-image.yml").read_text(
        encoding="utf-8"
    )
    assert "linux/amd64" in workflow
    assert "ghcr.io" in workflow

    dockerignore = (ROOT / ".dockerignore").read_text(encoding="utf-8")
    for entry in ("output/", "data/", ".venv/", "settings.json", "youtube_token.json"):
        assert entry in dockerignore


# ---------------------------------------------------------------------------
# App behaviour in container mode
# ---------------------------------------------------------------------------


def test_app_container_mode_hides_youtube_and_uses_configured_paths(
    tmp_path: Path, monkeypatch
) -> None:
    from streamlit.testing.v1 import AppTest

    state = tmp_path / "state"
    data = tmp_path / "data"
    output = tmp_path / "output"
    videos = tmp_path / "videos"
    for folder in (state, data, output, videos):
        folder.mkdir()
    (videos / "2026-01-01_test_game.mp4").write_bytes(b"fake video")

    monkeypatch.setenv("KLIP_EDITOR_STATE_DIR", str(state))
    monkeypatch.setenv("KLIP_EDITOR_DATA_DIR", str(data))
    monkeypatch.setenv("KLIP_EDITOR_OUTPUT_DIR", str(output))
    monkeypatch.setenv("KLIP_EDITOR_VIDEOS_DIR", str(videos))
    monkeypatch.setenv("KLIP_EDITOR_YOUTUBE_ENABLED", "0")

    at = AppTest.from_file(str(APP_FILE), default_timeout=30).run()
    assert not at.exception

    # Container paths become the UI defaults.
    assert at.session_state["fg_output_dir_in"] == str(output)
    assert at.session_state["output_dir_in"] == str(output)
    assert at.session_state["youtube_auth"] is None
    assert at.session_state["fg_auto_upload_youtube"] is False

    # YouTube upload card and OAuth settings are completely absent.
    all_keys = _collect_widget_keys(at._tree, block_type="__none__", inside=True)
    popover_keys = _collect_widget_keys(at._tree, block_type="popover", inside=False)
    assert {"lang", "sidebar_gemini_key_input", "remember_api_key"} <= popover_keys
    assert not any(
        key.startswith(("yt_", "youtube_", "fg_youtube_")) for key in all_keys
    )
    popover = _find_popover(at._tree)
    assert popover is not None
    popover_texts = "\n".join(_collect_texts(popover))
    outside_texts = "\n".join(_collect_texts(at._tree, skip_block_type="popover"))
    assert "FFmpeg available" in popover_texts
    assert "System status" in popover_texts
    assert "Language changes take effect immediately." in popover_texts
    assert "YouTube API setup" not in popover_texts
    assert "Upload to YouTube (optional, unlisted)" not in outside_texts
    assert "Create the full-game video first" not in outside_texts

    # The video picker starts at the mounted recordings folder.
    at.button(key="fg_btn_browse_video").click().run()
    assert not at.exception
    assert at.session_state["_browser_open"] is True
    assert at.session_state["_browser_cwd"] == str(videos)
    assert at.text_input(key="browser_path_input").value == str(videos)
    at.button(key="browser_cancel_btn").click().run()
    assert not at.exception
    assert at.session_state["_browser_open"] is False

    # Folder pickers (output and project save/load) start at the mounted
    # output folder; the sidebar "Save project" picker is always rendered.
    at.button(key="btn_save_project").click().run()
    assert not at.exception
    assert at.session_state["_browser_open"] is True
    assert at.session_state["_browser_cwd"] == str(output)
    at.button(key="browser_cancel_btn").click().run()
    assert not at.exception

    # Language switch still works in the reduced Settings popover.
    at.segmented_control(key="lang").set_value("fi").run()
    assert not at.exception
    popover_texts_fi = "\n".join(_collect_texts(_find_popover(at._tree)))
    assert "Kielen vaihto tulee voimaan heti." in popover_texts_fi
    assert "Järjestelmän tila" in popover_texts_fi
    assert "YouTube API -asetukset" not in popover_texts_fi


def test_youtube_disabled_persists_settings_without_exposing_or_wiping_youtube_secrets(
    tmp_path: Path, monkeypatch
) -> None:
    from streamlit.testing.v1 import AppTest

    state = tmp_path / "state"
    data = tmp_path / "data"
    output = tmp_path / "output"
    videos = tmp_path / "videos"
    for folder in (state, data, output, videos):
        folder.mkdir()
    monkeypatch.setenv("KLIP_EDITOR_STATE_DIR", str(state))
    monkeypatch.setenv("KLIP_EDITOR_DATA_DIR", str(data))
    monkeypatch.setenv("KLIP_EDITOR_OUTPUT_DIR", str(output))
    monkeypatch.setenv("KLIP_EDITOR_VIDEOS_DIR", str(videos))
    monkeypatch.setenv("KLIP_EDITOR_YOUTUBE_ENABLED", "0")
    monkeypatch.setenv("KLIP_EDITOR_AUTOSAVE", "1")

    # Legacy state from a local install: YouTube credentials and token exist.
    session_store.save_settings(
        True,
        "legacy-gemini-key",
        remember_youtube_client=True,
        youtube_client_id="legacy-client-id",
        youtube_client_secret="legacy-client-secret",
    )
    session_store.save_youtube_token(
        {
            "refresh_token": "legacy-refresh-token",
            "access_token": "legacy-access-token",
            "expires_at": 4_000_000_000.0,
            "scope": "scope-x",
            "channel_title": "Legacy Channel",
            "channel_id": "UC-legacy",
        }
    )

    at = AppTest.from_file(str(APP_FILE), default_timeout=30).run()
    assert not at.exception

    # The remembered Gemini key still loads, but YouTube data is not exposed.
    assert at.session_state["gemini_api_key"] == "legacy-gemini-key"
    assert at.session_state["remember_youtube_client"] is False
    assert at.session_state["youtube_client_id"] == ""
    assert at.session_state["youtube_client_secret"] == ""
    assert at.session_state["youtube_auth"] is None
    all_keys = _collect_widget_keys(at._tree, block_type="__none__", inside=True)
    assert not any(
        key.startswith(("yt_", "youtube_", "fg_youtube_")) for key in all_keys
    )

    # A normal settings save keeps hidden YouTube values untouched on disk.
    settings = session_store.load_settings()
    assert settings["api_key"] == "legacy-gemini-key"
    assert settings["remember_youtube_client"] is True
    assert settings["youtube_client_id"] == "legacy-client-id"
    assert settings["youtube_client_secret"] == "legacy-client-secret"
    assert session_store.youtube_token_path().is_file()
    assert "legacy-refresh-token" in session_store.youtube_token_path().read_text(
        encoding="utf-8"
    )

    # Turning off "remember API key" still updates only the Gemini preference.
    at.checkbox(key="remember_api_key").uncheck().run()
    assert not at.exception
    settings = session_store.load_settings()
    assert settings["remember_api_key"] is False
    assert settings["api_key"] == ""
    assert settings["remember_youtube_client"] is True
    assert settings["youtube_client_id"] == "legacy-client-id"
    assert settings["youtube_client_secret"] == "legacy-client-secret"
    assert session_store.youtube_token_path().is_file()

    # None of the legacy secrets leak into autosave.json.
    autosave = session_store.autosave_path().read_text(encoding="utf-8")
    for secret in (
        "legacy-gemini-key",
        "legacy-client-id",
        "legacy-client-secret",
        "legacy-refresh-token",
        "legacy-access-token",
    ):
        assert secret not in autosave
