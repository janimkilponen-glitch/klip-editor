"""Local device storage for seamless page reloads.

Three small JSON files live in a per-user application folder (never inside the
repository or the project manifest):

- ``settings.json`` — optional "remember API key on this device" opt-in and
  the opt-in remembered YouTube OAuth client ID / secret.
- ``autosave.json`` — last session snapshot (project state + UI extras) so a
  browser refresh or a Streamlit restart does not wipe the working match.
- ``youtube_token.json`` — opt-in OAuth token for the optional Phase 1
  YouTube upload ("Stay connected on this device"). Never part of autosave or
  project manifests; remove it with "Disconnect" or by clearing the checkbox.

The folder defaults to ``%LOCALAPPDATA%/klip_editor`` on Windows and
``~/.klip_editor`` elsewhere. ``KLIP_EDITOR_STATE_DIR`` overrides it (used by
tests). Autosaving is disabled while running under pytest unless
``KLIP_EDITOR_AUTOSAVE=1`` explicitly re-enables it.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

APP_DIR_NAME = "klip_editor"
AUTOSAVE_VERSION = 1

_SETTINGS_DEFAULT: dict[str, Any] = {
    "remember_api_key": True,
    "api_key": "",
    "remember_youtube_client": True,
    "youtube_client_id": "",
    "youtube_client_secret": "",
}


def local_state_dir() -> Path:
    """Return the per-user directory holding settings and autosave files."""
    override = (os.environ.get("KLIP_EDITOR_STATE_DIR") or "").strip()
    if override:
        return Path(override)
    base = (os.environ.get("LOCALAPPDATA") or "").strip() or (os.environ.get("XDG_STATE_HOME") or "").strip()
    if base:
        return Path(base) / APP_DIR_NAME
    return Path.home() / f".{APP_DIR_NAME}"


def settings_path() -> Path:
    return local_state_dir() / "settings.json"


def autosave_path() -> Path:
    return local_state_dir() / "autosave.json"


def youtube_token_path() -> Path:
    return local_state_dir() / "youtube_token.json"


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    try:
        tmp.replace(path)
    except OSError:
        # Windows can briefly refuse a replace while another handle scans the file.
        tmp.unlink(missing_ok=True)
        raise


def load_settings() -> dict[str, Any]:
    """Return persisted settings merged with defaults (never raises)."""
    raw = _read_json(settings_path()) or {}
    remember = raw.get("remember_api_key", _SETTINGS_DEFAULT["remember_api_key"])
    api_key = raw.get("api_key", "")
    remember_yt = raw.get(
        "remember_youtube_client", _SETTINGS_DEFAULT["remember_youtube_client"]
    )
    yt_id = str(raw.get("youtube_client_id") or "").strip()
    yt_secret = str(raw.get("youtube_client_secret") or "").strip()
    return {
        "remember_api_key": bool(remember),
        "api_key": str(api_key or "").strip(),
        "remember_youtube_client": bool(remember_yt),
        "youtube_client_id": yt_id if remember_yt else "",
        "youtube_client_secret": yt_secret if remember_yt else "",
    }


def save_settings(
    remember_api_key: bool,
    api_key: str,
    *,
    remember_youtube_client: bool | None = None,
    youtube_client_id: str | None = None,
    youtube_client_secret: str | None = None,
) -> None:
    """Persist opt-in settings (atomic write, best-effort).

    The YouTube OAuth client arguments are keyword-only and optional: omitting
    them keeps whatever YouTube client values are already stored, so older
    two-argument callers never wipe saved YouTube credentials by accident.
    """
    existing = _read_json(settings_path()) or {}
    if remember_youtube_client is None:
        remember_yt = bool(
            existing.get(
                "remember_youtube_client",
                _SETTINGS_DEFAULT["remember_youtube_client"],
            )
        )
    else:
        remember_yt = bool(remember_youtube_client)
    if youtube_client_id is None:
        yt_id = str(existing.get("youtube_client_id") or "").strip()
    else:
        yt_id = str(youtube_client_id or "").strip()
    if youtube_client_secret is None:
        yt_secret = str(existing.get("youtube_client_secret") or "").strip()
    else:
        yt_secret = str(youtube_client_secret or "").strip()
    payload = {
        "remember_api_key": bool(remember_api_key),
        "api_key": str(api_key or "").strip() if remember_api_key else "",
        "remember_youtube_client": remember_yt,
        "youtube_client_id": yt_id if remember_yt else "",
        "youtube_client_secret": yt_secret if remember_yt else "",
    }
    try:
        _atomic_write_json(settings_path(), payload)
    except OSError:
        pass


def load_saved_api_key() -> str:
    settings = load_settings()
    return settings["api_key"] if settings["remember_api_key"] else ""


def load_youtube_token() -> dict[str, Any] | None:
    """Return the locally remembered YouTube OAuth token, or None (never raises)."""
    payload = _read_json(youtube_token_path())
    if not payload:
        return None
    refresh_token = str(payload.get("refresh_token") or "").strip()
    access_token = str(payload.get("access_token") or "").strip()
    if not refresh_token and not access_token:
        return None
    try:
        expires_at = float(payload.get("expires_at") or 0.0)
    except (TypeError, ValueError):
        expires_at = 0.0
    return {
        "refresh_token": refresh_token,
        "access_token": access_token,
        "expires_at": expires_at,
        "scope": str(payload.get("scope") or ""),
        "channel_title": str(payload.get("channel_title") or ""),
        "channel_id": str(payload.get("channel_id") or ""),
    }


def save_youtube_token(token: Mapping[str, Any]) -> None:
    """Persist the opt-in YouTube OAuth token locally (atomic, best-effort)."""
    if not isinstance(token, Mapping):
        return
    refresh_token = str(token.get("refresh_token") or "").strip()
    access_token = str(token.get("access_token") or "").strip()
    if not refresh_token and not access_token:
        return
    try:
        expires_at = float(token.get("expires_at") or 0.0)
    except (TypeError, ValueError):
        expires_at = 0.0
    payload = {
        "refresh_token": refresh_token,
        "access_token": access_token,
        "expires_at": expires_at,
        "scope": str(token.get("scope") or ""),
        "channel_title": str(token.get("channel_title") or ""),
        "channel_id": str(token.get("channel_id") or ""),
    }
    try:
        _atomic_write_json(youtube_token_path(), payload)
        try:
            os.chmod(youtube_token_path(), 0o600)
        except OSError:
            pass
    except OSError:
        pass


def clear_youtube_token() -> None:
    """Remove the locally remembered YouTube OAuth token, if any."""
    try:
        youtube_token_path().unlink(missing_ok=True)
    except OSError:
        pass


def persistence_enabled() -> bool:
    """Persistence is on for real servers, off inside pytest unless forced on.

    Keeping both the autosave and the saved API key disabled under pytest keeps
    tests hermetic; set ``KLIP_EDITOR_AUTOSAVE=1`` plus ``KLIP_EDITOR_STATE_DIR``
    to exercise persistence deliberately.
    """
    flag = (os.environ.get("KLIP_EDITOR_AUTOSAVE") or "").strip().lower()
    if flag in ("0", "false", "no", "off"):
        return False
    if flag in ("1", "true", "yes", "on"):
        return True
    if os.environ.get("PYTEST_CURRENT_TEST") or "pytest" in sys.modules:
        return False
    return True


def load_autosave() -> dict[str, Any] | None:
    """Return the saved autosave payload, or None when missing/corrupt."""
    payload = _read_json(autosave_path())
    if not payload or payload.get("version") != AUTOSAVE_VERSION:
        return None
    if not isinstance(payload.get("project"), dict):
        return None
    return payload


def save_autosave(project: Mapping[str, Any], extras: Mapping[str, Any]) -> None:
    """Snapshot the project state and UI extras atomically (best-effort)."""
    payload = {
        "version": AUTOSAVE_VERSION,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "project": dict(project),
        "extras": dict(extras),
    }
    try:
        _atomic_write_json(autosave_path(), payload)
    except (OSError, TypeError, ValueError):
        pass


def clear_autosave() -> None:
    try:
        autosave_path().unlink(missing_ok=True)
    except OSError:
        pass
