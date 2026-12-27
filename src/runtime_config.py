"""Runtime paths and deployment switches shared by the Streamlit app.

With no environment variables set the app keeps its original Windows-laptop
behaviour: ``data/`` and ``output/`` relative to the working directory, video
pickers starting in the user's home folder, and YouTube upload enabled.

Container deployments (Docker / Unraid) override these values:

- ``KLIP_EDITOR_DATA_DIR`` — saved event JSON/CSV files (default ``data``).
- ``KLIP_EDITOR_OUTPUT_DIR`` — default folder for rendered videos and projects
  (default ``<working directory>/output``).
- ``KLIP_EDITOR_VIDEOS_DIR`` — starting folder for the server-side video picker
  (default unset: the picker uses the previous path or the home folder).
- ``KLIP_EDITOR_YOUTUBE_ENABLED`` — set to ``0``/``false``/``no``/``off``/
  ``disabled`` to hide every YouTube upload control (``1``/``true``/``yes``/
  ``on``/``enabled`` enable it; values are case-insensitive and trimmed). The
  Unraid image defaults to disabled
  because the Desktop-app loopback OAuth flow only works when the browser runs
  on the same machine as the app; a web OAuth flow is planned for later.
"""

from __future__ import annotations

import os
from pathlib import Path

_TRUE_VALUES = ("1", "true", "yes", "on", "enabled")
_FALSE_VALUES = ("0", "false", "no", "off", "disabled")


def _env_text(name: str) -> str:
    return (os.environ.get(name) or "").strip()


def env_path(name: str) -> Path | None:
    """Return a path from environment variable ``name``, or ``None`` if unset."""
    raw = _env_text(name)
    return Path(raw).expanduser() if raw else None


def env_flag(name: str, *, default: bool) -> bool:
    """Read a boolean environment flag, falling back to ``default`` when unset."""
    raw = _env_text(name).lower()
    if raw in _FALSE_VALUES:
        return False
    if raw in _TRUE_VALUES:
        return True
    return default


def data_dir() -> Path:
    """Directory for saved event JSON/CSV files."""
    return env_path("KLIP_EDITOR_DATA_DIR") or Path("data")


def output_dir_override() -> Path | None:
    """Explicit output folder override, or ``None`` for the local default."""
    return env_path("KLIP_EDITOR_OUTPUT_DIR")


def output_dir() -> Path:
    """Default folder for rendered videos and saved project files."""
    return output_dir_override() or (Path.cwd() / "output")


def videos_dir() -> Path | None:
    """Starting folder for the in-app video picker, if configured."""
    return env_path("KLIP_EDITOR_VIDEOS_DIR")


def youtube_upload_enabled() -> bool:
    """Whether the optional Phase 1 YouTube upload UI is available."""
    return env_flag("KLIP_EDITOR_YOUTUBE_ENABLED", default=True)
