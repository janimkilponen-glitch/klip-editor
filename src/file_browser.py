"""Server-side filesystem listing helpers for the in-app file browser dialog.

The browser runs inside Streamlit (not as a native OS dialog), so it also works
when the app is hosted on another machine and accessed remotely.
"""

from __future__ import annotations

import os
import string
from pathlib import Path
from typing import Any

VIDEO_EXTENSIONS: tuple[str, ...] = (
    ".mp4",
    ".mov",
    ".mkv",
    ".avi",
    ".webm",
    ".m4v",
    ".ts",
    ".mts",
    ".m2ts",
)
JSON_EXTENSIONS: tuple[str, ...] = (".json",)


def resolve_start_directory(initial_path: str | None, fallback: str | None = None) -> Path:
    """Return an existing directory to start browsing from.

    Files resolve to their parent folder; missing paths climb to the nearest
    existing ancestor, falling back to `fallback`, then the user's home folder.
    """
    candidates: list[Path] = []
    for raw in (initial_path, fallback):
        text = str(raw or "").strip()
        if text:
            candidates.append(Path(text).expanduser())
    candidates.append(Path.home())

    for candidate in candidates:
        current = candidate
        if current.is_file():
            current = current.parent
        while True:
            if current.is_dir():
                return current
            if current.parent == current:
                break
            current = current.parent
    return Path.home()


def browser_roots() -> list[dict[str, str]]:
    """Return quick-jump location roots (home folder and mounted drives)."""
    roots: list[dict[str, str]] = []
    home = Path.home()
    if home.is_dir():
        roots.append({"label": home.name or str(home), "path": str(home)})
    if os.name == "nt":
        for letter in string.ascii_uppercase:
            drive = Path(f"{letter}:\\")
            try:
                if drive.is_dir():
                    roots.append({"label": f"{letter}:", "path": str(drive)})
            except OSError:
                continue
    elif Path("/").is_dir():
        roots.append({"label": "/", "path": "/"})
    return roots


def list_directory(directory: str | Path, mode: str = "video") -> dict[str, Any]:
    """List sub-folders and matching files in `directory`.

    `mode` controls which files are returned:
    - `"folder"`: only sub-folders (used for output/project folder pickers);
    - `"video"`: sub-folders + common video files;
    - `"json"`: sub-folders + `.json` files.

    Raises `NotADirectoryError` / `PermissionError` for invalid targets.
    """
    path = Path(directory).expanduser()
    if not path.exists():
        raise NotADirectoryError(f"Folder does not exist: {path}")
    if not path.is_dir():
        raise NotADirectoryError(f"Not a folder: {path}")

    try:
        entries = sorted(path.iterdir(), key=lambda p: p.name.lower())
    except OSError as exc:
        raise PermissionError(str(exc)) from exc

    dirs: list[dict[str, str]] = []
    files: list[dict[str, str]] = []
    allowed = VIDEO_EXTENSIONS if mode == "video" else JSON_EXTENSIONS
    for entry in entries:
        try:
            if entry.is_dir():
                dirs.append({"name": entry.name, "path": str(entry)})
            elif entry.is_file() and mode != "folder":
                if entry.suffix.lower() in allowed:
                    files.append({"name": entry.name, "path": str(entry)})
        except OSError:
            continue

    parent_path = path.parent
    parent = str(parent_path) if parent_path != path else ""
    return {
        "path": str(path),
        "parent": parent,
        "dirs": dirs,
        "files": files,
    }
