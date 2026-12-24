"""Native Windows/desktop file and folder picker dialogs via isolated subprocess.

Spawning `tkinter.filedialog` in a dedicated subprocess ensures the GUI loop
always runs on the process main thread (avoiding Streamlit ScriptRunner thread
issues) and allows picking multi-gigabyte local or NAS SMB video files directly
by path without uploading them through the browser.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

VIDEO_FILETYPES: list[tuple[str, str]] = [
    ("Video files", "*.mp4 *.mov *.mkv *.avi *.m4v *.ts *.mts"),
    ("MP4 / MOV", "*.mp4 *.mov"),
    ("All files", "*.*"),
]

JSON_FILETYPES: list[tuple[str, str]] = [
    ("Project files", "*.json"),
    ("All files", "*.*"),
]

_FILE_DIALOG_SCRIPT = r"""
import json
import sys
import tkinter as tk
from tkinter import filedialog

try:
    import ctypes
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    pass

cfg = json.loads(sys.argv[1])
root = tk.Tk()
root.withdraw()
root.attributes("-topmost", True)
root.update()

kwargs = {"title": cfg.get("title", "Select file")}
if cfg.get("initialdir"):
    kwargs["initialdir"] = cfg["initialdir"]

if cfg.get("mode") == "directory":
    selected = filedialog.askdirectory(**kwargs)
else:
    if cfg.get("filetypes"):
        kwargs["filetypes"] = [tuple(ft) for ft in cfg["filetypes"]]
    selected = filedialog.askopenfilename(**kwargs)

root.destroy()
print(json.dumps({"path": selected or ""}, ensure_ascii=False))
"""


def _resolve_initial_dir(current_path: str | Path | None) -> str:
    """Return an existing directory for the dialog to open in, or empty string."""
    if not current_path:
        return ""
    try:
        candidate = Path(str(current_path).strip())
        if candidate.is_dir():
            return str(candidate)
        if candidate.parent.is_dir():
            return str(candidate.parent)
    except OSError:
        return ""
    return ""


def _run_picker_subprocess(payload: dict, timeout: int = 300) -> str | None:
    """Execute the tkinter dialog subprocess and return the normalized path or None."""
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    proc = subprocess.run(
        [sys.executable, "-c", _FILE_DIALOG_SCRIPT, json.dumps(payload)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        err = (proc.stderr or "File dialog subprocess failed.").strip()
        raise RuntimeError(err)

    output_lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if not output_lines:
        return None

    data = json.loads(output_lines[-1])
    raw_path = str(data.get("path") or "").strip()
    if not raw_path:
        return None
    return os.path.normpath(raw_path)


def pick_video_file(
    initial_path: str | Path | None = None,
    title: str = "Select raw match video",
) -> str | None:
    """Open a native file dialog to pick a local or NAS SMB video file."""
    payload = {
        "mode": "file",
        "title": title,
        "initialdir": _resolve_initial_dir(initial_path),
        "filetypes": VIDEO_FILETYPES,
    }
    return _run_picker_subprocess(payload)


def pick_json_file(
    initial_path: str | Path | None = None,
    title: str = "Select project file",
) -> str | None:
    """Open a native dialog to pick a saved project manifest (.json)."""
    payload = {
        "mode": "file",
        "title": title,
        "initialdir": _resolve_initial_dir(initial_path),
        "filetypes": JSON_FILETYPES,
    }
    return _run_picker_subprocess(payload)


def pick_directory(
    initial_path: str | Path | None = None,
    title: str = "Select output folder",
) -> str | None:
    """Open a native folder dialog to pick a local or NAS SMB output folder."""
    payload = {
        "mode": "directory",
        "title": title,
        "initialdir": _resolve_initial_dir(initial_path),
    }
    return _run_picker_subprocess(payload)
