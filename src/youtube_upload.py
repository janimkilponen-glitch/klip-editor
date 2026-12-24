"""Optional YouTube upload for the Phase 1 full-game video (always unlisted).

This module talks to Google directly with ``requests`` (no extra dependencies):

- OAuth 2.0 "Desktop app" client flow using a temporary loopback HTTP listener
  on ``127.0.0.1:<random port>`` (no redirect URI registration required).
- Refresh-token based access-token renewal and best-effort revocation.
- Resumable upload via YouTube Data API v3 ``videos.insert`` in chunks, with
  retry/status queries and cancellation between chunks.

Every upload is sent with ``privacyStatus: "unlisted"`` ("anyone with the link
can view, but it is not public"). Client credentials and tokens are never
logged, never written to project manifests, and stored locally only through
``src.session_store`` (opt-in).
"""

from __future__ import annotations

import os
import secrets
import socketserver
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import parse_qs, urlencode, urlparse

import requests

from src.i18n import DEFAULT_LANGUAGE, t

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_REVOKE_URL = "https://oauth2.googleapis.com/revoke"
YOUTUBE_VIDEOS_URL = "https://www.googleapis.com/upload/youtube/v3/videos"
YOUTUBE_CHANNELS_URL = "https://www.googleapis.com/youtube/v3/channels"

# Minimal scopes: upload videos + read the channel name shown in the UI.
YOUTUBE_OAUTH_SCOPES: tuple[str, ...] = (
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
)

# Phase 1 uploads are always unlisted; there is deliberately no way to pass a
# different privacy status through the upload helper.
YOUTUBE_PRIVACY_STATUS = "unlisted"
YOUTUBE_CATEGORY_SPORTS = "17"
YOUTUBE_MAX_TITLE_CHARS = 100
YOUTUBE_MAX_DESCRIPTION_CHARS = 5000
DEFAULT_UPLOAD_CHUNK_SIZE = 8 * 1024 * 1024  # multiple of 256 KiB
DEFAULT_AUTH_TIMEOUT_SEC = 180.0

_VIDEO_MIME_TYPES: dict[str, str] = {
    ".mp4": "video/mp4",
    ".m4v": "video/x-m4v",
    ".mov": "video/quicktime",
    ".mkv": "video/x-matroska",
    ".webm": "video/webm",
    ".avi": "video/x-msvideo",
}


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class YouTubeError(RuntimeError):
    """Base error for YouTube OAuth/upload failures.

    ``code`` is a stable machine-readable identifier the UI maps to localized
    messages (for example ``"config"``, ``"auth_denied"``, ``"auth_expired"``,
    ``"quota"``, ``"cancelled"`` or ``"api"``).
    """

    def __init__(self, message: str, *, code: str = "api") -> None:
        super().__init__(message)
        self.code = code


class YouTubeConfigError(YouTubeError):
    """OAuth client credentials are missing or incomplete."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="config")


class YouTubeAuthError(YouTubeError):
    """Google sign-in or access-token problem."""

    def __init__(self, message: str, *, code: str = "auth_failed") -> None:
        super().__init__(message, code=code)


class YouTubeCancelledError(YouTubeError):
    """The upload was cancelled before YouTube confirmed the video."""

    def __init__(self, message: str = "Upload cancelled.") -> None:
        super().__init__(message, code="cancelled")


# ---------------------------------------------------------------------------
# OAuth client credentials
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OAuthClient:
    """Google OAuth client ID + secret for a Desktop app client."""

    client_id: str
    client_secret: str


def resolve_oauth_client(
    client_id: str = "",
    client_secret: str = "",
    environ: Mapping[str, str] | None = None,
) -> OAuthClient:
    """Return the OAuth client, preferring UI values and falling back to env.

    ``YOUTUBE_CLIENT_ID`` / ``YOUTUBE_CLIENT_SECRET`` are used when the
    corresponding UI field is empty.
    """
    env = os.environ if environ is None else environ
    cid = str(client_id or "").strip() or str(env.get("YOUTUBE_CLIENT_ID") or "").strip()
    secret = str(client_secret or "").strip() or str(
        env.get("YOUTUBE_CLIENT_SECRET") or ""
    ).strip()
    if not cid or not secret:
        raise YouTubeConfigError(
            "YouTube OAuth client credentials are missing. Enter the Client ID and "
            "Client Secret (or set YOUTUBE_CLIENT_ID and YOUTUBE_CLIENT_SECRET)."
        )
    return OAuthClient(client_id=cid, client_secret=secret)


def has_oauth_credentials(
    client_id: str = "",
    client_secret: str = "",
    environ: Mapping[str, str] | None = None,
) -> bool:
    """Return True when both client ID and secret are available."""
    try:
        resolve_oauth_client(client_id, client_secret, environ)
    except YouTubeConfigError:
        return False
    return True


def build_auth_url(client: OAuthClient, redirect_uri: str, state: str) -> str:
    """Build the Google OAuth consent URL for the installed-app loopback flow."""
    params = {
        "client_id": client.client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": " ".join(YOUTUBE_OAUTH_SCOPES),
        "access_type": "offline",
        "prompt": "consent",
        "state": state,
    }
    return f"{GOOGLE_AUTH_URL}?{urlencode(params)}"


# ---------------------------------------------------------------------------
# Google HTTP response helpers
# ---------------------------------------------------------------------------


def _header(response: Any, name: str) -> str:
    headers = getattr(response, "headers", None) or {}
    value = headers.get(name)
    if value is None:
        value = headers.get(name.lower())
    if value is None:
        for key, candidate in getattr(headers, "items", lambda: [])():
            if str(key).lower() == name.lower():
                value = candidate
                break
    return str(value or "")


def _status_code(response: Any) -> int:
    try:
        return int(getattr(response, "status_code", 0) or 0)
    except (TypeError, ValueError):
        return 0


def _safe_json(response: Any) -> dict[str, Any]:
    try:
        payload = response.json()
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _parse_google_error(response: Any) -> tuple[str, str]:
    """Extract ``(reason, message)`` from a Google API error response."""
    payload = _safe_json(response)
    err = payload.get("error")
    if isinstance(err, dict):
        message = str(err.get("message") or "")
        reason = str(err.get("status") or "")
        errors = err.get("errors") or []
        if isinstance(errors, list) and errors and isinstance(errors[0], Mapping):
            reason = str(errors[0].get("reason") or reason)
        return reason, message
    if isinstance(err, str):
        return err, str(payload.get("error_description") or payload.get("error_message") or "")
    text = str(getattr(response, "text", "") or "")[:200]
    return "", text


def _raise_for_google_response(response: Any, prefix: str) -> None:
    """Raise a mapped ``YouTubeError`` for a non-success Google response."""
    status = _status_code(response)
    reason, message = _parse_google_error(response)
    detail = message or str(getattr(response, "text", "") or "")[:200] or "Unknown error"
    suffix = f" (HTTP {status}{', ' + reason if reason else ''})"
    if status == 401:
        raise YouTubeAuthError(
            f"{prefix}{suffix}: {detail}",
            code="auth_expired",
        )
    if reason in {
        "invalid_grant",
        "invalid_client",
        "unauthorized_client",
        "redirect_uri_mismatch",
        "invalid_request",
    }:
        raise YouTubeAuthError(f"{prefix}{suffix}: {detail}", code="auth_failed")
    if reason in {
        "quotaExceeded",
        "dailyLimitExceeded",
        "uploadLimitExceeded",
        "rateLimitExceeded",
        "userRateLimitExceeded",
    }:
        raise YouTubeError(f"{prefix}{suffix}: {detail}", code="quota")
    raise YouTubeError(f"{prefix}{suffix}: {detail}", code="api")


# ---------------------------------------------------------------------------
# Token endpoints
# ---------------------------------------------------------------------------


def exchange_code_for_tokens(
    client: OAuthClient,
    code: str,
    redirect_uri: str,
    *,
    http: Any = requests,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Exchange an authorization code for access + refresh tokens."""
    payload = {
        "code": str(code or "").strip(),
        "client_id": client.client_id,
        "client_secret": client.client_secret,
        "redirect_uri": redirect_uri,
        "grant_type": "authorization_code",
    }
    try:
        response = http.post(GOOGLE_TOKEN_URL, data=payload, timeout=timeout)
    except requests.RequestException as exc:
        raise YouTubeAuthError(
            f"Could not reach Google sign-in: {exc}", code="network"
        ) from exc
    if _status_code(response) != 200:
        _raise_for_google_response(response, "Google sign-in failed")
    data = _safe_json(response)
    access_token = str(data.get("access_token") or "").strip()
    if not access_token:
        raise YouTubeAuthError(
            "Google did not return an access token.", code="auth_failed"
        )
    try:
        expires_in = float(data.get("expires_in") or 3600)
    except (TypeError, ValueError):
        expires_in = 3600.0
    return {
        "access_token": access_token,
        "refresh_token": str(data.get("refresh_token") or "").strip(),
        "expires_in": expires_in,
        "scope": str(data.get("scope") or ""),
        "token_type": str(data.get("token_type") or "Bearer"),
    }


def refresh_access_token(
    client: OAuthClient,
    refresh_token: str,
    *,
    http: Any = requests,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Use a refresh token to obtain a fresh access token."""
    refresh = str(refresh_token or "").strip()
    if not refresh:
        raise YouTubeAuthError(
            "The YouTube connection has expired. Please connect again.",
            code="auth_expired",
        )
    payload = {
        "client_id": client.client_id,
        "client_secret": client.client_secret,
        "refresh_token": refresh,
        "grant_type": "refresh_token",
    }
    try:
        response = http.post(GOOGLE_TOKEN_URL, data=payload, timeout=timeout)
    except requests.RequestException as exc:
        raise YouTubeAuthError(
            f"Could not reach Google sign-in: {exc}", code="network"
        ) from exc
    if _status_code(response) != 200:
        reason, _ = _parse_google_error(response)
        if reason in {"invalid_grant", "unauthorized_client", "invalid_client"}:
            raise YouTubeAuthError(
                "The YouTube connection has expired or was revoked. Please connect again.",
                code="auth_expired",
            )
        _raise_for_google_response(response, "Could not refresh YouTube sign-in")
    data = _safe_json(response)
    access_token = str(data.get("access_token") or "").strip()
    if not access_token:
        raise YouTubeAuthError(
            "Google did not return an access token.", code="auth_failed"
        )
    try:
        expires_in = float(data.get("expires_in") or 3600)
    except (TypeError, ValueError):
        expires_in = 3600.0
    return {
        "access_token": access_token,
        "refresh_token": str(data.get("refresh_token") or "").strip(),
        "expires_in": expires_in,
        "scope": str(data.get("scope") or ""),
    }


def ensure_valid_access_token(
    auth: Mapping[str, Any] | None,
    client: OAuthClient,
    *,
    http: Any = requests,
    now: float | None = None,
    timeout: float = 30.0,
    leeway: float = 60.0,
) -> dict[str, Any]:
    """Return an auth dict with a usable access token, refreshing if needed."""
    if not isinstance(auth, Mapping):
        raise YouTubeAuthError("Not connected to YouTube.", code="auth_expired")
    current: dict[str, Any] = dict(auth)
    access_token = str(current.get("access_token") or "").strip()
    try:
        expires_at = float(current.get("expires_at") or 0.0)
    except (TypeError, ValueError):
        expires_at = 0.0
    now_ts = time.time() if now is None else float(now)
    if access_token and expires_at - float(leeway) > now_ts:
        return current
    refresh_token = str(current.get("refresh_token") or "").strip()
    if not refresh_token:
        raise YouTubeAuthError(
            "The YouTube connection has expired. Please connect again.",
            code="auth_expired",
        )
    tokens = refresh_access_token(client, refresh_token, http=http, timeout=timeout)
    current["access_token"] = tokens["access_token"]
    current["expires_at"] = now_ts + float(tokens.get("expires_in") or 3600)
    if tokens.get("scope"):
        current["scope"] = tokens["scope"]
    if tokens.get("refresh_token"):
        current["refresh_token"] = tokens["refresh_token"]
    return current


def revoke_token(
    token: str, *, http: Any = requests, timeout: float = 10.0
) -> bool:
    """Best-effort revocation of a Google OAuth token; never raises."""
    value = str(token or "").strip()
    if not value:
        return False
    try:
        response = http.post(GOOGLE_REVOKE_URL, data={"token": value}, timeout=timeout)
    except Exception:
        return False
    return _status_code(response) == 200


def fetch_channel_info(
    access_token: str, *, http: Any = requests, timeout: float = 15.0
) -> dict[str, str]:
    """Return ``{"id", "title"}`` for the authorized channel (empty if none)."""
    headers = {"Authorization": f"Bearer {access_token}"}
    try:
        response = http.get(
            YOUTUBE_CHANNELS_URL,
            params={"part": "snippet", "mine": "true"},
            headers=headers,
            timeout=timeout,
        )
    except requests.RequestException as exc:
        raise YouTubeError(f"Could not load the YouTube channel: {exc}", code="network") from exc
    if _status_code(response) != 200:
        _raise_for_google_response(response, "Could not load the YouTube channel")
    items = _safe_json(response).get("items") or []
    if not isinstance(items, list) or not items or not isinstance(items[0], Mapping):
        return {}
    snippet = items[0].get("snippet") or {}
    return {
        "id": str(items[0].get("id") or ""),
        "title": str(snippet.get("title") or "") if isinstance(snippet, Mapping) else "",
    }


# ---------------------------------------------------------------------------
# Loopback OAuth flow (Desktop app clients)
# ---------------------------------------------------------------------------


class _OAuthCallbackServer(HTTPServer):
    allow_reuse_address = True
    oauth_result: dict[str, str] | None = None

    def server_bind(self) -> None:
        # Avoid the slow reverse-DNS lookup performed by HTTPServer.server_bind.
        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name = str(host)
        self.server_port = int(port)


class _OAuthCallbackHandler(BaseHTTPRequestHandler):
    server: _OAuthCallbackServer

    def do_GET(self) -> None:  # noqa: N802 (http.server naming)
        parsed = urlparse(self.path)
        params = parse_qs(parsed.query, keep_blank_values=True)
        if parsed.path not in ("/", "") or not ("code" in params or "error" in params):
            body = b"Not found"
            self.send_response(404)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            return

        result = {key: (values[0] if values else "") for key, values in params.items()}
        if self.server.oauth_result is None:
            self.server.oauth_result = result
        ok = "error" not in result and bool(result.get("code"))
        if ok:
            message = (
                "YouTube connection complete. You can close this window and "
                "return to the Klip Editor."
            )
        else:
            message = (
                "Google sign-in was not completed. You can close this window and "
                "return to the Klip Editor to try again."
            )
        body = (
            "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            "<title>Klip Editor – YouTube</title></head>"
            "<body style='font-family:system-ui,sans-serif;padding:2rem;max-width:40rem'>"
            f"<h2>{'Connected' if ok else 'Sign-in not completed'}</h2>"
            f"<p>{message}</p></body></html>"
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        """Keep the local OAuth callback quiet (never log query params/codes)."""


class LoopbackAuthSession:
    """A pending loopback OAuth flow bound to an ephemeral localhost port."""

    def __init__(
        self,
        client: OAuthClient,
        *,
        timeout: float = DEFAULT_AUTH_TIMEOUT_SEC,
    ) -> None:
        self.client = client
        self.timeout = float(timeout)
        self.state = secrets.token_urlsafe(24)
        self._server = _OAuthCallbackServer(("127.0.0.1", 0), _OAuthCallbackHandler)
        port = int(self._server.server_address[1])
        self.redirect_uri = f"http://127.0.0.1:{port}/"
        self.auth_url = build_auth_url(client, self.redirect_uri, self.state)
        self._deadline = time.monotonic() + self.timeout
        self._closed = False
        self._code: str | None = None

    @property
    def port(self) -> int:
        return int(self._server.server_address[1])

    def remaining(self) -> float:
        """Seconds left before the flow times out."""
        return max(0.0, self._deadline - time.monotonic())

    def wait_for_code(self, timeout: float | None = None) -> str:
        """Block until Google redirects to the loopback listener, then return code.

        Raises ``YouTubeAuthError`` with codes ``auth_timeout``, ``auth_denied``,
        ``auth_state`` or ``auth_failed``. Never logs the authorization code.
        """
        if self._code is not None:
            return self._code
        if timeout is None:
            deadline = self._deadline
        else:
            deadline = min(self._deadline, time.monotonic() + max(0.0, float(timeout)))
        while True:
            result = self._server.oauth_result
            if result is not None:
                self._server.oauth_result = None
                if "error" in result:
                    if result.get("error") == "access_denied":
                        raise YouTubeAuthError(
                            "Google sign-in was cancelled.", code="auth_denied"
                        )
                    raise YouTubeAuthError(
                        f"Google sign-in failed: {result.get('error')}",
                        code="auth_failed",
                    )
                if result.get("state") != self.state:
                    raise YouTubeAuthError(
                        "Google sign-in response did not match this request. "
                        "Please try again.",
                        code="auth_state",
                    )
                code = str(result.get("code") or "").strip()
                if not code:
                    raise YouTubeAuthError(
                        "Google did not return an authorization code.",
                        code="auth_failed",
                    )
                self._code = code
                return code
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise YouTubeAuthError(
                    "Timed out waiting for Google sign-in. Please try again.",
                    code="auth_timeout",
                )
            self._server.timeout = max(0.05, min(0.5, remaining))
            self._server.handle_request()

    def close(self) -> None:
        """Shut down and release the loopback listener (idempotent)."""
        if self._closed:
            return
        self._closed = True
        try:
            self._server.server_close()
        except OSError:
            pass


def start_loopback_auth_session(
    client: OAuthClient, *, timeout: float = DEFAULT_AUTH_TIMEOUT_SEC
) -> LoopbackAuthSession:
    """Create a loopback OAuth session (opens no browser itself)."""
    return LoopbackAuthSession(client, timeout=timeout)


# ---------------------------------------------------------------------------
# Metadata helpers
# ---------------------------------------------------------------------------


def metadata_errors(title: str, description: str) -> list[str]:
    """Return validation error codes for YouTube video title/description."""
    errors: list[str] = []
    clean_title = str(title or "").strip()
    desc = str(description or "")
    if not clean_title:
        errors.append("title_empty")
    elif len(clean_title) > YOUTUBE_MAX_TITLE_CHARS:
        errors.append("title_too_long")
    if "<" in clean_title or ">" in clean_title:
        errors.append("title_angle_brackets")
    if len(desc) > YOUTUBE_MAX_DESCRIPTION_CHARS:
        errors.append("description_too_long")
    if "<" in desc or ">" in desc:
        errors.append("description_angle_brackets")
    return errors


def _truncate_text(text: str, limit: int) -> str:
    """Trim ``text`` to at most ``limit`` characters, preferring line breaks."""
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    cut = text[: max(0, limit - 1)]
    last_newline = cut.rfind("\n")
    if last_newline > 0:
        cut = cut[:last_newline]
    return cut.rstrip() + "…"


def default_youtube_title(
    match_info: Mapping[str, Any] | None,
    fallback_stem: str = "",
    language: str = DEFAULT_LANGUAGE,
) -> str:
    """Build the default unlisted-upload title from match info or filename."""
    info = match_info if isinstance(match_info, Mapping) else {}
    home = str(info.get("home_team") or "").strip()
    away = str(info.get("away_team") or "").strip()
    if home and away:
        base = f"{home} – {away}"
    elif home or away:
        base = home or away
    else:
        base = ""
    if base:
        title = f"{base}{t('yt_default_title_suffix', language)}"
    else:
        cleaned = " ".join(str(fallback_stem or "").replace("_", " ").split())
        title = cleaned or t("yt_default_title_fallback", language)
    title = " ".join(title.split())
    if len(title) > YOUTUBE_MAX_TITLE_CHARS:
        title = title[: YOUTUBE_MAX_TITLE_CHARS - 1].rstrip() + "…"
    return title


def default_youtube_description(
    match_info: Mapping[str, Any] | None,
    chapters: str,
    language: str = DEFAULT_LANGUAGE,
) -> str:
    """Build the default description: match summary followed by YouTube chapters."""
    info = match_info if isinstance(match_info, Mapping) else {}
    lines: list[str] = []
    home = str(info.get("home_team") or "").strip()
    away = str(info.get("away_team") or "").strip()
    if home and away:
        header = f"{home} – {away}"
        home_score = str(info.get("home_score") if info.get("home_score") is not None else "").strip()
        away_score = str(info.get("away_score") if info.get("away_score") is not None else "").strip()
        if home_score != "" and away_score != "":
            header += f" ({home_score}–{away_score})"
        lines.append(header)
    elif home or away:
        lines.append(home or away)
    venue = str(info.get("venue") or "").strip()
    if venue:
        lines.append(t("yt_description_venue", language, venue=venue))
    date_txt = str(info.get("date") or "").strip()
    if not date_txt:
        # Match info from the scraper stores an ISO local start time; show it
        # as a readable "YYYY-MM-DD HH:MM" instead of the raw "T...:00" form.
        raw_start = str(info.get("start_time_local") or "").strip()
        if "T" in raw_start:
            day_part, _, clock_part = raw_start.partition("T")
            hhmm = clock_part[:5]
            date_txt = f"{day_part} {hhmm}".strip() if hhmm else day_part.strip()
        else:
            date_txt = raw_start
    if date_txt:
        lines.append(t("yt_description_date", language, date=date_txt))
    competition = str(info.get("competition") or "").strip()
    if competition:
        lines.append(
            t("yt_description_competition", language, competition=competition)
        )
    chapter_text = str(chapters or "").strip()
    if chapter_text:
        if lines:
            lines.append("")
        lines.append(chapter_text)
    description = "\n".join(lines).strip()
    if len(description) > YOUTUBE_MAX_DESCRIPTION_CHARS:
        description = _truncate_text(description, YOUTUBE_MAX_DESCRIPTION_CHARS)
    return description


# ---------------------------------------------------------------------------
# Resumable upload
# ---------------------------------------------------------------------------


def _guess_mime_type(path: Path) -> str:
    return _VIDEO_MIME_TYPES.get(path.suffix.lower(), "video/mp4")


def _parse_range_end(range_header: str) -> int | None:
    """Parse ``bytes=0-1023`` and return the last received byte (1023)."""
    raw = str(range_header or "").strip()
    if not raw.lower().startswith("bytes="):
        return None
    token = raw.split("=", 1)[1].split(",", 1)[0].strip()
    if "-" not in token:
        return None
    start_txt, end_txt = token.split("-", 1)
    try:
        start = int(start_txt)
        end = int(end_txt)
    except ValueError:
        return None
    if start < 0 or end < start:
        return None
    return end


def _interruptible_sleep(
    sleep: Callable[[float], None], seconds: float, cancel_event: threading.Event | None
) -> None:
    """Sleep in small steps so cancellation is honored during retry backoff."""
    remaining = max(0.0, float(seconds))
    while remaining > 0:
        if cancel_event is not None and cancel_event.is_set():
            return
        step = min(0.25, remaining)
        sleep(step)
        remaining -= step


def _check_cancelled(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise YouTubeCancelledError()


def _query_upload_status(
    session_uri: str,
    total_bytes: int,
    access_token: str,
    mime_type: str,
    http: Any,
    timeout: float,
) -> tuple[int | None, Any]:
    """Ask the resumable session how many bytes YouTube already received."""
    headers = {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": mime_type,
        "Content-Range": f"bytes */{total_bytes}",
    }
    try:
        response = http.put(
            session_uri,
            headers=headers,
            data=b"",
            timeout=timeout,
            allow_redirects=False,
        )
    except requests.RequestException:
        return None, None
    return _status_code(response), response


def _finished_upload_result(
    response: Any,
    title: str,
    language: str,
    progress_callback: Callable[[float, str], None] | None,
) -> dict[str, Any]:
    payload = _safe_json(response)
    video_id = str(payload.get("id") or "").strip()
    if not video_id:
        raise YouTubeError(
            "YouTube finished the upload without returning a video ID.",
            code="api",
        )
    if progress_callback is not None:
        progress_callback(1.0, t("yt_progress_done", language))
    return {
        "video_id": video_id,
        "url": f"https://youtu.be/{video_id}",
        "studio_url": f"https://studio.youtube.com/video/{video_id}/edit",
        "privacy_status": YOUTUBE_PRIVACY_STATUS,
        "title": title,
    }


def upload_video_youtube(
    video_path: str | Path,
    title: str,
    description: str,
    access_token: str,
    *,
    category_id: str = YOUTUBE_CATEGORY_SPORTS,
    tags: Sequence[str] | None = None,
    progress_callback: Callable[[float, str], None] | None = None,
    cancel_event: threading.Event | None = None,
    language: str = DEFAULT_LANGUAGE,
    chunk_size: int = DEFAULT_UPLOAD_CHUNK_SIZE,
    http: Any = requests,
    timeout: float = 120.0,
    max_retries: int = 3,
    retry_backoff: float = 2.0,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Upload ``video_path`` to YouTube as an **unlisted** video (resumable).

    Returns ``{"video_id", "url", "studio_url", "privacy_status", "title"}``.
    Raises ``YouTubeCancelledError`` when ``cancel_event`` is set between
    chunks, ``YouTubeAuthError`` (code ``auth_expired``) when Google rejects the
    token, and ``YouTubeError`` for metadata, quota, network or API failures.
    """
    path = Path(video_path)
    if not path.is_file():
        raise YouTubeError(f"Video file not found: {path}", code="file_missing")
    total_bytes = path.stat().st_size
    if total_bytes <= 0:
        raise YouTubeError(f"Video file is empty: {path}", code="file_missing")

    clean_title = str(title or "").strip()
    clean_description = str(description or "")
    errors = metadata_errors(clean_title, clean_description)
    if errors:
        raise YouTubeError(
            "Invalid YouTube metadata: " + ", ".join(errors), code="invalid_metadata"
        )
    token = str(access_token or "").strip()
    if not token:
        raise YouTubeAuthError("Missing YouTube access token.", code="auth_expired")
    try:
        chunk_bytes = int(chunk_size)
    except (TypeError, ValueError):
        chunk_bytes = DEFAULT_UPLOAD_CHUNK_SIZE
    if chunk_bytes <= 0:
        chunk_bytes = DEFAULT_UPLOAD_CHUNK_SIZE
    mime_type = _guess_mime_type(path)

    _check_cancelled(cancel_event)
    if progress_callback is not None:
        progress_callback(0.0, t("yt_progress_preparing", language))

    snippet: dict[str, Any] = {
        "title": clean_title,
        "description": clean_description,
        "categoryId": str(category_id or YOUTUBE_CATEGORY_SPORTS),
    }
    clean_tags = [str(tag).strip() for tag in (tags or []) if str(tag).strip()]
    if clean_tags:
        snippet["tags"] = clean_tags
    body = {
        "snippet": snippet,
        "status": {
            "privacyStatus": YOUTUBE_PRIVACY_STATUS,
            "selfDeclaredMadeForKids": False,
        },
    }

    init_headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json; charset=UTF-8",
        "X-Upload-Content-Length": str(total_bytes),
        "X-Upload-Content-Type": mime_type,
    }
    try:
        init_response = http.post(
            YOUTUBE_VIDEOS_URL,
            params={"uploadType": "resumable", "part": "snippet,status"},
            headers=init_headers,
            json=body,
            timeout=timeout,
        )
    except requests.RequestException as exc:
        raise YouTubeError(
            f"Could not reach YouTube: {exc}", code="network"
        ) from exc
    if _status_code(init_response) not in (200, 201):
        _raise_for_google_response(init_response, "Could not start the YouTube upload")
    session_uri = _header(init_response, "Location")
    if not session_uri:
        raise YouTubeError(
            "YouTube did not return a resumable upload URL.", code="api"
        )

    total_mb = total_bytes / (1024 * 1024)
    offset = 0
    with path.open("rb") as handle:
        while offset < total_bytes:
            _check_cancelled(cancel_event)
            handle.seek(offset)
            chunk = handle.read(chunk_bytes)
            if not chunk:
                raise YouTubeError(
                    "Unexpected end of file during YouTube upload.",
                    code="file_missing",
                )
            end = offset + len(chunk) - 1
            chunk_headers = {
                "Authorization": f"Bearer {token}",
                "Content-Type": mime_type,
                "Content-Range": f"bytes {offset}-{end}/{total_bytes}",
            }
            chunk_sent = False
            last_error = ""
            for attempt in range(max_retries + 1):
                _check_cancelled(cancel_event)
                if attempt > 0:
                    _interruptible_sleep(
                        sleep, retry_backoff * (2 ** (attempt - 1)), cancel_event
                    )
                    _check_cancelled(cancel_event)
                    status_code, status_res = _query_upload_status(
                        session_uri, total_bytes, token, mime_type, http, timeout
                    )
                    if status_code in (200, 201):
                        return _finished_upload_result(
                            status_res, clean_title, language, progress_callback
                        )
                    if status_code == 308:
                        range_end = _parse_range_end(_header(status_res, "Range"))
                        offset = range_end + 1 if range_end is not None else 0
                        offset = max(0, min(offset, total_bytes))
                        break
                    if status_code in (401,):
                        raise YouTubeAuthError(
                            "YouTube rejected the sign-in token. Please reconnect to YouTube.",
                            code="auth_expired",
                        )
                    if status_code in (404, 410):
                        raise YouTubeError(
                            "The YouTube upload session expired. Please try uploading again.",
                            code="upload_session_expired",
                        )
                    # Unknown/transient status: fall through and resend this chunk.
                try:
                    response = http.put(
                        session_uri,
                        headers=chunk_headers,
                        data=chunk,
                        timeout=timeout,
                        allow_redirects=False,
                    )
                except requests.RequestException as exc:
                    last_error = str(exc) or exc.__class__.__name__
                    continue
                status_code = _status_code(response)
                if status_code in (200, 201):
                    return _finished_upload_result(
                        response, clean_title, language, progress_callback
                    )
                if status_code == 308:
                    range_end = _parse_range_end(_header(response, "Range"))
                    offset = range_end + 1 if range_end is not None else end + 1
                    offset = max(0, min(offset, total_bytes))
                    if progress_callback is not None:
                        percent = int((offset / total_bytes) * 100)
                        progress_callback(
                            min(1.0, offset / total_bytes),
                            t(
                                "yt_progress_uploading",
                                language,
                                percent=percent,
                                uploaded_mb=f"{offset / (1024 * 1024):.1f}",
                                total_mb=f"{total_mb:.1f}",
                            ),
                        )
                    chunk_sent = True
                    break
                if status_code == 401:
                    raise YouTubeAuthError(
                        "YouTube rejected the sign-in token. Please reconnect to YouTube.",
                        code="auth_expired",
                    )
                if status_code in (500, 502, 503, 504):
                    last_error = f"HTTP {status_code}"
                    continue
                _raise_for_google_response(response, "YouTube upload failed")
            else:
                detail = last_error or "server error"
                raise YouTubeError(
                    f"YouTube upload failed after {max_retries + 1} attempts ({detail}).",
                    code="network",
                )
            if not chunk_sent:
                # Offset moved after a status query; loop around and resend from it.
                continue

    raise YouTubeError(
        "YouTube did not confirm the upload. Check YouTube Studio before uploading again.",
        code="api",
    )
