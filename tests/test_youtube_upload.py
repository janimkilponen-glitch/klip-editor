"""Tests for the optional Phase 1 unlisted YouTube upload."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest
import requests

from src import session_store
from src import youtube_upload as yt
from src.i18n import TRANSLATIONS, t
from src.youtube_upload import (
    GOOGLE_TOKEN_URL,
    LoopbackAuthSession,
    OAuthClient,
    YOUTUBE_OAUTH_SCOPES,
    YOUTUBE_VIDEOS_URL,
    YouTubeAuthError,
    YouTubeCancelledError,
    YouTubeConfigError,
    YouTubeError,
    build_auth_url,
    default_youtube_description,
    default_youtube_title,
    ensure_valid_access_token,
    exchange_code_for_tokens,
    fetch_channel_info,
    has_oauth_credentials,
    metadata_errors,
    refresh_access_token,
    resolve_oauth_client,
    revoke_token,
    start_loopback_auth_session,
    upload_video_youtube,
)

APP_FILE = str(Path(__file__).resolve().parent.parent / "app.py")
CLIENT = OAuthClient(client_id="client-id-123", client_secret="client-secret-456")


# ---------------------------------------------------------------------------
# Helpers / fakes
# ---------------------------------------------------------------------------


class FakeResponse:
    def __init__(
        self,
        status_code: int = 200,
        json_data: Any = None,
        headers: dict[str, str] | None = None,
        text: str = "",
    ) -> None:
        self.status_code = status_code
        self._json_data = json_data
        self.headers = headers or {}
        self.text = text

    def json(self) -> Any:
        if self._json_data is None:
            raise ValueError("no JSON body")
        return self._json_data


class FakeHttp:
    """Scripted stand-in for the ``requests`` module used by the uploader."""

    def __init__(
        self,
        *,
        post: list[Any] | None = None,
        put: list[Any] | None = None,
        get: list[Any] | None = None,
    ) -> None:
        self.calls: list[dict[str, Any]] = []
        self._queues: dict[str, deque[Any]] = {
            "post": deque(post or []),
            "put": deque(put or []),
            "get": deque(get or []),
        }

    def _next(self, method: str, url: str, kwargs: dict[str, Any]) -> Any:
        self.calls.append({"method": method, "url": url, **kwargs})
        queue = self._queues[method]
        if not queue:
            raise AssertionError(f"Unexpected {method.upper()} call to {url}")
        item = queue.popleft()
        if isinstance(item, BaseException):
            raise item
        if callable(item):
            return item(url, kwargs)
        return item

    def post(self, url: str, **kwargs: Any) -> Any:
        return self._next("post", url, kwargs)

    def put(self, url: str, **kwargs: Any) -> Any:
        return self._next("put", url, kwargs)

    def get(self, url: str, **kwargs: Any) -> Any:
        return self._next("get", url, kwargs)


def _init_response(session_uri: str = "https://upload.example/session/1") -> FakeResponse:
    return FakeResponse(200, headers={"Location": session_uri})


def _done_response(video_id: str = "vid123") -> FakeResponse:
    return FakeResponse(200, json_data={"id": video_id})


def _incomplete(range_header: str | None = None) -> FakeResponse:
    headers = {"Range": range_header} if range_header else {}
    return FakeResponse(308, headers=headers)


def _upload_kwargs(http: FakeHttp, **overrides: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "http": http,
        "sleep": lambda _seconds: None,
        "retry_backoff": 0.01,
        "timeout": 5.0,
    }
    kwargs.update(overrides)
    return kwargs


def _make_video(tmp_path: Path, content: bytes = b"0123456789") -> Path:
    path = tmp_path / "full_game.mp4"
    path.write_bytes(content)
    return path


# ---------------------------------------------------------------------------
# Credentials + OAuth URL
# ---------------------------------------------------------------------------


def test_resolve_oauth_client_prefers_ui_then_env() -> None:
    env = {"YOUTUBE_CLIENT_ID": "env-id", "YOUTUBE_CLIENT_SECRET": "env-secret"}
    assert resolve_oauth_client("ui-id", "ui-secret", environ=env) == OAuthClient(
        "ui-id", "ui-secret"
    )
    assert resolve_oauth_client("", "", environ=env) == OAuthClient(
        "env-id", "env-secret"
    )
    assert resolve_oauth_client("ui-id", "", environ=env) == OAuthClient(
        "ui-id", "env-secret"
    )
    assert has_oauth_credentials("", "", environ=env) is True
    assert has_oauth_credentials("", "", environ={}) is False

    with pytest.raises(YouTubeConfigError) as exc_info:
        resolve_oauth_client("only-id", "", environ={})
    assert exc_info.value.code == "config"
    assert "YOUTUBE_CLIENT_ID" in str(exc_info.value)


def test_build_auth_url_contains_required_offline_params() -> None:
    url = build_auth_url(CLIENT, "http://127.0.0.1:5555/", "state-xyz")
    assert url.startswith(yt.GOOGLE_AUTH_URL + "?")
    assert "client_id=client-id-123" in url
    assert "response_type=code" in url
    assert "access_type=offline" in url
    assert "prompt=consent" in url
    assert "state=state-xyz" in url
    assert "redirect_uri=http%3A%2F%2F127.0.0.1%3A5555%2F" in url
    for scope in YOUTUBE_OAUTH_SCOPES:
        assert scope.replace(":", "%3A").replace("/", "%2F") in url


# ---------------------------------------------------------------------------
# Loopback OAuth session (real localhost listener)
# ---------------------------------------------------------------------------


def test_loopback_session_receives_code_and_ignores_stray_requests() -> None:
    session = start_loopback_auth_session(CLIENT, timeout=10.0)
    try:
        assert session.redirect_uri == f"http://127.0.0.1:{session.port}/"
        assert session.state in session.auth_url
        result: dict[str, Any] = {}

        def waiter() -> None:
            try:
                result["code"] = session.wait_for_code(timeout=5.0)
            except BaseException as exc:  # pragma: no cover - surfaced below
                result["error"] = exc

        thread = threading.Thread(target=waiter, daemon=True)
        thread.start()
        time.sleep(0.1)
        # A stray favicon request is answered with 404 and does not end the wait.
        with pytest.raises(urllib.error.HTTPError) as http_err:
            urllib.request.urlopen(
                session.redirect_uri + "favicon.ico", timeout=5
            ).read()
        assert http_err.value.code == 404
        with urllib.request.urlopen(
            session.redirect_uri + f"?code=auth-code-1&state={session.state}",
            timeout=5,
        ) as response:
            body = response.read().decode("utf-8")
        assert response.status == 200
        assert "YouTube connection complete" in body
        thread.join(timeout=5.0)
        assert result.get("code") == "auth-code-1"
        # Repeated calls return the captured code without waiting again.
        assert session.wait_for_code(timeout=0.1) == "auth-code-1"
    finally:
        session.close()
        session.close()  # idempotent


def test_loopback_session_state_mismatch_is_rejected() -> None:
    session = start_loopback_auth_session(CLIENT, timeout=5.0)
    try:
        session._server.oauth_result = {  # noqa: SLF001 - direct protocol simulation
            "code": "abc",
            "state": "wrong-state",
        }
        with pytest.raises(YouTubeAuthError) as exc_info:
            session.wait_for_code(timeout=1.0)
        assert exc_info.value.code == "auth_state"
    finally:
        session.close()


def test_loopback_session_access_denied_and_timeout() -> None:
    session = start_loopback_auth_session(CLIENT, timeout=5.0)
    try:
        session._server.oauth_result = {"error": "access_denied"}  # noqa: SLF001
        with pytest.raises(YouTubeAuthError) as exc_info:
            session.wait_for_code(timeout=1.0)
        assert exc_info.value.code == "auth_denied"
    finally:
        session.close()

    short = LoopbackAuthSession(CLIENT, timeout=0.15)
    try:
        with pytest.raises(YouTubeAuthError) as exc_info:
            short.wait_for_code()
        assert exc_info.value.code == "auth_timeout"
        assert short.remaining() == 0.0
    finally:
        short.close()


# ---------------------------------------------------------------------------
# Token exchange / refresh / channel / revoke
# ---------------------------------------------------------------------------


def test_exchange_code_for_tokens_posts_expected_form() -> None:
    http = FakeHttp(
        post=[
            FakeResponse(
                200,
                json_data={
                    "access_token": "access-1",
                    "refresh_token": "refresh-1",
                    "expires_in": 3600,
                    "scope": " ".join(YOUTUBE_OAUTH_SCOPES),
                    "token_type": "Bearer",
                },
            )
        ]
    )
    tokens = exchange_code_for_tokens(
        CLIENT, "the-code", "http://127.0.0.1:9999/", http=http
    )
    assert tokens["access_token"] == "access-1"
    assert tokens["refresh_token"] == "refresh-1"
    assert tokens["expires_in"] == 3600.0
    call = http.calls[0]
    assert call["url"] == GOOGLE_TOKEN_URL
    assert call["data"] == {
        "code": "the-code",
        "client_id": "client-id-123",
        "client_secret": "client-secret-456",
        "redirect_uri": "http://127.0.0.1:9999/",
        "grant_type": "authorization_code",
    }


def test_exchange_code_for_tokens_errors() -> None:
    http = FakeHttp(
        post=[
            FakeResponse(
                400,
                json_data={
                    "error": "invalid_grant",
                    "error_description": "Bad code",
                },
            )
        ]
    )
    with pytest.raises(YouTubeAuthError) as exc_info:
        exchange_code_for_tokens(CLIENT, "bad", "http://127.0.0.1:1/", http=http)
    assert exc_info.value.code == "auth_failed"
    assert "Bad code" in str(exc_info.value)

    http_no_token = FakeHttp(post=[FakeResponse(200, json_data={"scope": "x"})])
    with pytest.raises(YouTubeAuthError) as exc_info:
        exchange_code_for_tokens(CLIENT, "c", "http://127.0.0.1:1/", http=http_no_token)
    assert exc_info.value.code == "auth_failed"

    http_net = FakeHttp(post=[requests.ConnectionError("offline")])
    with pytest.raises(YouTubeAuthError) as exc_info:
        exchange_code_for_tokens(CLIENT, "c", "http://127.0.0.1:1/", http=http_net)
    assert exc_info.value.code == "network"


def test_refresh_access_token_and_ensure_valid_access_token() -> None:
    http = FakeHttp(
        post=[
            FakeResponse(200, json_data={"access_token": "fresh", "expires_in": 1800}),
            FakeResponse(400, json_data={"error": "invalid_grant"}),
        ]
    )
    refreshed = refresh_access_token(CLIENT, "refresh-1", http=http)
    assert refreshed["access_token"] == "fresh"
    assert http.calls[0]["data"]["grant_type"] == "refresh_token"
    assert http.calls[0]["data"]["refresh_token"] == "refresh-1"

    # Still-valid token: no HTTP call at all.
    no_http = FakeHttp()
    auth = {
        "access_token": "still-good",
        "refresh_token": "refresh-1",
        "expires_at": 2000.0,
        "channel_title": "ONMKY TV",
    }
    kept = ensure_valid_access_token(auth, CLIENT, http=no_http, now=1000.0)
    assert kept["access_token"] == "still-good"
    assert no_http.calls == []

    # Expired token: refreshed, refreshing token & channel kept.
    healthy = FakeHttp(
        post=[
            FakeResponse(
                200,
                json_data={
                    "access_token": "new-access",
                    "expires_in": 3600,
                    "scope": "scope-a",
                },
            )
        ]
    )
    expired = dict(auth, expires_at=900.0)
    updated = ensure_valid_access_token(expired, CLIENT, http=healthy, now=1000.0)
    assert updated["access_token"] == "new-access"
    assert updated["expires_at"] == 4600.0
    assert updated["refresh_token"] == "refresh-1"
    assert updated["channel_title"] == "ONMKY TV"
    assert updated["scope"] == "scope-a"
    assert expired["access_token"] == "still-good"  # original mapping untouched

    # Revoked refresh token maps to auth_expired.
    with pytest.raises(YouTubeAuthError) as exc_info:
        ensure_valid_access_token(expired, CLIENT, http=http, now=1000.0)
    assert exc_info.value.code == "auth_expired"

    # No refresh token and expired access token -> must reconnect.
    with pytest.raises(YouTubeAuthError) as exc_info:
        ensure_valid_access_token(
            {"access_token": "old", "expires_at": 0.0}, CLIENT, http=no_http, now=1000.0
        )
    assert exc_info.value.code == "auth_expired"
    with pytest.raises(YouTubeAuthError) as exc_info:
        ensure_valid_access_token(None, CLIENT, http=no_http, now=1000.0)
    assert exc_info.value.code == "auth_expired"


def test_fetch_channel_info_parses_title_and_errors() -> None:
    http = FakeHttp(
        get=[
            FakeResponse(
                200,
                json_data={
                    "items": [
                        {"id": "UC123", "snippet": {"title": "Oulun NMKY TV"}}
                    ]
                },
            ),
            FakeResponse(403, json_data={"error": {"message": "Forbidden"}}),
        ]
    )
    info = fetch_channel_info("token-1", http=http)
    assert info == {"id": "UC123", "title": "Oulun NMKY TV"}
    assert http.calls[0]["params"] == {"part": "snippet", "mine": "true"}
    assert http.calls[0]["headers"]["Authorization"] == "Bearer token-1"

    with pytest.raises(YouTubeError) as exc_info:
        fetch_channel_info("token-1", http=http)
    assert exc_info.value.code == "api"


def test_fetch_channel_info_returns_empty_when_no_items() -> None:
    http = FakeHttp(get=[FakeResponse(200, json_data={"items": []})])
    assert fetch_channel_info("token-1", http=http) == {}


def test_revoke_token_never_raises() -> None:
    ok_http = FakeHttp(post=[FakeResponse(200)])
    assert revoke_token("refresh-1", http=ok_http) is True
    assert ok_http.calls[0]["data"] == {"token": "refresh-1"}

    bad_http = FakeHttp(post=[FakeResponse(400)])
    assert revoke_token("refresh-1", http=bad_http) is False

    err_http = FakeHttp(post=[requests.ConnectionError("offline")])
    assert revoke_token("refresh-1", http=err_http) is False
    assert revoke_token("", http=err_http) is False


# ---------------------------------------------------------------------------
# Metadata helpers
# ---------------------------------------------------------------------------


def test_metadata_errors() -> None:
    assert metadata_errors("Title", "Description") == []
    assert metadata_errors("   ", "ok") == ["title_empty"]
    assert metadata_errors("x" * 101, "ok") == ["title_too_long"]
    assert metadata_errors("A <b> title", "ok") == ["title_angle_brackets"]
    assert metadata_errors("Title", "x" * 5001) == ["description_too_long"]
    assert metadata_errors("Title", "bad > desc") == ["description_angle_brackets"]
    assert metadata_errors("", "<>") == [
        "title_empty",
        "description_angle_brackets",
    ]
    assert metadata_errors("x" * 100, "y" * 5000) == []


def test_default_youtube_title_variants() -> None:
    match = {"home_team": "Oulun NMKY", "away_team": "Helsingin NMKY"}
    assert (
        default_youtube_title(match, fallback_stem="ignored", language="en")
        == "Oulun NMKY – Helsingin NMKY – Full game"
    )
    assert (
        default_youtube_title(match, fallback_stem="ignored", language="fi")
        == "Oulun NMKY – Helsingin NMKY – Koko ottelu"
    )
    assert (
        default_youtube_title({"home_team": "Oulun NMKY"}, language="en")
        == "Oulun NMKY – Full game"
    )
    assert (
        default_youtube_title({}, fallback_stem="ONMKY_-_HNMKY_full_game", language="en")
        == "ONMKY - HNMKY full game"
    )
    assert default_youtube_title({}, fallback_stem="", language="en") == "Basketball game"
    assert default_youtube_title({}, fallback_stem="", language="fi") == "Koripallo-ottelu"

    long_title = default_youtube_title(
        {"home_team": "A" * 80, "away_team": "B" * 80}, language="en"
    )
    assert len(long_title) <= 100
    assert long_title.endswith("…")


def test_default_youtube_description_localized_and_capped() -> None:
    match = {
        "home_team": "Oulun NMKY",
        "away_team": "Helsingin NMKY",
        "home_score": 50,
        "away_score": 92,
        "venue": "Ouluhalli",
        "date": "2026-11-28",
        "competition": "Naisten I divisioona",
    }
    chapters = "00:00 - Period 1\n00:16:00 - Period 2"
    en = default_youtube_description(match, chapters, language="en")
    assert en.splitlines()[0] == "Oulun NMKY – Helsingin NMKY (50–92)"
    assert "Venue: Ouluhalli" in en
    assert "Date: 2026-11-28" in en
    assert "Competition: Naisten I divisioona" in en
    assert en.endswith(chapters)

    fi = default_youtube_description(match, chapters, language="fi")
    assert "Paikka: Ouluhalli" in fi
    assert "Päivämäärä: 2026-11-28" in fi
    assert "Sarja: Naisten I divisioona" in fi
    assert fi.endswith(chapters)

    # Missing scores/venue/date and no chapters -> just the team line.
    minimal = default_youtube_description(
        {"home_team": "A", "away_team": "B", "home_score": "", "away_score": ""},
        "",
        language="en",
    )
    assert minimal == "A – B"
    assert default_youtube_description({}, "", language="en") == ""

    # Scraper match info uses ISO start_time_local; show it readably.
    iso = default_youtube_description(
        {
            "home_team": "A",
            "away_team": "B",
            "start_time_local": "2026-11-28T12:00:00",
        },
        "",
        language="en",
    )
    assert iso == "A – B\nDate: 2026-11-28 12:00"
    assert "T12" not in iso
    iso_date_only = default_youtube_description(
        {"home_team": "A", "away_team": "B", "start_time_local": "2026-11-28"},
        "",
        language="fi",
    )
    assert iso_date_only == "A – B\nPäivämäärä: 2026-11-28"

    # Long chapters are trimmed at a line boundary under the 5,000-char limit.
    long_chapters = "\n".join(f"{i:02d}:00 - {label}" for i, label in enumerate(["x" * 80] * 200))
    capped = default_youtube_description(match, long_chapters, language="en")
    assert len(capped) <= 5000
    assert capped.endswith("…")
    assert all(ord(ch) < 128 or ch in "–…äö" for ch in capped)


# ---------------------------------------------------------------------------
# Resumable upload
# ---------------------------------------------------------------------------


def test_upload_happy_path_sends_unlisted_and_metadata(tmp_path: Path) -> None:
    video = _make_video(tmp_path, b"0123456789")
    http = FakeHttp(post=[_init_response()], put=[_done_response("abcXYZ")])
    progress: list[tuple[float, str]] = []

    result = upload_video_youtube(
        video,
        "  Oulun NMKY – Helsingin NMKY  ",
        "Match description",
        "access-token-1",
        progress_callback=lambda frac, msg: progress.append((frac, msg)),
        **_upload_kwargs(http),
    )

    assert result == {
        "video_id": "abcXYZ",
        "url": "https://youtu.be/abcXYZ",
        "studio_url": "https://studio.youtube.com/video/abcXYZ/edit",
        "privacy_status": "unlisted",
        "title": "Oulun NMKY – Helsingin NMKY",
    }

    init_call = http.calls[0]
    assert init_call["method"] == "post"
    assert init_call["url"] == YOUTUBE_VIDEOS_URL
    assert init_call["params"] == {"uploadType": "resumable", "part": "snippet,status"}
    assert init_call["headers"]["Authorization"] == "Bearer access-token-1"
    assert init_call["headers"]["X-Upload-Content-Length"] == "10"
    assert init_call["headers"]["X-Upload-Content-Type"] == "video/mp4"
    body = init_call["json"]
    assert body["snippet"] == {
        "title": "Oulun NMKY – Helsingin NMKY",
        "description": "Match description",
        "categoryId": "17",
    }
    assert body["status"] == {
        "privacyStatus": "unlisted",
        "selfDeclaredMadeForKids": False,
    }

    put_call = http.calls[1]
    assert put_call["url"] == "https://upload.example/session/1"
    assert put_call["headers"]["Content-Range"] == "bytes 0-9/10"
    assert put_call["data"] == b"0123456789"
    assert put_call["allow_redirects"] is False

    assert progress[0] == (0.0, "Preparing YouTube upload (unlisted)...")
    assert progress[-1] == (1.0, "Upload complete.")
    assert [frac for frac, _ in progress] == sorted(frac for frac, _ in progress)


def test_upload_multi_chunk_progress_and_ranges(tmp_path: Path) -> None:
    video = _make_video(tmp_path, b"abcdefghij")
    http = FakeHttp(
        post=[_init_response()],
        put=[
            _incomplete("bytes=0-3"),
            _incomplete("bytes=0-7"),
            _done_response("multi1"),
        ],
    )
    progress: list[tuple[float, str]] = []

    result = upload_video_youtube(
        video,
        "Title",
        "Desc",
        "token",
        chunk_size=4,
        progress_callback=lambda frac, msg: progress.append((frac, msg)),
        **_upload_kwargs(http),
    )
    assert result["video_id"] == "multi1"

    put_calls = [call for call in http.calls if call["method"] == "put"]
    assert [c["headers"]["Content-Range"] for c in put_calls] == [
        "bytes 0-3/10",
        "bytes 4-7/10",
        "bytes 8-9/10",
    ]
    assert [c["data"] for c in put_calls] == [b"abcd", b"efgh", b"ij"]
    assert progress[0][0] == 0.0
    assert progress[1][0] == pytest.approx(0.4)
    assert progress[2][0] == pytest.approx(0.8)
    assert progress[-1][0] == 1.0
    assert "40%" in progress[1][1] and "10.0 MB" not in progress[1][1]
    assert "0.0 / 0.0 MB" in progress[1][1]


def test_upload_308_without_range_advances_by_chunk_length(tmp_path: Path) -> None:
    video = _make_video(tmp_path, b"abcdefgh")
    http = FakeHttp(
        post=[_init_response()],
        put=[_incomplete(), _done_response("norange")],
    )
    result = upload_video_youtube(
        video, "Title", "Desc", "token", chunk_size=4, **_upload_kwargs(http)
    )
    assert result["video_id"] == "norange"
    put_calls = [call for call in http.calls if call["method"] == "put"]
    assert put_calls[1]["headers"]["Content-Range"] == "bytes 4-7/8"


def test_upload_retries_5xx_by_querying_status_first(tmp_path: Path) -> None:
    video = _make_video(tmp_path, b"0123456789")
    http = FakeHttp(
        post=[_init_response()],
        put=[
            FakeResponse(503, text="backend error"),
            _incomplete("bytes=0-3"),  # status query response
            _incomplete("bytes=0-7"),
            _done_response("retried1"),
        ],
    )
    sleeps: list[float] = []
    result = upload_video_youtube(
        video,
        "Title",
        "Desc",
        "token",
        chunk_size=4,
        **_upload_kwargs(http, sleep=sleeps.append, retry_backoff=1.0),
    )
    assert result["video_id"] == "retried1"
    assert sum(sleeps) == pytest.approx(1.0, abs=0.01)

    put_calls = [call for call in http.calls if call["method"] == "put"]
    # 1) failed chunk 0-3, 2) status query, 3) chunk 4-7, 4) chunk 8-9
    assert put_calls[1]["data"] == b""
    assert put_calls[1]["headers"]["Content-Range"] == "bytes */10"
    assert put_calls[2]["headers"]["Content-Range"] == "bytes 4-7/10"
    assert put_calls[3]["headers"]["Content-Range"] == "bytes 8-9/10"


def test_upload_retries_connection_error_and_search_done_on_query(tmp_path: Path) -> None:
    video = _make_video(tmp_path, b"01234567")
    http = FakeHttp(
        post=[_init_response()],
        put=[requests.ConnectionError("reset"), _done_response("recovered")],
    )
    result = upload_video_youtube(
        video, "Title", "Desc", "token", chunk_size=4, **_upload_kwargs(http)
    )
    assert result["video_id"] == "recovered"

    # After retries, the status query reports 308 with no Range -> resend from 0.
    http2 = FakeHttp(
        post=[_init_response()],
        put=[
            requests.ConnectionError("reset"),
            _incomplete(),
            _done_response("restarted"),
        ],
    )
    progress: list[float] = []
    result2 = upload_video_youtube(
        video,
        "Title",
        "Desc",
        "token",
        chunk_size=8,
        progress_callback=lambda frac, _msg: progress.append(frac),
        **_upload_kwargs(http2),
    )
    assert result2["video_id"] == "restarted"
    put_calls = [call for call in http2.calls if call["method"] == "put"]
    assert put_calls[0]["headers"]["Content-Range"] == "bytes 0-7/8"
    assert put_calls[1]["data"] == b""
    assert put_calls[2]["headers"]["Content-Range"] == "bytes 0-7/8"
    assert progress[-1] == 1.0


def test_upload_retry_exhaustion_and_session_expiry(tmp_path: Path) -> None:
    video = _make_video(tmp_path, b"01234567")
    http = FakeHttp(
        post=[_init_response()],
        put=[
            FakeResponse(500),
            FakeResponse(500, text="still down"),  # status query
            FakeResponse(500),
            FakeResponse(500, text="still down"),
        ],
    )
    with pytest.raises(YouTubeError) as exc_info:
        upload_video_youtube(
            video,
            "Title",
            "Desc",
            "token",
            max_retries=1,
            **_upload_kwargs(http),
        )
    assert exc_info.value.code == "network"

    expired_http = FakeHttp(
        post=[_init_response()],
        put=[FakeResponse(503), FakeResponse(404)],
    )
    with pytest.raises(YouTubeError) as exc_info:
        upload_video_youtube(
            video, "Title", "Desc", "token", **_upload_kwargs(expired_http)
        )
    assert exc_info.value.code == "upload_session_expired"


def test_upload_error_mapping(tmp_path: Path) -> None:
    video = _make_video(tmp_path)

    quota_http = FakeHttp(
        post=[
            FakeResponse(
                403,
                json_data={
                    "error": {
                        "message": "Quota exceeded",
                        "errors": [{"reason": "quotaExceeded"}],
                    }
                },
            )
        ]
    )
    with pytest.raises(YouTubeError) as exc_info:
        upload_video_youtube(video, "T", "D", "tok", **_upload_kwargs(quota_http))
    assert exc_info.value.code == "quota"
    assert "Quota exceeded" in str(exc_info.value)

    unauth_http = FakeHttp(
        post=[FakeResponse(401, json_data={"error": {"message": "Invalid Credentials"}})]
    )
    with pytest.raises(YouTubeAuthError) as exc_info:
        upload_video_youtube(video, "T", "D", "tok", **_upload_kwargs(unauth_http))
    assert exc_info.value.code == "auth_expired"

    no_session_http = FakeHttp(post=[FakeResponse(200, headers={})])
    with pytest.raises(YouTubeError) as exc_info:
        upload_video_youtube(video, "T", "D", "tok", **_upload_kwargs(no_session_http))
    assert exc_info.value.code == "api"

    mid_unauth_http = FakeHttp(
        post=[_init_response()],
        put=[FakeResponse(401, json_data={"error": {"message": "Token expired"}})],
    )
    with pytest.raises(YouTubeAuthError) as exc_info:
        upload_video_youtube(video, "T", "D", "tok", **_upload_kwargs(mid_unauth_http))
    assert exc_info.value.code == "auth_expired"

    bad_request_http = FakeHttp(
        post=[_init_response()],
        put=[FakeResponse(400, json_data={"error": {"message": "Bad video"}})],
    )
    with pytest.raises(YouTubeError) as exc_info:
        upload_video_youtube(video, "T", "D", "tok", **_upload_kwargs(bad_request_http))
    assert exc_info.value.code == "api"
    assert "Bad video" in str(exc_info.value)


def test_upload_validates_inputs_before_network(tmp_path: Path) -> None:
    http = FakeHttp()
    with pytest.raises(YouTubeError) as exc_info:
        upload_video_youtube(tmp_path / "missing.mp4", "T", "D", "tok", http=http)
    assert exc_info.value.code == "file_missing"

    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    with pytest.raises(YouTubeError) as exc_info:
        upload_video_youtube(empty, "T", "D", "tok", http=http)
    assert exc_info.value.code == "file_missing"

    video = _make_video(tmp_path)
    with pytest.raises(YouTubeError) as exc_info:
        upload_video_youtube(video, "   ", "D", "tok", http=http)
    assert exc_info.value.code == "invalid_metadata"
    with pytest.raises(YouTubeError) as exc_info:
        upload_video_youtube(video, "T <x>", "D", "tok", http=http)
    assert exc_info.value.code == "invalid_metadata"
    with pytest.raises(YouTubeAuthError) as exc_info:
        upload_video_youtube(video, "T", "D", "  ", http=http)
    assert exc_info.value.code == "auth_expired"
    assert http.calls == []


def test_upload_cancellation_before_start_and_between_chunks(tmp_path: Path) -> None:
    video = _make_video(tmp_path, b"01234567")
    http = FakeHttp()
    preset = threading.Event()
    preset.set()
    with pytest.raises(YouTubeCancelledError):
        upload_video_youtube(
            video, "T", "D", "tok", cancel_event=preset, http=http
        )
    assert http.calls == []

    cancel_event = threading.Event()
    progress: list[float] = []
    http2 = FakeHttp(
        post=[_init_response()],
        put=[_incomplete("bytes=0-3")],  # only the first chunk is sent
    )

    def on_progress(frac: float, _msg: str) -> None:
        progress.append(frac)
        if frac > 0:
            cancel_event.set()

    with pytest.raises(YouTubeCancelledError) as exc_info:
        upload_video_youtube(
            video,
            "T",
            "D",
            "tok",
            chunk_size=4,
            cancel_event=cancel_event,
            progress_callback=on_progress,
            **_upload_kwargs(http2),
        )
    assert exc_info.value.code == "cancelled"
    put_calls = [call for call in http2.calls if call["method"] == "put"]
    assert len(put_calls) == 1
    assert put_calls[0]["headers"]["Content-Range"] == "bytes 0-3/8"


def test_upload_progress_messages_are_localized_finnish(tmp_path: Path) -> None:
    video = _make_video(tmp_path, b"abcdefgh")
    http = FakeHttp(
        post=[_init_response()],
        put=[_incomplete("bytes=0-3"), _done_response("fi1")],
    )
    progress: list[str] = []
    result = upload_video_youtube(
        video,
        "Otsikko",
        "Kuvaus",
        "tok",
        chunk_size=4,
        language="fi",
        progress_callback=lambda _frac, msg: progress.append(msg),
        **_upload_kwargs(http),
    )
    assert result["video_id"] == "fi1"
    assert progress[0].startswith("Valmistellaan YouTube-lähetystä")
    assert "Lähetetään YouTubeen" in progress[1]
    assert progress[-1] == "Lähetys valmis."


# ---------------------------------------------------------------------------
# Local storage (settings + token file)
# ---------------------------------------------------------------------------


def test_youtube_token_file_roundtrip(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("KLIP_EDITOR_STATE_DIR", str(tmp_path))
    assert session_store.load_youtube_token() is None

    token = {
        "refresh_token": "refresh-secret",
        "access_token": "access-secret",
        "expires_at": 1234567890.5,
        "scope": "scope-x",
        "channel_title": "ONMKY TV",
        "channel_id": "UC1",
        "unexpected_extra": "ignored",
    }
    session_store.save_youtube_token(token)
    assert session_store.youtube_token_path() == tmp_path / "youtube_token.json"
    loaded = session_store.load_youtube_token()
    assert loaded == {
        "refresh_token": "refresh-secret",
        "access_token": "access-secret",
        "expires_at": 1234567890.5,
        "scope": "scope-x",
        "channel_title": "ONMKY TV",
        "channel_id": "UC1",
    }
    # Token file is separate from settings and autosave.
    assert session_store.youtube_token_path().parent == tmp_path
    assert not session_store.settings_path().exists()
    assert not session_store.autosave_path().exists()

    session_store.clear_youtube_token()
    assert not session_store.youtube_token_path().exists()
    assert session_store.load_youtube_token() is None

    # Corrupt/empty token files are ignored safely.
    session_store.youtube_token_path().write_text("{broken", encoding="utf-8")
    assert session_store.load_youtube_token() is None
    session_store.youtube_token_path().write_text("{}", encoding="utf-8")
    assert session_store.load_youtube_token() is None


def test_settings_remember_youtube_client_opt_out_and_legacy_calls(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("KLIP_EDITOR_STATE_DIR", str(tmp_path))
    session_store.save_settings(
        True,
        "gemini-key",
        remember_youtube_client=True,
        youtube_client_id="cid-1",
        youtube_client_secret="secret-1",
    )
    loaded = session_store.load_settings()
    assert loaded["remember_youtube_client"] is True
    assert loaded["youtube_client_id"] == "cid-1"
    assert loaded["youtube_client_secret"] == "secret-1"

    # Legacy two-argument call (API key only) preserves stored YouTube client data.
    session_store.save_settings(True, "gemini-key-2")
    loaded = session_store.load_settings()
    assert loaded["api_key"] == "gemini-key-2"
    assert loaded["youtube_client_id"] == "cid-1"
    assert loaded["youtube_client_secret"] == "secret-1"

    # Opting out clears the stored YouTube client credentials immediately.
    session_store.save_settings(
        True,
        "gemini-key-2",
        remember_youtube_client=False,
        youtube_client_id="cid-1",
        youtube_client_secret="secret-1",
    )
    loaded = session_store.load_settings()
    assert loaded["remember_youtube_client"] is False
    assert loaded["youtube_client_id"] == ""
    assert loaded["youtube_client_secret"] == ""
    raw = json.loads(session_store.settings_path().read_text(encoding="utf-8"))
    assert raw["youtube_client_id"] == ""
    assert raw["youtube_client_secret"] == ""


# ---------------------------------------------------------------------------
# i18n keys + secret hygiene
# ---------------------------------------------------------------------------


def test_youtube_i18n_keys_exist_in_both_languages() -> None:
    from app import _YT_METADATA_ERROR_KEYS, _youtube_error_message

    codes = [
        "config",
        "auth_denied",
        "auth_timeout",
        "auth_state",
        "auth_expired",
        "auth_failed",
        "network",
        "quota",
        "file_missing",
        "upload_session_expired",
        "cancelled",
        "api",
    ]
    for code in codes:
        exc = YouTubeError("detail-xyz", code=code)
        for lang in ("en", "fi"):
            msg = _youtube_error_message(lang, exc)
            assert msg and not msg.startswith("yt_")
            # Every message resolves to a real catalog entry (never a raw key).
            assert any(
                msg == tpl or msg.startswith(tpl.split("{", 1)[0])
                for tpl in TRANSLATIONS[lang].values()
                if tpl
            )
    assert "detail-xyz" in _youtube_error_message(
        "en", YouTubeError("detail-xyz", code="quota")
    )
    assert "detail-xyz" in _youtube_error_message(
        "fi", YouTubeError("detail-xyz", code="auth_failed")
    )

    for key in _YT_METADATA_ERROR_KEYS.values():
        assert key in TRANSLATIONS["en"]
        assert key in TRANSLATIONS["fi"]
    # Every metadata error code produced by the module must be mapped.
    for err in metadata_errors("", "<>"):
        assert err in _YT_METADATA_ERROR_KEYS

    for key in (
        "yt_progress_preparing",
        "yt_progress_uploading",
        "yt_progress_done",
        "yt_default_title_suffix",
        "yt_default_title_fallback",
        "yt_description_venue",
        "yt_description_date",
        "yt_description_competition",
    ):
        assert key in TRANSLATIONS["en"] and key in TRANSLATIONS["fi"]


def test_autosave_extra_keys_never_hold_youtube_secrets() -> None:
    from app import AUTOSAVE_EXTRA_KEYS

    for key in (
        "fg_youtube_title_in",
        "fg_youtube_title_manual",
        "fg_youtube_description_in",
        "fg_youtube_description_manual",
        "fg_auto_upload_youtube",
        "fg_youtube_last_upload",
    ):
        assert key in AUTOSAVE_EXTRA_KEYS
    for key in AUTOSAVE_EXTRA_KEYS:
        lowered = key.lower()
        assert "client_secret" not in lowered
        assert "token" not in lowered
        assert "youtube_auth" not in lowered
        assert "client_id" not in lowered


# ---------------------------------------------------------------------------
# App-level (AppTest) integration
# ---------------------------------------------------------------------------

MATCH_INFO = {
    "home_team": "Oulun NMKY",
    "away_team": "Helsingin NMKY",
    "home_score": 50,
    "away_score": 92,
    "venue": "Ouluhalli",
    "date": "2026-11-28",
}


def _tab1_state(**extra: Any) -> dict[str, Any]:
    """Minimal Tab 1 state (one complete period + probed video) so the card renders."""
    state: dict[str, Any] = {
        "fg_video_meta": {
            "path": "raw_game.mp4",
            "filename": "raw_game.mp4",
            "duration_sec": 3600.0,
            "duration_hms": "01:00:00",
            "size_mb": 100.0,
            "width": 1920,
            "height": 1080,
            "video_codec": "h264",
            "audio_codec": "aac",
            "fps": 30.0,
        },
        "fg_p1_start_in": "00:01:00",
        "fg_p1_end_in": "00:10:00",
    }
    state.update(extra)
    return state


def _app_test(tmp_path: Path, monkeypatch, **session_state: Any):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("KLIP_EDITOR_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("KLIP_EDITOR_AUTOSAVE", "1")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("YOUTUBE_CLIENT_ID", raising=False)
    monkeypatch.delenv("YOUTUBE_CLIENT_SECRET", raising=False)
    at = AppTest.from_file(APP_FILE, default_timeout=30)
    merged = _tab1_state()
    merged.update(session_state)
    for key, value in merged.items():
        at.session_state[key] = value
    return at


def _texts(elements: Any) -> list[str]:
    return [str(getattr(item, "value", "")) for item in elements]


class FakeAuthSession:
    def __init__(self, code: str = "auth-code-123", error: Exception | None = None):
        self.auth_url = "https://accounts.google.com/o/oauth2/v2/auth?client_id=client-id-123"
        self.redirect_uri = "http://127.0.0.1:45678/"
        self.state = "state-abc"
        self.code = code
        self.error = error
        self.closed = False
        self.wait_timeouts: list[float | None] = []

    def remaining(self) -> float:
        return 180.0

    def wait_for_code(self, timeout: float | None = None) -> str:
        self.wait_timeouts.append(timeout)
        if self.error is not None:
            raise self.error
        return self.code

    def close(self) -> None:
        self.closed = True


def _connected_state(**overrides: Any) -> dict[str, Any]:
    state: dict[str, Any] = {
        "youtube_client_id": "client-id-123",
        "youtube_client_secret": "client-secret-456",
        "youtube_auth": {
            "refresh_token": "refresh-secret-xyz",
            "access_token": "access-secret-xyz",
            "expires_at": time.time() + 3600,
            "scope": "scope-x",
            "channel_title": "ONMKY TV",
            "channel_id": "UC1",
        },
        "youtube_stay_connected": True,
    }
    state.update(overrides)
    return state


def test_app_youtube_card_defaults_credentials_and_i18n(
    tmp_path: Path, monkeypatch
) -> None:
    at = _app_test(tmp_path, monkeypatch, match_info=MATCH_INFO)
    at.run()
    assert not at.exception

    # Defaults: no credentials -> connect disabled; no rendered video -> upload disabled.
    assert at.text_input(key="youtube_client_id").value == ""
    assert at.text_input(key="youtube_client_secret").value == ""
    assert at.checkbox(key="yt_remember_client_chk").value is True
    assert at.session_state["remember_youtube_client"] is True
    assert at.button(key="yt_btn_connect").proto.disabled is True
    assert at.button(key="yt_btn_upload").proto.disabled is True
    assert at.checkbox(key="yt_auto_upload_chk").value is False
    assert at.session_state["fg_auto_upload_youtube"] is False
    assert at.text_input(key="fg_youtube_title_in").value == (
        "Oulun NMKY – Helsingin NMKY – Full game"
    )
    desc = at.text_area(key="fg_youtube_description_in").value
    assert "Oulun NMKY – Helsingin NMKY (50–92)" in desc
    assert "Venue: Ouluhalli" in desc
    assert "Date: 2026-11-28" in desc
    assert any("Privacy: Unlisted (fixed)" in c for c in _texts(at.caption))
    assert any(
        "Create the full-game video first" in i for i in _texts(at.info)
    )
    # OAuth client setup moved into the sidebar Settings popover, not the card.
    assert any(
        "Add your Google OAuth client ID and secret in Settings" in c
        for c in _texts(at.caption)
    )
    assert not any("credentials above" in c for c in _texts(at.caption))
    assert not any("YouTube API setup" in str(e.label) for e in at.expander)

    # Enter credentials -> connect enabled, opt-in saved locally, never in autosave.
    at.text_input(key="youtube_client_id").set_value("cid-123").run()
    at.text_input(key="youtube_client_secret").set_value("csecret-456").run()
    assert not at.exception
    assert at.button(key="yt_btn_connect").proto.disabled is False
    assert not any(
        "Add your Google OAuth client ID and secret in Settings" in c
        for c in _texts(at.caption)
    )
    settings_text = session_store.settings_path().read_text(encoding="utf-8")
    assert "cid-123" in settings_text
    assert "csecret-456" in settings_text
    autosave_text = session_store.autosave_path().read_text(encoding="utf-8")
    assert "csecret-456" not in autosave_text
    assert "cid-123" not in autosave_text

    # Unchecking "remember" removes YouTube client credentials from settings.json.
    at.checkbox(key="yt_remember_client_chk").uncheck().run()
    assert not at.exception
    assert at.session_state["remember_youtube_client"] is False
    settings_text = session_store.settings_path().read_text(encoding="utf-8")
    assert "csecret-456" not in settings_text
    assert "cid-123" not in settings_text
    # In-memory credentials still work for this session.
    assert at.button(key="yt_btn_connect").proto.disabled is False

    # Finnish UI strings.
    at.segmented_control(key="lang").set_value("fi").run()
    assert not at.exception
    assert at.button(key="yt_btn_upload").label == "Lähetä YouTubeen (ei julkinen)"
    assert at.button(key="yt_btn_connect").label == "Yhdistä YouTubeen"
    assert at.text_input(key="fg_youtube_title_in").value == (
        "Oulun NMKY – Helsingin NMKY – Koko ottelu"
    )
    desc_fi = at.text_area(key="fg_youtube_description_in").value
    assert "Paikka: Ouluhalli" in desc_fi
    assert "Päivämäärä: 2026-11-28" in desc_fi
    assert any("Näkyvyys: Ei julkinen (Unlisted, kiinteä)" in c for c in _texts(at.caption))


def test_app_connect_flow_stores_token_locally_and_excludes_it_from_autosave(
    tmp_path: Path, monkeypatch
) -> None:
    at = _app_test(tmp_path, monkeypatch, match_info=MATCH_INFO)
    fake_session = FakeAuthSession()
    with (
        patch(
            "src.youtube_upload.start_loopback_auth_session",
            return_value=fake_session,
        ) as mock_start,
        patch("webbrowser.open", return_value=True) as mock_browser,
        patch(
            "src.youtube_upload.exchange_code_for_tokens",
            return_value={
                "access_token": "access-secret-xyz",
                "refresh_token": "refresh-secret-xyz",
                "expires_in": 3600,
                "scope": " ".join(YOUTUBE_OAUTH_SCOPES),
                "token_type": "Bearer",
            },
        ) as mock_exchange,
        patch(
            "src.youtube_upload.fetch_channel_info",
            return_value={"id": "UC1", "title": "ONMKY TV"},
        ),
    ):
        at.run()
        at.text_input(key="youtube_client_id").set_value("cid-123").run()
        at.text_input(key="youtube_client_secret").set_value("csecret-456").run()
        at.button(key="yt_btn_connect").click().run()
        assert not at.exception

        mock_start.assert_called_once()
        assert mock_start.call_args.args[0] == OAuthClient("cid-123", "csecret-456")
        mock_browser.assert_called_once_with(fake_session.auth_url, new=2)
        mock_exchange.assert_called_once()
        assert mock_exchange.call_args.args[0] == OAuthClient("cid-123", "csecret-456")
        assert mock_exchange.call_args.args[1] == "auth-code-123"
        assert mock_exchange.call_args.args[2] == "http://127.0.0.1:45678/"

        assert fake_session.closed is True
        assert fake_session.wait_timeouts == [pytest.approx(180.0)]
        auth = at.session_state["youtube_auth"]
        assert auth["refresh_token"] == "refresh-secret-xyz"
        assert auth["channel_title"] == "ONMKY TV"
        assert any("Connected to YouTube as ONMKY TV." in s for s in _texts(at.success))
        assert at.button(key="yt_btn_disconnect").label == "Disconnect"
        assert at.checkbox(key="yt_stay_connected_chk").value is True
        assert at.session_state["youtube_stay_connected"] is True
        assert "refresh-secret-xyz" in session_store.youtube_token_path().read_text(
            encoding="utf-8"
        )

        # Secrets never leak into autosave.json.
        autosave_text = session_store.autosave_path().read_text(encoding="utf-8")
        for secret in (
            "refresh-secret-xyz",
            "access-secret-xyz",
            "csecret-456",
            "auth-code-123",
        ):
            assert secret not in autosave_text

        # Unchecking "Stay connected" deletes the local token; session stays connected.
        at.checkbox(key="yt_stay_connected_chk").uncheck().run()
        assert not at.exception
        assert at.checkbox(key="yt_stay_connected_chk").value is False
        assert not session_store.youtube_token_path().exists()
        assert at.session_state["youtube_auth"]["refresh_token"] == "refresh-secret-xyz"
        assert at.session_state["youtube_stay_connected"] is False

        # Re-checking persists the token again (loaded token also reconnects on a new session).
        at.checkbox(key="yt_stay_connected_chk").check().run()
        assert not at.exception
        assert at.checkbox(key="yt_stay_connected_chk").value is True
        assert session_store.youtube_token_path().exists()

        at2 = _app_test(tmp_path, monkeypatch)
        at2.run()
        assert not at2.exception
        assert at2.session_state["youtube_auth"]["refresh_token"] == "refresh-secret-xyz"
        assert any("Connected to YouTube as ONMKY TV" in s for s in _texts(at2.success))
        # Client secret was not remembered (remember checkbox was left checked after
        # the unchecking test above? verify current settings behavior explicitly).
        assert at2.session_state["youtube_client_id"] == "cid-123"


def test_app_connect_manual_browser_fallback_and_failure(
    tmp_path: Path, monkeypatch
) -> None:
    at = _app_test(
        tmp_path,
        monkeypatch,
        match_info=MATCH_INFO,
        youtube_client_id="client-id-123",
        youtube_client_secret="client-secret-456",
    )
    fake_session = FakeAuthSession()
    with (
        patch(
            "src.youtube_upload.start_loopback_auth_session",
            return_value=fake_session,
        ),
        patch("webbrowser.open", return_value=False),
    ):
        at.run()
        at.button(key="yt_btn_connect").click().run()
        assert not at.exception
        # Manual fallback: pending link + finish/cancel buttons are shown.
        assert at.session_state["_yt_pending_auth"] is fake_session
        assert at.button(key="yt_btn_finish_connect")
        assert at.button(key="yt_btn_cancel_connect")
        assert any(
            "The browser could not be opened automatically" in i for i in _texts(at.info)
        )
        assert not at.session_state.get("youtube_auth")
        # Cancel closes the loopback listener and returns to the connect button.
        at.button(key="yt_btn_cancel_connect").click().run()
        assert not at.exception
        assert at.session_state["_yt_pending_auth"] is None
        assert fake_session.closed is True
        assert at.button(key="yt_btn_connect")
        # Run a fresh flow (new session) and finish it with the finish button.
        fake_session2 = FakeAuthSession(code="manual-code")
        with (
            patch(
                "src.youtube_upload.start_loopback_auth_session",
                return_value=fake_session2,
            ),
            patch(
                "src.youtube_upload.exchange_code_for_tokens",
                return_value={
                    "access_token": "acc",
                    "refresh_token": "ref",
                    "expires_in": 3600,
                    "scope": "s",
                },
            ) as mock_exchange,
            patch(
                "src.youtube_upload.fetch_channel_info",
                side_effect=YouTubeError("offline in tests", code="network"),
            ),
        ):
            at.button(key="yt_btn_connect").click().run()
            assert at.session_state["_yt_pending_auth"] is fake_session2
            at.button(key="yt_btn_finish_connect").click().run()
            assert not at.exception
            assert mock_exchange.call_args.args[1] == "manual-code"
            assert at.session_state["youtube_auth"]["refresh_token"] == "ref"
            assert fake_session2.closed is True
            # A failing channel lookup is cosmetic and never blocks connecting.
            assert at.session_state["youtube_auth"]["access_token"] == "acc"
            assert any("Connected to YouTube" in s for s in _texts(at.success))

    # Timeout during connect shows a localized error and stays disconnected.
    at_timeout = _app_test(
        tmp_path / "timeout",
        monkeypatch,
        match_info=MATCH_INFO,
        youtube_client_id="client-id-123",
        youtube_client_secret="client-secret-456",
    )
    failing_session = FakeAuthSession(
        error=YouTubeAuthError("Timed out waiting for Google sign-in.", code="auth_timeout")
    )
    with (
        patch(
            "src.youtube_upload.start_loopback_auth_session",
            return_value=failing_session,
        ),
        patch("webbrowser.open", return_value=True),
    ):
        at_timeout.run()
        at_timeout.button(key="yt_btn_connect").click().run()
        assert not at_timeout.exception
        assert failing_session.closed is True
        assert not at_timeout.session_state.get("youtube_auth")
        assert any(
            "Timed out waiting for Google sign-in. Please try again."
            in e
            for e in _texts(at_timeout.error)
        )


def test_app_connect_without_refresh_token_is_rejected_and_channel_failure_tolerated(
    tmp_path: Path, monkeypatch
) -> None:
    at = _app_test(
        tmp_path,
        monkeypatch,
        match_info=MATCH_INFO,
        youtube_client_id="client-id-123",
        youtube_client_secret="client-secret-456",
    )
    fake_session = FakeAuthSession()
    with (
        patch(
            "src.youtube_upload.start_loopback_auth_session",
            return_value=fake_session,
        ),
        patch("webbrowser.open", return_value=True),
        patch(
            "src.youtube_upload.exchange_code_for_tokens",
            return_value={"access_token": "acc-only", "expires_in": 3600},
        ),
    ):
        at.run()
        at.button(key="yt_btn_connect").click().run()
        assert not at.exception
        assert not at.session_state.get("youtube_auth")
        assert any(
            "Google sign-in failed" in e and "refresh token" in e
            for e in _texts(at.error)
        )

    # Channel lookup failure must not block a successful connection.
    fake_session2 = FakeAuthSession()
    with (
        patch(
            "src.youtube_upload.start_loopback_auth_session",
            return_value=fake_session2,
        ),
        patch("webbrowser.open", return_value=True),
        patch(
            "src.youtube_upload.exchange_code_for_tokens",
            return_value={
                "access_token": "acc",
                "refresh_token": "ref",
                "expires_in": 3600,
            },
        ),
        patch(
            "src.youtube_upload.fetch_channel_info",
            side_effect=YouTubeError("no channel scope", code="api"),
        ),
    ):
        at.button(key="yt_btn_connect").click().run()
        assert not at.exception
        assert at.session_state["youtube_auth"]["refresh_token"] == "ref"
        assert at.session_state["youtube_auth"]["channel_title"] == ""
        assert any("Connected to YouTube." in s for s in _texts(at.success))


def test_app_disconnect_revokes_and_clears_local_token(tmp_path: Path, monkeypatch) -> None:
    session_store_dir = tmp_path
    monkeypatch.setenv("KLIP_EDITOR_STATE_DIR", str(session_store_dir))
    session_store.save_youtube_token(
        {
            "refresh_token": "refresh-secret-xyz",
            "access_token": "access-secret-xyz",
            "expires_at": time.time() + 3600,
            "channel_title": "ONMKY TV",
        }
    )
    at = _app_test(tmp_path, monkeypatch, match_info=MATCH_INFO, **_connected_state())
    with patch("src.youtube_upload.revoke_token", return_value=True) as mock_revoke:
        at.run()
        assert at.session_state["youtube_auth"]["refresh_token"] == "refresh-secret-xyz"
        at.button(key="yt_btn_disconnect").click().run()
        assert not at.exception
        mock_revoke.assert_called_once_with("refresh-secret-xyz")
        assert at.session_state["youtube_auth"] is None
        assert not session_store.youtube_token_path().exists()
        assert any("Disconnected from YouTube." in i for i in _texts(at.info))
        assert at.button(key="yt_btn_connect")


def test_app_manual_upload_success_error_and_auth_expiry(
    tmp_path: Path, monkeypatch
) -> None:
    output_file = tmp_path / "ONMKY_vs_HNMKY_full_game.mp4"
    output_file.write_bytes(b"fake-mp4-bytes")
    at = _app_test(
        tmp_path,
        monkeypatch,
        match_info=MATCH_INFO,
        full_game_output_path=str(output_file),
        fg_p1_start_in="00:01:00",
        fg_p1_end_in="00:20:00",
        **_connected_state(),
    )
    uploaded = {
        "video_id": "abc123",
        "url": "https://youtu.be/abc123",
        "studio_url": "https://studio.youtube.com/video/abc123/edit",
        "privacy_status": "unlisted",
        "title": "Oulun NMKY – Helsingin NMKY – Full game",
    }
    with patch(
        "src.youtube_upload.upload_video_youtube", return_value=uploaded
    ) as mock_upload:
        at.run()
        assert not at.exception
        assert at.button(key="yt_btn_upload").proto.disabled is False
        # Pretend a local token existed so we can verify expiry cleanup later.
        session_store.save_youtube_token(at.session_state["youtube_auth"])
        at.button(key="yt_btn_upload").click().run()
        assert not at.exception
        mock_upload.assert_called_once()
        kwargs = mock_upload.call_args.kwargs
        assert Path(kwargs["video_path"]) == output_file
        assert kwargs["title"].startswith("Oulun NMKY – Helsingin NMKY")
        assert "Venue: Ouluhalli" in kwargs["description"]
        assert "00:00 - Period 1" in kwargs["description"]
        assert kwargs["access_token"] == "access-secret-xyz"
        assert kwargs["language"] == "en"
        assert isinstance(kwargs["cancel_event"], threading.Event)
        assert callable(kwargs["progress_callback"])

        assert any(
            "Uploaded to YouTube as Unlisted" in s
            and "Oulun NMKY – Helsingin NMKY – Full game" in s
            for s in _texts(at.success)
        )
        assert any("https://youtu.be/abc123" in m for m in _texts(at.markdown))
        last = at.session_state["fg_youtube_last_upload"]
        assert last["video_id"] == "abc123"
        assert last["url"] == "https://youtu.be/abc123"
        assert last["privacy_status"] == "unlisted"
        autosave_text = session_store.autosave_path().read_text(encoding="utf-8")
        assert "https://youtu.be/abc123" in autosave_text
        for secret in (
            "refresh-secret-xyz",
            "access-secret-xyz",
            "client-secret-456",
        ):
            assert secret not in autosave_text

        # Quota error is localized and does not clear the connection.
        mock_upload.side_effect = YouTubeError(
            "Quota exceeded (HTTP 403, quotaExceeded)", code="quota"
        )
        at.button(key="yt_btn_upload").click().run()
        assert not at.exception
        assert any(
            "YouTube upload quota exceeded" in e for e in _texts(at.error)
        )
        assert at.session_state["youtube_auth"]["refresh_token"] == "refresh-secret-xyz"
        assert session_store.youtube_token_path().exists()

        # Auth expiry clears the session connection + local token and asks to reconnect.
        mock_upload.side_effect = YouTubeAuthError(
            "The YouTube connection has expired.", code="auth_expired"
        )
        at.button(key="yt_btn_upload").click().run()
        assert not at.exception
        assert at.session_state["youtube_auth"] is None
        assert not session_store.youtube_token_path().exists()
        assert any(
            "The YouTube connection expired or was revoked" in e
            for e in _texts(at.error)
        )
        assert at.button(key="yt_btn_upload").proto.disabled is True
        assert at.button(key="yt_btn_connect")


def test_app_upload_refreshes_expired_token_and_passes_new_access_token(
    tmp_path: Path, monkeypatch
) -> None:
    output_file = tmp_path / "game.mp4"
    output_file.write_bytes(b"bytes")
    expired_auth = {
        "refresh_token": "refresh-secret-xyz",
        "access_token": "old-access",
        "expires_at": 0.0,
        "scope": "s",
        "channel_title": "ONMKY TV",
        "channel_id": "UC1",
    }
    at = _app_test(
        tmp_path,
        monkeypatch,
        match_info=MATCH_INFO,
        full_game_output_path=str(output_file),
        **_connected_state(youtube_auth=expired_auth),
    )
    refreshed = {
        "access_token": "fresh-access",
        "refresh_token": "",
        "expires_in": 3600,
        "scope": "s",
    }
    uploaded = {
        "video_id": "v1",
        "url": "https://youtu.be/v1",
        "studio_url": "https://studio.youtube.com/video/v1/edit",
        "privacy_status": "unlisted",
        "title": "Title",
    }
    with (
        patch("src.youtube_upload.refresh_access_token", return_value=refreshed) as mock_refresh,
        patch("src.youtube_upload.upload_video_youtube", return_value=uploaded) as mock_upload,
    ):
        at.run()
        at.button(key="yt_btn_upload").click().run()
        assert not at.exception
        mock_refresh.assert_called_once()
        assert mock_refresh.call_args.args == (
            OAuthClient("client-id-123", "client-secret-456"),
            "refresh-secret-xyz",
        )
        assert mock_upload.call_args.kwargs["access_token"] == "fresh-access"
        auth = at.session_state["youtube_auth"]
        assert auth["access_token"] == "fresh-access"
        assert auth["refresh_token"] == "refresh-secret-xyz"
        assert auth["expires_at"] > time.time()
        token_text = session_store.youtube_token_path().read_text(encoding="utf-8")
        assert "fresh-access" in token_text
        assert "client-secret-456" not in token_text


def test_app_one_click_render_and_upload(tmp_path: Path, monkeypatch) -> None:
    raw_video = tmp_path / "raw_game.mp4"
    raw_video.write_bytes(b"raw")
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    rendered = output_dir / "ONMKY_vs_HNMKY_full_game.mp4"

    def fake_create(**kwargs: Any) -> Path:
        cb = kwargs.get("progress_callback")
        if cb:
            cb(0.5, "rendering")
            cb(1.0, "done")
        out_path = Path(kwargs["output_path"])
        out_path.write_bytes(b"rendered-mp4")
        return out_path

    uploaded = {
        "video_id": "oneclick1",
        "url": "https://youtu.be/oneclick1",
        "studio_url": "https://studio.youtube.com/video/oneclick1/edit",
        "privacy_status": "unlisted",
        "title": "Oulun NMKY – Helsingin NMKY – Full game",
    }
    at = _app_test(
        tmp_path,
        monkeypatch,
        match_info={
            "home_team": "Oulun NMKY",
            "away_team": "Helsingin NMKY",
        },
        **_connected_state(),
    )
    with (
        patch("src.video_processor.probe_video", return_value={
            "path": str(raw_video),
            "filename": raw_video.name,
            "duration_sec": 3600.0,
            "duration_hms": "01:00:00",
            "size_mb": 100.0,
            "width": 1920,
            "height": 1080,
            "video_codec": "h264",
            "audio_codec": "aac",
            "fps": 30.0,
        }),
        patch("src.video_processor.create_highlight_reel", side_effect=fake_create) as mock_create,
        patch("src.youtube_upload.upload_video_youtube", return_value=uploaded) as mock_upload,
    ):
        at.run()
        at.text_input(key="fg_video_path_in").set_value(str(raw_video)).run()
        at.button(key="fg_btn_probe_video").click().run()
        assert not at.exception
        at.text_input(key="fg_p1_start_in").set_value("00:01:00").run()
        at.text_input(key="fg_p1_end_in").set_value("00:10:00").run()
        at.text_input(key="fg_output_dir_in").set_value(str(output_dir)).run()
        at.text_input(key="fg_output_filename_in").set_value("ONMKY_vs_HNMKY_full_game.mp4").run()
        at.checkbox(key="yt_auto_upload_chk").check().run()
        assert not at.exception
        assert at.session_state["fg_auto_upload_youtube"] is True

        at.button(key="fg_btn_create_video").click().run()
        assert not at.exception
        mock_create.assert_called_once()
        mock_upload.assert_called_once()
        produced = Path(at.session_state["full_game_output_path"])
        assert produced.parent == output_dir
        assert produced.is_file()
        assert Path(mock_upload.call_args.kwargs["video_path"]) == produced
        assert at.session_state["fg_youtube_last_upload"]["video_id"] == "oneclick1"
        assert any("Full-game YouTube video created!" in s for s in _texts(at.success))
        assert any("Uploaded to YouTube as Unlisted" in s for s in _texts(at.success))


def test_app_one_click_auto_upload_skipped_when_not_connected(
    tmp_path: Path, monkeypatch
) -> None:
    raw_video = tmp_path / "raw_game.mp4"
    raw_video.write_bytes(b"raw")
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    rendered = output_dir / "ONMKY_vs_HNMKY_full_game.mp4"

    def fake_create(**kwargs: Any) -> Path:
        out_path = Path(kwargs["output_path"])
        out_path.write_bytes(b"rendered-mp4")
        return out_path

    at = _app_test(
        tmp_path,
        monkeypatch,
        match_info={"home_team": "Oulun NMKY", "away_team": "Helsingin NMKY"},
        fg_video_meta={
            "path": str(raw_video),
            "filename": raw_video.name,
            "duration_sec": 3600.0,
            "duration_hms": "01:00:00",
            "size_mb": 100.0,
            "width": 1920,
            "height": 1080,
            "video_codec": "h264",
            "audio_codec": "aac",
            "fps": 30.0,
        },
        fg_video_path_in=str(raw_video),
        fg_p1_start_in="00:01:00",
        fg_p1_end_in="00:10:00",
        fg_output_dir_in=str(output_dir),
        fg_output_filename_in="ONMKY_vs_HNMKY_full_game.mp4",
        fg_auto_upload_youtube=True,
        # Credentials + auto-upload opted in, but YouTube is not connected.
        youtube_client_id="client-id-123",
        youtube_client_secret="client-secret-456",
    )
    with (
        patch("src.video_processor.probe_video") as mock_probe,
        patch("src.video_processor.create_highlight_reel", side_effect=fake_create) as mock_create,
        patch("src.youtube_upload.upload_video_youtube") as mock_upload,
    ):
        at.run()
        assert not at.exception
        at.button(key="fg_btn_create_video").click().run()
        assert not at.exception
        mock_create.assert_called_once()
        mock_upload.assert_not_called()
        assert any(
            "Video rendered, but the YouTube upload was skipped because YouTube is not connected yet."
            in w
            for w in _texts(at.warning)
        )
        assert Path(at.session_state["full_game_output_path"]).is_file()


def test_app_youtube_metadata_auto_sync_and_manual_edit(
    tmp_path: Path, monkeypatch
) -> None:
    at = _app_test(
        tmp_path,
        monkeypatch,
        match_info={
            "home_team": "Oulun NMKY",
            "away_team": "Helsingin NMKY",
            "venue": "Ouluhalli",
        },
    )
    at.run()
    assert not at.exception
    auto_title = at.text_input(key="fg_youtube_title_in").value
    assert auto_title == "Oulun NMKY – Helsingin NMKY – Full game"
    auto_desc = at.text_area(key="fg_youtube_description_in").value
    assert "00:00 - Period 1" in auto_desc
    assert "Period 2" not in auto_desc

    # Adding another period updates the auto description with new chapters.
    at.text_input(key="fg_p2_start_in").set_value("00:12:00").run()
    at.text_input(key="fg_p2_end_in").set_value("00:20:00").run()
    auto_desc_p2 = at.text_area(key="fg_youtube_description_in").value
    assert "00:00 - Period 1" in auto_desc_p2
    assert "Period 2" in auto_desc_p2
    assert at.session_state["fg_youtube_description_manual"] is False

    # Manual title/description edits are preserved when periods/matches change.
    at.text_input(key="fg_youtube_title_in").set_value("My custom title").run()
    at.text_area(key="fg_youtube_description_in").set_value("My custom description").run()
    assert at.session_state["fg_youtube_title_manual"] is True
    assert at.session_state["fg_youtube_description_manual"] is True
    # Set both period-3 fields together (a lone start would fail validation and
    # hide the card for that intermediate run).
    at.session_state["fg_p3_start_in"] = "00:22:00"
    at.session_state["fg_p3_end_in"] = "00:30:00"
    at.run()
    assert not at.exception
    assert at.text_input(key="fg_youtube_title_in").value == "My custom title"
    assert at.text_area(key="fg_youtube_description_in").value == "My custom description"

    # Restoring the manual flags refreshes both from the current match/chapters.
    at.session_state["fg_youtube_title_manual"] = False
    at.session_state["fg_youtube_description_manual"] = False
    at.run()
    assert not at.exception
    assert at.text_input(key="fg_youtube_title_in").value == auto_title
    refreshed_desc = at.text_area(key="fg_youtube_description_in").value
    assert "00:00 - Period 1" in refreshed_desc
    assert "Period 2" in refreshed_desc
    assert "Period 3" in refreshed_desc


def test_app_youtube_edits_survive_temporary_period_validation_error(
    tmp_path: Path, monkeypatch
) -> None:
    at = _app_test(
        tmp_path,
        monkeypatch,
        match_info={
            "home_team": "Oulun NMKY",
            "away_team": "Helsingin NMKY",
            "venue": "Ouluhalli",
        },
    )
    at.run()
    assert not at.exception
    at.text_input(key="fg_youtube_title_in").set_value("My custom title").run()
    at.text_area(key="fg_youtube_description_in").set_value(
        "My custom description"
    ).run()
    assert at.session_state["fg_youtube_title_manual"] is True
    assert at.session_state["fg_youtube_description_manual"] is True

    # Invalid timestamps hide the output + YouTube card for that run.
    at.text_input(key="fg_p1_end_in").set_value("00:00:30").run()
    assert not at.exception
    assert len(at.error) >= 1
    # Streamlit drops unrendered widget keys, but shadows + autosave keep the edits.
    assert "fg_youtube_title_in" not in at.session_state
    assert at.session_state["fg_youtube_title_saved"] == "My custom title"
    assert at.session_state["fg_youtube_description_saved"] == "My custom description"
    autosave_text = session_store.autosave_path().read_text(encoding="utf-8")
    assert "My custom title" in autosave_text
    assert "My custom description" in autosave_text

    # Fixing the timestamps brings back the card with the manual edits intact.
    at.text_input(key="fg_p1_end_in").set_value("00:10:00").run()
    assert not at.exception
    assert at.text_input(key="fg_youtube_title_in").value == "My custom title"
    assert (
        at.text_area(key="fg_youtube_description_in").value == "My custom description"
    )
    assert at.session_state["fg_youtube_title_manual"] is True
    assert at.session_state["fg_youtube_description_manual"] is True

    # A fresh browser session restoring from autosave also keeps the edits.
    at2 = _app_test(tmp_path, monkeypatch)
    at2.run()
    assert not at2.exception
    assert at2.text_input(key="fg_youtube_title_in").value == "My custom title"
    assert (
        at2.text_area(key="fg_youtube_description_in").value == "My custom description"
    )


def test_app_youtube_privacy_prefs_survive_temporary_period_validation_error(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("KLIP_EDITOR_STATE_DIR", str(tmp_path))
    session_store.save_youtube_token(
        {
            "refresh_token": "refresh-secret-xyz",
            "access_token": "access-secret-xyz",
            "expires_at": time.time() + 3600,
            "channel_title": "ONMKY TV",
        }
    )
    at = _app_test(
        tmp_path,
        monkeypatch,
        match_info={
            "home_team": "Oulun NMKY",
            "away_team": "Helsingin NMKY",
            "venue": "Ouluhalli",
        },
        **_connected_state(remember_youtube_client=False, fg_auto_upload_youtube=True),
    )
    at.run()
    assert not at.exception
    # Opt-ins: don't remember client credentials, do keep one-click auto-upload.
    assert at.checkbox(key="yt_remember_client_chk").value is False
    assert at.checkbox(key="yt_auto_upload_chk").value is True
    settings_text = session_store.settings_path().read_text(encoding="utf-8")
    assert "csecret-456" not in settings_text
    assert "cid-123" not in settings_text

    # Unchecking "Stay connected" deletes the stored token immediately.
    at.checkbox(key="yt_stay_connected_chk").uncheck().run()
    assert not at.exception
    assert not session_store.youtube_token_path().exists()
    assert at.session_state["youtube_stay_connected"] is False

    # A temporary invalid-period run hides the card (widget state is dropped).
    at.text_input(key="fg_p1_end_in").set_value("00:00:30").run()
    assert not at.exception
    assert len(at.error) >= 1
    # Privacy-relevant plain state is untouched and nothing gets persisted.
    assert at.session_state["remember_youtube_client"] is False
    assert at.session_state["youtube_stay_connected"] is False
    assert at.session_state["fg_auto_upload_youtube"] is True
    assert not session_store.youtube_token_path().exists()
    settings_text = session_store.settings_path().read_text(encoding="utf-8")
    assert "csecret-456" not in settings_text
    assert "cid-123" not in settings_text
    autosave_text = session_store.autosave_path().read_text(encoding="utf-8")
    assert "refresh-secret-xyz" not in autosave_text

    # Fixing the timestamps restores the card with the same choices still shown.
    at.text_input(key="fg_p1_end_in").set_value("00:10:00").run()
    assert not at.exception
    assert at.checkbox(key="yt_stay_connected_chk").value is False
    assert at.checkbox(key="yt_remember_client_chk").value is False
    assert at.checkbox(key="yt_auto_upload_chk").value is True
    assert not session_store.youtube_token_path().exists()
    settings_text = session_store.settings_path().read_text(encoding="utf-8")
    assert "csecret-456" not in settings_text
    assert "cid-123" not in settings_text
