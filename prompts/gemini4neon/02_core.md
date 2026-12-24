CONTEXT
Working directory: c:\video\klip editor (Windows 11, no GPU).
This is a local Streamlit basketball clip editor. Dependencies: streamlit, requests,
pandas, pytest + an FFmpeg binary. Do NOT add third-party dependencies.

Relevant files:
- app.py — UI; init_session_state(), render_sidebar(), render_tab_sync() (line ~1357),
  cached_thumbnail(), cached_ffmpeg_check(), render_clip_preview(), render_statistics().
- src/sync.py — PeriodSyncConfig, parse_game_clock(), format_hms(),
  build_sync_configs(checkpoints_by_period=...), map_clock_to_video_seconds(),
  synchronize_events(df, configs, overrides=...).
- src/video_processor.py — find_ffmpeg_binary(), probe_video(), extract_thumbnail(),
  _run_ffmpeg_command(); fast -ss-before--i seeking, local temp SSD.
- src/project.py — ProjectState with period_anchors["sync"]["checkpoints"] and
  timestamp_overrides; collect_state(), apply_state(), save_project(), load_project().
- src/analytics.py — event_id(), enrich_events(), player_summary(), shot_chart_data().
- src/i18n.py — TRANSLATIONS["en"]/["fi"], t(key, lang, **kwargs), SUPPORTED_LANGUAGES,
  get_stats_column_labels() etc. Every UI string must exist in BOTH languages.
- tests/test_pipeline.py — pytest + Streamlit AppTest; patched_basket_fi_responses()
  shows the established mocking pattern. Currently 30 passed, 1 skipped.

ROOT CAUSE TO FIX
Play-by-play game clocks are FIBA countdown clocks that stop during whistles, while
video timestamps run continuously. A linear clock→video mapping drifts, so sync,
chapters and the Statistics expander do not line up with the recording. The user
finds manual checkpoint entry difficult. We want "automatic clock sync": read the
visible scoreboard game clock from video frames with Gemini 4 Neon vision and
propose sync checkpoints for human review.

HARD CONSTRAINTS
- Keep EVENT_COLUMNS unchanged. Keep synchronize_events(df, configs) callable with 2 args.
- At most 3 checkpoints per period; within a period game clock must decrease and
  video timestamp must increase; invalid input shows a localized error, never a stack trace.
- All code, identifiers, comments and docs in English; every UI string in en and fi.
- Never persist or log the API key. No network calls in offline tests — mock them.
- Human-in-the-loop: the feature proposes checkpoints; it must never apply them
  without an explicit user click.
- Render/scan stays synchronous; reuse the threading.Event cancellation pattern if
  the scan loop can be long.

GOAL
Implement src/vision_sync.py and its offline tests. Do not touch app.py yet.
Use the module and function names from the already approved plan: `vision_sync.py`,
`resolve_api_key`, `build_crop_filter`, `parse_gemini_clock_response`,
`query_gemini_scoreboard`, `scan_video_for_clocks`, `propose_sync_checkpoints`.
Ignore any older `clock_vision.py` naming.

IMPLEMENTATION
Create src/vision_sync.py with stdlib (base64, json, re, dataclasses, threading,
pathlib) + requests only. No google-genai SDK, no new pip packages.

Dataclasses:
- ScoreboardCrop(x=0.0, y=0.0, w=1.0, h=0.25) — normalized 0..1, clamped, w/h > 0.
- ClockObservation(video_sec, video_timestamp, period|None, game_clock|None,
  confidence, clock_running|None = None, raw_text="").
- ProposedPeriodSync(period, start_video, end_video, checkpoints, observation_count,
  warnings).

Public functions:
1. resolve_api_key(explicit_key: str | None = None) -> str
   Explicit in-memory UI value first, then os.environ.get("GEMINI_API_KEY").
   Never writes to disk, logs, or ProjectState.
2. build_crop_filter(crop: ScoreboardCrop) -> str
   Return an FFmpeg `crop=...` filter string from normalized coordinates.
3. parse_gemini_clock_response(payload: dict[str, Any]) -> dict[str, Any]
   Parse strict JSON, tolerating markdown code fences defensively. Return
   {"period": int|None, "game_clock": "MM:SS"|None, "confidence": float,
   "clock_running": bool|None}. Clamp confidence to 0.0..1.0. Validate the
   SECONDS FIELD as < 60 (reject "09:75") and total clock in
   0 < clock <= 10:00 (Q1–Q4) or <= 05:00 (OT); reject "12:30".
4. query_gemini_scoreboard(image_path, api_key, model="gemini-4-neon", timeout=20,
   session=None) -> dict[str, Any]
   Read JPEG bytes, POST to
   https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent
   with header `x-goog-api-key` (NEVER in the URL query string, so it cannot leak
   into logs/tracebacks). Put `responseMimeType: "application/json"` INSIDE
   `generationConfig`. Handle HTTP 429/5xx and timeouts with typed exceptions
   suitable for localization; injectable `session` for offline mocking.
   Note: OpenCode's model id is `google/gemini-4-neon`; the REST path uses
   `gemini-4-neon`. Keep the model name configurable and do not hardcode a
   second provider prefix.
5. scan_video_for_clocks(video_path, sample_interval_sec=30.0, start_sec=0.0,
   end_sec=None, crop=None, api_key="", model="gemini-4-neon", cancel_event=None,
   progress_callback=None, language="en") -> list[ClockObservation]
   probe_video() for duration; iterate sample times; extract cropped JPEG frames
   via extract_thumbnail(..., crop_filter=..., cancel_event=...) into a
   tempfile.mkdtemp(prefix="onmky_clock_scan_") directory; ALWAYS clean it in
   finally; poll cancel_event before each FFmpeg call and API call; return
   ordered observations. This loop is synchronous: document explicitly in the
   docstring that a threading.Event can only be observed BETWEEN steps and
   cannot preempt an in-flight call from a same-session button click.
6. propose_sync_checkpoints(observations, period_count=4, min_confidence=0.6,
   max_checkpoints_per_period=3, regulation_length_sec=600.0,
   overtime_length_sec=300.0) -> list[ProposedPeriodSync]
   Filter low-confidence / missing clocks; assign periods using Gemini's period
   plus a monotonic temporal fallback; remove out-of-order/duplicate readings;
   estimate period start_video/end_video; select at most 3 well-spaced INTERIOR
   checkpoints (00:00 < clock < period_len and start < video < end); validate
   each proposal with build_sync_configs(). Surface problems in `warnings`.
7. Conversion helpers (e.g. `observation_to_dict`, `proposal_to_dict` /
   `proposal_from_dict`) using dataclasses.asdict(), because UI state stores
   `list[dict]` under `auto_sync_observations` / `auto_sync_proposals`.

Supporting extension in src/video_processor.py:
- extract_thumbnail(video_path, at_sec, out_path, width=320, crop_filter=None,
  cancel_event=None) -> Path — backward-compatible defaults. When crop_filter is
  given, prepend it to the `-vf` chain: f"{crop_filter},scale={width}:-2". When
  cancel_event is given, run the command through
  _run_ffmpeg_command(cmd, cancel_event, ...).

CONSTRAINTS
- Pure parse/propose functions must work with zero network access.
- Reuse existing sync formatters/validators instead of reimplementing them.
- English docstrings; no UI strings in this module.

TESTS (add to tests/test_pipeline.py, all offline/mocked)
- test_parse_gemini_clock_response_variants — valid JSON, JSON in markdown fences,
  missing/null clock, invalid out-of-range clock "12:30", invalid seconds "09:75",
  valid "00:45", confidence clamping.
- test_query_gemini_scoreboard_mocked_and_errors — mock the injected session;
  assert header-based key (x-goog-api-key) and key absent from URL, HTTP 200 parsing,
  generationConfig.responseMimeType, HTTP 429 error, and timeout handling.
- test_propose_sync_checkpoints_monotonic_and_capped — noisy/outlier readings,
  strictly decreasing clocks, strictly increasing video times, <=3 per period,
  and acceptance by build_sync_configs().
- test_scan_video_for_clocks_cancellation_and_cleanup — mock probe_video,
  extract_thumbnail and query_gemini_scoreboard; pre-set threading.Event stops
  the loop early and the temp directory is removed.
- test_extract_thumbnail_crop_filter_backward_compat — default call unchanged;
  crop_filter produces a crop=... entry in -vf.
- test_vision_state_roundtrip — dataclass → dict → dataclass via the helpers.

VERIFY
Run `.venv\Scripts\python.exe -m pytest -q`. Expect all existing tests plus the new
ones to pass with no network access. Report the exact result.
