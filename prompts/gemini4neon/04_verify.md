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
Document the feature and verify the app end-to-end. Use `src/vision_sync.py` and
`auto_*` session-state names consistently with the earlier prompts.

IMPLEMENTATION
- Add an "Automatic clock sync (Gemini 4 Neon vision)" subsection to README.md
  using the same 3-space list indentation as the existing feature lists. Explain:
  root cause (stopping countdown clock), that cropped scoreboard frames are read
  by Gemini 4 Neon, that suggestions are ALWAYS reviewed before applying, that an
  API key and internet access are required, and that manual sync remains
  available offline. Note the cost/latency tradeoff of the sample interval and
  the documented cancellation limitation of a synchronous scan.
- Add src/vision_sync.py to the project tree in README.md.
- Do not document a model id that has not been verified against the live REST
  endpoint. OpenCode uses `google/gemini-4-neon`; the REST path uses the bare
  model name. If no API key is available, say so in the report instead of
  guessing.

TESTS
- Run `.venv\Scripts\python.exe -m pytest -q`.
- Run a headless Streamlit agent API smoke:
  streamlit run app.py --server.headless=true --server.address=127.0.0.1 \
    --server.port=8765 --server.enableAgentApi=true
  Interact: paste play-by-play → btn_parse_text → sync → open the automatic
  clock sync expander → confirm no exception and that keys/texts are present.
  Check the server log for tracebacks, then stop the process on port 8765.
- Confirm the API key never appears in any manifest written during the tests.

VERIFY
Report: pytest counts, agent API status, presence of auto_* widget keys in the
snapshot, no exceptions in logs, that the API key is absent from manifests, and
that port 8765 is free afterwards.
