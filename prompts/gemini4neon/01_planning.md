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
Read-only investigation. Produce an implementation plan for automatic clock sync;
do not edit any files.

IMPLEMENTATION
Inspect the files listed in CONTEXT and report:
1. Exact function signatures and session_state keys used by render_tab_sync().
2. The precise validation rules in build_sync_configs() / PeriodSyncConfig for
   checkpoints, and where localized errors are raised.
3. How cached_thumbnail() builds its st.cache_data key (path + mtime + seek second).
4. Where a new "Automatic clock sync" section should be inserted in Tab 3 without
   breaking the existing manual workflow.
5. Which ProjectState fields would carry settings (crop box, sample interval,
   period count) while preserving manifest backward compatibility.
6. A concrete data flow: frame extraction → Gemini request → parsed clock →
   checkpoint suggestion → review table → existing sync button.

ACCEPTANCE CRITERIA
- Plan names the new module, every new public function, new session_state keys,
  new i18n keys, and the full test list.
- Plan explicitly covers the no-API-key fallback: manual sync must keep working.
- Plan lists risks with mitigations: API cost/latency/rate limits, ambiguous or
  obscured scoreboards, wrong period detection, sending frames to a third party.

TESTS
None — this prompt is read-only.

VERIFY
Return a numbered plan only. Do not modify files.
