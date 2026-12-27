"""Internationalization (i18n) catalog for English and Finnish UI strings."""

from __future__ import annotations

import re
from typing import Any

SUPPORTED_LANGUAGES: tuple[str, ...] = ("en", "fi")
DEFAULT_LANGUAGE = "en"

LANGUAGE_LABELS: dict[str, str] = {
    "en": "English",
    "fi": "Suomi",
}

TRANSLATIONS: dict[str, dict[str, str]] = {
    "en": {
        # Page & sidebar
        "page_title": "Oulun NMKY – Video Analysis",
        "app_title": "Oulun NMKY – Basketball video analysis",
        "app_caption": (
            "Basket.fi play-by-play ingestion, game clock synchronization, "
            "YouTube Chapters, and player highlight compilations."
        ),
        "sidebar_subtitle": "Coaching video analysis (Phase 1)",
        "language_label": "Language / Kieli",
        "language_change_hint": "Language changes take effect immediately.",
        "settings_btn": "Settings",
        "settings_help": "Language, API keys, YouTube setup and system status",
        "settings_help_no_youtube": "Language, API keys and system status",
        "advanced_settings": "Advanced settings",
        "system_status": "System status",
        "ffmpeg_ok": "FFmpeg available",
        "ffmpeg_missing": "FFmpeg not found",
        "active_match": "Active match",
        "no_match_loaded": "No match loaded yet.",
        "venue_label": "Venue: {venue}",
        "metric_events": "Events",
        "metric_synced": "Synced",
        "selected_video": "Selected video",
        "video_file_caption": "File: {filename}",
        "video_path_caption": "Path: {path}",
        "video_meta_caption": "Duration: {duration} | {width}x{height} | {codec} | {size_mb} MB",
        # Project manifest
        "project_section": "Project",
        "project_caption": "Save and restore the full editing session.",
        "btn_save_project": "Save project",
        "btn_load_project": "Load project",
        "project_save_dialog_title": "Select a folder for the project file",
        "project_load_dialog_title": "Select a project file",
        "project_saved": "Project saved: {path}",
        "project_loaded": "Loaded {count} events ({synced} synced).",
        "project_load_error": "Could not load project: {error}",
        "project_save_error": "Could not save project: {error}",
        # Tabs
        "tab_full_game": "1. Full game",
        "tab_ingestion": "2. Match data",
        "tab_sync": "3. Sync",
        "tab_export": "4. Highlights",
        # Tab 2: Ingestion
        "ingestion_header": "2. Play-by-play ingestion",
        "source_mode_label": "Data source",
        "mode_division": "Division schedule (Basket.fi)",
        "mode_match_url": "Single match URL",
        "mode_paste": "Paste play-by-play text",
        "mode_file": "Load saved JSON / CSV",
        "mode_ai_coach": "AI Smart Coach (Direct Video)",
        "ai_coach_header": "Phase 2: Deep Basketball Tactical & Nuance Analysis (Optional)",
        "ai_coach_caption": (
            "Recognize nuanced basketball tactics, pick-and-roll coverages, player actions, "
            "and highlights directly from match video using advanced Gemini multimodal models."
        ),
        "ai_coach_preset_label": "Coaching analysis preset",
        "ai_coach_preset_pnr": "Pick & Roll Defensive Breakdown",
        "ai_coach_preset_players": "Player Spotlight (#3, #8, etc.)",
        "ai_coach_preset_highlights": "Full Game Highlights & Big Plays",
        "ai_coach_preset_custom": "Custom Coach Query",
        "ai_coach_team_label": "Team name",
        "ai_coach_players_label": "Target player numbers (e.g. 3, 8)",
        "ai_coach_custom_query_label": "Coach query / instructions",
        "ai_coach_model_label": "Gemini Model",
        "ai_coach_model_help": "Select model based on speed and tactical depth. Flash models are fast & free-tier friendly; Pro models offer maximum basketball nuance reasoning.",
        "ai_coach_model_cost_label": "Estimated Analysis Cost",
        "ai_coach_cost_est_card": "Estimated Model Cost: {cost_str} ({tokens} tokens for {duration})",
        "ai_coach_cost_free_eligible": "FREE on Google AI Studio Free Tier (or ~${cost:.2f} Paid)",
        "ai_coach_cost_paid_only": "~${cost:.2f} (Paid Tier)",
        "ai_coach_phase1_complete_callout": (
            "Phase 1 Complete! Period boundaries, timeouts, and YouTube chapters are ready. "
            "Scroll down to review the clips and click 'Create condensed full-game video' to export the MP4 to your output folder."
        ),
        "ai_coach_btn_go_to_phase2": "Proceed to Phase 2: Deep Tactical Analysis ➜",
        "ai_coach_reused_video_badge": "Reusing optimized video from Phase 1 (0s downsampling delay)",
        "ai_coach_api_key_label": "Gemini API Key",
        "ai_coach_api_key_help": "API key from Google AI Studio. Kept in memory; optionally remembered on this device, never saved in project files or logs.",
        "remember_api_key_label": "Remember API key on this device",
        "remember_api_key_help": "Stores the key only in your local user profile so page refreshes keep you signed in. It is never saved in project files or logs. Uncheck to keep it in memory only.",
        "autosave_restored_caption": "Previous session restored automatically (autosaved {time}).",
        "ai_coach_downsample_toggle": "Fast Cloud Optimization (downsample before upload)",
        "btn_run_ai_coach": "Analyze video with AI Coach",
        "btn_cancel_ai_coach": "Cancel AI analysis",
        "ai_coach_warn_no_video": "Please select or load a match video first (in sidebar or Tab 1).",
        "ai_coach_warn_no_api_key": "Gemini API key is required. Add it in Settings (gear icon at the top of the sidebar) or set the GEMINI_API_KEY environment variable.",
        "api_key_settings_hint": "Add your Gemini API key in Settings (gear icon at the top of the sidebar).",
        "ai_coach_success": "Successfully recognized {count} events! They are now loaded as active match events.",
        "ai_coach_error": "AI Coach analysis failed: {error}",
        "ai_coach_cancelled": "AI Coach analysis was cancelled.",
        "ai_coach_running": "AI Coach is analyzing video ({status})...",
        "toggle_only_nmky_events": "Filter to Oulun NMKY events by default",
        "toggle_non_action": "Include substitutions, timeouts, and jump balls",
        "division_url_label": "Basket.fi division statistics URL (gs_division & gs_season)",
        "toggle_only_nmky_matches": "Show Oulun NMKY matches only",
        "toggle_played_only": "Show played matches only",
        "btn_fetch_matches": "Fetch matches",
        "spinner_fetch_matches": "Fetching match list from Basket.fi...",
        "matches_found": "Found {count} matches.",
        "matches_none": "No matches found with the current filters.",
        "fetch_matches_error": "Failed to fetch match list: {error}",
        "select_match_label": "Select match",
        "btn_fetch_pbp": "Fetch play-by-play",
        "spinner_fetch_pbp": "Fetching play-by-play events...",
        "pbp_loaded": "Loaded {shown} events ({total} total match events).",
        "pbp_fetch_error": "Failed to fetch play-by-play: {error}. You can use the text paste fallback.",
        "match_url_label": "Basket.fi match URL (statistics page, live view, or fixture UUID)",
        "match_url_placeholder": "https://basket.fi/sarjat/tilastopalvelu/?...&gs_game=... or https://basket.fi/live/?~w=f~...",
        "btn_fetch_single": "Fetch match events",
        "warn_empty_url": "Enter a match URL first.",
        "spinner_resolve_pbp": "Resolving match ID and fetching play-by-play...",
        "single_loaded": "Loaded {count} events.",
        "single_fetch_error": "Fetch failed: {error}",
        "paste_info": (
            "Copy the play-by-play log from your browser and paste it below. "
            "The parser recognizes period headers (e.g. Q1, 2. erä, OT1), game clock (MM:SS), "
            "player number, player name, and action descriptions."
        ),
        "paste_area_label": "Paste play-by-play text here",
        "paste_placeholder": (
            "Q1\n"
            "09:02  3 - 0  Oulun NMKY  #9 Elsa Jussila  3pt jump shot (made)\n"
            "08:48  Oulun NMKY  #66 Enni Maajaakkola  Steal"
        ),
        "btn_parse_text": "Parse text",
        "warn_empty_text": "Text area is empty.",
        "warn_no_parsed_events": (
            "No events could be parsed from the text. Make sure lines include "
            "the game clock (e.g. 09:42)."
        ),
        "parsed_success": "Parsed {count} events.",
        "text_import_away": "Text import",
        "confirm_replace_title": "Replace the currently loaded events?",
        "confirm_replace_warning": (
            "The current match has {count} events loaded. Importing this data will replace them."
        ),
        "btn_confirm_replace": "Replace current events",
        "btn_cancel_replace": "Keep current events",
        "import_no_valid_events": (
            "No valid play-by-play events were found in the input. "
            "Check that rows include a game clock (MM:SS) and a recognized basketball action."
        ),
        "import_invalid_columns": (
            "The file does not match the event schema. Missing columns: {columns}."
        ),
        "import_empty_events": "The file contains no events.",
        "file_uploader_label": "Upload a previously saved JSON or CSV file",
        "file_loaded": "Loaded {count} events from {name}.",
        "file_read_error": "Failed to read file: {error}",
        "saved_files_label": "Or choose a file from the local data/ folder",
        "btn_load_saved": "Load selected file",
        "file_loaded_simple": "Loaded {count} events.",
        "events_table_subheader": "Event table",
        "events_table_alt": "Editable basketball play-by-play events table",
        "btn_refresh_team_filter": "Apply team filter (Oulun NMKY / All)",
        "save_subheader": "Save intermediate file (JSON / CSV)",
        "file_slug_label": "Filename (without extension)",
        "btn_save_json": "Save JSON (data/)",
        "btn_save_csv": "Save CSV (data/)",
        "saved_to": "Saved to: {path}",
        # Tab 3: Sync
        "sync_header": "3. Game clock to video synchronization",
        "sync_need_data": "Load match play-by-play data in tab 2 first.",
        "sync_instructions": (
            "Enter the exact video start timestamp (`HH:MM:SS`) for each period "
            "(when the period clock starts counting down from 10:00). "
            "Event timestamps are interpolated linearly within each period."
        ),
        "p1_start": "Period 1 start (HH:MM:SS)",
        "p2_start": "Period 2 start (HH:MM:SS)",
        "p3_start": "Period 3 start (HH:MM:SS)",
        "p4_start": "Period 4 start (HH:MM:SS)",
        "ot_expander": "Overtime periods (optional)",
        "ot1_start": "OT 1 start (HH:MM:SS)",
        "ot2_start": "OT 2 start (HH:MM:SS)",
        "advanced_sync_expander": "Fine-tuning: period end times or clock stretch factor (optional)",
        "advanced_sync_caption": (
            "Because the basketball game clock stops for fouls, free throws, and timeouts, "
            "a 10-minute period typically lasts 15–20 minutes of video. Entering the period end time "
            "(buzzer at 00:00) scales timestamps linearly across the real period duration."
        ),
        "p1_end": "Period 1 end (HH:MM:SS)",
        "p2_end": "Period 2 end (HH:MM:SS)",
        "p3_end": "Period 3 end (HH:MM:SS)",
        "p4_end": "Period 4 end (HH:MM:SS)",
        "ot1_end": "OT 1 end (HH:MM:SS)",
        "ot2_end": "OT 2 end (HH:MM:SS)",
        "clock_scale_label": "Real-time clock stretch factor (used only if period end time is empty)",
        "clock_scale_help": (
            "1.0 = exact 1:1 game clock. For example, 1.6 maps 10 game minutes to 16 video minutes."
        ),
        "btn_sync": "Synchronize timestamps",
        "warn_need_period_start": "Enter at least one period start timestamp.",
        "sync_success": "Synchronized {synced}/{total} events onto the video timeline.",
        "sync_error": "Synchronization failed: {error}",
        "synced_table_subheader": "Synchronized events",
        "synced_table_alt": "Synchronized match events with video timestamps",
        # Sync checkpoints & manual overrides
        "checkpoint_expander": "In-period checkpoints",
        "checkpoint_caption": (
            "Add up to three extra clock-to-video anchors per period. "
            "Game clocks must decrease and video timestamps must increase."
        ),
        "checkpoint_period_label": "Period {period}",
        "checkpoint_clock_header": "Game clock (MM:SS)",
        "checkpoint_video_header": "Video timestamp (HH:MM:SS)",
        # Automatic scoreboard clock sync (Gemini Vision)
        "auto_sync_expander": "Automatic clock sync (Gemini Vision)",
        "auto_sync_caption": (
            "Sample scoreboard frames and let Gemini 4 Neon propose period boundaries "
            "and up to three checkpoints per period for your review."
        ),
        "auto_sync_video_label": "Video to scan (defaults to active match video)",
        "auto_sync_video_placeholder": r"\\UNRAID\videos\2026-09-26_Oulun_NMKY_vs_Kouvot.mp4",
        "auto_sync_active_video_caption": "Active scan video: `{path}`",
        "auto_sync_no_video": "Select a video in Tab 1 or Tab 4 (or enter a video path above) before scanning.",
        "auto_sync_no_key_info": (
            "Add a Gemini API key in Settings (gear icon at the top of the sidebar) or set "
            "GEMINI_API_KEY to enable automatic clock scanning. Manual synchronization below "
            "continues to work without an API key."
        ),
        "auto_sync_api_key_label": "Gemini API key",
        "auto_sync_api_key_help": (
            "Stored in memory for this session; optionally remembered on this device, never saved to project files or logs."
        ),
        "auto_sync_crop_subheader": "Scoreboard crop & scan settings",
        "auto_sync_crop_x": "Crop X (left)",
        "auto_sync_crop_y": "Crop Y (top)",
        "auto_sync_crop_w": "Crop width",
        "auto_sync_crop_h": "Crop height",
        "auto_sync_interval_label": "Sample interval (seconds)",
        "auto_sync_period_count_label": "Expected periods",
        "auto_sync_preview_sec_label": "Preview timestamp (seconds)",
        "auto_sync_preview_alt": "Cropped scoreboard preview frame",
        "auto_sync_preview_error": "Could not render scoreboard preview: {error}",
        "auto_sync_scan_btn": "Scan scoreboard clocks",
        "auto_sync_cancel_btn": "Cancel scan",
        "auto_sync_cancel_help": (
            "Requests stop between sampled frames; a synchronous scan cannot interrupt "
            "an already in-flight FFmpeg or API request."
        ),
        "auto_sync_progress": "Scanning scoreboard frames...",
        "auto_sync_cancelled": "Scoreboard scan cancelled; keeping readings collected so far.",
        "auto_sync_scan_done": (
            "Scanned {observations} frame(s) and proposed checkpoints for {periods} period(s). "
            "Review below and click Apply to load them into manual sync fields."
        ),
        "auto_sync_scan_empty": (
            "No usable scoreboard clock readings were detected. Adjust the crop box or use manual sync."
        ),
        "auto_sync_scan_error": "Scoreboard scan failed: {error}",
        "auto_sync_rate_limit_error": (
            "Gemini API rate limit reached (HTTP 429). Wait briefly, increase the sample interval, or use manual sync."
        ),
        "auto_sync_review_subheader": "Review proposed sync anchors & checkpoints",
        "auto_sync_review_alt": "Proposed period start, end, and checkpoint table for review",
        "auto_sync_col_apply": "Apply",
        "auto_sync_col_period": "Period",
        "auto_sync_col_start": "Start (HH:MM:SS)",
        "auto_sync_col_end": "End (HH:MM:SS)",
        "auto_sync_col_cp1_clock": "CP1 clock",
        "auto_sync_col_cp1_video": "CP1 video",
        "auto_sync_col_cp2_clock": "CP2 clock",
        "auto_sync_col_cp2_video": "CP2 video",
        "auto_sync_col_cp3_clock": "CP3 clock",
        "auto_sync_col_cp3_video": "CP3 video",
        "auto_sync_col_notes": "Notes",
        "auto_sync_apply_btn": "Apply selected proposals",
        "auto_sync_clear_btn": "Clear proposals",
        "auto_sync_applied_msg": (
            "Proposals copied into the sync fields below. Click 'Synchronize timestamps' to update events."
        ),
        "override_expander": "Manual timestamp adjustments",
        "override_caption": (
            "Nudge one event forward or backward in seconds. The offset is applied "
            "after synchronization and saved with the project."
        ),
        "override_event_select": "Event to adjust",
        "override_offset_label": "Offset (seconds, negative = earlier)",
        "btn_apply_override": "Apply offset",
        "btn_clear_overrides": "Clear overrides",
        "override_applied": "Manual offset applied.",
        "override_cleared": "All manual offsets cleared.",
        "override_badge_column": "Adjusted",
        "override_badge": "manual",
        # Tab 4: Filter, Chapters & Video
        "export_header": "4. Highlights & YouTube Chapters",
        "export_need_sync": (
            "No events have a video timestamp yet. Complete clock synchronization in tab 3 first."
        ),
        "filter_players_label": "Select players (empty = all loaded players)",
        "filter_event_types_label": "Select event types (empty = all event types)",
        "multiselect_placeholder": "Choose...",
        "verified_sync_hint": (
            "Synced means a video timestamp has been assigned; Verified status is tracked separately."
        ),
        "pre_roll_label": "Pre-roll before event (seconds)",
        "post_roll_label": "Post-roll after event (seconds)",
        "selected_events_caption": "Selected events: **{shown}** / {total}",
        "warn_no_filtered_events": "No events match the selected filters.",
        "chapters_subheader": "Output 1: YouTube Chapters",
        "chapters_budget_caption": (
            "Chapters: {count} | ~{chars} characters (YouTube description limit 5,000)"
        ),
        "toggle_shift_chapters": "Shift chapters by pre-roll (-{seconds} s)",
        "shift_chapters_help": (
            "Recommended: clicking a chapter on YouTube shows the play developing before the action."
        ),
        "toggle_include_intro": 'Prepend "00:00 - Game start" (YouTube requirement)',
        "intro_chapter_label": "Game start",
        "btn_download_chapters": "Download YouTube Chapters (.txt)",
        "video_subheader": "Output 2: Player highlight video (.mp4)",
        "video_ffmpeg_error": "FFmpeg is not available. Install FFmpeg before cutting video.",
        "video_path_label": "Raw match video path (local or NAS SMB path)",
        "video_path_placeholder": r"\\UNRAID\videos\2026-09-26_Oulun_NMKY_vs_Kouvot.mp4",
        "btn_browse": "Browse",
        "browse_video_dialog_title": "Select raw match video",
        "browse_folder_dialog_title": "Select highlight output folder",
        "browse_error": "Could not open file browser: {error}",
        "file_browser_hint": "Browse folders on the server, then click a file or choose the current folder.",
        "file_browser_roots_label": "Quick locations",
        "file_browser_path_label": "Folder path",
        "file_browser_parent": "Up",
        "file_browser_go": "Open",
        "file_browser_select_folder": "Select this folder",
        "file_browser_cancel": "Cancel",
        "file_browser_empty": "No matching items in this folder.",
        "file_browser_error": "Cannot open folder: {error}",
        "file_browser_up_aria": "Go to parent folder",
        "btn_probe_video": "Inspect",
        "probe_ok": "Video OK: {duration} ({width}x{height}, {codec}, {size_mb} MB)",
        "probe_error": "Video inspection failed: {error}",
        "output_dir_label": "Output folder for highlight video (local or NAS)",
        "output_dir_placeholder": r"\\UNRAID\videos\highlights",
        "output_filename_label": "Output filename (.mp4)",
        "toggle_merge_overlaps": "Merge overlapping/adjacent clips",
        "toggle_stream_copy": "Fast stream copy (-c copy, recommended)",
        "stream_copy_help": (
            "Stream copy avoids CPU re-encoding and stays lightweight on a laptop without a dGPU. "
            "Turn off only if keyframe boundaries require frame-accurate re-encoding."
        ),
        "clips_summary": "**Planned clips:** {count} | **Estimated highlight duration:** {duration}",
        "preview_clips_expander": "Preview planned clip segments",
        "preview_clips_alt": "Planned highlight video clip intervals",
        # Clip preview & render cancellation
        "clip_preview_header": "Clip preview",
        "clip_preview_no_clips": "No clips to preview yet.",
        "clip_preview_no_video": "Select a source video to enable thumbnails.",
        "clip_preview_caption": "P{period} / {clock} / {start}",
        "clip_preview_thumb_alt": "Thumbnail of the clip start frame",
        "clip_preview_thumb_error": "Thumbnail unavailable: {error}",
        "clip_preview_toggle": "Preview 3 s clip",
        "clip_preview_video_alt": "Three-second preview of the first clip",
        "clip_preview_error": "Clip preview failed: {error}",
        "btn_cancel_render": "Cancel render",
        "btn_create_highlight": "Create highlight video (.mp4)",
        "progress_starting": "Starting video processing...",
        "highlight_created": "Highlight video created!\n\n**Path:** `{path}` ({size_mb} MB)",
        "highlight_error": "Highlight creation failed: {error}",
        # Clip preview columns
        "clip_col_index": "Clip",
        "clip_col_period": "Period",
        "clip_col_clock": "Game clock",
        "clip_col_start": "Start",
        "clip_col_end": "End",
        "clip_col_duration": "Duration (s)",
        "clip_col_events": "Events",
        # Generic team fallback
        "team_player_fallback": "Team",
        # Verified status options
        "status_col_label": "Verified status",
        # Tab 1: Full-game YouTube cut & Phase 1 Game Flow
        "fg_header": "1. Full-game cut & AI game flow",
        "fg_ai_section_title": "Phase 1: Fast Game Flow & Timeouts (Condensed Game)",
        "fg_ai_section_caption": (
            "Fast & free-tier friendly. Automatically detect the opening tip-off (starts 15s before), quarter boundaries, "
            "and cut out timeouts, breaks, and halftime to create the optimized condensed game."
        ),
        "fg_ai_pre_tipoff_label": "Start before tip-off (seconds)",
        "fg_ai_cut_timeouts_label": "Remove timeouts and dead-time huddles",
        "btn_fg_auto_detect": "Auto-detect game flow with AI",
        "btn_clear_fg_ai": "Reset to manual periods",
        "fg_ai_success": (
            "Tip-off detected at {tipoff} (starting at {start}). "
            "Detected {periods} quarters and {timeouts} timeouts/breaks."
        ),
        "fg_description": (
            "Create a clean YouTube version of the whole game with pre-game footage, "
            "quarter breaks, halftime, and post-game footage removed. This step is optional — "
            "you can skip straight to tab 2 if you prefer to work on the raw video."
        ),
        "fg_periods_subheader": "Period start and end timestamps in raw video (HH:MM:SS)",
        "fg_periods_caption": (
            "Enter both start and end times for each period you want to keep. "
            "You can copy either these raw timestamps or the calculated trimmed-video timestamps "
            "into Tab 3 (Clock synchronization) afterward."
        ),
        "fg_pre_pad_label": "Padding before period start (seconds)",
        "fg_post_pad_label": "Padding after period end (seconds)",
        "fg_need_periods": (
            "Enter start and end timestamps (HH:MM:SS) for at least one period to preview the trimmed game."
        ),
        "fg_summary_metrics_kept": "Kept game duration",
        "fg_summary_metrics_removed": "Removed (halftime & breaks)",
        "fg_summary_metrics_periods": "Periods kept",
        "fg_preview_subheader": "Planned full-game timeline",
        "fg_preview_alt": "Planned trimmed full-game period segments",
        "fg_col_trimmed_start": "YouTube start",
        "fg_chapters_subheader": "YouTube Chapters (for trimmed video)",
        "fg_toggle_include_events": "Include synced events (trimmed timeline)",
        "fg_btn_download_chapters": "Download Chapters (.txt)",
        "fg_btn_create_video": "Create full-game video (.mp4)",
        "fg_video_created": "Full-game YouTube video created!\n\n**Path:** `{path}` ({size_mb} MB)",
        # Tab 1: optional YouTube upload (always unlisted)
        "yt_section_title": "Upload to YouTube (optional, unlisted)",
        "yt_section_caption": (
            "After the full-game video is ready, upload it straight to YouTube as Unlisted — "
            "anyone with the link can view it, but it is not public and does not appear in "
            "search results or on your channel page."
        ),
        "yt_setup_expander": "YouTube API setup (Google OAuth client)",
        "yt_setup_missing_hint": "Add your Google OAuth client ID and secret in Settings (gear icon at the top of the sidebar) to connect.",
        "yt_setup_instructions": (
            "In Google Cloud Console: create a project, enable **YouTube Data API v3**, then "
            "create an OAuth client ID of type **Desktop app** (Google Auth Platform → Clients). "
            "Paste the Client ID and Client Secret here, or set the `YOUTUBE_CLIENT_ID` and "
            "`YOUTUBE_CLIENT_SECRET` environment variables. Each upload costs 1,600 quota units "
            "(default quota 10,000/day ≈ 6 uploads)."
        ),
        "yt_client_id_label": "OAuth Client ID",
        "yt_client_secret_label": "OAuth Client Secret",
        "yt_remember_client_label": "Remember YouTube client credentials on this device",
        "yt_remember_client_help": (
            "Saves the OAuth client ID and secret only in your local user profile "
            "(settings.json), never in project files or autosave. Leave unchecked to keep them "
            "in memory only."
        ),
        "yt_setup_env_active": (
            "Environment variables YOUTUBE_CLIENT_ID / YOUTUBE_CLIENT_SECRET are set; values "
            "entered above take precedence."
        ),
        "yt_connected_as": "Connected to YouTube as {channel}",
        "yt_connected": "Connected to YouTube",
        "yt_btn_disconnect": "Disconnect",
        "yt_stay_connected_label": "Stay connected on this device",
        "yt_stay_connected_help": (
            "Stores the YouTube permission token only in your local user profile "
            "(youtube_token.json), never in project files or autosave. Uncheck to remove the "
            "stored token; the connection still lasts until the app restarts."
        ),
        "yt_btn_connect": "Connect to YouTube",
        "yt_spinner_waiting": "Waiting for Google sign-in in your browser...",
        "yt_manual_open_hint": (
            "The browser could not be opened automatically. Use the button below to open Google "
            "sign-in, then finish the connection here."
        ),
        "yt_btn_open_google_signin": "Open Google sign-in",
        "yt_btn_finish_connect": "I've signed in — finish connection",
        "yt_btn_cancel_connect": "Cancel",
        "yt_connect_success": "Connected to YouTube as {channel}.",
        "yt_connect_success_no_channel": "Connected to YouTube.",
        "yt_disconnected": "Disconnected from YouTube.",
        "yt_upload_success": "Uploaded to YouTube as Unlisted: **{title}**",
        "yt_video_link_label": "Watch link",
        "yt_studio_link_label": "YouTube Studio",
        "yt_unlisted_reminder": (
            "Privacy: Unlisted — anyone with the link can view it, but it is not public."
        ),
        "yt_last_upload_caption": "Last uploaded: [{title}]({url})",
        "yt_title_label": "YouTube title",
        "yt_description_label": "YouTube description (chapters are prefilled)",
        "yt_privacy_note": (
            "Privacy: Unlisted (fixed) — anyone with the link can view it, but it will not "
            "appear in search results or on your channel page."
        ),
        "yt_auto_upload_label": "Upload to YouTube (unlisted) after rendering",
        "yt_auto_upload_help": (
            "When checked, clicking 'Create full-game video' renders the MP4 and then uploads "
            "it to YouTube automatically."
        ),
        "yt_btn_upload": "Upload to YouTube (unlisted)",
        "yt_btn_cancel_upload": "Cancel upload",
        "yt_render_first_hint": (
            "Create the full-game video first — the upload button uses the rendered MP4."
        ),
        "yt_auto_upload_skipped_not_connected": (
            "Video rendered, but the YouTube upload was skipped because YouTube is not "
            "connected yet. Connect below and click 'Upload to YouTube (unlisted)'."
        ),
        "yt_auto_upload_skipped_invalid_metadata": (
            "Video rendered, but the YouTube upload was skipped because the YouTube title or "
            "description needs fixing below."
        ),
        "yt_upload_cancelled": "YouTube upload cancelled.",
        "yt_upload_error": "YouTube upload failed: {error}",
        "yt_error_config": (
            "YouTube OAuth client credentials are missing. Enter the Client ID and Client "
            "Secret (or set YOUTUBE_CLIENT_ID and YOUTUBE_CLIENT_SECRET)."
        ),
        "yt_error_auth_denied": "Google sign-in was cancelled.",
        "yt_error_auth_timeout": "Timed out waiting for Google sign-in. Please try again.",
        "yt_error_auth_state": (
            "Google sign-in response did not match this request. Please try again."
        ),
        "yt_error_auth_expired": (
            "The YouTube connection expired or was revoked. Please connect to YouTube again."
        ),
        "yt_error_auth": "Google sign-in failed: {error}",
        "yt_error_network": "Could not reach YouTube: {error}",
        "yt_error_quota": (
            "YouTube upload quota exceeded. Try again tomorrow or increase the quota in Google "
            "Cloud. ({error})"
        ),
        "yt_error_file_missing": (
            "The rendered video file could not be found. Create the full-game video again."
        ),
        "yt_error_session_expired": (
            "The YouTube upload session expired. Please try uploading again."
        ),
        "yt_meta_err_title_empty": "Enter a YouTube title.",
        "yt_meta_err_title_too_long": "The YouTube title must be at most 100 characters.",
        "yt_meta_err_title_angle_brackets": "The YouTube title cannot contain '<' or '>'.",
        "yt_meta_err_description_too_long": (
            "The YouTube description must be at most 5,000 characters."
        ),
        "yt_meta_err_description_angle_brackets": (
            "The YouTube description cannot contain '<' or '>'."
        ),
        "yt_default_title_suffix": " – Full game",
        "yt_default_title_fallback": "Basketball game",
        "yt_description_venue": "Venue: {venue}",
        "yt_description_date": "Date: {date}",
        "yt_description_competition": "Competition: {competition}",
        "yt_progress_preparing": "Preparing YouTube upload (unlisted)...",
        "yt_progress_uploading": "Uploading to YouTube... {percent}% ({uploaded_mb} / {total_mb} MB)",
        "yt_progress_done": "Upload complete.",
        "fg_handoff_title": "Forward timestamps & video to Clock synchronization (Tab 3) & Highlights (Tab 4)",
        "fg_forward_source_label": "Choose footage source to forward",
        "fg_source_trimmed": "Trimmed full-game footage",
        "fg_source_raw": "Raw match footage",
        "fg_forward_auto_sync": "Automatically synchronize loaded match events right away",
        "fg_btn_forward": "Forward to Tabs 3 & 4",
        "fg_handoff_trimmed_done": (
            "Forwarded trimmed full-game timestamps to Tab 3 and set the trimmed full-game MP4 for Tab 4."
        ),
        "fg_handoff_trimmed_ts_only": (
            "Forwarded trimmed period timestamps to Tab 3 (create the full-game MP4 first if you also want to switch the video file)."
        ),
        "fg_handoff_raw_done": (
            "Forwarded raw match timestamps to Tab 3 and set the raw match video for Tab 4."
        ),
        "fg_handoff_raw_ts_only": "Forwarded raw period timestamps from Tab 1 to Tab 3.",
        "fg_handoff_synced_suffix": " Synchronized {synced}/{total} events.",
        "fg_trimmed_needs_start_end": (
            "Trimmed timestamps require both start and end times for at least one period."
        ),
        "sync_copy_banner": "Import timestamps & video from Tab 1 (Full-game YouTube cut)",
        "sync_btn_forward": "Import timestamps & video",
        "sync_active_source_trimmed": "Active timeline: **Trimmed full-game footage**",
        "sync_active_source_raw": "Active timeline: **Raw match footage**",
        "export_btn_use_fg_video": "Use full-game cut video",
        "export_fg_video_ready": "Full-game cut ready: `{filename}`",
        "export_fg_video_applied": "Switched analysis video to the full-game cut: `{filename}`.",
        # Collapsed statistics expander
        "stats_expander": "Statistics",
        "stats_no_events": "No events to analyze.",
        "stats_player_summary_header": "Player summary",
        "stats_summary_alt": "Per-player event and scoring summary",
        "stats_shot_chart_header": "Shot chart (approximate)",
        "stats_shot_chart_note": (
            "Shot locations are approximate zones inferred from descriptions; "
            "the event schema has no court coordinates."
        ),
        "stats_no_shots": "No field-goal attempts to chart.",
        "stats_shot_chart_alt": "Approximate field-goal locations by result",
        "stats_unknown_player": "Team",
    },
    "fi": {
        # Page & sidebar
        "page_title": "Oulun NMKY – Videoanalyysi",
        "app_title": "Oulun NMKY – Koripallon videoanalyysi",
        "app_caption": (
            "Basket.fi-otteluseurannan haku, pelikellon synkronointi, "
            "YouTube-luvut ja pelaajakohtaisten koostevideoiden luonti."
        ),
        "sidebar_subtitle": "Valmennuksen videoanalyysi (Vaihe 1)",
        "language_label": "Kieli / Language",
        "language_change_hint": "Kielen vaihto tulee voimaan heti.",
        "settings_btn": "Asetukset",
        "settings_help": "Kieli, API-avaimet, YouTube-asetukset ja järjestelmän tila",
        "settings_help_no_youtube": "Kieli, API-avaimet ja järjestelmän tila",
        "advanced_settings": "Lisäasetukset",
        "system_status": "Järjestelmän tila",
        "ffmpeg_ok": "FFmpeg käytettävissä",
        "ffmpeg_missing": "FFmpeg ei löydy",
        "active_match": "Aktiivinen ottelu",
        "no_match_loaded": "Ei ladattua ottelua vielä.",
        "venue_label": "Paikka: {venue}",
        "metric_events": "Tapahtumia",
        "metric_synced": "Synkronoitu",
        "selected_video": "Valittu video",
        "video_file_caption": "Tiedosto: {filename}",
        "video_path_caption": "Polku: {path}",
        "video_meta_caption": "Kesto: {duration} | {width}x{height} | {codec} | {size_mb} Mt",
        # Project manifest
        "project_section": "Projekti",
        "project_caption": "Tallenna ja palauta koko muokkausistunto.",
        "btn_save_project": "Tallenna projekti",
        "btn_load_project": "Avaa projekti",
        "project_save_dialog_title": "Valitse projektitiedoston kansio",
        "project_load_dialog_title": "Valitse projektitiedosto",
        "project_saved": "Projekti tallennettu: {path}",
        "project_loaded": "Ladattu {count} tapahtumaa ({synced} synkronoitu).",
        "project_load_error": "Projektin avaus epäonnistui: {error}",
        "project_save_error": "Projektin tallennus epäonnistui: {error}",
        # Tabs
        "tab_full_game": "1. Koko ottelu",
        "tab_ingestion": "2. Otteludata",
        "tab_sync": "3. Synkronointi",
        "tab_export": "4. Koosteet",
        # Tab 2: Ingestion
        "ingestion_header": "2. Otteluseurannan haku ja tuonti",
        "source_mode_label": "Tietolähde",
        "mode_division": "Sarjan ottelut (Basket.fi)",
        "mode_match_url": "Yksittäisen ottelun osoite",
        "mode_paste": "Liitä otteluseurannan teksti",
        "mode_file": "Lataa tallennettu JSON / CSV",
        "mode_ai_coach": "Tekoälyvalmentaja (Suoraan videosta)",
        "ai_coach_header": "Vaihe 2: Syvällinen taktinen koripalloanalyysi (Valinnainen)",
        "ai_coach_caption": (
            "Tunnista taktisia hienouksia, pick-and-roll-puolustusta, pelaajasuorituksia "
            "ja huippuhetkiä suoraan otteluvideosta edistyneiden Gemini-tekoälymallien avulla."
        ),
        "ai_coach_preset_label": "Valmennusanalyysin esiasetus",
        "ai_coach_preset_pnr": "Pick & Roll -puolustuksen analyysi",
        "ai_coach_preset_players": "Pelaajan kohdevalot (#3, #8 jne.)",
        "ai_coach_preset_highlights": "Ottelun huippuhetket ja isot suoritukset",
        "ai_coach_preset_custom": "Mukautettu valmentajan haku",
        "ai_coach_team_label": "Joukkueen nimi",
        "ai_coach_players_label": "Kohdepelaajien numerot (esim. 3, 8)",
        "ai_coach_custom_query_label": "Valmentajan ohjeistus / haku",
        "ai_coach_model_label": "Gemini-malli",
        "ai_coach_model_help": "Valitse malli nopeuden ja taktisen syvyyden mukaan. Flash-mallit ovat nopeita ja ilmaisversioystävällisiä; Pro-mallit tarjoavat parhaan koripalloälyn.",
        "ai_coach_model_cost_label": "Arvioitu analyysin hinta",
        "ai_coach_cost_est_card": "Arvioitu mallin hinta: {cost_str} ({tokens} tokenia, {duration})",
        "ai_coach_cost_free_eligible": "ILMAINEN Google AI Studio -ilmaisversiolla (tai ~${cost:.2f} Maksullinen)",
        "ai_coach_cost_paid_only": "~${cost:.2f} (Maksullinen versio)",
        "ai_coach_phase1_complete_callout": (
            "Vaihe 1 valmis! Erien rajat, aikalisät ja YouTube-kappaleet on tunnistettu. "
            "Tarkista leikkaukset alta ja klikkaa sivun alareunasta 'Luo leikattu otteluvideo' viedäksesi MP4-tiedoston tuloskansioon."
        ),
        "ai_coach_btn_go_to_phase2": "Siirry vaiheeseen 2: Syvällinen taktinen analyysi ➜",
        "ai_coach_reused_video_badge": "Käytetään vaiheen 1 valmiiksi optimoitua videota (0s pakkausviive)",
        "ai_coach_api_key_label": "Gemini API -avain",
        "ai_coach_api_key_help": "Google AI Studion API-avain. Säilytetään muistissa; voidaan muistaa tällä laitteella, ei koskaan projektitiedostoissa tai lokeissa.",
        "remember_api_key_label": "Muista API-avain tällä laitteella",
        "remember_api_key_help": "Tallentaa avaimen vain paikalliseen käyttäjäprofiiliisi, jotta sivun päivitys säilyttää kirjautumisen. Sitä ei tallenneta projektitiedostoihin tai lokeihin. Poista valinta, jos haluat pitää sen vain muistissa.",
        "autosave_restored_caption": "Edellinen istunto palautettu automaattisesti (tallennettu {time}).",
        "ai_coach_downsample_toggle": "Nopea pilvioptimointi (pienennä ennen lähetystä)",
        "btn_run_ai_coach": "Analysoi video tekoälyllä",
        "btn_cancel_ai_coach": "Peruuta tekoälyanalyysi",
        "ai_coach_warn_no_video": "Valitse tai lataa otteluvideo ensin (sivupalkissa tai välilehdellä 1).",
        "ai_coach_warn_no_api_key": "Gemini API-avain vaaditaan. Lisää se Asetuksiin (rataskuvake sivupalkin yläreunassa) tai aseta GEMINI_API_KEY-ympäristömuuttuja.",
        "api_key_settings_hint": "Lisää Gemini API -avaimesi Asetuksiin (rataskuvake sivupalkin yläreunassa).",
        "ai_coach_success": "Tunnistettiin onnistuneesti {count} tapahtumaa! Ne on ladattu aktiivisiksi ottelutapahtumiksi.",
        "ai_coach_error": "Tekoälyvalmentajan analyysi epäonnistui: {error}",
        "ai_coach_cancelled": "Tekoälyvalmentajan analyysi peruutettiin.",
        "ai_coach_running": "Tekoälyvalmentaja analysoi videota ({status})...",
        "toggle_only_nmky_events": "Suodata oletuksena vain Oulun NMKY:n tapahtumat",
        "toggle_non_action": "Sisällytä vaihdot, aikalisät ja kiistapallot",
        "division_url_label": "Basket.fi sarjan tilastopalvelun osoite (gs_division & gs_season)",
        "toggle_only_nmky_matches": "Näytä vain Oulun NMKY:n ottelut",
        "toggle_played_only": "Näytä vain pelatut ottelut",
        "btn_fetch_matches": "Hae ottelulista",
        "spinner_fetch_matches": "Haetaan ottelulistaa Basket.fi-palvelusta...",
        "matches_found": "Löytyi {count} ottelua.",
        "matches_none": "Yhtään ottelua ei löytynyt annetuilla suodattimilla.",
        "fetch_matches_error": "Ottelulistan haku epäonnistui: {error}",
        "select_match_label": "Valitse ottelu",
        "btn_fetch_pbp": "Hae otteluseuranta (Play-by-Play)",
        "spinner_fetch_pbp": "Haetaan otteluseurantaa...",
        "pbp_loaded": "Ladattu {shown} tapahtumaa (yhteensä {total} ottelutapahtumaa).",
        "pbp_fetch_error": "Otteluseurannan haku epäonnistui: {error}. Voit käyttää tekstiliitos-varamenetelmää.",
        "match_url_label": "Liitä ottelun Basket.fi-osoite (tilastopalvelu, live-seuranta tai ottelu-UUID)",
        "match_url_placeholder": "https://basket.fi/sarjat/tilastopalvelu/?...&gs_game=... tai https://basket.fi/live/?~w=f~...",
        "btn_fetch_single": "Hae ottelun tapahtumat",
        "warn_empty_url": "Syötä ensin ottelun osoite.",
        "spinner_resolve_pbp": "Selvitetään ottelun tunniste ja haetaan seuranta...",
        "single_loaded": "Ladattu {count} tapahtumaa.",
        "single_fetch_error": "Haku epäonnistui: {error}",
        "paste_info": (
            "Kopioi otteluseurannan (Play-by-Play) teksti selaimesta ja liitä se alle. "
            "Jäsennys tunnistaa eräotsikot (esim. Q1, 2. erä, OT1), pelikellon (MM:SS), "
            "pelaajan numeron, nimen sekä tapahtuman."
        ),
        "paste_area_label": "Liitä otteluseurannan teksti tähän",
        "paste_placeholder": (
            "1. erä\n"
            "09:02  3 - 0  Oulun NMKY  #9 Elsa Jussila  3p hyppyheitto (sisään)\n"
            "08:48  Oulun NMKY  #66 Enni Maajaakkola  Riisto"
        ),
        "btn_parse_text": "Jäsennä teksti",
        "warn_empty_text": "Tekstikenttä on tyhjä.",
        "warn_no_parsed_events": (
            "Tekstistä ei tunnistettu tapahtumia. Tarkista, että rivit "
            "sisältävät pelikellon (esim. 09:42)."
        ),
        "parsed_success": "Jäsennettiin {count} tapahtumaa.",
        "text_import_away": "Tekstituonti",
        "confirm_replace_title": "Korvataanko ladatut tapahtumat?",
        "confirm_replace_warning": (
            "Nykyisessä ottelussa on {count} tapahtumaa. Tämän aineiston tuonti korvaa ne."
        ),
        "btn_confirm_replace": "Korvaa nykyiset tapahtumat",
        "btn_cancel_replace": "Säilytä nykyiset tapahtumat",
        "import_no_valid_events": (
            "Syötteestä ei löytynyt kelvollisia ottelutapahtumia. "
            "Tarkista, että riveillä on pelikello (MM:SS) ja tunnistettu koripallotoiminto."
        ),
        "import_invalid_columns": (
            "Tiedosto ei vastaa tapahtumarakennetta. Puuttuvat sarakkeet: {columns}."
        ),
        "import_empty_events": "Tiedostossa ei ole tapahtumia.",
        "file_uploader_label": "Valitse aiemmin tallennettu JSON- tai CSV-tiedosto",
        "file_loaded": "Ladattiin {count} tapahtumaa tiedostosta {name}.",
        "file_read_error": "Tiedoston lukeminen epäonnistui: {error}",
        "saved_files_label": "Tai valitse tiedosto paikallisesta data/-kansiosta",
        "btn_load_saved": "Lataa valittu tiedosto",
        "file_loaded_simple": "Ladattiin {count} tapahtumaa.",
        "events_table_subheader": "Tapahtumataulukko",
        "events_table_alt": "Muokattava koripallon otteluseurantataulukko",
        "btn_refresh_team_filter": "Päivitä joukkuesuodatus (Oulun NMKY / Kaikki)",
        "save_subheader": "Tallenna välitiedosto (JSON / CSV)",
        "file_slug_label": "Tiedostonimi (ilman päätettä)",
        "btn_save_json": "Tallenna JSON (data/)",
        "btn_save_csv": "Tallenna CSV (data/)",
        "saved_to": "Tallennettu: {path}",
        # Tab 3: Sync
        "sync_header": "3. Pelikellon synkronointi videoon",
        "sync_need_data": "Lataa ensin otteluseuranta välilehdellä 2.",
        "sync_instructions": (
            "Syötä kunkin erän tarkka alkamisaika raakavideossa muodossa `HH:MM:SS` "
            "(hetki, jolloin erän pelikello lähtee käyntiin arvosta 10:00). "
            "Tapahtumien aikaleimat interpoloidaan lineaarisesti kunkin erän sisällä."
        ),
        "p1_start": "1. erän alku (HH:MM:SS)",
        "p2_start": "2. erän alku (HH:MM:SS)",
        "p3_start": "3. erän alku (HH:MM:SS)",
        "p4_start": "4. erän alku (HH:MM:SS)",
        "ot_expander": "Jatkoajat (valinnainen)",
        "ot1_start": "1. jatkoajan alku (HH:MM:SS)",
        "ot2_start": "2. jatkoajan alku (HH:MM:SS)",
        "advanced_sync_expander": "Tarkempi synkronointi: erien lopetusajat tai pelikellokerroin (valinnainen)",
        "advanced_sync_caption": (
            "Koripallossa 10 minuutin peliaika kestää kellon pysäytysten vuoksi tyypillisesti "
            "15–20 minuuttia videolla. Jos syötät erän lopetusajan (summeri 00:00), "
            "aikaleimat skaalataan automaattisesti koko erän todelliselle kestolle."
        ),
        "p1_end": "1. erän loppu (HH:MM:SS)",
        "p2_end": "2. erän loppu (HH:MM:SS)",
        "p3_end": "3. erän loppu (HH:MM:SS)",
        "p4_end": "4. erän loppu (HH:MM:SS)",
        "ot1_end": "1. jatkoajan loppu (HH:MM:SS)",
        "ot2_end": "2. jatkoajan loppu (HH:MM:SS)",
        "clock_scale_label": "Pelikellon venytyskerroin (käytetään vain jos lopetusaikaa ei ole annettu)",
        "clock_scale_help": (
            "1.0 = 1:1 pelikello. Esim. 1.6 tarkoittaa 16 min todellista videoaikaa per 10 min peliaikaa."
        ),
        "btn_sync": "Synkronoi aikaleimat",
        "warn_need_period_start": "Syötä vähintään yhden erän alkamisaika.",
        "sync_success": "Synkronoitiin {synced}/{total} tapahtumaa videon aikajanalle.",
        "sync_error": "Synkronointi epäonnistui: {error}",
        "synced_table_subheader": "Synkronoidut tapahtumat",
        "synced_table_alt": "Synkronoidut ottelutapahtumat videon aikaleimoilla",
        # Synkronoinnin tarkistuspisteet ja manuaaliset korjaukset
        "checkpoint_expander": "Tarkistuspisteet erän aikana",
        "checkpoint_caption": (
            "Lisää enintään kolme ylimääräistä kello–video-ankkuria erää kohden. "
            "Pelikellon aikojen pitää vähentyä ja videon aikaleimojen kasvaa."
        ),
        "checkpoint_period_label": "Erä {period}",
        "checkpoint_clock_header": "Pelikello (MM:SS)",
        "checkpoint_video_header": "Videoaika (HH:MM:SS)",
        # Automaattinen tulostaulun kellosynkronointi (Gemini Vision)
        "auto_sync_expander": "Automaattinen kellosynkronointi (Gemini Vision)",
        "auto_sync_caption": (
            "Lukee tulostaulun pelikellon videoruuduista Gemini 4 Neon -mallilla ja "
            "ehdottaa enintään kolmea tarkistuspistettä erää kohden tarkistettavaksi."
        ),
        "auto_sync_video_label": "Skannattava video (oletuksena aktiivinen otteluvideo)",
        "auto_sync_video_placeholder": r"\\UNRAID\videot\2026-09-26_Oulun_NMKY_vs_Kouvot.mp4",
        "auto_sync_active_video_caption": "Skannattava video: `{path}`",
        "auto_sync_no_video": "Valitse video välilehdellä 1 tai 4 (tai syötä polku ylle) ennen skannausta.",
        "auto_sync_no_key_info": (
            "Lisää Gemini API -avain Asetuksiin (rataskuvake sivupalkin yläreunassa) tai aseta "
            "GEMINI_API_KEY ottaaksesi automaattisen kelloskannauksen käyttöön. Manuaalinen "
            "synkronointi alla toimii ilman avainta."
        ),
        "auto_sync_api_key_label": "Gemini API -avain",
        "auto_sync_api_key_help": (
            "Säilytetään tämän istunnon muistissa; voidaan muistaa tällä laitteella, ei koskaan projektitiedostoihin tai lokeihin."
        ),
        "auto_sync_crop_subheader": "Tulostaulun rajaus ja skannausasetukset",
        "auto_sync_crop_x": "Rajaus X (vasen)",
        "auto_sync_crop_y": "Rajaus Y (ylä)",
        "auto_sync_crop_w": "Rajauksen leveys",
        "auto_sync_crop_h": "Rajauksen korkeus",
        "auto_sync_interval_label": "Näytteenottoväli (sekuntia)",
        "auto_sync_period_count_label": "Erien määrä",
        "auto_sync_preview_sec_label": "Esikatselukohta (sekuntia)",
        "auto_sync_preview_alt": "Rajattu esikatselukuva tulostaulusta",
        "auto_sync_preview_error": "Tulostaulun esikatselu epäonnistui: {error}",
        "auto_sync_scan_btn": "Skannaa pelikellot",
        "auto_sync_cancel_btn": "Peruuta skannaus",
        "auto_sync_cancel_help": (
            "Pyytää pysäytystä ruutujen välissä; synkroninen skannaus ei voi keskeyttää "
            "jo käynnissä olevaa FFmpeg- tai API-kutsua välittömästi."
        ),
        "auto_sync_progress": "Skannataan tulostaulun ruutuja...",
        "auto_sync_cancelled": "Skannaus peruutettu; tähän mennessä luetut arvot säilytetään.",
        "auto_sync_scan_done": (
            "Skannattiin {observations} ruutua ja muodostettiin ehdotus {periods} erälle. "
            "Tarkista ehdotukset alla ja hyväksy ne synkronointikenttiin."
        ),
        "auto_sync_scan_empty": (
            "Käyttökelpoisia pelikellohavaintoja ei löytynyt. Säädä rajausta tai käytä manuaalista synkronointia."
        ),
        "auto_sync_scan_error": "Tulostaulun skannaus epäonnistui: {error}",
        "auto_sync_rate_limit_error": (
            "Gemini API:n pyyntöraja täyttyi (HTTP 429). Odota hetki, pidennä väliä tai käytä manuaalista synkronointia."
        ),
        "auto_sync_review_subheader": "Tarkista ehdotetut synkronointipisteet",
        "auto_sync_review_alt": "Ehdotettujen eräankkureiden ja tarkistuspisteiden tarkistustaulukko",
        "auto_sync_col_apply": "Käytä",
        "auto_sync_col_period": "Erä",
        "auto_sync_col_start": "Alku (HH:MM:SS)",
        "auto_sync_col_end": "Loppu (HH:MM:SS)",
        "auto_sync_col_cp1_clock": "TP1 kello",
        "auto_sync_col_cp1_video": "TP1 video",
        "auto_sync_col_cp2_clock": "TP2 kello",
        "auto_sync_col_cp2_video": "TP2 video",
        "auto_sync_col_cp3_clock": "TP3 kello",
        "auto_sync_col_cp3_video": "TP3 video",
        "auto_sync_col_notes": "Huomiot",
        "auto_sync_apply_btn": "Siirrä valitut ehdotukset",
        "auto_sync_clear_btn": "Tyhjennä ehdotukset",
        "auto_sync_applied_msg": (
            "Ehdotukset siirretty synkronointikenttiin. Päivitä tapahtumat painamalla 'Synkronoi aikaleimat'."
        ),
        "override_expander": "Manuaaliset aikaleimakorjaukset",
        "override_caption": (
            "Siirrä yhtä tapahtumaa eteen- tai taaksepäin sekunteina. Korjaus "
            "tehdään synkronoinnin jälkeen ja tallentuu projektin mukana."
        ),
        "override_event_select": "Korjattava tapahtuma",
        "override_offset_label": "Siirtymä (sekuntia, negatiivinen = aiemmin)",
        "btn_apply_override": "Käytä siirtymää",
        "btn_clear_overrides": "Tyhjennä korjaukset",
        "override_applied": "Manuaalinen siirtymä käytetty.",
        "override_cleared": "Kaikki manuaaliset siirtymät tyhjennetty.",
        "override_badge_column": "Korjattu",
        "override_badge": "manuaalinen",
        # Tab 4: Filter, Chapters & Video
        "export_header": "4. Koosteet & YouTube-luvut",
        "export_need_sync": (
            "Yhdelläkään tapahtumalla ei ole vielä videon aikaleimaa. "
            "Tee ensin pelikellon synkronointi välilehdellä 3."
        ),
        "filter_players_label": "Valitse pelaajat (tyhjä = kaikki ladatut pelaajat)",
        "filter_event_types_label": "Valitse tapahtumatyypit (tyhjä = kaikki tapahtumatyypit)",
        "multiselect_placeholder": "Valitse...",
        "verified_sync_hint": (
            "Synkronoitu tarkoittaa, että videon aikaleima on asetettu; tarkistustila on erillinen."
        ),
        "pre_roll_label": "Ennakkoaika ennen tapahtumaa (sekuntia)",
        "post_roll_label": "Jälkiaika tapahtuman jälkeen (sekuntia)",
        "selected_events_caption": "Valittuja tapahtumia: **{shown}** / {total}",
        "warn_no_filtered_events": "Valituilla suodattimilla ei löytynyt tapahtumia.",
        "chapters_subheader": "Tuotos 1: YouTube-luvut (Chapters)",
        "chapters_budget_caption": (
            "Lukuja: {count} | ~{chars} merkkiä (YouTube-kuvauksen raja 5 000)"
        ),
        "toggle_shift_chapters": "Siirrä lukuja ennakkoajalla (-{seconds} s)",
        "shift_chapters_help": (
            "Suositeltu: kun katsoja klikkaa lukua YouTubessa, tilanne alkaa näkyä hieman ennen tapahtumaa."
        ),
        "toggle_include_intro": 'Lisää alkuun "00:00 - Ottelun alku" (YouTube-vaatimus)',
        "intro_chapter_label": "Ottelun alku",
        "btn_download_chapters": "Lataa YouTube-luvut (.txt)",
        "video_subheader": "Tuotos 2: Pelaajan koostevideo (.mp4)",
        "video_ffmpeg_error": "FFmpeg ei ole käytettävissä. Asenna FFmpeg ennen videon leikkaamista.",
        "video_path_label": "Raakavideon tiedostopolku (paikallinen tai NAS SMB -polku)",
        "video_path_placeholder": r"\\UNRAID\videot\2026-09-26_Oulun_NMKY_vs_Kouvot.mp4",
        "btn_browse": "Selaa",
        "browse_video_dialog_title": "Valitse raakavideotiedosto",
        "browse_folder_dialog_title": "Valitse koostevideon tallennuskansio",
        "browse_error": "Tiedostoselaimen avaaminen epäonnistui: {error}",
        "file_browser_hint": "Selaa palvelimen kansioita ja valitse tiedosto tai nykyinen kansio.",
        "file_browser_roots_label": "Pikalinkit",
        "file_browser_path_label": "Kansion polku",
        "file_browser_parent": "Ylös",
        "file_browser_go": "Avaa",
        "file_browser_select_folder": "Valitse tämä kansio",
        "file_browser_cancel": "Peruuta",
        "file_browser_empty": "Kansiossa ei ole vastaavia kohteita.",
        "file_browser_error": "Kansion avaaminen epäonnistui: {error}",
        "file_browser_up_aria": "Siirry yläkansioon",
        "btn_probe_video": "Tarkista",
        "probe_ok": "Video OK: {duration} ({width}x{height}, {codec}, {size_mb} Mt)",
        "probe_error": "Videon tarkistus epäonnistui: {error}",
        "output_dir_label": "Koostevideon tallennuskansio (paikallinen tai NAS)",
        "output_dir_placeholder": r"\\UNRAID\videot\koosteet",
        "output_filename_label": "Tiedostonimi (.mp4)",
        "toggle_merge_overlaps": "Yhdistä päällekkäiset/peräkkäiset klipit",
        "toggle_stream_copy": "Nopea stream-kopiointi (-c copy, suositeltu)",
        "stream_copy_help": (
            "Stream-kopiointi ei uudelleenkoodaa videota ja on erittäin kevyt "
            "kannettavalle ilman erillistä näytönohjainta. Poista valinta vain, "
            "jos klippien rajat vaativat ruuduntarkkaa uudelleenkoodausta."
        ),
        "clips_summary": "**Suunniteltuja klippejä:** {count} kpl | **Arvioitu koosteen kesto:** {duration}",
        "preview_clips_expander": "Esikatsele leikattavat klipit",
        "preview_clips_alt": "Suunnitellut koostevideon klipit",
        # Klippiesikatselu ja renderoinnin peruutus
        "clip_preview_header": "Klippiesikatselu",
        "clip_preview_no_clips": "Ei vielä klippejä esikatseltavaksi.",
        "clip_preview_no_video": "Valitse lähdevideo pistekuvien luontia varten.",
        "clip_preview_caption": "E{period} / {clock} / {start}",
        "clip_preview_thumb_alt": "Klipin aloituskuvan pikkukuva",
        "clip_preview_thumb_error": "Pikkukuva ei saatavilla: {error}",
        "clip_preview_toggle": "Esikatsele 3 s klippi",
        "clip_preview_video_alt": "Ensimmäisen klipin kolmen sekunnin esikatselu",
        "clip_preview_error": "Klippiesikatselu epäonnistui: {error}",
        "btn_cancel_render": "Peruuta renderointi",
        "btn_create_highlight": "Luo koostevideo (.mp4)",
        "progress_starting": "Aloitetaan videon käsittely...",
        "highlight_created": "Koostevideo luotu onnistuneesti!\n\n**Polku:** `{path}` ({size_mb} Mt)",
        "highlight_error": "Koostevideon luonti epäonnistui: {error}",
        # Clip preview columns
        "clip_col_index": "Klippi",
        "clip_col_period": "Erä",
        "clip_col_clock": "Pelikello",
        "clip_col_start": "Alku",
        "clip_col_end": "Loppu",
        "clip_col_duration": "Kesto (s)",
        "clip_col_events": "Tapahtumat",
        # Generic team fallback
        "team_player_fallback": "Joukkue",
        # Verified status options
        "status_col_label": "Tarkistustila",
        # Tab 1: Full-game YouTube cut & Phase 1 Game Flow
        "fg_header": "1. Koko ottelun leikkaus & AI-peliaika",
        "fg_ai_section_title": "Vaihe 1: Nopea peliaika ja aikalisät (Tiivistetty ottelu)",
        "fg_ai_section_caption": (
            "Nopea ja ilmaisversioystävällinen. Tunnista automaattisesti aloitusheitto (alkaa 15s ennen), erien rajat "
            "sekä leikkaa pois aikalisät, tauot ja puoliaika tiivistetyn ottelun luomiseksi."
        ),
        "fg_ai_pre_tipoff_label": "Aloita ennen aloitusheittoa (sekuntia)",
        "fg_ai_cut_timeouts_label": "Poista aikalisät ja pelikatkot",
        "btn_fg_auto_detect": "Tunnista peliaika tekoälyllä",
        "btn_clear_fg_ai": "Palauta manuaalisiin eriin",
        "fg_ai_success": (
            "Aloitusheitto tunnistettu kohdassa {tipoff} (alkaa kohdasta {start}). "
            "Tunnistettu {periods} erää ja {timeouts} aikalisää/taukoa."
        ),
        "fg_description": (
            "Luo koko ottelusta siisti YouTube-versio ilman alkulämmittelyä, erätaukoja, "
            "puoliaikaa ja lopputapahtumia. Vaihe on valinnainen — voit siirtyä suoraan "
            "välilehdelle 2, jos haluat käyttää raakavideota sellaisenaan."
        ),
        "fg_periods_subheader": "Erien alku- ja lopetusajat raakavideossa (HH:MM:SS)",
        "fg_periods_caption": (
            "Syötä alku- ja lopetusaika jokaiselle erälle, jonka haluat mukaan videoon. "
            "Voit myöhemmin kopioida joko nämä raakavideon aikaleimat tai leikatun videon "
            "uudet aikaleimat välilehdelle 3 (Pelikellon synkronointi)."
        ),
        "fg_pre_pad_label": "Lisäaika ennen erän alkua (sekuntia)",
        "fg_post_pad_label": "Lisäaika erän lopun jälkeen (sekuntia)",
        "fg_need_periods": (
            "Syötä vähintään yhden erän alku- ja lopetusaika (HH:MM:SS) esikatsellaksesi leikkausta."
        ),
        "fg_summary_metrics_kept": "Peliaika yhteensä",
        "fg_summary_metrics_removed": "Poistettu (tauot & puoliaika)",
        "fg_summary_metrics_periods": "Eriä mukana",
        "fg_preview_subheader": "Suunniteltu koko ottelun aikajana",
        "fg_preview_alt": "Suunnitellut koko ottelun eräleikkaukset",
        "fg_col_trimmed_start": "YouTube-alku",
        "fg_chapters_subheader": "YouTube-luvut (leikatulle videolle)",
        "fg_toggle_include_events": "Sisällytä synkronoidut tapahtumat (uusi aikajana)",
        "fg_btn_download_chapters": "Lataa luvut (.txt)",
        "fg_btn_create_video": "Luo koko ottelun video (.mp4)",
        "fg_video_created": "Koko ottelun YouTube-video luotu onnistuneesti!\n\n**Polku:** `{path}` ({size_mb} Mt)",
        # Tab 1: optional YouTube upload (always unlisted)
        "yt_section_title": "Lähetä YouTubeen (valinnainen, ei julkinen)",
        "yt_section_caption": (
            "Kun koko ottelun video on valmis, voit lähettää sen suoraan YouTubeen ei-julkisena "
            "(Unlisted) — kuka tahansa linkin saanut voi katsoa videon, mutta se ei ole julkinen "
            "eikä näy hakutuloksissa tai kanavasivullasi."
        ),
        "yt_setup_expander": "YouTube API -asetukset (Google OAuth -asiakas)",
        "yt_setup_missing_hint": "Lisää Google OAuth -asiakastunnus ja -salaisuus Asetuksiin (rataskuvake sivupalkin yläreunassa) yhdistääksesi.",
        "yt_setup_instructions": (
            "Luo Google Cloud Console -palvelussa projekti, ota käyttöön **YouTube Data API v3** "
            "ja luo sitten OAuth-asiakastunnus tyypillä **Desktop app** (Google Auth Platform → "
            "Clients). Liitä Client ID ja Client Secret tähän tai aseta ympäristömuuttujat "
            "`YOUTUBE_CLIENT_ID` ja `YOUTUBE_CLIENT_SECRET`. Jokainen lähetys kuluttaa 1 600 "
            "kiintiöyksikköä (oletuskiintiö 10 000/vrk ≈ 6 lähetystä)."
        ),
        "yt_client_id_label": "OAuth Client ID",
        "yt_client_secret_label": "OAuth Client Secret",
        "yt_remember_client_label": "Muista YouTube-asiakastunnukset tällä laitteella",
        "yt_remember_client_help": (
            "Tallentaa OAuth-asiakastunnuksen ja -salaisuuden vain paikalliseen "
            "käyttäjäprofiiliisi (settings.json), ei koskaan projektitiedostoihin tai "
            "automaattitallennukseen. Jätä valitsematta, jos haluat säilyttää ne vain muistissa."
        ),
        "yt_setup_env_active": (
            "Ympäristömuuttujat YOUTUBE_CLIENT_ID / YOUTUBE_CLIENT_SECRET ovat käytössä; yllä "
            "syötetyt arvot ovat etusijalla."
        ),
        "yt_connected_as": "Yhdistetty YouTubeen kanavana {channel}",
        "yt_connected": "Yhdistetty YouTubeen",
        "yt_btn_disconnect": "Katkaise yhteys",
        "yt_stay_connected_label": "Pysy yhdistettynä tällä laitteella",
        "yt_stay_connected_help": (
            "Tallentaa YouTube-käyttöoikeustunnuksen vain paikalliseen käyttäjäprofiiliisi "
            "(youtube_token.json), ei koskaan projektitiedostoihin tai automaattitallennukseen. "
            "Poista valinta poistaaksesi tallennetun tunnuksen; yhteys säilyy silti sovelluksen "
            "uudelleenkäynnistykseen asti."
        ),
        "yt_btn_connect": "Yhdistä YouTubeen",
        "yt_spinner_waiting": "Odotetaan Google-kirjautumista selaimessa...",
        "yt_manual_open_hint": (
            "Selainta ei voitu avata automaattisesti. Avaa Google-kirjautuminen alla olevasta "
            "painikkeesta ja viimeistele yhdistäminen täällä."
        ),
        "yt_btn_open_google_signin": "Avaa Google-kirjautuminen",
        "yt_btn_finish_connect": "Olen kirjautunut — viimeistele yhdistäminen",
        "yt_btn_cancel_connect": "Peruuta",
        "yt_connect_success": "Yhdistetty YouTubeen kanavana {channel}.",
        "yt_connect_success_no_channel": "Yhdistetty YouTubeen.",
        "yt_disconnected": "YouTube-yhteys katkaistu.",
        "yt_upload_success": "Lähetetty YouTubeen ei-julkisena: **{title}**",
        "yt_video_link_label": "Katselulinkki",
        "yt_studio_link_label": "YouTube Studio",
        "yt_unlisted_reminder": (
            "Näkyvyys: Ei julkinen (Unlisted) — kuka tahansa linkin saanut voi katsoa videota, "
            "mutta se ei ole julkinen."
        ),
        "yt_last_upload_caption": "Viimeksi lähetetty: [{title}]({url})",
        "yt_title_label": "YouTube-otsikko",
        "yt_description_label": "YouTube-kuvaus (luvut esitäytetty)",
        "yt_privacy_note": (
            "Näkyvyys: Ei julkinen (Unlisted, kiinteä) — kuka tahansa linkin saanut voi katsoa "
            "videota, mutta se ei näy hakutuloksissa eikä kanavasivullasi."
        ),
        "yt_auto_upload_label": "Lähetä YouTubeen (ei julkinen) renderöinnin jälkeen",
        "yt_auto_upload_help": (
            "Kun tämä on valittu, 'Luo koko ottelun video' -painike renderöi MP4-tiedoston ja "
            "lähettää sen sen jälkeen automaattisesti YouTubeen."
        ),
        "yt_btn_upload": "Lähetä YouTubeen (ei julkinen)",
        "yt_btn_cancel_upload": "Peruuta lähetys",
        "yt_render_first_hint": (
            "Luo ensin koko ottelun video — lähetyspainike käyttää renderöityä MP4-tiedostoa."
        ),
        "yt_auto_upload_skipped_not_connected": (
            "Video renderöitiin, mutta YouTube-lähetys ohitettiin, koska YouTube-yhteyttä ei ole "
            "vielä muodostettu. Yhdistä alla ja paina 'Lähetä YouTubeen (ei julkinen)'."
        ),
        "yt_auto_upload_skipped_invalid_metadata": (
            "Video renderöitiin, mutta YouTube-lähetys ohitettiin, koska YouTube-otsikko tai "
            "-kuvaus vaatii korjausta alla."
        ),
        "yt_upload_cancelled": "YouTube-lähetys peruutettu.",
        "yt_upload_error": "YouTube-lähetys epäonnistui: {error}",
        "yt_error_config": (
            "YouTube OAuth -asiakastunnukset puuttuvat. Syötä Client ID ja Client Secret (tai "
            "aseta YOUTUBE_CLIENT_ID ja YOUTUBE_CLIENT_SECRET)."
        ),
        "yt_error_auth_denied": "Google-kirjautuminen peruutettiin.",
        "yt_error_auth_timeout": "Google-kirjautumisen odotus aikakatkaistiin. Yritä uudelleen.",
        "yt_error_auth_state": (
            "Google-kirjautumisen vastaus ei vastannut tätä pyyntöä. Yritä uudelleen."
        ),
        "yt_error_auth_expired": (
            "YouTube-yhteys vanheni tai peruutettiin. Yhdistä YouTubeen uudelleen."
        ),
        "yt_error_auth": "Google-kirjautuminen epäonnistui: {error}",
        "yt_error_network": "YouTubeen ei saatu yhteyttä: {error}",
        "yt_error_quota": (
            "YouTube-lähetyskiintiö ylittyi. Yritä huomenna uudelleen tai kasvata kiintiötä "
            "Google Cloudissa. ({error})"
        ),
        "yt_error_file_missing": (
            "Renderöityä videotiedostoa ei löytynyt. Luo koko ottelun video uudelleen."
        ),
        "yt_error_session_expired": (
            "YouTube-lähetysistunto vanheni. Yritä lähettää uudelleen."
        ),
        "yt_meta_err_title_empty": "Syötä YouTube-otsikko.",
        "yt_meta_err_title_too_long": "YouTube-otsikko saa olla enintään 100 merkkiä.",
        "yt_meta_err_title_angle_brackets": (
            "YouTube-otsikko ei voi sisältää merkkejä '<' tai '>'."
        ),
        "yt_meta_err_description_too_long": (
            "YouTube-kuvaus saa olla enintään 5 000 merkkiä."
        ),
        "yt_meta_err_description_angle_brackets": (
            "YouTube-kuvaus ei voi sisältää merkkejä '<' tai '>'."
        ),
        "yt_default_title_suffix": " – Koko ottelu",
        "yt_default_title_fallback": "Koripallo-ottelu",
        "yt_description_venue": "Paikka: {venue}",
        "yt_description_date": "Päivämäärä: {date}",
        "yt_description_competition": "Sarja: {competition}",
        "yt_progress_preparing": "Valmistellaan YouTube-lähetystä (ei julkinen)...",
        "yt_progress_uploading": (
            "Lähetetään YouTubeen... {percent} % ({uploaded_mb} / {total_mb} MB)"
        ),
        "yt_progress_done": "Lähetys valmis.",
        "fg_handoff_title": "Siirrä aikaleimat ja video synkronointiin (välilehti 3) ja koosteisiin (välilehti 4)",
        "fg_forward_source_label": "Valitse siirrettävä videomateriaali",
        "fg_source_trimmed": "Leikattu koko ottelu",
        "fg_source_raw": "Alkuperäinen raakavideo",
        "fg_forward_auto_sync": "Synkronoi ladatut ottelutapahtumat automaattisesti heti",
        "fg_btn_forward": "Siirrä välilehdille 3 & 4",
        "fg_handoff_trimmed_done": (
            "Leikatun koko ottelun aikaleimat siirretty välilehdelle 3 ja leikattu MP4 asetettu välilehdelle 4."
        ),
        "fg_handoff_trimmed_ts_only": (
            "Leikatun videon aikaleimat siirretty välilehdelle 3 (luo ensin koko ottelun MP4, jos haluat käyttää sitä myös videotiedostona)."
        ),
        "fg_handoff_raw_done": (
            "Raakavideon aikaleimat siirretty välilehdelle 3 ja raakavideo asetettu välilehdelle 4."
        ),
        "fg_handoff_raw_ts_only": "Raakavideon aikaleimat siirretty välilehdeltä 1 välilehdelle 3.",
        "fg_handoff_synced_suffix": " Synkronoitiin {synced}/{total} tapahtumaa.",
        "fg_trimmed_needs_start_end": (
            "Leikattujen aikaleimojen laskemiseen tarvitaan vähintään yhden erän alku- ja lopetusaika."
        ),
        "sync_copy_banner": "Tuo aikaleimat ja video välilehdeltä 1 (Koko ottelu YouTubeen)",
        "sync_btn_forward": "Tuo aikaleimat ja video",
        "sync_active_source_trimmed": "Aktiivinen aikajana: **Leikattu koko ottelu**",
        "sync_active_source_raw": "Aktiivinen aikajana: **Alkuperäinen raakavideo**",
        "export_btn_use_fg_video": "Käytä koko ottelun leikattua videota",
        "export_fg_video_ready": "Koko ottelun leikkaus valmis: `{filename}`",
        "export_fg_video_applied": "Analyysivideoksi vaihdettu koko ottelun leikkaus: `{filename}`.",
        # Tiivistetty tilasto-osio
        "stats_expander": "Tilastot",
        "stats_no_events": "Ei tapahtumia analysoitavaksi.",
        "stats_player_summary_header": "Pelaajatilastot",
        "stats_summary_alt": "Pelaajien tapahtuma- ja pistetilastot",
        "stats_shot_chart_header": "Heittokartta (arvioitu)",
        "stats_shot_chart_note": (
            "Heittojen sijainnit ovat kuvauksista pääteltyjä arvioituja vyöhykkeitä; "
            "tapahtumarakenteessa ei ole kenttäkoordinaatteja."
        ),
        "stats_no_shots": "Ei kenttäheittoja näytettäväksi.",
        "stats_shot_chart_alt": "Kenttäheittojen arvioidut sijainnit tuloksen mukaan",
        "stats_unknown_player": "Joukkue",
    },
}

EVENT_TYPE_LABELS: dict[str, dict[str, str]] = {
    "en": {
        "shot": "Shots",
        "rebound": "Rebounds",
        "turnover": "Turnovers",
        "steal": "Steals",
        "assist": "Assists",
        "foul": "Fouls",
        "block": "Blocks",
        "substitution": "Substitutions",
        "timeout": "Timeouts",
        "jump_ball": "Jump balls",
        "other": "Other",
        "pnr_defense": "Pick & Roll Defense",
        "offensive_rebound": "Offensive Rebounds",
        "defensive_rebound": "Defensive Rebounds",
        "3pt_made": "3PT Made",
        "2pt_made": "2PT Made",
        "dunk": "Dunks",
        "fast_break": "Fast Breaks",
    },
    "fi": {
        "shot": "Heitot",
        "rebound": "Levypallot",
        "turnover": "Menetykset",
        "steal": "Riistot",
        "assist": "Syötöt",
        "foul": "Virheet",
        "block": "Torjunnat",
        "substitution": "Vaihdot",
        "timeout": "Aikalisät",
        "jump_ball": "Kiistapallot",
        "other": "Muut",
        "pnr_defense": "Pick & Roll -puolustus",
        "offensive_rebound": "Hyökkäyslevypallot",
        "defensive_rebound": "Puolustuslevypallot",
        "3pt_made": "Onnistuneet 3p heitot",
        "2pt_made": "Onnistuneet 2p heitot",
        "dunk": "Donkit",
        "fast_break": "Nopeat hyökkäykset",
    },
}

COLUMN_LABELS: dict[str, dict[str, str]] = {
    "en": {
        "period": "Period",
        "game_clock": "Game clock",
        "video_timestamp": "Video timestamp",
        "team": "Team",
        "player_number": "#",
        "player_name": "Player",
        "event_type": "Event type",
        "description": "Description",
        "verified_status": "Verified",
        "video_end_timestamp": "End time",
        "category": "Category",
        "sub_type": "Subtype",
        "outcome": "Outcome",
    },
    "fi": {
        "period": "Erä",
        "game_clock": "Pelikello",
        "video_timestamp": "Videon aikaleima",
        "team": "Joukkue",
        "player_number": "Nro",
        "player_name": "Pelaaja",
        "event_type": "Tapahtumatyyppi",
        "description": "Kuvaus",
        "verified_status": "Tarkistettu",
        "video_end_timestamp": "Päättymisaika",
        "category": "Kategoria",
        "sub_type": "Alatyyppi",
        "outcome": "Lopputulos",
    },
}

STATS_COLUMN_LABELS: dict[str, dict[str, str]] = {
    "en": {
        "player": "Player",
        "events": "Events",
        "points": "Points",
        "field_goals": "Field goals",
        "field_goal_attempts": "FG attempts",
        "fg_pct": "FG%",
        "threes_made": "3-pointers made",
        "three_attempts": "3-point attempts",
        "free_throws_made": "Free throws made",
        "free_throw_attempts": "FT attempts",
        "assists": "Assists",
        "rebounds": "Rebounds",
        "steals": "Steals",
        "blocks": "Blocks",
        "turnovers": "Turnovers",
        "fouls": "Fouls",
        "x": "Court width (ft)",
        "y": "Distance from basket (ft)",
        "zone": "Zone",
        "result": "Result",
        "period": "Period",
        "game_clock": "Game clock",
        "description": "Description",
    },
    "fi": {
        "player": "Pelaaja",
        "events": "Tapahtumat",
        "points": "Pisteet",
        "field_goals": "Kenttäheitot",
        "field_goal_attempts": "KH-yritykset",
        "fg_pct": "KH %",
        "threes_made": "3p sisään",
        "three_attempts": "3p-yritykset",
        "free_throws_made": "Vapaaheitot sisään",
        "free_throw_attempts": "VH-yritykset",
        "assists": "Syötöt",
        "rebounds": "Levypallot",
        "steals": "Riistot",
        "blocks": "Torjunnat",
        "turnovers": "Menetykset",
        "fouls": "Virheet",
        "x": "Kentän leveys (jalka)",
        "y": "Etäisyys korista (jalka)",
        "zone": "Vyöhyke",
        "result": "Tulos",
        "period": "Erä",
        "game_clock": "Pelikello",
        "description": "Kuvaus",
    },
}

SHOT_ZONE_LABELS: dict[str, dict[str, str]] = {
    "en": {
        "rim": "Rim",
        "mid_range": "Mid-range",
        "three_point": "Three-point",
        "free_throw": "Free throw",
    },
    "fi": {
        "rim": "Kori",
        "mid_range": "Keski-alue",
        "three_point": "Kolmen pisteen viiva",
        "free_throw": "Vapaaheitto",
    },
}

SHOT_RESULT_LABELS: dict[str, dict[str, str]] = {
    "en": {"Made": "Made", "Missed": "Missed", "Unknown": "Unknown"},
    "fi": {"Made": "Sisään", "Missed": "Ohi", "Unknown": "Tuntematon"},
}


def normalize_language(language: str | None) -> str:
    """Return a validated language code (`en` or `fi`), defaulting to English."""
    if language in SUPPORTED_LANGUAGES:
        return language
    return DEFAULT_LANGUAGE


def t(key: str, language: str = DEFAULT_LANGUAGE, **kwargs: Any) -> str:
    """Translate a UI message key for the selected language."""
    lang = normalize_language(language)
    template = TRANSLATIONS[lang].get(key) or TRANSLATIONS[DEFAULT_LANGUAGE].get(key, key)
    return template.format(**kwargs) if kwargs else template


def get_event_type_labels(language: str = DEFAULT_LANGUAGE) -> dict[str, str]:
    """Return localized event type labels for the selected language."""
    return EVENT_TYPE_LABELS[normalize_language(language)]


def get_column_labels(language: str = DEFAULT_LANGUAGE) -> dict[str, str]:
    """Return localized event table column labels for the selected language."""
    return COLUMN_LABELS[normalize_language(language)]


def get_stats_column_labels(language: str = DEFAULT_LANGUAGE) -> dict[str, str]:
    """Return localized statistics table and chart column labels."""
    return STATS_COLUMN_LABELS[normalize_language(language)]


def get_shot_zone_labels(language: str = DEFAULT_LANGUAGE) -> dict[str, str]:
    """Return localized shot-zone labels."""
    return SHOT_ZONE_LABELS[normalize_language(language)]


def get_shot_result_labels(language: str = DEFAULT_LANGUAGE) -> dict[str, str]:
    """Return localized shot-result labels."""
    return SHOT_RESULT_LABELS[normalize_language(language)]


def language_from_query_value(value: Any) -> str | None:
    """Map a `?lang=` query-param value to a stable language code.

    Accepts the stable codes (`en`, `fi`), display labels (`English`, `Suomi`),
    and English/Finnish names so legacy `?lang=Suomi` URLs keep working.
    """
    raw = value[0] if isinstance(value, (list, tuple)) and value else value
    token = str(raw or "").strip().lower()
    if token in ("en", "english"):
        return "en"
    if token in ("fi", "suomi", "finnish"):
        return "fi"
    return None


_FI_DESCRIPTION_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("Defensive rebound", "Puolustuslevypallo"),
    ("Offensive rebound", "Hyökkäyslevypallo"),
    ("Personal foul", "Henkilökohtainen virhe"),
    ("Foul drawn", "Virheen hankinta"),
    ("Free throw", "Vapaaheitto"),
    ("Jump ball", "Kiistapallo"),
    ("pull-up jump shot", "pysähdyshyppyheitto"),
    ("driving layup", "ajo layup"),
    ("jump shot", "hyppyheitto"),
    ("ball handling", "pallon käsittely"),
    ("bad pass", "harhasyöttö"),
    ("out of bounds", "rajan yli"),
    ("Turnover", "Menetys"),
    ("traveling", "askelvirhe"),
    ("backcourt", "takakenttä"),
    ("Steal", "Riisto"),
    ("Assist", "Syöttö"),
    ("Block", "Torjunta"),
    ("Timeout", "Aikalisä"),
    ("Substitution", "Vaihto"),
    ("floater", "leijuri"),
    ("layup", "layup"),
    ("hook", "kauhaisu"),
    ("dunk", "donkki"),
    ("(made)", "(sisään)"),
    ("(missed)", "(ohi)"),
)
_FI_POINTS_RE = re.compile(r"\b([23])\s*p(?:t)?\b", re.IGNORECASE)


def translate_event_description(
    text: str, event_type: str = "", language: str = DEFAULT_LANGUAGE
) -> str:
    """Localize a stored play-by-play description for chapter/clip labels.

    English descriptions are returned unchanged. For Finnish, common Basket.fi
    action phrases are translated; unknown descriptions fall back to the
    localized event-type label so Finnish chapters do not show English text.
    """
    source = str(text or "").strip()
    if normalize_language(language) != "fi":
        return source
    if not source:
        return EVENT_TYPE_LABELS["fi"].get(str(event_type or "").strip(), source)

    translated = _FI_POINTS_RE.sub(lambda m: f"{m.group(1)} pisteen", source)
    for english, finnish in _FI_DESCRIPTION_REPLACEMENTS:
        translated = translated.replace(english, finnish)
    if translated != source:
        return translated

    fallback = EVENT_TYPE_LABELS["fi"].get(str(event_type or "").strip(), "")
    return fallback or source
