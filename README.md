# Oulun NMKY – Basketball Video Analysis Tool (Phase 1 MVP)

A lightweight local Streamlit web application for basketball coaching video analysis, built for **Oulun NMKY**. The user interface defaults to **English** and includes a sidebar language switcher (**English / Suomi**) synced with URL query parameters (`?lang=en` / `?lang=fi`). All code, identifiers, comments, and documentation are in English.

## Features (Phase 1)

1. **Basket.fi & AI Video Ingestion (`src/scraper.py`, `src/ai_coach.py`)**
   - **Direct API Integration (No Headless Browser Required):** Queries Basket.fi's WordPress REST proxy (`basket.fi/wp-json/basket/v1/pena-api`) to list division/season matches and Sportradar Connect's Embeddable UI API (`embed-api.eui.connect.sportradar.com/v1/embed/322/fixture_detail`) to fetch full structured Play-by-Play JSON.
   - **AI Smart Coaching Assistant (`src/ai_coach.py`):** Direct video action recognition using Gemini 3.8 Flash (or configured multimodal model). Recognizes tactical ball-screen defense (Pick-and-Roll coverages: Drop, Switch, Hedge, Blitz, Ice), player spotlight tracking (steals, offensive rebounds, putbacks, contests for #3, #8, etc.), full-game highlights (3-pointers, dunks, blocks, fast breaks), or custom coach prompts. Automatically produces events with exact video timestamps, bypassing the need for external play-by-play data or clock synchronization.
   - **Fast Cloud Optimization:** Uses FFmpeg to downsample 2.5 GB games down to ~100 MB at 1 fps/720p without audio, reducing upload times to 15–30 seconds.
   - **Offline / Fallback Text Parser:** Reliable multi-format regex parser for copy-pasted Play-by-Play logs directly from the browser (`Liitä otteluseurannan teksti tähän`).
   - **Phase 2 Ready Schema:** Stores events in JSON/CSV with columns:
     `period`, `game_clock`, `video_timestamp`, `team`, `player_number`, `player_name`, `event_type`, `description`, `verified_status` (default: `"pending"`), plus coaching metadata (`video_end_timestamp`, `category`, `sub_type`, `outcome`).
   - **Strict team filtering:** When "Only Oulun NMKY events" is enabled and no event matches, the event table is empty. The app never falls back to showing the opponent's events silently.

2. **Clock Synchronization (`src/sync.py`)**
   - Maps FIBA countdown game clocks (`10:00 -> 00:00` for Q1–Q4, `05:00 -> 00:00` for Overtime) to video timestamps (`HH:MM:SS`).
   - Supports per-period start timestamps with linear interpolation, plus optional period end timestamps or real-time stretch multipliers to compensate for clock stoppages.
   - **In-period checkpoints:** up to three extra `(game clock, video timestamp)` anchors per period create a piecewise-linear mapping for games with irregular stoppages. Game clocks must decrease and video timestamps must increase within the period span.
   - **Manual adjustments:** a per-event offset in seconds is applied after synchronization; adjusted rows are marked in the table and both checkpoints and offsets are saved in the project manifest.
   - **Automatic clock sync (Gemini 4 Neon vision, `src/vision_sync.py`):**
      - **Root cause:** FIBA countdown game clocks stop for whistles, fouls, free throws, and timeouts while the video timeline runs continuously, causing pure linear interpolation to drift.
      - **Scoreboard scanning:** Samples frames at `auto_sync_interval` (15–120 s, default 30 s) using FFmpeg cropped to the configured scoreboard box (`auto_sync_crop_x/y/w/h`), reads visible clocks with Gemini 4 Neon vision over the REST API, and proposes period start/end anchors plus up to 3 strictly monotonic checkpoints per period.
      - **Human-in-the-loop review:** Suggestions are **always** shown in an editable review table (`auto_sync_review_editor`) and are never applied automatically—you must click **Apply selected proposals** and then **Synchronize timestamps** (`btn_sync_clocks`) to update events.
      - **API key & offline fallback:** Requires internet access and a Gemini API key (`auto_sync_api_key` in session memory or `GEMINI_API_KEY` env var); the key is never logged or persisted in `ProjectState` manifests (only non-secret `auto_sync_settings` are saved). Without an API key, scanning is disabled and manual synchronization continues to work fully offline.
      - **Cost, latency & cancellation tradeoffs:** Smaller sample intervals increase checkpoint granularity at higher API call volume, cost, and scan duration. Scanning runs synchronously, so clicking **Cancel scan** (`auto_sync_cancel_btn`) sets a `threading.Event` checked *between* frames and API requests rather than preempting an in-flight call mid-flight.

3. **Lightweight Video Cutting & Outputs (`src/video_processor.py`)**
   - Designed for a Windows 11 laptop without a dedicated GPU reading ~2.5 GB match videos from an Unraid NAS over 2.5GbE SMB.
   - Uses fast input seeking (`-ss` before `-i`) and stream copy (`-c copy`) into a local temporary SSD directory before concatenating and writing the final `.mp4` once to the NAS.
   - **Output 1:** Copy-pasteable **YouTube Chapters** (`MM:SS - #Number Player: Event`, switching automatically to `H:MM:SS` beyond 1 hour). The first chapter always starts at `00:00`, and chapters shorter than 10 seconds are merged into the previous one while keeping at least three chapters when the source data allows it.
   - **Output 2:** Player/event-filtered **Highlight Compilation (`.mp4`)** with configurable pre-roll (default `7s`), post-roll (default `4s`), overlap merging, and optional re-encode fallback. Clip labels follow the selected UI language.
   - **Output 3 (Full-Game YouTube Cut & AI Condensed Game):** Trim a raw match recording to keep only active game periods (Q1–Q4 + optional OT). Includes **AI Auto-Detection (Gemini 3.8 Flash)** to automatically locate the opening tip-off (starting 15s before) and cut out timeouts, team huddles, quarter breaks, and halftime with zero re-encoding loss (`-c copy`), generating matching YouTube Chapters mapped onto the trimmed timeline.
   - **Clip preview:** one cached thumbnail per planned clip plus an optional three-second preview of the first clip. Thumbnails are cached by video path, modification time, and seek second, so replacing a recording does not reuse stale frames.
   - **Render cancellation:** the **Cancel render** button sets a `threading.Event` that `create_highlight_reel()` checks between steps and forwards to FFmpeg; cancellation raises a localized error and always removes temporary segments. Rendering is still synchronous in this phase, so moving it to a background worker is a later task.
   - FFmpeg availability and generated thumbnails are cached with Streamlit `st.cache_data` to avoid repeated subprocess calls on every rerun.

4. **Project Files (`src/project.py`)**
   - **Save project / Load project** in the sidebar stores the whole editing session in one versioned JSON manifest: match info, events, period anchors, clock scale, video paths, trim pads, clip rolls and active filters.
   - The canonical event schema is unchanged. Loading normalizes records through `ensure_event_schema()` and immediately re-applies clock synchronization.
   - Future manifest versions are rejected with a clear localized error; missing optional keys fall back to current defaults.

5. **Statistics & Shot Chart (`src/analytics.py`)**
   - A collapsed **Statistics** expander on the export tab shows a per-player summary (events, points, field goals, 3-pointers, free throws, assists, rebounds, steals, blocks, turnovers, fouls) and an approximate field-goal shot chart.
   - `enrich_events()` adds derived columns to a *copy* of the events; the canonical `EVENT_COLUMNS` schema is never changed. `player_summary()` and `shot_chart_data()` aggregate from those derived columns.
   - Shot locations are inferred from English/Finnish event descriptions into four zones (rim, mid-range, three-point, free throw) and placed at deterministic approximate half-court coordinates. Free throws are excluded from the field-goal chart. All labels follow the selected UI language.

6. **Optional YouTube Upload — Full-Game Cut Only, Always Unlisted (`src/youtube_upload.py`, `src/session_store.py`)**
   - **Tab 1 only:** the full-game export card has an optional **Upload to YouTube (optional, unlisted)** section. Privacy is fixed to **Unlisted** (`privacyStatus: "unlisted"`): anyone with the link can view the video, but it is not public and does not appear in search results or on the channel page. The upload uses category Sports (`17`) and declares the video as not made for kids.
   - **Two ways to upload:** after rendering, edit the prefilled title/description and click **Upload to YouTube (unlisted)** (returns a `https://youtu.be/...` watch link and a YouTube Studio link); or tick **Upload to YouTube (unlisted) after rendering** for one-click render + upload. The title defaults to `Home – Away – Full game`, and the description is prefilled with match header, score, venue, date, competition and the YouTube chapters (both follow the match/chapters until edited by hand).
   - **Google Cloud setup (once):** create a Google Cloud project, enable **YouTube Data API v3**, and create an OAuth client ID of type **Desktop app**. Paste the Client ID and Client Secret into the YouTube setup expander in Tab 1, or set the `YOUTUBE_CLIENT_ID` and `YOUTUBE_CLIENT_SECRET` environment variables (values entered in the UI take precedence per field). If the OAuth consent screen is in **Testing** mode, add the Google account you sign in with as a test user.
   - **OAuth flow:** clicking **Connect to YouTube** opens Google sign-in in the system browser via an ephemeral loopback listener on `http://127.0.0.1:<random port>/` (no redirect URI registration needed; `state` is verified on the callback; `access_type=offline` + `prompt=consent` to obtain a refresh token). If the browser cannot open automatically, the card shows a manual **Open Google sign-in** link plus **I've signed in — finish connection** and **Cancel** buttons.
   - **Scopes:** `https://www.googleapis.com/auth/youtube.upload` and `https://www.googleapis.com/auth/youtube.readonly` (read-only is used only to display the channel name; a failing channel lookup never blocks connecting).
   - **Local storage & secrets:** credentials and tokens are never written to project manifests or `autosave.json`. *Remember YouTube client credentials on this device* (on by default) stores the OAuth client ID/secret only in the per-user `settings.json`; *Stay connected on this device* stores the OAuth token only in the per-user `youtube_token.json` (`%LOCALAPPDATA%\klip_editor\` on Windows, `~/.klip_editor/` elsewhere). Unchecking the latter deletes the stored token; **Disconnect** revokes the grant with Google (best effort) and deletes the local token. Expired access tokens are refreshed automatically from the stored refresh token.
   - **Resumable upload:** uploads the rendered MP4 in 8 MiB chunks with a progress bar, **Cancel upload** between chunks, and automatic retry with backoff + resumable status queries for transient network/5xx errors. Errors (missing credentials, cancelled sign-in, timeout, expired/revoked connection, quota, network, expired upload session) are mapped to localized English/Finnish messages.
   - **Quota & dependencies:** no extra pip packages are required (OAuth and resumable upload use `requests` directly). Each upload (`videos.insert`) costs **1,600 quota units**; Google's default quota of 10,000 units/day allows about 6 uploads per day per project.

## Project Structure

```text
.
├── app.py                    # Streamlit UI (English / Finnish switcher)
├── requirements.txt          # Python dependencies
├── run_app.bat               # Windows one-click launcher
├── Dockerfile                # Linux/Unraid container image (Python + FFmpeg)
├── docker-entrypoint.sh      # PUID/PGID mapping and privilege drop
├── .dockerignore / .gitignore
├── .github/workflows/publish-image.yml  # Builds and pushes the GHCR image
├── .github/workflows/ci.yml             # GitHub-hosted pytest CI ("tests" check)
├── .github/workflows/issue-agent.yml    # Issue resolver on the Unraid dev VM
├── .opencode/agents/issue-resolver.md   # OpenCode issue-resolver agent
├── AGENTS.md                # Project rules for AI agents
├── opencode.jsonc           # OpenCode project configuration (default model)
├── docs/issue-automation.md # Dev VM and issue automation documentation
├── unraid/
│   ├── klip-editor.xml       # Unraid Docker template (LAN, YouTube disabled)
│   ├── klip-editor.png       # Template icon
│   └── README.md             # Step-by-step Unraid install guide
├── data/                     # Saved intermediate match JSON/CSV files
├── src/
│   ├── __init__.py
│   ├── runtime_config.py     # Optional container path / YouTube enable overrides
│   ├── i18n.py               # English / Finnish UI translation catalog
│   ├── scraper.py            # Basket.fi / Sportradar API & PBP text parser
│   ├── ai_coach.py           # Gemini video analysis & highlight suggestions
│   ├── sync.py               # Game clock -> video timestamp interpolation
│   ├── analytics.py          # Event identity, player summary & approximate shot chart
│   ├── project.py            # Versioned save/load of the full editing session
│   ├── session_store.py      # Per-user autosave, opt-in settings & YouTube token file
│   ├── file_browser.py       # In-app folder/video picker dialog
│   ├── vision_sync.py        # Scoreboard clock vision scanner & checkpoint proposer
│   ├── video_processor.py    # FFmpeg clipping, concat & YouTube Chapters
│   └── youtube_upload.py     # OAuth loopback flow, metadata & resumable unlisted upload
└── tests/
    ├── test_pipeline.py      # End-to-end automated verification tests
    ├── test_ai_coach.py      # AI coach parsing/planning tests
    ├── test_session_store.py # Autosave/settings/token persistence tests
    ├── test_ui_fixes.py      # UI regression tests (AppTest + helpers)
    └── test_youtube_upload.py # YouTube OAuth, metadata, upload & UI flow tests
```

## Setup & Running

```powershell
# Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Launch the web application
streamlit run app.py
```

Or double-click `run_app.bat` on Windows.

## Unraid / Docker (first phase)

The project can be installed on an existing Unraid server as a Docker container. The first phase is LAN-only and has YouTube upload disabled:

- Streamlit runs on port `8501`; FFmpeg is included in the image.
- `/mnt/user/basketball/download` is mounted read-only at `/videos` (video picker start folder).
- `/mnt/user/basketball/output` is mounted read-write at `/output` (default render/project folder).
- Autosave, settings and saved event data persist under `/mnt/user/appdata/klip-editor`; scratch space uses `/mnt/user/appdata/klip-editor/scratch`.
- `KLIP_EDITOR_YOUTUBE_ENABLED=0` hides the YouTube upload card and OAuth client settings. YouTube returns later with a remote-browser OAuth flow; local Windows installs keep upload enabled and unchanged.
- The same optional environment overrides (`KLIP_EDITOR_STATE_DIR`, `KLIP_EDITOR_DATA_DIR`, `KLIP_EDITOR_OUTPUT_DIR`, `KLIP_EDITOR_VIDEOS_DIR`, `KLIP_EDITOR_YOUTUBE_ENABLED`) work in any Docker deployment.

Push the project to GitHub and let the included Actions workflow publish `ghcr.io/janimkilponen-glitch/klip-editor:latest`, make the GHCR package public, copy `unraid/klip-editor.xml` to Unraid, and start it from **Docker → Add Container**. Full steps, Tailscale/public-access notes, verification and troubleshooting are in [`unraid/README.md`](unraid/README.md).

## Automated issue resolution (Unraid dev VM)

New issues can be analyzed, implemented, tested, and turned into a PR by OpenCode running on an Ubuntu 24.04 development VM on Unraid. The agent follows [`AGENTS.md`](AGENTS.md) (English/Finnish i18n, real-browser verification for UI changes, offline tests) and runs `.github/workflows/issue-agent.yml` on a dedicated self-hosted runner. When tests pass it opens a PR with `Fixes #<number>`, starts GitHub-hosted CI, and enables squash auto-merge; once the required `tests` check passes, the PR merges, the issue closes as completed, and the container image publish workflow is started on `main`.

- Issues opened by the repository owner or collaborators trigger automatically. External issues wait for a maintainer to add the `ai:ready` label.
- Default model: `opencode/deepseek-v4.1-flash-free` (free, no API key). See [`docs/issue-automation.md`](docs/issue-automation.md) for architecture, labels, security model, VM details, and how to switch providers.

## Testing

```powershell
# Offline by default — API responses are captured in tests/fixtures/
pytest -q
```

The Basket.fi / Sportradar integration test uses recorded JSON fixtures, so the suite needs no network access. The real API smoke test is opt-in:

```powershell
$env:RUN_LIVE_TESTS = "1"
pytest -m live
```

`tests/test_pipeline.py::test_i18n_keys_complete` fails if a UI key is added to only one of the English/Finnish catalogs in `src/i18n.py`.

`tests/test_youtube_upload.py` exercises the YouTube feature fully offline: Google token/upload endpoints are replaced with scripted fakes, the OAuth loopback listener is tested against real localhost requests, and the storage tests use a temporary `KLIP_EDITOR_STATE_DIR`. No Google credentials are needed to run the suite. The only untested part without real credentials is a live Google sign-in and real upload to a YouTube channel.
