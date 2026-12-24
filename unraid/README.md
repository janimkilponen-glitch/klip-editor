# Running the Klip Editor on Unraid (first phase)

The first Unraid phase is a **LAN-only Docker install**:

- Streamlit is served on port **8501**.
- **YouTube upload is hidden** with `KLIP_EDITOR_YOUTUBE_ENABLED=0`. The current Desktop-app loopback OAuth flow cannot complete when the browser is on another computer, so upload/OAuth settings stay off until a remote-browser (web) OAuth flow is added later.
- Match recordings are read from `/mnt/user/basketball/download` and outputs are written to `/mnt/user/basketball/output`.
- Tailscale can be added later without changing the container. Do not port-forward 8501 directly to the internet; use Tailscale or an authenticated HTTPS reverse proxy.

## Volumes and paths

| Unraid host path | Container path | Mode | Purpose |
|---|---|---|---|
| `/mnt/user/appdata/klip-editor` | `/state` | rw | `autosave.json`, optional `settings.json` (and later the YouTube token) |
| `/mnt/user/appdata/klip-editor/data` | `/data` | rw | Saved match event JSON/CSV files |
| `/mnt/user/appdata/klip-editor/scratch` | `/scratch` | rw | `TMPDIR` for FFmpeg clip segments and thumbnails — allow several GB free on a fast pool and exclude it from appdata backups |
| `/mnt/user/basketball/download` | `/videos` | ro | Downloaded match recordings; the in-app video picker starts here |
| `/mnt/user/basketball/output` | `/output` | rw | Rendered highlight reels, full-game cuts and saved project JSON files |

Inside the app, use container paths such as `/videos/game.mp4` and `/output`; the browser lists the mounted volumes directly, so match videos are never uploaded through the browser. The `.gitignore`/`.dockerignore` files keep local videos, outputs, virtualenvs and state files out of Git and the image.

## 1. Build and publish the image

Unraid pulls the image from a registry. The included GitHub Actions workflow builds `linux/amd64` and pushes it to GitHub Container Registry under the `janimkilponen-glitch` owner:

1. Create an empty GitHub repository named `klip-editor` under `janimkilponen-glitch`, then push this project. The folder is not a Git repository yet, and Git is not currently installed on this PC — install Git for Windows first (`winget install --id Git.Git -e`, then open a new terminal), then from the project folder:

   ```powershell
   git init
   git add .
   git commit -m "Add Unraid packaging"
   git branch -M main
   git remote add origin https://github.com/janimkilponen-glitch/klip-editor.git
   git push -u origin main
   ```

2. On GitHub open **Actions → Publish container image → Run workflow** (or just push to `main`). The image is published as:

   ```text
   ghcr.io/janimkilponen-glitch/klip-editor:latest
   ```

3. Open the package on GitHub (**Packages → klip-editor → Package settings**) and change its visibility to **Public**, otherwise Unraid cannot pull it without registry credentials. No API keys are baked into the image; enter them in the app later.

If you prefer building locally with Docker Desktop:

```powershell
docker build --platform linux/amd64 -t ghcr.io/janimkilponen-glitch/klip-editor:latest .
docker login ghcr.io
docker push ghcr.io/janimkilponen-glitch/klip-editor:latest
```

The template `unraid/klip-editor.xml` is already configured for `janimkilponen-glitch` (image, registry, icon, support/project links and `TemplateURL`). Nothing needs replacing there; if you rename the repository or owner later, update those URLs.

## 2. Prepare the folders on Unraid

From an Unraid terminal (SSH or the web terminal):

```sh
mkdir -p /mnt/user/appdata/klip-editor/data \
         /mnt/user/appdata/klip-editor/scratch \
         /mnt/user/basketball/download \
         /mnt/user/basketball/output
chown -R 99:100 /mnt/user/appdata/klip-editor /mnt/user/basketball/output
```

Put the downloaded game recordings in `/mnt/user/basketball/download`. The container mounts that folder **read-only**, so the app only reads recordings and writes results to `/mnt/user/basketball/output`.

The scratch folder holds temporary FFmpeg clip segments during renders. A full game is split into many segments, so keep several GB free on a fast pool (for example a cache pool backing appdata) and exclude `appdata/klip-editor/scratch` from backups.

## 3. Add the container to Unraid

### Using the template (recommended)

1. Copy the edited template to Unraid's user template folder. From the project folder on your PC:

   ```powershell
   scp unraid\klip-editor.xml root@<UNRAID-IP>:/boot/config/plugins/dockerMan/templates-user/my-klip-editor.xml
   ```

2. In Unraid open **Docker → Add Container**. Under **Template** select `klip-editor` (if it is not listed, reload the Docker page).
3. Confirm these values and click **Apply**:
   - Repository: `ghcr.io/janimkilponen-glitch/klip-editor:latest`
   - WebUI port: `8501`
   - Volumes and environment variables from the table above and the template (`PUID=99`, `PGID=100`, `TZ=Europe/Helsinki`, `KLIP_EDITOR_YOUTUBE_ENABLED=0`).
4. Wait for the image to pull and the container to start. The Unraid WebUI button opens `http://<UNRAID-IP>:8501/`.

### Manual alternative

If you prefer not to copy the XML, use **Docker → Add Container** and enter the same repository, port, five path mappings and environment variables manually.

## 4. Verify

1. Open `http://<UNRAID-IP>:8501/`. The health endpoint `http://<UNRAID-IP>:8501/_stcore/health` should return `ok`, and **Docker → Logs** should show Streamlit running.
2. Open the **Settings** gear in the sidebar. It should show language, Gemini API key, and **System status: FFmpeg available**, with **no YouTube API setup section**. The YouTube upload card is absent from Tab 1. The Gemini key is optional unless you use AI features; if you enable *Remember API key*, it is stored in `/state/settings.json` on appdata.
3. On Tab 1 click the video browse button. The picker should open in `/videos`, showing recordings from `/mnt/user/basketball/download`. Output folders default to `/output`.
4. Render a short test highlight and confirm the file appears in `/mnt/user/basketball/output`.
5. Refresh the page and restart the container; autosave and remembered settings should survive. State lives under `/mnt/user/appdata/klip-editor`.

## 5. Access later

- **LAN:** `http://<UNRAID-IP>:8501/`. There is no application login; keep it on the trusted LAN.
- **Tailscale:** install the Tailscale plugin on Unraid and Tailscale on the client device, then open `http://<unraid-tailscale-ip-or-magicdns>:8501/`. No container changes are needed. Use Tailscale ACLs to control which devices/users can reach the server, since the app itself is not multi-user authenticated or per-user isolated.
- **Public access (later):** put it behind SWAG or Nginx Proxy Manager with HTTPS, WebSocket upgrade headers, `proxy_buffering off`, long read timeouts, and an authentication layer. Do not expose port 8501 directly.
- **YouTube upload (later):** requires a code change to support a remote-browser OAuth callback (web OAuth client with an HTTPS redirect URI). Until then keep `KLIP_EDITOR_YOUTUBE_ENABLED=0`; changing it to `1` on Unraid does not make the Desktop-app loopback flow work from a remote browser. The Windows/local setup keeps YouTube upload enabled by default.

## Updating

Push changes to GitHub, wait for the **Publish container image** workflow to finish, then in Unraid open **Docker**, click `klip-editor`, and choose **Force Update** (or update through Community Applications if you later publish it there). Files under `/state`, `/data` and `/output` persist across updates.

## Troubleshooting

- **Permission denied writing output or state:** stop the container and run `chown -R 99:100 /mnt/user/appdata/klip-editor /mnt/user/basketball/output`, or change `PUID`/`PGID` to the owner of those folders.
- **Render fails with no space left:** free space in `/mnt/user/appdata/klip-editor/scratch`, or point the Scratch volume at another fast-pool folder and update `TMPDIR` to match.
- **Port 8501 already in use:** change the WebUI port in the template/UI and re-apply.
- **Image pull fails:** confirm the image name matches your registry path and that the GHCR package is public (or that Unraid is logged in to the registry).
- **A video path from an old Windows project is missing:** re-select the recording under `/videos`; Windows UNC paths such as `\\UNRAID\basketball\download\...` do not exist inside the container.
