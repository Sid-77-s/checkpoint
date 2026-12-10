# Deploying Magic Mirror to `loadingg.xyz` (Cloudflare Pages)

This guide deploys the **Magic Mirror** static frontend (`frontend/dist`) to **Cloudflare Pages** on the **100% free tier** with zero paid APIs and zero required API keys.

- **Local Python Engine** runs the full terminal Magic Mirror pipeline (`mirror_server.py` — OpenCV + MediaPipe/YOLO + `faster-whisper` + `FastProcessor` + Ollama `qwen2.5:3b` + `MultimodalRuntime` + `SoftwareRenderer3D`) and activates automatically whenever `/api/health` returns valid `BackendHealthStatus` JSON (`http://127.0.0.1:8765`, `?backend=<tunnel-url>`, `localStorage`, or `/runtime-config.json`).
- **Public Web Mode** (`Web Edge Engine`) is the browser-only fallback when no Python backend is reachable.

---

## 1. Git Remote & Deployment Policy

- **NEVER** push to `origin` (`Yash-P29/Magic_Mirror_NLP-Visualisation.git`) or `sid-origin` (`Sid-77-s/magic-mirror.git`), and **NEVER** push submodule commits to `MagicMirror_Visualisation`.
- Source commits belong **ONLY** on `ediiexperiments` (`git push ediiexperiments main`).
- Static frontend deployments use Wrangler direct upload (`deploy_loadingg.ps1` or `start_magic_mirror_live.ps1`) against `frontend/dist`.

---

## 2. Current DNS State & Cloudflare Pages Setup

1. **Current DNS state**: `loadingg.xyz` currently resolves via a legacy `A` record to **`54.67.87.110`**.
2. **Create / verify the Cloudflare Pages project**:
   - Open the **Cloudflare Dashboard** -> **Workers & Pages** -> **Create** -> **Pages** -> **Direct Upload** (or create project `magic-mirror-loadingg`).
   - Project name: **`magic-mirror-loadingg`** (default hostname: `magic-mirror-loadingg.pages.dev`).
   - Build output directory (if configured in dashboard): `frontend/dist`.
3. **Update DNS for `loadingg.xyz` and `www.loadingg.xyz`**:
   - In **Workers & Pages -> `magic-mirror-loadingg` -> Custom domains**, add **`loadingg.xyz`** and **`www.loadingg.xyz`**.
   - In **Cloudflare DNS -> Records** for `loadingg.xyz`:
     - **Delete** the legacy `A` record pointing to **`54.67.87.110`**.
     - Ensure the root apex record **`@` (`loadingg.xyz`)** is a **`CNAME`** (Cloudflare automatically applies **CNAME flattening / ALIAS** at the zone apex) pointing to **`magic-mirror-loadingg.pages.dev`** with Proxy status **Proxied** (orange cloud).
     - Ensure **`www`** (`www.loadingg.xyz`) is a **`CNAME`** pointing to **`magic-mirror-loadingg.pages.dev`** with Proxy status **Proxied** (orange cloud).

---

## 3. HTTPS & SSL/TLS (Required for Camera & Microphone)

Browsers strictly block `navigator.mediaDevices.getUserMedia` (camera and microphone capture) on insecure HTTP origins. Configure Cloudflare SSL/TLS before testing on `loadingg.xyz`:

1. Go to **SSL/TLS -> Overview** and set encryption mode to **Full (strict)**.
2. Go to **SSL/TLS -> Edge Certificates** and enable:
   - **Always Use HTTPS** (On)
   - **Automatic HTTPS Rewrites** (On)
   - **Minimum TLS Version**: `TLS 1.2`

---

## 4. Dry-Run Validation & Live Deployment

Run the deployment script from `d:\Sem_5\EDI` in PowerShell.

### Step 4.1: Run Dry-Run Verification First

```powershell
cd d:\Sem_5\EDI
.\deploy_loadingg.ps1 -DryRun
```

What `-DryRun` checks automatically:
- Runs `npm run test:unit` in `frontend/` (pass `-SkipTests` only if tests were just run).
- Runs `npm run build` in `frontend/` (syncs and validates all 220 `.glb` models, typechecks, and emits `frontend/dist/`).
- Verifies `frontend/dist/_headers`, `frontend/dist/index.html`, and `frontend/dist/assets/manifest.json` exist.
- Verifies **exactly 220** `.glb` files exist in `frontend/dist/assets/models/`.
- Verifies **every file** in `frontend/dist/` is strictly `< 25 MiB` (`26,214,400` bytes — Cloudflare Pages hard per-file limit, ensuring oversized `.wasm` binaries or bundles are never shipped).

### Step 4.2: Authenticate Wrangler (One-Time)

```powershell
npx wrangler login
```

*(Alternatively, for non-interactive shells, set `$env:CLOUDFLARE_API_TOKEN` and `$env:CLOUDFLARE_ACCOUNT_ID`.)*

### Step 4.3: Deploy to Cloudflare Pages

```powershell
cd d:\Sem_5\EDI
.\deploy_loadingg.ps1
```

This runs `npx wrangler pages deploy frontend/dist --project-name magic-mirror-loadingg --branch main` without touching git remotes or running `git push`.

Optional flags for `deploy_loadingg.ps1`:
- `-SkipTests`: skip `npm run test:unit` before building.
- `-DryRun` / `-SkipDeploy`: build and validate `frontend/dist` without uploading to Wrangler.
- `-BackendUrl "https://<tunnel>.trycloudflare.com"`: writes `frontend/dist/runtime-config.json` (`{ "backendUrl": "..." }`) **after** `npm run build` (since Vite sets `emptyOutDir: true`) so static Pages visitors automatically connect to your live Python backend.

---

## 5. Verifying `_headers` (`Permissions-Policy` & `Cache-Control`)

`frontend/public/_headers` is copied automatically to `frontend/dist/_headers` during `vite build`. After DNS propagates, verify the live response headers:

```powershell
# Verify security/media permissions and no-cache HTML headers on root
curl.exe -sI https://loadingg.xyz/

# Verify manifest no-cache header
curl.exe -sI https://loadingg.xyz/assets/manifest.json

# Verify 1-year immutable cache header on a curated 3D model
curl.exe -sI https://loadingg.xyz/assets/models/astronomy/saturn.glb
```

Expected key headers:
- On `/` and `/index.html`:
  - `Permissions-Policy: camera=(self), microphone=(self)`
  - `X-Content-Type-Options: nosniff`
  - `Referrer-Policy: strict-origin-when-cross-origin`
  - `Cache-Control: no-cache, no-store, must-revalidate`
- On `/assets/manifest.json`:
  - `Cache-Control: no-cache`
- On `/assets/models/*`, `/assets/*.woff2`, `/assets/*.woff`:
  - `Cache-Control: public, max-age=31536000, immutable`

---

## 6. Live Full-Stack Mode via Cloudflare Tunnel + Pages (`start_magic_mirror_live.ps1`)

To expose your **real terminal Magic Mirror** (`mirror_server.py`) over HTTPS on `https://magic-mirror-loadingg.pages.dev/` (and `https://loadingg.xyz/`) using a free Cloudflare Quick Tunnel:

### Architecture

1. `mirror_server.py` runs locally on `http://127.0.0.1:8765` with CORS enabled for `magic-mirror-loadingg.pages.dev`, `loadingg.xyz`, and localhost origins, plus `POST /api/mirror/audio` for remote browser mic WAV capture.
2. `cloudflared.exe tunnel --url http://127.0.0.1:8765` creates a free `https://<id>.trycloudflare.com` HTTPS tunnel to your local Python backend.
3. The frontend resolves the backend origin in this order (`frontend/src/api/backendConfig.ts`):
   1. `?backend=<https-tunnel-url>` query parameter (persisted to `localStorage`, cleared via `?backend=clear` or `?backend=local`).
   2. `localStorage` (`magic_mirror_backend_url`).
   3. Same-origin `/api/health` (when opened directly at `http://127.0.0.1:8765` or via Vite proxy).
   4. `/runtime-config.json` (`{ "backendUrl": "https://..." }`) written into `frontend/dist/` after `vite build`.
4. Every candidate is validated against `GET <origin>/api/health` expecting HTTP `200`, `application/json`, and `ok === true` with `camera` and `mic` objects (preventing Cloudflare Pages' SPA HTML fallback from masquerading as an API).

### One-Command Launch

```powershell
cd d:\Sem_5\EDI
.\start_magic_mirror_live.ps1
```

What `start_magic_mirror_live.ps1` does automatically:
- Verifies `.venv\Scripts\python.exe`, Ollama (`http://127.0.0.1:11434`, warning cleanly if offline), and `cloudflared.exe`.
- Builds `frontend/dist` (`npm --prefix frontend run build`) unless `-SkipBuild` is passed (always **before** writing `frontend/dist/runtime-config.json`).
- Starts `mirror_server.py` (`--host 127.0.0.1 --port 8765 --device 0 --backend dshow --mic-device 1 --model qwen2.5:3b --no-browser`) and waits for `/api/health` `200` JSON (`ok: true`).
- Launches `cloudflared.exe` with redirected temp logs and parses `https://<id>.trycloudflare.com` asynchronously.
- Writes `frontend/dist/runtime-config.json` (UTF-8 without BOM) and deploys to Cloudflare Pages (`magic-mirror-loadingg`, branch `main`) unless `-SkipDeploy` is passed.
- Verifies `<tunnel-url>/api/health`, opens `https://magic-mirror-loadingg.pages.dev/?backend=<tunnel-url>` (unless `-NoBrowser`), and cleanly terminates both `cloudflared` and `mirror_server.py` on `Ctrl+C` or exit.

Supported parameters:
- `-Port` (default `8765`), `-Device` (default `0`), `-MicDevice` (default `1`)
- `-Backend` (`auto` -> `dshow`, or `dshow` / `msmf` / `any`)
- `-Model` (Whisper model e.g. `base.en` via `DEFAULT_WHISPER_MODEL`, or Ollama model name; `-OllamaModel` defaults to `qwen2.5:3b`)
- `-SkipBuild`, `-SkipDeploy`, `-NoBrowser`

### Manual / Named Tunnel Option (`local.loadingg.xyz`)

1. Start the local Python backend on port `8765`:
   ```powershell
   cd d:\Sem_5\EDI
   .venv\Scripts\python.exe mirror_server.py
   ```
2. Authenticate and create a named tunnel (one-time):
   ```powershell
   cloudflared tunnel login
   cloudflared tunnel create magic-mirror-local
   cloudflared tunnel route dns magic-mirror-local local.loadingg.xyz
   ```
3. Run the tunnel pointing `local.loadingg.xyz` to `http://127.0.0.1:8765`:
   ```powershell
   cloudflared tunnel run --url http://127.0.0.1:8765 magic-mirror-local
   ```

When `https://local.loadingg.xyz/` is opened, `/api/health` returns JSON and the frontend automatically connects in **Local Python Engine** mode. On `https://loadingg.xyz/` without a configured/running tunnel, the frontend falls back to **Web Edge Engine** (Public Web Mode).
