# Namma Space — Phone Video to Navigable 3D Digital Twin

**IIT Bombay Techfest — Namma Space 3D Mapping & Indoor Navigation Pipeline**

Turn any handheld room video (`.mp4`, `.mov`, `.webm`) into a **photorealistic, AI-labelled, walkable 3D Gaussian Splat environment** with **dual on-screen joystick controls**, **A\* multi-room routing**, **open-vocabulary 3D object search**, and **WebXR VR mode** — with **zero local COLMAP/Brush/CUDA installation headaches** on Windows, macOS, Linux, Android, or iOS.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/atharv-namdeo/namma-space/blob/integration/colab/NammaSpace_Cloud_Pipeline.ipynb)

---

## ✨ End-User Highlights (Zero Local Binary Hassles)

1. **Direct Video Upload in the Website (`+ Upload Video`)**:
   - Open the web app, click **`+ Upload Video`** (or drag-and-drop any `.mp4` / `.mov` / `.webm` room video onto the page), and immediately get a **3D navigable room**!
   - Supports two seamless engines selectable in **Stage 1 (Capture)**:
     - **Instant Browser 3D (Default — 100% Client-Side)**: Extracts sharp keyframes, estimates visual odometry + indoor room depth, synthesizes a binary 3D Gaussian Splat (`.ply`) + collision `navgrid`, and drops you straight into the room at eye level (`1.6 m`) in seconds — runs on **any Mac, Windows laptop, Android, or iPhone** without any backend server!
     - **1-Click Google Colab Cloud GPU**: Connect the website to our free Google Colab T4 GPU notebook (`colab/NammaSpace_Cloud_Pipeline.ipynb`) to run full **Depth-Anything-V2 + RGB-D Odometry + 3DGS + OWLv2 3D Object Detection** in the cloud.
2. **Dual Virtual Joysticks (`MOVE` + `LOOK`) & Gamepad Controls**:
   - **Left Stick (`MOVE`)**: Walk forward/backward, strafe left/right, push to outer ring to sprint (`3.4 m/s`).
   - **Right Stick (`LOOK`)**: Smoothly look around (yaw & pitch) using mouse drag or touch — works on **both Desktop (Mac/Windows) and Mobile** without needing PointerLock!
   - **Keyboard & Physical Controllers**: Also supports `W A S D` / Arrow keys, mouse drag-to-look, and HTML5 Gamepad controllers (Xbox / PlayStation / USB joysticks).

---

## 🚀 Quick Start (3 Ways to Run)

### Option 1: Open the Web App Locally (Works on Mac, Windows & Linux)

No build step or bundler required — pure ES modules:

```bash
python -m http.server 8000 --directory web
```

Then open **`http://localhost:8000`** in any browser:
- Click **Room A** on the 3D floorplan to walk inside the pre-scanned room (`web/scenes/cliproom/scene.ply`, 160k Gaussians, 193 AI-labelled 3D objects), **OR**
- Click **`+ Upload Video`** in the top bar to upload your own room video (`.mp4`, `.mov`, `.webm`) and walk around using the **`MOVE`** and **`LOOK`** joysticks!

---

### Option 2: 1-Click Cloud Pipeline on Google Colab (Free T4 GPU)

Avoid installing PyTorch, Open3D, COLMAP, or Brush locally:
1. Open **[`colab/NammaSpace_Cloud_Pipeline.ipynb`](colab/NammaSpace_Cloud_Pipeline.ipynb)** in Google Colab (**Runtime → T4 GPU**).
2. Run **Step 1** (installs dependencies) and **Step 2** (starts `pipeline.cloud_server` + prints a public `https://*.trycloudflare.com` URL).
3. Either **open that public URL directly** on your phone/laptop, or **paste it** into Stage 1 (**Google Colab GPU**) on the website and upload any room video!

---

### Option 3: 1-Command End-to-End Local CLI (Mac / Windows / Linux)

Run the entire 5-stage pipeline from a single room video with automatic cross-platform fallbacks (uses Depth-Anything-V2 + Open3D + Brush when available, or automatically falls back to pure OpenCV + NumPy direct 3DGS when running on a CPU laptop without Torch/Brush):

```bash
pip install numpy scipy opencv-python pyyaml pillow
python -m pipeline.run_all path/to/room_video.mp4 --id myroom --name "My Room" --serve
```

---

## 🧭 Standard Operating Procedure (SOP) — 5-Stage Architecture

| Stage | Module | Description & Output |
| :--- | :--- | :--- |
| **Stage 1 · Capture & Sensor Fusion** | `pipeline/capture/ingest.py` | Decodes phone video (`.mp4`/`.mov`) or PoseCam ARCore `.zip`, rejects blurry frames via Laplacian variance, estimates depth & camera trajectory (`poses.npy`), and optionally fuses ToF/ARCore metric range (`meta.json`). |
| **Stage 2 · 3DGS Reconstruction & Floor Alignment** | `pipeline/recon/build_scene.py` | Converts capture to a 3D Gaussian Splat (`scene.ply`), detects the floor plane via RANSAC (`geometry.py`), aligns floor to `y = 0` (`toWorld` 4×4 matrix in `scene.json`), and supports incremental region re-shoots (`refine.py`). |
| **Stage 3 · Open-Vocab 3D Object Labeling** | `pipeline/labeling/run.py` | Runs open-vocabulary 2D detection (OWLv2), back-projects masks using depth maps, clusters multi-view 3D bounding boxes (`labels.json`), and extracts object thumbnails (`thumbs/*.jpg`). |
| **Stage 4 · Floorplan, Navgrid & Multi-Room Routing** | `pipeline/building/navgrid.py` | Slices aligned 3D splats into a 2D walkable occupancy grid (`navgrid.json` + `floorplan.png`/`.svg`) and builds a multi-room composite A\* router (`astar.py`). |
| **Stage 5 · Web Viewer, Joysticks & WebXR Twin** | `web/index.html`, `web/js/` | Zero-build Three.js + GaussianSplats3D web app with in-browser Video-to-3D (`videopipeline.js`), dual virtual joysticks (`controls.js`), fuzzy search (`/`), A\* path visualization, interactive object toggles/proxies, and WebXR VR teleportation. |

---

## 🧪 Sample Data & Automated Tests

- **Sample Capture Dataset**: `data/sample/clip1/` (185 RGB keyframes, depth maps, camera intrinsics, and trajectory poses).
- **Pre-built Scene & Labels**: `web/scenes/cliproom/` (`scene.ply`, `scene.json`, `navgrid.json`, `labels.json`, `floorplan.png`).
- **Run Python Test Suite (68 unit & integration tests)**:
  ```bash
  python -m pytest tests/recon tests/building tests/labeling -q
  ```
- **Run Web Unit Test Suite (Playwright)**:
  ```bash
  npx playwright test -c tests/web/playwright.config.mjs unit.spec.mjs
  ```
