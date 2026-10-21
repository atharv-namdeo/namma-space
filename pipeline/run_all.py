"""End-to-end Namma Space pipeline: Video / Capture -> 3D Navigable Room in 1 command.

Usage:
    python -m pipeline.run_all <video_or_capture> --id <sceneId> [--name "My Room"] [--serve]

Works seamlessly across Windows, macOS, Linux, and Google Colab:
  - Stage 1 (Capture): Extracts sharp frames, estimates depth & camera poses
    (uses Depth-Anything-V2 + Open3D on GPU/Colab, or falls back to pure OpenCV
    when running locally without PyTorch/CUDA).
  - Stage 2 (3DGS & Floor Alignment): Builds `web/scenes/<id>/scene.ply` + `scene.json`
    (uses Brush if installed on PATH, or built-in direct 3DGS synthesis).
  - Stage 4 (Navigation Grid): Extracts 2D walkable floorplan `web/scenes/<id>/navgrid.json`.
  - Stage 3 (3D Object Labeling): Runs OWLv2 open-vocabulary 3D object detection into
    `web/scenes/<id>/labels.json` when PyTorch/Transformers are available.
"""
from __future__ import annotations

import argparse
import os
import sys

from .capture import ingest
from .recon import build_scene
from .building import navgrid as navgrid_mod

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_SCENES = os.path.join(REPO, "web", "scenes")


def run_pipeline(
    input_path: str,
    scene_id: str,
    name: str | None = None,
    scenes_dir: str = DEFAULT_SCENES,
    work_dir: str | None = None,
    trainer: str = "brush",
    steps: int = 6000,
    fps: float = 4.0,
    max_frames: int = 40,
    run_labeling: bool = True,
) -> dict:
    work = work_dir or os.path.join(REPO, "build", "run_all", scene_id)
    cap_dir = os.path.join(work, "capture")
    scene_dir = os.path.join(scenes_dir, scene_id)
    os.makedirs(scene_dir, exist_ok=True)

    # 1. Stage 1: Ingest video / capture / splat
    print(f"=== [1/4] Stage 1: Ingesting {input_path} ===")
    ingest_args = [
        input_path,
        "--out", cap_dir,
        "--fps", str(fps),
    ]
    if max_frames > 0:
        ingest_args += ["--max-frames", str(max_frames)]
    ingest.main(ingest_args)

    # 2. Stage 2: Build 3D Gaussian Splat + Floor Alignment (scene.ply + scene.json)
    print(f"=== [2/4] Stage 2: Building 3D Scene '{scene_id}' ===")
    build_args = [
        cap_dir,
        "--id", scene_id,
        "--scenes-dir", scenes_dir,
        "--work", os.path.join(work, "recon"),
        "--trainer", trainer,
        "--steps", str(steps),
    ]
    if name:
        build_args += ["--name", name]
    sj_path = build_scene.main(build_args)

    # 3. Stage 4: Extract 2D Walkable Occupancy Grid (navgrid.json)
    print(f"=== [3/4] Stage 4: Generating Walkable Navgrid ===")
    poses_npy = os.path.join(cap_dir, "poses.npy")
    ng_args = ["--scene", scene_dir]
    if os.path.exists(poses_npy):
        ng_args += ["--poses", poses_npy]
    navgrid_mod.main(ng_args)
    ng_path = os.path.join(scene_dir, "navgrid.json")

    # 4. Stage 3: Open-Vocabulary 3D Object Detection (optional if torch is available)
    labels_path = os.path.join(scene_dir, "labels.json")
    if run_labeling and os.path.isdir(os.path.join(cap_dir, "rgb")):
        print(f"=== [4/4] Stage 3: 3D Object Detection (OWLv2) ===")
        try:
            import torch  # noqa: F401
            from .labeling import run as label_run
            label_run.main([
                "--capture", cap_dir,
                "--scene", scene_dir,
                "--out", labels_path,
                "--frame-stride", "3",
            ])
        except Exception as e:
            print(f"[labeling] Skipped OWLv2 3D object detection ({e!r}); wrote empty labels.json.")
            if not os.path.exists(labels_path):
                with open(labels_path, "w") as f:
                    f.write('{"sceneId": "' + scene_id + '", "objects": []}\n')
    else:
        if not os.path.exists(labels_path):
            with open(labels_path, "w") as f:
                f.write('{"sceneId": "' + scene_id + '", "objects": []}\n')

    print(f"\n[done] Scene '{scene_id}' ready in {scene_dir}")
    return {
        "sceneId": scene_id,
        "sceneDir": scene_dir,
        "sceneJsonPath": sj_path,
        "splatPath": os.path.join(scene_dir, "scene.ply"),
        "navgridPath": ng_path,
        "labelsPath": labels_path,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="python -m pipeline.run_all",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("input", help="Path to room video (.mp4/.mov/.webm), PoseCam .zip, or capture folder")
    ap.add_argument("--id", default="custom_room", help="Scene ID under web/scenes/<id>")
    ap.add_argument("--name", help="Human-readable room name")
    ap.add_argument("--scenes-dir", default=DEFAULT_SCENES)
    ap.add_argument("--work", help="Scratch directory")
    ap.add_argument("--trainer", choices=["brush", "direct", "gsplat", "none"], default="brush")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--fps", type=float, default=4.0)
    ap.add_argument("--max-frames", type=int, default=36)
    ap.add_argument("--no-labeling", action="store_true", help="Skip Stage 3 OWLv2 object detection")
    ap.add_argument("--serve", action="store_true", help="Launch local HTTP server on port 8000 when done")
    a = ap.parse_args(argv)

    run_pipeline(
        input_path=a.input,
        scene_id=a.id,
        name=a.name,
        scenes_dir=a.scenes_dir,
        work_dir=a.work,
        trainer=a.trainer,
        steps=a.steps,
        fps=a.fps,
        max_frames=a.max_frames,
        run_labeling=not a.no_labeling,
    )

    if a.serve:
        import http.server
        import functools
        web_dir = os.path.join(REPO, "web")
        port = 8000
        print(f"\nServing Namma Space Web Viewer at http://localhost:{port}/")
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=web_dir)
        http.server.HTTPServer(("0.0.0.0", port), handler).serve_forever()


if __name__ == "__main__":
    main(sys.argv[1:])
