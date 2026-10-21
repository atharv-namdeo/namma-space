"""Namma Space Cloud / Google Colab Backend Server (Zero-Dependency HTTP + CORS API).

Serves:
  1. The full Namma Space Web App (`web/`) at `/`
  2. `POST /api/reconstruct` — accepts an uploaded room video (`multipart/form-data`
     field `video` or raw body), runs the full 5-stage Namma Space pipeline
     (Video -> Sharp Frames -> Depth-Anything-V2 / Open3D Odometry -> 3D Gaussian
     Splat + Floor Alignment -> 2D Navgrid -> OWLv2 3D Object Labels), and returns
     JSON with `splatUrl`, `sceneJson`, `navgrid`, and `labels`.
  3. `GET /api/health` — status & GPU capability check.

Usage (local or on Google Colab):
    python -m pipeline.cloud_server --port 8000
"""
from __future__ import annotations

import argparse
import cgi
import http.server
import json
import os
import socketserver
import tempfile
import time
import traceback

from . import run_all

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB_DIR = os.path.join(REPO, "web")


def _gpu_info() -> dict:
    try:
        import torch
        return {
            "torch": True,
            "cuda": bool(torch.cuda.is_available()),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        }
    except Exception:
        return {"torch": False, "cuda": False, "device": "opencv-cpu"}


class CloudRequestHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=WEB_DIR, **kwargs)

    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, HEAD, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(204)
        self.end_headers()

    def do_GET(self):
        if self.path.rstrip("/") == "/api/health":
            payload = json.dumps({"status": "ok", "gpu": _gpu_info()}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        super().do_GET()

    def do_POST(self):
        if self.path.rstrip("/") != "/api/reconstruct":
            self.send_error(404, "Endpoint not found")
            return

        tmp_dir = tempfile.mkdtemp(prefix="ns_upload_")
        try:
            ctype, pdict = cgi.parse_header(self.headers.get("Content-Type", ""))
            video_path = os.path.join(tmp_dir, "upload.mp4")
            orig_name = "room_scan.mp4"

            if ctype == "multipart/form-data":
                form = cgi.FieldStorage(
                    fp=self.rfile,
                    headers=self.headers,
                    environ={"REQUEST_METHOD": "POST", "CONTENT_TYPE": self.headers.get("Content-Type")},
                )
                field = form["video"] if "video" in form else None
                if field is None:
                    raise ValueError("Missing 'video' file field in multipart form")
                if getattr(field, "filename", None):
                    orig_name = os.path.basename(field.filename)
                    ext = os.path.splitext(orig_name)[1] or ".mp4"
                    video_path = os.path.join(tmp_dir, "upload" + ext)
                with open(video_path, "wb") as f:
                    f.write(field.file.read())
            else:
                length = int(self.headers.get("Content-Length", 0))
                if length <= 0:
                    raise ValueError("Empty request body")
                with open(video_path, "wb") as f:
                    f.write(self.rfile.read(length))

            scene_id = f"cloud_{int(time.time())}"
            room_name = os.path.splitext(orig_name)[0]
            res = run_all.run_pipeline(
                input_path=video_path,
                scene_id=scene_id,
                name=room_name,
                scenes_dir=os.path.join(WEB_DIR, "scenes"),
            )

            with open(res["sceneJsonPath"], "r", encoding="utf-8") as f:
                scene_json = json.load(f)
            with open(res["navgridPath"], "r", encoding="utf-8") as f:
                navgrid = json.load(f)
            labels = None
            if os.path.exists(res["labelsPath"]):
                with open(res["labelsPath"], "r", encoding="utf-8") as f:
                    labels = json.load(f)

            response_data = {
                "status": "ok",
                "sceneId": scene_id,
                "splatUrl": f"/scenes/{scene_id}/scene.ply",
                "sceneJson": scene_json,
                "navgrid": navgrid,
                "labels": labels,
            }
            payload = json.dumps(response_data).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        except Exception as e:
            traceback.print_exc()
            err = json.dumps({"status": "error", "error": str(e)}).encode("utf-8")
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err)))
            self.end_headers()
            self.wfile.write(err)


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args(argv)

    print(f"[cloud_server] GPU info: {_gpu_info()}")
    print(f"[cloud_server] Serving Namma Space Web Viewer + Cloud API on http://{a.host}:{a.port}")
    srv = ThreadingHTTPServer((a.host, a.port), CloudRequestHandler)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[cloud_server] Shutting down.")


if __name__ == "__main__":
    main()
