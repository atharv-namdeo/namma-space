"""Re-apply scene.json.toWorld to an existing labels.json without re-running detection.

    python -m pipeline.labeling.reproject --scene web/scenes/cliproom

Numpy only. Reads `center_scene` / `bbox_scene` from every object and rewrites `center` /
`bbox` (world frame) plus the top-level `toWorld` record. Run it whenever stage 2 changes
the scene alignment.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

IDENTITY = [1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0]


def load_to_world(scene_dir: Path, scene_json: Path | None = None) -> tuple[np.ndarray, str]:
    p = Path(scene_json) if scene_json else Path(scene_dir) / "scene.json"
    if p.exists():
        tw = json.loads(p.read_text(encoding="utf-8")).get("toWorld")
        if tw is not None:
            T = np.asarray(tw, np.float64).reshape(4, 4)
            return T, str(p)
    return np.eye(4), "identity (no scene.json)"


def apply_point(T: np.ndarray, p) -> np.ndarray:
    p = np.asarray(p, np.float64)
    q = T[:3, :3] @ p + T[:3, 3]
    w = T[3, :3] @ p + T[3, 3]
    return q / w if abs(w - 1.0) > 1e-12 and abs(w) > 1e-12 else q


def apply_bbox(T: np.ndarray, bmin, bmax) -> tuple[np.ndarray, np.ndarray]:
    """World AABB of the 8 transformed corners of a scene-frame AABB."""
    bmin, bmax = np.asarray(bmin, float), np.asarray(bmax, float)
    corners = np.array([[x, y, z] for x in (bmin[0], bmax[0]) for y in (bmin[1], bmax[1]) for z in (bmin[2], bmax[2])])
    w = np.array([apply_point(T, c) for c in corners])
    return w.min(0), w.max(0)


def _r(v, n=4):
    return [round(float(x), n) for x in v]


def world_fields(T: np.ndarray, center_scene, bbox_scene) -> dict:
    lo, hi = apply_bbox(T, bbox_scene["min"], bbox_scene["max"])
    return {"center": _r(apply_point(T, center_scene)), "bbox": {"min": _r(lo), "max": _r(hi)}}


def reproject(labels: dict, T: np.ndarray, source: str) -> dict:
    for o in labels.get("objects", []):
        if "center_scene" not in o or "bbox_scene" not in o:
            raise ValueError(f"{o.get('id')}: missing center_scene/bbox_scene; re-run pipeline.labeling.run")
        o.update(world_fields(T, o["center_scene"], o["bbox_scene"]))
    labels["toWorld"] = {"matrix": _r(T.reshape(-1), 9), "source": source}
    return labels


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True, help="scene dir, e.g. web/scenes/cliproom")
    ap.add_argument("--scene-json", default=None, help="take toWorld from this file instead of <scene>/scene.json")
    ap.add_argument("--labels", default=None, help="labels.json path (default <scene>/labels.json)")
    a = ap.parse_args(argv)
    scene = Path(a.scene)
    lp = Path(a.labels) if a.labels else scene / "labels.json"
    labels = json.loads(lp.read_text(encoding="utf-8"))
    T, src = load_to_world(scene, a.scene_json)
    reproject(labels, T, src)
    lp.write_text(json.dumps(labels, indent=1), encoding="utf-8")
    print(f"reprojected {len(labels['objects'])} objects in {lp} with toWorld from {src}")


if __name__ == "__main__":
    main()
