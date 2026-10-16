"""Stage 3: open-vocabulary object labels lifted into the 3D scene.

    python -m pipeline.labeling.run --capture data/sample/clip1 --scene web/scenes/cliproom \
        [--vocab pipeline/labeling/vocab_indoor.txt] [--stride 5]

1. OWLv2 open-vocab detection on every Nth frame (cached per frame in
   pipeline/labeling/cache/<sceneId>/detections.json, so re-tuning steps 2-4 is instant).
2. Lift each 2D box to 3D using the splat's gaussian centres as geometry: project them into
   the frame with its pose, keep the visible (z-buffer) front-most surface inside the box.
   Fallback: the capture's depth png, rescaled per frame to the splat's depth.
3. Associate across views (label synonym groups + gaussian overlap + centre distance),
   score = mean of top-k per-view scores, drop single-view low-score objects, 3D NMS.
4. Write web/scenes/<id>/labels.json (world frame via scene.json.toWorld, plus *_scene fields
   for pipeline.labeling.reproject) and a thumbnail per object in thumbs/.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import geometry as G
from .associate import AssocParams, Det3D, associate
from .describe import llm_descriptions, template_description
from .detector import CACHE_DIR, MODEL_ID, DecodeParams, decode, make_backend, preprocess, vocab_hash, load_or_build_text_embeds
from .reproject import load_to_world, world_fields, _r
from .vocab import load_vocab

CACHE_FLOOR = 0.12  # detections are cached down to this score; --threshold filters later


# ----------------------------------------------------------------------------- capture io
def load_capture(cap: Path):
    import cv2

    intr = json.loads((cap / "intrinsics.json").read_text())
    K = G.intrinsics_matrix(intr["fx"], intr["fy"], intr["cx"], intr["cy"])
    poses = np.load(cap / "poses.npy").astype(np.float64)
    frames = sorted((cap / "rgb").glob("*.jpg")) + sorted((cap / "rgb").glob("*.png"))
    frames = sorted(frames, key=lambda p: p.stem)
    if len(frames) != len(poses):
        print(f"[warn] {len(frames)} frames vs {len(poses)} poses; using the first {min(len(frames), len(poses))}")
    n = min(len(frames), len(poses))
    first = cv2.imread(str(frames[0]))
    h, w = first.shape[:2]
    sx, sy = w / intr.get("width", w), h / intr.get("height", h)
    if abs(sx - 1) > 1e-6 or abs(sy - 1) > 1e-6:  # intrinsics given for another resolution
        K = K.copy()
        K[0] *= sx
        K[1] *= sy
    return frames[:n], poses[:n], K, w, h


def read_rgb(path: Path) -> np.ndarray:
    import cv2

    return cv2.imread(str(path))[:, :, ::-1].copy()


# ----------------------------------------------------------------------------- detection
def run_detection(frames, idxs, classes, args, scene_id: str) -> dict[int, list[dict]]:
    cache_path = CACHE_DIR / scene_id / "detections.json"
    vh = vocab_hash(classes)
    cache = {"model": MODEL_ID, "vocab": vh, "floor": CACHE_FLOOR, "frames": {}}
    if cache_path.exists() and not args.redetect:
        c = json.loads(cache_path.read_text(encoding="utf-8"))
        if c.get("vocab") == vh and c.get("model") == MODEL_ID:
            cache = c
    todo = [i for i in idxs if str(i) not in cache["frames"]]
    print(f"[detect] {len(idxs)} frames, {len(idxs) - len(todo)} cached, {len(todo)} to run")
    if todo:
        backend = make_backend(args.backend, args.onnx, args.threads)
        text = load_or_build_text_embeds(classes, backend)
        floor_classes = [replace(c, threshold=None) for c in classes]
        t0 = time.time()
        for k, i in enumerate(todo):
            img = read_rgb(frames[i])
            pv, s = preprocess(img)
            feats = backend.image_features(pv)
            dets = decode(feats, text, floor_classes, s, img.shape[1], img.shape[0],
                          DecodeParams(threshold=CACHE_FLOOR, max_dets=100))
            cache["frames"][str(i)] = dets
            el = time.time() - t0
            print(f"[detect] frame {i:5d} ({k + 1}/{len(todo)}) {len(dets):3d} dets  "
                  f"{el / (k + 1):.1f}s/frame, eta {el / (k + 1) * (len(todo) - k - 1):.0f}s", flush=True)
            if (k + 1) % 5 == 0 or k + 1 == len(todo):
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(cache), encoding="utf-8")
        cache["backend"] = backend.name
        cache_path.write_text(json.dumps(cache), encoding="utf-8")
    thr = {c.label: (c.threshold if c.threshold is not None else args.threshold) for c in classes}
    return {i: [d for d in cache["frames"][str(i)] if d["label"] in thr and d["score"] >= thr[d["label"]]]
            for i in idxs}


# ----------------------------------------------------------------------------- lifting
def lift_frame(dets, splat: G.Splat, pose, K, w, h, depth_path: Path | None, args, rng) -> tuple[list[Det3D], dict]:
    uv, z = G.project(splat.xyz, pose, K)
    cell = 4
    zb = G.zbuffer(uv, z, w, h, cell)
    out, stats = [], {"splat": 0, "depth": 0, "dropped": 0}
    depth = None
    depth_scale = None
    for d in dets:
        idx = G.lift_box_points(uv, z, d["box"], zb, cell=cell, shrink=args.shrink,
                                front_tol=args.front_tol, near_pct=args.near_pct)
        if len(idx) >= args.min_points:
            if len(idx) > 600:
                idx = rng.choice(idx, 600, replace=False)
            out.append(Det3D(0, d["label"], d["score"], d["box"], splat.xyz[idx], np.sort(idx), "splat"))
            stats["splat"] += 1
            continue
        # fallback: capture depth png, rescaled to the splat's depth in this view
        if depth is None and depth_path is not None and depth_path.exists():
            depth = G.load_depth_png(depth_path)
            if depth is not None:
                dd = depth[::cell, ::cell][: zb.shape[0], : zb.shape[1]]
                ok = np.isfinite(zb) & (dd > 0)
                depth_scale = float(np.median(zb[ok] / dd[ok])) if ok.sum() > 50 else None
        if depth is None or depth_scale is None:
            stats["dropped"] += 1
            continue
        x0, y0, x1, y1 = d["box"]
        bw, bh = x1 - x0, y1 - y0
        xs = np.arange(int(x0 + args.shrink * bw), int(np.ceil(x1 - args.shrink * bw)))
        ys = np.arange(int(y0 + args.shrink * bh), int(np.ceil(y1 - args.shrink * bh)))
        if len(xs) == 0 or len(ys) == 0:
            stats["dropped"] += 1
            continue
        uu, vv = np.meshgrid(xs.clip(0, w - 1), ys.clip(0, h - 1))
        zz = depth[vv, uu].ravel() * depth_scale
        uu, vv = uu.ravel(), vv.ravel()
        m = zz > 0
        if m.sum() < args.min_points:
            stats["dropped"] += 1
            continue
        uu, vv, zz = uu[m], vv[m], zz[m]
        zref = np.percentile(zz, args.near_pct)
        m = (zz >= zref * (1 - args.front_tol)) & (zz <= zref * (1 + args.front_tol))
        sel = np.nonzero(m)[0]
        if len(sel) > 600:
            sel = rng.choice(sel, 600, replace=False)
        pts = G.backproject(uu[sel].astype(float), vv[sel].astype(float), zz[sel], pose, K)
        out.append(Det3D(0, d["label"], d["score"], d["box"], pts, None, "depth"))
        stats["depth"] += 1
    return out, stats


# ----------------------------------------------------------------------------- thumbnails
def best_view(o, w, h):
    def quality(m):
        x0, y0, x1, y1 = m.box
        border = x0 <= 2 or y0 <= 2 or x1 >= w - 2 or y1 >= h - 2
        area = (x1 - x0) * (y1 - y0) / (w * h)
        return m.score * (0.6 if border else 1.0) * min(1.0, 0.5 + 10 * area)
    return max(o.members, key=quality)


def save_thumb(frames, m, path: Path, max_side: int = 256):
    import cv2

    img = cv2.imread(str(frames[m.frame]))
    h, w = img.shape[:2]
    x0, y0, x1, y1 = m.box
    pw, ph = 0.15 * (x1 - x0) + 4, 0.15 * (y1 - y0) + 4
    x0, y0 = int(max(0, x0 - pw)), int(max(0, y0 - ph))
    x1, y1 = int(min(w, x1 + pw)), int(min(h, y1 + ph))
    crop = img[y0:y1, x0:x1]
    s = max_side / max(crop.shape[:2])
    s = min(s, 3.0)  # don't blow tiny crops up more than 3x
    if s < 1.0 or crop.shape[0] < 96:
        crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), crop, [cv2.IMWRITE_JPEG_QUALITY, 85])


# ----------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capture", required=True)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--vocab", default=None)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--max-frames", type=int, default=0, help="debug: limit number of detected frames")
    ap.add_argument("--backend", choices=["auto", "torch", "onnx"], default="auto",
                    help="auto = onnx if pipeline/labeling/cache/owlv2_vision.onnx exists, else torch")
    ap.add_argument("--onnx", default=None, help="path to owlv2_vision.onnx")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--redetect", action="store_true", help="ignore the detection cache")
    ap.add_argument("--threshold", type=float, default=0.25, help="default per-detection score threshold")
    ap.add_argument("--min-views", type=int, default=2)
    ap.add_argument("--single-view-score", type=float, default=0.5)
    ap.add_argument("--min-opacity", type=float, default=0.3, help="ignore gaussians below this opacity")
    ap.add_argument("--max-scale-frac", type=float, default=0.05,
                    help="ignore gaussians larger than this fraction of the scene extent")
    ap.add_argument("--min-points", type=int, default=12)
    ap.add_argument("--shrink", type=float, default=0.15)
    ap.add_argument("--front-tol", type=float, default=0.2)
    ap.add_argument("--near-pct", type=float, default=30.0)
    ap.add_argument("--scene-json", default=None, help="take toWorld from this file (default <scene>/scene.json)")
    ap.add_argument("--describe", action="store_true", help="LLM one-line descriptions (needs anthropic + key)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    t_start = time.time()
    cap, scene = Path(a.capture), Path(a.scene)
    scene_id = scene.name
    classes = load_vocab(a.vocab)
    cmap = {c.label: c for c in classes}
    frames, poses, K, w, h = load_capture(cap)
    idxs = list(range(0, len(frames), a.stride))
    if a.max_frames:
        idxs = idxs[: a.max_frames]

    dets2d = run_detection(frames, idxs, classes, a, scene_id)
    n2d = sum(len(v) for v in dets2d.values())
    print(f"[detect] {n2d} detections >= threshold over {len(idxs)} frames")

    splat_path = scene / "scene.ply"
    splat = G.load_splat(splat_path)
    lo, hi = np.percentile(splat.xyz, 2, 0), np.percentile(splat.xyz, 98, 0)
    extent = float(np.linalg.norm(hi - lo))
    splat = splat.filtered(a.min_opacity, a.max_scale_frac * extent)
    print(f"[lift] splat {splat_path}: {len(splat.xyz)} gaussians kept, extent {extent:.2f} scene units")

    rng = np.random.default_rng(a.seed)
    det3d: list[Det3D] = []
    tot = {"splat": 0, "depth": 0, "dropped": 0}
    for i in idxs:
        if not dets2d[i]:
            continue
        depth_path = cap / "depth" / (frames[i].stem + ".png")
        ds, st = lift_frame(dets2d[i], splat, poses[i], K, w, h, depth_path, a, rng)
        for d in ds:
            d.frame = i
        det3d += ds
        for k in tot:
            tot[k] += st[k]
    print(f"[lift] {len(det3d)} lifted ({tot['splat']} splat, {tot['depth']} depth fallback, {tot['dropped']} dropped)")

    ap_ = AssocParams(abs_dist=0.02 * extent, min_views=a.min_views, single_view_score=a.single_view_score)
    objs = associate(det3d, ap_)
    print(f"[assoc] {len(objs)} objects")

    T, tw_src = load_to_world(scene, a.scene_json)
    thumbs = scene / "thumbs"
    if thumbs.exists():
        for f in thumbs.glob("obj-*.jpg"):
            f.unlink()

    rows = []
    for o in objs:
        c = cmap[o.label]
        cen, blo, bhi = o.geometry()
        rows.append((c.category, -o.score(ap_.top_k), o, c, cen, blo, bhi))
    rows.sort(key=lambda r: (r[0], r[3].label, r[1]))

    objects = []
    for n, (_, _, o, c, cen, blo, bhi) in enumerate(rows, 1):
        oid = f"obj-{n:03d}"
        bv = best_view(o, w, h)
        save_thumb(frames, bv, thumbs / f"{oid}.jpg")
        views = sorted(o.frames)
        score = o.score(ap_.top_k)
        bbox_scene = {"min": _r(blo), "max": _r(bhi)}
        obj = {
            "id": oid,
            "label": c.label,
            "category": c.category,
            "score": round(score, 3),
            **world_fields(T, cen, bbox_scene),
            "views": views,
            "thumbnail": f"thumbs/{oid}.jpg",
            "interact": {"type": c.interact,
                         "description": template_description(c.label, c.category, c.interact, len(views), score)},
            "center_scene": _r(cen),
            "bbox_scene": bbox_scene,
            "labelVotes": sorted({m.label for m in o.members}),
            "bestView": {"frame": bv.frame, "box": bv.box},
            "lift": {"splat": sum(m.source == "splat" for m in o.members),
                     "depth": sum(m.source == "depth" for m in o.members)},
        }
        objects.append(obj)

    if a.describe:
        for oid, text in llm_descriptions(objects).items():
            next(x for x in objects if x["id"] == oid)["interact"]["description"] = text

    labels = {
        "sceneId": scene_id,
        "model": MODEL_ID.split("/")[-1],
        "generator": {
            "tool": "pipeline.labeling.run",
            "capture": str(cap).replace("\\", "/"),
            "stride": a.stride,
            "frames": len(idxs),
            "threshold": a.threshold,
            "minViews": a.min_views,
            "vocab": str(Path(a.vocab) if a.vocab else "pipeline/labeling/vocab_indoor.txt").replace("\\", "/"),
            "vocabHash": vocab_hash(classes),
            "units": "same as scene frame (relative unless scene.json says metric)",
        },
        "toWorld": {"matrix": _r(T.reshape(-1), 9), "source": tw_src},
        "objects": objects,
    }
    (scene / "labels.json").write_text(json.dumps(labels, indent=1), encoding="utf-8")
    print(f"[done] {len(objects)} objects -> {scene / 'labels.json'} (toWorld: {tw_src}) in {time.time() - t_start:.0f}s")
    for o in objects:
        print(f"  {o['id']}  {o['label']:<18} {o['score']:.2f}  views={len(o['views']):2d}  "
              f"center_scene={o['center_scene']}")


if __name__ == "__main__":
    main()
