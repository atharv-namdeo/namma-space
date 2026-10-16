"""Geometry helpers for stage 3: splat loading, projection, box lifting.

Pure numpy (+ opencv only for depth png reads), so it runs where torch is blocked.

Conventions (docs/ARCHITECTURE.md):
  * camera frame = OpenCV (x right, y down, z forward)
  * poses[i] = camera->scene 4x4
  * scene frame = frame the splat was trained in (same frame as poses.npy)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

SH_C0 = 0.28209479177387814

_PLY_TYPES = {
    "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
    "uchar": "u1", "uint8": "u1", "char": "i1", "int8": "i1",
    "short": "<i2", "int16": "<i2", "ushort": "<u2", "uint16": "<u2",
    "int": "<i4", "int32": "<i4", "uint": "<u4", "uint32": "<u4",
}


@dataclass
class Splat:
    xyz: np.ndarray       # (G,3) float32, scene frame
    opacity: np.ndarray   # (G,) in [0,1] (sigmoid of stored logit)
    scale: np.ndarray     # (G,3) linear scale (exp of stored log)
    rgb: np.ndarray       # (G,3) in [0,1] from DC SH term

    def filtered(self, min_opacity: float = 0.3, max_scale: float | None = None) -> "Splat":
        m = self.opacity >= min_opacity
        if max_scale is not None:
            m &= self.scale.max(1) <= max_scale
        return Splat(self.xyz[m], self.opacity[m], self.scale[m], self.rgb[m])


def read_ply_vertices(path: str | Path) -> dict[str, np.ndarray]:
    """Read the vertex element of a binary little-endian PLY into {name: array}.

    Field order is taken from the header (Brush writes f_rest_* in lexical order,
    so never assume an order).
    """
    path = Path(path)
    with open(path, "rb") as f:
        header = []
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"{path}: no end_header")
            line = line.decode("ascii", "replace").strip()
            header.append(line)
            if line == "end_header":
                break
        if not any(h.startswith("format binary_little_endian") for h in header):
            raise ValueError(f"{path}: only binary_little_endian PLY is supported")
        count, fields, in_vertex = 0, [], False
        for h in header:
            p = h.split()
            if not p:
                continue
            if p[0] == "element":
                in_vertex = p[1] == "vertex"
                if in_vertex:
                    count = int(p[2])
            elif p[0] == "property" and in_vertex:
                if p[1] == "list":
                    raise ValueError("list properties in vertex element not supported")
                fields.append((p[2], _PLY_TYPES[p[1]]))
        dt = np.dtype(fields)
        data = np.frombuffer(f.read(count * dt.itemsize), dtype=dt, count=count)
    return {n: np.asarray(data[n]) for n, _ in fields}


def load_splat(path: str | Path) -> Splat:
    v = read_ply_vertices(path)
    xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32)
    if "opacity" in v:
        opacity = 1.0 / (1.0 + np.exp(-v["opacity"].astype(np.float32)))
    else:
        opacity = np.ones(len(xyz), np.float32)
    if "scale_0" in v:
        scale = np.exp(np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], 1)).astype(np.float32)
    else:
        scale = np.full((len(xyz), 3), 0.01, np.float32)
    if "f_dc_0" in v:
        rgb = np.clip(0.5 + SH_C0 * np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], 1), 0, 1)
    elif "red" in v:
        rgb = np.stack([v["red"], v["green"], v["blue"]], 1) / 255.0
    else:
        rgb = np.full((len(xyz), 3), 0.5)
    ok = np.isfinite(xyz).all(1)
    return Splat(xyz[ok], opacity[ok], scale[ok], rgb[ok].astype(np.float32))


def intrinsics_matrix(fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float64)


def transform_points(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, np.float64)
    return pts @ T[:3, :3].T + T[:3, 3]


def project(pts_scene: np.ndarray, cam_to_scene: np.ndarray, K: np.ndarray):
    """Project scene points into a camera. Returns (uv (N,2), z (N,)).

    z is depth along the OpenCV optical axis; points with z<=0 are behind.
    """
    world_to_cam = np.linalg.inv(cam_to_scene)
    pc = transform_points(world_to_cam, pts_scene)
    z = pc[:, 2]
    zs = np.where(np.abs(z) < 1e-9, 1e-9, z)
    u = K[0, 0] * pc[:, 0] / zs + K[0, 2]
    v = K[1, 1] * pc[:, 1] / zs + K[1, 2]
    return np.stack([u, v], 1), z


def backproject(u: np.ndarray, v: np.ndarray, z: np.ndarray, cam_to_scene: np.ndarray, K: np.ndarray) -> np.ndarray:
    x = (u - K[0, 2]) / K[0, 0] * z
    y = (v - K[1, 2]) / K[1, 1] * z
    return transform_points(cam_to_scene, np.stack([x, y, z], 1))


def zbuffer(uv: np.ndarray, z: np.ndarray, width: int, height: int, cell: int = 4) -> np.ndarray:
    """Coarse min-depth buffer (H/cell, W/cell) from projected points (inf where empty)."""
    gw, gh = (width + cell - 1) // cell, (height + cell - 1) // cell
    zb = np.full(gh * gw, np.inf)
    m = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
    if m.any():
        idx = (uv[m, 1] // cell).astype(int) * gw + (uv[m, 0] // cell).astype(int)
        np.minimum.at(zb, idx, z[m])
    return zb.reshape(gh, gw)


def lift_box_points(
    uv: np.ndarray,
    z: np.ndarray,
    box: tuple[float, float, float, float],
    zb: np.ndarray | None = None,
    cell: int = 4,
    shrink: float = 0.15,
    front_tol: float = 0.25,
    near_pct: float = 30.0,
) -> np.ndarray:
    """Indices of projected points that belong to the front-most surface inside a 2D box.

    * box is shrunk by `shrink` of its size on each side (borders hit background);
    * points must be visible: within `front_tol` (relative) of the z-buffer at their cell;
    * of those, keep a depth band around the `near_pct` percentile (the object surface,
      not the wall behind it).
    """
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    x0, x1 = x0 + shrink * bw, x1 - shrink * bw
    y0, y1 = y0 + shrink * bh, y1 - shrink * bh
    m = (z > 0) & (uv[:, 0] >= x0) & (uv[:, 0] < x1) & (uv[:, 1] >= y0) & (uv[:, 1] < y1)
    idx = np.nonzero(m)[0]
    if len(idx) == 0:
        return idx
    if zb is not None:
        cz = zb[(uv[idx, 1] // cell).astype(int).clip(0, zb.shape[0] - 1),
                (uv[idx, 0] // cell).astype(int).clip(0, zb.shape[1] - 1)]
        vis = z[idx] <= cz * (1 + front_tol)
        idx = idx[vis]
        if len(idx) == 0:
            return idx
    zz = z[idx]
    zref = np.percentile(zz, near_pct)
    keep = (zz >= zref * (1 - front_tol)) & (zz <= zref * (1 + front_tol))
    return idx[keep]


def robust_bbox(pts: np.ndarray, lo: float = 10.0, hi: float = 90.0):
    """Robust centre (median) and axis-aligned bbox (percentiles) of a point set."""
    pts = np.asarray(pts, np.float64)
    c = np.median(pts, 0)
    return c, np.percentile(pts, lo, 0), np.percentile(pts, hi, 0)


def load_depth_png(path: str | Path) -> np.ndarray | None:
    import cv2
    d = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if d is None:
        return None
    return d.astype(np.float32) / 1000.0


def aabb_iou(amin, amax, bmin, bmax) -> float:
    amin, amax, bmin, bmax = map(np.asarray, (amin, amax, bmin, bmax))
    inter = np.clip(np.minimum(amax, bmax) - np.maximum(amin, bmin), 0, None).prod()
    va = np.clip(amax - amin, 0, None).prod()
    vb = np.clip(bmax - bmin, 0, None).prod()
    u = va + vb - inter
    return float(inter / u) if u > 0 else 0.0
