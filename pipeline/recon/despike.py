"""Despike and clean 3D Gaussian Splats by removing needle floaters and low-opacity haze.

Removes:
  1. Needle gaussians (anisotropic ratio max_scale / min_scale > threshold, default 14)
  2. Giant floaters (max_scale > max_radius, default 0.20 m)
  3. Ghost haze (opacity < min_opacity, default 0.08)

Usage:
    python -m pipeline.recon.despike input.ply [--out output.ply] [--max-ratio 14] [--max-radius 0.2]
"""
from __future__ import annotations

import argparse
import sys
import numpy as np

from . import plyio


def despike_splat(
    ply: plyio.Ply,
    max_ratio: float = 14.0,
    max_radius: float = 0.20,
    min_opacity: float = 0.08,
) -> tuple[plyio.Ply, dict]:
    d = ply.data
    total = len(d)
    if total == 0:
        return ply, {"total": 0, "kept": 0}

    s = np.stack([d["scale_0"], d["scale_1"], d["scale_2"]], 1)
    es = np.exp(s)
    s_max = es.max(1)
    s_min = np.maximum(es.min(1), 1e-7)
    ratio = s_max / s_min

    op = 1.0 / (1.0 + np.exp(-d["opacity"].astype(np.float64)))

    mask = (ratio <= max_ratio) & (s_max <= max_radius) & (op >= min_opacity)

    kept = int(mask.sum())
    stats = {
        "total": total,
        "kept": kept,
        "removed_needles": int((ratio > max_ratio).sum()),
        "removed_giant": int((s_max > max_radius).sum()),
        "removed_haze": int((op < min_opacity).sum()),
    }
    cleaned = ply.subset(np.flatnonzero(mask))
    return cleaned, stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", help="Path to input .ply")
    ap.add_argument("--out", help="Path to output .ply (default: <name>_clean.ply)")
    ap.add_argument("--max-ratio", type=float, default=14.0, help="Max ratio between scale axes (removes needles)")
    ap.add_argument("--max-radius", type=float, default=0.20, help="Max radius in meters (removes giant floaters)")
    ap.add_argument("--min-opacity", type=float, default=0.08, help="Min sigmoid opacity (removes ghost haze)")
    a = ap.parse_args(argv)

    ply = plyio.read_ply(a.input)
    cleaned, st = despike_splat(ply, max_ratio=a.max_ratio, max_radius=a.max_radius, min_opacity=a.min_opacity)

    out_path = a.out or a.input.replace(".ply", "_clean.ply")
    plyio.write_ply(out_path, cleaned)
    print(f"[despike] {st['kept']:,} / {st['total']:,} gaussians kept ({st['kept']/st['total']*100:.1f}%) -> {out_path}")
    print(f"          needles removed: {st['removed_needles']:,}, giant floaters: {st['removed_giant']:,}, haze: {st['removed_haze']:,}")


if __name__ == "__main__":
    main(sys.argv[1:])
