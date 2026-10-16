"""Multi-view association of lifted 3D detections into objects. Pure numpy.

A lifted detection (`Det3D`) carries its frame, label, score, 2D box, the scene-frame
points that support it (front-most splat gaussians inside the box) and, when those came
from the splat, the gaussian indices. Objects are built greedily, highest score first:

  a detection joins an existing object of the same synonym group if
    * their gaussian sets overlap (Jaccard >= `jaccard_merge`), or
    * their centres are closer than max(abs_dist, rel_dist * mean object size);
  a detection never joins an object that already has a detection from the same frame
  unless the gaussian overlap is strong (two chairs side by side stay two chairs).

Then: a merge pass over objects (fixes greedy fragmentation), a view/score filter, and a
class-agnostic 3D NMS (same blob called "suitcase" and "chair" -> keep the higher score).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .geometry import aabb_iou, robust_bbox
from .vocab import same_group, synonym_key


@dataclass
class Det3D:
    frame: int
    label: str
    score: float
    box: list[float]
    points: np.ndarray                      # (n,3) scene frame
    gauss: np.ndarray | None = None         # gaussian indices (splat source) or None (depth source)
    source: str = "splat"

    def __post_init__(self):
        self.points = np.asarray(self.points, np.float64).reshape(-1, 3)
        self.center, self.bmin, self.bmax = robust_bbox(self.points)

    @property
    def size(self) -> float:
        return float(np.linalg.norm(self.bmax - self.bmin))


@dataclass
class Obj:
    members: list[Det3D] = field(default_factory=list)

    def add(self, d: Det3D):
        self.members.append(d)
        self._cache = None

    @property
    def frames(self) -> set[int]:
        return {m.frame for m in self.members}

    @property
    def gauss(self) -> np.ndarray:
        g = [m.gauss for m in self.members if m.gauss is not None]
        return np.unique(np.concatenate(g)) if g else np.zeros(0, int)

    @property
    def key(self) -> str:
        return synonym_key(self.members[0].label)

    @property
    def label(self) -> str:
        """Label with the highest summed score (vote across views)."""
        votes: dict[str, float] = defaultdict(float)
        for m in self.members:
            votes[m.label] += m.score
        return max(votes.items(), key=lambda kv: kv[1])[0]

    def score(self, top_k: int = 3) -> float:
        best: dict[int, float] = {}
        for m in self.members:
            best[m.frame] = max(best.get(m.frame, 0.0), m.score)
        s = sorted(best.values(), reverse=True)[:top_k]
        return float(np.mean(s)) if s else 0.0

    def geometry(self):
        """(center, bmin, bmax) in scene frame.

        Centre = score-weighted median of per-view centres (robust to one bad lift);
        box = 10-90 percentile of the union of member points that lie near that centre.
        """
        if getattr(self, "_cache", None) is not None:
            return self._cache
        cs = np.array([m.center for m in self.members])
        c = np.median(cs, 0)
        sizes = np.array([m.size for m in self.members])
        r = max(1.5 * float(np.median(sizes)), 1e-6)
        pts = np.concatenate([m.points for m in self.members])
        near = pts[np.linalg.norm(pts - c, axis=1) <= r]
        if len(near) < 4:
            near = pts
        _, lo, hi = robust_bbox(near)
        lo, hi = np.minimum(lo, c), np.maximum(hi, c)
        self._cache = (c, lo, hi)
        return self._cache

    @property
    def size(self) -> float:
        _, lo, hi = self.geometry()
        return float(np.linalg.norm(hi - lo))


@dataclass
class AssocParams:
    abs_dist: float = 0.15        # scene units; run.py sets it from the scene extent
    rel_dist: float = 0.5         # fraction of mean object diagonal
    jaccard_merge: float = 0.15   # gaussian-set overlap that alone justifies a merge
    same_frame_jaccard: float = 0.5
    obj_merge_iou: float = 0.25   # object-object merge pass (same group)
    min_views: int = 2
    single_view_score: float = 0.5
    nms_iou: float = 0.5          # class-agnostic 3D NMS
    top_k: int = 3


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    if a is None or b is None or len(a) == 0 or len(b) == 0:
        return 0.0
    inter = len(np.intersect1d(a, b, assume_unique=True))
    return inter / (len(a) + len(b) - inter)


def _overlap_frac(a: np.ndarray, b: np.ndarray) -> float:
    """|a ∩ b| / min(|a|,|b|) for gaussian index sets."""
    if a is None or b is None or len(a) == 0 or len(b) == 0:
        return 0.0
    return len(np.intersect1d(a, b, assume_unique=True)) / min(len(a), len(b))


def _match(d: Det3D, o: Obj, p: AssocParams) -> float | None:
    """Return a match cost (lower is better) or None if d cannot join o."""
    if not same_group(d.label, o.members[0].label):
        return None
    jac = jaccard(d.gauss, o.gauss) if d.gauss is not None else 0.0
    if d.frame in o.frames and jac < p.same_frame_jaccard:
        return None
    c, _, _ = o.geometry()
    dist = float(np.linalg.norm(d.center - c))
    thr = max(p.abs_dist, p.rel_dist * 0.5 * (d.size + o.size))
    if jac >= p.jaccard_merge:
        return -jac
    if dist <= thr:
        return dist / thr
    return None


def associate(dets: list[Det3D], p: AssocParams = AssocParams()) -> list[Obj]:
    objs: list[Obj] = []
    for d in sorted(dets, key=lambda d: -d.score):
        best, best_cost = None, None
        for o in objs:
            cost = _match(d, o, p)
            if cost is not None and (best_cost is None or cost < best_cost):
                best, best_cost = o, cost
        if best is None:
            best = Obj()
            objs.append(best)
        best.add(d)
    objs = merge_objects(objs, p)
    objs = [o for o in objs if len(o.frames) >= p.min_views or o.score(p.top_k) >= p.single_view_score]
    return nms3d(objs, p)


def merge_objects(objs: list[Obj], p: AssocParams) -> list[Obj]:
    changed = True
    while changed:
        changed = False
        objs.sort(key=lambda o: -o.score(p.top_k))
        for i in range(len(objs)):
            for j in range(i + 1, len(objs)):
                a, b = objs[i], objs[j]
                if a.key != b.key or (a.frames & b.frames):
                    continue
                ca, la, ha = a.geometry()
                cb, lb, hb = b.geometry()
                near = np.linalg.norm(ca - cb) <= max(p.abs_dist, p.rel_dist * 0.5 * (a.size + b.size))
                if near or aabb_iou(la, ha, lb, hb) >= p.obj_merge_iou or jaccard(a.gauss, b.gauss) >= p.jaccard_merge:
                    for m in b.members:
                        a.add(m)
                    objs.pop(j)
                    changed = True
                    break
            if changed:
                break
    return objs


def nms3d(objs: list[Obj], p: AssocParams) -> list[Obj]:
    objs = sorted(objs, key=lambda o: -o.score(p.top_k))
    keep: list[Obj] = []
    for o in objs:
        c, lo, hi = o.geometry()
        dup = False
        for k in keep:
            kc, klo, khi = k.geometry()
            # IoU (not containment) across labels, so a laptop on a table survives;
            # containment only within a synonym group (a fragment of the same table).
            if aabb_iou(lo, hi, klo, khi) >= p.nms_iou or (
                    o.key == k.key and _overlap_frac(o.gauss, k.gauss) >= 0.8):
                dup = True
                break
        if not dup:
            keep.append(o)
    return keep
