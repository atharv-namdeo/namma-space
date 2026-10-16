"""Golden routes from the reference router (pipeline/building/astar.py) for the
JS port test (tests/web/unit.spec.mjs).

    python tests/web/tools/make_golden_routes.py
"""
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)
from pipeline.building.astar import Building, path_world  # noqa: E402
from pipeline.building.grid import NavGrid  # noqa: E402

CASES = [((0, -1), (6, -3)), ((-7, -4), (0, -1.5)), ((1.5, 4), (-1, -2)), ((-0.2, -0.5), (0.3, -2)),
         ((0, -0.5), (0, -7)), ((-8, -6), (7, -1)), ((2.5, 5), (0.2, -1.2))]

with open(os.path.join(ROOT, "web", "scenes", "building.json"), encoding="utf-8") as f:
    data = json.load(f)
b = Building(data, os.path.join(ROOT, "web"))
out = []
for a, t in CASES:
    out.append({"kind": "building", "from": a, "to": t, "result": b.route(list(a), list(t))})
g = NavGrid.load(os.path.join(ROOT, "web", "scenes", "cliproom", "navgrid.json"))
for a, t in [((0, -0.5), (-0.2, -1.6)), ((0, 0), (0.5, -3)), ((0, 0), (0, -7))]:
    pl, L = path_world(g, list(a), list(t))
    out.append({"kind": "navgrid", "from": a, "to": t, "result": None if pl is None else {"polyline": pl, "length": L}})
dst = os.path.join(ROOT, "tests", "web", "golden", "routes.json")
os.makedirs(os.path.dirname(dst), exist_ok=True)
json.dump(out, open(dst, "w"), indent=0)
for o in out:
    r = o["result"]
    print(o["kind"], o["from"], o["to"], "unreachable" if r is None else f"{r['length']:.3f} {len(r['polyline'])} {r.get('spaces', '')}")
