"""Generate the web app's demo fixtures (web/fixtures/**) from the sample data.

These follow docs/ARCHITECTURE.md exactly and stand in for the real files that
pipeline/{recon,labeling,building} write to web/scenes/** . The app only uses
them when web/scenes/building.json is missing.

    python tests/web/tools/make_fixtures.py

What it does
- toWorld: RANSAC floor plane on the cliproom splat (OpenCV frame, y down) ->
  rotation that makes the floor normal +Y, scaled by SCALE (monocular, so the
  scale is a guess), floor at y=0.
- labels.json: ~10 objects picked by hand as pixel boxes on sample frames,
  lifted to 3D with the sample depth + poses (the same thing stage 3 does, just
  with hand boxes instead of OWLv2), thumbnails cropped from the frames.
- navgrid.json: 0.1 m occupancy from the splat (floor evidence -> free,
  points at 0.3-1.9 m -> blocked), clipped to the Room A polygon.
- building.json: hallway + Room A (cliproom) + 2 planned rooms + doors.
"""
import json
import os
import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
PLY = os.path.join(ROOT, "web", "scenes", "cliproom", "scene.ply")
CLIP = os.path.join(ROOT, "data", "sample", "clip1")
OUT = os.path.join(ROOT, "web", "fixtures")
SCALE = 3.5
rng = np.random.default_rng(0)


def read_ply(path):
    with open(path, "rb") as f:
        head = b""
        while not head.endswith(b"end_header\n"):
            head += f.read(1)
        props = [l.split()[-1].decode() for l in head.splitlines() if l.startswith(b"property")]
        a = np.frombuffer(f.read(), dtype="<f4").reshape(-1, len(props))
    ix = {p: i for i, p in enumerate(props)}
    xyz = a[:, [ix["x"], ix["y"], ix["z"]]].astype(np.float64)
    op = 1 / (1 + np.exp(-a[:, ix["opacity"]]))
    return xyz, op


def ransac_plane(p, iters=4000, tol=0.04):
    best = (0, None)
    for _ in range(iters):
        s = p[rng.choice(len(p), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        d = -n @ s[0]
        c = (np.abs(p @ n + d) < tol).sum()
        if c > best[0]:
            best = (c, (n, d))
    return best[1]


def main():
    xyz, op = read_ply(PLY)
    p = xyz[op > 0.3]
    xyz_op = p.copy()
    lo, hi = np.percentile(p, 1, 0), np.percentile(p, 99, 0)
    p = p[np.all((p > lo) & (p < hi), 1)]
    # Floor line: monocular depth makes the far floor drift up, so fit the floor
    # as a line y = a + b*z over the lowest points per depth bin (camera is ~level).
    zs, ys = [], []
    for z in np.arange(0.4, 7.0, 0.4):
        m = (p[:, 2] > z) & (p[:, 2] < z + 0.4) & (np.abs(p[:, 0]) < 1.5)
        if m.sum() > 50:
            zs.append(z + 0.2)
            ys.append(np.percentile(p[m, 1], 92))
    b_, a_ = np.polyfit(zs, ys, 1)
    up = np.array([0.0, -1.0, b_])
    up /= np.linalg.norm(up)
    d = -a_ / np.sqrt(1 + b_ * b_)  # up.p on the floor
    X = np.array([1.0, 0, 0])
    Z = np.cross(X, up)
    R = np.stack([X, up, Z])  # rows: world axes in scene coords
    M = np.eye(4)
    M[:3, :3] = SCALE * R
    M[1, 3] = -SCALE * d
    print("floor fit a=%.3f b=%.3f (pitch %.1f deg)" % (a_, b_, np.degrees(np.arctan(b_))))
    to_world = lambda q: (np.c_[q, np.ones(len(q))] @ M.T)[:, :3]

    w = to_world(p)
    bmin = np.percentile(w, 1, 0)
    bmax = np.percentile(w, 99, 0)
    print("toWorld\n", M.round(4))
    print("bounds", bmin.round(2), bmax.round(2))

    # ---- room polygon (axis aligned rectangle around the dense part) ----
    x0, x1 = np.percentile(w[:, 0], [3, 97])
    z0, z1 = np.percentile(w[:, 2], [3, 99.5])
    poses = np.load(os.path.join(CLIP, "poses.npy"))
    cams = to_world(poses[:, :3, 3])
    z1 = max(z1, cams[:, 2].max() + 1.0)
    x0, x1, z0, z1 = np.floor(x0 * 2) / 2, np.ceil(x1 * 2) / 2, np.floor(z0 * 2) / 2, np.ceil(z1 * 2) / 2 + 0.5
    room = [[x0, z0], [x1, z0], [x1, z1], [x0, z1]]
    print("room A", room)

    # ---- navgrid ----
    cs = 0.1
    gx0, gz0 = x0, z0
    W, H = int(round((x1 - x0) / cs)), int(round((z1 - z0) / cs))
    i = np.floor((w[:, 0] - gx0) / cs).astype(int)
    j = np.floor((w[:, 2] - gz0) / cs).astype(int)
    ok = (i >= 0) & (i < W) & (j >= 0) & (j < H)
    floor = np.zeros((H, W), int)
    obst = np.zeros((H, W), int)
    fm = ok & (np.abs(w[:, 1]) < 0.25)
    om = ok & (w[:, 1] > 0.3) & (w[:, 1] < 1.9)
    np.add.at(floor, (j[fm], i[fm]), 1)
    np.add.at(obst, (j[om], i[om]), 1)

    def blur(a, r):
        out = np.zeros_like(a, dtype=float)
        for dj in range(-r, r + 1):
            for di in range(-r, r + 1):
                out += np.roll(np.roll(a, dj, 0), di, 1)
        return out

    fl = blur(floor, 3)
    ob = blur(obst, 1)
    grid = np.full((H, W), 2, int)  # unknown
    grid[fl > 0] = 0
    # obstacles: the densest 12% of above-floor cells, opened to drop speckle
    thr = max(6.0, np.percentile(ob[ob > 0], 88))
    occ = ob >= thr
    er = blur(occ.astype(int), 1) >= 9
    occ = blur(er.astype(int), 1) > 0
    grid[occ] = 1
    # walls: 0.2 m border is blocked, except a 1.2 m door gap on the hallway side (z1)
    grid[:2, :] = 1
    grid[:, :2] = 1
    grid[:, -2:] = 1
    grid[-2:, :] = 1
    door_x = 0.0
    di0 = int((door_x - 0.6 - gx0) / cs)
    di1 = int((door_x + 0.6 - gx0) / cs)
    grid[-6:, di0:di1] = 0
    # keep the area around the spawn / capture start free so the demo starts walkable
    for c in cams:
        ci, cj = int((c[0] - gx0) / cs), int((c[2] - gz0) / cs)
        grid[max(cj - 3, 0):cj + 4, max(ci - 3, 0):ci + 4] = np.where(
            grid[max(cj - 3, 0):cj + 4, max(ci - 3, 0):ci + 4] == 1, 1, 0)
    flat = grid.reshape(-1)
    rle = []
    for v in flat:
        if rle and rle[-1][0] == int(v):
            rle[-1][1] += 1
        else:
            rle.append([int(v), 1])
    print("navgrid", W, H, "free", (flat == 0).mean().round(2), "blocked", (flat == 1).mean().round(2))

    spawn = cams[0].copy()
    spawn_yaw = 0.0  # looking down -Z (the first camera looked along +z_cv, which maps to -Z)
    fwd = M[:3, :3] @ np.array([0, 0, 1.0])
    spawn_yaw = float(np.arctan2(-fwd[0], -fwd[2]))

    # ---- labels: hand boxes on sample frames lifted with depth + pose ----
    K = json.load(open(os.path.join(CLIP, "intrinsics.json")))
    objs = [
        # frame, (x0,y0,x1,y1), label, category, interact type, description
        (0, (262, 298, 340, 344), "robot rover", "robot", "grab",
         "Six-wheel rover prototype parked on the floor. Grab its proxy box in VR to move it."),
        (0, (98, 204, 142, 234), "laptop", "electronics", "info",
         "Laptop on the left workbench, used for flashing the rover's ESP32."),
        (0, (102, 266, 144, 316), "backpack", "bag", "grab",
         "Black backpack left under the left workbench."),
        (0, (234, 14, 312, 64), "ceiling fan", "fixture", "toggle",
         "Ceiling fan near the entrance. Toggle to mark it on or off in the twin."),
        (0, (198, 36, 226, 54), "ceiling light", "light", "toggle",
         "LED panel light. Toggle to mark it on or off."),
        (60, (24, 112, 90, 232), "window", "window", "info",
         "Sliding window on the left wall, faces the parking lot."),
        (60, (322, 230, 492, 288), "workbench", "furniture", "info",
         "Shared workbench in the middle of the lab with laptops and tools."),
        (60, (380, 238, 420, 294), "plastic chair", "furniture", "grab",
         "Stackable plastic chair."),
        (120, (70, 286, 140, 354), "cardboard box", "storage", "grab",
         "Open cardboard box with spare parts."),
        (200, (22, 232, 162, 274), "wash basin", "plumbing", "info",
         "Wash basin on the far wall with a tap above it."),
        (200, (312, 182, 358, 198), "power socket", "electrical", "toggle",
         "Switchboard with three sockets. Toggle to mark the circuit live or off."),
        (60, (196, 146, 228, 258), "door", "door", "toggle",
         "Side door on the left wall. Toggle to mark it open or closed."),
    ]
    os.makedirs(os.path.join(OUT, "cliproom", "thumbs"), exist_ok=True)
    out_objs = []
    for k, (fi, bb, label, cat, itype, desc) in enumerate(objs, 1):
        rgb = Image.open(os.path.join(CLIP, "rgb", f"{fi:05d}.jpg"))
        # project the splat into this frame and keep the points inside the box
        Twc = poses[fi]
        Tcw = np.linalg.inv(Twc)
        pc = (np.c_[xyz_op, np.ones(len(xyz_op))] @ Tcw.T)[:, :3]
        front = pc[:, 2] > 0.05
        u = K["fx"] * pc[:, 0] / np.where(front, pc[:, 2], 1) + K["cx"]
        v = K["fy"] * pc[:, 1] / np.where(front, pc[:, 2], 1) + K["cy"]
        u0, v0, u1, v1 = bb
        inb = front & (u >= u0) & (u < u1) & (v >= v0) & (v < v1)
        zs = pc[inb, 2]
        zc = np.percentile(zs, 30)
        sel = inb & (np.abs(pc[:, 2] - zc) < 0.2 * zc)
        pw = to_world(xyz_op[sel])
        mn, mx = np.percentile(pw, 5, 0), np.percentile(pw, 95, 0)
        if mn[1] < 0:  # monocular floor noise: rest the object on the floor
            mx[1] -= mn[1]
            mn[1] = 0.0
        ctr = (mn + mx) / 2
        oid = f"obj-{k:03d}"
        pad = 8
        crop = rgb.crop((max(u0 - pad, 0), max(v0 - pad, 0), min(u1 + pad, rgb.width), min(v1 + pad, rgb.height)))
        crop.thumbnail((160, 160))
        crop.save(os.path.join(OUT, "cliproom", "thumbs", f"{oid}.jpg"), quality=82)
        out_objs.append({
            "id": oid, "label": label, "category": cat,
            "score": round(float(0.45 + 0.5 * rng.random()), 2),
            "center": [round(float(v), 3) for v in ctr],
            "bbox": {"min": [round(float(v), 3) for v in mn], "max": [round(float(v), 3) for v in mx]},
            "views": [fi, fi + 1, fi + 2],
            "thumbnail": f"thumbs/{oid}.jpg",
            "interact": {"type": itype, "description": desc},
        })
        print(f"{oid} {label:14s} ctr {np.round(ctr, 2)} size {np.round(mx - mn, 2)}")

    r3 = lambda a: [round(float(v), 3) for v in a]
    scene = {
        "id": "cliproom",
        "name": "Room A",
        "splat": "../../scenes/cliproom/scene.ply",
        "toWorld": [round(float(v), 6) for v in M.reshape(-1)],
        "bounds": {"min": r3(bmin), "max": r3(bmax)},
        "floorY": 0.0,
        "spawn": {"position": r3([spawn[0], 1.6, spawn[2]]), "yaw": round(spawn_yaw, 4)},
        "metric": False,
        "source": "monomap clip1 + Brush 6000 steps (fixture toWorld: RANSAC floor, scale guessed)",
        "refinements": [
            {"id": "r1", "region": {"min": r3([x0 + 0.5, 0, z0 + 1.0]), "max": r3([x0 + 3.0, 2.4, z0 + 3.5])},
             "date": "2026-10-20"},
            {"id": "r2", "region": {"min": r3([x1 - 2.5, 0, z1 - 4.0]), "max": r3([x1 - 0.3, 2.0, z1 - 1.5])},
             "date": "2026-10-22"},
        ],
    }
    labels = {"sceneId": "cliproom", "model": "fixture (hand boxes lifted with sample depth)", "objects": out_objs}
    navgrid = {"sceneId": "cliproom", "cellSize": cs, "origin": [round(gx0, 3), round(gz0, 3)],
               "width": W, "height": H, "floorY": 0.0, "encoding": "rle", "data": rle}

    # ---- building ----
    hz0, hz1 = z1, z1 + 3.0
    hall = [[x0 - 9, hz0], [x1 + 12, hz0], [x1 + 12, hz1], [x0 - 9, hz1]]
    room_b = [[x1, z1 - 9], [x1 + 8, z1 - 9], [x1 + 8, z1], [x1, z1]]
    room_c = [[x0 - 1, hz1], [x0 + 7, hz1], [x0 + 7, hz1 + 7], [x0 - 1, hz1 + 7]]
    building = {
        "name": "Demo building (fixture)",
        "floors": [{"id": "G", "name": "Ground", "elevation": 0.0}],
        "spaces": [
            {"id": "hall", "kind": "hallway", "name": "Main hallway", "floor": "G", "sceneId": None,
             "polygon": hall, "status": "planned"},
            {"id": "room-a", "kind": "room", "name": "Room A", "floor": "G", "sceneId": "cliproom",
             "polygon": room, "status": "scanned"},
            {"id": "room-b", "kind": "room", "name": "Room B", "floor": "G", "sceneId": None,
             "polygon": room_b, "status": "planned"},
            {"id": "room-c", "kind": "room", "name": "Room C", "floor": "G", "sceneId": None,
             "polygon": room_c, "status": "planned"},
        ],
        "doors": [
            {"id": "d1", "between": ["hall", "room-a"], "position": [door_x, 0.0, z1]},
            {"id": "d2", "between": ["hall", "room-b"], "position": [x1 + 4, 0.0, z1]},
            {"id": "d3", "between": ["hall", "room-c"], "position": [x0 + 3, 0.0, hz1]},
        ],
        "scenes": {"cliproom": "fixtures/cliproom/scene.json"},
    }
    os.makedirs(os.path.join(OUT, "cliproom"), exist_ok=True)
    dump = lambda name, obj: json.dump(obj, open(os.path.join(OUT, name), "w"), indent=1)
    dump("building.json", building)
    dump("cliproom/scene.json", scene)
    dump("cliproom/labels.json", labels)
    json.dump(navgrid, open(os.path.join(OUT, "cliproom", "navgrid.json"), "w"), separators=(",", ":"))
    print("spawn", spawn.round(2), "yaw", spawn_yaw)


if __name__ == "__main__":
    main()
