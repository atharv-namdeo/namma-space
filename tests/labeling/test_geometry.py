import struct

import numpy as np
import pytest

from pipeline.labeling import geometry as G

K = G.intrinsics_matrix(544, 544, 320, 180)


def look_pose(t, yaw=0.0):
    """camera->world with the camera at t, rotated about the y axis by yaw."""
    c, s = np.cos(yaw), np.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    T[:3, 3] = t
    return T


def test_project_identity_known_pixels():
    pts = np.array([[0, 0, 2.0], [1, 0, 2.0], [0, -0.5, 1.0]])
    uv, z = G.project(pts, np.eye(4), K)
    np.testing.assert_allclose(z, [2, 2, 1])
    np.testing.assert_allclose(uv[0], [320, 180])
    np.testing.assert_allclose(uv[1], [320 + 544 / 2, 180])
    np.testing.assert_allclose(uv[2], [320, 180 - 272])


@pytest.mark.parametrize("yaw", [0.0, 0.4, -1.2])
def test_project_backproject_roundtrip(yaw):
    rng = np.random.default_rng(0)
    pose = look_pose([0.3, -0.2, 1.0], yaw)
    pc = np.c_[rng.uniform(-1, 1, (50, 2)), rng.uniform(0.5, 5, 50)]
    pw = G.transform_points(pose, pc)
    uv, z = G.project(pw, pose, K)
    np.testing.assert_allclose(z, pc[:, 2], atol=1e-9)
    back = G.backproject(uv[:, 0], uv[:, 1], z, pose, K)
    np.testing.assert_allclose(back, pw, atol=1e-9)


def test_points_behind_camera_have_negative_z():
    _, z = G.project(np.array([[0, 0, -1.0]]), np.eye(4), K)
    assert z[0] < 0


def test_lift_box_keeps_front_object_not_wall():
    rng = np.random.default_rng(1)
    # wall at z=4 filling the view, object (cube) at z~2 in the image centre
    wall = np.c_[rng.uniform(-3, 3, 4000), rng.uniform(-2, 2, 4000), np.full(4000, 4.0)]
    obj = np.c_[rng.uniform(-0.2, 0.2, 500), rng.uniform(-0.2, 0.2, 500), rng.uniform(1.9, 2.1, 500)]
    pts = np.r_[wall, obj]
    uv, z = G.project(pts, np.eye(4), K)
    zb = G.zbuffer(uv, z, 640, 360, 4)
    # 2D box of the object, a bit loose (includes wall around it)
    box = (320 - 70, 180 - 70, 320 + 70, 180 + 70)
    idx = G.lift_box_points(uv, z, box, zb)
    assert len(idx) > 50
    assert (idx >= 4000).mean() > 0.95, "wall points leaked into the object"
    c, lo, hi = G.robust_bbox(pts[idx])
    np.testing.assert_allclose(c, [0, 0, 2.0], atol=0.1)


def test_lift_box_occluded_points_removed_by_zbuffer():
    # two layers at the same pixels: front at z=1, back at z=3 -> only front survives
    g = np.stack(np.meshgrid(np.linspace(-0.3, 0.3, 30), np.linspace(-0.3, 0.3, 30)), -1).reshape(-1, 2)
    front = np.c_[g * 1, np.full(len(g), 1.0)]
    back = np.c_[g * 3, np.full(len(g), 3.0)]
    pts = np.r_[front, back]
    uv, z = G.project(pts, np.eye(4), K)
    zb = G.zbuffer(uv, z, 640, 360, 4)
    idx = G.lift_box_points(uv, z, (0, 0, 640, 360), zb, near_pct=90)
    assert np.all(idx < len(front))


def test_aabb_iou():
    assert G.aabb_iou([0, 0, 0], [1, 1, 1], [0, 0, 0], [1, 1, 1]) == pytest.approx(1)
    assert G.aabb_iou([0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3]) == 0
    assert G.aabb_iou([0, 0, 0], [2, 1, 1], [1, 0, 0], [3, 1, 1]) == pytest.approx(1 / 3)


def test_read_ply_respects_header_field_order(tmp_path):
    # Brush writes fields in lexical order (f_rest_0, f_rest_1, f_rest_10, ...) - never assume order
    names = ["f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "z", "x", "y"]
    rows = [[0.0, 0.0, 0.0, 2.0, -3.0, -3.0, -3.0, 5.0, 1.0, 2.0],
            [1.0, 1.0, 1.0, -2.0, -1.0, -1.0, -1.0, 6.0, 3.0, 4.0]]
    head = "ply\nformat binary_little_endian 1.0\nelement vertex 2\n" + \
        "".join(f"property float {n}\n" for n in names) + "end_header\n"
    p = tmp_path / "s.ply"
    p.write_bytes(head.encode() + b"".join(struct.pack("<10f", *r) for r in rows))
    s = G.load_splat(p)
    np.testing.assert_allclose(s.xyz, [[1, 2, 5], [3, 4, 6]])
    np.testing.assert_allclose(s.opacity, 1 / (1 + np.exp([-2.0, 2.0])), rtol=1e-6)
    np.testing.assert_allclose(s.scale[0], np.exp(-3.0), rtol=1e-6)
    assert len(s.filtered(0.5).xyz) == 1
