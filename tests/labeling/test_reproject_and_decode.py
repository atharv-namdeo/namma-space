import json

import numpy as np
import pytest

from pipeline.labeling import reproject as R
from pipeline.labeling.detector import DecodeParams, box_iou, decode, nms
from pipeline.labeling.vocab import VocabClass


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    T = np.eye(4)
    T[1:3, 1:3] = [[c, -s], [s, c]]
    return T


def test_apply_point_and_bbox_rotation():
    T = rot_x(np.pi)  # OpenCV y-down,z-fwd -> y-up,z-back
    T[:3, 3] = [1, 2, 3]
    np.testing.assert_allclose(R.apply_point(T, [0, 1, 2]), [1, 1, 1], atol=1e-12)
    lo, hi = R.apply_bbox(T, [0, 0, 0], [1, 1, 1])
    np.testing.assert_allclose(lo, [1, 1, 2], atol=1e-12)
    np.testing.assert_allclose(hi, [2, 2, 3], atol=1e-12)


def test_bbox_45deg_contains_all_corners():
    c, s = np.cos(np.pi / 4), np.sin(np.pi / 4)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    lo, hi = R.apply_bbox(T, [-1, -1, 0], [1, 1, 1])
    np.testing.assert_allclose(hi[:2], [np.sqrt(2)] * 2)
    np.testing.assert_allclose(lo[:2], [-np.sqrt(2)] * 2)


def test_reproject_cli_roundtrip(tmp_path):
    scene = tmp_path / "scene"
    scene.mkdir()
    labels = {"sceneId": "x", "objects": [{
        "id": "obj-001", "label": "chair", "center": [0, 0, 0], "bbox": {"min": [0, 0, 0], "max": [0, 0, 0]},
        "center_scene": [0.5, 1.0, 2.0], "bbox_scene": {"min": [0, 0.5, 1.5], "max": [1, 1.5, 2.5]}}]}
    (scene / "labels.json").write_text(json.dumps(labels))
    # no scene.json -> identity
    R.main(["--scene", str(scene)])
    o = json.loads((scene / "labels.json").read_text())["objects"][0]
    assert o["center"] == [0.5, 1.0, 2.0]
    # with a toWorld: flip y,z and lift by 0.3
    T = rot_x(np.pi)
    T[1, 3] = 0.3
    (scene / "scene.json").write_text(json.dumps({"toWorld": T.reshape(-1).tolist()}))
    R.main(["--scene", str(scene)])
    out = json.loads((scene / "labels.json").read_text())
    o = out["objects"][0]
    np.testing.assert_allclose(o["center"], [0.5, -0.7, -2.0], atol=1e-4)
    np.testing.assert_allclose(o["bbox"]["min"], [0, -1.2, -2.5], atol=1e-4)
    np.testing.assert_allclose(o["bbox"]["max"], [1, -0.2, -1.5], atol=1e-4)
    assert o["center_scene"] == [0.5, 1.0, 2.0]  # untouched
    assert out["toWorld"]["source"].endswith("scene.json")
    # idempotent
    R.main(["--scene", str(scene)])
    assert json.loads((scene / "labels.json").read_text())["objects"][0]["center"] == o["center"]


def test_reproject_rejects_missing_scene_fields():
    with pytest.raises(ValueError):
        R.reproject({"objects": [{"id": "a", "center": [0, 0, 0]}]}, np.eye(4), "x")


def test_nms_and_iou():
    b = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [20, 20, 30, 30]], float)
    assert box_iou(b[:1], b[1:2])[0, 0] == pytest.approx(81 / 100)
    assert nms(b, np.array([0.9, 0.8, 0.7]), 0.5) == [0, 2]


def test_decode_numpy_head():
    # 3 patches, 2 classes + a suppressor; embeddings chosen so patch i matches class i
    classes = [VocabClass("chair", "furniture", "info"), VocabClass("lamp", "fixture", "toggle"),
               VocabClass("person", "people", "ignore")]
    text = np.eye(3, 4)
    ce = np.eye(3, 4)
    feats = {"class_embeds": ce, "logit_shift": np.zeros(3), "logit_scale": np.full(3, 5.0),
             "boxes": np.array([[0.25, 0.25, 0.1, 0.1], [0.75, 0.25, 0.1, 0.1], [0.5, 0.5, 0.2, 0.2]])}
    dets = decode(feats, text, classes, scale=640, img_w=640, img_h=360, p=DecodeParams(threshold=0.5))
    labels = sorted(d["label"] for d in dets)
    assert labels == ["chair", "lamp"]  # person (ignore) never output
    chair = next(d for d in dets if d["label"] == "chair")
    assert chair["box"] == [128.0, 128.0, 192.0, 192.0]
    assert chair["score"] == pytest.approx(1 / (1 + np.exp(-5)), abs=1e-4)
