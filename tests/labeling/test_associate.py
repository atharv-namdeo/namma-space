import numpy as np

from pipeline.labeling.associate import AssocParams, Det3D, associate
from pipeline.labeling.vocab import load_vocab, parse_vocab, synonym_key

rng = np.random.default_rng(0)


def blob(center, size=0.3, n=60, gauss_base=None):
    pts = np.asarray(center) + rng.uniform(-size / 2, size / 2, (n, 3))
    g = None if gauss_base is None else np.arange(gauss_base, gauss_base + n)
    return pts, g


def det(frame, label, score, center, size=0.3, gauss_base=None, jitter=0.0):
    pts, g = blob(np.asarray(center) + rng.normal(0, jitter, 3), size, gauss_base=gauss_base)
    return Det3D(frame, label, score, [0, 0, 10, 10], pts, g)


P = AssocParams(abs_dist=0.2)


def test_same_object_across_views_merges():
    dets = [det(f, "chair", 0.4 + 0.05 * f, [1, 0, 3], jitter=0.03) for f in range(5)]
    objs = associate(dets, P)
    assert len(objs) == 1
    o = objs[0]
    assert o.frames == set(range(5))
    assert abs(o.score(3) - np.mean([0.6, 0.55, 0.5])) < 1e-9
    c, lo, hi = o.geometry()
    np.testing.assert_allclose(c, [1, 0, 3], atol=0.1)
    assert np.all(lo <= c) and np.all(hi >= c)


def test_two_chairs_side_by_side_stay_separate():
    dets = []
    for f in range(4):
        dets.append(det(f, "chair", 0.5, [0, 0, 3], gauss_base=0))
        dets.append(det(f, "chair", 0.45, [1.0, 0, 3], gauss_base=1000))
    objs = associate(dets, P)
    assert len(objs) == 2
    assert all(len(o.frames) == 4 for o in objs)


def test_same_frame_never_merges_without_overlap():
    dets = [det(0, "laptop", 0.6, [0, 0, 2]), det(0, "laptop", 0.6, [0.05, 0, 2]),
            det(1, "laptop", 0.6, [0, 0, 2])]
    objs = associate(dets, AssocParams(abs_dist=0.2, min_views=1))
    assert len(objs) == 2


def test_synonyms_merge_and_vote():
    dets = [det(0, "table", 0.5, [0, 0, 3], 1.0), det(1, "desk", 0.3, [0.05, 0, 3], 1.0),
            det(2, "table", 0.4, [0, 0.05, 3], 1.0)]
    objs = associate(dets, P)
    assert len(objs) == 1
    assert objs[0].label == "table"


def test_different_labels_do_not_merge():
    dets = [det(0, "bottle", 0.5, [0, 0, 3], 0.1), det(1, "bottle", 0.5, [0, 0, 3], 0.1),
            det(0, "laptop", 0.5, [0.6, 0, 3], 0.3), det(1, "laptop", 0.5, [0.6, 0, 3], 0.3)]
    objs = associate(dets, P)
    assert sorted(o.label for o in objs) == ["bottle", "laptop"]


def test_gaussian_overlap_merges_even_if_centres_far():
    # a big object seen from two sides: centres differ, but the same gaussians support both
    a = Det3D(0, "shelf", 0.5, [0, 0, 1, 1], *blob([0, 0, 3], 0.4, gauss_base=0))
    b = Det3D(1, "shelf", 0.5, [0, 0, 1, 1], *blob([1.5, 0, 3], 0.4, gauss_base=10))
    objs = associate([a, b], AssocParams(abs_dist=0.1, rel_dist=0.1))
    assert len(objs) == 1


def test_single_view_dropped_unless_high_score():
    dets = [det(0, "clock", 0.3, [0, 2, 3]), det(3, "plant", 0.7, [2, 0, 3])]
    labels = sorted(o.label for o in associate(dets, P))
    assert labels == ["plant"]


def test_nms_3d_cross_label_keeps_higher():
    dets = []
    for f in range(3):
        dets.append(det(f, "suitcase", 0.6, [0, 0, 3], gauss_base=0))
        dets.append(det(f, "chair", 0.4, [0, 0, 3], gauss_base=0))
    objs = associate(dets, P)
    assert [o.label for o in objs] == ["suitcase"]


def test_small_object_on_table_survives_nms():
    dets = []
    for f in range(3):
        dets.append(det(f, "table", 0.5, [0, 0, 3], size=1.5, gauss_base=0))
        dets.append(det(f, "laptop", 0.4, [0, 0, 3], size=0.3, gauss_base=0))
    objs = associate(dets, P)
    assert sorted(o.label for o in objs) == ["laptop", "table"]


def test_vocab_parsing():
    cls = parse_vocab("""
    # comment
    door | structure | toggle | a door; a doorway
    mug  | personal  | grab   |                     | 0.4
    person | people | ignore | a person
    """)
    assert [c.label for c in cls] == ["door", "mug", "person"]
    assert cls[0].prompts == ["a door", "a doorway"]
    assert cls[1].prompts == ["a mug"] and cls[1].threshold == 0.4
    assert cls[2].ignore


def test_shipped_vocab_is_valid():
    cls = load_vocab()
    out = [c for c in cls if not c.ignore]
    assert len(out) >= 60
    labels = {c.label for c in out}
    for must in ["door", "window", "chair", "table", "fire extinguisher", "exit sign", "whiteboard",
                 "projector", "ceiling fan", "ac unit", "switchboard", "staircase", "sink", "backpack"]:
        assert must in labels
    assert {c.interact for c in out} <= {"toggle", "grab", "info"}
    assert synonym_key("desk") == synonym_key("table")
