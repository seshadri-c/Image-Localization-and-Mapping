import cv2
import numpy as np

from imagelocmap.tracking import detect_features, klt_track, match_descriptors, orb_describe


def textured(seed=0, h=240, w=320):
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, size=(h // 4, w // 4), dtype=np.uint8)
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(img, (0, 0), 1.2)


def shift(img, dx, dy):
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, img.shape[::-1], flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def test_detectors_return_pixels_inside_image():
    g = textured()
    for kind in ("sift", "gftt", "orb"):
        p = detect_features(g, kind, 300)
        assert p.ndim == 2 and p.shape[1] == 2 and 20 < len(p) <= 300
        assert (p >= 0).all() and (p[:, 0] < g.shape[1]).all() and (p[:, 1] < g.shape[0]).all()


def test_detect_respects_existing_points():
    g = textured()
    p = detect_features(g, "gftt", 200)
    q = detect_features(g, "gftt", 200, existing=p, min_dist=8)
    d = np.linalg.norm(q[:, None] - p[None], axis=2).min(axis=1)
    assert (d >= 7).all()


def test_klt_recovers_known_shift():
    a = textured(1)
    b = shift(a, 3.2, -2.1)
    p = detect_features(a, "gftt", 300)
    p = p[(p[:, 0] > 20) & (p[:, 0] < 300) & (p[:, 1] > 20) & (p[:, 1] < 220)]
    keep, q = klt_track(a, b, p)
    assert keep.sum() > 0.7 * len(p)
    d = q - p[keep]
    assert abs(np.median(d[:, 0]) - 3.2) < 0.1 and abs(np.median(d[:, 1]) + 2.1) < 0.1
    assert np.abs(d - [3.2, -2.1]).max() < 0.5


def test_klt_backward_check_rejects_unmatched_regions():
    a = textured(2)
    b = shift(a, 2.0, 0.0)
    b[100:200, 100:200] = textured(99)[100:200, 100:200]  # replaced content: no true correspondence
    p = detect_features(a, "gftt", 400)
    keep, q = klt_track(a, b, p)
    inside = (p[:, 0] > 115) & (p[:, 0] < 185) & (p[:, 1] > 115) & (p[:, 1] < 185)
    surviving_inside = keep[inside].mean()
    surviving_outside = keep[~inside & (p[:, 0] > 20) & (p[:, 0] < 300)].mean()
    assert surviving_outside > 0.7
    assert surviving_inside < 0.5 * surviving_outside


def test_klt_empty_input():
    g = textured()
    keep, q = klt_track(g, g, np.zeros((0, 2), np.float32))
    assert keep.size == 0 and q.shape == (0, 2)


def test_orb_matching_recovers_rotation_translation():
    a = textured(3, 360, 480)
    M = cv2.getRotationMatrix2D((240, 180), 4.0, 1.0)
    M[:, 2] += [6, -4]
    b = cv2.warpAffine(a, M, (480, 360), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    pa, da = orb_describe(a, 1500)
    pb, db = orb_describe(b, 1500)
    ia, ib = match_descriptors(da, db, 0.8)
    assert len(ia) >= 50
    assert len(set(ib)) == len(ib)                      # one-to-one
    pred = (M[:, :2] @ pa[ia].T).T + M[:, 2]
    err = np.linalg.norm(pred - pb[ib], axis=1)
    assert np.mean(err < 2.0) > 0.9                      # >90 % of ratio-test matches are geometrically correct
    assert len(ia) == len(np.unique(ia))


def test_match_descriptors_edge_cases():
    z = np.zeros((0, 32), np.uint8)
    d = np.random.default_rng(0).integers(0, 255, (10, 32), dtype=np.uint8)
    assert match_descriptors(z, d)[0].size == 0
    assert match_descriptors(d, d[:1])[0].size == 0
    ia, ib = match_descriptors(d, d, 0.8)
    assert (ia == ib).all() and len(ia) == 10           # identical sets match themselves
