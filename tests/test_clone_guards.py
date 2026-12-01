"""Printed matter and symmetric layouts are not clones, real copies still are, and the panel comparison gives the same
answer every time.  Each rule has a case it decides and, where the detector reaches it, a case flagged without it."""
from __future__ import annotations

from unittest import mock

import cv2
import numpy as np
import pytest

from paperinspector import clone, imgchecks, imgdup, synth
from paperinspector.models import Box, Panel


@pytest.fixture(autouse=True)
def _fresh_cache():
    clone._MIRROR_CACHE.clear()
    yield
    clone._MIRROR_CACHE.clear()


def _without_guards(fn, img):
    clone._MIRROR_CACHE.clear()
    with mock.patch.object(clone, "_typeset_repeat", lambda g, c: False), \
            mock.patch.object(clone, "_judge_mirror", lambda g, c: c):
        out = fn(img)
    clone._MIRROR_CACHE.clear()
    return out


def _covers(cs, src, dst, tol=0.3):
    return [c for c in cs if (clone._contained(c.src, src) > tol and clone._contained(c.dst, dst) > tol)
            or (clone._contained(c.src, dst) > tol and clone._contained(c.dst, src) > tol)]


# ------------------------------------------------------------------ printed matter (same-orientation repeats)

def _word_twice(page: np.ndarray, at_a, at_b, word="Glycerol") -> tuple[np.ndarray, clone.Clone]:
    img = page.copy()
    for x, y in (at_a, at_b):
        cv2.putText(img, word, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 20, 2, cv2.LINE_AA)
    w, h = 110, 26
    src = [at_a[0] - 2, at_a[1] - 21, w, h]
    dst = [at_b[0] - 2, at_b[1] - 21, w, h]
    return img, clone.Clone(src, dst, (dst[0] - src[0], dst[1] - src[1]), 12, 0.95)


def test_a_label_printed_twice_on_one_line_is_printed_matter():
    page = np.tile(np.linspace(150, 250, 400, dtype=np.float32), (120, 1)).astype(np.uint8)   # a shaded page
    g, c = _word_twice(page, (10, 50), (220, 50))
    assert clone._page(clone._region(g, c.src))[1] <= clone.PAGE_MAX       # no single page tone: lining up decides
    assert clone._typeset_repeat(g, c)
    with mock.patch.object(clone, "AXIS_TOL", -1):
        assert not clone._typeset_repeat(g, c)


def test_a_word_repeated_anywhere_on_a_flat_page_is_printed_matter():
    g, c = _word_twice(np.full((160, 400), 250, np.uint8), (10, 40), (230, 120))
    assert abs(c.shift[0]) > 50 and abs(c.shift[1]) > 50                    # not lined up: the page tone decides
    assert clone._typeset_repeat(g, c)
    with mock.patch.object(clone, "PAGE_MAX", 1.0):
        assert not clone._typeset_repeat(g, c)


def _nuclei(rng, h=320, w=320) -> np.ndarray:
    """Bright nuclei on a dark, noisy background, as a nuclear stain is usually shown."""
    m = np.zeros((h, w), np.float32)
    for _ in range(int(rng.integers(150, 260))):
        cv2.ellipse(m, (int(rng.uniform(0, w)), int(rng.uniform(0, h))),
                    (int(rng.uniform(5, 12)), int(rng.uniform(5, 12))), float(rng.uniform(0, 180)), 0, 360,
                    float(rng.uniform(180, 250)), -1, cv2.LINE_AA)
    img = rng.poisson(np.clip(cv2.GaussianBlur(m, (0, 0), 0.7) + 15, 0, None)).astype(np.float32)
    return cv2.cvtColor(np.clip(img + rng.normal(0, 2.5, (h, w)), 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def _puncta(rng, h=320, w=320) -> np.ndarray:
    """Dense small bright spots on a dark, noisy background: hard edges everywhere."""
    m = np.zeros((h, w), np.float32)
    for _ in range(int(rng.integers(900, 1200))):
        centre = (int(rng.uniform(0, w)), int(rng.uniform(0, h)))
        cv2.ellipse(m, centre, (int(rng.uniform(2, 4)), int(rng.uniform(2, 4))), 0, 0, 360,
                    float(rng.uniform(180, 250)), -1, cv2.LINE_AA)
    img = rng.poisson(np.clip(m + 15, 0, None)).astype(np.float32)
    return np.clip(img + rng.normal(0, 2.5, (h, w)), 0, 255).astype(np.uint8)


def test_hard_edged_spots_on_a_noisy_dark_background_are_not_a_page():
    g = _puncta(np.random.default_rng(7))
    c = clone.Clone([40, 30, 80, 80], [40, 190, 80, 80], (0, 160), 12, 0.95)    # lined up, hard edges
    a, b = clone._region(g, c.src), clone._region(g, c.dst)
    assert min(clone._steep(a), clone._steep(b)) > clone.STEEP_MAX
    assert not clone._typeset_repeat(g, c)
    with mock.patch.object(clone, "PAGE_LIGHT", 0):
        assert clone._typeset_repeat(g, c)


def test_heavy_pixel_noise_is_not_counted_as_printed_edges():
    rng = np.random.default_rng(3)
    g = np.clip(200 + rng.normal(0, 45, (120, 300)), 0, 255).astype(np.uint8)
    c = clone.Clone([10, 20, 80, 80], [180, 20, 80, 80], (170, 0), 12, 0.95)
    r = clone._region(g, c.src)
    raw = np.hypot(cv2.Sobel(r, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(r, cv2.CV_32F, 0, 1, ksize=3))
    assert float((raw > 200).mean()) > clone.STEEP_MAX                       # unfiltered, the noise looks steep
    assert not clone._typeset_repeat(g, c)


@pytest.mark.parametrize("seed", range(3))
def test_cells_copied_straight_down_in_a_nuclear_stain_are_still_found(seed):
    rng = np.random.default_rng(seed)
    img = _nuclei(rng)
    src, dst = [60, 20, 80, 80], [60, 200, 80, 80]
    img[200:280, 60:140] = img[20:100, 60:140]
    assert _covers(_without_guards(clone.find, img), src, dst)
    assert _covers(clone.find(img), src, dst)


def _lane_copy(seed: int, gain: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    b = synth.blot(rng, lanes=6)
    if gain != 1.0:
        b = synth.adjust(b, gain, -60)
    out = b.copy()
    out[:, 4 * 42:5 * 42] = b[:, 42:2 * 42]          # lane 2 pasted over lane 5, on the same rows
    return out


# every (gain, seed) the detector finds without the guards; the copy lines up with a row, like typesetting
FOUND_LANE_COPIES = ([(1.0, s) for s in range(6)] + [(1.5, s) for s in (1, 2, 3, 4, 5)]
                     + [(1.8, s) for s in (2, 3, 4, 5)] + [(2.2, s) for s in (2, 3, 4)] + [(3.0, 0)])


@pytest.mark.parametrize("gain,seed", FOUND_LANE_COPIES)
def test_a_lane_copied_sideways_in_a_blot_is_still_found(gain, seed):
    img = _lane_copy(seed, gain)
    src, dst = [42, 0, 42, img.shape[0]], [168, 0, 42, img.shape[0]]
    assert _covers(_without_guards(clone.find, img), src, dst)
    assert _covers(clone.find(img), src, dst)


# ------------------------------------------------------------------ mirrored copies and symmetric layouts

def _symmetric_row(seed: int, H: int = 150, W: int = 640) -> np.ndarray:
    """Identical shapes in a row, each symmetric about its own horizontal axis, every one with its own noise."""
    rng = np.random.default_rng(seed)
    base = np.full((H, W), 150, np.float32)
    for cx in range(60, W, 105):
        cv2.ellipse(base, (cx, 70), (30, 14), 0, 0, 360, 60, -1, cv2.LINE_AA)
        cv2.circle(base, (cx - 12, 70), 5, 200, -1, cv2.LINE_AA)
    tex = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 1.5) * 25
    return np.clip(cv2.GaussianBlur(base, (0, 0), 1.0) + tex + rng.normal(0, 3, (H, W)), 0, 255).astype(np.uint8)


@pytest.mark.parametrize("seed", [0, 1, 2, 4, 6])
def test_a_row_of_symmetric_shapes_is_not_a_mirrored_copy(seed):
    img = _symmetric_row(seed)
    assert _without_guards(clone.find_mirrored, img)          # the shapes mirror onto their neighbours
    assert clone.find_mirrored(img) == []                     # their noise does not: dropped


def _bands(copied_noise: float) -> np.ndarray:
    """Two identical drawn bands side by side; `copied_noise` of the right one's noise is the left one's, flipped
    (1: a flipped copy, 0: two separate bands, in between: a copy whose noise was partly lost to re-compression)."""
    rng = np.random.default_rng(3)
    base = np.full((120, 240), 150, np.float32)
    for cx in (60, 180):
        cv2.ellipse(base, (cx, 60), (30, 14), 0, 0, 360, 60, -1, cv2.LINE_AA)
    noise = rng.normal(0, 4, base.shape).astype(np.float32)
    if copied_noise:
        own = rng.normal(0, 4, (120, 120)).astype(np.float32)
        noise[:, 120:] = copied_noise * noise[:, :120][:, ::-1] + np.sqrt(1 - copied_noise ** 2) * own
    return np.clip(cv2.GaussianBlur(base, (0, 0), 1.2) + noise, 0, 255).astype(np.uint8)


def test_the_calm_noise_decides_a_pure_reflection():
    pair = lambda: clone.Clone([25, 40, 70, 40], [145, 40, 70, 40], (120, 0), 12, 0.97, "mirror-h")  # noqa: E731
    assert clone._judge_mirror(_bands(0), pair()) is None                  # same shapes, own noise: a layout
    kept = clone._judge_mirror(_bands(1), pair())
    assert kept is not None and kept.confirmed                             # the noise mirrors too: a flipped copy
    weak = clone._judge_mirror(_bands(0.5), pair())                        # agreement about 0.6: kept, not confirmed
    assert weak is not None and not weak.confirmed
    moved = clone.Clone([25, 10, 70, 40], [145, 60, 70, 40], (120, 50), 12, 0.97, "mirror-h")
    assert clone._judge_mirror(_bands(0), moved) is moved and moved.confirmed   # placed elsewhere: not judged here


@pytest.mark.parametrize("seed", range(12))
def test_a_lane_flipped_in_place_is_still_found(seed):
    """A flipped lane pasted on the same rows is a pure reflection; the two crops must be compared on the mirror axis
    (rounding each box on its own left them a pixel apart and lost about half of these)."""
    rng = np.random.default_rng(seed)
    img = synth.mirror_band(synth.blot(rng, lanes=6), 42, 1, 4, "h")
    found = _covers(clone.find_mirrored(img), [42, 0, 42, 64], [168, 0, 42, 64])
    assert found and found[0].mode == "mirror-h"


def _photo_flipped_in_place(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = synth.photo(rng)
    img[20:100, 230:310] = img[20:100, 30:110][:, ::-1]       # a patch flipped left-right, on the same rows
    return img


def test_an_unconfirmed_reflection_is_reported_at_a_lower_severity():
    img = _photo_flipped_in_place(1)
    cl = _covers(clone.find_mirrored(img), [30, 20, 80, 80], [230, 20, 80, 80])
    assert cl and not cl[0].confirmed                          # a busy photo leaves no calm area to judge the noise
    p = Panel("F1.a", "F1", Box(0, 0, img.shape[1], img.shape[0]), "photo", img)
    f = imgchecks.mirrored_clones([p], None, [])
    assert len(f) == 1 and f[0].severity == "medium" and f[0].data["noise_confirmed"] is False
    assert "symmetric" in f[0].detail
    lane = synth.mirror_band(synth.blot(np.random.default_rng(4), lanes=6), 42, 1, 4, "h")
    blot = Panel("F1.b", "F1", Box(0, 0, lane.shape[1], lane.shape[0]), "blot", lane)
    q = imgchecks.mirrored_clones([blot], None, [])
    assert q and q[0].severity in ("critical", "high") and q[0].data["noise_confirmed"] is True


# ------------------------------------------------------------------ the panel comparison

def _panels(n: int, seed: int = 5) -> list[Panel]:
    rng = np.random.default_rng(seed)
    kinds = ["fluorescence", "histology", "phase", "photo", "blot"]
    out = []
    for i in range(n):
        img = synth.GENERATORS[kinds[i % 5]](rng)
        out.append(Panel(f"F{i // 6 + 1}.{'abcdef'[i % 6]}", f"F{i // 6 + 1}", Box(0, 0, img.shape[1], img.shape[0]),
                         "blot" if kinds[i % 5] == "blot" else "micrograph", img))
    return out


def test_a_plain_crop_is_never_reported_as_a_mirrored_copy():
    """A free affine fit may reflect; on the mirrored pass that only undoes the flip and turned a crop into a
    'mirrored' copy."""
    ps = _panels(7)
    crop = synth.crop(ps[6].image, 0.1, 0.1, 0.8, 0.85)
    fa = imgdup.features(ps[6])
    fb = imgdup.features(Panel("F9.d", "F9", Box(0, 0, crop.shape[1], crop.shape[0]), "micrograph", crop))
    assert imgdup.verify(fa, fb, True) is None
    m = imgdup.verify(fa, fb, False)
    assert m is not None and not m.flip


def test_candidate_pairs_do_not_depend_on_earlier_random_draws():
    feats = [f for f in (imgdup.features(p) for p in _panels(10)) if f is not None]
    seen = []
    for s in (1, 2, 3):
        cv2.setRNGSeed(s * 977)            # whatever ran before the scan
        seen.append(imgdup.candidates(feats))
    assert all(c == seen[0] for c in seen)
