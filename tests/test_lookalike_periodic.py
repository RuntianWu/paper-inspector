"""A regular layout is not a copy, and a copy inside one still is (lookalike's periodic-layout rule).

Ruler ticks, a table grid, a fine scale and the same label in every tile of a row (also printed a little unevenly)
agree with themselves at every whole period, so their repeats are marked as the layout; with the rule switched off
they are reported as copies.  A box longer than the period is recounted with a one-period slice.  Copies that sit on
such a layout are still reported: a lane copied one or two lanes over among random bands, a chain of three equal-step
lane copies, a field reused one or two tiles over in a row of different fields that share separators and a label, a
three-lane group pasted three lanes over under a row of '+' labels, and a band cloned with a lasso in a saturated
strip.  The last three are kept by the twin-versus-teeth test (the twin agrees on the cells, the other tiles or lanes
only on the layout).  A pair whose twin barely agrees is never judged against the layout."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from paperinspector import clone, lookalike, synth

LANE = 42


@pytest.fixture(autouse=True)
def _fresh_cache():
    clone._MIRROR_CACHE.clear()
    yield
    clone._MIRROR_CACHE.clear()


def _covers(cs, src, dst, tol=0.3):
    return [c for c in cs if (clone._contained(c.src, src) > tol and clone._contained(c.dst, dst) > tol)
            or (clone._contained(c.src, dst) > tol and clone._contained(c.dst, src) > tol)]


def _copies(img):
    """The repeats clone.find reports as copies: not marked as printed matter, a layout or a channel and its merge
    (those are still reported, at medium severity with the reason)."""
    return [c for c in clone.find(img) if not c.lookalike]


def _found(img, plants):
    cs = _copies(img)
    return [c for c in cs if any(_covers([c], *p) for p in plants)]


def _whole_periods(shift, period, across=3.0):
    k = max(abs(shift[0]), abs(shift[1])) / period
    return round(k) >= 1 and abs(k - round(k)) < 0.1 and min(abs(shift[0]), abs(shift[1])) <= across


# ------------------------------------------------------------------ honest regular layouts

def _ruler(rng):
    """Identical ticks at a fixed pitch, a longer one every fifth, printed on a shaded strip (an axis or a scale)."""
    pitch, n, bg = int(rng.integers(11, 17)), int(rng.integers(24, 34)), int(rng.integers(150, 200))
    w = pitch * n + 20
    g = np.full((60, w), bg, np.float32) + 20 * np.linspace(0, 1, w)[None, :]
    img = cv2.cvtColor(np.clip(g, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    for i in range(n):
        cv2.line(img, (10 + i * pitch, 5), (10 + i * pitch, 27 if i % 5 == 0 else 17), (20, 20, 20), 2, cv2.LINE_AA)
    return synth.jpeg(img, int(rng.integers(75, 92))), (pitch, 0)


def _grid(rng):
    """A table-like grid: ruled cells, each holding the same drawn dot."""
    cell, nx, ny = int(rng.integers(30, 44)), int(rng.integers(6, 10)), int(rng.integers(3, 5))
    h, w = cell * ny + 1, cell * nx + 1
    img = np.full((h, w, 3), int(rng.integers(185, 215)), np.uint8)
    for i in range(nx + 1):
        cv2.line(img, (i * cell, 0), (i * cell, h), (60, 60, 60), 1)
    for j in range(ny + 1):
        cv2.line(img, (0, j * cell), (w, j * cell), (60, 60, 60), 1)
    for i in range(nx):
        for j in range(ny):
            cv2.circle(img, (i * cell + cell // 2, j * cell + cell // 2), int(cell * 0.25), (90, 90, 90), -1,
                       cv2.LINE_AA)
    return synth.jpeg(img, int(rng.integers(75, 92))), (cell, cell)


def _tile_row(rng, kind="fluorescence", n=6, k=None, T=180, gap=6, jitter=0):
    """A row of n different fields with white separators and the same white label in every tile (every other one
    `jitter` px lower); with k, one tile reused k tiles over.  Returns the image, the tile pitch and the planted pair
    (or None)."""
    make = synth.fluorescence if kind == "fluorescence" else synth.phase_contrast
    tiles = [make(rng, T, T) for _ in range(n)]
    plant = None
    if k:
        i0 = int(rng.integers(0, n - k))
        tiles[i0 + k] = tiles[i0].copy()
        plant = ([i0 * (T + gap), 0, T, T], [(i0 + k) * (T + gap), 0, T, T])
    img = np.full((T, n * T + (n - 1) * gap, 3), 255, np.uint8)
    for i, t in enumerate(tiles):
        t = t.copy()
        cv2.putText(t, "DAPI", (8, 24 + (jitter if i % 2 else 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
                    cv2.LINE_AA)
        img[:, i * (T + gap):i * (T + gap) + T] = t
    return img, T + gap, plant


def _layout(kind, seed):
    rng = np.random.default_rng(seed)
    if kind in ("labelled tiles", "unevenly labelled tiles"):
        img, pitch, _ = _tile_row(rng, jitter=2 if kind.startswith("unevenly") else 0)
        return img, (pitch, 0)
    return (_ruler if kind == "ruler" else _grid)(rng)


# the labels of the uneven row sit 2 px off the shift line in every other tile: found within +-PERP across the line
HONEST = [("ruler", 0), ("ruler", 1), ("ruler", 2), ("grid", 0), ("grid", 1), ("grid", 2),
          ("labelled tiles", 0), ("unevenly labelled tiles", 0), ("unevenly labelled tiles", 1)]


@pytest.mark.parametrize("kind,seed", HONEST)
def test_a_regular_layout_is_not_a_copy(kind, seed, monkeypatch):
    img, period = _layout(kind, seed)
    assert _copies(img) == []
    assert all(c.lookalike for c in clone.find(img))         # found, but marked (as the layout or as print)
    monkeypatch.setattr(lookalike, "N_REP", 10 ** 6)            # without the rule its repeats are reported...
    clone._MIRROR_CACHE.clear()
    cs = _copies(img)
    assert cs
    for c in cs:                                                # ...each a shift by one or more whole periods
        p = period[0] if abs(c.shift[0]) >= abs(c.shift[1]) else period[1]
        assert _whole_periods(c.shift, p), (c.shift, period)


def _ticks(seed, pitch=24, n=8, h=40):
    """Equal ticks on a smoothly shaded strip (no staircase or JPEG grid that some shifts would share)."""
    rng = np.random.default_rng(seed)
    w = pitch * n
    g = np.full((h, w), int(rng.integers(150, 200)), np.float32) + 6 * synth._smooth_noise(rng, h, w, 60)
    img = cv2.cvtColor(np.clip(g, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    for i in range(n):
        cv2.line(img, (pitch // 2 + i * pitch, 5), (pitch // 2 + i * pitch, 25), (20, 20, 20), 2, cv2.LINE_AA)
    return img


@pytest.mark.parametrize("seed", range(2))
@pytest.mark.parametrize("pitch", [16, 21, 27])
def test_a_box_longer_than_the_period_is_recounted_with_one_period(seed, pitch, monkeypatch):
    """Six ticks shifted by two in a strip of eight: the whole box can only move two periods, its slice seven."""
    img = _ticks(seed, pitch)
    c = clone.Clone([0, 0, 6 * pitch, 40], [2 * pitch, 0, 6 * pitch, 40], (2 * pitch, 0), 20, 0.99)
    assert lookalike.clone_reason(img, c) == "periodic"
    whole_box = lookalike._best_run
    monkeypatch.setattr(lookalike, "_best_run",                 # without the recount: three repeats, kept
                        lambda us, r, L, r0, only_k=None: None if only_k else whole_box(us, r, L, r0))
    assert lookalike.clone_reason(img, c) is None


def _fine_scale(seed, pitch, h=200, w=420):
    """A fine scale (thin ticks a few px apart) along the foot of a plot area, shown at its own size."""
    rng = np.random.default_rng(seed)
    g = np.full((h, w), int(rng.integers(150, 200)), np.float32) + 6 * synth._smooth_noise(rng, h, w, 60)
    img = cv2.cvtColor(np.clip(g, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    for i in range((w - 20) // pitch):
        cv2.line(img, (10 + i * pitch, 150), (10 + i * pitch, 170), (20, 20, 20), 1, cv2.LINE_AA)
    return img


@pytest.mark.parametrize("seed", range(2))
@pytest.mark.parametrize("pitch,k", [(6, 2), (6, 3), (8, 2), (8, 3)])
def test_a_short_shift_along_a_fine_scale_is_a_layout(seed, pitch, k, monkeypatch):
    """A shift of 12-24 px, a few ticks of 6-8 px: periods down to P_MIN are counted."""
    img = _fine_scale(seed, pitch)
    x0 = 10 + 10 * pitch - pitch // 2
    c = clone.Clone([x0, 140, 4 * pitch, 40], [x0 + k * pitch, 140, 4 * pitch, 40], (k * pitch, 0), 12, 0.95)
    assert lookalike.clone_reason(img, c) == "periodic"
    monkeypatch.setattr(lookalike, "N_REP", 10 ** 6)
    assert lookalike.clone_reason(img, c) is None


# ------------------------------------------------------------------ real copies on a regular layout

def _blot(rng, lanes, ys=(20, 44), strengths=None):
    return synth.blot(rng, lanes=lanes, ys=list(ys), strengths=strengths)


def _post(img, plants, scale=1.0, q=None):
    if scale != 1.0:
        img = synth.rescale(img, scale)
        plants = [tuple([v * scale for v in b] for b in p) for p in plants]
    return (synth.jpeg(img, q) if q else img), plants


def _lane_copy(seed, lanes, k, scale):
    """One lane pasted k lanes over in a blot whose bands have random strengths."""
    rng = np.random.default_rng(seed)
    b = _blot(rng, lanes)
    s0 = int(rng.integers(1, lanes - k - 1))
    img = b.copy()
    img[:, (s0 + k) * LANE:(s0 + k + 1) * LANE] = b[:, s0 * LANE:(s0 + 1) * LANE]
    h = b.shape[0]
    return _post(img, [([s0 * LANE, 0, LANE, h], [(s0 + k) * LANE, 0, LANE, h])], scale)


@pytest.mark.parametrize("seed", range(2))
@pytest.mark.parametrize("lanes,k,scale", [(6, 1, 1.0), (6, 2, 2.0), (9, 1, 2.0), (9, 2, 1.0)])
def test_a_lane_copied_one_or_two_lanes_over_is_still_found(seed, lanes, k, scale):
    img, plants = _lane_copy(seed, lanes, k, scale)
    assert _found(img, plants)


def _chain(seed, equal, scale, q, lanes=9, k=2):
    """One lane pasted twice, k and 2k lanes over: three equal-step copies on one line."""
    rng = np.random.default_rng(seed)
    b = _blot(rng, lanes, strengths=[0.8] * lanes if equal else None)
    s0 = int(rng.integers(0, lanes - 2 * k))
    img = b.copy()
    for c in (1, 2):
        img[:, (s0 + c * k) * LANE:(s0 + c * k + 1) * LANE] = b[:, s0 * LANE:(s0 + 1) * LANE]
    h = b.shape[0]
    box = [[(s0 + c * k) * LANE, 0, LANE, h] for c in range(3)]
    return _post(img, [(box[0], box[1]), (box[1], box[2]), (box[0], box[2])], scale, q)


CHAINS = [(0, True, 1.0, None), (1, True, 2.0, 70), (0, False, 2.0, 70)]


@pytest.mark.parametrize("seed,equal,scale,q", CHAINS)
def test_a_chain_of_three_equal_step_copies_is_still_found(seed, equal, scale, q, monkeypatch):
    img, plants = _chain(seed, equal, scale, q)
    assert _found(img, plants)
    monkeypatch.setattr(lookalike, "N_REP", 3)                  # three repeats would count as a layout
    assert not _found(img, plants)


TILES = [("fluorescence", 6, 1, 0), ("fluorescence", 5, 2, 0), ("phase", 6, 2, 1), ("phase", 5, 2, 0)]


@pytest.mark.parametrize("kind,n,k,seed", TILES)
def test_a_field_reused_in_a_labelled_row_of_tiles_is_still_found(kind, n, k, seed, monkeypatch):
    img, _, plant = _tile_row(np.random.default_rng(seed), kind, n, k)
    assert _found(img, [plant])
    monkeypatch.setattr(lookalike, "REL_MAX", 2.0)              # without the twin test the layout explains it
    assert not _found(img, [plant])


def _under_label_row(img, signs):
    """A white strip of typeset lane labels (black, in the raster) printed above the blot: 22 px."""
    strip = np.full((22, img.shape[1], 3), 255, np.uint8)
    for lane, s in enumerate(signs):
        cv2.putText(strip, s, (lane * LANE + LANE // 2 - 6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2,
                    cv2.LINE_AA)
    return np.vstack([strip, img])


STRENGTHS = {"rand": None, "equal": [0.8] * 6, "saturated": [1.4] * 6}


def _group_under_plus_row(seed, bands, scale, q, rows):
    """A three-lane group pasted three lanes over in a six-lane blot, a row of '+' labels printed above."""
    rng = np.random.default_rng(seed)
    b = _blot(rng, 6, ys=(20, 44) if rows == 2 else (32,), strengths=STRENGTHS[bands])
    img = b.copy()
    img[:, 3 * LANE:6 * LANE] = b[:, :3 * LANE]
    h = b.shape[0]
    return _post(_under_label_row(img, "+" * 6), [([0, 22, 3 * LANE, h], [3 * LANE, 22, 3 * LANE, h])], scale, q)


# the saturated JPEG case is kept by a share of about 0.5 of its agreeing pixels (REL_MAX 0.3)
GROUPS = [(0, "rand", 1.0, None, 1), (0, "equal", 2.0, None, 2), (1, "rand", 2.0, 70, 2),
          (4242, "saturated", 1.0, 70, 2)]


@pytest.mark.parametrize("seed,bands,scale,q,rows", GROUPS)
def test_a_lane_group_pasted_under_a_label_row_is_still_found(seed, bands, scale, q, rows, monkeypatch):
    img, plants = _group_under_plus_row(seed, bands, scale, q, rows)
    assert _found(img, plants)
    monkeypatch.setattr(lookalike, "REL_MAX", 2.0)
    assert not _found(img, plants)


def _lasso_band(seed, lanes=6, k=1):
    """Both bands of one lane cut with a feathered ellipse and pasted over the next lane's, in a saturated loading
    control under alternating '+'/'-' labels, saved as JPEG: the box is looser than the paste."""
    rng = np.random.default_rng(seed)
    ys = (20, 44)
    b = _blot(rng, lanes, ys=ys, strengths=[1.4] * lanes)
    h = b.shape[0]
    s0 = int(rng.integers(1, lanes - k - 1))
    m = np.zeros((h, LANE), np.float32)
    for y in ys:
        cv2.ellipse(m, (LANE // 2, y), (int(LANE * 0.45), 9), 0, 0, 360, 1.0, -1)
    m = cv2.GaussianBlur(m, (0, 0), 1.5)[..., None]
    src = b[:, s0 * LANE:(s0 + 1) * LANE].astype(np.float32)
    dst = b[:, (s0 + k) * LANE:(s0 + k + 1) * LANE].astype(np.float32)
    img = b.copy()
    img[:, (s0 + k) * LANE:(s0 + k + 1) * LANE] = np.clip(dst * (1 - m) + src * m, 0, 255).astype(np.uint8)
    plant = ([s0 * LANE + 2, 32, LANE - 4, 44], [(s0 + k) * LANE + 2, 32, LANE - 4, 44])
    return _post(_under_label_row(img, "+-" * (lanes // 2)), [plant], 1.0, 70)


def test_a_band_cloned_with_a_lasso_in_a_saturated_strip_is_still_found(monkeypatch):
    """The attack case with the thinnest margin (twin-only share about 0.32): the loose box lowers the twin's
    agreement, so look-alike saturated neighbours make teeth."""
    img, plants = _lasso_band(4243)
    assert _found(img, plants)
    monkeypatch.setattr(lookalike, "REL_MAX", 2.0)
    assert not _found(img, plants)


@pytest.mark.parametrize("seed", range(2))
@pytest.mark.parametrize("k", [1, 2])
def test_a_pair_that_barely_agrees_along_its_shift_is_not_judged_against_the_layout(seed, k, monkeypatch):
    """A lane turned half a turn and pasted k lanes over among lanes of equal bands, filed as a plain shift: its twin
    agrees too little (under R0P_MIN) for the neighbours' agreement to mean anything."""
    b = _blot(np.random.default_rng(seed), 9, strengths=[0.8] * 9)
    img = b.copy()
    img[:, (2 + k) * LANE:(3 + k) * LANE] = b[::-1, 2 * LANE:3 * LANE][:, ::-1]
    h = b.shape[0]
    c = clone.Clone([2 * LANE, 0, LANE, h], [(2 + k) * LANE, 0, LANE, h], (k * LANE, 0), 12, 0.9)
    assert lookalike.clone_reason(img, c) is None
    monkeypatch.setattr(lookalike, "R0P_MIN", -1.0)                # without the floor the layout explains it
    assert lookalike.clone_reason(img, c) == "periodic"
