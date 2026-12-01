"""A fluorescence channel shown beside the merge that contains it is not a copy: inside one picture or as two panels the
repeat is marked as a channel and its merge (still reported, at medium severity with the reason).  Real copies that
look like one are still reported: a grey nuclear stain or a multi-colour merge with a coloured mark drawn on one
copy, an H&E copy with a red mark, a tile reused in a channel grid, a greyscale copy of a colour panel, and a merge
reused mirrored, rotated or stretched.  Each rule has a case it decides, and that case changes when the rule is
switched off."""
from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from paperinspector import clone, imgdup, lookalike, synth
from paperinspector.imgutil import decompose
from paperinspector.models import Box, Panel


@pytest.fixture(autouse=True)
def _fresh_cache():
    clone._MIRROR_CACHE.clear()
    yield
    clone._MIRROR_CACHE.clear()


# ------------------------------------------------------------------ pictures

def _nuclei(rng, h=320, w=320, n=(60, 150)) -> np.ndarray:
    """One nuclear-stain channel (uint8): bright nuclei on a dark, noisy background."""
    m = np.zeros((h, w), np.float32)
    for _ in range(int(rng.integers(*n))):
        cv2.ellipse(m, (int(rng.uniform(0, w)), int(rng.uniform(0, h))),
                    (int(rng.uniform(5, 12)), int(rng.uniform(5, 12))), float(rng.uniform(0, 180)), 0, 360,
                    float(rng.uniform(120, 235)), -1, cv2.LINE_AA)
    m = cv2.GaussianBlur(m, (0, 0), 1.2)
    img = rng.poisson(np.clip(m + 15.0, 0, None)).astype(np.float32) + rng.normal(0, 2.5, (h, w))
    return np.clip(img, 0, 255).astype(np.uint8)


def _marker(rng, h, w) -> np.ndarray:
    """One cytoplasm-marker channel (uint8): large soft cells, in some places only."""
    cells = cv2.GaussianBlur(synth._blobs(rng, h, w, int(rng.integers(8, 16)), 14, 28), (0, 0), 4) * \
        (0.6 + 0.4 * synth._smooth_noise(rng, h, w, 10))
    img = 5 + 160 * np.clip(cells, 0, 1.2)
    img = rng.poisson(np.clip(img, 0, None)).astype(np.float32) + rng.normal(0, 2.0, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def _three_stains(rng, h=320, w=320) -> np.ndarray:
    """Blue nuclei, green puncta and red cytoplasm on black, each stain in different cells."""
    nuc = cv2.GaussianBlur(synth._blobs(rng, h, w, int(rng.integers(30, 60)), 5, 11), (0, 0), 1.5)
    red = cv2.GaussianBlur(synth._blobs(rng, h, w, int(rng.integers(8, 16)), 14, 28), (0, 0), 4) * \
        (0.6 + 0.4 * synth._smooth_noise(rng, h, w, 10))
    grn = cv2.GaussianBlur(synth._blobs(rng, h, w, int(rng.integers(60, 120)), 2, 4), (0, 0), 1.0)
    img = np.zeros((h, w, 3), np.float32)
    img[:, :, 0] = 6 + 190 * nuc
    img[:, :, 1] = 5 + 170 * np.clip(grn, 0, 1)
    img[:, :, 2] = 5 + 160 * np.clip(red, 0, 1.2)
    img = rng.poisson(np.clip(img, 0, None)).astype(np.float32) + rng.normal(0, 2.0, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def _bgr(b=None, g=None, r=None) -> np.ndarray:
    """Channels into one BGR picture; a channel left out is exactly black."""
    z = np.zeros_like(next(x for x in (b, g, r) if x is not None))
    return np.dstack([z if x is None else x for x in (b, g, r)])


def _grey(c: np.ndarray) -> np.ndarray:
    """One channel shown in grey."""
    return cv2.cvtColor(c, cv2.COLOR_GRAY2BGR)


def _dapi(rng) -> np.ndarray:
    """A nuclear stain shown grey on black, as most papers show DAPI."""
    return _grey(_nuclei(rng))


def _greyscale(img: np.ndarray) -> np.ndarray:
    """A greyscale copy of a colour panel."""
    return _grey(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))


def _with_inset(merge: np.ndarray, frac=0.4, zoom=2.0) -> np.ndarray:
    """A magnified view of part of the merge in its top-right corner, framed in white, as many figures show."""
    h, w = merge.shape[:2]
    s = int(frac * min(h, w))
    c = int(s / zoom)
    out = merge.copy()
    out[:s, w - s:] = cv2.resize(merge[h // 2:h // 2 + c, w // 4:w // 4 + c], (s, s), interpolation=cv2.INTER_CUBIC)
    cv2.rectangle(out, (w - s, 0), (w - 1, s - 1), (255, 255, 255), 2)
    return out


def _channel_then_merge(seed, s=160, inset=False):
    """[green channel | gap | merge of that channel with a red marker] in one picture, and the two tiles' boxes."""
    rng = np.random.default_rng(seed)
    g, r = _nuclei(rng, s, s, n=(20, 40) if s < 200 else (30, 60)), _marker(rng, s, s)
    merge = _bgr(g=g, r=r)
    if inset:
        merge = _with_inset(merge)
    img = np.concatenate([_bgr(g=g), np.zeros((s, 6, 3), np.uint8), merge], axis=1)
    return img, ([0, 0, s, s], [s + 6, 0, s, s])


COLOURS = {"white": (255, 255, 255), "yellow": (0, 255, 255), "red": (0, 0, 255), "green": (0, 255, 0),
           "magenta": (255, 0, 255)}


def _mark(img, box, kind, colour, rng) -> np.ndarray:
    """An annotation drawn inside box (x, y, w, h), in its central part: an arrow, three filled arrowheads, a text
    label, an inset outline, a scale bar or a traced cell outline."""
    out = img.copy()
    x, y, w, h = (int(v) for v in box)
    col = COLOURS[colour]
    cx, cy = x + int(w * rng.uniform(0.35, 0.65)), y + int(h * rng.uniform(0.35, 0.65))
    L = max(10, int(0.25 * min(w, h)))
    if kind == "arrow":
        cv2.arrowedLine(out, (cx - L, cy - L), (cx, cy), col, 2, cv2.LINE_AA, tipLength=0.4)
    elif kind == "heads":
        for _ in range(3):
            px, py = x + int(w * rng.uniform(0.25, 0.75)), y + int(h * rng.uniform(0.25, 0.75))
            s = max(5, int(0.07 * min(w, h)))
            cv2.fillPoly(out, [np.array([[px, py], [px - 2 * s, py - s], [px - s, py - 2 * s]], np.int32)], col,
                         cv2.LINE_AA)
    elif kind == "text":
        fs = max(0.4, min(w, h) / 160)
        cv2.putText(out, "si-NC", (x + int(0.25 * w), y + int(0.55 * h)), cv2.FONT_HERSHEY_SIMPLEX, fs, col,
                    max(1, int(2 * fs)), cv2.LINE_AA)
    elif kind == "roi":
        x0, y0 = x + int(0.3 * w), y + int(0.3 * h)
        cv2.rectangle(out, (x0, y0), (x0 + int(0.35 * w), y0 + int(0.35 * h)), col, 2)
    elif kind == "bar":
        x0, y0 = x + int(0.4 * w), y + int(0.6 * h)
        cv2.rectangle(out, (x0, y0), (x0 + int(0.3 * w), y0 + 4), col, -1)
    elif kind == "outline":
        cv2.circle(out, (cx, cy), int(0.18 * min(w, h)), col, 1, cv2.LINE_AA)
    return out


def _marked_copy(base_fn, seed, kind, colour, scale=1.0, q=None):
    """A square patch copied elsewhere in the picture, a coloured mark drawn on the copy, then the figure exported
    (re-scaled, JPEG).  Returns the picture and the two boxes."""
    rng = np.random.default_rng(9000 + seed)
    img = base_fn(rng)
    h, w = img.shape[:2]
    ps = int(min(h, w) * 0.3)
    for _ in range(200):
        sx, sy = int(rng.uniform(0, w - ps)), int(rng.uniform(0, h - ps))
        dx, dy = int(rng.uniform(0, w - ps)), int(rng.uniform(0, h - ps))
        if (abs(dx - sx) > ps * 1.1 or abs(dy - sy) > ps * 1.1) and abs(dx - sx) > 3 and abs(dy - sy) > 3:
            break
    img = img.copy()
    img[dy:dy + ps, dx:dx + ps] = img[sy:sy + ps, sx:sx + ps]
    plant = ([sx, sy, ps, ps], [dx, dy, ps, ps])
    img = _mark(img, plant[1], kind, colour, np.random.default_rng(seed + 77))
    if scale != 1:
        img = synth.rescale(img, scale)
        plant = tuple([v * scale for v in b] for b in plant)
    if q:
        img = synth.jpeg(img, q)
    return img, plant


def _channel_grid(seed, var, colour_tiles, gutter, scale=1.0, q=None):
    """Three rows of [DAPI | marker | merge] with column labels and a white condition label in each DAPI tile.
    var "whole": row 2's merge tile is row 0's; "dapi": row 1 reuses row 0's DAPI tile (its merge built from it).
    Returns the exported picture and the planted pair of boxes."""
    rng = np.random.default_rng(31000 + seed)
    s, gap, rows, top = 150, 6, 3, 26
    nucs = [_nuclei(rng, s, s, n=(15, 35)) for _ in range(rows)]
    mks = [_three_stains(rng, s, s)[:, :, 2] for _ in range(rows)]
    if var == "dapi":
        nucs[1] = nucs[0].copy()

    def tiles(n, m):
        z = np.zeros_like(n)
        return [np.dstack([n, z, z]) if colour_tiles else np.dstack([n, n, n]),
                np.dstack([z, m, z]) if colour_tiles else np.dstack([m, m, m]), np.dstack([n, m, z])]
    T = [tiles(nucs[r], mks[r]) for r in range(rows)]
    if var == "whole":
        T[2][2] = T[0][2].copy()
    bg = 255 if gutter == "white" else 0
    W = 3 * s + 2 * gap
    img = np.full((top + rows * s + (rows - 1) * gap, W, 3), bg, np.uint8)
    for r in range(rows):
        for c in range(3):
            img[top + r * (s + gap):top + r * (s + gap) + s, c * (s + gap):c * (s + gap) + s] = T[r][c]
    ink = (0, 0, 0) if gutter == "white" else (255, 255, 255)
    for c, name in enumerate(("DAPI", "Marker", "Merge")):
        cv2.putText(img, name, (c * (s + gap) + 40, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, ink, 2, cv2.LINE_AA)
    for r in range(rows):
        cv2.putText(img, f"si-{r}", (6, top + r * (s + gap) + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                    cv2.LINE_AA)
    xm = 2 * (s + gap)
    plant = {"whole": ([xm, top, s, s], [xm, top + 2 * (s + gap), s, s]),
             "dapi": ([0, top, s, s], [0, top + s + gap, s, s])}[var]
    if scale != 1:
        img = synth.rescale(img, scale)
        plant = tuple([v * scale for v in b] for b in plant)
    if q:
        img = synth.jpeg(img, q)
    return img, plant


# ------------------------------------------------------------------ helpers

def _copies(img):
    """The repeats clone.find reports as copies: not marked as printed matter, a layout or a channel and its merge
    (those are still reported, at medium severity with the reason)."""
    return [c for c in clone.find(img) if not c.lookalike]


def _covers(img, plant, tol=0.3):
    """The reported copies that cover the planted pair (either way round)."""
    clone._MIRROR_CACHE.clear()
    src, dst = plant
    return [c for c in _copies(img) if (clone._contained(c.src, src) > tol and clone._contained(c.dst, dst) > tol)
            or (clone._contained(c.src, dst) > tol and clone._contained(c.dst, src) > tol)]


def _at_shift(img, plant, tol=4):
    """The reported copies at the planted shift (a grid holds other repeats at other shifts)."""
    clone._MIRROR_CACHE.clear()
    sh = (plant[1][0] - plant[0][0], plant[1][1] - plant[0][1])
    return [c for c in _copies(img) if min(np.hypot(c.shift[0] - sh[0], c.shift[1] - sh[1]),
                                              np.hypot(c.shift[0] + sh[0], c.shift[1] + sh[1])) <= tol]


def _pair(a, b, M=None, flip=False):
    """A matched pair of panels as the duplicate check hands it on (M maps a, mirrored when flip, onto b)."""
    M = np.float64([[1, 0, 0], [0, 1, 0]]) if M is None else np.float64(M)
    side = lambda img, pid: SimpleNamespace(panel=SimpleNamespace(image=img, text_mask=None, id=pid))  # noqa: E731
    return SimpleNamespace(a=side(a, "F1.a"), b=side(b, "F1.b"), M=M, flip=flip, geo=decompose(M))


def _no_tail_test(monkeypatch):
    """Switch off only the whole-region bright-tail NEG test."""
    measure = lookalike._measure

    def no_tail(x, y):
        r = measure(x, y)
        if r is not None:
            r["neg_tail"] = 0.0
        return r
    monkeypatch.setattr(lookalike, "_measure", no_tail)


def _one_block_enough(monkeypatch):
    """Switch off the clone check's "at least two one-way blocks"."""
    decide = lookalike._channel_decide
    monkeypatch.setattr(lookalike, "_channel_decide", lambda meas, min_one_way: decide(meas, 1))


# ------------------------------------------------------------------ the honest repeat: a channel beside its merge

@pytest.mark.parametrize("seed", range(3))
def test_a_channel_beside_its_merge_in_one_picture_is_not_a_clone(seed, monkeypatch):
    img, plant = _channel_then_merge(seed)
    assert not _covers(img, plant)
    monkeypatch.setattr(lookalike, "VOTE_MIN", 2.0)             # the whole-region one-way test decides it alone
    assert not _covers(img, plant)
    monkeypatch.setattr(lookalike, "U_SUB_MAX", -1.0)           # nothing is one-way: the repeat is reported
    assert _covers(img, plant)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_merge_carrying_an_inset_is_left_out_by_the_block_vote(seed, monkeypatch):
    """The inset corner matches nothing in the channel tile: the whole region is not one-way, the other blocks are."""
    img, plant = _channel_then_merge(seed, s=200, inset=True)
    assert not _covers(img, plant)
    monkeypatch.setattr(lookalike, "VOTE_MIN", 2.0)
    assert _covers(img, plant)


@pytest.mark.parametrize("seed", range(3))
def test_a_channel_and_its_merge_as_two_panels_are_a_channel_merge_note(seed, monkeypatch):
    rng = np.random.default_rng(seed)
    g, r = _nuclei(rng, 240, 240, n=(40, 80)), _marker(rng, 240, 240)
    channel, merge = _bgr(g=g), _bgr(g=g, r=r)
    assert lookalike.channel_merge(_pair(channel, merge))
    assert lookalike.channel_merge(_pair(merge, channel))
    assert lookalike.dup_reason(_pair(channel, merge)) is None          # marked by channel_merge, not as print
    monkeypatch.setattr(lookalike, "VOTE_MIN", 2.0)
    assert lookalike.channel_merge(_pair(channel, merge))
    monkeypatch.setattr(lookalike, "U_SUB_MAX", -1.0)
    assert not lookalike.channel_merge(_pair(channel, merge))


@pytest.mark.parametrize("seed", range(3))
def test_a_merge_with_an_inset_beside_its_channel_is_a_note_by_the_block_vote(seed, monkeypatch):
    rng = np.random.default_rng(seed)
    g, r = _nuclei(rng, 240, 240, n=(40, 80)), _marker(rng, 240, 240)
    m = _pair(_bgr(g=g), _with_inset(_bgr(g=g, r=r)))
    assert lookalike.channel_merge(m)
    monkeypatch.setattr(lookalike, "VOTE_MIN", 2.0)
    assert not lookalike.channel_merge(m)


def test_the_panel_comparison_hands_on_a_channel_and_its_merge_as_a_note_and_a_mirrored_merge_as_a_copy():
    rng = np.random.default_rng(0)
    g, r = _nuclei(rng, 240, 240, n=(40, 80)), _marker(rng, 240, 240)
    channel, merge = _bgr(g=g), _bgr(g=g, r=r)
    fa = imgdup.features(Panel("F1.a", "F1", Box(0, 0, 240, 240), "micrograph", channel, None))
    for b, flipped in ((merge, False), (np.ascontiguousarray(merge[:, ::-1]), True)):
        fb = imgdup.features(Panel("F1.b", "F1", Box(250, 0, 240, 240), "micrograph", b, None))
        ms = imgdup.find([fa, fb])
        assert len(ms) == 1 and ms[0].flip == flipped
        assert lookalike.dup_reason(ms[0]) is None
        assert lookalike.channel_merge(ms[0]) == (not flipped)


# ------------------------------------------------------------------ real copies that look like a channel and its merge

@pytest.mark.parametrize("kind,colour,q", [("arrow", "yellow", None), ("arrow", "red", 70), ("text", "magenta", None),
                                           ("text", "green", 70), ("heads", "yellow", None), ("bar", "magenta", 70)])
def test_a_grey_nuclear_stain_copy_with_a_coloured_mark_is_still_a_clone(kind, colour, q, monkeypatch):
    """On dark grey a drawn coloured mark and an added channel are the same thing, so the picture is not judged."""
    img, plant = _marked_copy(_dapi, 3, kind, colour, q=q)
    assert _covers(img, plant)
    monkeypatch.setattr(lookalike, "DARK", -1)                  # judged anyway...
    if colour in ("yellow", "magenta"):
        assert _covers(img, plant)          # ...a two-channel colour over grey is a drawn mark, not one pseudo-colour
        monkeypatch.setattr(lookalike, "PRIM_GREY", 0.0)
    assert not _covers(img, plant)          # ...and without that the copy reads as channel + merge


@pytest.mark.parametrize("make,seed,kind,colour", [
    (_three_stains, 2, "heads", "red"), (_three_stains, 2, "text", "yellow"), (_three_stains, 2, "roi", "green"),
    (synth.fluorescence, 1, "arrow", "magenta"), (synth.fluorescence, 1, "bar", "yellow"),
    (synth.fluorescence, 1, "outline", "red")])
def test_a_multicolour_copy_with_a_coloured_mark_is_still_a_clone(make, seed, kind, colour, monkeypatch):
    """The better-predicted side is a merge of several stains, not one channel."""
    img, plant = _marked_copy(make, seed, kind, colour)
    assert _covers(img, plant)
    monkeypatch.setattr(lookalike, "RANK_MAX", 1e9)
    assert not _covers(img, plant)


@pytest.mark.parametrize("kind", ["arrow", "heads"])
def test_one_way_blocks_of_different_stains_together_are_not_one_channel(kind, monkeypatch):
    """A magenta mark on a three-stain copy: with the per-block one-channel test and the two-block minimum switched
    off, the union of the one-way blocks (blue nuclei here, green puncta there) still keeps the copy."""
    img, plant = _marked_copy(_three_stains, 1, kind, "magenta")
    assert _covers(img, plant)
    monkeypatch.setattr(lookalike, "RANK_MAX", 1e9)
    _one_block_enough(monkeypatch)
    assert _covers(img, plant)
    monkeypatch.setattr(lookalike, "UNION_MAX", 1e9)
    assert not _covers(img, plant)


@pytest.mark.parametrize("seed,kind,q", [(0, "bar", None), (0, "bar", 70), (0, "roi", 70), (2, "text", None),
                                         (2, "text", 70), (1, "heads", 70)])
def test_an_h_and_e_copy_with_a_red_mark_is_still_a_clone(seed, kind, q, monkeypatch):
    """A red mark on pink tissue takes blue and green away: oriented by its bright tail the extra colour is negative."""
    img, plant = _marked_copy(synth.histology, seed, kind, "red", q=q)
    assert _covers(img, plant)
    _no_tail_test(monkeypatch)
    monkeypatch.setattr(lookalike, "PRIM_GREY", 0.0)    # tissue that varies mostly in brightness: the mark is not
    assert not _covers(img, plant)                      # one pseudo-colour either


@pytest.mark.parametrize("var,colour_tiles,gutter,scale,q,seed", [
    ("whole", True, "white", 1.0, None, 2), ("whole", True, "white", 1.0, 70, 2), ("dapi", True, "black", 0.7, 85, 5)])
def test_a_tile_reused_in_a_channel_grid_is_still_a_clone(var, colour_tiles, gutter, scale, q, seed, monkeypatch):
    """The box runs across the row into neighbouring tiles; one block at its edge pairs a channel with a merge."""
    img, plant = _channel_grid(seed, var, colour_tiles, gutter, scale, q)
    assert _at_shift(img, plant)
    _one_block_enough(monkeypatch)
    assert not _at_shift(img, plant)


def test_a_merge_tile_reused_in_a_grey_channel_grid_is_still_a_clone(monkeypatch):
    """Kept three ways: the tile is not one colour channel (RANK_MAX), a merge's mixed colour over grey tiles is not one
    pseudo-colour (PRIM_GREY), and the white labels, tinted by JPEG's colour subsampling, are still masked as print."""
    img, plant = _channel_grid(5, "whole", False, "white", 1.0, 70)
    assert _at_shift(img, plant)
    monkeypatch.setattr(lookalike, "RANK_MAX", 1e9)
    monkeypatch.setattr(lookalike, "PRIM_GREY", 0.0)
    assert _at_shift(img, plant)
    monkeypatch.setattr(lookalike, "_overlay_white",
                        lambda z: z.astype(np.float32).min(axis=2) > lookalike.CH_WHITE)   # pure white only
    assert not _at_shift(img, plant)


def _panel_mark(img, kind, colour, seed=0):
    """A mark drawn on a whole panel: a condition label in a corner, a scale bar, or five arrowheads."""
    out = img.copy()
    h, w = img.shape[:2]
    if kind == "label":
        cv2.putText(out, "shCtrl", (int(0.05 * w), int(0.12 * h)), cv2.FONT_HERSHEY_SIMPLEX, w / 300, COLOURS[colour],
                    2, cv2.LINE_AA)
    elif kind == "scalebar":
        cv2.rectangle(out, (int(0.65 * w), int(0.9 * h)), (int(0.9 * w), int(0.9 * h) + 5), COLOURS[colour], -1)
    elif kind == "heads":
        rng = np.random.default_rng(seed + 5)
        for _ in range(5):
            x, y = int(rng.uniform(0.15, 0.8) * w), int(rng.uniform(0.15, 0.8) * h)
            out = _mark(out, (x - 30, y - 30, 60, 60), "heads", colour, rng)
    return out


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("kind,colour", [("scalebar", "yellow"), ("scalebar", "red"), ("label", "yellow"),
                                         ("label", "magenta")])
def test_a_grey_nuclear_panel_reused_with_a_coloured_mark_is_not_a_channel_merge(seed, kind, colour, monkeypatch):
    a = _dapi(np.random.default_rng(7000 + seed))
    m = _pair(a, _panel_mark(a, kind, colour))
    assert not lookalike.channel_merge(m)
    monkeypatch.setattr(lookalike, "DARK", -1)
    if colour in ("yellow", "magenta"):
        assert not lookalike.channel_merge(m)           # a two-channel colour over grey is not one pseudo-colour
        monkeypatch.setattr(lookalike, "PRIM_GREY", 0.0)
    assert lookalike.channel_merge(m)


@pytest.mark.parametrize("seed", range(2))
@pytest.mark.parametrize("kind,colour", [("label", "yellow"), ("scalebar", "magenta"), ("heads", "yellow")])
def test_a_fluorescence_merge_reused_with_a_coloured_mark_is_not_a_channel_merge(seed, kind, colour, monkeypatch):
    a = synth.fluorescence(np.random.default_rng(7000 + seed))
    m = _pair(a, _panel_mark(a, kind, colour, seed))
    assert not lookalike.channel_merge(m)
    monkeypatch.setattr(lookalike, "RANK_MAX", 1e9)
    assert lookalike.channel_merge(m)


@pytest.mark.parametrize("seed", range(2))
@pytest.mark.parametrize("kind", ["label", "scalebar"])
def test_an_h_and_e_panel_reused_with_a_red_mark_is_not_a_channel_merge(seed, kind, monkeypatch):
    a = synth.histology(np.random.default_rng(7000 + seed))
    m = _pair(a, _panel_mark(a, kind, "red"))
    assert not lookalike.channel_merge(m)
    monkeypatch.setattr(lookalike, "NEG_MAX", 1e9)              # neither the blocks' nor the bright-tail NEG test
    assert lookalike.channel_merge(m)


@pytest.mark.parametrize("seed", range(3))
def test_a_greyscale_copy_of_a_colour_panel_is_not_a_channel_merge(seed, monkeypatch):
    """What a greyscale copy lacks is a hue difference of mixed sign, not an added colour; on a dark fluorescence
    panel the grey copy is also dark grey."""
    photo = synth.photo(np.random.default_rng(seed))
    fluo = synth.fluorescence(np.random.default_rng(seed))
    for a in (photo, fluo):
        assert not lookalike.channel_merge(_pair(a, _greyscale(a)))
        assert not lookalike.channel_merge(_pair(_greyscale(a), a))
    with monkeypatch.context() as mp:
        mp.setattr(lookalike, "NEG_MAX", 1e9)                   # the bright photo leans on the NEG tests alone
        assert lookalike.channel_merge(_pair(photo, _greyscale(photo)))
        assert not lookalike.channel_merge(_pair(fluo, _greyscale(fluo)))
    monkeypatch.setattr(lookalike, "DARK", -1)                  # the dark one on either rule
    assert not lookalike.channel_merge(_pair(fluo, _greyscale(fluo)))
    monkeypatch.setattr(lookalike, "NEG_MAX", 1e9)
    assert lookalike.channel_merge(_pair(fluo, _greyscale(fluo)))


@pytest.mark.parametrize("seed", range(2))
def test_a_merge_reused_mirrored_rotated_or_stretched_is_never_a_channel_merge(seed, monkeypatch):
    """The pixels are a channel and its merge, but a channel and its merge share one orientation and one shape."""
    rng = np.random.default_rng(seed)
    s = 240
    g, r = _nuclei(rng, s, s, n=(40, 80)), _marker(rng, s, s)
    channel, merge = _bgr(g=g), _bgr(g=g, r=r)
    assert lookalike.channel_merge(_pair(channel, merge))
    mirrored = np.ascontiguousarray(merge[:, ::-1])
    rotated = np.ascontiguousarray(np.rot90(merge))
    stretched = cv2.resize(merge, (s, int(s * 1.25)), interpolation=cv2.INTER_LINEAR)
    assert not lookalike.channel_merge(_pair(channel, mirrored, flip=True))
    assert not lookalike.channel_merge(_pair(channel, rotated, [[0, 1, 0], [-1, 0, s - 1]]))
    assert not lookalike.channel_merge(_pair(channel, stretched, [[1, 0, 0], [0, 1.25, 0]]))
    # a grey nuclear panel reused mirrored or rotated with a red scale bar: kept even without the dark-grey rule
    monkeypatch.setattr(lookalike, "DARK", -1)
    a = _dapi(np.random.default_rng(7000 + seed))
    b = _panel_mark(a, "scalebar", "red")
    assert lookalike.channel_merge(_pair(a, b))
    assert not lookalike.channel_merge(_pair(a, np.ascontiguousarray(b[:, ::-1]), flip=True))
    turned = np.ascontiguousarray(np.rot90(b))
    assert not lookalike.channel_merge(_pair(a, turned, [[0, 1, 0], [-1, 0, a.shape[1] - 1]]))
