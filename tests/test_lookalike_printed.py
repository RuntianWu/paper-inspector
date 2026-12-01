"""Printed matter repeated in a figure is not a copy, and real copies next to printed matter still are.

A label, a scale-bar caption or a word printed twice carries the same anti-aliasing in both places, so it passes the
clone and duplicate checks' noise test.  The printed-matter rules mark such a repeat (it is still reported, at medium
severity with the reason):
- when the camera noise around the print is independent in every view that can judge it, and (for a clone) the
  textured picture away from the ink does not agree either;
- for a clone with no camera noise to judge, when both places are white page holding a line or two of thin, separate,
  achromatic marks, repeated along a row or a column;
- for a duplicate, only under a near-identity map.
Each honest repeat here is marked, and reported as a copy again when the rule is switched off. Each real copy is of a
kind the rules were attacked with (the same label over both copies, lasso pastes, a reused grid tile, down-scaled and
re-compressed nuclear stains, cells and bands on a clipped white page, a partly reused field) and is still reported;
where one part of the rule is what keeps it, switching that part off loses it."""
from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from paperinspector import clone, imgdup, lookalike, synth
from paperinspector.models import Box, Panel

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE = (255, 255, 255)


@pytest.fixture(autouse=True)
def _fresh_cache():
    clone._MIRROR_CACHE.clear()
    yield
    clone._MIRROR_CACHE.clear()


def _copies(img):
    """The repeats clone.find reports as copies: not marked as printed matter, a layout or a channel and its merge
    (those are still reported, at medium severity with the reason)."""
    return [c for c in clone.find(img) if not c.lookalike]


def _found(img, plant, tol=0.3):
    """The reported copies that cover the planted pair of boxes (either way round)."""
    src, dst = plant
    clone._MIRROR_CACHE.clear()
    return [c for c in _copies(img)
            if (clone._contained(c.src, src) > tol and clone._contained(c.dst, dst) > tol)
            or (clone._contained(c.src, dst) > tol and clone._contained(c.dst, src) > tol)]


def _one_view_decides(monkeypatch):
    """The rule as first designed: one view that sees independent noise is enough to drop the repeat."""
    verdicts = lookalike._camera_verdicts

    def any_view(*a, **k):
        gA, gB, judged = verdicts(*a, **k)
        return gA, gB, [True] if any(judged) else judged
    monkeypatch.setattr(lookalike, "_camera_verdicts", any_view)


def _resize(img, s):
    h, w = img.shape[:2]
    return cv2.resize(img, (int(round(w * s)), int(round(h * s))),
                      interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)


def _scaled(plant, sx, sy):
    return tuple([b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy] for b in plant)


# ------------------------------------------------------------------ pictures

def _tissue(rng, h=300, w=320, sigma=6.0, cells=(25, 60)):
    """A grey bright-field field: smooth shading, darker cells and camera noise."""
    base = 135 + 20 * synth._smooth_noise(rng, h, w, 40) + 10 * synth._smooth_noise(rng, h, w, 6)
    blobs = synth._blobs(rng, h, w, int(rng.integers(*cells)), 6, 16)
    g = base - 35 * cv2.GaussianBlur(blobs, (0, 0), 1.5) + rng.normal(0, sigma, (h, w))
    return cv2.cvtColor(np.clip(g, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def _nuclei(rng, h=320, w=320, n=(60, 150), bg=15):
    """A nuclear stain shown grey on black: bright nuclei, shot noise."""
    m = np.zeros((h, w), np.float32)
    for _ in range(int(rng.integers(*n))):
        cv2.ellipse(m, (int(rng.uniform(0, w)), int(rng.uniform(0, h))),
                    (int(rng.uniform(5, 12)), int(rng.uniform(5, 12))), float(rng.uniform(0, 180)), 0, 360,
                    float(rng.uniform(120, 235)), -1, cv2.LINE_AA)
    m = cv2.GaussianBlur(m, (0, 0), 1.2) * (0.85 + 0.15 * synth._smooth_noise(rng, h, w, 3))
    g = rng.poisson(np.clip(m + bg, 0, None)).astype(np.float32) + rng.normal(0, 2.5, (h, w))
    return cv2.cvtColor(np.clip(g, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def _lumen_tissue(rng, h=320, w=320):
    """H&E-stained tissue full of white lumens."""
    tex = (0.55 * synth._smooth_noise(rng, h, w, 18) + 0.3 * synth._smooth_noise(rng, h, w, 6)
           + 0.15 * synth._smooth_noise(rng, h, w, 2))
    nuc = cv2.GaussianBlur(synth._blobs(rng, h, w, int(rng.integers(120, 220)), 2, 5), (0, 0), 0.8)
    lumen = cv2.GaussianBlur(synth._blobs(rng, h, w, int(rng.integers(10, 16)), 8, 22), (0, 0), 2)
    pink, purple = np.array([200, 150, 225], np.float32), np.array([150, 60, 90], np.float32)
    white = np.array([246, 244, 250], np.float32)
    t = np.clip(0.5 + 0.35 * tex, 0, 1)[..., None]
    img = pink * (0.75 + 0.25 * t) + (purple - pink) * np.clip(nuc, 0, 1)[..., None]
    img = img * (1 - np.clip(lumen, 0, 1)[..., None]) + white * np.clip(lumen, 0, 1)[..., None]
    img += rng.normal(0, 4, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def _copy_patch(img, rng, size):
    """A square patch pasted somewhere else in the same picture."""
    out = img.copy()
    h, w = img.shape[:2]
    ps = int(min(h, w) * size)
    for _ in range(200):
        sx, sy = int(rng.uniform(0, w - ps)), int(rng.uniform(0, h - ps))
        dx, dy = int(rng.uniform(0, w - ps)), int(rng.uniform(0, h - ps))
        if (abs(dx - sx) > ps * 1.1 or abs(dy - sy) > ps * 1.1) and abs(dx - sx) > 3 and abs(dy - sy) > 3:
            break
    out[dy:dy + ps, dx:dx + ps] = img[sy:sy + ps, sx:sx + ps]
    return out, ([sx, sy, ps, ps], [dx, dy, ps, ps])


def _text_box(text, org, scale, thick):
    (w, h), base = cv2.getTextSize(text, FONT, scale, thick)
    return [org[0], org[1] - h, w, h + base]


# ================================================================== clones: printed over a camera picture (T1)

def _printed_twice(seed, kind):
    """The same label, or the same scale bar and caption, printed over two different places of one field."""
    img = _tissue(np.random.default_rng(seed))
    boxes = []
    if kind == "label":
        for org in ((15, 80), (150, 270)):
            cv2.putText(img, "DAPI", org, FONT, 1.6, WHITE, 2, cv2.LINE_AA)
            boxes.append(_text_box("DAPI", org, 1.6, 2))
    else:
        for x, y in ((20, 80), (180, 270)):
            cv2.rectangle(img, (x, y), (x + 70, y + 4), WHITE, -1)
            cv2.putText(img, "50 um", (x + 4, y - 14), FONT, 0.6, WHITE, 1, cv2.LINE_AA)
            boxes.append([x, y - 30, 72, 36])
    return img, tuple(boxes)


@pytest.mark.parametrize("seed", range(2))
@pytest.mark.parametrize("kind", ["label", "scale bar"])
def test_a_label_printed_over_two_different_places_is_not_a_clone(kind, seed, monkeypatch):
    img, plant = _printed_twice(seed, kind)
    assert not _found(img, plant)
    with monkeypatch.context() as m:
        m.setattr(lookalike, "R_CAM", -1.0)             # no view can see independent noise
        assert _found(img, plant)
    with monkeypatch.context() as m:
        m.setattr(lookalike, "R_STRUCT", -1.0)          # the structure veto always holds
        assert _found(img, plant)


def _label_on_both(seed, gen):
    """A patch copied, then the same white label printed over the source and over the copy."""
    rng = np.random.default_rng(seed)
    base = {"fluorescence": synth.fluorescence, "nuclei": _nuclei, "histology": synth.histology}[gen](rng)
    img, plant = _copy_patch(base, rng, 0.3)
    (sx, sy, ps, _), (dx, dy, _, _) = plant
    for x, y in ((dx, dy), (sx, sy)):
        cv2.putText(img, "GFAP", (x + 6, y + ps // 2), FONT, 0.7, WHITE, 2, cv2.LINE_AA)
    return img, plant


@pytest.mark.parametrize("gen", ["fluorescence", "nuclei", "histology"])
def test_a_copy_under_the_same_label_is_still_found(gen, monkeypatch):
    img, plant = _label_on_both(0, gen)
    assert _found(img, plant)
    monkeypatch.setattr(lookalike, "R_CAM", 2.0)        # without the camera-pixel test and the structure veto
    monkeypatch.setattr(lookalike, "R_TILE", 2.0)
    monkeypatch.setattr(lookalike, "R_STRUCT", 2.0)
    assert not _found(img, plant)


def _lasso(kind, seed, q=None, feather=2.0):
    """Cells lassoed with a margin of their own background and pasted onto another spot of the same tissue."""
    rng = np.random.default_rng(seed)
    b = _lumen_tissue(rng) if kind == "lumen" else synth.histology(rng)
    h, w = b.shape[:2]
    g = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ps = 90
    for _ in range(200):
        sx, sy = int(rng.uniform(0, w - ps)), int(rng.uniform(0, h - ps))
        dx, dy = int(rng.uniform(0, w - ps)), int(rng.uniform(0, h - ps))
        if abs(dx - sx) > ps * 1.1 or abs(dy - sy) > ps * 1.1:
            break
    gp = g[sy:sy + ps, sx:sx + ps]
    img = b.copy()
    if kind == "lumen":             # the nuclei with a 5-px margin; then a different white gap in each box
        obj = cv2.dilate((gp < np.median(g) - 25).astype(np.uint8),
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        m = cv2.GaussianBlur(obj.astype(np.float32), (0, 0), 1.5)[..., None]
    else:                           # everything that stands out of the background, closed and feathered
        obj = cv2.morphologyEx((np.abs(gp - np.median(g)) > 25).astype(np.uint8), cv2.MORPH_CLOSE,
                               np.ones((5, 5), np.uint8))
        m = cv2.GaussianBlur(cv2.dilate(obj, np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), feather)[..., None]
    img[dy:dy + ps, dx:dx + ps] = np.clip(m * b[sy:sy + ps, sx:sx + ps] + (1 - m) * img[dy:dy + ps, dx:dx + ps],
                                          0, 255).astype(np.uint8)
    if kind == "lumen":
        for x, y in ((sx, sy), (dx, dy)):
            gap = np.zeros(img.shape[:2], np.float32)
            cv2.ellipse(gap, (x + int(rng.uniform(25, 65)), y + int(rng.uniform(25, 65))),
                        (int(rng.uniform(6, 11)), int(rng.uniform(4, 8))), float(rng.uniform(0, 180)), 0, 360, 1.0,
                        -1, cv2.LINE_AA)
            gap = cv2.GaussianBlur(gap, (0, 0), 1.0)[..., None]
            wv = np.array([246, 244, 250], np.float32) + rng.normal(0, 3, img.shape)
            img = np.clip(gap * wv + (1 - gap) * img, 0, 255).astype(np.uint8)
    return (synth.jpeg(img, q) if q else img), ([sx, sy, ps, ps], [dx, dy, ps, ps])


@pytest.mark.parametrize("case", [("lumen", 8), ("histology", 5), ("histology", 5, 75, 4.0)],
                         ids=["lumen tissue, 5-px margin", "histology, feathered", "histology, soft edge, JPEG 75"])
def test_a_lasso_paste_with_a_margin_is_kept_by_the_view_that_sees_the_copy(case, monkeypatch):
    """The box holds uncopied background between the pasted cells: the strict view sees mostly that and calls the
    noise independent, the calm view sees the copy.  One agreeing view keeps the repeat."""
    img, plant = _lasso(*case)
    assert _found(img, plant)
    monkeypatch.setattr(lookalike, "R_STRUCT", 2.0)     # the consensus of views alone keeps it
    assert _found(img, plant)
    _one_view_decides(monkeypatch)
    assert not _found(img, plant)


def _channel_grid(seed=0, t=150, gut=3, s=0.7):
    """A 2 x 3 channel grid (nuclear channel, marker, merge) with white gutters; the second row's nuclear tile is
    the first row's, and the figure is down-scaled."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(2):
        f = synth.fluorescence(rng, t, t)
        nuc, marker = np.zeros_like(f), np.zeros_like(f)
        nuc[:, :, 0], marker[:, :, 1] = f[:, :, 0], f[:, :, 1]
        rows.append([nuc, marker, np.clip(nuc.astype(int) + marker, 0, 255).astype(np.uint8)])
    rows[1][0] = rows[0][0].copy()
    H, W = 2 * t + 3 * gut, 3 * t + 4 * gut
    img = np.full((H, W, 3), 255, np.uint8)
    for r in range(2):
        for c in range(3):
            img[gut + r * (t + gut):gut + r * (t + gut) + t, gut + c * (t + gut):gut + c * (t + gut) + t] = rows[r][c]
    plant = ([gut, gut, t, t], [gut, 2 * gut + t, t, t])
    out = _resize(img, s)
    return out, _scaled(plant, out.shape[1] / W, out.shape[0] / H)


def test_a_tile_reused_in_a_channel_grid_is_still_found(monkeypatch):
    """The agreeing region runs along the shared gutters into the uncopied neighbour tiles, so the box is mostly
    uncopied and the textured picture in it does not agree: only the calm view, which sees the copied tile, keeps
    it."""
    img, plant = _channel_grid()
    assert _found(img, plant)
    _one_view_decides(monkeypatch)
    assert not _found(img, plant)


def _shrunk_nuclei(seed, scale, gain, bg=8, q=70):
    """A nuclear stain with a patch copied, then the figure down-scaled and saved as JPEG: the faint noise around the
    nuclei is replaced by block artefacts, while the copied nuclei still agree."""
    rng = np.random.default_rng(seed)
    b = _nuclei(rng, bg=bg)
    if gain != 1:
        b = synth.adjust(b, gain, 0)
    img, plant = _copy_patch(b, rng, 0.25)
    out = _resize(img, scale)
    return synth.jpeg(out, q), _scaled(plant, out.shape[1] / b.shape[1], out.shape[0] / b.shape[0])


@pytest.mark.parametrize("seed, scale, gain", [(0, 0.6, 1.0), (0, 0.55, 1.4), (16, 0.6, 1.4)])
def test_a_downscaled_jpeg_nuclear_stain_copy_is_kept_by_the_structure_veto(seed, scale, gain, monkeypatch):
    img, plant = _shrunk_nuclei(seed, scale, gain)
    assert _found(img, plant)
    monkeypatch.setattr(lookalike, "R_STRUCT", 2.0)
    assert not _found(img, plant)


# ================================================================== clones: printed page (T2)

def _words_on_a_page(seed, word):
    """A short word printed twice along one row of a white page (grey ink, a little scanner noise)."""
    rng = np.random.default_rng(seed)
    img = np.clip(np.full((120, 420), 248, np.float32) + rng.normal(0, 2.5, (120, 420)), 0, 255).astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    boxes = []
    for x in (20, 230):
        cv2.putText(img, word, (x, 60), FONT, 0.6, (90, 90, 90), 1, cv2.LINE_AA)
        boxes.append(_text_box(word, (x, 60), 0.6, 1))
    return img, tuple(boxes)


@pytest.mark.parametrize("seed", range(2))
@pytest.mark.parametrize("word", ["Vehicle", "TGF-b1"])
def test_a_word_repeated_along_a_row_of_a_page_is_not_a_clone(word, seed, monkeypatch):
    img, plant = _words_on_a_page(seed, word)
    assert not _found(img, plant)
    monkeypatch.setattr(lookalike, "AXIS_TOL", -1.0)     # without the row-or-column condition
    assert _found(img, plant)


def test_every_page_condition_is_needed_to_leave_a_word_out(monkeypatch):
    img, plant = _words_on_a_page(0, "Vehicle")
    assert not _found(img, plant)
    for const, value in (("PAGE_TONE", 256), ("PAGE_MIN", 1.01), ("HARD_MIN", 1.01), ("MARK_SHARE", 0.0),
                         ("CORE_MAX", -1.0), ("LINE_MAX", 0.0), ("CHROMA_MAX", -1.0)):
        with monkeypatch.context() as m:
            m.setattr(lookalike, const, value)          # that condition can no longer hold
            assert _found(img, plant), const


def _cells_on_a_page(seed, colour, dy=0):
    """Small cells on a membrane photographed on a clipped white page (stained, or shown in grey); a block of them
    copied 230 px along the row, or 6 px off it."""
    rng = np.random.default_rng(seed)
    h, w = 300, 420
    img = np.full((h, w, 3), 252, np.float32) + rng.normal(0, 2.0, (h, w, 3))
    for _ in range(687):
        x, y, r = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(2, 3.5)
        if colour:
            col = tuple(float(v) for v in rng.uniform([150, 70, 120], [190, 110, 160]))
        else:
            col = (float(rng.uniform(100, 140)),) * 3
        cv2.circle(img, (int(x), int(y)), int(round(r)), col, -1, cv2.LINE_8)
    img += rng.normal(0, 3.0, (h, w, 1)) * (img[..., 1:2] < 200)
    img = np.clip(img, 0, 255).astype(np.uint8)
    img[90 + dy:190 + dy, 260:360] = img[90:190, 30:130]
    return img, ([30, 90, 100, 100], [260, 90 + dy, 100, 100])


def _saturated_lanes(seed, lanes, copied, pitches, gain, q):
    """A blot strip pushed until its background clips to white; one lane (or a block of lanes) copied a few lane
    pitches along the strip, the figure enlarged 1.5x and maybe saved as JPEG."""
    rng = np.random.default_rng(seed)
    lw = 42
    b = synth.adjust(synth.blot(rng, lanes=lanes, h=70, lane_w=lw, ys=[35]), gain, -60)
    img = b.copy()
    d = 1 + pitches
    img[:, d * lw:(d + copied) * lw] = b[:, lw:(1 + copied) * lw]
    out = _resize(img, 1.5)
    plant = _scaled(([lw, 0, copied * lw, 70], [d * lw, 0, copied * lw, 70]), out.shape[1] / b.shape[1],
                    out.shape[0] / b.shape[0])
    return (synth.jpeg(out, q) if q else out), plant


_LENIENT = {"HARD_MIN": 0.0, "MARK_SHARE": 1.01, "CORE_MAX": 1.01, "LINE_MAX": float("inf"), "CHROMA_MAX": 1e9,
            "AXIS_TOL": 1e9, "ANISO_MAX": float("inf")}


@pytest.mark.parametrize("make, keeps", [
    (lambda: _cells_on_a_page(0, colour=True), "CHROMA_MAX"),
    (lambda: _cells_on_a_page(0, colour=False), "LINE_MAX"),
    (lambda: _cells_on_a_page(0, colour=False, dy=6), "AXIS_TOL"),
    (lambda: _saturated_lanes(2, 6, 1, 3, 2.0, 70), "MARK_SHARE"),
    (lambda: _saturated_lanes(0, 8, 3, 4, 1.6, None), "CORE_MAX"),
    (lambda: _saturated_lanes(0, 8, 3, 4, 1.6, None), "ANISO_MAX"),
], ids=["stained cells on the row: the ink has colour", "grey cells on the row: a field, not a line of text",
        "grey cells 6 px off the row: not on a row or column", "one band: one blob, not several glyphs",
        "a block of bands: thick, not thin strokes", "a block of bands: its edges run one way, not every way"])
def test_a_copy_on_a_white_page_is_kept_by_a_page_condition_on_its_own(make, keeps, monkeypatch):
    """No camera noise to judge, white page, hard edges: everything else looks like print.  With every other page
    condition relaxed the one named still keeps the copy, and without it the copy is lost."""
    img, plant = make()
    assert _found(img, plant)
    for const, value in _LENIENT.items():
        if const != keeps:
            monkeypatch.setattr(lookalike, const, value)
    assert _found(img, plant)
    monkeypatch.setattr(lookalike, keeps, _LENIENT[keeps])
    assert not _found(img, plant)


# ================================================================== duplicates

def _labelled(img, word="DAPI"):
    """A panel with a white label near its top-left corner and a scale bar with its caption near the bottom-right."""
    out = img.copy()
    h, w = out.shape[:2]
    cv2.putText(out, word, (24, 64), FONT, 1.3, WHITE, 2, cv2.LINE_AA)
    cv2.rectangle(out, (w - 100, h - 34), (w - 40, h - 30), WHITE, -1)
    cv2.putText(out, "50 um", (w - 96, h - 44), FONT, 0.6, WHITE, 1, cv2.LINE_AA)
    return out


def _match(a, b, M=None):
    """The parts of an imgdup match the duplicate rule reads: both panels, their text masks and the map A -> B."""
    M = np.float32([[1, 0, 0], [0, 1, 0]]) if M is None else np.float32(M)
    return SimpleNamespace(a=SimpleNamespace(panel=SimpleNamespace(image=a, text_mask=None)),
                           b=SimpleNamespace(panel=SimpleNamespace(image=b, text_mask=None)), M=M, flip=False, geo=None)


def _field(rng, size=240):
    return _tissue(rng, size, size, sigma=10.0, cells=(12, 30))


def _turned(img, deg, scale):
    """The panel turned and rescaled about its centre, and the map from its pixels to the new ones."""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, scale)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT), M


@pytest.mark.parametrize("seed", range(3))
def test_the_same_labels_on_two_different_fields_are_not_a_duplicate(seed, monkeypatch):
    rng = np.random.default_rng(seed)
    m = _match(_labelled(_field(rng)), _labelled(_field(rng)))
    assert lookalike.dup_reason(m) == "printed"
    monkeypatch.setattr(lookalike, "R_CAM", -1.0)
    assert lookalike.dup_reason(m) is None


@pytest.mark.parametrize("how", ["enlarged 1.3x", "turned 12 degrees"])
def test_only_a_near_identity_match_is_judged(how, monkeypatch):
    """Resampling and rotation destroy camera noise, so a pair matched under any other map is never judged by its
    noise, honest labels included."""
    rng = np.random.default_rng(0)
    a, b = _labelled(_field(rng)), _labelled(_field(rng))
    if how == "enlarged 1.3x":
        m, const, value = _match(a, _resize(b, 1.3), [[1.3, 0, 0], [0, 1.3, 0]]), "SCALE_MAX", 10.0
    else:
        b, M = _turned(b, 12, 1.0)
        m, const, value = _match(a, b, M), "ROT_MAX", 400.0
    assert lookalike.dup_reason(m) is None
    monkeypatch.setattr(lookalike, const, value)
    assert lookalike.dup_reason(m) == "printed"


def _reused(seed, how):
    """One field shown in two panels of two figures."""
    rng = np.random.default_rng(seed)
    if how == "other labels, other JPEG":
        f = _field(rng)
        a, b = synth.jpeg(_labelled(f, "Ctrl"), 75), synth.jpeg(_labelled(f, "siRNA"), 60)
    elif how == "labelled, turned 1.5 degrees and enlarged 1.05x":
        a = _labelled(_field(rng))
        a, b = synth.jpeg(a, 75), synth.jpeg(_turned(a, 1.5, 1.05)[0], 70)
    else:
        d = _labelled(_nuclei(rng, 240, 240, n=(20, 50), bg=8))
        a, b = synth.jpeg(d, 75), synth.jpeg(d, 60)
    feats = [imgdup.features(Panel(pid, pid[:2], Box(0, 0, x.shape[1], x.shape[0]), "micrograph", x))
             for pid, x in (("F1.a", a), ("F2.a", b))]
    return imgdup.find(feats)


@pytest.mark.parametrize("seed", range(2))
@pytest.mark.parametrize("how", ["other labels, other JPEG", "labelled, turned 1.5 degrees and enlarged 1.05x",
                                 "dim nuclear stain, JPEG 75 and 60"])
def test_a_reused_field_matched_by_the_duplicate_check_is_kept(how, seed, monkeypatch):
    matches = _reused(seed, how)
    assert len(matches) == 1
    assert lookalike.dup_reason(matches[0]) is None
    monkeypatch.setattr(lookalike, "R_CAM", 2.0)        # if the camera noise were taken for independent
    monkeypatch.setattr(lookalike, "R_TILE", 2.0)
    assert lookalike.dup_reason(matches[0]) == "printed"


def _partly_reused(seed):
    """Two panels sharing one field's dim, quiet background on their left half; the right halves, where the cells
    are, differ.  Only the calm view sees the shared noise of the dim half."""
    rng = np.random.default_rng(seed)
    g = 40 + 4 * synth._smooth_noise(rng, 240, 240, 30) + rng.normal(0, 1.5, (240, 240))
    bg = cv2.cvtColor(np.clip(g, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    a, b = bg.copy(), bg.copy()
    a[:, 120:] = _tissue(rng, 240, 120, sigma=10.0, cells=(12, 30))
    b[:, 120:] = _tissue(rng, 240, 120, sigma=10.0, cells=(12, 30))
    return _match(_labelled(a), _labelled(b))


@pytest.mark.parametrize("seed", range(2))
def test_a_partly_reused_field_is_kept_when_one_view_sees_the_shared_noise(seed, monkeypatch):
    m = _partly_reused(seed)
    assert lookalike.dup_reason(m) is None
    _one_view_decides(monkeypatch)
    assert lookalike.dup_reason(m) == "printed"
