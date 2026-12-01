"""Rendered graphics that the chart rules let through as pictures are typed chart or text: a small plot or a label in
grey ink on a white page (no stroke dark enough for the "black ink on a page" rule, and JPEG takes away the exactly flat
fills the other chart rules look for), which used to read as "a blot on a white background".  Blots on a white page
(also with a white label area beside them), micrographs, photos and the dot spray of a flow-cytometry plot stay
pictures, so the image checks still look at them.  Each signature decides a case of its own: switching it off hands
that case back to the picture types."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from paperinspector import panels, synth

FONT = cv2.FONT_HERSHEY_SIMPLEX
PICTURES = ("blot", "micrograph", "photo")


def _small_plot(seed, step=(6, 14), drop=(2, 10), h=56, axis=170, q=85, w=130):
    """A cut-out piece of a survival plot: grey axes and pastel step curves on a white page, saved as JPEG."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 255, np.uint8)
    cv2.line(img, (8, 2), (8, h - 6), (axis,) * 3, 1)
    cv2.line(img, (8, h - 6), (w - 2, h - 6), (axis,) * 3, 1)
    for colour in ((235, 190, 150), (160, 160, 235), (210, 210, 210)):
        y = h - 9
        pts = [(8, y)]
        for x in range(8, w - 2, int(rng.integers(*step))):
            y = max(3, y - int(rng.integers(*drop)))
            pts += [(x, pts[-1][1]), (x, y)]
        cv2.polylines(img, [np.int32(pts)], False, colour, 1, cv2.LINE_AA)
    return synth.jpeg(img, q)


PLOTS = [dict(seed=2), dict(seed=4, step=(5, 12), drop=(1, 8), axis=190),
         dict(seed=4, step=(5, 12), drop=(2, 7), axis=190), dict(seed=5, axis=190)]


def _grey_label(word="GAPDH", ink=150, up=2.0, q=75):
    img = np.full((22, 9 * len(word) + 6, 3), 255, np.uint8)
    cv2.putText(img, word, (3, 16), FONT, 0.45, (ink,) * 3, 1, cv2.LINE_AA)
    return synth.jpeg(cv2.resize(img, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC), q)


def _label_on_grey_page(word="GAPDH", ink=90, page=252, q=75):
    """A label whose page JPEG has moved off exact white: only the label rule recognises it."""
    img = np.full((34, 14 * len(word) + 10, 3), page, np.uint8)
    cv2.putText(img, word, (4, 24), FONT, 0.7, (ink,) * 3, 2, cv2.LINE_AA)
    return synth.jpeg(img, q)


def _blot_on_page(seed, margin=20):
    b = synth.blot(np.random.default_rng(seed), lanes=6)
    h, w = b.shape[:2]
    page = np.full((h + 2 * margin, w + 2 * margin, 3), 255, np.uint8)
    page[margin:margin + h, margin:margin + w] = b
    return synth.jpeg(page, 85)


def _dot_plot(seed, w=300, h=140):
    """A flow-cytometry dot plot in grey: a spray of single-pixel events, a quadrant gate, saved as JPEG."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 255, np.uint8)
    for cx, cy, n in ((80, 95, 2500), (210, 50, 1250)):
        xs = np.clip(rng.normal(cx, 24, n), 2, w - 3).astype(int)
        ys = np.clip(rng.normal(cy, 16, n), 2, h - 3).astype(int)
        img[ys, xs] = rng.integers(120, 200, (n, 1))
    cv2.line(img, (150, 0), (150, h - 1), (150, 150, 150), 1)
    cv2.line(img, (0, 72), (w - 1, 72), (150, 150, 150), 1)
    return synth.jpeg(img, 85)


def _before(img, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(panels, "_drawn", lambda *a: None)
        return panels.classify(img)


@pytest.mark.parametrize("make", [lambda: _small_plot(**PLOTS[0]), lambda: _small_plot(**PLOTS[1]),
                                  lambda: _small_plot(**PLOTS[3]), lambda: _grey_label(ink=150),
                                  lambda: _grey_label(ink=170, up=1.5, q=80), lambda: _label_on_grey_page()],
                         ids=["plot", "plot-2", "plot-3", "label-150", "label-170", "label-on-grey-page"])
def test_a_plot_or_label_in_grey_ink_is_no_longer_a_picture(make, monkeypatch):
    img = make()
    assert _before(img, monkeypatch) in PICTURES                # the old rules read it as a blot on a white page
    assert panels.classify(img) in ("chart", "text")            # (small pieces are typed text)


@pytest.mark.parametrize("k", range(len(PLOTS)))
def test_the_rendered_page_rule_decides_a_plot(k, monkeypatch):
    img = _small_plot(**PLOTS[k])
    monkeypatch.setattr(panels, "DRAWN_WHITE", 2.0)
    assert panels.classify(img) in PICTURES


def test_the_label_rule_decides_a_label_whose_page_is_not_exactly_white(monkeypatch):
    img = _label_on_grey_page()
    monkeypatch.setattr(panels, "LABEL_MARK", -1.0)
    assert panels.classify(img) in PICTURES


@pytest.mark.parametrize("seed", [1, 2])
def test_a_blot_on_a_white_page_stays_a_blot(seed, monkeypatch):
    img = _blot_on_page(seed)
    assert panels.classify(img) == "blot"
    monkeypatch.setattr(panels, "BAND_EDGES", 2.0)                 # its rows of bands keep it a blot
    monkeypatch.setattr(panels, "BAND_EDGES_THICK", 2.0)
    assert panels.classify(img) in ("chart", "text")


@pytest.mark.parametrize("make", [synth.fluorescence, synth.histology, synth.phase_contrast, synth.photo])
@pytest.mark.parametrize("seed", range(3))
def test_camera_pictures_are_unchanged(make, seed, monkeypatch):
    img = synth.jpeg(make(np.random.default_rng(seed)), 80)
    now = panels.classify_detail(img)
    monkeypatch.setattr(panels, "_drawn", lambda *a: None)
    assert panels.classify_detail(img) == now


@pytest.mark.parametrize("seed", range(3))
def test_a_dot_plot_is_not_taken_for_a_drawn_chart(seed, monkeypatch):
    """Flow-cytometry plots hold real copies (the same events under other gates), so a spray of dots on a white page
    stays a picture, comparable with other panels."""
    img = _dot_plot(seed)
    assert _before(img, monkeypatch) in PICTURES
    assert panels.classify(img) in PICTURES
    monkeypatch.setattr(panels, "DRAWN_SPECKS", 1e9)            # without the dot test the white page would decide
    assert panels.classify(img) == "chart"


def _strip_on_white(seed, lanes=6, h=40, hh=3, sig=1.2, page=258, q=85):
    """One blot strip auto-levelled onto a clipped white page: separate, smooth bands and no background texture."""
    rng = np.random.default_rng(seed)
    w = lanes * 34
    g = np.full((h, w), page, np.float32) + 3 * rng.standard_normal((h, w))
    for ln in range(lanes):
        band = np.zeros((h, w), np.float32)
        cv2.ellipse(band, (int(34 * (ln + 0.5)), h // 2), (int(34 * rng.uniform(0.3, 0.4)), hh), 0, 0, 360, 1.0, -1,
                    cv2.LINE_AA)
        g -= 170 * rng.uniform(0.35, 1.0) * cv2.GaussianBlur(band, (0, 0), sig)
    img = cv2.cvtColor(np.clip(g, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    return synth.jpeg(img, q) if q else img


@pytest.mark.parametrize("seed,lanes,h,hh", [(0, 4, 40, 4), (1, 8, 40, 2), (2, 4, 36, 2), (5, 6, 40, 2)])
def test_a_blot_strip_on_a_clipped_white_page_stays_a_blot(seed, lanes, h, hh, monkeypatch):
    """Separate smooth bands on a white page pass the label and rendered-page signatures; their edges run along the
    lanes, which keeps the strip a blot."""
    img = _strip_on_white(seed, lanes, h=h, hh=hh, q=None)
    assert _before(img, monkeypatch) == "blot"
    assert panels.classify(img) == "blot"
    monkeypatch.setattr(panels, "BAND_EDGES", 2.0)
    monkeypatch.setattr(panels, "BAND_EDGES_THICK", 2.0)
    assert panels.classify(img) in ("chart", "text")


def _dot_blot(seed, rows=1, cols=4, r=9, pitch=30, contrast=180, bg=252, sd=1.5, q=None):
    """A dot blot on a nearly white membrane: soft-edged round dots with texture inside."""
    rng = np.random.default_rng(seed)
    h, w = rows * pitch + pitch // 2, cols * pitch + pitch // 2
    g = bg + 5 * synth._smooth_noise(rng, h, w, 20) + sd * rng.standard_normal((h, w))
    for i in range(rows):
        for j in range(cols):
            m = np.zeros((h, w), np.float32)
            cv2.circle(m, (int(pitch * (j + 0.75)), int(pitch * (i + 0.75))), int(r * rng.uniform(0.8, 1.1)), 1.0, -1,
                       cv2.LINE_AA)
            m = cv2.GaussianBlur(m, (0, 0), 1.5)
            g = g - contrast * rng.uniform(0.15, 1.0) * m * (0.85 + 0.25 * rng.random((h, w)))
    img = cv2.cvtColor(np.clip(g, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    return synth.jpeg(img, q) if q else img


def _transwell(seed, size=120, density=0.04, r=4, white=236):
    """Crystal-violet stained cells on a transwell membrane, auto-levelled so the membrane clips to white."""
    rng = np.random.default_rng(seed)
    n = max(1, int(density * size * size / (np.pi * r * r)))
    page = 240 + 4 * synth._smooth_noise(rng, size, size, 25) + 2 * rng.standard_normal((size, size))
    m = cv2.GaussianBlur(synth._blobs(rng, size, size, n, r * 0.5, r * 1.2), (0, 0), 1.0)
    m = np.clip(m * (0.6 + 0.5 * synth._smooth_noise(rng, size, size, 3)), 0, 1)
    ink = np.array([135, 40, 110], np.float32)
    img = np.stack([page, page * 0.98, page], -1) * (1 - m[..., None]) + ink * m[..., None]
    return np.clip(img * 255.0 / white, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("seed", [0, 1, 5, 7])
def test_a_dot_blot_is_kept_by_its_textured_dots(seed, monkeypatch):
    """Separate round dots on a light membrane look like a row of letters; letters are thin, dots are thick and have
    texture inside."""
    img = _dot_blot(seed)
    assert _before(img, monkeypatch) in PICTURES and panels.classify(img) in PICTURES
    monkeypatch.setattr(panels, "_textured_cores", lambda *a: False)
    assert panels.classify(img) == "text"


def test_a_dot_blot_is_kept_by_its_soft_edges(monkeypatch):
    img = _dot_blot(5, r=5, sd=0.5, pitch=20)
    assert _before(img, monkeypatch) in PICTURES and panels.classify(img) in PICTURES
    monkeypatch.setattr(panels, "LABEL_SOFT", 1e9)
    assert panels.classify(img) == "text"


@pytest.mark.parametrize("seed", [0, 1, 4, 8])
def test_a_transwell_on_a_clipped_white_membrane_is_kept_for_lack_of_a_straight_line(seed, monkeypatch):
    """Mostly exact white, few tones, little noise: only the missing axis or rule tells it from a rendered page."""
    img = _transwell(seed)
    assert _before(img, monkeypatch) in PICTURES and panels.classify(img) in PICTURES
    monkeypatch.setattr(panels, "_straight_run", lambda *a: True)
    assert panels.classify(img) == "chart"
