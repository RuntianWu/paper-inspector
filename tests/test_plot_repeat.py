"""Two flow-cytometry plots drawn on one template - the same axes, gates and labels, other events - match in the
duplicate check through the template; the rule in plotrepeat.py recognises them because their scattered events do
not coincide, and the scan reports them at medium with the reason.  A re-used plot keeps its events, however it was
retyped, re-gated, thinned, recoloured or resampled, and is not recognised.  Each test that tells a copy from a
template repeat, and each test of what counts as one plot that matters on the dev bench, decides a case of its own
here: switching it off gets that case wrong."""
from __future__ import annotations

from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

from paperinspector import imgdup, lookalike, pipeline, plotrepeat, synth
from paperinspector.models import Box, Figure, Paper, Panel

FONT = cv2.FONT_HERSHEY_SIMPLEX
PCT = ["2.4", "11.8", "71.3", "14.5"]


def _events(seed, n=6000):
    """One sample of four populations: another seed is a replicate sample (the same populations, other events)."""
    rng = np.random.default_rng(seed)
    parts = [rng.multivariate_normal([0.25, 0.2], [[.0025, .0012], [.0012, .0025]], int(.6 * n)),
             rng.multivariate_normal([0.7, 0.2], [[.0036, 0], [0, .0025]], int(.12 * n)),
             rng.multivariate_normal([0.68, 0.72], [[.005, .001], [.001, .0025]], int(.12 * n)),
             rng.uniform(0, 1, (int(.16 * n), 2))]
    return np.clip(np.vstack(parts), 0, .999)


def _plot(ev, title="Control", pct=None, gates=(0.45, 0.45), shift=(0.0, 0.0), size=(300, 280), scale=0.5, q=90,
          colour=(0, 0, 0), dark=False, pad=8, gate_lines=True):
    """A dot plot with frame, quadrant gates, decade ticks, axis title, plot title and quadrant percentages, drawn at
    2x and put on the page at `scale`, then JPEG'd.  shift: the events moved against the template (share of the axis);
    dark: a black plot area reaching `pad` px past the frame, with white lines and green events."""
    pw, ph = size
    ml, mb, mt, mr = 64, 52, 40, 12
    W, H = ml + pw + mr, mt + ph + mb
    x0, y0, x1, y1 = ml, mt, ml + pw, mt + ph
    img = np.full((H, W, 3), 255, np.uint8)
    line = (255, 255, 255) if dark else (0, 0, 0)
    if dark:
        img[y0 - pad:y1 + pad, x0 - pad:x1 + pad] = 0
        colour = (60, 230, 60)
    e = ev + np.asarray(shift)
    px = np.floor(x0 + 1 + e[:, 0] * (pw - 2)).astype(int)
    py = np.floor(y1 - 1 - e[:, 1] * (ph - 2)).astype(int)
    ok = (px > x0) & (px < x1 - 1) & (py > y0) & (py < y1 - 1)
    img[py[ok], px[ok]] = colour
    cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), line, 2)
    gx, gy = int(x0 + 1 + gates[0] * (pw - 2)), int(y1 - 1 - gates[1] * (ph - 2))
    if gate_lines:
        cv2.line(img, (gx, y0), (gx, y1 - 1), line, 1)
        cv2.line(img, (x0, gy), (x1 - 1, gy), line, 1)
    for k in range(6):
        tx, ty = int(x0 + k / 5 * (pw - 1)), int(y1 - 1 - k / 5 * (ph - 1))
        cv2.line(img, (tx, y1), (tx, y1 + 6), (0, 0, 0), 1)
        cv2.line(img, (x0 - 6, ty), (x0, ty), (0, 0, 0), 1)
        for s, org, fs in (("10", (tx - 9, y1 + 22), 0.4), (str(k), (tx + 9, y1 + 14), 0.28),
                           ("10", (x0 - 34, ty + 6), 0.4), (str(k), (x0 - 16, ty - 2), 0.28)):
            cv2.putText(img, s, org, FONT, fs, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, "Annexin V-FITC", (x0 + pw // 2 - 50, y1 + 44), FONT, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, title, (x0 + pw // 2 - 30, y0 - 12), FONT, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    if pct is None:
        lo_x, lo_y = ev[:, 0] < gates[0], ev[:, 1] < gates[1]
        pct = [f"{100 * v.mean():.1f}" if len(v) else "nan"           # an empty template: the labels still drawn
               for v in (lo_x & ~lo_y, ~lo_x & ~lo_y, lo_x & lo_y, ~lo_x & lo_y)]
    for (fx, fy), s in zip(((0.03, 0.08), (0.78, 0.08), (0.03, 0.96), (0.78, 0.96)), pct):
        cv2.putText(img, s + "%", (int(x0 + fx * pw), int(y0 + fy * ph)), FONT, 0.4, line, 1, cv2.LINE_AA)
    out = cv2.resize(img, (int(round(W * scale)), int(round(H * scale))), interpolation=cv2.INTER_AREA)
    return synth.jpeg(out, q) if q else out


def _row(cells, gap=6):
    out = np.full((max(c.shape[0] for c in cells), sum(c.shape[1] for c in cells) + gap * (len(cells) - 1), 3), 255,
                  np.uint8)
    x = 0
    for c in cells:
        out[:c.shape[0], x:x + c.shape[1]] = c
        x += c.shape[1] + gap
    return out


def _grid(cells, gap=6):
    return np.vstack([_row(cells[:2], gap), np.full((gap, 2 * cells[0].shape[1] + gap, 3), 255, np.uint8),
                      _row(cells[2:], gap)])


def _match(a, b):
    """The duplicate check's match of two panels (None if it finds none)."""
    fs = [imgdup.features(Panel(f"F1.{k}", "F1", Box(0, 0, x.shape[1], x.shape[0]), "micrograph", x))
          for k, x in (("a", a), ("b", b))]
    ms = imgdup.find([f for f in fs if f is not None]) if all(f is not None for f in fs) else []
    return ms[0] if ms else None


def _layout_match(a, b):
    """A match whose keypoint map is the identity: the one the shared layout of two panels gives."""
    return NS(a=NS(panel=NS(image=a, text_mask=None)), b=NS(panel=NS(image=b, text_mask=None)),
              M=np.float64([[1, 0, 0], [0, 1, 0]]), flip=False, geo=None)


def _measure(m):
    return plotrepeat.measure(m.a.panel.image, m.b.panel.image, None, None, m.M, m.flip, m.geo)


# ------------------------------------------------------------------------------------------------ the two sides
@pytest.mark.parametrize("seed", range(4))
def test_two_samples_drawn_on_one_template_are_recognised(seed):
    m = _match(_plot(_events(10 + seed)), _plot(_events(50 + seed)))
    assert m is not None and m.ncc_dog >= 0.6                    # the duplicate check calls it the same image
    assert plotrepeat.template_repeat(m)
    assert lookalike.dup_reason(m) == "plot"


COPIES = {
    "retyped": lambda ev: _plot(ev, "siRNA#1", pct=PCT),
    "re-gated": lambda ev: _plot(ev, "siRNA#1", gates=(0.52, 0.38)),
    "half the events": lambda ev: _plot(ev[np.random.default_rng(1).random(len(ev)) < 0.5], "KO"),
    "a cloud added": lambda ev: _plot(np.vstack([ev, np.clip(np.random.default_rng(2).normal([.75, .8], .04, (800, 2)),
                                                             0, .999)]), "LPS"),
    "recoloured": lambda ev: _plot(ev, "WT", colour=(200, 30, 0)),
    "down-scaled, JPEG": lambda ev: _plot(ev, "PBS", scale=0.4, q=70),
}


@pytest.mark.parametrize("how", COPIES)
@pytest.mark.parametrize("seed", range(2))
def test_a_reused_plot_is_not_taken_for_a_template_repeat(how, seed, monkeypatch):
    ev = _events(10 + seed)
    m = _match(_plot(ev), COPIES[how](ev))
    assert m is not None
    assert not plotrepeat.template_repeat(m) and lookalike.dup_reason(m) is None
    monkeypatch.setattr(plotrepeat, "Z_NEAR", 1e9)               # its events coinciding is what keeps it
    monkeypatch.setattr(plotrepeat, "Z_FAR", 1e9)
    assert plotrepeat.template_repeat(m)


@pytest.mark.parametrize("seed", range(3))
def test_events_moved_against_the_template_are_found_at_their_offset(seed, monkeypatch):
    """A copy whose events were pasted a few pixels off into the same template: near the map nothing coincides, at the
    events' own offset nearly everything does."""
    ev = _events(10 + seed)
    m = _match(_plot(ev), _plot(ev, "siRNA#1", shift=(0.05, 0.04)))
    r = _measure(m)
    assert r["z_near"] < plotrepeat.Z_NEAR <= plotrepeat.Z_FAR < r["z_far"]
    assert not plotrepeat.template_repeat(m)
    monkeypatch.setattr(plotrepeat, "Z_FAR", 1e9)
    assert plotrepeat.template_repeat(m)


@pytest.mark.parametrize("seed", range(2))
def test_a_faint_copy_is_kept_by_the_test_near_the_map(seed, monkeypatch):
    """A fifth of the events shown again, down-scaled and JPEG'd: fewer coincide, but still more than chance at the
    map (the weakest real copies on the dev halves score 5.6-5.8)."""
    ev = _events(10 + seed)
    m = _match(_plot(ev), _plot(ev[np.random.default_rng(seed).random(len(ev)) < 0.2], "KO", scale=0.4, q=70))
    r = _measure(m)
    assert plotrepeat.Z_NEAR <= r["z_near"] and r["z_far"] < plotrepeat.Z_FAR
    assert not plotrepeat.template_repeat(m)
    monkeypatch.setattr(plotrepeat, "Z_NEAR", 1e9)
    assert plotrepeat.template_repeat(m)


@pytest.mark.parametrize("seed", range(2))
def test_a_faint_copy_is_found_when_the_map_is_a_little_off(seed, monkeypatch):
    """The keypoint map of a real match can be a pixel or two off the events; the near test looks NEAR px around it."""
    ev = _events(10 + seed)
    m = _match(_plot(ev), _plot(ev[np.random.default_rng(seed).random(len(ev)) < 0.2], "KO", scale=0.4, q=70))
    m.M = m.M.copy()
    m.M[:, 2] += 2.0
    assert not plotrepeat.template_repeat(m)
    monkeypatch.setattr(plotrepeat, "NEAR", 0)
    assert plotrepeat.template_repeat(m)


# ------------------------------------------------------------------------------------------------ the parts
def test_printed_marks_are_not_counted_as_events(monkeypatch):
    """Identical quadrant labels on a sparse plot: their glyph pieces coincide like events and would hide that the
    events differ."""
    q = [f"Q{i + 1} {p}" for i, p in enumerate(PCT)]
    m = _match(_plot(_events(10, n=1500), pct=q), _plot(_events(50, n=1500), pct=q))
    assert plotrepeat.template_repeat(m)
    monkeypatch.setattr(plotrepeat, "MARK_AREA", 10 ** 9)
    monkeypatch.setattr(plotrepeat, "MARK_EXT", 10 ** 9)
    assert not plotrepeat.template_repeat(m)


@pytest.mark.parametrize("seed", range(2))
def test_a_row_of_plots_gets_no_verdict(seed, monkeypatch):
    """When the keypoint map is the layout's, a plot copied into another cell lies a whole cell off, outside the
    search; the frame lines spanning only one cell tell that the panel holds several plots."""
    size = (420, 300)
    a = _row([_plot(_events(10 + seed), size=size), _plot(_events(200 + seed), "siNC", size=size)])
    b = _row([_plot(_events(300 + seed), size=size), _plot(_events(10 + seed), "siNC", size=size)])
    m = _layout_match(a, b)
    assert _measure(m) is None and not plotrepeat.template_repeat(m)
    monkeypatch.setattr(plotrepeat, "SPAN", 0.0)
    assert plotrepeat.template_repeat(m)


@pytest.mark.parametrize("seed", range(2))
def test_a_grid_of_dark_plots_gets_no_verdict(seed, monkeypatch):
    """On a dark page the white margins between the plots run across the whole panel like frame lines; the separate
    dark plot areas tell that it holds several plots."""
    size, t = (420, 380), ["Control", "siNC", "siRNA#1", "KO"]
    a = _grid([_plot(_events(10 + seed if j == 0 else 200 + 10 * seed + j), t[j], size=size, dark=True, pad=4)
               for j in range(4)])
    b = _grid([_plot(_events(300 + 10 * seed + j), t[j], size=size, dark=True, pad=4) for j in range(3)] +
              [_plot(_events(10 + seed), t[3], size=size, dark=True, pad=4)])
    m = _layout_match(a, b)
    assert not plotrepeat.template_repeat(m)
    monkeypatch.setattr(plotrepeat, "CELL", 1.0)
    assert plotrepeat.template_repeat(m)


def test_a_single_dark_plot_is_judged():
    m = _match(_plot(_events(10), dark=True), _plot(_events(50), dark=True))
    assert plotrepeat.template_repeat(m)


def test_too_few_events_give_no_verdict(monkeypatch):
    m = _match(_plot(_events(10, n=60)), _plot(_events(50, n=60)))
    assert m is not None
    r = _measure(m)
    assert not r["judged"] and r["n"] < plotrepeat.N_MIN and not plotrepeat.template_repeat(m)


def test_pictures_and_mirrored_pairs_get_no_verdict():
    img = synth.jpeg(synth.fluorescence(np.random.default_rng(3)), 85)
    m = _match(img, img.copy())
    assert m is not None and _measure(m) is None and not plotrepeat.template_repeat(m)
    a, b = _plot(_events(10)), _plot(_events(50))
    assert plotrepeat.measure(a, b, None, None, np.float64([[1, 0, 0], [0, 1, 0]]), True) is None


def test_a_plot_without_a_gate_line_is_not_judged(monkeypatch):
    """A frame alone is any chart or framed picture; the gate (or second axis) inside it is what makes it a flow plot
    (without this test, three non-flow pairs on the dev halves are judged)."""
    img = _plot(_events(10), gate_lines=False)
    assert plotrepeat.plot_view(img) is None
    monkeypatch.setattr(plotrepeat, "INNER", 0.0)
    assert plotrepeat.plot_view(img) is not None


def _framed(img):
    img = img.copy()
    h, w = img.shape[:2]
    cv2.rectangle(img, (10, 10), (w - 11, h - 11), (0, 0, 0), 2)
    cv2.line(img, (w // 2, 10), (w // 2, h - 11), (0, 0, 0), 1)
    cv2.line(img, (10, h // 2), (w - 11, h // 2), (0, 0, 0), 1)
    return img


@pytest.mark.parametrize("make", [synth.phase_contrast, synth.photo])
@pytest.mark.parametrize("seed", range(2))
def test_a_copied_picture_in_a_frame_with_crosshairs_is_kept(make, seed):
    """Such a picture passes for a plot, but its copy keeps its fine maxima where they were."""
    base = _framed(make(np.random.default_rng(seed)))
    m = _match(synth.jpeg(base, 85), synth.jpeg(base, 70))
    r = _measure(m)
    assert r is not None and r["judged"] and r["z_near"] > 2 * plotrepeat.Z_NEAR
    assert not plotrepeat.template_repeat(m)


def test_a_failing_rule_leaves_the_pair_alone(monkeypatch):
    m = _match(_plot(_events(10)), _plot(_events(50)))

    def broken(*a, **k):
        raise RuntimeError("rule failed")
    monkeypatch.setattr(plotrepeat, "measure", broken)
    assert not plotrepeat.template_repeat(m) and lookalike.dup_reason(m) is None


# ------------------------------------------------------------------------------------------------ the scan
def _scan(tmp_path, a, b):
    h, w = max(a.shape[0], b.shape[0]), a.shape[1] + b.shape[1] + 20
    canvas = np.full((h, w, 3), 255, np.uint8)
    canvas[:a.shape[0], :a.shape[1]] = a
    canvas[:b.shape[0], a.shape[1] + 20:] = b
    fig = Figure("F1", "Figure 1", 1, Box(0, 0, w, h), "", canvas)
    fig.panels += [Panel("F1.a", "F1", Box(0, 0, a.shape[1], a.shape[0]), "micrograph", a.copy()),
                   Panel("F1.b", "F1", Box(a.shape[1] + 20, 0, b.shape[1], b.shape[0]), "micrograph", b.copy())]
    fs = pipeline._image_findings(Paper(source="t", figures=[fig]), tmp_path, lambda *a, **k: None)
    return [f for f in fs if f.check == "image.duplicate"]


def test_the_scan_reports_a_template_repeat_at_medium_with_the_reason(tmp_path):
    fs = _scan(tmp_path, _plot(_events(11)), _plot(_events(51)))
    assert len(fs) == 1 and fs[0].severity == "medium"
    assert fs[0].data["lookalike"] == "plot" and lookalike.PAIR_NOTE["plot"] in fs[0].detail


def test_the_scan_keeps_a_reused_plot_at_full_severity(tmp_path):
    ev = _events(11)
    fs = _scan(tmp_path, _plot(ev), _plot(ev, "siRNA#1", pct=PCT))
    assert len(fs) == 1 and fs[0].severity in ("high", "critical") and "lookalike" not in fs[0].data


def test_a_magnified_template_repeat_gives_its_reason(tmp_path):
    """Two samples on one template shown at different sizes are reported as a possible magnified view, and the report
    still says why the pair may be innocent."""
    fs = _scan(tmp_path, _plot(_events(11), scale=0.5), _plot(_events(51), scale=0.7))
    assert len(fs) == 1 and fs[0].severity == "medium" and "magnified" in fs[0].title
    assert fs[0].data["lookalike"] == "plot" and lookalike.PAIR_NOTE["plot"] in fs[0].detail


# ------------------------------------------------------------------------------------------------ flat-topped events
# Square markers and dots enlarged by nearest-neighbour resampling (a PDF renderer shows a 75 dpi figure at 150 dpi
# with 2x2 blocks): several 3x3 maxima per flat top, chosen by the JPEG noise, and the crowd test then dropped
# exactly the real events of a copy; 4-5 px squares were taken for printed marks.
def _squares(ev, k, size=(300, 280), grey=0):
    """The test template at page scale with each event drawn as a k x k square (black, or `grey`)."""
    pw, ph = size
    img = _plot(ev[:0], "Control", size=size, scale=1.0, q=None)
    x0, y0, x1, y1 = 64, 40, 64 + pw, 40 + ph
    px = np.floor(x0 + 1 + ev[:, 0] * (pw - 2)).astype(int)
    py = np.floor(y1 - 1 - ev[:, 1] * (ph - 2)).astype(int)
    ok = (px > x0 + 2) & (px < x1 - 2 - k) & (py > y0 + 2) & (py < y1 - 2 - k)
    for dx in range(k):
        for dy in range(k):
            img[py[ok] + dy, px[ok] + dx] = grey
    return img


def _nearest(img, f):
    return cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_NEAREST)


def _kept_by_its_events(m, monkeypatch):
    """Not a template repeat, and only because its events coincide."""
    r = _measure(m)
    assert r["judged"] and r["z_near"] >= 2 * plotrepeat.Z_NEAR
    assert not plotrepeat.template_repeat(m) and lookalike.dup_reason(m) is None
    monkeypatch.setattr(plotrepeat, "Z_NEAR", 1e9)
    monkeypatch.setattr(plotrepeat, "Z_FAR", 1e9)
    assert plotrepeat.template_repeat(m)


@pytest.mark.parametrize("q", [None, 90])
@pytest.mark.parametrize("k", [2, 3, 4, 5])
def test_each_square_marker_gives_one_dot_at_its_centre(k, q):
    rng = np.random.default_rng(k)
    gx, gy = np.meshgrid(np.arange(90, 340, 24), np.arange(60, 300, 24))   # well apart, off the gate lines
    cx, cy = gx.ravel() + rng.integers(0, 3, gx.size), gy.ravel() + rng.integers(0, 3, gx.size)
    keep = (np.abs(cx - 199) > 10) & (np.abs(cy - 194) > 10)
    cx, cy = cx[keep], cy[keep]
    img = _plot(np.zeros((0, 2)), "Control", size=(300, 280), scale=1.0, q=None)
    for x, y in zip(cx, cy):
        img[y:y + k, x:x + k] = 0
    v = plotrepeat.plot_view(synth.jpeg(img, q) if q else img)
    centre = np.stack([cx + (k - 1) / 2, cy + (k - 1) / 2], 1)
    near = np.hypot(*(v["pts"][:, None, :] - centre[None]).transpose(2, 0, 1)) <= k / 2 + 0.75
    assert (near.sum(axis=0) == 1).mean() >= 0.95                  # one dot per marker ...
    d = np.hypot(*(v["pts"][near.any(axis=1)][:, None] - centre[None]).transpose(2, 0, 1)).min(axis=1)
    assert np.median(d) <= 0.75                                     # ... at its centre


@pytest.mark.parametrize("k,n,seed,qa,qb", [(3, 400, 12, 90, 75), (3, 800, 109, 90, 75), (4, 800, 105, 85, 70),
                                             (5, 800, 102, 85, 70)])
def test_a_copy_drawn_with_square_markers_is_kept(k, n, seed, qa, qb, monkeypatch):
    """One raster, two JPEG encodes: the noise picks other maxima on each flat top."""
    base = _squares(_events(seed, n=n), k)
    m = _match(synth.jpeg(base, qa), synth.jpeg(base, qb))
    assert m is not None
    _kept_by_its_events(m, monkeypatch)


@pytest.mark.parametrize("f,n,seed,qa,qb", [(2, 1500, 15, 95, 80), (2, 6000, 11, 95, 80), (2.08, 1500, 12, 95, 80)])
def test_a_copy_enlarged_by_nearest_neighbour_is_kept(f, n, seed, qa, qb, monkeypatch):
    """Both panels JPEG'd and then shown 2x (75 dpi at 150) or 2.08x (72 dpi), retyped: each event a flat block."""
    ev = _events(seed, n=n)
    m = _match(_nearest(_plot(ev, q=qa), f), _nearest(_plot(ev, "siRNA#1", q=qb), f))
    assert m is not None
    _kept_by_its_events(m, monkeypatch)


def test_the_scan_keeps_a_square_marker_copy_at_full_severity(tmp_path):
    base = _squares(_events(12, n=400), 3)
    fs = _scan(tmp_path, synth.jpeg(base, 90), synth.jpeg(base, 75))
    assert len(fs) == 1 and fs[0].severity in ("high", "critical") and "lookalike" not in fs[0].data


@pytest.mark.parametrize("k,n,s,qa,qb", [(3, 400, 5, 90, 75), (4, 400, 0, 90, 75), (4, 800, 3, 90, 75),
                                         (5, 400, 4, 90, 75), (5, 800, 2, 90, 75)])
def test_two_samples_drawn_with_square_markers_on_one_template_are_recognised(k, n, s, qa, qb):
    m = _match(synth.jpeg(_squares(_events(100 + s, n=n), k), qa),
                 synth.jpeg(_squares(_events(500 + s, n=n), k), qb))
    assert m is not None
    r = _measure(m)
    assert r["judged"] and plotrepeat.template_repeat(m) and lookalike.dup_reason(m) == "plot"


def test_two_samples_drawn_with_grey_squares_are_recognised():
    """Grey 5 px squares, one plot shown at 85% in another figure: each square is one event (a solid block), not a
    printed mark, so the pair is judged on its events."""
    m = _match(_jpeg_in_figure(_squares(_events(22, n=800), 5, grey=200), 90, (0, 0)),
               _jpeg_in_figure(_shown_at(_squares(_events(422, n=800), 5, grey=200), 0.85), 75, (3, 5)))
    assert m is not None and plotrepeat.template_repeat(m)


def test_two_samples_enlarged_by_nearest_neighbour_are_recognised():
    m = _match(_nearest(_plot(_events(15, n=1500), q=90), 2), _nearest(_plot(_events(55, n=1500), q=75), 2))
    assert m is not None and plotrepeat.template_repeat(m)


# ------------------------------------------------------------------------------------------------ larger markers
# Events drawn larger than a dot (anti-aliased discs, plus signs, small diamonds) and a copy shown at 85% in another
# figure: each marker is a printed mark by size, so without counting a compact mark that holds one event top as one
# event the panels are judged on the JPEG ringing between the markers, and a real copy can be lowered.
MARKERS = ("disc1.5", "disc2", "plus", "diamond")


def _marker_plot(ev, marker, size=(300, 280)):
    """The test plots' template at page scale, events drawn as `marker`."""
    pw, ph = size
    img = _plot(ev[:0], "Control", size=size, scale=1.0, q=None)
    x0, y0, x1, y1 = 64, 40, 64 + pw, 40 + ph
    fx, fy = x0 + 6 + ev[:, 0] * (pw - 12), y1 - 6 - ev[:, 1] * (ph - 12)
    for x, y in zip(fx, fy):
        xi, yi = int(x), int(y)
        if marker.startswith("disc"):                  # anti-aliased filled circle at the event's sub-pixel position
            cv2.circle(img, (int(round(x * 16)), int(round(y * 16))), int(float(marker[4:]) * 16), (0, 0, 0), -1,
                       cv2.LINE_AA, 4)
        elif marker == "plus":                         # 5 px plus sign
            img[yi - 2:yi + 3, xi] = 0
            img[yi, xi - 2:xi + 3] = 0
        elif marker == "diamond":                      # 5 px filled diamond
            for d in range(-2, 3):
                img[yi + d, xi - (2 - abs(d)):xi + (2 - abs(d)) + 1] = 0
    return img


def _jpeg_in_figure(img, q, phase):
    """JPEG'd as part of a larger figure: the panel sits `phase` px from the figure's 8x8 grid."""
    big = np.full((img.shape[0] + phase[1], img.shape[1] + phase[0], 3), 255, np.uint8)
    big[phase[1]:, phase[0]:] = img
    return np.ascontiguousarray(synth.jpeg(big, q)[phase[1]:, phase[0]:])


def _shown_at(img, s):
    return cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)


@pytest.mark.parametrize("marker", MARKERS)
@pytest.mark.parametrize("seed", range(2))
def test_a_marker_plot_shown_smaller_elsewhere_is_kept_by_its_events(marker, seed, monkeypatch):
    a = _marker_plot(_events(100 + seed, n=800), marker)
    m = _match(_jpeg_in_figure(a, 90, (0, 0)), _jpeg_in_figure(_shown_at(a, 0.85), 75, (3, 5)))
    assert m is not None
    assert not plotrepeat.template_repeat(m) and lookalike.dup_reason(m) is None
    monkeypatch.setattr(plotrepeat, "Z_NEAR", 1e9)               # judged, and kept by its events coinciding
    monkeypatch.setattr(plotrepeat, "Z_FAR", 1e9)
    assert plotrepeat.template_repeat(m)


@pytest.mark.parametrize("marker", MARKERS)
def test_two_samples_drawn_with_large_markers_are_recognised(marker):
    a = _marker_plot(_events(100, n=800), marker)
    b = _marker_plot(_events(500, n=800), marker)
    m = _match(_jpeg_in_figure(a, 90, (0, 0)), _jpeg_in_figure(_shown_at(b, 0.85), 75, (3, 5)))
    assert m is not None
    assert plotrepeat.template_repeat(m) and lookalike.dup_reason(m) == "plot"


# ------------------------------------------------------------------------------------------------ measured cases
# The parts of the rule the cases above let through, each the case of a measured one: switching that part off (or
# setting the constant named) lowers a copy - the same events - to medium, or leaves two samples drawn on one
# template high.
def _kept(m, monkeypatch):
    """Judged, not a template repeat, and kept only by its events coinciding: the measure and the thresholds."""
    r, zn, zf = _measure(m), plotrepeat.Z_NEAR, plotrepeat.Z_FAR
    assert r["judged"]
    assert not plotrepeat.template_repeat(m) and lookalike.dup_reason(m) is None
    monkeypatch.setattr(plotrepeat, "Z_NEAR", 1e9)
    monkeypatch.setattr(plotrepeat, "Z_FAR", 1e9)
    assert plotrepeat.template_repeat(m)
    return r, zn, zf


def _half(ev, seed):
    return ev[np.random.default_rng(seed).random(len(ev)) < 0.5]


def _rescaled(ev, s, c):
    """The events rescaled by s about c (share of the axis) against an unchanged frame, gates and ticks."""
    return np.clip(c + (ev - c) * s, 0, .999)


def _stamped(ev, marker, s=1.0, colour=(200, 30, 0)):
    """The test plots' template at page scale s, each event drawn at its pixel size as `marker`: 'plus:<across>:
    <stroke>', 'sq:<side>' or 'ring:<radius>' (anti-aliased)."""
    pw, ph = 300, 280
    img = _plot(ev[:0], "Control", size=(pw, ph), scale=s, q=None).astype(np.float32)
    x0, y0, x1, y1 = 64 * s, 40 * s, (64 + pw) * s, (40 + ph) * s
    m = 14 * s
    fx, fy = x0 + m + ev[:, 0] * (x1 - x0 - 2 * m), y1 - m - ev[:, 1] * (y1 - y0 - 2 * m)
    kind, *a = marker.split(":")
    lay = np.zeros(img.shape[:2], np.float32)
    for x, y in zip(fx, fy):
        xi, yi = int(x), int(y)
        if kind == "plus":
            n, t = int(a[0]), int(a[1])
            c = (n - t) // 2
            lay[yi - n // 2 + c:yi - n // 2 + c + t, xi - n // 2:xi - n // 2 + n] = 1
            lay[yi - n // 2:yi - n // 2 + n, xi - n // 2 + c:xi - n // 2 + c + t] = 1
        elif kind == "sq":
            n = int(a[0])
            lay[yi:yi + n, xi:xi + n] = 1
        elif kind == "ring":
            one = np.zeros_like(lay)
            cv2.circle(one, (int(round(x * 16)), int(round(y * 16))), int(float(a[0]) * 16), 1.0, 1, cv2.LINE_AA, 4)
            lay = np.maximum(lay, one)
    out = img * (1 - lay[..., None]) + np.float32(colour) * lay[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def _redrawn(ev, marker, s):
    """A marker plot and its copy re-drawn at s (markers at their pixel size) in another figure, both JPEG'd."""
    return _match(_jpeg_in_figure(_stamped(ev, marker), 90, (0, 0)),
                  _jpeg_in_figure(_stamped(ev, marker, s=s), 75, (3, 5)))


# ------------------------------------------------------------------------------------------------ two placements
# A lone maximum is placed on its brightest pixel and at its 3x3 centroid, and the pair is judged on the more copy-like
# placement: a template repeat only when both say so.  Switched off - the centroids alone, or the brightest pixels
# alone - each placement lowers copies the other keeps.

@pytest.mark.parametrize("seed,s,c,q", [(17, 0.97, 0.5, 70), (21, 0.97, 0.0, 85)])
def test_a_copy_kept_by_its_brightest_pixels_is_kept(seed, s, c, q, monkeypatch):
    """Half the events rescaled 3% against the frame (pasted into a re-drawn template) and JPEG'd again: the events'
    brightest pixels coincide well above chance near the map, while their centroids drift a few tenths of a pixel
    more and alone would pass for a template repeat (as attack.py's axis-rescaled copies and real published panels
    shown at 80-90% or JPEG'd again did)."""
    ev = _events(seed, n=1500)
    m = _match(_plot(ev, q=90), _plot(_rescaled(_half(ev, seed), s, c), "KO", q=q))
    assert m is not None
    r, zn, zf = _kept(m, monkeypatch)
    zc, zp = r["z_centroid"], r["z_pixel"]
    assert zc[0] < zn and zc[1] < zf and zp[0] >= zn


@pytest.mark.parametrize("case", ["shown at 90%", "rescaled 3%"])
def test_a_copy_kept_by_its_centroids_is_kept(case, monkeypatch):
    """A fifth of the events shown at 90% in another figure (or half of them rescaled 3% against the frame and shown
    at 90%): each event's brightest pixel jumps by a pixel while its centroid moves a few tenths, so the copy is kept
    by the centroids; on the brightest pixels alone it would pass for a template repeat."""
    if case == "shown at 90%":
        ev = _events(18, n=1500)
        b = _plot(ev[np.random.default_rng(18).random(len(ev)) < 0.2], "KO", q=None)
        m = _match(_plot(ev, q=90), _jpeg_in_figure(_shown_at(b, 0.9), 70, (3, 5)))
    else:
        ev = _events(16, n=1500)
        m = _match(_plot(ev, q=90), _plot(_rescaled(_half(ev, 16), 1.03, 0.0), "KO", q=85, scale=0.45))
    assert m is not None
    r, zn, zf = _kept(m, monkeypatch)
    zc, zp = r["z_centroid"], r["z_pixel"]
    assert zp[0] < zn and zp[1] < zf and zc[0] >= zn


def test_the_pair_is_judged_on_the_more_copy_like_placement():
    """z_near and z_far are each the larger of the two placements'."""
    ev = _events(17, n=1500)
    m = _match(_plot(ev, q=90), _plot(_rescaled(_half(ev, 17), 0.97, 0.5), "KO", q=70))
    r = _measure(m)
    assert r["z_near"] == max(r["z_centroid"][0], r["z_pixel"][0])
    assert r["z_far"] == max(r["z_centroid"][1], r["z_pixel"][1])
    assert r["z_centroid"] != r["z_pixel"]


# ------------------------------------------------------------------------------------------------ larger markers
def test_a_copy_drawn_with_plus_signs_wider_than_a_dot_is_kept(monkeypatch):
    """Events drawn as 8-px plus signs, the copy shown at 90% in another figure: each plus sign is a compact mark
    holding one top (up to EVENT_EXT wide), so one event at its centre, and those coincide.  Taken for printed marks
    (EVENT_EXT 7, or 5), the plus signs are masked and the pair is judged on the JPEG ringing between them, which
    passes for a template repeat."""
    a = _stamped(_events(103, n=400), "plus:8:1")
    m = _match(_jpeg_in_figure(a, 90, (0, 0)), _jpeg_in_figure(_shown_at(a, 0.9), 75, (3, 5)))
    assert m is not None
    r, zn, zf = _kept(m, monkeypatch)
    assert r["z_near"] >= 4 * zn


@pytest.mark.parametrize("seed,marker,n,s", [(100, "ring:6", 1500, 0.8), (103, "ring:8", 600, 0.85)])
def test_a_ring_taken_for_an_event_keeps_the_pad_of_a_mark(seed, marker, n, s, monkeypatch):
    """Events drawn as 13-17 px rings, the copy re-drawn at 80-85% (markers at their pixel size) in another figure:
    a ring that is one event keeps MARK_PAD around it like a printed mark, so the JPEG ringing beside it - which
    differs between the two encodes - is not counted as event dots; counted, it pulls the copy under Z_NEAR in both
    placements."""
    m = _redrawn(_events(seed, n=n), marker, s)
    assert m is not None
    _kept(m, monkeypatch)


def test_an_event_top_reaches_two_pixels_not_three(monkeypatch):
    """17-px rings, the copy re-drawn at 85%: an event's top is its pixels within DOT_HALF of the strongest ink FOOT
    px around; with FOOT 3 a ring's top takes in more of its anti-aliased rim, the re-drawn rings' centroids drift,
    and the copy falls under Z_NEAR (4.23 here, 3.78 with FOOT 3: a thin margin, as in the measured case)."""
    m = _redrawn(_events(114, n=1500), "ring:8", 0.85)
    assert m is not None
    _kept(m, monkeypatch)


@pytest.mark.parametrize("seed,marker,cloud", [(4, "sq:16", 0), (2, "sq:12", 300)])
def test_a_copy_with_only_markers_wider_than_a_dot_gets_no_verdict(seed, marker, cloud):
    """Scattered 12-16 px squares (over a dense cloud of 3-px events, or alone), the copy re-drawn at 80% with the
    markers at their pixel size: each square is one event, but a re-drawn marker's centroid moves by a pixel or more,
    so events from compact marks wider than EVENT_DOT are no evidence by themselves.  Fewer than N_MIN other events:
    no verdict and the finding stays high; judged on the squares, the copy would pass for a template repeat."""
    ev = np.random.default_rng(seed).uniform(0.05, 0.95, (130, 2))
    if cloud:
        ev = np.vstack([ev, _events(seed, n=cloud)])
    m = _redrawn(ev, marker, 0.8)
    assert m is not None
    assert not plotrepeat.template_repeat(m) and lookalike.dup_reason(m) is None
    r = _measure(m)
    assert r["n"] >= plotrepeat.N_MIN > r["n_dot"] and not r["judged"]


# ------------------------------------------------------------------------------------------------ one dot per event
def test_label_glyphs_are_not_taken_for_square_markers():
    """Two samples on one template shown at 70%, the same quadrant percentages printed in both: a glyph's strokes do
    not survive an opening with a 3x3 square (BLOCK_CORE), so its square-ish pieces stay printed marks; taken for
    solid square markers they would be events at the same place in both panels and keep the pair high."""
    m = _match(_plot(_events(21, n=1500), pct=PCT, scale=0.7), _plot(_events(61, n=1500), pct=PCT, scale=0.7))
    assert m is not None
    assert plotrepeat.template_repeat(m) and lookalike.dup_reason(m) == "plot"


def test_two_samples_drawn_with_3px_squares_give_one_dot_per_square():
    """Two samples drawn with 3x3 squares on one template, JPEG'd at q90 and q75: the maxima on each square's flat top
    merge at its centroid (DOT_EXT); left apart, the JPEG noise picks among them and the pair no longer looks like
    two samples (z_near 3.5 here, 4.3 with DOT_EXT 0)."""
    m = _match(synth.jpeg(_squares(_events(104, n=800), 3), 90), synth.jpeg(_squares(_events(504, n=800), 3), 75))
    assert m is not None
    assert plotrepeat.template_repeat(m) and lookalike.dup_reason(m) == "plot"


@pytest.mark.parametrize("frac,q", [(0.1, 70), (0.15, 60)])
def test_a_copy_shown_twice_as_large_is_compared_at_the_lower_resolution(frac, q, monkeypatch):
    """A tenth of the events shown again at twice the size: brought down to the lower resolution (RESAMPLE) the events
    coincide; compared in the larger panel's pixels, TOL and the ring are half a source pixel and the copy would pass
    for a template repeat."""
    ev = _events(11)
    m = _match(_plot(ev), _plot(ev[np.random.default_rng(1).random(len(ev)) < frac], "KO", scale=1.0, q=q))
    assert m is not None
    assert not plotrepeat.template_repeat(m)
    monkeypatch.setattr(plotrepeat, "RESAMPLE", 100)
    assert plotrepeat.template_repeat(m)
