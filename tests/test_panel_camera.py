"""Panels the chart rules would skip are kept as pictures when they carry a camera's look (no exactly-white page),
cut-off pieces of plots stay charts, and findings that rest on such a rescued panel are reported at medium at most."""
from __future__ import annotations

from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pytest

from paperinspector import panels, pipeline, synth
from paperinspector.models import Box, Figure, Finding, Location, Panel, Paper


def _fluorescence(seed: int) -> np.ndarray:
    """A few smooth nuclei on a black field: 'a handful of flat tones' to the chart rules."""
    rng = np.random.default_rng(seed)
    img = np.zeros((220, 300, 3), np.float32)
    for _ in range(7):
        c = (int(rng.uniform(25, 275)), int(rng.uniform(25, 195)))
        cv2.ellipse(img, c, (int(rng.uniform(8, 13)), int(rng.uniform(6, 10))), float(rng.uniform(0, 180)), 0, 360,
                    (220, 30, 10), -1, cv2.LINE_AA)
    return np.clip(cv2.GaussianBlur(img, (0, 0), 1.2), 0, 255).astype(np.uint8)


def _light_blot(seed: int, page: int = 244) -> np.ndarray:
    """Dark bands on an even light-grey membrane: 'line art' to the chart rules, unless the page is exactly white."""
    rng = np.random.default_rng(seed)
    g = np.full((90, 420), page, np.float32)
    for k in range(6):
        cv2.ellipse(g, (35 + 65 * k, 45), (24, 7), 0, 0, 360, float(rng.uniform(30, 80)), -1, cv2.LINE_AA)
    g = cv2.GaussianBlur(g, (0, 0), 2.0) + rng.normal(0, 0.6, g.shape)
    if page >= 254:
        g[g > 250] = 255                              # rendered onto an exactly white page
    return cv2.cvtColor(np.clip(g, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def _old(img: np.ndarray) -> str:
    h, w = img.shape[:2]
    return panels._classify(panels.stats(img), h, w, False)


@pytest.mark.parametrize("seed", range(3))
def test_a_fluorescence_field_is_kept_as_a_picture(seed):
    img = _fluorescence(seed)
    assert _old(img) == "chart"
    assert panels.classify_detail(img) == ("micrograph", True)


@pytest.mark.parametrize("seed", range(3))
def test_a_blot_on_a_light_membrane_is_kept_as_a_picture(seed):
    img = _light_blot(seed)
    assert _old(img) == "chart"
    assert panels.classify_detail(img) == ("blot", True)


def test_the_same_drawing_on_an_exactly_white_page_stays_a_chart():
    img = _light_blot(0, page=255)
    assert panels.classify_detail(img) == ("chart", False)
    for seed in range(4):
        assert panels.classify_detail(synth.chart(np.random.default_rng(seed)))[0] == "chart"


def test_cut_off_pieces_of_plots_stay_charts():
    rng = np.random.default_rng(1)
    sliver = np.clip(np.full((300, 60, 3), 30.0) + rng.normal(0, 3, (300, 60, 3)), 0, 255).astype(np.uint8)
    sliver[:40] = 160                                 # the top of a dark bar against a grey plot area
    assert _old(sliver) == "chart" and panels.classify_detail(sliver)[0] == "chart"
    with mock.patch.object(panels, "_camera", lambda crop, s, h, w: s["pure_white"] < panels.CAMERA_WHITE):
        assert panels.classify_detail(sliver)[1]      # only its tall thin shape keeps it a chart
    hatched = np.full((120, 200, 3), 200, np.uint8)
    for k in range(-200, 400, 10):
        cv2.line(hatched, (k, 0), (k + 120, 120), (60, 60, 60), 3)
    assert _old(hatched) == "chart" and panels.classify_detail(hatched)[0] == "chart"
    from paperinspector import imgutil
    with mock.patch.object(imgutil, "periodicity", lambda g: 0.0):
        assert panels.classify_detail(hatched)[1]     # only the repeating hatch keeps it a chart


def test_a_rescued_panel_is_saved_in_the_report_only_when_set():
    p = Panel("F1.a", "F1", Box(0, 0, 10, 10), "blot", rescued=True)
    q = Panel("F1.b", "F1", Box(0, 0, 10, 10), "blot")
    assert p.public()["rescued"] is True and "rescued" not in q.public()


@pytest.mark.parametrize("sev,after,sentence", [("critical", "medium", True), ("high", "medium", True),
                                                 ("medium", "medium", False), ("low", "low", False),
                                                 ("info", "info", False)])
def test_findings_on_a_rescued_panel_are_kept_at_medium(sev, after, sentence):
    rescued = Panel("F2.a", "F2", Box(0, 0, 10, 10), "blot", rescued=True)
    plain = Panel("F2.b", "F2", Box(0, 0, 10, 10), "blot")
    on = Finding("image.duplicate", sev, "t", "Two panels match.", 0.9,
                 [Location(figure="F2", panel="F2.a"), Location(figure="F2", panel="F2.b")])
    off = Finding("image.clone", "high", "t", "A region repeats.", 0.8, [Location(figure="F2", panel="F2.b")])
    text = Finding("text.chatbot", "high", "t", "d", 0.8, [Location(figure="F2", panel="F2.a")])
    pipeline._cap_rescued([on, off, text], [rescued, plain])
    assert on.severity == after and on.data["rescued_panel"]
    assert ("first read F2.a as a chart" in on.detail) is sentence      # said only when it lowered the finding
    assert off.severity == "high" and text.severity == "high"


# each guard against cut-off pieces of plots, with a picture-free panel that only that guard keeps a chart
def _guard_cases():
    rng = np.random.default_rng(2)
    flat = np.full((120, 300, 3), 236, np.uint8)
    cv2.rectangle(flat, (10, 10), (140, 110), (120, 120, 120), -1)
    cv2.rectangle(flat, (160, 20), (290, 110), (80, 80, 80), -1)
    small = np.full((60, 120, 3), (40, 120, 200), np.float32)
    small[:, 60:] += rng.normal(0, 6, (60, 60, 3))
    rng = np.random.default_rng(3)
    page = np.full((120, 300, 3), 240, np.float32)
    for cx in (60, 150, 240):
        cv2.circle(page, (cx, 60), 35, (30, 90, 200), -1)
    blobs = page[:, :, 0] < 200
    page[blobs] += rng.normal(0, 8, (int(blobs.sum()), 3))
    rng = np.random.default_rng(0)
    noisy_right = np.where(np.arange(160)[None, :, None] < 80, 0, rng.normal(0, 3, (200, 160, 3)))
    half = np.full((200, 160, 3), 70.0) + noisy_right
    margin = _light_blot(1)
    margin[:, :25] = 255
    u8 = lambda a: np.clip(a, 0, 255).astype(np.uint8)    # noqa: E731
    return {"flat colour fills": (flat, mock.patch.object(panels, "CAMERA_FLAT", 1.01)),
            "a small coloured piece": (u8(small), mock.patch.object(panels, "_camera", _camera_without("small"))),
            "coloured fills with no camera noise": (u8(page),
                                                    mock.patch.object(panels, "_camera", _camera_without("noise"))),
            "a third of it exactly flat": (u8(half), mock.patch.object(panels, "_camera", _camera_without("exact"))),
            "some exactly white page": (margin, mock.patch.object(panels, "CAMERA_WHITE", 0.2))}


def _camera_without(guard: str):
    """panels._camera with one guard switched off."""
    from paperinspector.imgutil import gray, periodicity

    def cam(crop, s, h, w):
        if s["pure_white"] >= panels.CAMERA_WHITE or s["flat_color"] >= panels.CAMERA_FLAT or h > 4 * w:
            return False
        if guard != "small" and s["sat"] > 0.12 and h * w < 10000:
            return False
        if guard != "noise" and s["sat"] > 0.12 and s["noise"] == 0 and s["dark"] < 0.45:
            return False
        if guard != "exact" and w < 2 * h and s["flat_exact"] > 0.32:
            return False
        return periodicity(gray(crop)) <= 0.45
    return cam


@pytest.mark.parametrize("guard", ["flat colour fills", "a small coloured piece", "coloured fills with no camera noise",
                                   "a third of it exactly flat", "some exactly white page"])
def test_each_guard_keeps_its_kind_of_plot_piece_a_chart(guard):
    img, without = _guard_cases()[guard]
    assert _old(img) == "chart"
    assert panels.classify_detail(img) == ("chart", False)
    with without:
        assert panels.classify_detail(img)[1]             # the guard is what keeps it out


def test_a_coloured_fluorescence_field_is_still_a_picture():
    """Noise-free coloured fills are plot pieces, except on a dark field: fluorescence."""
    rng = np.random.default_rng(4)
    img = np.zeros((200, 260, 3), np.float32)
    for _ in range(14):
        c = (int(rng.uniform(20, 240)), int(rng.uniform(20, 180)))
        cv2.ellipse(img, c, (int(rng.uniform(10, 16)), int(rng.uniform(8, 13))), float(rng.uniform(0, 180)), 0, 360,
                    (230, 40, 20), -1, cv2.LINE_AA)
    img = np.clip(cv2.GaussianBlur(img, (0, 0), 1.2), 0, 255).astype(np.uint8)
    s = panels.stats(img)
    assert s["sat"] > 0.12 and s["noise"] == 0 and s["dark"] > 0.45
    assert panels.classify_detail(img) == ("micrograph", True)


def test_an_identical_copy_of_a_rescued_panel_is_still_caught(tmp_path):
    """Smooth rescued pictures can be too plain for the keypoint comparison; the exact-copy check still sees them."""
    img = _light_blot(0)
    canvas = np.vstack([img, np.full((20, 420, 3), 255, np.uint8), img])
    fig = Figure("F1", "Figure 1", 1, Box(0, 0, 420, 200), "", canvas)
    for k, y in enumerate((0, 110)):
        kind, rescued = panels.classify_detail(img)
        fig.panels.append(Panel(f"F1.{'ab'[k]}", "F1", Box(0, y, 420, 90), kind, img.copy(), rescued=rescued))
    found = pipeline._image_findings(Paper(source="t", figures=[fig]), tmp_path, lambda *a, **k: None)
    pipeline._cap_rescued(found, fig.panels)
    same = [f for f in found if f.check in ("image.duplicate", "image.duplicate_chart")]
    assert len(same) == 1 and same[0].severity == "medium" and "same picture" in same[0].title


def test_a_rescued_panel_is_compared_as_a_picture():
    from paperinspector import imgdup
    img = _fluorescence(3)
    kind, rescued = panels.classify_detail(img)
    assert rescued
    assert imgdup.features(Panel("F1.a", "F1", Box(0, 0, 300, 220), kind, img, rescued=True)) is not None
    assert imgdup.features(Panel("F1.a", "F1", Box(0, 0, 300, 220), "chart", img)) is None


def test_a_scan_marks_rescued_panels_and_keeps_their_findings_at_medium(tmp_path):
    """End to end: segment() stores the flag, report.json carries it, and the scan caps what rests on such panels
    (here every picture of the demo paper is treated as rescued)."""
    import json

    from paperinspector import synth as _synth

    def all_rescued(crop, line_art=False):
        kind, _ = real(crop, line_art)
        return kind, kind in ("blot", "micrograph", "photo")
    real = panels.classify_detail
    pdf = tmp_path / "demo.pdf"
    _synth.to_pdf_file(_synth.demo_paper(), pdf)
    with mock.patch.object(panels, "classify_detail", all_rescued):
        r = pipeline.scan(pdf)
    report = json.loads((Path(pipeline.RUNS) / r["id"] / "report.json").read_text())
    rescued = {p["id"] for f in report["figures"] for p in f["panels"] if p.get("rescued")}
    assert rescued
    image = [f for f in report["findings"] if f["check"].startswith("image.")
             and any(l.get("panel") in rescued for l in f["locations"])]
    assert image and all(f["severity"] not in ("critical", "high") for f in image)
