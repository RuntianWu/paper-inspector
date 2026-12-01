"""Text read inside images: a copy finding that rests on printed text is reported at medium with the reason "text",
never removed; the readers (macOS Vision through pi-textfind, or Tesseract) and how a broken reader is survived."""
import os
import stat
import sys
import textwrap
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from paperinspector import imgchecks, imgdup, imgutil, lookalike, pipeline, synth
from paperinspector.models import Box, Figure, Paper, Panel

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "tools"))
import real_score as rs  # noqa: E402

W = 200


def _labelled(tile: np.ndarray) -> np.ndarray:
    """A scale bar and its caption in the bottom-right corner, drawn the same way on every tile."""
    h, w = tile.shape[:2]
    cv2.rectangle(tile, (w - 70, h - 18), (w - 20, h - 15), (255, 255, 255), -1)
    cv2.putText(tile, "50 um", (w - 75, h - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return tile


def _label_boxes(img: np.ndarray) -> np.ndarray:
    """What a reader finds in `_strip`: the caption and bar of each tile."""
    m = np.zeros(img.shape[:2], bool)
    for x0 in range(0, img.shape[1], W + 6):
        m[W - 40:W - 10, x0 + W - 80:x0 + W - 10] = True
    return m


def _strip(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.hstack([_labelled(a.copy()), np.full((W, 6, 3), 255, np.uint8), _labelled(b.copy())])


def _clones(img, monkeypatch, tmp_path, reader):
    monkeypatch.setattr(imgutil, "ocr_mask", reader)
    fig = Figure("F1", "Figure 1", 1, Box(0, 0, img.shape[1], img.shape[0]), "", img)
    fig.panels.append(Panel("F1.a", "F1", Box(0, 0, img.shape[1], img.shape[0]), "micrograph", img))
    fs = pipeline._image_findings(Paper(source="t", figures=[fig]), tmp_path, lambda *a, **k: None)
    return [f for f in fs if f.check == "image.clone"]


def _fields(seed):
    return (synth.fluorescence(np.random.default_rng(seed), W, W),
            synth.fluorescence(np.random.default_rng(100 + seed), W, W))


def test_one_label_over_two_pictures_is_medium_with_the_reason(monkeypatch, tmp_path):
    a, b = _fields(0)
    img = _strip(a, b)
    before = _clones(img, monkeypatch, tmp_path, lambda im: None)          # no reader: as found
    assert len(before) == 1 and before[0].severity in ("high", "critical")
    after = _clones(img, monkeypatch, tmp_path, _label_boxes)
    assert len(after) == 1, "a finding that rests on text is kept, never removed"
    f = after[0]
    assert f.severity == "medium" and f.data["lookalike"] == "text"
    assert lookalike.NOTE["text"] in f.detail
    assert rs.innocent_reason(f.check, f.data) == "text" and not rs.counts(
        [f.check, f.severity, "", ["F1"], f.title, rs.innocent_reason(f.check, f.data)], "strict")


def test_a_copied_tile_that_carries_its_label_stays_strong(monkeypatch, tmp_path):
    a, _ = _fields(1)
    img = _strip(a, a)                       # the same field twice, each with the label
    fs = _clones(img, monkeypatch, tmp_path, _label_boxes)
    assert fs and fs[0].severity in ("high", "critical") and "lookalike" not in fs[0].data


def test_text_is_read_only_for_panels_a_copy_finding_rests_on(monkeypatch, tmp_path):
    seen = []

    def reader(im):
        seen.append(im.shape)
        return None
    a, b = _fields(2)
    clean = np.hstack([a, np.full((W, 6, 3), 255, np.uint8), b])     # no label, no repeat
    assert _clones(clean, monkeypatch, tmp_path, reader) == [] and seen == []


def test_text_the_pdf_mask_already_covers_adds_nothing(monkeypatch):
    img = np.zeros((40, 60, 3), np.uint8)
    pdf = np.zeros((40, 60), bool)
    pdf[5:15, 5:30] = True
    p = Panel("F1.a", "F1", Box(0, 0, 60, 40), "micrograph", img, pdf)
    monkeypatch.setattr(imgutil, "ocr_mask", lambda im: pdf.copy())
    assert pipeline._text_masked(p, {}) is None
    more = pdf.copy()
    more[30:35, 40:55] = True
    monkeypatch.setattr(imgutil, "ocr_mask", lambda im: more)
    m = pipeline._text_masked(p, {})
    assert m is not None and m[30:35, 40:55].all() and m[5:15, 5:30].all()


def test_a_reader_that_fails_leaves_the_finding_as_found(monkeypatch, tmp_path):
    def broken(im):
        raise RuntimeError("reader crashed")
    a, b = _fields(0)
    fs = _clones(_strip(a, b), monkeypatch, tmp_path, broken)
    assert len(fs) == 1 and fs[0].severity in ("high", "critical")


# ------------------------------------------------------------------ duplicates

def _pair(a, b, ma=None, mb=None):
    pa = Panel("F1.a", "F1", Box(0, 0, a.shape[1], a.shape[0]), "micrograph", a, ma)
    pb = Panel("F2.a", "F2", Box(0, 0, b.shape[1], b.shape[0]), "micrograph", b, mb)
    return SimpleNamespace(a=SimpleNamespace(panel=pa, paper=0), b=SimpleNamespace(panel=pb, paper=0))


def test_a_reused_panel_still_matches_once_its_text_is_left_out(monkeypatch):
    a, _ = _fields(3)
    a = _labelled(a)
    monkeypatch.setattr(imgutil, "ocr_mask", lambda im: _label_boxes(im))
    assert pipeline._text_only_pair(_pair(a, a.copy()), {}) is False


def test_a_pair_that_matches_only_on_text_is_text_only(monkeypatch):
    a, b = _fields(4)
    monkeypatch.setattr(imgutil, "ocr_mask", lambda im: _label_boxes(im))
    assert pipeline._text_only_pair(_pair(_labelled(a), _labelled(b)), {}) is True
    monkeypatch.setattr(imgutil, "ocr_mask", lambda im: None)
    assert pipeline._text_only_pair(_pair(_labelled(a), _labelled(b)), {}) is False   # nothing read: not judged


def test_a_pair_resting_on_text_is_reported_at_medium(monkeypatch, tmp_path):
    a, _ = _fields(5)
    fig1 = Figure("F1", "Figure 1", 1, Box(0, 0, W, W), "", a)
    fig1.panels.append(Panel("F1.a", "F1", Box(0, 0, W, W), "micrograph", a.copy()))
    fig2 = Figure("F2", "Figure 2", 2, Box(0, 0, W, W), "", a)
    fig2.panels.append(Panel("F2.a", "F2", Box(0, 0, W, W), "micrograph", a.copy()))
    paper = Paper(source="t", figures=[fig1, fig2])
    monkeypatch.setattr(pipeline, "_text_only_pair", lambda m, cache: True)
    fs = [f for f in pipeline._image_findings(paper, tmp_path, lambda *x, **k: None) if f.check == "image.duplicate"]
    assert len(fs) == 1 and fs[0].severity == "medium" and fs[0].data["lookalike"] == "text"
    assert lookalike.PAIR_NOTE["text"] in fs[0].detail


def test_a_case_scan_reports_a_cross_paper_match_on_text_at_medium(monkeypatch, tmp_path):
    """Two papers that reuse a picture: the case scan reports it; when the match rests on text, at medium."""
    pdfs = []
    for i in range(2):
        p = tmp_path / f"paper{i}.pdf"
        synth.to_pdf_file(synth.demo_paper(), p)
        pdfs.append(p)
    strong = [f for f in pipeline.scan_case(pdfs)["findings"] if f["check"] == "image.duplicate"]
    assert strong and any(f["severity"] in ("high", "critical") for f in strong)
    monkeypatch.setattr(pipeline, "_text_only_pair", lambda m, cache: True)
    weak = [f for f in pipeline.scan_case(pdfs)["findings"] if f["check"] == "image.duplicate"]
    assert len(weak) == len(strong) and all(f["severity"] in ("medium", "low", "info") for f in weak)
    assert any((f.get("data") or {}).get("lookalike") == "text" for f in weak)


def test_the_comparator_leaves_out_text_read_in_the_pixels(monkeypatch):
    seen = []
    real = imgdup.features

    def spy(p, *a):
        seen.append(None if p.text_mask is None else p.text_mask.copy())
        return real(p, *a)
    monkeypatch.setattr(imgdup, "features", spy)
    monkeypatch.setattr(imgutil, "ocr_mask", lambda im: _label_boxes(im))
    a, b = _fields(6)
    m = _pair(_labelled(a), _labelled(b))
    pa, pb = m.a.panel, m.b.panel
    imgchecks.compare_panels(pa, pb)
    assert len(seen) == 2 and all(m is not None and m[W - 30, W - 40] for m in seen)
    assert pa.text_mask is None, "the caller's panel is left as it was"


# ------------------------------------------------------------------ the readers

def _fake_helper(tmp_path, body: str) -> str:
    exe = tmp_path / "pi-textfind"
    exe.write_text(f"#!{sys.executable}\n" + textwrap.dedent(body))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    return str(exe)


ANSWER = """
import json, sys
for line in sys.stdin:
    path = line.strip()
    print(json.dumps({"path": path, "w": 400, "h": 200, "boxes": [
        [100, 40, 60, 20, 1.0, "50um"], [300, 100, 40, 20, 0.3, "KKK"], [10, 10, 8, 8, 1.0, "a"]]}), flush=True)
"""


@pytest.fixture
def helper_env(monkeypatch):
    monkeypatch.delenv(imgutil.TEXTFIND_ENV, raising=False)
    yield monkeypatch
    for h in list(imgutil._HELPERS.values()):
        h.stop()
    imgutil._HELPERS.clear()


def test_the_vision_helper_is_found_from_the_environment_and_can_be_switched_off(helper_env, tmp_path):
    exe = _fake_helper(tmp_path, ANSWER)
    helper_env.setenv(imgutil.TEXTFIND_ENV, exe)
    assert imgutil.textfind_path() == exe and imgutil.text_reader() == ("vision", exe)
    helper_env.setenv(imgutil.TEXTFIND_ENV, "off")
    assert imgutil.textfind_path() is None


def test_helper_words_become_a_mask_without_low_confidence_or_single_letters(helper_env, tmp_path):
    helper_env.setenv(imgutil.TEXTFIND_ENV, _fake_helper(tmp_path, ANSWER))
    helper_env.setattr(imgutil, "TURNS", (0,))
    img = np.zeros((100, 200, 3), np.uint8)          # small: sent at twice the size, so boxes come back halved
    m = imgutil.ocr_mask(img)
    assert m is not None and m.shape == (100, 200)
    assert m[25, 65].all() and not m[60, 160] and not m[7, 7]
    ys, xs = np.nonzero(m)
    assert xs.min() >= 45 and xs.max() <= 85 and ys.min() >= 15 and ys.max() <= 35


TURNED = """
import json, sys
for line in sys.stdin:
    print(json.dumps({"path": line.strip(), "boxes": [[20, 40, 60, 20, 1.0, "Intensity"]]}), flush=True)
"""


@pytest.mark.parametrize("turn, inside, outside", [(1, (25, 175), (75, 25)), (3, (75, 25), (25, 175))])
def test_words_read_on_a_turned_panel_land_where_they_are_on_the_panel(helper_env, tmp_path, turn, inside, outside):
    """A word found on the panel turned a quarter is mapped back to the panel: the helper's box (20, 40, 60x20) on
    the doubled, turned 100x200 panel is the 10x30 strip at (170, 10) for a turn to the left, (20, 60) to the right."""
    helper_env.setenv(imgutil.TEXTFIND_ENV, _fake_helper(tmp_path, TURNED))
    helper_env.setattr(imgutil, "TURNS", (turn,))
    m = imgutil.ocr_mask(np.zeros((100, 200, 3), np.uint8))
    assert m is not None and m[inside] and not m[outside]
    ys, xs = np.nonzero(m)
    assert ys.max() - ys.min() > xs.max() - xs.min(), "a turned word is a tall box on the panel"


def test_a_hung_helper_gives_up_and_a_dead_one_is_restarted(helper_env, tmp_path):
    hang = _fake_helper(tmp_path, "import sys, time\nfor line in sys.stdin:\n    time.sleep(60)\n")
    helper_env.setenv(imgutil.TEXTFIND_ENV, hang)
    helper_env.setattr(imgutil, "TEXT_TIMEOUT", 1.0)
    t = time.time()
    assert imgutil.ocr_mask(np.zeros((50, 50, 3), np.uint8)) is None and time.time() - t < 10
    once = tmp_path / "once"
    once.mkdir()
    dies = _fake_helper(once, "import sys\nsys.exit(1)\n")
    helper_env.setenv(imgutil.TEXTFIND_ENV, dies)
    assert imgutil.ocr_mask(np.zeros((50, 50, 3), np.uint8)) is None
    good = tmp_path / "good"
    good.mkdir()
    helper_env.setenv(imgutil.TEXTFIND_ENV, _fake_helper(good, ANSWER))
    assert imgutil.ocr_mask(np.zeros((100, 200, 3), np.uint8)) is not None


def test_an_answer_for_another_image_is_not_used(helper_env, tmp_path):
    wrong = """
import json, sys
for line in sys.stdin:
    print(json.dumps({"path": "/elsewhere.png", "boxes": [[0, 0, 50, 20, 1.0, "50um"]]}), flush=True)
"""
    helper_env.setenv(imgutil.TEXTFIND_ENV, _fake_helper(tmp_path, wrong))
    assert imgutil.ocr_mask(np.zeros((60, 80, 3), np.uint8)) is None


REAL = imgutil.Path(imgutil.__file__).resolve().parents[2] / "mac" / ".build" / "release" / "pi-textfind"


@pytest.mark.skipif(sys.platform != "darwin" or not os.access(REAL, os.X_OK),
                    reason="needs the Mac package built (cd mac && swift build -c release)")
def test_the_real_vision_helper_reads_a_scale_bar_caption(helper_env):
    helper_env.setenv(imgutil.TEXTFIND_ENV, str(REAL))
    img = synth.fluorescence(np.random.default_rng(0), 240, 320)
    cv2.putText(img, "50 um", (200, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    m = imgutil.ocr_mask(img)
    assert m is not None and m[205, 230] and m.mean() < 0.1
