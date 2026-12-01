"""Bookkeeping errors that made a paper "duplicate" itself: one region of a figure cut as two panels (two rasters
stacked on one spot of the page), another copy of the article taken as a supplementary file (its bytes differ from the
copy the scan read), and an archive serving one figure's file again under the next number.  Each is fixed in the
engine and mirrored in the offline rescan (tools/real_rescan.py), without hiding the real thing: a genuine supplement
that reprints a section of the article is kept, and a picture the paper prints twice is still reported."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import real_rescan  # noqa: E402
import real_score  # noqa: E402
from paperinspector import fetch, imgdup, panels, pdfdoc, pipeline, sources, synth  # noqa: E402
from paperinspector.models import Box, Figure  # noqa: E402


# ------------------------------------------------------------------ one region cut as two panels

def test_a_picture_stacked_on_its_own_copy_is_one_panel():
    """A chart placed over a copy of itself two pixels larger: both rasters trim to one box, which was then
    compared with itself."""
    rng = np.random.default_rng(1)
    a, b = synth.fluorescence(rng, 300, 300), synth.fluorescence(rng, 300, 300)
    img = np.full((320, 660, 3), 255, np.uint8)
    img[10:310, 10:310] = a
    img[10:310, 350:650] = b
    fig = Figure("F2", "Figure 2", 1, Box(0, 0, 660, 320), image=img,
                 image_boxes=[[9, 9, 302, 302], [10, 10, 300, 300], [350, 10, 300, 300]])
    ps = panels.segment(fig)
    assert [p.box.as_list() for p in ps] == [[10, 10, 300, 300], [350, 10, 300, 300]]
    for p in ps:
        p.kind = "micrograph"
    assert imgdup.find([f for f in map(imgdup.features, ps) if f is not None]) == []


def test_distinct_panels_and_real_copies_are_kept():
    # an inset over a fifth of its panel, and a strip over 79% of a raster, are their own panels
    assert panels.distinct([[0, 0, 400, 300], [250, 10, 120, 100]]) == [0, 1]
    assert panels.distinct([[0, 0, 100, 100], [0, 0, 100, 79]]) == [0, 1]
    # the same box twice, or a box sharing 80% of the larger one, is one panel; the larger is kept
    assert panels.distinct([[0, 0, 100, 80], [0, 0, 100, 100], [0, 0, 100, 100]]) == [1]
    assert panels.distinct([[5, 5, 50, 50], [300, 5, 50, 50]]) == [0, 1]
    # one picture placed twice in two places is still two panels, and still a copy
    a = synth.histology(np.random.default_rng(2), 300, 300)
    img = np.full((320, 660, 3), 255, np.uint8)
    img[10:310, 10:310] = a
    img[10:310, 350:650] = a
    fig = Figure("F3", "Figure 3", 1, Box(0, 0, 660, 320), image=img,
                 image_boxes=[[10, 10, 300, 300], [350, 10, 300, 300]])
    ps = panels.segment(fig)
    assert len(ps) == 2
    assert len(imgdup.find([f for f in map(imgdup.features, ps) if f is not None])) == 1


def test_the_rescan_counts_a_region_saved_twice_once(tmp_path):
    run = tmp_path / "run"
    (run / "figures").mkdir(parents=True)
    rng = np.random.default_rng(3)
    a, b = synth.fluorescence(rng, 200, 200), synth.fluorescence(rng, 200, 200)
    img = np.full((220, 440, 3), 255, np.uint8)
    img[10:210, 10:210], img[10:210, 230:430] = a, b
    cv2.imwrite(str(run / "figures" / "F1.png"), img)
    box = [10, 10, 200, 200]
    rep = {"figures": [{"id": "F1", "label": "Figure 1", "page": 3, "page_box": [0, 0, 440, 220], "caption": "",
                        "panels": [{"id": "F1.a", "box": box, "kind": "micrograph"},
                                   {"id": "F1.b", "box": box, "kind": "micrograph"},
                                   {"id": "F1.c", "box": [230, 10, 200, 200], "kind": "micrograph"}]}],
           "findings": [], "sources": [{"name": "paper.pdf", "label": "Article", "kind": "article"}]}
    (run / "report.json").write_text(json.dumps(rep))
    out, _, _, _ = real_rescan.rescan_detail(str(run))
    assert not [f for f in out if f[0].startswith("image.duplicate")]


# ------------------------------------------------------------------ another copy of the article as a supplement

def _words(seed: int, n: int) -> list[str]:
    syll = ["ka", "lo", "mi", "ren", "tos", "vel", "dra", "pim", "sul", "gor", "fen", "bat", "zur", "nix", "qua"]
    rng = np.random.default_rng(seed)
    return ["".join(rng.choice(syll, size=rng.integers(2, 4))) for _ in range(n)]


def _paras(words: list[str], size: int = 120) -> list[str]:
    return [" ".join(words[i:i + size]) + "." for i in range(0, len(words), size)]


TITLE = "Kalomi renders the tosvel pathway"


def _article(path: Path, title: str = TITLE, figures=()) -> list[str]:
    body = _paras(_words(1, 1800))
    path.write_bytes(synth.render_pdf(synth.PaperSpec(title, "Abstract text.", body, list(figures))))
    return body


def _supplement(path: Path, borrowed: list[str]) -> None:
    """Genuine supplementary information: its own text, the article's title and one paragraph of its methods."""
    body = borrowed + _paras(_words(2, 1500))
    path.write_bytes(synth.render_pdf(synth.PaperSpec("Supplementary Information for " + TITLE, "Supplementary "
                                                      "methods and figures.", body, [])))


def test_another_rendering_of_the_article_is_not_taken_by_the_fetch(tmp_path):
    (tmp_path / "supplements").mkdir()
    body = _article(tmp_path / "paper.pdf")
    _article(tmp_path / "supplements" / "download.pdf", "RETRACTED ARTICLE: " + TITLE)
    _supplement(tmp_path / "supplements" / "MOESM1_ESM.pdf", body[:1])
    assert (tmp_path / "paper.pdf").read_bytes() != (tmp_path / "supplements" / "download.pdf").read_bytes()
    b = fetch.Bundle("10.1/x", tmp_path, pdf="paper.pdf")
    b.supplements = [{"file": f"supplements/{n}", "name": n, "label": "Supplementary Information", "source": "PMC",
                      "status": "downloaded"} for n in ("download.pdf", "MOESM1_ESM.pdf")]
    fetch._drop_article_copies(b)
    assert [s["name"] for s in b.supplements] == ["MOESM1_ESM.pdf"]
    assert any("another copy of the article" in line for line in b.log)


def test_the_article_xml_is_enough_to_recognise_a_copy(tmp_path):
    body = _article(tmp_path / "copy.pdf")
    _supplement(tmp_path / "si.pdf", body[:1])
    (tmp_path / "a.xml").write_text("<article><body>" + "".join(f"<p>{p}</p>" for p in body) + "</body></article>")
    art = sources.article_grams(None, tmp_path / "a.xml")
    assert sources.article_share(tmp_path / "copy.pdf", art) >= sources.ARTICLE_COPY
    assert sources.article_share(tmp_path / "si.pdf", art) < 0.15
    assert sources.article_grams(None, None) == [] and sources.article_share(tmp_path / "copy.pdf", []) == 0.0


def test_a_word_manuscript_of_the_article_is_a_copy(tmp_path):
    import docx
    body = _article(tmp_path / "paper.pdf")
    for name, paras in (("manuscript.docx", body), ("methods.docx", body[:1] + _paras(_words(3, 1200)))):
        d = docx.Document()
        for p in paras:
            d.add_paragraph(p)
        d.save(str(tmp_path / name))
    art = sources.article_grams(tmp_path / "paper.pdf")
    assert sources.article_share(tmp_path / "manuscript.docx", art) > 0.9
    assert sources.article_share(tmp_path / "methods.docx", art) < 0.15


def test_an_uploaded_copy_of_the_article_is_listed_but_not_analysed(tmp_path):
    rng = np.random.default_rng(4)
    fig = synth.FigureSpec(1, "Cells.", [synth.fluorescence(rng) for _ in range(3)])
    body = _article(tmp_path / "paper.pdf", figures=[fig])
    _article(tmp_path / "draft.pdf", "Manuscript draft: " + TITLE, figures=[fig])
    _supplement(tmp_path / "si.pdf", body[:1])
    src = sources.load(tmp_path / "paper.pdf", [(tmp_path / "draft.pdf", "Attachment", "upload"),
                                                 (tmp_path / "si.pdf", "Supplementary Information", "upload")])
    status = {f.name: f.status for f in src.files}
    assert status["draft.pdf"].startswith("not analysed: another copy of the article itself")
    assert status["si.pdf"] == "analysed"
    assert not any(f.id.startswith("S1") for f in src.paper.figures)
    assert [p.source for p in src.supp_papers] == ["si.pdf"]


def test_the_rescan_rejects_a_copy_of_the_article_with_other_bytes(tmp_path):
    run = tmp_path
    (run / "supplements").mkdir()
    body = _article(run / "source.pdf")
    _article(run / "supplements" / "attachment.pdf", "Manuscript draft: " + TITLE)
    _supplement(run / "supplements" / "si.pdf", body[:1])
    rep = {"sources": [
        {"name": "paper.pdf", "label": "Article", "kind": "article", "origin": "open access"},
        {"name": "si.pdf", "label": "Supplementary Information", "kind": "pdf", "origin": "PMC"},    # S1
        {"name": "attachment.pdf", "label": "Attachment", "kind": "pdf", "origin": "PMC"},          # S2
    ]}
    assert real_rescan.rejected_supplements(run, rep) == {2}


# ------------------------------------------------------------------ two figure files with identical pixels

def _png_files(tmp_path: Path, img8: np.ndarray, other: np.ndarray, label9: str = "Figure 9") -> list:
    """Figure 9's file holds Figure 8's pixels with other bytes (as when only the metadata differs)."""
    p8, p9, p10 = tmp_path / "ar-g008.png", tmp_path / "ar-g009.png", tmp_path / "ar-g010.png"
    cv2.imwrite(str(p8), img8, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    cv2.imwrite(str(p9), img8, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    cv2.imwrite(str(p10), other)
    assert p8.read_bytes() != p9.read_bytes()
    return [(p8, "Figure 8", "Capan-2 invasion."), (p9, label9, "PANC-1 invasion."), (p10, "Figure 10", "")]


def _panels(rng, n: int = 3) -> list:
    return [synth.histology(rng, 200, 260) for _ in range(n)]


def _paper(path: Path, figures: list) -> dict:
    """An article PDF with these (number, panels) figures; returns each figure as the PDF prints it."""
    spec = synth.PaperSpec(TITLE, "Abstract.", ["Body text."],
                           [synth.FigureSpec(k, f"Invasion assay {k}.", ps) for k, ps in figures])
    path.write_bytes(synth.render_pdf(spec))
    return {f.id: f.image for f in pdfdoc.load(path).figures}


def _as_file(img: np.ndarray) -> np.ndarray:
    """The original figure file: the picture the PDF prints, sharper (so other pixels)."""
    return cv2.resize(img, None, fx=1.4, fy=1.4, interpolation=cv2.INTER_CUBIC)


def _findings(paper, monkeypatch, tmp_path) -> list:
    """The integrity image findings of a loaded paper, every figure segmented (as a caller may do)."""
    monkeypatch.setattr("paperinspector.imgutil.ocr_mask", lambda img: None)
    for f in paper.figures:
        panels.segment(f)
    fs = pipeline._image_findings(paper, tmp_path / "ev", lambda *x, **k: None)
    return [f for f in fs if f.check.startswith("image.") and f.kind == "integrity"]


def _between(paper, a: str, b: str, monkeypatch, tmp_path) -> list:
    """The image findings between figures a and b of a loaded paper."""
    return [f for f in _findings(paper, monkeypatch, tmp_path) if {l.figure for l in f.locations} == {a, b}]


def _row(f) -> list:
    """A finding as real_rescan.py and real_score.py score it."""
    return [f.check, f.severity, (f.data or {}).get("relation", ""), sorted({l.figure for l in f.locations}), f.title,
            real_score.innocent_reason(f.check, f.data)]


def _is_repeat(f, a: str, b: str, sev: str) -> bool:
    """`f` is the one finding that reports figure b's file repeating figure a's."""
    return (f.check == "image.duplicate" and f.severity == sev and f.data.get("relation") == "repeated-file"
            and f.data["figures"] == [a, b] and [l.figure for l in f.locations] == [a, b]
            and not any(l.panel for l in f.locations) and len(f.evidence) == 1)


def test_a_packaging_error_is_taken_from_the_pdf(tmp_path, monkeypatch):
    """As on one dev paper: the archive serves Figure 8's file again as Figure 9, while the PDF prints two
    different pictures.  Figure 9 is taken from the PDF at the scale of the files (they are 1.4 times the PDF's)."""
    rng = np.random.default_rng(6)
    printed = _paper(tmp_path / "paper.pdf", [(8, _panels(rng)), (9, _panels(rng))])
    assert sources._agreement(printed["F8"], printed["F9"]) < sources.OTHER_PICTURE
    files = _png_files(tmp_path, _as_file(printed["F8"]), synth.fluorescence(rng, 200, 400))
    src = sources.load(tmp_path / "paper.pdf", [], meta={"doi": "10.1/x"}, jats_figures=files)
    figs = {f.id: f for f in src.paper.figures}
    assert list(figs) == ["F8", "F9", "F10"]
    assert figs["F8"].page == 0 and figs["F10"].page == 0
    assert figs["F9"].page > 0 and figs["F9"].label == "Figure 9" and figs["F9"].caption == "PANC-1 invasion."
    h, w = figs["F9"].image.shape[:2]                                    # Figure 9 as printed, at the files' scale
    assert abs(w / printed["F9"].shape[1] - 1.4) < 0.03 and abs(h / printed["F9"].shape[0] - 1.4) < 0.03
    assert sources._agreement(figs["F9"].image, printed["F9"]) >= sources.SAME_PICTURE
    assert ("Figure 9 taken from the PDF: its image file repeats Figure 8's, and the PDF prints a different "
            "picture") in src.files[0].status
    assert not any(sources.repeat_of(f) for f in figs.values())
    assert not [f for f in _between(src.paper, "F8", "F9", monkeypatch, tmp_path) if f.severity != "info"]
    assert len(figs["F9"].panels) == 3


def test_the_later_file_can_be_the_right_one(tmp_path):
    """Both files hold Figure 9's picture: Figure 8 is the one taken from the PDF."""
    rng = np.random.default_rng(16)
    printed = _paper(tmp_path / "paper.pdf", [(8, _panels(rng)), (9, _panels(rng))])
    files = _png_files(tmp_path, _as_file(printed["F9"]), synth.fluorescence(rng, 200, 400))
    src = sources.load(tmp_path / "paper.pdf", [], meta={"doi": "10.1/x"}, jats_figures=files)
    figs = {f.id: f for f in src.paper.figures}
    assert figs["F8"].page > 0 and figs["F9"].page == 0
    assert "Figure 8 taken from the PDF: its image file repeats Figure 9's" in src.files[0].status
    assert not any(sources.repeat_of(f) for f in figs.values())


def test_a_picture_the_pdf_prints_twice_is_one_high_finding(tmp_path, monkeypatch):
    rng = np.random.default_rng(26)
    same = _panels(rng)
    printed = _paper(tmp_path / "paper.pdf", [(3, same), (4, _panels(rng)), (5, [p.copy() for p in same])])
    assert sources._agreement(printed["F3"], printed["F5"]) >= sources.SAME_PICTURE
    p3, p5 = tmp_path / "g003.png", tmp_path / "g005.png"
    for p in (p3, p5):
        cv2.imwrite(str(p), _as_file(printed["F3"]))
    src = sources.load(tmp_path / "paper.pdf", [], meta={"doi": "10.1/x"},
                       jats_figures=[(p3, "Figure 3", ""), (p5, "Figure 5", "")])
    figs = {f.id: f for f in src.paper.figures}
    assert [(f.id, f.page) for f in src.paper.figures] == [("F3", 0), ("F5", 0)] and src.files[0].figures == 2
    r = sources.repeat_of(figs["F5"])
    assert r.of is figs["F3"] and r.printed and sources.repeat_of(figs["F3"]) is None
    assert "Figure 5's image file has the same pixels as Figure 3's, and the PDF prints the same picture under both " \
           "numbers: examined once, as Figure 3" in src.files[0].status
    dups = _between(src.paper, "F3", "F5", monkeypatch, tmp_path)
    assert len(dups) == 1 and _is_repeat(dups[0], "F3", "F5", "high")
    assert dups[0].title == "Figure 3 and Figure 5 are the same picture" and "lookalike" not in dups[0].data
    assert real_score.counts(_row(dups[0]), "strict")
    assert figs["F5"].panels == [] and len(figs["F3"].panels) == 3      # the picture is examined once


@pytest.mark.parametrize("pdf", ["none", "without Figure 9"])
def test_a_repeat_the_pdf_cannot_settle_is_one_medium_finding(tmp_path, monkeypatch, pdf):
    """No PDF, or one without Figure 9: one medium finding says the two files are identical, with its reason; the
    picture is examined once, so its match with Figure 10 (the same picture, other pixels) is found."""
    rng = np.random.default_rng(7)
    main = None
    if pdf != "none":
        main = tmp_path / "paper.pdf"
        _paper(main, [(8, _panels(rng))])
    img = _grid(int(rng.integers(100)))
    files = _png_files(tmp_path, img, cv2.resize(img, (324, 212)))     # Figure 10: the same picture, other pixels
    src = sources.load(main, [], meta={"doi": "10.1/x"}, jats_figures=files)
    figs = {f.id: f for f in src.paper.figures}
    assert list(figs) == ["F8", "F9", "F10"] and src.files[0].figures == 3
    r = sources.repeat_of(figs["F9"])
    assert r.of is figs["F8"] and not r.printed and r.why == ("no-pdf" if pdf == "none" else "not-in-pdf")
    why = "there is no article PDF to show" if pdf == "none" else "the article PDF does not show"
    assert f"Figure 9's image file has the same pixels as Figure 8's, and {why} whether the article prints that " \
           "picture twice: examined once, as Figure 8, and the repeat is reported at medium" in src.files[0].status
    found = _findings(src.paper, monkeypatch, tmp_path)
    dups = [f for f in found if {l.figure for l in f.locations} == {"F8", "F9"}]
    assert len(dups) == 1 and _is_repeat(dups[0], "F8", "F9", "medium")          # never dropped
    f = dups[0]
    assert f.data["lookalike"] == "repeated-file" and real_score.innocent_reason(f.check, f.data) == "repeated-file"
    assert "The two figure files are identical" in f.detail and "archive serving one figure's file twice" in f.detail
    assert why in f.detail
    assert not real_score.counts(_row(f), "strict") and real_score.counts(_row(f), "medium+")
    assert [x for x in found if {l.figure for l in x.locations} == {"F8", "F10"}]
    assert not [x for x in found if "F9" in {l.figure for l in x.locations} and x is not f]
    assert not [x for x in found if x is not f and "repeated-file" in str(x.data.get("lookalike", ""))]


def test_the_same_figure_file_given_twice_is_examined_once(tmp_path):
    img = synth.histology(np.random.default_rng(17), 200, 400)
    files = _png_files(tmp_path, img, synth.histology(np.random.default_rng(18), 200, 400), label9="Figure 8")
    src = sources.load(None, [], meta={"doi": "10.1/x"}, jats_figures=files)
    assert [f.id for f in src.paper.figures] == ["F8", "F10"]
    assert "Figure 8's image file was given twice and was examined once" in src.files[0].status


def test_two_different_figure_files_are_never_merged(tmp_path):
    rng = np.random.default_rng(8)
    img = synth.histology(rng, 200, 400)
    near = img.copy()
    near[0, 0] = 255 - near[0, 0]                     # one pixel differs: a different file
    files = _png_files(tmp_path, img, near)
    src = sources.load(None, [], meta={"doi": "10.1/x"}, jats_figures=files)
    assert [f.id for f in src.paper.figures] == ["F8", "F9", "F10"]
    assert sources.repeat_of(src.paper.figures[2]) is None              # Figure 10 is not Figure 8's repeat


def _grid(seed: int) -> np.ndarray:
    r = np.random.default_rng(seed)
    img = np.full((424, 648, 3), 255, np.uint8)
    for i in range(2):
        for j in range(3):
            img[i * 224:i * 224 + 200, j * 224:j * 224 + 200] = synth.histology(r, 200, 200)
    return img


def _figure_files(tmp_path: Path, pics: dict) -> list:
    files = []
    for k, img in pics.items():
        p = tmp_path / f"g00{k}.png"
        cv2.imwrite(str(p), img)
        files.append((p, f"Figure {k}", f"Figure {k}. Legend."))
    return files


SEEDS = [(1, 11), (2, 12), (3, 13), (4, 14), (5, 13)]       # Figure 5 is Figure 3 again


def _page(doc, k: int, img: np.ndarray, legend: str = "The pathway.", mode: str = "") -> None:
    """One page of an article PDF with figure k on it, laid out as `mode` says."""
    pg = doc.new_page(width=612, height=792)
    stream = cv2.imencode(".png", img)[1].tobytes()
    if mode == "turned":                    # a landscape figure printed sideways on a portrait page
        pg.insert_image(pymupdf.Rect(164, 100, 447, 532), stream=stream, rotate=90)
        pg.insert_text((90, 560), f"Figure {k}. {legend}", fontsize=9)
        return
    pg.insert_image(pymupdf.Rect(90, 150, 522, 433), stream=stream)
    if mode == "with a scheme":             # the printed figure adds a drawn scheme under the picture
        scheme = cv2.resize(_grid(99), (648, 200))
        pg.insert_image(pymupdf.Rect(90, 440, 522, 600), stream=cv2.imencode(".png", scheme)[1].tobytes())
        pg.insert_text((90, 620), f"Figure {k}. {legend}", fontsize=9)
        return
    pg.insert_text((90, 455), f"Figure {k}. {legend}", fontsize=9)
    if mode == "landscape page":
        pg.set_rotation(90)


@pytest.mark.parametrize("mode", ["no PDF", "PDF", "PDF without the legends"])
def test_a_figure_printed_twice_is_still_reported(tmp_path, monkeypatch, mode):
    """Five figure files where Figure 5 really is Figure 3 again: the repeat is never dropped.  It is one high
    finding when the PDF prints the picture twice, and one medium finding with its reason when the PDF cannot tell
    (no PDF, or legends the figure cutter does not read as Figure 5)."""
    files = _figure_files(tmp_path, {k: _grid(seed) for k, seed in SEEDS})
    main = None
    if mode != "no PDF":
        doc = pymupdf.open()
        for k, seed in SEEDS:
            _page(doc, k, _grid(seed), "miR-34a regulates the pathway." if mode == "PDF without the legends" else
                  "The pathway.")
        main = tmp_path / "article.pdf"
        doc.save(main)
    src = sources.load(main, [], meta={"doi": "10.0/x"}, jats_figures=files)
    assert [f.id for f in src.paper.figures] == ["F1", "F2", "F3", "F4", "F5"]
    assert all(f.page == 0 for f in src.paper.figures)
    dups = _between(src.paper, "F3", "F5", monkeypatch, tmp_path)
    assert len(dups) == 1
    if mode == "PDF":
        assert _is_repeat(dups[0], "F3", "F5", "high") and "lookalike" not in dups[0].data
    else:
        assert _is_repeat(dups[0], "F3", "F5", "medium") and dups[0].data["lookalike"] == "repeated-file"


@pytest.mark.parametrize("mode", ["turned", "landscape page", "with a scheme"])
def test_a_figure_printed_twice_is_recognised_in_another_layout(tmp_path, monkeypatch, mode):
    """The PDF prints Figure 5 (Figure 3's picture) sideways, on a landscape page, or beside a drawn scheme: it is
    still the same picture (four turns, and the figure's largest picture as well as the whole), so the repeat is one
    high finding and nothing is taken from the PDF (the turned cut would have matched Figure 3 'rotated 90 degrees',
    the one with a scheme as a 'magnified view')."""
    files = _figure_files(tmp_path, {k: _grid(seed) for k, seed in SEEDS})
    doc = pymupdf.open()
    for k, seed in SEEDS:
        _page(doc, k, _grid(seed), mode=mode if k == 5 else "")
    doc.save(tmp_path / "article.pdf")
    printed = {f.id: f for f in pdfdoc.load(tmp_path / "article.pdf").figures}
    assert sources._agreement(_grid(13), printed["F5"].image) < sources.OTHER_PICTURE      # one view would not see it
    assert sources._same_picture([_grid(13)], sources._views(printed["F5"]))[0] >= sources.SAME_PICTURE
    src = sources.load(tmp_path / "article.pdf", [], meta={"doi": "10.0/x"}, jats_figures=files)
    figs = {f.id: f for f in src.paper.figures}
    assert all(f.page == 0 for f in figs.values()) and sources.repeat_of(figs["F5"]).printed
    assert "taken from the PDF" not in src.files[0].status
    found = _findings(src.paper, monkeypatch, tmp_path)
    assert [f for f in found if "F5" in {l.figure for l in f.locations}] == \
        [f for f in found if _is_repeat(f, "F3", "F5", "high")] != []


def test_an_unclear_comparison_never_takes_the_figure_from_the_pdf(tmp_path, monkeypatch):
    """The PDF prints Figure 8's picture and a blurred, noisy rendering of it as Figure 9 (a score between the
    two thresholds): unsettled, so Figure 9 stays the file and the repeat is reported at medium."""
    img = _grid(21)
    doc = pymupdf.open()
    blurred = cv2.GaussianBlur(img, (0, 0), 5).astype(np.float32) + np.random.default_rng(0).normal(0, 50, img.shape)
    for k, pic in ((8, img), (9, np.clip(blurred, 0, 255).astype(np.uint8))):
        _page(doc, k, pic)
    doc.save(tmp_path / "article.pdf")
    printed = {f.id: f for f in pdfdoc.load(tmp_path / "article.pdf").figures}
    score = sources._same_picture([img], sources._views(printed["F9"]))[0]
    assert sources.OTHER_PICTURE <= score < sources.SAME_PICTURE
    files = _png_files(tmp_path, img, _grid(22))
    src = sources.load(tmp_path / "article.pdf", [], meta={"doi": "10.0/x"}, jats_figures=files)
    figs = {f.id: f for f in src.paper.figures}
    assert figs["F9"].page == 0 and sources.repeat_of(figs["F9"]).why == "unclear"
    assert "the article PDF's figures do not clearly show whether the article prints that picture twice" in \
        src.files[0].status
    dups = _between(src.paper, "F8", "F9", monkeypatch, tmp_path)
    assert len(dups) == 1 and _is_repeat(dups[0], "F8", "F9", "medium")


def test_one_printing_cut_under_two_numbers_is_not_printed_twice():
    """On two dev papers the PDF cut two figures of one page as one, whose largest picture is the other figure's.
    When Figure 5's file repeats Figure 3's, such a cut shows the picture under both numbers, but it is one printing:
    the repeat stays medium, and nothing is taken from the PDF."""
    pic = _grid(31)
    h, w = pic.shape[:2]
    chart = np.full((300, w, 3), 255, np.uint8)
    cv2.rectangle(chart, (40, 40), (200, 260), (60, 60, 60), -1)
    merged = np.vstack([pic, chart])

    def cut(fid, img, box, rasters):
        return Figure(fid, f"Figure {fid[1:]}", 4, Box(*box), "", img, dpi=150, image_boxes=rasters)
    f3 = cut("F3", pic, [72, 72, 311, 204], [])
    f5 = cut("F5", merged, [72, 72, 311, 348], [[0, 0, w, h], [0, h, w, 300]])
    assert sources._views(f5)[1].shape == pic.shape and not sources._two_cuts(f3, f5)
    for other_page in (True, False):
        files = [Figure("F3", "Figure 3", 0, Box(0, 0, w, h), "", pic.copy()),
                 Figure("F5", "Figure 5", 0, Box(0, 0, w, h), "", pic.copy())]
        if other_page:             # the same two cuts on two pages: two printings
            f5b = cut("F5", merged, [72, 72, 311, 348], f5.image_boxes)
            f5b.page = 5
            figs, notes = sources.repeated_files(files, lambda: [f3, f5b])
        else:
            figs, notes = sources.repeated_files(files, lambda: [f3, f5])
        r = sources.repeat_of(figs[1])
        assert [f.page for f in figs] == [0, 0] and r.of is figs[0]
        assert (r.printed, r.why) == ((True, "") if other_page else (False, "unclear"))


@pytest.mark.parametrize("cut", ["two figures of one page cut as one", "legends read one off"])
def test_a_wrong_pdf_cut_is_never_swapped_in(tmp_path, monkeypatch, cut):
    """Figure 5's file repeats Figure 3's, and the article prints that picture twice; but the PDF cut named Figure 5
    shows another figure's picture (Figure 4 cut together with Figure 5 on one page, or the legends read one off so
    that 'Figure 5' shows Figure 6).  A cut that shows another file's picture is a wrong cut: nothing is taken from
    the PDF, the repeat stays one medium finding, and no figure gets a false duplicate."""
    seeds = SEEDS + ([(6, 16)] if cut == "legends read one off" else [])
    pics = {k: _grid(seed) for k, seed in seeds}
    files = _figure_files(tmp_path, pics)
    png = lambda a: cv2.imencode(".png", a)[1].tobytes()
    doc = pymupdf.open()
    if cut == "legends read one off":
        for k, shows in ((1, 1), (2, 2), (3, 3), (4, 4), (5, 6), (6, 3)):
            _page(doc, k, pics[shows])
    else:
        for k in (1, 2, 3):
            _page(doc, k, pics[k])
        pg = doc.new_page(width=612, height=792)
        pg.insert_text((90, 70), "Figure 4. The pathway.", fontsize=9)
        pg.insert_image(pymupdf.Rect(90, 80, 522, 363), stream=png(pics[4]))
        pg.insert_image(pymupdf.Rect(150, 367, 462, 571), stream=png(pics[5]))
        pg.insert_text((90, 590), "Figure 5. The pathway again.", fontsize=9)
    doc.save(tmp_path / "article.pdf")
    src = sources.load(tmp_path / "article.pdf", [], meta={"doi": "10.0/x"}, jats_figures=files)
    figs = {f.id: f for f in src.paper.figures}
    assert all(f.page == 0 for f in figs.values()) and "taken from the PDF" not in src.files[0].status
    assert sources.repeat_of(figs["F5"]).of is figs["F3"]
    found = _findings(src.paper, monkeypatch, tmp_path)
    assert len(found) == 1 and _is_repeat(found[0], "F3", "F5", "medium")


def test_a_pdf_without_cut_figures_is_not_called_missing(tmp_path, monkeypatch):
    """An article PDF whose figures are drawn, not placed pictures, yields no cut figures: the repeat's reason says
    the PDF does not show it, not that there is no PDF."""
    doc = pymupdf.open()
    doc.new_page(width=612, height=792).insert_text((72, 72), "Results. The pathway.", fontsize=11)
    doc.save(tmp_path / "article.pdf")
    files = _figure_files(tmp_path, {k: _grid(seed) for k, seed in SEEDS})
    src = sources.load(tmp_path / "article.pdf", [], meta={"doi": "10.0/x"}, jats_figures=files)
    r = sources.repeat_of({f.id: f for f in src.paper.figures}["F5"])
    assert r.why == "not-in-pdf" and "the article PDF does not show" in src.files[0].status
    nopdf = sources.load(None, [], meta={"doi": "10.0/x"}, jats_figures=files)
    assert sources.repeat_of({f.id: f for f in nopdf.paper.figures}["F5"]).why == "no-pdf"


def _shared_panel_paper(tmp_path: Path, pics: dict):
    """Figure files only (no PDF); `pics`: {number: list of six tiles}."""
    files = []
    for k, ts in pics.items():
        img = np.full((424, 648, 3), 255, np.uint8)
        for n, t in enumerate(ts):
            i, j = divmod(n, 3)
            img[i * 224:i * 224 + 200, j * 224:j * 224 + 200] = t
        p = tmp_path / f"g{k}.png"
        cv2.imwrite(str(p), img)
        files.append((p, f"Figure {k}", f"Figure {k}. Legend."))
    return sources.load(None, [], meta={"doi": "10.0/x"}, jats_figures=files)


@pytest.mark.parametrize("third", ["another picture", "Figure 2's file again"])
def test_a_repeated_file_does_not_hide_the_duplicates_of_its_picture(tmp_path, monkeypatch, third):
    """Figure 1 shares panel c with Figure 2, and panels a and b of Figure 2 are one picture (real duplicates).
    When Figure 3's file repeats Figure 2's (no PDF), both copies kept would leave every descriptor two equally near
    owners, and the panel comparison found nothing at all; examined once, both duplicates are found as without the
    repeat, and only the repeat itself carries the repeated-file reason."""
    rng = np.random.default_rng(5)
    t = {k: synth.histology(rng, 200, 200) for k in range(40)}
    two = [t[6], t[6], t[2], t[9], t[10], t[11]]
    pics = {1: [t[0], t[1], t[2], t[3], t[4], t[5]], 2: two,
            3: two if third == "Figure 2's file again" else [t[20], t[21], t[22], t[23], t[24], t[25]]}
    src = _shared_panel_paper(tmp_path, pics)
    found = _findings(src.paper, monkeypatch, tmp_path)
    pairs = sorted((f.severity, tuple(sorted(l.panel or l.figure for l in f.locations)), f.data.get("lookalike", ""))
                   for f in found if f.check == "image.duplicate")
    expected = [("high", ("F1.c", "F2.c"), ""), ("high", ("F2.a", "F2.b"), "")]
    if third == "Figure 2's file again":
        expected.append(("medium", ("F2", "F3"), "repeated-file"))
    assert pairs == expected


def test_a_packaging_error_is_compared_at_the_files_scale(tmp_path, monkeypatch):
    """Figure 3's file holds Figure 2's picture, and the printed Figure 3 re-uses Figure 1's panel c.  Figure 3 comes
    from the PDF (which embeds every picture at half the files' resolution): resampled to the files' scale, the
    re-used panel is the same image (high, no innocent reason), as when every figure has its file; at the PDF's own
    scale it read as a 'magnified view' (medium, an innocent reason)."""
    rng = np.random.default_rng(5)
    t = {k: synth.histology(rng, 400, 400) for k in range(20)}

    def fig(ids):
        img = np.full((848, 1296, 3), 255, np.uint8)
        for n, k in enumerate(ids):
            i, j = divmod(n, 3)
            img[i * 448:i * 448 + 400, j * 448:j * 448 + 400] = t[k]
        return img
    pics = {1: fig([0, 1, 2, 3, 4, 5]), 2: fig([6, 7, 8, 9, 10, 11]), 3: fig([12, 13, 2, 14, 15, 16])}
    files = _figure_files(tmp_path, {1: pics[1], 2: pics[2], 3: pics[2]})
    doc = pymupdf.open()
    for k in (1, 2, 3):
        _page(doc, k, cv2.resize(pics[k], (648, 424), interpolation=cv2.INTER_AREA))
    doc.save(tmp_path / "article.pdf")
    src = sources.load(tmp_path / "article.pdf", [], meta={"doi": "10.0/x"}, jats_figures=files)
    figs = {f.id: f for f in src.paper.figures}
    assert figs["F3"].page == 3 and abs(figs["F3"].image.shape[1] - 1296) <= 3
    assert "Figure 3 taken from the PDF" in src.files[0].status
    reuse = _between(src.paper, "F1", "F3", monkeypatch, tmp_path)
    assert reuse and all(f.severity == "high" and not real_score.innocent_reason(f.check, f.data) for f in reuse)
    assert any("F1.c and F3.c appear to show the same image" == f.title for f in reuse)
    assert all(real_score.counts(_row(f), "strict") for f in reuse)


def test_the_scan_lists_the_repeated_figure_unexamined(tmp_path, monkeypatch):
    """A whole scan: Figure 5 is listed (its number is counted, its picture saved) with no panels, and the report
    holds one finding between Figures 3 and 5."""
    import time
    monkeypatch.setattr("paperinspector.imgutil.ocr_mask", lambda img: None)
    files = _figure_files(tmp_path, {k: _grid(seed) for k, seed in SEEDS})
    src = sources.load(None, [], meta={"doi": "10.0/x"}, jats_figures=files)
    run = pipeline._new_run(tmp_path / "run")
    rep = pipeline._analyse(run, "r", src, None, {}, False, lambda *a: None, time.time(), [])
    listed = {f["id"]: f for f in rep["figures"]}
    assert list(listed) == ["F1", "F2", "F3", "F4", "F5"] and (run / "figures" / "F5.png").exists()
    assert listed["F5"]["panels"] == [] and len(listed["F3"]["panels"]) == 6
    dups = [f for f in rep["findings"] if f["check"] == "image.duplicate"
            and {l.get("figure") for l in f["locations"]} == {"F3", "F5"}]
    assert len(dups) == 1 and dups[0]["severity"] == "medium" and dups[0]["data"]["lookalike"] == "repeated-file"
    assert (run / "evidence" / dups[0]["evidence"][0]).exists()
    assert not [f for f in rep["findings"] if f["check"] == "report.figure_count"]


def _saved_run(run: Path, pics: dict) -> None:
    """A run folder whose main figures were read from figure files: {figure id: image}, panels as segmented."""
    (run / "figures").mkdir(parents=True)
    figs = []
    for fid, img in pics.items():
        cv2.imwrite(str(run / "figures" / f"{fid}.png"), img)
        f = Figure(fid, f"Figure {fid[1:]}", 0, Box(0, 0, img.shape[1], img.shape[0]), "", img.copy())
        panels.segment(f)
        figs.append({"id": fid, "label": f.label, "page": 0, "page_box": [0, 0, img.shape[1], img.shape[0]],
                     "caption": "", "panels": [{"id": p.id, "box": [int(v) for v in p.box.as_list()],
                                                "kind": "micrograph"}
                                               for p in f.panels]})
    rep = {"figures": figs, "findings": [], "sources": [{"name": "paper.pdf", "label": "Article", "kind": "article"}]}
    (run / "report.json").write_text(json.dumps(rep))


def test_the_rescan_settles_a_repeated_figure_file_like_the_scan(tmp_path):
    rng = np.random.default_rng(9)
    f8, f9 = _panels(rng), _panels(rng)
    printed = _paper(tmp_path / "paper.pdf", [(8, f8), (9, f9)])
    run = tmp_path / "run"
    pic = _as_file(printed["F8"])
    _saved_run(run, {"F8": pic, "F9": pic.copy()})
    # no source.pdf: Figure 9 is listed without its saved panels, and the repeat is one medium finding
    figs = real_rescan._saved_figures(run, json.loads((run / "report.json").read_text()))
    assert len(figs[1].panels) == 3
    out = real_rescan._repeated_files(figs, run / "source.pdf")
    assert [f.id for f in out] == ["F8", "F9"] and sources.repeat_of(out[1]).of is out[0] and out[1].panels == []
    found, _, _, _ = real_rescan.rescan_detail(str(run))
    dups = [f[:6] for f in found if f[3] == ["F8", "F9"] and f[1] != "info"]
    assert dups == [["image.duplicate", "medium", "repeated-file", ["F8", "F9"],
                     "Figure 8 and Figure 9 were read from identical image files", "repeated-file"]]
    # with source.pdf: Figure 9 is taken from the PDF at the files' scale, segmented, and nothing matches any more
    (run / "source.pdf").write_bytes((tmp_path / "paper.pdf").read_bytes())
    figs = real_rescan._saved_figures(run, json.loads((run / "report.json").read_text()))
    out = real_rescan._repeated_files(figs, run / "source.pdf")
    assert [(f.id, f.page > 0) for f in out] == [("F8", False), ("F9", True)] and len(out[1].panels) == 3
    assert abs(out[1].image.shape[1] / printed["F9"].shape[1] - 1.4) < 0.03
    found, _, _, _ = real_rescan.rescan_detail(str(run))
    assert not [f for f in found if f[3] == ["F8", "F9"] and f[1] != "info"]


def test_the_rescan_reports_a_picture_printed_twice_once(tmp_path):
    rng = np.random.default_rng(26)
    same = _panels(rng)
    printed = _paper(tmp_path / "source.pdf", [(3, same), (4, _panels(rng)), (5, [p.copy() for p in same])])
    run = tmp_path / "run"
    pic = _as_file(printed["F3"])
    _saved_run(run, {"F3": pic, "F4": _as_file(printed["F4"]), "F5": pic.copy()})
    (run / "source.pdf").write_bytes((tmp_path / "source.pdf").read_bytes())
    found, _, _, _ = real_rescan.rescan_detail(str(run))
    assert [f[:6] for f in found if "F5" in f[3]] == [["image.duplicate", "high", "repeated-file", ["F3", "F5"],
                                                       "Figure 3 and Figure 5 are the same picture", ""]]


def test_the_scored_help_says_old_files_lose_the_strict_rule(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["real_rescan.py", "--help"])
    with pytest.raises(SystemExit):
        real_rescan.main()
    text = " ".join(capsys.readouterr().out.split())
    assert "scored under medium+ and high+ only, and strict and the headline show as unavailable" in text
    assert "count as having none" not in text


# ------------------------------------------------------------------ a section of the article reprinted in a supplement

def _methods_reprint(d: Path) -> None:
    """A short article whose "Supplementary Materials and Methods" reprints its methods (a third of its text) and
    carries a supplementary figure whose panel D re-uses the article's Figure 1 panel C."""
    rng = np.random.default_rng(4)
    ps = [synth.histology(rng, 240, 240) for _ in range(4)]
    intro, methods, results = _words(1, 700), _words(2, 600), _words(3, 500)
    art = synth.PaperSpec("A short report", "Abstract.", _paras(intro) + _paras(methods) + _paras(results),
                          [synth.FigureSpec(1, "Cells.", ps, cols=2)])
    (d / "paper.pdf").write_bytes(synth.render_pdf(art))
    other = [synth.histology(rng, 240, 240) for _ in range(3)] + [ps[2].copy()]
    supp = synth.PaperSpec("Supplementary Materials and Methods", "Supplementary.",
                           _paras(methods) + _paras(_words(5, 300)), [synth.FigureSpec(1, "Supplementary cells.",
                                                                                       other, cols=2)])
    (d / "supp.pdf").write_bytes(synth.render_pdf(supp))


def test_a_supplement_that_reprints_the_methods_is_kept(tmp_path, monkeypatch):
    _methods_reprint(tmp_path)
    art = sources.article_grams(tmp_path / "paper.pdf")
    assert 0.3 <= sources.article_share(tmp_path / "supp.pdf", art) < 0.4       # a third of the article ...
    assert sources.article_copy(tmp_path / "supp.pdf", art) == 0.0               # ... but not a copy of it
    src = sources.load(tmp_path / "paper.pdf", [(tmp_path / "supp.pdf", "Supplementary Materials", "PMC")],
                       meta={"doi": "10.0/x"})
    assert [f.status for f in src.files] == ["analysed", "analysed"]
    monkeypatch.setattr("paperinspector.imgutil.ocr_mask", lambda img: None)
    for f in src.paper.figures:
        panels.segment(f)
    fs = pipeline._image_findings(src.paper, tmp_path / "ev", lambda *a, **k: None)
    assert [f for f in fs if f.check == "image.duplicate" and {l.figure for l in f.locations} == {"F1", "S1-F1"}]
    # the fetch and the rescan keep it too
    (tmp_path / "supplements").mkdir()
    (tmp_path / "supplements" / "supp.pdf").write_bytes((tmp_path / "supp.pdf").read_bytes())
    b = fetch.Bundle("10.0/x", tmp_path, pdf="paper.pdf")
    b.supplements = [{"file": "supplements/supp.pdf", "name": "supp.pdf", "label": "Supplementary Materials",
                      "source": "PMC", "status": "downloaded"}]
    fetch._drop_article_copies(b)
    assert len(b.supplements) == 1
    (tmp_path / "source.pdf").write_bytes((tmp_path / "paper.pdf").read_bytes())
    rep = {"sources": [{"name": "paper.pdf", "label": "Article", "kind": "article", "origin": "open access"},
                       {"name": "supp.pdf", "label": "Supplementary Materials", "kind": "pdf", "origin": "PMC"}]}
    assert real_rescan.rejected_supplements(tmp_path, rep) == set()


def test_most_of_the_article_reprinted_is_a_copy(tmp_path):
    """The other side of the rule: a file that holds the article's text from all through it (a draft revised in
    places) is a copy even when it holds less than half of it."""
    body = _article(tmp_path / "paper.pdf")
    words = " ".join(body).split()
    draft = [w if k % 30 >= 12 else "revised" for k, w in enumerate(words)]      # 12 of every 30 words reworded
    (tmp_path / "draft.pdf").write_bytes(synth.render_pdf(synth.PaperSpec("Draft", "Draft.", _paras(draft), [])))
    art = sources.article_grams(tmp_path / "paper.pdf")
    assert sources.article_share(tmp_path / "draft.pdf", art) < 0.5
    assert sources.article_copy(tmp_path / "draft.pdf", art) > 0


# ------------------------------------------------------------------ the publisher's retraction stamp

def _stamped(path: Path, pages: int = 2, title: str = TITLE) -> None:
    """A retracted article as the publisher serves it: "RETRACTED ARTICLE" across every page, a figure on each."""
    rng = np.random.default_rng(5)
    doc = pymupdf.open()
    for k in range(pages):
        page = doc.new_page(width=612, height=792)
        page.insert_text((72, 72), title if k == 0 else "Results", fontsize=12)
        grid = np.full((424, 648, 3), 255, np.uint8)
        for i in range(2):
            for j in range(3):
                grid[i * 224:i * 224 + 200, j * 224:j * 224 + 200] = synth.histology(rng, 200, 200)
        page.insert_image(pymupdf.Rect(90, 150, 522, 433), stream=cv2.imencode(".png", grid)[1].tobytes())
        page.insert_text((90, 455), f"Figure {k + 1}. Six fields.", fontsize=9)
        o = pymupdf.Point(80, 620)
        page.insert_text(o, "RETRACTED ARTICLE", fontsize=60, fontname="tibo", color=(0.6, 0.6, 0.6),
                         morph=(o, pymupdf.Matrix(45)))
    doc.save(path)
    doc.close()


def test_the_article_status_says_the_stamp_was_left_out(tmp_path):
    _stamped(tmp_path / "paper.pdf")
    src = sources.load(tmp_path / "paper.pdf", [], meta={"doi": "10.0/x"})
    assert src.paper.stamp_pages == 2
    assert src.files[0].status == ("analysed (publisher's retraction stamp taken off 2 pages before the figures "
                                   "were cut)")
    clean = tmp_path / "clean.pdf"
    _article(clean)
    assert sources.load(clean, [], meta={"doi": "10.0/x"}).files[0].status == "analysed"


def test_without_article_text_a_stamped_supplement_is_the_article(tmp_path):
    run = tmp_path
    (run / "supplements").mkdir()
    _stamped(run / "supplements" / "download.pdf")
    _supplement(run / "supplements" / "si.pdf", [])
    rep = {"sources": [
        {"name": "paper.pdf", "label": "Article", "kind": "article", "origin": "open access"},
        {"name": "download.pdf", "label": "Supplementary Information", "kind": "pdf", "origin": "PMC"},    # S1
        {"name": "si.pdf", "label": "Supplementary Information 2", "kind": "pdf", "origin": "PMC"},       # S2
    ]}
    (run / "report.json").write_text(json.dumps(rep))
    assert not (run / "source.pdf").exists()
    assert real_rescan.rejected_supplements(run, rep) == {1}
    assert real_rescan.copy_unchecked(str(run)) == "no source.pdf"
    assert sources.stamped_copy(run / "supplements" / "download.pdf")
    assert not sources.stamped_copy(run / "supplements" / "si.pdf")
    # the scan: no article PDF or XML to compare, so the stamp decides
    src = sources.load(None, [(run / "supplements" / "download.pdf", "Supplementary Information", "upload"),
                              (run / "supplements" / "si.pdf", "Supplementary Information 2", "upload")])
    status = {f.name: f.status for f in src.files}
    assert status["download.pdf"] == ("not analysed: another copy of the article itself (the publisher's "
                                      "retraction stamp on every page)")
    assert status["si.pdf"] == "analysed"
    # with article text, the text decides: a stamped supplement that is not the article stays
    _article(run / "source.pdf", "Another paper altogether")
    assert real_rescan.copy_unchecked(str(run)) == ""


# ------------------------------------------------------------------ --main-from-pdf on a PDF that cannot be cut

def test_a_recut_that_fails_keeps_the_saved_figures(tmp_path, monkeypatch, capsys):
    rng = np.random.default_rng(12)
    run = tmp_path / "runs" / "r"
    pic = np.hstack(_panels(rng))
    _saved_run(run, {"F1": pic})
    (run / "source.pdf").write_bytes(b"this is not a PDF")
    out, score, source, n_main = real_rescan.rescan_detail(str(run), main_from_pdf=True)
    assert source == "recut failed" and n_main == 1 and isinstance(score, int)
    cases = tmp_path / "cases.json"
    cases.write_text(json.dumps([{"doi": "R", "group": "retracted", "run": "r"}]))
    truth = tmp_path / "truth.json"
    truth.write_text(json.dumps({"R": {"image": ["1"], "split": "dev", "visible": "within"}}))
    monkeypatch.setattr(sys, "argv", ["real_rescan.py", "--cases", str(cases), "--home", str(tmp_path), "--truth",
                                      str(truth), "--jobs", "1", "--main-from-pdf", "always"])
    real_rescan.main()
    text = capsys.readouterr().out
    assert "recut failed for 1 of them, scored with their saved figures: R" in text
    assert "1 changed source" not in text
