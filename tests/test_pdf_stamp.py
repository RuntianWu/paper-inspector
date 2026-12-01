"""The publisher's "RETRACTED" stamp is taken off a retracted article's pages before its figures are cut: the stamp's
letters must not glue panels together or mask them as text, and nothing else on the page may change.  Pages without
a stamp take the old path untouched."""
from __future__ import annotations

import cv2
import numpy as np
import pymupdf
import pytest

from paperinspector import fetch, panels, pdfdoc, sources, synth

FIG = pymupdf.Rect(90, 150, 522, 433)       # a 2 x 3 grid of pictures with white gutters


def _png(img: np.ndarray) -> bytes:
    return cv2.imencode(".png", img)[1].tobytes()


def _grid(rows=2, cols=3, tile=200, gutter=24) -> np.ndarray:
    rng = np.random.default_rng(3)
    img = np.full((rows * tile + (rows - 1) * gutter, cols * tile + (cols - 1) * gutter, 3), 255, np.uint8)
    for r in range(rows):
        for c in range(cols):
            y, x = r * (tile + gutter), c * (tile + gutter)
            img[y:y + tile, x:x + tile] = synth.histology(rng, tile, tile)
    return img


def _stamp(text, size, angle, color, opacity=1.0, font="tibo", at=(80, 620)):
    def draw(doc, page, oc=0):
        o = pymupdf.Point(*at)
        page.insert_text(o, text, fontsize=size, fontname=font, color=color, fill_opacity=opacity,
                         morph=(o, pymupdf.Matrix(angle)), oc=oc)
    return draw


NATURE = _stamp("RETRACTED ARTICLE", 60, 45, (0.6, 0.6, 0.6))
STYLES = {
    "grey 60 pt": NATURE,
    "semi-transparent 72 pt": _stamp("RETRACTED", 72, 45, (0.5, 0.5, 0.5), 0.6, "hebo", (130, 560)),
    "red 80 pt": _stamp("RETRACTED", 80, 37, (1, 0, 0), 0.7, "tibo", (110, 520)),
    "light 30 pt": _stamp("ARTICLE IN PRESS", 30, 35, (0.83, 0.83, 0.83), 0.7, "helv", (180, 420)),
}


def _pdf(tmp_path, name, stamp=None, extra=None, rotate=0, pages=1):
    doc = pymupdf.open()
    for _ in range(pages):
        page = doc.new_page(width=612, height=792)
        page.insert_image(FIG, stream=_png(_grid()))
        page.insert_text((90, 455), "Figure 1. Six fields of the experiment.", fontsize=9)
        if extra:
            extra(doc, page)
        if stamp:
            stamp(doc, page)
        page.set_rotation(rotate)
    p = tmp_path / name
    doc.save(p)
    doc.close()
    return p


def _fig(path):
    paper = pdfdoc.load(path)
    assert len(paper.figures) == 1
    return paper, paper.figures[0]


def _words(page):
    return sorted(w[4] for w in page.get_text("words"))


@pytest.mark.parametrize("style", sorted(STYLES))
def test_stamp_is_taken_off_and_panels_come_apart(tmp_path, style):
    paper, f = _fig(_pdf(tmp_path, "stamped.pdf", STYLES[style]))
    _, twin = _fig(_pdf(tmp_path, "clean.pdf"))
    assert paper.stamp_pages == 1
    assert np.array_equal(f.image, twin.image)            # the picture as the authors placed it
    assert f.text_boxes == twin.text_boxes                 # no stamp word becomes a text mask
    assert f.image_boxes == twin.image_boxes and f.caption == twin.caption
    assert len(panels.segment(f)) == 6
    assert "RETRACTED" in paper.text or "IN PRESS" in paper.text   # text checks still read the page as it is


def test_stamp_glues_panels_when_left_on(tmp_path, monkeypatch):
    """Why the stamp goes: kept, its letters bridge the gutters and its words cover most panels."""
    monkeypatch.setattr(pdfdoc, "_stamp", lambda page: [])
    paper, f = _fig(_pdf(tmp_path, "stamped.pdf", NATURE))
    assert paper.stamp_pages == 0
    assert len(panels.segment(f)) < 6
    assert max(w * h for _, _, w, h in f.text_boxes) > 100 * 100


def test_stamp_in_a_watermark_layer_is_switched_off(tmp_path):
    def layered(doc, page):
        oc = doc.add_ocg("Watermark", on=True)
        doc.xref_set_key(oc, "Usage", "<</View <</ViewState /ON>> /Print <</PrintState /ON>>>>")
        NATURE(doc, page, oc=oc)
    p = _pdf(tmp_path, "layer.pdf", layered)
    paper, f = _fig(p)
    _, twin = _fig(_pdf(tmp_path, "clean.pdf"))
    assert paper.stamp_pages == 1
    assert np.array_equal(f.image, twin.image) and f.text_boxes == twin.text_boxes
    doc = pymupdf.open(p)
    stamps = {0: pdfdoc._stamp(doc[0])}
    work, clean = pdfdoc._unstamped(doc, p, stamps)
    assert clean == {0}
    assert work[0].read_contents() == doc[0].read_contents()      # switched off, not rewritten
    assert "RETRACTED" not in work[0].get_text()


def test_stamp_in_a_form_shared_by_pages(tmp_path):
    """Nature draws the stamp as a form object that every page shows, turned and enlarged by the page."""
    src = pymupdf.open()
    sp = src.new_page(width=300, height=40)
    sp.insert_text((4, 30), "RETRACTED ARTICLE", fontsize=24, fontname="tibo", color=(0.58, 0.58, 0.58))

    def form(doc, page):
        page.show_pdf_page(pymupdf.Rect(60, 130, 560, 630), src, 0, rotate=45)
    p = _pdf(tmp_path, "form.pdf", form, pages=2)
    paper = pdfdoc.load(p)
    _, twin = _fig(_pdf(tmp_path, "clean.pdf"))
    assert paper.stamp_pages == 2 and len(paper.figures) == 2
    for f in paper.figures:
        assert np.array_equal(f.image, twin.image) and f.text_boxes == twin.text_boxes
    doc = pymupdf.open(p)
    assert all("RETRACTED" in pg.get_text() for pg in doc)


@pytest.mark.parametrize("rotate", [90, 270])
def test_stamp_on_a_turned_page(tmp_path, rotate):
    paper, f = _fig(_pdf(tmp_path, "rot.pdf", NATURE, rotate=rotate))
    _, twin = _fig(_pdf(tmp_path, "rot_clean.pdf", rotate=rotate))
    assert paper.stamp_pages == 1
    assert f.image.shape == twin.image.shape and f.image.shape[0] > f.image.shape[1]   # turned like the page
    assert np.array_equal(f.image, twin.image) and f.text_boxes == twin.text_boxes
    assert len(panels.segment(f)) == 6


def _labels(doc, page):
    """Text that is not a stamp: small turned lane labels, a large title, axis titles turned by 90 degrees."""
    for k, x in enumerate((110, 260, 410)):
        o = pymupdf.Point(x, 175)
        page.insert_text(o, f"UKF-NB-{k}", fontsize=8, morph=(o, pymupdf.Matrix(45)))
    page.insert_text((60, 90), "A large title", fontsize=40)
    page.insert_text((100, 400), "Relative intensity", fontsize=12, rotate=90)
    page.insert_text((60, 700), "Big axis", fontsize=30, rotate=90)


def test_other_text_is_no_stamp(tmp_path, monkeypatch):
    p = _pdf(tmp_path, "labels.pdf", extra=_labels)
    doc = pymupdf.open(p)
    assert pdfdoc._stamp(doc[0]) == []
    monkeypatch.setattr(pdfdoc, "_unstamped", lambda *a: pytest.fail("a page without a stamp was touched"))
    paper, f = _fig(p)
    assert paper.stamp_pages == 0
    assert len(f.text_boxes) >= 5


def test_other_text_stays_when_the_stamp_goes(tmp_path):
    p = _pdf(tmp_path, "both.pdf", NATURE, extra=_labels)
    paper, f = _fig(p)
    _, twin = _fig(_pdf(tmp_path, "labels.pdf", extra=_labels))
    assert paper.stamp_pages == 1
    assert f.text_boxes == twin.text_boxes and np.array_equal(f.image, twin.image)
    doc = pymupdf.open(p)
    work, clean = pdfdoc._unstamped(doc, p, {0: pdfdoc._stamp(doc[0])})
    assert clean == {0}
    assert _words(work[0]) == sorted(w for w in _words(doc[0]) if w not in ("RETRACTED", "ARTICLE"))


def test_labels_under_the_stamp_letters_stay(tmp_path):
    """Redaction would drop every character whose box meets a redaction box; a turned letter's box is a 70 pt
    square.  Labels sitting right under the stamp's letters must keep every character."""
    doc = pymupdf.open(_pdf(tmp_path, "probe.pdf", NATURE))
    centres = [((c[3][0] + c[3][2]) / 2, (c[3][1] + c[3][3]) / 2) for s in doc[0].get_texttrace()
               if s["size"] > 30 for c in s["chars"] if chr(c[0]).strip()]
    centres = [(x, y) for x, y in centres if FIG.contains(pymupdf.Point(x, y))]
    assert len(centres) >= 6

    def labels(doc, page):
        for k, (x, y) in enumerate(centres):
            page.insert_text((x - 8, y + 3), f"L{k}x", fontsize=9, color=(1, 1, 1))
    p = _pdf(tmp_path, "under.pdf", NATURE, extra=labels)
    paper, f = _fig(p)
    _, twin = _fig(_pdf(tmp_path, "under_clean.pdf", extra=labels))
    assert paper.stamp_pages == 1
    assert f.text_boxes == twin.text_boxes and len(f.text_boxes) >= len(centres)
    assert np.array_equal(f.image, twin.image)


def test_unstamped_pdf_renders_as_before(tmp_path, monkeypatch):
    monkeypatch.setattr(pdfdoc, "_unstamped", lambda *a: pytest.fail("a page without a stamp was touched"))
    p = _pdf(tmp_path, "clean.pdf")
    paper, f = _fig(p)
    assert paper.stamp_pages == 0
    page = pymupdf.open(p)[0]
    clip = pymupdf.Rect(page.get_image_info()[0]["bbox"])
    pix = page.get_pixmap(clip=clip, dpi=int(f.dpi), alpha=False, colorspace=pymupdf.csRGB)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    assert np.array_equal(f.image, cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR))
    assert len(f.text_boxes) == 0 and len(f.image_refs) == 1


def test_image_input_has_no_stamp_pages(tmp_path):
    p = tmp_path / "f.png"
    p.write_bytes(_png(_grid()))
    paper = pdfdoc.load(p)
    assert paper.stamp_pages == 0 and paper.stamp_text == ""


def test_same_embedded_pictures_after_removal(tmp_path):
    p = _pdf(tmp_path, "stamped.pdf", NATURE)
    paper, f = _fig(p)
    info = pymupdf.open(p)[0].get_image_info(hashes=True, xrefs=True)
    assert [(r["xref"], r["digest"]) for r in f.image_refs] == [(i["xref"], i["digest"].hex()) for i in info]


def test_failed_removal_leaves_the_page_but_not_its_stamp_words(tmp_path, monkeypatch):
    p = _pdf(tmp_path, "stamped.pdf", NATURE)
    monkeypatch.setattr(pdfdoc, "_stamp", lambda page: [])
    _, old = _fig(p)
    monkeypatch.undo()

    def boom(*a):
        raise RuntimeError("filter failed")
    monkeypatch.setattr(pdfdoc, "_strip_stamp", boom)
    paper, f = _fig(p)
    _, twin = _fig(_pdf(tmp_path, "clean.pdf"))
    assert paper.stamp_pages == 0 and paper.stamp_text == ""     # nothing was taken off
    assert np.array_equal(f.image, old.image)            # the page as it was
    assert f.text_boxes == twin.text_boxes                # but no stamp word masks a panel


def _letter_by_letter(doc, page):
    """A stamp drawn one letter at a time, each its own text object."""
    o, d = pymupdf.Point(100, 600), pymupdf.Point(0.7071, -0.7071)
    for ch in "RETRACTED":
        page.insert_text(o, ch, fontsize=64, fontname="tibo", color=(0.6, 0.6, 0.6), morph=(o, pymupdf.Matrix(45)))
        o = o + d * pymupdf.get_text_length(ch, fontname="tibo", fontsize=64)


def test_stamp_drawn_letter_by_letter(tmp_path, monkeypatch):
    p = _pdf(tmp_path, "letters.pdf", _letter_by_letter)
    doc = pymupdf.open(p)
    assert [len(w) for w in pdfdoc._stamp(doc[0])] == [9]          # one word of nine letters
    paper, f = _fig(p)
    _, twin = _fig(_pdf(tmp_path, "clean.pdf"))
    assert paper.stamp_pages == 1
    assert np.array_equal(f.image, twin.image) and f.text_boxes == twin.text_boxes

    monkeypatch.setattr(pdfdoc, "_strip_stamp", lambda *a: 0)       # removal does nothing: the page keeps its stamp
    paper, f = _fig(p)
    assert paper.stamp_pages == 0 and f.text_boxes == twin.text_boxes


def _turned(text, size, angle, at, color=(0, 0, 0), oc=0):
    """Large turned text that is not a stamp: a label, a column header, a symbol."""
    def draw(doc, page):
        o = pymupdf.Point(*at)
        page.insert_text(o, text, fontsize=size, fontname="hebo", color=color, morph=(o, pymupdf.Matrix(angle)), oc=oc)
    return draw


def _untouched(monkeypatch):
    monkeypatch.setattr(pdfdoc, "_unstamped", lambda *a: pytest.fail("a page without a stamp was touched"))


def test_slide_header_row_is_no_stamp(tmp_path, monkeypatch):
    """A slide's heatmap with four 22 pt column labels turned by 45 degrees: each label is its own short run, however
    far the row of them reaches."""
    doc = pymupdf.open()
    page = doc.new_page(width=720, height=540)
    page.insert_image(pymupdf.Rect(100, 200, 620, 500), stream=_png(_grid(2, 4, 150, 20)))
    for k, name in enumerate(["Control", "siRNA-1", "siRNA-2", "Rescue"]):
        _turned(name, 22, -45, (130 + k * 130, 190))(doc, page)
    page.insert_text((100, 520), "Figure S1. Heatmap.", fontsize=12)
    p = tmp_path / "slide.pdf"
    doc.save(p)
    assert pdfdoc._stamp(pymupdf.open(p)[0]) == []
    _untouched(monkeypatch)
    paper, f = _fig(p)
    assert paper.stamp_pages == 0 and len(f.text_boxes) == 4


def test_turned_glyphs_far_apart_are_no_stamp(tmp_path, monkeypatch):
    def glyphs(doc, page):
        for x in (120, 470):
            _turned("N", 24, 30, (x, 300), color=(1, 1, 0))(doc, page)
    p = _pdf(tmp_path, "glyphs.pdf", extra=glyphs)
    assert pdfdoc._stamp(pymupdf.open(p)[0]) == []
    _untouched(monkeypatch)
    paper, f = _fig(p)
    assert paper.stamp_pages == 0 and len(f.text_boxes) == 2


def test_large_turned_word_is_no_stamp(tmp_path, monkeypatch):
    """A 36 pt word turned by 20 degrees reaches across 0.15 of the page diagonal; the smallest stamp seen, 0.28."""
    p = _pdf(tmp_path, "word.pdf", extra=_turned("Tumour", 36, 20, (300, 300), color=(1, 1, 1)))
    assert pdfdoc._stamp(pymupdf.open(p)[0]) == []
    _untouched(monkeypatch)
    paper, f = _fig(p)
    assert paper.stamp_pages == 0 and len(f.text_boxes) == 1


@pytest.mark.parametrize("size,angle", [(22, -30), (20, -45), (36, 20), (28, 60), (22, 45)])
def test_turned_label_in_a_stamped_figure_stays(tmp_path, size, angle):
    """A large turned label inside the figure, in another direction or in the stamp's own: only the stamp's glyphs
    go, so the label keeps its pixels and its text box."""
    label = _turned("Tumour", size, angle, (300, 300), color=(1, 1, 1))
    p = _pdf(tmp_path, "stamped.pdf", NATURE, extra=label)
    assert [len(w) for w in pdfdoc._stamp(pymupdf.open(p)[0])] == [9, 7]
    paper, f = _fig(p)
    _, twin = _fig(_pdf(tmp_path, "twin.pdf", extra=label))
    _, bare = _fig(_pdf(tmp_path, "bare.pdf"))
    assert paper.stamp_pages == 1
    assert np.array_equal(f.image, twin.image) and not np.array_equal(f.image, bare.image)
    assert f.text_boxes == twin.text_boxes and len(f.text_boxes) == 1


def test_page_that_would_lose_a_label_is_read_as_it_was(tmp_path, monkeypatch):
    """Should the filter take a label with the stamp, the label's lost ink beside the stamp's letters keeps the page
    from being used: it is read untouched, label and stamp.  (The label is as large as the smallest stamp, so the
    filter weighs its glyphs at all.)"""
    label = _turned("Tumour", 30, -30, (300, 300), color=(1, 1, 1))
    p = _pdf(tmp_path, "stamped.pdf", NATURE, extra=label)
    doc = pymupdf.open(p)
    stamps = {0: pdfdoc._stamp(doc[0])}
    monkeypatch.setattr(pdfdoc, "_is_stamp_glyph", lambda *a: True)     # every large turned glyph goes
    work, clean = pdfdoc._unstamped(doc, p, stamps)
    assert "Tumour" not in work[0].get_text() and "RETRACTED" not in work[0].get_text()
    assert not pdfdoc._same_beside(doc[0], work[0], [r for w in stamps[0] for r in w])
    assert clean == set()
    monkeypatch.undo()
    monkeypatch.setattr(pdfdoc, "_stamp", lambda page: [])
    _, kept = _fig(p)
    monkeypatch.undo()
    monkeypatch.setattr(pdfdoc, "_is_stamp_glyph", lambda *a: True)
    paper, f = _fig(p)
    assert paper.stamp_pages == 0 and np.array_equal(f.image, kept.image)


def _one_line(*items):
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    for text, size, at in items:
        page.insert_text(at, text, fontsize=size)
    return doc


@pytest.mark.parametrize("after,same", [
    ([("x", 9, (100.3, 700)), ("i", 20, (300, 500)), ("Tumour", 20, (300, 600))], True),     # a letter nudged
    ([("x", 9, (100, 700)), ("Tumour", 20, (300, 600))], False),                             # a 20 pt letter lost
    ([("x", 9, (100, 700)), ("i", 20, (300, 500))], False)])                                 # a 20 pt word lost
def test_pixel_guard_lets_edges_through_but_not_a_lost_letter(after, same):
    before = _one_line(("x", 9, (100, 700)), ("i", 20, (300, 500)), ("Tumour", 20, (300, 600)))
    assert pdfdoc._same_beside(before[0], _one_line(*after)[0], []) == same


def test_watermark_layer_holding_a_label_stays_on(tmp_path):
    """A layer is switched off only when it holds the stamp and nothing else; here it also holds a label, so the
    stamp's glyphs are filtered out instead and the label stays."""
    def layered(doc, page):
        oc = doc.add_ocg("Watermark", on=True)
        NATURE(doc, page, oc=oc)
        _turned("Tumour", 22, -30, (300, 300), color=(1, 1, 1), oc=oc)(doc, page)
    p = _pdf(tmp_path, "layer.pdf", layered)
    doc = pymupdf.open(p)
    work, clean = pdfdoc._unstamped(doc, p, {0: pdfdoc._stamp(doc[0])})
    assert clean == {0}
    assert work[0].read_contents() != doc[0].read_contents()                     # filtered, not switched off
    assert _words(work[0]) == sorted(w for w in _words(doc[0]) if w not in ("RETRACTED", "ARTICLE"))
    paper, f = _fig(p)
    _, twin = _fig(_pdf(tmp_path, "twin.pdf", extra=_turned("Tumour", 22, -30, (300, 300), color=(1, 1, 1))))
    assert paper.stamp_pages == 1 and np.array_equal(f.image, twin.image) and f.text_boxes == twin.text_boxes


# ------------------------------------------------------------------ what the stamp says

@pytest.mark.parametrize("style,text", [("grey 60 pt", "RETRACTED ARTICLE"), ("red 80 pt", "RETRACTED"),
                                        ("light 30 pt", "ARTICLE IN PRESS")])
def test_stamp_text_is_read_from_its_letters(tmp_path, style, text):
    p = _pdf(tmp_path, "stamped.pdf", STYLES[style], pages=2)
    assert pdfdoc.stamp_texts(pymupdf.open(p)[0]) == [text]
    paper = pdfdoc.load(p)
    assert paper.stamp_pages == 2 and paper.stamp_text == text
    clean = _pdf(tmp_path, "clean.pdf")
    assert pdfdoc.stamp_texts(pymupdf.open(clean)[0]) == [] and pdfdoc.load(clean).stamp_text == ""


def test_stamp_text_is_the_most_common_on_the_pages_it_left(tmp_path):
    doc = pymupdf.open()
    for k, mark in enumerate(["RETRACTED", "DRAFT", "RETRACTED"]):
        page = doc.new_page(width=612, height=792)
        page.insert_image(FIG, stream=_png(_grid()))
        page.insert_text((90, 455), f"Figure {k + 1}. Six fields.", fontsize=9)
        _stamp(mark, 72, 45, (0.6, 0.6, 0.6), at=(130, 560))(doc, page)
    p = tmp_path / "mixed.pdf"
    doc.save(p)
    paper = pdfdoc.load(p)
    assert paper.stamp_pages == 3 and paper.stamp_text == "RETRACTED"


@pytest.mark.parametrize("text,retraction", [
    ("RETRACTED ARTICLE", True), ("Retracted", True), ("R E T R A C T E D", True),
    ("THIS ARTICLE HAS BEEN RETRACTED", True), ("ARTICLE IN PRESS", False), ("DRAFT", False),
    ("UNCORRECTED PROOF", False), ("", False)])
def test_only_a_stamp_that_says_so_is_a_retraction(text, retraction):
    assert pdfdoc.is_retraction(text) == retraction


WATERMARKS = {"UNCORRECTED PROOF": 54, "CONFIDENTIAL": 60, "DRAFT": 100, "ACCEPTED MANUSCRIPT": 50}     # pt


def _marked(tmp_path, name, mark, pages=2):
    """A PDF with a large light diagonal watermark on every page, which is no retraction stamp."""
    return _pdf(tmp_path, name, _stamp(mark, WATERMARKS[mark], 45, (0.85, 0.85, 0.85), font="hebo", at=(60, 660)),
                pages=pages)


@pytest.mark.parametrize("mark", WATERMARKS)
def test_other_watermark_goes_but_is_not_called_a_retraction_stamp(tmp_path, mark):
    """Removal does not read the text: any large diagonal watermark glues panels the same way.  The report names it
    for what it says, and only a retraction stamp makes a PDF the retracted article's own copy."""
    p = _marked(tmp_path, "paper.pdf", mark)
    src = sources.load(p, [], meta={"doi": "10.0/x"})
    assert src.paper.stamp_pages == 2 and src.paper.stamp_text == mark
    assert src.files[0].status == (f'analysed (a large diagonal watermark ("{mark}") taken off 2 pages before the '
                                   'figures were cut)')
    assert not sources.stamped_copy(p)
    _, twin = _fig(_pdf(tmp_path, "clean.pdf"))
    assert len(src.paper.figures) == 2
    for f in src.paper.figures:
        assert np.array_equal(f.image, twin.image) and f.text_boxes == twin.text_boxes


def test_watermark_without_readable_text_is_not_quoted(tmp_path, monkeypatch):
    p = _marked(tmp_path, "paper.pdf", "DRAFT")
    monkeypatch.setattr(pdfdoc, "stamp_texts", lambda page: ["�" * 5])     # a font with no character map
    src = sources.load(p, [], meta={"doi": "10.0/x"})
    assert src.files[0].status == "analysed (a large diagonal watermark taken off 2 pages before the figures were cut)"
    assert not sources.stamped_copy(p)


def _scan(tmp_path):
    """An article PDF without text (a scan), so a supplement's text cannot be compared with it."""
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_image(page.rect, stream=_png(_grid()))
    p = tmp_path / "scan.pdf"
    doc.save(p)
    return p


def test_watermarked_supplement_is_no_copy_of_the_article(tmp_path):
    supp = _marked(tmp_path, "supp_draft.pdf", "DRAFT")
    retracted = _pdf(tmp_path, "download.pdf", NATURE, pages=2)
    assert not sources.stamped_copy(supp) and sources.stamped_copy(retracted)
    src = sources.load(_scan(tmp_path), [(supp, "Supplementary Figures", "upload"),
                                         (retracted, "Supplementary Information", "upload")], meta={"doi": "10.0/x"})
    status = {f.name: f.status for f in src.files}
    assert status["supp_draft.pdf"] == ('analysed (a large diagonal watermark ("DRAFT") taken off 2 pages before the '
                                        'figures were cut)')
    assert status["download.pdf"] == ("not analysed: another copy of the article itself (the publisher's retraction "
                                      "stamp on every page)")
    assert any(f.id.startswith("S1-") for f in src.paper.figures)


def test_the_fetch_keeps_a_watermarked_supplement(tmp_path):
    (tmp_path / "supplements").mkdir()
    _marked(tmp_path / "supplements", "draft.pdf", "DRAFT")
    _pdf(tmp_path / "supplements", "download.pdf", NATURE, pages=2)
    b = fetch.Bundle("10.0/x", tmp_path)
    b.supplements = [{"file": f"supplements/{n}", "name": n, "label": "Supplementary Information", "source": "PMC",
                      "status": "downloaded"} for n in ("download.pdf", "draft.pdf")]
    fetch._drop_article_copies(b)
    assert [s["name"] for s in b.supplements] == ["draft.pdf"]
    assert b.log == ["PMC: download.pdf carries the retraction stamp on every page; it is another copy of the "
                     "article, skipped"]


# ------------------------------------------------------------------ labels beside the stamp, labels as long as one

def _joined(tmp_path, name, where, label, stamp=True):
    """A figure under the whole stamp, with a large turned label drawn just before the stamp's first letter or just
    after its last, in the stamp's direction and a letter or so away."""
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_image(pymupdf.Rect(40, 40, 572, 752), stream=_png(_grid(3, 3, 200, 24)))
    if where == "before":
        label(doc, page)
    if stamp:
        NATURE(doc, page)
    if where == "after":
        label(doc, page)
    page.insert_text((40, 770), "Figure 1. Nine fields.", fontsize=9)
    p = tmp_path / name
    doc.save(p)
    doc.close()
    return p


@pytest.mark.parametrize("where,at", [("after", (470, 140)), ("before", (30, 720))])
@pytest.mark.parametrize("text,size,font", [("Tumour", 36, "tibo"),       # the stamp's font at another size
                                            ("KO", 60, "hebo")])          # the stamp's size in another font
def test_label_drawn_beside_the_stamp_is_no_part_of_it(tmp_path, where, at, text, size, font):
    label = _stamp(text, size, 45, (1, 1, 1), font=font, at=at)
    p = _joined(tmp_path, "joined.pdf", where, label)
    doc = pymupdf.open(p)
    assert [len(w) for w in pdfdoc._stamp(doc[0])] == [9, 7]
    assert pdfdoc.stamp_texts(doc[0]) == ["RETRACTED ARTICLE"]
    paper, f = _fig(p)
    _, twin = _fig(_joined(tmp_path, "twin.pdf", where, label, stamp=False))
    assert paper.stamp_pages == 1 and paper.stamp_text == "RETRACTED ARTICLE"
    assert np.array_equal(f.image, twin.image)                     # the label keeps its pixels
    assert f.text_boxes == twin.text_boxes and len(f.text_boxes) == 1



def _traced(page, spans):
    """The page as the stamp detector sees it, with its text trace replaced."""
    class Traced:
        rect, derotation_matrix = page.rect, page.derotation_matrix

        def get_texttrace(self):
            return spans
    return Traced()


def test_font_subsets_of_one_font_are_one_run(tmp_path):
    """A producer may embed a subset of the font per text object ("AAAAAA+Times-Bold", "BBBBBB+Times-Bold"): a
    stamp drawn letter by letter stays one run.  Along its line even two fonts stay one run (a stamp may come in two
    fonts); only a change of font off the line ends it (a label beside the stamp)."""
    page = pymupdf.open(_pdf(tmp_path, "letters.pdf", _letter_by_letter))[0]
    spans = page.get_texttrace()
    assert [len(w) for w in pdfdoc._stamp(_traced(page, spans))] == [9]
    for k, s in enumerate(spans):
        s["font"] = chr(65 + k % 26) * 6 + "+" + s["font"]
    assert [len(w) for w in pdfdoc._stamp(_traced(page, spans))] == [9]
    for k, s in enumerate(spans):
        s["font"] = ("Times-Bold", "Helvetica-Bold")[k % 2]
    assert [len(w) for w in pdfdoc._stamp(_traced(page, spans))] == [9]

@pytest.mark.parametrize("width,height,text,size,angle,at", [
    (720, 540, "Phosphorylated ERK1/2 level", 20, 45, (200, 420)),      # a slide's category label under a chart
    (720, 540, "Relative expression", 20, 45, (240, 400)),
    (612, 792, "Tumour volume (mm3)", 24, 30, (150, 600)),               # a letter page's turned axis label
    (612, 792, "Relative tumour volume", 20, 30, (150, 600))])
def test_long_turned_label_is_no_stamp(tmp_path, monkeypatch, width, height, text, size, angle, at):
    """Long labels at 20-24 pt reach across 0.2-0.3 of the page diagonal, as far as a stamp does; every stamp seen is
    30 pt or more, so a label this size is never one."""
    doc = pymupdf.open()
    page = doc.new_page(width=width, height=height)
    page.insert_image(pymupdf.Rect(40, 40, width - 40, height - 60), stream=_png(_grid(2, 4, 150, 20)))
    o = pymupdf.Point(*at)
    page.insert_text(o, text, fontsize=size, morph=(o, pymupdf.Matrix(angle)))
    page.insert_text((40, height - 20), "Figure S1. Panels with their conditions.", fontsize=12)
    p = tmp_path / "label.pdf"
    doc.save(p)
    assert pdfdoc._stamp(pymupdf.open(p)[0]) == []
    monkeypatch.setattr(pdfdoc, "STAMP_MIN_PT", 20.0)          # long enough: only its size tells it from a stamp
    assert pdfdoc._stamp(pymupdf.open(p)[0]) != []
    monkeypatch.undo()
    _untouched(monkeypatch)
    paper, f = _fig(p)
    assert paper.stamp_pages == 0 and paper.stamp_text == ""
    assert f.text_boxes                                         # the label stays a text mask


def _small_caps(doc, page):
    """"RETRACTED ARTICLE" in small capitals: each first letter at 60 pt and the rest at 45 pt, drawn letter by
    letter along one line."""
    import math
    font, (x, y) = pymupdf.Font("tibo"), (80.0, 620.0)
    c, s = math.cos(math.radians(45)), math.sin(math.radians(45))
    for word in ("RETRACTED", "ARTICLE"):
        for i, ch in enumerate(word):
            size = 60 if i == 0 else 45
            _stamp(ch, size, 45, (0.6, 0.6, 0.6), at=(x, y))(doc, page)
            adv = font.text_length(ch, fontsize=size)
            x, y = x + adv * c, y - adv * s
        adv = font.text_length(" ", fontsize=60)
        x, y = x + adv * c, y - adv * s


def _two_fonts(doc, page):
    """A stamp whose two words come in two fonts, one after the other along one line."""
    import math
    c, s = math.cos(math.radians(45)), math.sin(math.radians(45))
    adv = pymupdf.Font("tibo").text_length("RETRACTED ", fontsize=30)
    _stamp("RETRACTED ", 30, 45, (0.6, 0.6, 0.6), at=(150, 560))(doc, page)
    _stamp("ARTICLE", 30, 45, (0.6, 0.6, 0.6), font="hebo", at=(150 + adv * c, 560 - adv * s))(doc, page)


@pytest.mark.parametrize("draw", [_small_caps, _two_fonts], ids=["small capitals", "two fonts"])
def test_stamp_changing_size_or_font_along_its_line_is_one_stamp(tmp_path, draw):
    """Along its line a stamp may change size (small capitals) or font: it stays one run, is taken off whole and is
    still a retraction stamp (labels beside it, off its line, are not: test_label_drawn_beside_the_stamp...)."""
    p = _pdf(tmp_path, "stamped.pdf", draw, pages=2)
    page = pymupdf.open(p)[0]
    assert len(pdfdoc._stamp_runs(page)) == 1
    paper = pdfdoc.load(p)
    assert paper.stamp_pages == 2 and pdfdoc.is_retraction(paper.stamp_text)
    assert sources.stamped_copy(p)
    work, clean = pdfdoc._unstamped(pymupdf.open(p), p, {0: pdfdoc._stamp(page)})
    assert clean == {0} and not [chr(c[0]) for s in work[0].get_texttrace() if s["size"] >= pdfdoc.STAMP_MIN_PT
                                 for c in s["chars"] if pdfdoc._letter(c[0])]


def test_stamp_in_two_lines_is_named_by_its_retraction_line(tmp_path):
    """"THIS ARTICLE HAS BEEN" over "RETRACTED": two runs as many times each; the stamp is named by the one that
    says retracted, so the status and stamped_copy agree."""
    def two_lines(doc, page):
        _stamp("THIS ARTICLE HAS BEEN", 44, 45, (0.6, 0.6, 0.6), at=(60, 560))(doc, page)
        _stamp("RETRACTED", 60, 45, (0.6, 0.6, 0.6), at=(160, 640))(doc, page)
    p = _pdf(tmp_path, "stamped.pdf", two_lines, pages=2)
    paper = pdfdoc.load(p)
    assert paper.stamp_pages == 2 and paper.stamp_text == "RETRACTED" and sources.stamped_copy(p)
    assert "retraction stamp" in sources._stamp_note(paper)
