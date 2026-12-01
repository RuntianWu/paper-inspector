"""Read a paper: text per page, the figures (raster images placed on pages) and their captions.

A figure is the union of the raster images that sit together on a page, rendered at about the resolution the authors
embedded, so tiny western-blot bands keep their pixels.  Captions ("Figure 3.", "Fig. S2 |") name the figures; a
figure without a readable caption is called by its page.

A retracted article's PDF carries the publisher's stamp, "RETRACTED ARTICLE" printed large and diagonally across every
page.  Its letters bridge the white gutters between panels and its words would mask most of a panel, so the stamp is
taken off a copy of those pages before captions are read and figures rendered.  The text of the paper is read first,
with the stamp, so text checks see the PDF as it is.  Any large diagonal watermark ("ARTICLE IN PRESS", "DRAFT") is
taken off the same way; its text (`Paper.stamp_text`) tells a retraction stamp from the rest.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pymupdf

from .imgutil import read_image
from .models import Box, Figure, Paper

CAPTION_RE = re.compile(r"^\s*(?:Supplementa(?:l|ry)\s+)?(fig(?:ure)?s?)\.?\s*(S?\d+)\s*[\.:|\-–—)]?", re.I)
DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\"<>,;]+)", re.I)
MIN_SIDE_PT = 40          # smaller placements are logos, icons, equation bits
MIN_AREA_PT = 60 * 60
MAX_DPI, MIN_DPI = 300, 150
MAX_PIXELS = 40_000_000   # one rendered figure; a tiny image stretched over a poster-sized page must not take GBs
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".gif"}
# The stamp: text at least this large, turned at least this far off both axes, in one run of at least this many
# letters that reaches across at least this share of the page diagonal.  Stamps seen are 30-115 pt at 35-45 degrees,
# runs of 9-17 letters across 0.28-0.69 of the diagonal; turned figure labels are 4-9 pt, axis titles are turned by
# 90 degrees, a large turned word ("Tumour" at 36 pt) reaches across 0.15, and a slide's or a chart's long category
# label ("Phosphorylated ERK1/2 level", 20-24 pt at 30-45 degrees) may reach across 0.3, so it is too small to count.
STAMP_MIN_PT = 28.0
STAMP_MIN_TILT = 10.0
STAMP_MIN_LETTERS = 4
STAMP_MIN_RUN = 0.2
# A letter off the run's line (more than half a letter from it) in another font, or more than this much larger or
# smaller than the letter before it, is a label beside the stamp and starts a run of its own; along the line a stamp
# may change size or font (small capitals, two fonts).
STAMP_SIZE_STEP = 0.1
# The stamp's text says whether it is a retraction stamp or some other watermark ("ARTICLE IN PRESS", "DRAFT").
RETRACTION_RE = re.compile(r"retract", re.I)
# Beside the stamp, a removal may turn the edge pixels of a letter (patches of up to 16 px at 36 dpi on dev, which
# gain as much ink as they lose); a lost 20 pt letter or word only loses ink, over 10-290 px.
SAME_MAX_PATCH = 10


def load(path: str | Path) -> Paper:
    path = Path(path)
    if path.suffix.lower() in IMAGE_SUFFIXES:
        return _load_image(path)
    return _load_pdf(path)


def _load_image(path: Path) -> Paper:
    img = read_image(path)
    if img is None:
        raise ValueError(f"cannot read image {path.name}")
    h, w = img.shape[:2]
    fig = Figure(id="F1", label=path.stem, page=1, page_box=Box(0, 0, w, h), image=img, dpi=72)
    paper = Paper(source=path.name, title=path.stem, pages=[""], figures=[fig], page_count=1)
    paper.stamp_pages = 0               # type: ignore[attr-defined]
    paper.stamp_text = ""               # type: ignore[attr-defined]
    return paper


def _load_pdf(path: Path) -> Paper:
    doc = pymupdf.open(str(path))
    paper = Paper(source=path.name, page_count=doc.page_count)
    paper.pages = [p.get_text("text") for p in doc]
    paper.title = _title(doc)
    m = DOI_RE.search(" ".join(paper.pages[:2]))
    paper.doi = m.group(1).rstrip(".)") if m else ""

    stamps = {pno: s for pno in range(doc.page_count) if (s := _stamp(doc[pno]))}
    work, clean = _unstamped(doc, path, stamps) if stamps else (None, set())
    paper.stamp_pages = len(clean)      # type: ignore[attr-defined]
    texts = Counter(t for pno in sorted(clean) for t in stamp_texts(doc[pno]))
    # a stamp drawn in two runs ("THIS ARTICLE HAS BEEN" / "RETRACTED") is named by its retraction line
    paper.stamp_text = next((t for t, _ in texts.most_common() if is_retraction(t)),     # type: ignore[attr-defined]
                            texts.most_common(1)[0][0] if texts else "")

    def page_at(pno: int) -> pymupdf.Page:
        return work[pno] if pno in clean else doc[pno]

    captions = [_captions(page_at(pno)) for pno in range(doc.page_count)]
    figs: list[Figure] = []
    for pno in range(doc.page_count):
        page = page_at(pno)
        regions = _image_regions(page)
        if not regions:
            continue
        drop = _stamp_words(page, stamps[pno]) if pno in stamps and pno not in clean else []
        caps = captions[pno]
        owner = _assign_captions(regions, caps)
        if not caps and pno + 1 < doc.page_count:       # full-page figure, legend at the top of the next page
            nxt = [c for c in captions[pno + 1] if c[0].y0 < _bounds(doc[pno + 1]).height * 0.3]
            if nxt and len(regions) == 1:
                owner = {0: nxt[0]}
        grouped: dict[int, list[pymupdf.Rect]] = {}
        loose: list[pymupdf.Rect] = []
        for i, r in enumerate(regions):
            cap = owner.get(i)
            if cap is None:
                loose.append(r)
            else:
                grouped.setdefault(id(cap), []).append(r)
        by_id = {id(c): c for c in caps}
        if not caps and owner:
            by_id = {id(owner[0]): owner[0]}
        for key, rects in grouped.items():
            cap = by_id[key]
            figs.append(_render(page, _union(rects), cap[1], cap[2], drop))
        for k, r in enumerate(loose):
            figs.append(_render(page, r, "", "", drop))

    _name_figures(figs)
    paper.figures = figs
    if work is not None:
        work.close()
    doc.close()
    return paper


def _title(doc: pymupdf.Document) -> str:
    t = (doc.metadata or {}).get("title") or ""
    if len(t) > 12 and not t.lower().endswith((".pdf", ".doc", ".docx")):
        return t.strip()
    if doc.page_count == 0:
        return ""
    best, size = "", 0.0
    for b in doc[0].get_text("dict").get("blocks", []):
        for line in b.get("lines", []):
            for s in line.get("spans", []):
                txt = s.get("text", "").strip()
                if len(txt) > 8 and s.get("size", 0) > size + 0.5:
                    best, size = txt, s["size"]
                elif len(txt) > 3 and abs(s.get("size", 0) - size) < 0.5 and best and len(best) < 250:
                    best += " " + txt
    return best[:300]


def _captions(page: pymupdf.Page) -> list[tuple[pymupdf.Rect, str, str]]:
    """[(rect, number, caption text)] for each block that starts like a figure legend."""
    out = []
    for b in page.get_text("blocks"):
        if b[6] != 0:
            continue
        text = " ".join(b[4].split())
        m = CAPTION_RE.match(text)
        if not m:
            continue
        rest = text[m.end():].lstrip()
        # body text says "Figure 2 shows" / "Fig. 3A and B"; a legend continues with a capital or a bold title
        if rest[:1].islower() or re.match(r"^[A-H](?:[\s,–-]|$)", rest[:2]) and len(text) < 60:
            continue
        out.append((pymupdf.Rect(b[:4]), m.group(2).upper(), text))
    return out


def _bounds(page: pymupdf.Page) -> pymupdf.Rect:
    """The page in unrotated coordinates.  Image boxes and text blocks are unrotated; page.rect (and the clip of
    get_pixmap) are rotated, so a /Rotate 90 page would otherwise crop or blank its figures."""
    return page.rect * page.derotation_matrix


def _tilt(d) -> float:
    """Degrees between a text direction and the nearest page axis."""
    a = abs(math.degrees(math.atan2(d[1], d[0]))) % 90.0
    return min(a, 90.0 - a)


def _letter(u: int) -> bool:
    return 0 < u < 0x110000 and not chr(u).isspace()


class _Letter(pymupdf.Rect):
    """A stamp letter's box (unrotated page space) with the origin and size its glyph was drawn with, which tell that
    glyph apart from every other glyph on the page, and the character it shows."""
    origin = pymupdf.Point()
    size = 0.0
    char = ""


def _stamp(page: pymupdf.Page) -> list[list[_Letter]]:
    """The stamp's words on a page, each as the boxes of its letters; [] when the page has none."""
    return [w for run in _stamp_runs(page) for w in run]


def _stamp_runs(page: pymupdf.Page) -> list[list[list[_Letter]]]:
    """The page's stamps, each a run of words.  A stamp is a run of at least STAMP_MIN_LETTERS large turned letters
    along one line that reaches across STAMP_MIN_RUN of the page diagonal, so turned labels, even large ones in a
    row, are no stamp."""
    bounds = _bounds(page)
    need = STAMP_MIN_RUN * math.hypot(bounds.width, bounds.height)
    return [run for run, n, reach in _turned_runs(page) if n >= STAMP_MIN_LETTERS and reach >= need]


def _run_text(run: list[list[_Letter]]) -> str:
    return " ".join("".join(r.char for r in w) for w in run)


def stamp_texts(page: pymupdf.Page) -> list[str]:
    """The text of each stamp on the page, as drawn ("RETRACTED ARTICLE"); [] when the page has none.  Removal does
    not read it; it tells a retraction stamp (is_retraction) from another large diagonal watermark."""
    return [_run_text(run) for run in _stamp_runs(page)]


def is_retraction(text: str) -> bool:
    """True for a stamp that says the article is retracted, even when its letters are spaced out ("R E T R A C T")."""
    return bool(RETRACTION_RE.search(re.sub(r"\s+", "", text)))


def _turned_runs(page: pymupdf.Page) -> list[tuple[list[list[_Letter]], int, float]]:
    """The page's large turned letters in runs: each run as its words (the boxes of their letters), its number of
    letters and how far it reaches along its direction.  The letters of one direction are taken in the order they
    are drawn, each at most a letter and a half from the one before, and a run goes on across spaces, text objects
    and changes of font or size along its line, as a stamp may be drawn in pieces, even letter by letter, or in
    small capitals or two fonts; a space or a jump ends a word, and a jump, or a change of font or size off the
    run's line (a label drawn just before or after the stamp, beside it), ends the run.  Letters off the page do not
    count."""
    try:
        spans = [s for s in page.get_texttrace() if s["size"] >= STAMP_MIN_PT and _tilt(s["dir"]) >= STAMP_MIN_TILT]
    except Exception:                   # noqa: BLE001 - a page that cannot be traced is read as it is
        return []
    if not spans:
        return []
    bounds = _bounds(page)
    groups: dict[int, list[dict]] = {}
    for s in spans:
        groups.setdefault(round(math.degrees(math.atan2(s["dir"][1], s["dir"][0])) / 5), []).append(s)
    out = []
    for group in groups.values():
        dx, dy = group[0]["dir"]
        runs: list[list[list[_Letter]]] = []
        run: list[list[_Letter]] = []
        word: list[_Letter] = []
        prev, prev_origin, prev_size, prev_font = pymupdf.Point(), pymupdf.Point(), 0.0, None
        for s in group:
            size, font = s["size"], re.sub(r"^[A-Z]{6}\+", "", s.get("font") or "")    # one subset per object
            for c in s["chars"]:
                if not _letter(c[0]):
                    if word:
                        run.append(word)
                        word = []
                    continue
                r = _Letter(c[3])
                if not r.intersects(bounds):
                    continue
                mid, origin = pymupdf.Point((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2), pymupdf.Point(c[2])
                if word or run:
                    big = max(size, prev_size)
                    off_line = abs((origin.x - prev_origin.x) * dy - (origin.y - prev_origin.y) * dx) > 0.5 * big
                    changed = font != prev_font or abs(size - prev_size) > STAMP_SIZE_STEP * prev_size
                    if abs(mid - prev) > 1.5 * big or (changed and off_line):
                        runs.append(run + [word] if word else run)
                        run, word = [], []
                r.origin, r.size, r.char = origin, size, chr(c[0])
                word.append(r)
                prev, prev_origin, prev_size, prev_font = mid, origin, size, font
        runs.append(run + [word] if word else run)
        for run in runs:
            letters = [r for w in run for r in w]
            if letters:
                along = [(r.x0 + r.x1) / 2 * dx + (r.y0 + r.y1) / 2 * dy for r in letters]
                out.append((run, len(letters), max(along) - min(along) + max(r.size for r in letters)))
    return out


def _stamp_words(page: pymupdf.Page, words: list[list[pymupdf.Rect]]) -> list[tuple[pymupdf.Rect, str, float]]:
    """For a page that keeps its stamp: the stamp's words as the page's word list has them (box and text), each
    with half the height of the stamp's smallest letter box."""
    boxes = [_union(w) for w in words]
    low = min(r.height for w in words for r in w) / 2
    return [(pymupdf.Rect(w[:4]), w[4], low) for w in page.get_text("words")
            if _is_stamp_word(pymupdf.Rect(w[:4]), boxes)]


def _in_stamp(w, stamp: list[tuple[pymupdf.Rect, str, float]]) -> bool:
    """A word of a figure's clip that is (a piece of) a stamp word: part of its text, inside its box and as tall as
    its letters, so a small label lying under the stamp is no stamp word."""
    r = pymupdf.Rect(w[:4])
    return any(w[4] in text and (box + (-1, -1, 1, 1)).contains(r) and r.height >= low for box, text, low in stamp)


def _is_stamp_word(r: pymupdf.Rect, stamp: list[pymupdf.Rect]) -> bool:
    for s in stamp:
        inter = (r & s).get_area()
        if inter and inter >= 0.5 * (r.get_area() + s.get_area() - inter):
            return True
    return False


def _unstamped(doc: pymupdf.Document, path: Path,
               stamps: dict[int, list[list[pymupdf.Rect]]]) -> tuple[pymupdf.Document | None, set[int]]:
    """A second copy of the document with the stamp taken off the pages that carry it, and the pages where that
    worked.  A layer that holds the stamp and nothing else is switched off; any stamp left is filtered out glyph by
    glyph.  A page whose removal fails, leaves a stamp letter, moves a picture or changes the page away from the
    stamp is read from the untouched document."""
    try:
        work = pymupdf.open(str(path))
    except Exception:                   # noqa: BLE001
        return None, set()
    try:
        _hide_stamp_layers(doc, path, work, stamps)
    except Exception:                   # noqa: BLE001 - each page is checked below
        pass
    clean = set()
    for pno, words in stamps.items():
        try:
            page = work[pno]
            if left := [r for word in _stamp(page) for r in word]:        # not on a layer
                _strip_stamp(work, page, left)
                if _stamp(page) or _stamp_left(page, left) or _pictures(page) != _pictures(doc[pno]):
                    continue
            if _same_beside(doc[pno], page, [r for word in words for r in word]):
                clean.add(pno)
        except Exception:               # noqa: BLE001 - the page is read as it was
            continue
    return work, clean


def _pictures(page: pymupdf.Page) -> list[tuple]:
    """Each placed picture: its object number, size and place."""
    return [(i.get("xref"), i.get("width"), i.get("height"), tuple(round(v, 2) for v in i["bbox"]))
            for i in page.get_image_info(xrefs=True)]


def _same_beside(before: pymupdf.Page, after: pymupdf.Page, letters: list[pymupdf.Rect], dpi: int = 36) -> bool:
    """True when the two pages render alike away from the stamp's letters, on a coarse render.  A rewrite that shifted
    colours or moved art changes pixels all over the page; the rewrite moves glyphs by a hundred-thousandth of a
    point, which may turn the edge pixels of a small letter, so one changed pixel in a thousand is let through.  A
    nudged letter gains ink on one side what it loses on the other, while a lost label or word only loses it: no
    patch of SAME_MAX_PATCH touching changed pixels may change one way on balance, nor any patch four times as big."""
    pa = before.get_pixmap(dpi=dpi, alpha=False, colorspace=pymupdf.csRGB)
    pb = after.get_pixmap(dpi=dpi, alpha=False, colorspace=pymupdf.csRGB)
    if (pa.width, pa.height) != (pb.width, pb.height):
        return False
    a = np.frombuffer(pa.samples, dtype=np.uint8).reshape(pa.height, pa.width, pa.n)
    b = np.frombuffer(pb.samples, dtype=np.uint8).reshape(pb.height, pb.width, pb.n)
    beside = np.ones((pa.height, pa.width), bool)
    k = dpi / 72.0
    for r in letters:
        q = (r + (-2, -2, 2, 2)) * before.rotation_matrix
        beside[max(0, int(q.y0 * k)):int(q.y1 * k) + 2, max(0, int(q.x0 * k)):int(q.x1 * k) + 2] = False
    changed = (a != b).any(axis=2) & beside
    if int(changed.sum()) > beside.sum() // 1000:
        return False
    n, patch, stats, _ = cv2.connectedComponentsWithStats(changed.astype(np.uint8), connectivity=8)
    if n < 2:
        return True
    d = a.astype(np.int32) - b.astype(np.int32)
    net = np.max([np.abs(np.bincount(patch.ravel(), d[:, :, c].ravel(), n)) for c in range(3)], axis=0)
    total = np.max([np.bincount(patch.ravel(), np.abs(d[:, :, c]).ravel(), n) for c in range(3)], axis=0)
    area = stats[:, cv2.CC_STAT_AREA]
    return not any(area[i] >= 4 * SAME_MAX_PATCH or area[i] >= SAME_MAX_PATCH and net[i] >= 0.5 * total[i]
                   for i in range(1, n))


def _hide_stamp_layers(doc: pymupdf.Document, path: Path, work: pymupdf.Document,
                       stamps: dict[int, list[list[pymupdf.Rect]]]) -> None:
    """Switch off, in `work`, each optional-content layer that holds the stamp and nothing else: with the layer off
    (tried on a third copy), no stamped page shows a stamp letter, and every other word, picture and drawing stays."""
    for xref, info in (work.get_ocgs() or {}).items():
        if not info.get("on", True):
            continue
        trial = pymupdf.open(str(path))
        try:
            _layer_off(trial, xref)
            if all(_only_stamp_gone(doc[pno], trial[pno], [_union(w) for w in words]) for pno, words in stamps.items()):
                _layer_off(work, xref)
        finally:
            trial.close()


def _layer_off(doc: pymupdf.Document, xref: int) -> None:
    doc.set_layer(-1, off=[xref])
    doc.xref_set_key(xref, "Usage/View/ViewState", "/OFF")   # a layer marked "on for viewing" ignores the switch


def _only_stamp_gone(before: pymupdf.Page, after: pymupdf.Page, stamp: list[pymupdf.Rect]) -> bool:
    if _stamp(after):
        return False
    words = [w[:5] for w in before.get_text("words") if not _is_stamp_word(pymupdf.Rect(w[:4]), stamp)]
    return (words == [w[:5] for w in after.get_text("words")] and _drawn(before) == _drawn(after)
            and [i["bbox"] for i in before.get_image_info()] == [i["bbox"] for i in after.get_image_info()])


def _drawn(page: pymupdf.Page) -> list[tuple]:
    """The vector drawings on the page (crop marks beyond its edge do not count)."""
    bounds = _bounds(page)
    return [tuple(round(v, 1) for v in d["rect"]) for d in page.get_cdrawings()
            if (pymupdf.Rect(d["rect"]) + (-1, -1, 1, 1)).intersects(bounds)]


def _strip_stamp(doc: pymupdf.Document, page: pymupdf.Page, letters: list[_Letter]) -> int:
    """Rewrite the page's content without the stamp's glyphs and return how many went.  MuPDF's content filter asks
    about every glyph with its own matrix, so a glyph goes only when it is one of the stamp's `letters`: drawn from
    the origin and at the size of one of them.  Figure labels and body text under the stamp stay, as do large turned
    labels elsewhere on the page, images and line art.  (Redaction would not do: it drops every character whose box
    overlaps a redaction rectangle, and a turned letter's box is a 70 pt square over the text beneath it.)  The
    filter gives the page its own copies of its form objects, so other pages keep theirs, and keeps only the
    resources the content names, so the default colour spaces, which apply unnamed, are put back."""
    mupdf = pymupdf.mupdf
    to_page = _user_to_page(page)
    tm = mupdf.FzMatrix(*to_page)

    class Glyphs(mupdf.PdfSanitizeFilterOptions2):
        def __init__(self):
            super().__init__()
            self.use_virtual_text_filter()
            self.removed = 0

        def text_filter(self, ctx, ucsbuf, ucslen, trm, ctm, bbox, *rest):
            m = mupdf.fz_concat(mupdf.fz_concat(mupdf.FzMatrix(trm), mupdf.FzMatrix(ctm)), tm)
            size = math.sqrt(abs(m.a * m.d - m.b * m.c))
            if (size >= STAMP_MIN_PT and _tilt((m.a, m.b)) >= STAMP_MIN_TILT
                    and _is_stamp_glyph(pymupdf.Point(m.e, m.f), size, letters)):
                self.removed += 1
                return 1
            return 0

    spaces = _default_spaces(doc, page.xref)
    glyphs = Glyphs()
    options = pymupdf._make_PdfFilterOptions(recurse=1, instance_forms=1, sanitize=1, sopts=glyphs)
    pdf = pymupdf._as_pdf_page(page)
    mupdf.pdf_filter_page_contents(pdf.doc(), pdf, options)
    for name, value in spaces:
        if doc.xref_get_key(page.xref, f"Resources/ColorSpace/{name}")[0] == "null":
            doc.xref_set_key(page.xref, f"Resources/ColorSpace/{name}", value)
    return glyphs.removed


def _user_to_page(page: pymupdf.Page) -> pymupdf.Matrix:
    """From PDF user space, where the content filter sees glyphs, to the unrotated page space of the text trace."""
    mupdf = pymupdf.mupdf
    ctm = mupdf.FzMatrix()
    mupdf.pdf_page_transform(pymupdf._as_pdf_page(page), mupdf.FzRect(mupdf.FzRect.Fixed_UNIT), ctm)
    return pymupdf.Matrix(ctm.a, ctm.b, ctm.c, ctm.d, ctm.e, ctm.f) * page.derotation_matrix


def _is_stamp_glyph(origin: pymupdf.Point, size: float, letters: list[_Letter]) -> bool:
    """A glyph drawn from the origin and at the size of one of the stamp's letters is that letter."""
    return any(abs(origin - r.origin) <= 0.05 * r.size and abs(size - r.size) <= 0.05 * r.size for r in letters)


def _stamp_left(page: pymupdf.Page, letters: list[_Letter]) -> bool:
    """True when a glyph of the stamp's letters is still drawn on the page (or the page cannot be traced)."""
    try:
        spans = page.get_texttrace()
    except Exception:                   # noqa: BLE001
        return True
    return any(_is_stamp_glyph(pymupdf.Point(c[2]), s["size"], letters)
               for s in spans if s["size"] >= STAMP_MIN_PT for c in s["chars"] if _letter(c[0]))


def _default_spaces(doc: pymupdf.Document, xref: int) -> list[tuple[str, str]]:
    """The default colour spaces ("DefaultCMYK") of a page's resources, which may be inherited from the page tree."""
    for _ in range(64):
        if doc.xref_get_key(xref, "Resources")[0] != "null":
            break
        kind, parent = doc.xref_get_key(xref, "Parent")
        if kind != "xref":
            return []
        xref = int(parent.split()[0])
    out = []
    for name in ("DefaultGray", "DefaultRGB", "DefaultCMYK"):
        kind, value = doc.xref_get_key(xref, f"Resources/ColorSpace/{name}")
        if kind != "null":
            out.append((name, value))
    return out


def _image_regions(page: pymupdf.Page) -> list[pymupdf.Rect]:
    rects = []
    for info in page.get_image_info():
        r = pymupdf.Rect(info["bbox"]) & _bounds(page)
        if r.is_empty or r.width < MIN_SIDE_PT and r.height < MIN_SIDE_PT:
            continue
        rects.append(r)
    # images that touch or nearly touch belong together (multi-image figures)
    merged = True
    while merged:
        merged = False
        out: list[pymupdf.Rect] = []
        for r in rects:
            for i, o in enumerate(out):
                if (r + (-6, -6, 6, 6)).intersects(o):
                    out[i] = o | r
                    merged = True
                    break
            else:
                out.append(pymupdf.Rect(r))
        rects = out
    return [r for r in rects if r.width * r.height >= MIN_AREA_PT and min(r.width, r.height) >= 24]


def _assign_captions(regions, caps) -> dict[int, tuple]:
    """Each image region takes the nearest legend below it in the same column (however far: a tall figure's top row
    is far from its legend), else the nearest legend just above it."""
    owner = {}
    for i, r in enumerate(regions):
        best, best_d = None, 1e9
        for c in caps:
            cr = c[0]
            overlap = min(r.x1, cr.x1) - max(r.x0, cr.x0)
            if overlap < min(r.width, cr.width) * 0.15:
                continue
            if cr.y0 >= r.y1 - 4:
                d = cr.y0 - r.y1
            elif cr.y1 <= r.y0 + 4:
                d = (r.y0 - cr.y1) * 3 + 40        # legends above figures are rarer
                if r.y0 - cr.y1 > 120:
                    continue
            else:
                continue
            if d < best_d:
                best, best_d = c, d
        if best is not None:
            owner[i] = best
    # grid neighbours of an owned image share its legend (the right column often sits beyond the legend's text)
    changed = True
    while changed:
        changed = False
        for i, r in enumerate(regions):
            if i in owner:
                continue
            for j, q in owner.items():
                if (r + (-24, -24, 24, 24)).intersects(regions[j]):
                    owner[i] = q
                    changed = True
                    break
    return owner


def _union(rects):
    u = pymupdf.Rect(rects[0])
    for r in rects[1:]:
        u |= r
    return u


def _native_dpi(page: pymupdf.Page, clip: pymupdf.Rect) -> float:
    best = 0.0
    for info in page.get_image_info():
        r = pymupdf.Rect(info["bbox"])
        if not r.intersects(clip) or r.width <= 0:
            continue
        best = max(best, info["width"] / r.width * 72.0, info["height"] / max(r.height, 1e-3) * 72.0)
    return best


def _render(page: pymupdf.Page, clip: pymupdf.Rect, number: str, caption: str,
            stamp: list[tuple[pymupdf.Rect, str, float]] | None = None) -> Figure:
    """`clip` is in unrotated page space like every box read from the page; it is rotated only for the pixmap, and
    the word and image boxes are rotated the same way so they land on the rendered pixels.  `stamp` holds the words
    of a stamp the page kept, which never become text boxes."""
    M = page.rotation_matrix
    rclip = clip * M
    dpi = float(np.clip(_native_dpi(page, clip) or MIN_DPI, MIN_DPI, MAX_DPI))
    px = (rclip.width / 72 * dpi) * (rclip.height / 72 * dpi)
    if px > MAX_PIXELS:
        dpi = max(18.0, dpi * (MAX_PIXELS / px) ** 0.5)
    pix = page.get_pixmap(clip=rclip, dpi=int(dpi), alpha=False, colorspace=pymupdf.csRGB)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    img = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR)
    k = pix.width / max(rclip.width, 1e-3)

    def to_fig(r: pymupdf.Rect) -> list[float]:
        r = r * M
        return [(r.x0 - rclip.x0) * k, (r.y0 - rclip.y0) * k, r.width * k, r.height * k]

    words = page.get_text("words", clip=clip)
    if stamp:
        words = [w for w in words if not _in_stamp(w, stamp)]
    boxes = [[b[0] - 1, b[1] - 1, b[2] + 2, b[3] + 2] for b in (to_fig(pymupdf.Rect(w[:4])) for w in words)]
    placed = []
    for info in page.get_image_info():
        r = pymupdf.Rect(info["bbox"]) & clip
        if r.is_empty or r.width < 8 or r.height < 8:
            continue
        placed.append(to_fig(r))
    fig = Figure(id="", label="", page=page.number + 1,
                 page_box=Box(rclip.x0, rclip.y0, rclip.width, rclip.height), caption=caption, image=img, dpi=dpi,
                 text_boxes=boxes, image_boxes=placed)
    fig._number = number   # type: ignore[attr-defined]
    fig.image_refs = _image_refs(page, clip, to_fig)   # type: ignore[attr-defined]
    return fig


def _image_refs(page: pymupdf.Page, clip: pymupdf.Rect, to_fig) -> list[dict]:
    """Which embedded picture each placement on the figure shows: its PDF object number and a hash of its data,
    where it is drawn (figure pixels) and how the layout turned it.  The same picture placed twice under two labels
    is a reuse the PDF itself records."""
    try:
        infos = page.get_image_info(hashes=True, xrefs=True)
    except Exception:                   # noqa: BLE001 - an odd image must not stop the paper from loading
        return []
    out = []
    for info in infos:
        full = pymupdf.Rect(info["bbox"])
        r = full & clip
        if r.is_empty or r.width < 8 or r.height < 8:
            continue
        a, b, c, d = (float(v) for v in info.get("transform", (1, 0, 0, 1, 0, 0))[:4])
        digest = info.get("digest") or b""
        out.append({"box": to_fig(r), "full": to_fig(full), "xref": int(info.get("xref") or 0),
                    "digest": digest.hex() if isinstance(digest, (bytes, bytearray)) else str(digest),
                    "width": int(info.get("width") or 0), "height": int(info.get("height") or 0),
                    "mirrored": a * d - b * c < 0, "rotation": int(round(np.degrees(np.arctan2(b, a)) / 90.0)) * 90 % 360,
                    "scale": float(np.hypot(a, b) / max(1, int(info.get("width") or 1)))})
    return out


def _name_figures(figs: list[Figure]) -> None:
    used: dict[str, int] = {}
    for f in figs:
        num = getattr(f, "_number", "")
        if num:
            base = f"F{num}"
            n = used.get(base, 0)
            used[base] = n + 1
            f.id = base if n == 0 else f"{base}-{n + 1}"
            f.label = ("Figure " + num) + ("" if n == 0 else f" (part {n + 1})")
        else:
            k = used.get(f"P{f.page}", 0) + 1
            used[f"P{f.page}"] = k
            f.id = f"P{f.page}.{k}"
            f.label = f"Page {f.page} image {k}"
