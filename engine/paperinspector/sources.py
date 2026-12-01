"""Everything that belongs to one paper, read into one place: the article, its figures, its tables, and each
supplementary file (PDF, spreadsheet, Word, image, archive) - with a status line per file so the report can say
exactly what was and was not examined.
"""
from __future__ import annotations

import hashlib
import re
import shutil
import tarfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Callable, Optional

import numpy as np

from . import pdfdoc, tables as tbl
from .imgutil import read_image
from .models import Box, Figure, Paper

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".gif"}
TABLE_EXT = {".xlsx", ".xlsm", ".xls", ".csv", ".tsv", ".txt"}
ANALYSED_EXT = IMAGE_EXT | TABLE_EXT | {".pdf", ".docx"}
# one archive: only the first MAX_MEMBERS files are analysed, so only those are written; the byte budget and the
# compression-ratio limit stop a zip bomb from filling the disk
MAX_MEMBERS = 30
MAX_SCANNED = 2000
MAX_MEMBER_BYTES = 150 * 2 ** 20
MAX_ARCHIVE_BYTES = 2 ** 30
MAX_RATIO = 200


@dataclass
class SourceFile:
    name: str
    label: str
    kind: str                 # article | pdf | spreadsheet | document | image | archive | other
    status: str               # analysed | not analysed: ...
    origin: str = ""          # upload | PMC | Europe PMC | publisher page
    figures: int = 0
    tables: int = 0
    path: Optional[Path] = None
    exif: dict = field(default_factory=dict)

    def public(self) -> dict:
        return {"name": self.name, "label": self.label, "kind": self.kind, "status": self.status,
                "origin": self.origin, "figures": self.figures, "tables": self.tables,
                **({"exif": self.exif} if self.exif else {})}


@dataclass
class Sources:
    paper: Paper
    tables: list[tbl.Table] = field(default_factory=list)
    supp_papers: list[Paper] = field(default_factory=list)     # text of supplementary PDFs/Word files
    files: list[SourceFile] = field(default_factory=list)
    article: list = field(default_factory=list)                 # ArticleText of each copy of the article


def _image_figure(img: np.ndarray, fid: str, label: str, caption: str = "") -> Figure:
    h, w = img.shape[:2]
    return Figure(id=fid, label=label, page=0, page_box=Box(0, 0, w, h), caption=caption, image=img, dpi=0)


def _read_image(path: Path) -> Optional[np.ndarray]:
    return read_image(path)


def _exif(path: Path) -> dict:
    try:
        from PIL import Image
        from PIL.ExifTags import TAGS
        with Image.open(path) as im:
            ex = im.getexif()
            out = {TAGS.get(k, str(k)): str(v)[:120] for k, v in ex.items()
                   if TAGS.get(k) in ("Software", "DateTime", "Make", "Model", "Artist")}
            if b"photoshop" in (im.info.get("icc_profile") or b"").lower():
                out["Profile"] = "Photoshop"
            return out
    except Exception:
        return {}


def load(main: Optional[Path], supplements: list[tuple[Path, str, str]], meta: Optional[dict] = None,
         xml: Optional[Path] = None, jats_figures: Optional[list[tuple[Path, str, str]]] = None) -> Sources:
    """main: article PDF (or None); supplements: (path, label, origin); jats_figures: (path, label, caption)."""
    meta = meta or {}
    if main is not None:
        paper = pdfdoc.load(main)
    else:
        paper = Paper(source=meta.get("doi", "article"), pages=[""], page_count=0)
    if xml is not None and (main is None or not paper.text.strip()):
        paper.pages = [_jats_text(xml)]
    if meta.get("title"):
        paper.title = meta["title"]
    if meta.get("doi"):
        paper.doi = meta["doi"]
    src = Sources(paper)
    src.files.append(SourceFile(main.name if main else "(no PDF)", "Article", "article",
                                "analysed" if main else "not analysed: no open PDF found - upload it to check figures",
                                "upload" if not meta else "open access", len(paper.figures)))

    # original figure files from PMC are sharper than what is printed in the PDF; prefer them
    if jats_figures:
        figs = []
        for k, (p, label, caption) in enumerate(jats_figures):
            img = _read_image(p)
            if img is None:
                continue
            fid = _fig_id(label, k, stem=p.stem)
            figs.append(_image_figure(img, fid, label or p.stem, caption))
        pdf_figures = paper.figures
        figs, notes = repeated_files(figs, lambda: pdf_figures, has_pdf=main is not None)
        _unique_ids(figs)
        if figs:
            paper.figures = figs
            src.files[0].figures = len(figs)
            src.files[0].status = "analysed (figures from the original image files" + \
                "".join(f"; {n}" for n in notes) + ")"
    stamped = _stamp_note(paper)
    if stamped and main is not None:
        st = src.files[0].status
        src.files[0].status = st[:-1] + f"; {stamped})" if st.endswith(")") else f"{st} ({stamped})"

    if xml is not None:
        xml_text = xml.read_text(errors="replace")
        src.tables += tbl.read_jats_tables(xml_text, "")
        n_refs = len(re.findall(r"<ref[\s>]", xml_text))
        if n_refs:
            meta["printed_refs"] = n_refs
    elif main is not None:
        src.tables += tbl.read_pdf_tables(main, "")

    if supplements:
        src.article = article_grams(main, xml)
    for k, (p, label, origin) in enumerate(supplements):
        _supplement(src, p, label or p.name, origin, f"S{k + 1}", depth=0)
    _unique_ids(src.paper.figures)
    return src


_DASH = r"\s*[-‐‑–—]+\s*"
_FIG = r"fig(?:ure)?s?\.?\s*"
_FIG_IDS = [      # the whole label names the figure: "Extended Data Fig. 1" is not Figure 1
    (re.compile(r"extended\s+data\s+" + _FIG + r"(\d+)", re.I), "ED{}"),
    (re.compile(r"appendix\s*(\d+)" + _DASH + _FIG + r"(\d+)", re.I), "A{}-F{}"),
    (re.compile(_FIG + r"(S?\d+)" + _DASH + r"(?:" + _FIG + r")?supplement(?:ary)?\s*(?:" + _FIG + r")?(\d+)", re.I),
     "F{}-S{}"),
    (re.compile(r"supplementa(?:l|ry)\s+" + _FIG + r"S?(\d+)", re.I), "FS{}"),
    (re.compile(_FIG + r"(S?\d+)", re.I), "F{}"),
    (re.compile(r"^\s*(S?\d+)\s*[.:]?\s*$", re.I), "F{}"),
]


def _fig_id(label: str, k: int, stem: str = "") -> str:
    """Figure id from a JATS label.  A label that is only the file name (PMC passes the stem when the XML has no
    <label>) says nothing except PLOS's 'g001' numbering; its other digits are an article number shared by every
    figure."""
    if label and label != stem:
        for rx, fmt in _FIG_IDS:
            m = rx.search(label)
            if m:
                return fmt.format(*(g.upper().lstrip("0") or "0" for g in m.groups()))
    m = re.search(r"\.g0*(\d+)$", stem or label or "")
    return f"F{m.group(1)}" if m else f"F{k + 1}"


def _pixels(img: np.ndarray) -> str:
    return hashlib.sha1(img.tobytes()).hexdigest() + str(img.shape)


def _trimmed_gray(img: np.ndarray, white: int = 245) -> np.ndarray:
    import cv2
    g = img if img.ndim == 2 else cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY)
    rows, cols = np.flatnonzero(g.min(axis=1) < white), np.flatnonzero(g.min(axis=0) < white)
    if len(rows) and len(cols):
        g = g[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    return g.astype(np.float32)


def _agreement(a: np.ndarray, b: np.ndarray, size: int = 384, grid: int = 8) -> float:
    """How far two figure images show the same picture, compared at one scale: both trimmed of their white margins
    and resized to one size (long side `size`), their fine structure (difference of Gaussians) aligned by phase
    correlation and correlated tile by tile; the lower quartile over the tiles that carry structure in both.  Near 1
    for one picture rendered twice, near 0 for two different pictures even on one layout with the same printed
    labels; 0 when the two shapes differ by more than 10%."""
    import cv2
    ga, gb = _trimmed_gray(a), _trimmed_gray(b)
    if min(ga.shape + gb.shape) < 16 or abs(np.log(ga.shape[1] / ga.shape[0] * gb.shape[0] / gb.shape[1])) > 0.1:
        return 0.0
    h, w = min(ga.shape[0], gb.shape[0]), min(ga.shape[1], gb.shape[1])
    s = min(1.0, size / max(h, w))
    dsize = (max(16, round(w * s)), max(16, round(h * s)))

    def dog(g):
        g = cv2.resize(g, dsize, interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(g, (0, 0), 1.0) - cv2.GaussianBlur(g, (0, 0), 3.0)
    da, db = dog(ga), dog(gb)
    (dx, dy), _ = cv2.phaseCorrelate(da, db, cv2.createHanningWindow(dsize, cv2.CV_32F))
    if abs(dx) < dsize[0] / 10 and abs(dy) < dsize[1] / 10:
        db = cv2.warpAffine(db, np.float32([[1, 0, -dx], [0, 1, -dy]]), dsize, borderMode=cv2.BORDER_REPLICATE)
    th, tw = dsize[1] // grid, dsize[0] // grid
    floor = 0.05 * max(float(da.std()), float(db.std()), 1e-6)
    out = []
    for i in range(grid):
        for j in range(grid):
            x = da[i * th:(i + 1) * th, j * tw:(j + 1) * tw]
            y = db[i * th:(i + 1) * th, j * tw:(j + 1) * tw]
            if x.size == 0 or x.std() < floor or y.std() < floor:
                continue
            x, y = x - x.mean(), y - y.mean()
            out.append(float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum())))
    return float(np.percentile(out, 25)) if out else 0.0


# Two figure files with identical pixels under two numbers, settled by the article PDF (`_same_picture`: the best
# `_agreement`, the lower quartile of tile correlations, over four turns and over the PDF figure's largest picture as
# well as the whole figure).  On the dev papers of both benchmarks whose main figures were read from files and that
# have the article PDF (current pdfdoc):
#   a file against the figure the PDF prints under its number: 0.6 or more for 700 of 784 (the rest are other crops:
#     other shapes, or 0); the turns and the largest picture change one of them (0.3 or more);
#   a file against the PDF's figure under another number: under 0.3 in 4250 of 4271; 0.6 or more in 9 (one view: 7):
#     the packaging error, pairs the PDF cut as one picture or numbered one off, and two pairs the largest picture
#     adds, where the PDF cut two figures of one page as one (`_two_cuts` does not count such cuts as two printings);
#   two numbered figures of one PDF: under 0.3 in 1985 of 2000, the same with or without the turns (0.6 or more: a
#     header strip cut as four "figures", and two pairs showing one picture).
SAME_PICTURE = 0.6
OTHER_PICTURE = 0.3
REPEATED_FILE = "repeated-file"     # data["lookalike"] of a repeat the article PDF cannot settle (pipeline)
UNSETTLED = {      # why the article PDF could not settle a repeat, as the status note and the finding say it
    "no-pdf": "there is no article PDF to show",
    "not-in-pdf": "the article PDF does not show",
    "unclear": "the article PDF's figures do not clearly show",
}


@dataclass
class Repeat:
    """A figure whose image file has the same pixels as another figure's (`of`) under another number.  Only `of` is
    examined; the repeat itself is one image.duplicate finding between the two (pipeline._repeat_findings)."""
    of: Figure
    printed: bool           # the article PDF prints the picture under both numbers
    why: str = ""           # otherwise, why the PDF could not settle it: a key of UNSETTLED


def repeat_of(fig: Figure) -> Optional[Repeat]:
    """The figure `fig`'s image file repeats (set by repeated_files), or None."""
    return getattr(fig, "repeat", None)


def repeated_files(figs: list[Figure], pdf_figures: Callable[[], list[Figure]],
                   has_pdf: Optional[bool] = None) -> tuple[list[Figure], list[str]]:
    """Figure files whose decoded pixels repeat another figure file under another number.  It is either the paper
    printing one picture twice (a real duplicate) or an archive serving one figure's file again under the next number
    (on one dev paper Figure 9's file holds Figure 8's picture, its metadata alone differing).

    The picture is examined once.  Two exact copies would blind the panel comparison: imgdup.candidates keeps a
    descriptor's vote only when its nearest owner stands out from the next, so with a picture in two figures no
    panel of a third figure (or of the picture itself) would ever match it.  Each copy keeps its place in the list
    (its number is counted and shown) but is marked (`repeat_of`: the figure examined in its place, whether the PDF
    prints it twice) and is not segmented; the pipeline reports the repeat itself as one finding between the two
    numbers.  The article PDF (`pdf_figures`, read only when needed) settles it when it has both numbers:
      - it prints the file's picture under both numbers (`_same_picture`, at any of four turns, as the whole figure
        or as its largest picture): the repeat is a duplicate the paper prints (high);
      - it confidently prints a different picture under one number while another shows the file's picture, and that
        PDF cut shows no other file figure's picture either: that number's figure is taken from the PDF (a packaging
        error), resampled to the scale of the file it replaces (`_at_file_scale`), so that a panel it shares with a
        file figure is not read as a magnified view.  A cut that shows another file's picture is a wrong cut (two
        figures of one page cut as one, a numbering one off), and swapping it in would hide the repeat and add a
        false duplicate;
      - anything else (no PDF, a number the PDF lacks, an unclear comparison): the repeat is reported at medium with
        that reason, and nothing is taken from the PDF.  `has_pdf` says whether an article PDF was given at all
        (default: whether it yielded figures), so that a PDF without cut figures is "not-in-pdf", not "no-pdf".
    A file repeated under its own number is the same figure served twice and is examined once.  Files whose pixels
    differ are never touched.  Returns the figures and one note per repeat."""
    groups: dict[str, list[Figure]] = {}
    notes: list[str] = []
    for f in figs:
        group = groups.setdefault(_pixels(f.image), [])
        same = next((g for g in group if g.id == f.id), None)
        if same is not None:
            notes.append(f"{f.label}'s image file was given twice and was examined once")
            continue
        group.append(f)
    swap: dict[int, Figure] = {}
    pdf: Optional[dict] = None
    for group in groups.values():
        if len(group) < 2:
            continue
        if pdf is None:
            pdf = {g.id: g for g in pdf_figures() if g.image is not None}
        img = [group[0].image]
        printed = {f.id: pdf[f.id] for f in group if f.id in pdf}
        shows = {i: _same_picture(img, _views(p)) for i, p in printed.items()}
        owners = [f for f in group if f.id in shows and shows[f.id][0] >= SAME_PICTURE]
        kept: list[Figure] = []
        key = _pixels(group[0].image)
        others = [g.image for k, gs in groups.items() if k != key for g in gs]
        for f in group:
            if f.id in printed and owners and shows[f.id][0] < OTHER_PICTURE and all(
                    _same_picture(_views(printed[f.id]), _views(printed[o.id]))[0] < OTHER_PICTURE
                    for o in owners) and all(
                    _same_picture(_views(printed[f.id]), [g])[0] < OTHER_PICTURE for g in others):
                o = owners[0]
                scale = shows[o.id][1] * (printed[o.id].dpi / printed[f.id].dpi if printed[f.id].dpi > 0 and
                                          printed[o.id].dpi > 0 else 1.0)
                swap[id(f)] = _at_file_scale(printed[f.id], f, scale)
                notes.append(f"{f.label} taken from the PDF: its image file repeats {o.label}'s, and the PDF prints a "
                             "different picture")
            else:
                kept.append(f)
        if len(kept) < 2:
            continue
        owner = {id(f) for f in owners}
        first = next((f for f in kept if id(f) in owner), kept[0])
        for f in kept:
            if f is first:
                continue
            both = id(f) in owner and id(first) in owner and _two_cuts(printed[f.id], printed[first.id])
            why = "" if both else "no-pdf" if not (pdf if has_pdf is None else has_pdf) else \
                "not-in-pdf" if f.id not in printed or first.id not in printed else "unclear"
            f.repeat = Repeat(first, both, why)     # type: ignore[attr-defined]
            f.panels = []
            if both:
                notes.append(f"{f.label}'s image file has the same pixels as {first.label}'s, and the PDF prints the "
                             f"same picture under both numbers: examined once, as {first.label}")
            else:
                notes.append(f"{f.label}'s image file has the same pixels as {first.label}'s, and {UNSETTLED[why]} "
                             f"whether the article prints that picture twice: examined once, as {first.label}, and "
                             "the repeat is reported at medium")
    used = {id(f) for g in groups.values() for f in g}
    return [swap.get(id(f), f) for f in figs if id(f) in used], notes


def _two_cuts(a: Figure, b: Figure) -> bool:
    """Two PDF figures cut from two places: other pages, or regions of one page that share at most a tenth of the
    smaller.  Two numbers on one region, or a cut that runs into its neighbour (on dev, two figures of one page cut
    as one whose largest picture is the other's), are one printing, not two."""
    if a.page != b.page:
        return True
    x0, y0 = max(a.page_box.x, b.page_box.x), max(a.page_box.y, b.page_box.y)
    x1 = min(a.page_box.x + a.page_box.w, b.page_box.x + b.page_box.w)
    y1 = min(a.page_box.y + a.page_box.h, b.page_box.y + b.page_box.h)
    shared = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    return shared <= 0.1 * min(a.page_box.w * a.page_box.h, b.page_box.w * b.page_box.h)


def _largest_raster(fig: Figure) -> Optional[np.ndarray]:
    """The biggest picture placed on a figure cut from a PDF (its `image_boxes`), when the figure holds more than it
    (a drawn scheme or a second picture beside it); None otherwise."""
    if fig.image is None or not fig.image_boxes:
        return None
    H, W = fig.image.shape[:2]
    x, y, w, h = max(fig.image_boxes, key=lambda b: b[2] * b[3])
    x0, y0, x1, y1 = max(0, int(x)), max(0, int(y)), min(W, int(round(x + w))), min(H, int(round(y + h)))
    if x1 - x0 < 16 or y1 - y0 < 16 or (x1 - x0) * (y1 - y0) >= 0.9 * W * H:
        return None
    return fig.image[y0:y1, x0:x1]


def _views(fig: Figure) -> list[np.ndarray]:
    """What a figure can be compared as: its whole image, and its largest placed picture when that is less."""
    big = _largest_raster(fig)
    return [fig.image] + ([big] if big is not None else [])


def _same_picture(a: list[np.ndarray], b: list[np.ndarray]) -> tuple[float, float]:
    """How far two figures show one picture: the best `_agreement` of any view of `a` with any view of `b` turned by
    0, 90, 180 or 270 degrees (a landscape figure printed sideways, a page set to landscape), and the scale of `a`
    over `b` at that view (pixels per pixel, from their trimmed areas).  Stops at the first view that reaches
    SAME_PICTURE."""
    best, scale = 0.0, 1.0
    for x in a:
        for y in b:
            for k in range(4):
                yk = np.ascontiguousarray(np.rot90(y, k))
                s = _agreement(x, yk)
                if s > best:
                    ta, tb = _trimmed_gray(x).shape, _trimmed_gray(yk).shape
                    best, scale = s, float(np.sqrt(ta[0] * ta[1] / max(1, tb[0] * tb[1])))
                if best >= SAME_PICTURE:
                    return best, scale
    return best, scale


def _at_file_scale(fig: Figure, like: Figure, scale: float) -> Figure:
    """`fig`, cut from the article PDF, in the place of `like` (its id, label and caption), resampled by `scale` (the
    file's pixels per PDF pixel, measured on the figure the file does show), with its text and picture boxes: two
    panels of one picture, one from a file and one from the PDF, then compare at one scale instead of reading as a
    magnified view.  The scale is kept within 1/4..4 and the pixel budget of a PDF cut."""
    import cv2
    h, w = fig.image.shape[:2]
    s = float(np.clip(scale, 0.25, 4.0)) if np.isfinite(scale) and scale > 0 else 1.0
    s = min(s, float(np.sqrt(pdfdoc.MAX_PIXELS / max(1, h * w))))
    if abs(s - 1.0) < 0.05:
        img = fig.image
    else:
        img = cv2.resize(fig.image, (max(16, round(w * s)), max(16, round(h * s))),
                         interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    sx, sy = img.shape[1] / w, img.shape[0] / h

    def box(b):
        return [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy]
    out = Figure(like.id, like.label, fig.page, fig.page_box, like.caption or fig.caption, img, dpi=fig.dpi * sx,
                 text_boxes=[box(b) for b in fig.text_boxes], image_boxes=[box(b) for b in fig.image_boxes])
    refs = getattr(fig, "image_refs", None)
    if refs is not None:
        out.image_refs = [  # type: ignore[attr-defined]
            {**r, "box": box(r["box"]), "full": box(r["full"])} for r in refs]
    return out


def _stamp_note(paper: Paper) -> str:
    """The status note for a PDF whose large diagonal stamp was taken off its pages before its figures were cut
    (pdfdoc.load sets `stamp_pages` and `stamp_text`); "" when there was none, or when no figure was cut from the
    PDF.  Only a stamp whose text says so is called a retraction stamp; any other is a watermark, quoted."""
    n = getattr(paper, "stamp_pages", 0) or 0
    if n <= 0 or not any(f.page for f in paper.figures):
        return ""
    where = f"taken off {n} page{'s' if n > 1 else ''} before the figures were cut"
    text = getattr(paper, "stamp_text", "") or ""
    if pdfdoc.is_retraction(text):
        return f"publisher's retraction stamp {where}"
    shown = _quoted(text)
    return f"a large diagonal watermark{f' ({shown})' if shown else ''} {where}"


def _quoted(text: str, limit: int = 40) -> str:
    """A stamp's text for a status line: in quotes, on one line, cut at `limit` characters; "" when it has no
    letter or digit to show (a font without a character map)."""
    text = " ".join(text.replace('"', "'").split())
    if not any(ch.isalnum() for ch in text):
        return ""
    return f'"{text[:limit].rstrip()}..."' if len(text) > limit else f'"{text}"'


def _unique_ids(figs: list[Figure]) -> None:
    """Figure ids name files (figures/<id>.png), panels and evidence, so two figures must never share one."""
    used: set[str] = set()
    for f in figs:
        base, n = f.id, 1
        while f.id in used:
            n += 1
            f.id = f"{base}-{n}"
        used.add(f.id)


def _supplement(src: Sources, p: Path, label: str, origin: str, prefix: str, depth: int) -> None:
    ext = p.suffix.lower()
    sf = SourceFile(p.name, label, "other", "", origin, path=p)
    src.files.append(sf)
    try:
        if ext in (".pdf", ".docx"):
            share = article_copy(p, src.article)
            # no article text to compare (no PDF or XML, or a scan): a PDF stamped as retracted on every page
            stamped = not src.article and stamped_copy(p)
            if share or stamped:
                sf.kind = "pdf" if ext == ".pdf" else "document"
                sf.status = "not analysed: another copy of the article itself (" + (
                    f"{share:.0%} of its text, from all through it)" if share else
                    "the publisher's retraction stamp on every page)")
                return
        if ext == ".pdf":
            sp = pdfdoc.load(p)
            sf.kind = "pdf"
            for f in sp.figures:
                f.id = f"{prefix}-{f.id}"
                f.label = f"{label}: {f.label}"
                src.paper.figures.append(f)
            sp.source = p.name
            src.supp_papers.append(sp)
            t = tbl.read_pdf_tables(p, p.name, max_pages=40)
            src.tables += t
            stamped = _stamp_note(sp)
            sf.figures, sf.tables, sf.status = len(sp.figures), len(t), "analysed" + (f" ({stamped})" if stamped
                                                                                       else "")
        elif ext in TABLE_EXT:
            t = tbl.read_any(p, p.name)
            sf.kind, sf.tables = "spreadsheet", len(t)
            src.tables += t
            sf.status = "analysed" if t else "not analysed: could not read it as a table"
        elif ext == ".docx":
            t, text, imgs = tbl.read_docx(p, p.name)
            sf.kind = "document"
            src.tables += t
            src.supp_papers.append(Paper(source=p.name, pages=[text], page_count=1))
            for k, data in enumerate(imgs[:40]):
                img = read_image(data)
                if img is not None and min(img.shape[:2]) >= 80:
                    src.paper.figures.append(_image_figure(img, f"{prefix}-img{k + 1}", f"{label}: image {k + 1}"))
                    sf.figures += 1
            sf.tables, sf.status = len(t), "analysed"
        elif ext in IMAGE_EXT:
            img = _read_image(p)
            sf.kind = "image"
            if img is None:
                sf.status = "not analysed: unreadable image"
            else:
                src.paper.figures.append(_image_figure(img, prefix, label))
                pages = _page_count(p) if ext in (".tif", ".tiff") else 1
                sf.figures, sf.status = 1, "analysed" + (f" (page 1 of {pages})" if pages > 1 else "")
                sf.exif = _exif(p)
        elif depth == 0 and (zipfile.is_zipfile(p) or ext in (".gz", ".tgz") and tarfile.is_tarfile(p)):
            sf.kind = "archive"
            out = p.parent / (p.stem + "_unpacked")
            out.mkdir(exist_ok=True)
            members, skipped = _unpack(p, out)
            sf.status = f"unpacked: {len(members)} files" + (f" ({skipped} more not examined)" if skipped else "")
            for k, (m, inner) in enumerate(members):
                _supplement(src, m, f"{label} / {inner}", origin, f"{prefix}{_letters(k)}", depth + 1)
        elif ext == ".doc":
            sf.kind, sf.status = "document", "not analysed: old .doc format (save as .docx to include it)"
        else:
            sf.status = f"not analysed: {ext or 'unknown'} files are not supported"
    except Exception as e:                      # one bad file must not sink the whole report
        sf.status = f"not analysed: {type(e).__name__}"


def _letters(k: int) -> str:
    """a..z, then aa, ab, ...: archive members never share a prefix."""
    out = ""
    k += 1
    while k:
        k, r = divmod(k - 1, 26)
        out = chr(97 + r) + out
    return out


def _page_count(p: Path) -> int:
    """Pages of a multi-page TIFF.  Only the first is screened: the others are usually channels or z-slices of the
    same field, which would match each other as 'duplicates'."""
    try:
        from PIL import Image
        with Image.open(p) as im:
            return int(getattr(im, "n_frames", 1) or 1)
    except Exception:
        return 1


def _unpack(p: Path, out: Path) -> tuple[list[tuple[Path, str]], int]:
    """Write an archive's files into `out` and return [(file, path inside the archive)] plus how many files were
    left out.  Folder names are dropped but every file keeps its own name (Fig1/blot.tif and Fig2/blot.tif are two
    files); nothing is written outside `out`.  Members are copied in chunks against a per-file and a per-archive
    byte budget, and a member that claims an absurd compression ratio is skipped unread."""
    kept: list[tuple[Path, str]] = []
    used: set[str] = set()
    budget = [MAX_ARCHIVE_BYTES]
    skipped = 0

    def wanted(name: str) -> bool:
        parts = PurePosixPath(name.replace("\\", "/")).parts
        return bool(parts) and "__MACOSX" not in parts and not parts[-1].startswith(".")

    def dest_for(name: str) -> Path:
        parts = [q for q in PurePosixPath(name.replace("\\", "/")).parts if q not in ("", ".", "..", "/")]
        base = "".join(c if c.isalnum() or c in "._- " else "_" for c in (parts[-1] if parts else "file"))[:120]
        base = base.lstrip(". ") or "file"
        cand, n = base, 1
        while cand.lower() in used:
            n += 1
            stem, dot, ext = base.rpartition(".")
            cand = f"{stem}_{n}.{ext}" if dot and stem else f"{base}_{n}"
        used.add(cand.lower())
        return out / cand

    def copy(fh, dest: Path, declared: int) -> bool:
        limit = min(MAX_MEMBER_BYTES, budget[0], declared if declared >= 0 else MAX_MEMBER_BYTES)
        n = 0
        try:
            with open(dest, "wb") as fo:
                while True:
                    chunk = fh.read(1 << 20)
                    if not chunk:
                        break
                    n += len(chunk)
                    if n > limit:
                        raise ValueError("member larger than declared or over budget")
                    fo.write(chunk)
        except (OSError, ValueError, zipfile.BadZipFile, tarfile.TarError, EOFError):
            dest.unlink(missing_ok=True)
            return False
        budget[0] -= n
        return True

    def order(items, name):
        # files we can analyse first, so a README or a movie does not use up the 30 places
        return sorted(items, key=lambda it: Path(name(it)).suffix.lower() not in ANALYSED_EXT)

    if zipfile.is_zipfile(p):
        with zipfile.ZipFile(p) as z:
            infos = [i for i in z.infolist()[:MAX_SCANNED] if not i.is_dir() and wanted(i.filename)]
            for info in order(infos, lambda i: i.filename):
                ratio = info.file_size / max(info.compress_size, 1)
                if len(kept) >= MAX_MEMBERS or info.file_size > min(MAX_MEMBER_BYTES, budget[0]) \
                        or info.file_size > 2 ** 20 and ratio > MAX_RATIO:
                    skipped += 1
                    continue
                dest = dest_for(info.filename)
                try:
                    with z.open(info) as fh:
                        ok = copy(fh, dest, info.file_size)
                except (RuntimeError, NotImplementedError, OSError, zipfile.BadZipFile):    # encrypted, odd codec
                    ok = False
                if ok:
                    kept.append((dest, info.filename))
                else:
                    skipped += 1
    else:
        with tarfile.open(p) as t:
            members, seen = [], 0
            for k, m in enumerate(t):            # iterate: getmembers() would index a million-entry bomb first
                seen += m.size
                if k >= MAX_SCANNED or seen > 8 * MAX_ARCHIVE_BYTES:
                    break                        # reaching the next header means inflating everything before it
                if m.isfile() and wanted(m.name):
                    members.append(m)
            for m in order(members, lambda m: m.name):
                if len(kept) >= MAX_MEMBERS or m.size > min(MAX_MEMBER_BYTES, budget[0]):
                    skipped += 1
                    continue
                fh = t.extractfile(m)
                if fh is None:
                    continue
                dest = dest_for(m.name)
                with fh:
                    if copy(fh, dest, m.size):
                        kept.append((dest, m.name))
                    else:
                        skipped += 1
    return kept, skipped


# A supplementary file that holds the article's own text is the article again: the publisher's "Download PDF"
# (another rendering, so its bytes differ from the copy the scan read) or a manuscript draft deposited with the paper.
# Its figures would "match" the article's panel for panel.  Two measures of the article's word 8-grams found in the
# file, against each copy of the article (PDF, JATS XML), on the 247 supplementary PDF and Word files of the dev papers
# of both benchmarks:
#   share   the share of the article's 8-grams.  The 48 publisher copies hold 71-100% of the article PDF's text
#           (37-87% of the XML's), the two manuscript drafts that carry the figures 38% and 68%; the genuine files at
#           most 23% of the PDF's (a third draft, without figures) and 36% of the XML's (a response to the reviewers:
#           PLOS XML holds the review history).  A genuine "Supplementary Materials and Methods" that reprints the
#           methods of a short article holds a third of it too.
#   spread  how many of ten equal stretches of the article's text have a quarter or more of their 8-grams in the
#           file.  A copy or a draft runs through the whole article: 9-10 stretches of the PDF for every copy and
#           both drafts (6-10 of the XML); a reprinted section only through the stretches it fills: 0-3 of the PDF
#           for every genuine file, 0-2 for those with figures (0-6 of the XML, the response to the reviewers 6).
# A copy needs both, against one copy of the article.  (The share of the file's own text that is the article's does
# not separate them: a figure-legend file is all article text, a methods reprint two thirds, while one draft, a
# 75-page submission bundled with its reviews, is a quarter.)
ARTICLE_COPY = 0.3
COPY_SPREAD = 7
SPREAD_PARTS = 10
SPREAD_SHARE = 0.25
MIN_GRAMS = 300           # an article with less text than this (a scan without a text layer) is not compared
MAX_TEXT_PAGES = 400


@dataclass
class ArticleText:
    """One copy of the article (its PDF or its JATS XML): its word 8-grams, and those of each of SPREAD_PARTS
    equal stretches of its text."""
    grams: set
    parts: list


def _gram_list(text: str, k: int = 8) -> list[str]:
    w = re.findall(r"[a-z]{3,}", text.lower())
    return [" ".join(w[i:i + k]) for i in range(len(w) - k + 1)]


def word_grams(text: str, k: int = 8) -> set[str]:
    """Runs of k words (three letters or more, lower case): unchanged by layout, line breaks and numbers."""
    return set(_gram_list(text, k))


def file_text(p: Path) -> str:
    """The plain text of a PDF, Word or JATS XML file; "" when it cannot be read."""
    ext = p.suffix.lower()
    try:
        if ext == ".pdf":
            import pymupdf
            with pymupdf.open(p) as d:
                return "\n".join(d[i].get_text() for i in range(min(d.page_count, MAX_TEXT_PAGES)))
        if ext == ".docx":
            import docx
            return "\n".join(par.text for par in docx.Document(str(p)).paragraphs)
        if ext in (".xml", ".nxml"):
            return _jats_text(p)
    except Exception:                       # noqa: BLE001 - an unreadable file is simply not compared
        pass
    return ""


def article_grams(*copies: Optional[Path]) -> list[ArticleText]:
    """The text of each copy of the article given (its PDF, its JATS XML) that has enough of it to compare."""
    out = []
    for p in copies:
        if p is not None:
            seq = _gram_list(file_text(Path(p)))
            if len(set(seq)) >= MIN_GRAMS:
                n = len(seq)
                out.append(ArticleText(set(seq), [set(seq[k * n // SPREAD_PARTS:(k + 1) * n // SPREAD_PARTS])
                                                  for k in range(SPREAD_PARTS)]))
    return out


def _measures(p: Path, article: list[ArticleText]) -> list[tuple[float, int]]:
    """(share, spread) of the PDF or Word file `p` against each copy of the article (see ARTICLE_COPY)."""
    if not article or p.suffix.lower() not in (".pdf", ".docx"):
        return []
    g = word_grams(file_text(p))
    return [(len(g & a.grams) / len(a.grams),
             sum(bool(part) and len(part & g) >= SPREAD_SHARE * len(part) for part in a.parts)) for a in article]


def article_share(p: Path, article: list[ArticleText]) -> float:
    """The largest share of the article's text (word 8-grams, over its copies) that the PDF or Word file `p` holds."""
    return max((share for share, _ in _measures(p, article)), default=0.0)


def article_copy(p: Path, article: list[ArticleText]) -> float:
    """The share of the article's text that `p` holds when `p` is another copy of the article (ARTICLE_COPY of it
    or more, spread through COPY_SPREAD of its SPREAD_PARTS stretches or more, against one copy of the article);
    0.0 when it is not."""
    return max((share for share, spread in _measures(p, article)
                if share >= ARTICLE_COPY and spread >= COPY_SPREAD), default=0.0)


def stamped_copy(p: Path, max_pages: int = 40) -> bool:
    """A PDF that carries the publisher's retraction stamp on every page (pdfdoc.stamp_texts, a stamp whose text
    says "retracted"; two pages or more): the retracted article's own "Download PDF", used when there is no article
    text to compare.  On the dev papers of both benchmarks the 31 supplementary PDFs stamped on every page were all
    the publisher's copy of the article, each stamped "RETRACTED ARTICLE", and none of the other 127 carried a stamp.
    Another watermark on every page ("DRAFT", "ARTICLE IN PRESS") says nothing about whose file it is."""
    if p.suffix.lower() != ".pdf":
        return False
    try:
        import pymupdf
        with pymupdf.open(p) as d:
            n = min(d.page_count, max_pages)
            return n >= 2 and all(any(map(pdfdoc.is_retraction, pdfdoc.stamp_texts(d[i]))) for i in range(n))
    except Exception:                       # noqa: BLE001 - an unreadable file is not a copy
        return False


def _jats_text(xml: Path) -> str:
    s = xml.read_text(errors="replace")
    s = re.sub(r"<(xref|sup|sub)[^>]*>", "", s)
    s = re.sub(r"</(p|title|sec|caption|td|th|tr|ref)>", "\n", s)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"<!\[CDATA\[|\]\]>", "", s)
    s = re.sub(r"[ \t]+", " ", s)
    return s


def copy_into(run: Path, files: list[SourceFile]) -> None:
    d = run / "supplements"
    d.mkdir(exist_ok=True)
    for f in files:
        if f.path is not None and f.path.exists() and f.kind != "archive":
            try:
                shutil.copy(f.path, d / f.path.name)
            except OSError:
                pass
