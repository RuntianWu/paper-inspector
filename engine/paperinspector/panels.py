"""Cut a figure into panels and guess what each panel shows.

Panels are separated by gutters: rows or columns that are (almost) one flat colour.  A recursive XY-cut finds them,
which handles the usual grids and the ragged layouts journals produce.  Each leaf is trimmed to its content and typed
(blot, micrograph, photo, chart, text) so later checks know what to compare with what.
"""
from __future__ import annotations

import string
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .models import Box, Figure, Panel

MIN_PANEL = 28            # px; smaller leaves are labels, arrows, scale bars
MIN_GAP = 3               # px of flat background between panels
MAX_DEPTH = 8


def segment(fig: Figure) -> list[Panel]:
    img = fig.image
    if img is None:
        return []
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    flat = _flat_mask(img, gray)
    boxes: list[tuple[int, int, int, int]] = []
    H, W = gray.shape
    placed = [b for b in fig.image_boxes if b[2] * b[3] >= MIN_PANEL * MIN_PANEL]
    overlays = _overlays(placed)
    if len(placed) >= 2:
        # one raster per panel: the PDF already knows where each panel is.  Only a big composite raster is cut further.
        for bx, by, bw, bh in placed:
            x0, y0 = int(max(bx, 0)), int(max(by, 0))
            x1, y1 = int(min(bx + bw, W)), int(min(by + bh, H))
            if bw * bh >= 0.35 * W * H:
                _xycut(flat, x0, y0, x1 - x0, y1 - y0, 0, boxes)
            else:
                boxes.append(_trim(flat, x0, y0, x1 - x0, y1 - y0))
        boxes = [b for b in boxes if b is not None]
        boxes = [boxes[i] for i in distinct(boxes)]
    else:
        _xycut(flat, 0, 0, W, H, 0, boxes)
    line_art = stats(img)["flat_light"] > 0.75     # a figure of plots and diagrams, not of pictures
    min_side = max(MIN_PANEL, int(0.035 * min(H, W)))   # labels and tick marks in a high-resolution figure are not panels
    panels: list[Panel] = []
    for (x, y, w, h) in sorted(boxes, key=lambda b: (round(b[1] / 40), b[0])):
        if w < min_side or h < min_side:
            continue
        crop = img[y:y + h, x:x + w]
        kind, rescued = classify_detail(crop, line_art)
        tm = np.zeros((h, w), bool)
        for bx, by, bw, bh in fig.text_boxes:
            x0, y0 = int(max(bx - x, 0)), int(max(by - y, 0))
            x1, y1 = int(min(bx + bw - x, w)), int(min(by + bh - y, h))
            if x1 > x0 and y1 > y0:
                tm[y0:y1, x0:x1] = True
        p = Panel(id="", figure_id=fig.id, box=Box(x, y, w, h), kind=kind, image=crop,
                  text_mask=tm if tm.any() else None, rescued=rescued)
        om = _overlay_mask(overlays, x, y, w, h)
        if om is not None:
            p.overlay_mask = om   # type: ignore[attr-defined]
        panels.append(p)
    letters = _labels(len(panels))
    for p, l in zip(panels, letters):
        p.id = f"{fig.id}.{l}"
    fig.panels = panels
    return panels


# Two rasters stacked on one spot of the page (a picture over its own slightly larger copy, or over a backing image)
# trim to the same panel, which then "duplicates" itself: a chart compared with itself.  Two boxes that share
# SAME_PANEL of the larger one's area are one panel.  On the dev papers of both benchmarks, 22 pairs of boxes in one
# figure share 86% or more of the larger box, all of them such stacks.  Every other overlapping pair shares 71% or
# less: a raster over part of a bigger one (an inset, a strip, a figure over a full-page scan), whose pixels the
# overlay mask already hides in the panel beneath.  The same 0.8 is where _overlay_mask takes a raster on top to be
# the panel itself.
SAME_PANEL = 0.8


def distinct(boxes: list) -> list[int]:
    """Indices of the boxes to keep, in their order: a box that shares SAME_PANEL of the larger one's area with a box
    already kept is the same panel and is left out.  The larger box is kept; it holds the other's pixels."""
    kept: list[int] = []
    for i in sorted(range(len(boxes)), key=lambda i: -boxes[i][2] * boxes[i][3]):
        x, y, w, h = boxes[i]
        for j in kept:
            X, Y, W, H = boxes[j]
            iw = min(x + w, X + W) - max(x, X)
            ih = min(y + h, Y + H) - max(y, Y)
            if iw > 0 and ih > 0 and iw * ih >= SAME_PANEL * max(w * h, W * H):
                break
        else:
            kept.append(i)
    return sorted(kept)


def _overlays(placed: list) -> list:
    """Rasters placed on top of a bigger raster (a magnified inset, a colour key, a logo).  The rendered figure is a
    composite, so the inset's pixels also sit inside the panel cut from the raster beneath; that panel must not
    compare them, or the inset 'duplicates' its own pixels."""
    out = []
    for i, (x, y, w, h) in enumerate(placed):
        for j, (X, Y, W, H) in enumerate(placed):
            if i == j or W * H <= w * h:
                continue
            iw = min(x + w, X + W) - max(x, X)
            ih = min(y + h, Y + H) - max(y, Y)
            if iw > 0 and ih > 0 and iw * ih >= 0.8 * w * h:
                out.append((x, y, w, h))
                break
    return out


def _overlay_mask(overlays: list, x: int, y: int, w: int, h: int):
    """Where overlays cover this panel, unless the panel is the overlay itself."""
    m = None
    for ox, oy, ow, oh in overlays:
        ox, oy, ow, oh = ox - 2, oy - 2, ow + 4, oh + 4       # the inset's resampled edge
        x0, y0 = max(ox, x), max(oy, y)
        x1, y1 = min(ox + ow, x + w), min(oy + oh, y + h)
        if x1 <= x0 or y1 <= y0 or (x1 - x0) * (y1 - y0) >= 0.8 * w * h:
            continue
        if m is None:
            m = np.zeros((h, w), bool)
        m[int(y0 - y):int(np.ceil(y1 - y)), int(x0 - x):int(np.ceil(x1 - x))] = True
    return m


def _labels(n: int) -> list[str]:
    al = string.ascii_lowercase
    return [al[i] if i < 26 else al[i // 26 - 1] + al[i % 26] for i in range(n)]


def _flat_mask(img: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """True where a pixel looks like page background: near-white (a blot's grey background is content, not gutter),
    or - for figures drawn on their own uniform dark or coloured ground - that ground colour."""
    white = gray >= 246
    border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
    bg = float(np.median(border))
    if bg < 240 and border.std() < 4:
        return white | (np.abs(gray.astype(np.int16) - int(bg)) <= 4)
    return white


def _trim(flat: np.ndarray, x: int, y: int, w: int, h: int):
    sub = flat[y:y + h, x:x + w]
    rows = np.where(~sub.all(axis=1))[0]
    cols = np.where(~sub.all(axis=0))[0]
    if len(rows) == 0 or len(cols) == 0:
        return None
    return (x + int(cols[0]), y + int(rows[0]), int(cols[-1] - cols[0] + 1), int(rows[-1] - rows[0] + 1))


def _runs(profile: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    """Runs of True at least min_len long, as (start, end)."""
    out, start = [], None
    for i, v in enumerate(profile):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= min_len:
                out.append((start, i))
            start = None
    if start is not None and len(profile) - start >= min_len:
        out.append((start, len(profile)))
    return out


def _xycut(flat: np.ndarray, x: int, y: int, w: int, h: int, depth: int, out: list) -> None:
    sub = flat[y:y + h, x:x + w]
    if sub.size == 0:
        return
    # trim flat margins
    rows = np.where(~sub.all(axis=1))[0]
    cols = np.where(~sub.all(axis=0))[0]
    if len(rows) == 0 or len(cols) == 0:
        return
    y0, y1, x0, x1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    x, y, w, h = x + x0, y + y0, x1 - x0, y1 - y0
    sub = flat[y:y + h, x:x + w]
    if depth >= MAX_DEPTH or w < MIN_PANEL * 2 and h < MIN_PANEL * 2:
        out.append((x, y, w, h))
        return
    # a gutter row/column is ≥ 98.5% background (tolerates a stray dot)
    row_flat = sub.mean(axis=1) >= 0.985
    col_flat = sub.mean(axis=0) >= 0.985
    rgaps = [g for g in _runs(row_flat, MIN_GAP) if g[0] > 0 and g[1] < h]
    cgaps = [g for g in _runs(col_flat, MIN_GAP) if g[0] > 0 and g[1] < w]
    if not rgaps and not cgaps:
        out.append((x, y, w, h))
        return
    # cut along the axis with the widest gutter; that is the outermost structure of the layout
    rbest = max((g[1] - g[0] for g in rgaps), default=0)
    cbest = max((g[1] - g[0] for g in cgaps), default=0)
    if rbest >= cbest:
        edges = [0] + [v for g in rgaps for v in g] + [h]
        for a, b in zip(edges[::2], edges[1::2]):
            if b - a > 0:
                _xycut(flat, x, y + a, w, b - a, depth + 1, out)
    else:
        edges = [0] + [v for g in cgaps for v in g] + [w]
        for a, b in zip(edges[::2], edges[1::2]):
            if b - a > 0:
                _xycut(flat, x + a, y, b - a, h, depth + 1, out)


def stats(crop: np.ndarray) -> dict:
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    small = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA) if min(gray.shape) > 8 else gray
    q = (crop // 32).reshape(-1, 3)
    uniq = len(np.unique(q[:: max(1, len(q) // 20000)], axis=0))
    ink = gray[gray < 235]
    if len(ink) > 50:
        hist = np.bincount(ink.ravel(), minlength=256).astype(np.float64)
        pr = hist[hist > 0] / hist.sum()
        tone_entropy = float(-(pr * np.log2(pr)).sum())
    else:
        tone_entropy = 0.0
    g32 = gray.astype(np.float32)
    m = cv2.blur(g32, (3, 3))
    local_sd = np.sqrt(np.maximum(cv2.blur(g32 * g32, (3, 3)) - m * m, 0))
    flat_light = float(((local_sd < 1.8) & (gray > 235)).mean())
    ink = gray < 200
    dark_ink = float((gray[ink] < 90).mean()) if ink.sum() > 30 else 0.0
    nonwhite = gray < 235
    mid_share = float(((gray > 90) & nonwhite).sum() / max(1, nonwhite.sum()))
    flat_any = _flat_share(gray)
    mid = (gray > 25) & (gray < 235)
    flat_color = float(((local_sd < 1.0) & mid).sum() / max(1, mid.sum())) if mid.sum() > 100 else 0.0
    long_axis = 0 if gray.shape[0] >= gray.shape[1] else 1
    along_var = float(g32.mean(axis=1 - long_axis).std())          # change along the long side
    cross_var = float(g32.std(axis=1 - long_axis).mean())          # change across it
    pure_white = float((gray >= 254).mean())
    return {
        "pure_white": pure_white,
        "noise": float(np.median(local_sd)),
        "flat_exact": float(((local_sd < 0.01) & (gray > 25)).mean()),
        "flat_any": flat_any,
        "mid_share": mid_share,
        "flat_color": flat_color,
        "along_var": along_var,
        "cross_var": cross_var,
        "flat_light": flat_light,
        "dark_ink": dark_ink,
        "tone_entropy": tone_entropy,
        "mean": float(gray.mean()),
        "white": float((gray > 235).mean()),
        "dark": float((gray < 40).mean()),
        "sat": float(sat.mean()),
        "texture": float(np.abs(lap).mean()),
        "colors": uniq,
        "row_var": float(small.mean(axis=1).std()),
        "col_var": float(small.mean(axis=0).std()),
    }


def _flat_share(gray: np.ndarray, side: int = 160) -> float:
    """Share of non-black pixels with no texture at all, measured at a fixed coarse scale: upscaling (common in
    published blots) smooths noise away, so the panel is first brought down to ~160 px on its short side."""
    s = min(1.0, side / max(1, min(gray.shape)))
    g = gray if s >= 1 else cv2.resize(gray, (max(8, int(gray.shape[1] * s)), max(8, int(gray.shape[0] * s))),
                                       interpolation=cv2.INTER_AREA)
    g = g.astype(np.float32)
    m = cv2.blur(g, (3, 3))
    sd = np.sqrt(np.maximum(cv2.blur(g * g, (3, 3)) - m * m, 0))
    lit = g > 25
    return float(((sd < 0.5) & lit).sum() / max(1, lit.sum())) if lit.sum() > 100 else 0.0


# A camera image almost never has exactly white pixels: even the light background of a scanned blot carries noise,
# and a fluorescence image has none at all.  Rendered charts, diagrams and labels sit on a page of exactly white
# pixels.  So a panel the rules below would call a chart is kept as a picture when it has (almost) no pure white and
# is not mostly flat colour fills - unless it is a cut-off piece of a plot: a tall thin sliver (blots are wide), a
# small coloured fragment, or coloured graphics with no camera noise outside a dark field.  Measured on 600 panels
# the scan had typed "chart" (both halves, labelled by eye): about 19% of those in the figures retraction notices
# name were blots or micrographs.  Of the strong findings these rescued panels newly produced on the dev half, about a
# third were real copies and the rest the usual look-alikes, so findings that rest on a rescued panel are reported at
# medium severity at most (pipeline._cap_rescued).
CAMERA_WHITE = 0.015    # share of pixels at grey 254 or above, at most
CAMERA_FLAT = 0.86      # share of mid-tone pixels in perfectly flat fills, below


def _camera(crop: np.ndarray, s: dict, h: int, w: int) -> bool:
    if s["pure_white"] >= CAMERA_WHITE or s["flat_color"] >= CAMERA_FLAT:
        return False
    if h > 4 * w:
        return False                    # a sliver of a bar
    if s["sat"] > 0.12 and (h * w < 10000 or s["noise"] == 0 and s["dark"] < 0.45):
        return False                    # coloured fills without camera noise, or a small coloured fragment
    if w < 2 * h and s["flat_exact"] > 0.32:
        return False                    # a third of it drawn flat fill: bars, boxes, plots (wide blot strips excepted)
    from .imgutil import gray, periodicity
    return periodicity(gray(crop)) <= 0.45  # hatched or checkered bars repeat by design; camera images reach 0.37


def classify(crop: np.ndarray, line_art_figure: bool = False) -> str:
    return classify_detail(crop, line_art_figure)[0]


def classify_detail(crop: np.ndarray, line_art_figure: bool = False) -> tuple[str, bool]:
    """The panel's kind, and whether it was rescued: called a chart by the rules but kept as a picture."""
    h, w = crop.shape[:2]
    if h < MIN_PANEL or w < MIN_PANEL:
        return "text", False
    s = stats(crop)
    kind = _classify(s, h, w, line_art_figure)
    if kind == "chart" and _camera(crop, s, h, w):
        return _picture_kind(s, h, w), True
    if kind in ("blot", "micrograph", "photo"):
        drawn = _drawn(crop, s, h, w)
        if drawn:
            return drawn, False
    return kind, False


# Rendered graphics the rules above let through as pictures.  Figures in many journals are JPEG-compressed, so a plot
# or a label in grey ink loses the exactly flat fills the chart rules look for, has no stroke dark enough for the
# "black ink on a page" rule, and reads as "a blot on a white background".  Two signatures, each checked only where the
# panel would otherwise be a picture:
#   a rendered page: at least DRAWN_WHITE of it exactly white, DRAWN_TONES of it in its three most common grey tones,
#     almost no noise (median local spread DRAWN_NOISE), its marks strokes rather than a spray of separate dots (at
#     most DRAWN_SPECKS marks per marked pixel: a flow-cytometry dot plot, which holds real copies, stays a picture),
#     and a straight run of marks across PAGE_LINE of the panel (an axis, a bar baseline, a table rule) - survival
#     curves, tables, bar charts;
#   a label snippet: smaller than LABEL_SIDE on one side, mostly light page (also when JPEG has moved the page off
#     exact white), its marks several separate glyphs (the largest at most LABEL_MARK of all marks; a blot strip's
#     bands are one or two blobs), with crisp edges (at most LABEL_SOFT pixels on a soft ramp per marked pixel) and
#     no thick, textured marks (a dot of a dot blot, a cell, a band).
# An adversarial review planted realistic pictures on white pages: dot blots, transwell and colony images on a
# clipped page, small inverted gels, short tilted strips.  Before the straight-run, crisp-edge and textured-core
# conditions 141 of the 825 such pictures the old rules call pictures were moved; with them, 3.  In a broad sweep of
# 18 kinds of picture (3,638 that the old rules call pictures, sizes, resampling and JPEG quality varied) 36 are still
# moved, 1%: mostly adipose tissue, immunohistochemistry with large lumens, kymographs and narrow strips on a white
# page.  On the labelled dev panels the three conditions cost 3 of the 56 moved (soft-edged labels).
# Neither applies to a row of bands: a blot strip on a clipped white page (or with a white margin) has smooth,
# separate bands that pass both signatures, but its edge energy lies on horizontal edges (77-90% for synthetic strips,
# against 74% at most for the rendered graphics the rules move), or partly so with thick marks (bands; letters and
# plotted lines are thin).  Of 1,944 synthetic strips on white pages none is moved (676 were before this guard).
# Measured on 1,336 panels of the new journals' dev half typed as pictures, labelled by eye (836 in a clone or
# duplicate finding, 500 at random): the two move 53 of 171 charts, diagrams and label snippets and none of the 1,042
# blots, micrographs and photos, nor any of the 82 flow-cytometry plots (they hold real copies and stay comparable);
# none of the 231 panels that hold a real copy on the dev bench (both sets).  A third rule (the "blot on a white
# background" rule's own panels with a third of them exactly white) moved 6 more but also a dense flow plot, and was
# left out.
DRAWN_WHITE = 0.4
DRAWN_TONES = 0.85
DRAWN_NOISE = 2.5
DRAWN_SPECKS = 0.15     # moved charts 0.11 at most (JPEG specks along thin lines); sparse dot plots 0.19 or more
PAGE_LINE = 0.4         # a rendered page has a straight run of marks this long (share of width or height)
LABEL_SOFT = 0.3        # label glyphs have crisp edges: soft ramp pixels per marked pixel, at most
CORE_DEPTH, CORE_SHARE, CORE_SPREAD = 3.5, 0.05, 3.0     # thick, textured marks are a picture's dots or cells
LABEL_SIDE = 60
LABEL_LIGHT = 0.55
LABEL_MARK = 0.5
BAND_EDGES = 0.75       # share of edge energy on horizontal edges above which the marks are a row of bands
BAND_EDGES_THICK, BAND_CORE = 0.6, 0.1   # or this share, with marks this thick (ink deeper than 2.5 px)


def _page_tone(g: np.ndarray) -> tuple[int, np.ndarray]:
    hist = np.bincount(g.ravel(), minlength=256).astype(float)
    tone = int(np.argmax(np.convolve(hist, np.ones(13), "same")))
    return tone, hist


def _largest_mark(g: np.ndarray, tone: int) -> float:
    """Share of all non-page marks (4 px or more) held by the largest one."""
    nonpage = (np.abs(g.astype(np.int16) - tone) > 6).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(nonpage, 8)
    areas = st[1:, 4][st[1:, 4] >= 4] if n > 1 else np.array([])
    return float(areas.max() / areas.sum()) if len(areas) else 1.0


def _specks(g: np.ndarray, tone: int) -> float:
    """Marks (pixels 20 grey levels off the page) per marked pixel: high for a spray of separate dots, low for lines,
    letters and fills."""
    marked = (np.abs(g.astype(np.int16) - tone) > 20).astype(np.uint8)
    n = cv2.connectedComponents(marked, connectivity=8)[0] - 1
    return n / max(1, int(marked.sum()))


def _band_rows(g: np.ndarray, tone: int) -> bool:
    """Marks that are a row of blot bands: their edges run along the lanes (the top and bottom of each band), and they
    are filled blobs, where the edges of letters and plotted lines run every way and their strokes are thin."""
    f = g.astype(np.float32)
    gx, gy = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    e = np.hypot(gx, gy) >= 40
    ex, ey = float((gx[e] ** 2).sum()), float((gy[e] ** 2).sum())
    horiz = ey / max(ex + ey, 1e-6)
    if horiz >= BAND_EDGES:
        return True
    ink = (f < tone - 40).astype(np.uint8)
    if horiz < BAND_EDGES_THICK or ink.sum() < 20:
        return False
    dist = cv2.distanceTransform(ink, cv2.DIST_L2, 3)
    return float((dist[ink > 0] > 2.5).mean()) >= BAND_CORE


def _straight_run(marked: np.ndarray, h: int, w: int) -> bool:
    """A straight horizontal or vertical run of marks at least PAGE_LINE of the panel's width or height: an axis, a
    bar baseline, a table rule."""
    kh = cv2.getStructuringElement(cv2.MORPH_RECT, (max(12, int(w * PAGE_LINE)), 1))
    kv = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(12, int(h * PAGE_LINE))))
    return bool(cv2.morphologyEx(marked, cv2.MORPH_OPEN, kh).any()
                or cv2.morphologyEx(marked, cv2.MORPH_OPEN, kv).any())


def _textured_cores(g: np.ndarray, marked: np.ndarray) -> bool:
    """Thick marks with texture inside: at least CORE_SHARE of the marks lies CORE_DEPTH px or deeper inside them, and
    the median local spread there is CORE_SPREAD grey levels or more (a dot, a band or a cell; glyphs are thin)."""
    dist = cv2.distanceTransform(marked, cv2.DIST_L2, 3)
    core = dist >= CORE_DEPTH
    n = int(core.sum())
    if n < 15 or n < CORE_SHARE * int(marked.sum()):
        return False
    f = g.astype(np.float32)
    m = cv2.blur(f, (3, 3))
    sd = np.sqrt(np.maximum(cv2.blur(f * f, (3, 3)) - m * m, 0))
    return float(np.median(sd[core])) >= CORE_SPREAD


def _drawn(crop: np.ndarray, s: dict, h: int, w: int) -> Optional[str]:
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    tone, hist = _page_tone(g)
    if _band_rows(g, tone):
        return None                             # a blot strip on a clipped white page: separate, smooth bands
    off = np.abs(g.astype(np.int16) - tone)
    marked = (off > 20).astype(np.uint8)
    sm = np.convolve(hist, np.ones(13), "same")
    top = 0.0
    for _ in range(3):                          # the three most common tones, 13 grey levels each
        p = int(np.argmax(sm))
        top += hist[max(0, p - 6):p + 7].sum()
        sm[max(0, p - 12):p + 13] = 0
    small = min(h, w) < LABEL_SIDE
    if s["pure_white"] >= DRAWN_WHITE and top / g.size >= DRAWN_TONES and s["noise"] <= DRAWN_NOISE \
            and _specks(g, tone) <= DRAWN_SPECKS and _straight_run(marked, h, w):
        return "text" if small else "chart"
    soft = float(((off > 6) & (off <= 20)).sum() / max(1, int(marked.sum())))
    if small and float((g >= 235).mean()) >= LABEL_LIGHT and _largest_mark(g, tone) <= LABEL_MARK \
            and soft <= LABEL_SOFT and not _textured_cores(g, marked):
        return "text"
    return None


def _picture_kind(s: dict, h: int, w: int) -> str:
    if s["dark"] > 0.45 and s["mean"] < 70:
        return "micrograph"           # fluorescence: dark field with coloured signal
    if s["sat"] < 0.08:
        # grayscale: blots and gels are wide strips with horizontal band structure
        if w > h * 1.6 and s["row_var"] > s["col_var"] * 0.8 or w > h * 3:
            return "blot"
        return "micrograph"
    if s["sat"] > 0.18 and s["white"] < 0.25:
        return "micrograph"           # stained tissue
    return "photo"


def _classify(s: dict, h: int, w: int, line_art_figure: bool) -> str:
    if s["pure_white"] > 0.3 and s["dark_ink"] > 0.12 and s["sat"] < 0.4:
        return "chart" if min(h, w) >= 60 else "text"    # rendered page white with black strokes: axes, outlines
    if s["sat"] > 0.12 and (s["flat_color"] > 0.2 and s["white"] > 0.05 or s["flat_color"] > 0.35):
        return "chart"                                    # coloured flat fills: stacked bars, heatmaps, diagrams
    if s["tone_entropy"] < 4.5 and s["colors"] < 40 and s["flat_any"] > 0.2:
        return "chart"                                    # a handful of flat tones: rendered graphics, not a camera
    if s["flat_any"] > 0.47:
        # photographs, scans and micrographs carry noise almost everywhere; plots, diagrams and drawings are mostly
        # flat fills (black backgrounds of fluorescence images are not counted)
        return "chart" if min(h, w) >= 60 else "text"
    if s["white"] > 0.45 and s["sat"] < 0.12 and s["mid_share"] < 0.35:
        return "text"                 # black glyphs on white: a label row, not a blot
    if s["sat"] > 0.12 and s["flat_color"] > 0.6:
        return "chart"                # heatmaps and coloured diagrams: flat fills, no camera noise
    if (h > 4 * w or w > 4 * h) and s["cross_var"] < 3.0 and s["along_var"] > 10:
        return "chart"                # a colour bar or gradient legend
    # line art: flat white page and black strokes (blot bands on a white background are grey, not black)
    if s["dark_ink"] > 0.3 and (s["flat_light"] > 0.45 or line_art_figure and (s["flat_light"] > 0.1 or s["white"] > 0.4)):
        # most of the panel is flat, light background with no camera noise: line art (plots, diagrams, text)
        return "chart" if min(h, w) >= 60 else "text"
    if s["white"] > 0.6 and s["sat"] < 0.08 and s["tone_entropy"] > 5.0 and (w > h * 1.6 or s["texture"] < 6):
        return "blot"                 # a blot on a white background: continuous grey tones, not flat fills
    if s["white"] > 0.6 and s["colors"] < 40 and s["texture"] > 3:
        return "chart" if min(h, w) > 60 else "text"
    if s["white"] > 0.78:
        return "chart"
    return _picture_kind(s, h, w)


# ------------------------------------------------------------------ masks kept with a run

def mask(p: Panel) -> Optional[np.ndarray]:
    """What the comparisons ignore in a panel: printed text (from the PDF and from OCR) and inset pictures placed on
    top of it.  None when there is nothing to ignore."""
    m = p.text_mask
    om = getattr(p, "overlay_mask", None)
    if om is not None and p.image is not None and om.shape == p.image.shape[:2]:
        m = om if m is None else (m | om)
    return m if m is not None and m.any() else None


def _mask_file(folder: Path, pid: str) -> Optional[Path]:
    name = Path(pid).name
    return None if not name or name != pid or name.startswith(".") else Path(folder) / f"{name}.png"


def save_masks(folder: Path, panels_: list[Panel]) -> None:
    """Keep each panel's mask with the run, so a later comparison of two panels (the blink comparator, the AI
    investigator) ignores the same letters and labels the scan ignored."""
    Path(folder).mkdir(parents=True, exist_ok=True)
    for p in panels_:
        m = mask(p)
        f = _mask_file(folder, p.id)
        if m is not None and f is not None:
            cv2.imwrite(str(f), m.astype(np.uint8) * 255)


def load_mask(folder: Path, pid: str, shape: tuple) -> Optional[np.ndarray]:
    """The mask `save_masks` kept for panel `pid`, or None (none kept, an older run, or a size that does not fit)."""
    f = _mask_file(folder, pid)
    if f is None or not f.exists():
        return None
    m = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
    if m is None or m.shape != tuple(shape[:2]):
        return None
    return m > 127
