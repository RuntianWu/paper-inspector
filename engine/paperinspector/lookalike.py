"""Repeats that are not copies.

The clone and duplicate checks confirm a copy on the fine noise layer.  Some honest repeats pass that test, and on the
dev halves of the real-paper sets they were most of the strong false alarms:

  printed   a label, a table glyph, a scale-bar caption, tick marks or a drawn line printed twice carries the same
            anti-aliasing and compression ringing in both places, but not the same camera noise around it;
  periodic  lanes, ladder bands, wells, ticks, table rows and tile grids agree with themselves at every whole multiple
            of their period, while a copy agrees only at its own shift;
  channel   a fluorescence channel shown beside the merge that contains it: the channel can be predicted from the
            merge but not the merge from the channel, and what the channel lacks is an added colour;
  plot      (duplicates, plotrepeat.py) two flow-cytometry plots drawn on one template: the axes, gates and labels
            match, but the scattered events do not coincide at any offset.

A repeat a rule recognises is still reported, at medium severity at most and with the reason, never removed: two
rounds of adversarial review planted real copies that the rules mistake for honest repeats (a lane group pasted
along a blot strip on a white page, a field used in three tiles of a row, a single-colour tile reused with a coloured
arrow), and there a real copy and an honest layout look the same.  Any error in a rule leaves the finding as it was.
Measured on the dev halves (399 false-alarm and 159 real-copy findings audited by eye; 952 synthetic planted copies
that the clone check finds): the rules recognise 127 of the false alarms and none of the real or synthetic copies.
The holes the reviews found were narrowed where that cost nothing on the bench; what remains is listed with each
rule.
Not here: different blot strips matched through identical typeset lane labels.  A rule for them (no shared noise,
shapes that differ, few keypoints off the print) removed 18 more false alarms but also a tenth of planted reused
loading-control strips in labelled stacks - the most common real reuse in these journals.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import plotrepeat
from .imgutil import decompose, dog, fit_scale, gray


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))


def _band(g: np.ndarray, s1: float = 0.7, s2: float = 2.0) -> np.ndarray:
    """The clone check's fine layer (DoG 0.7/2.0) by default; the duplicate check's is DoG 0.8/3.0."""
    f = g.astype(np.float32)
    return cv2.GaussianBlur(f, (0, 0), s1) - cv2.GaussianBlur(f, (0, 0), s2)


def _bgr(c: np.ndarray) -> np.ndarray:
    return c if c.ndim == 3 else cv2.cvtColor(c, cv2.COLOR_GRAY2BGR)


def _grey(c: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(_bgr(c), cv2.COLOR_BGR2GRAY).astype(np.float32)


def _sobel(g: np.ndarray) -> np.ndarray:
    return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))


def clone_reason(img: np.ndarray, c, text_mask: np.ndarray | None = None) -> str | None:
    """Why a same-orientation repeat inside one image may not be a copy ("printed", "periodic", "channel"), or
    None."""
    if img is None or c.mode != "shift":
        return None
    for name, test in (("periodic", _periodic), ("printed", _printed_clone), ("channel", _channel_clone)):
        try:
            if test(img, c, text_mask):
                return name
        except Exception:       # noqa: BLE001 - never hide a finding because a guard failed
            continue
    return None


def dup_reason(m) -> str | None:
    """Why a matched pair of panels may not be a copy ("printed", "plot": two plots drawn on one template, see
    plotrepeat.py), or None.  For a channel beside its merge see `channel_merge`."""
    for name, test in (("printed", _printed_dup), ("plot", plotrepeat.template_repeat)):
        try:
            if test(m):
                return name
        except Exception:       # noqa: BLE001
            continue
    return None


NOTE = {
    "printed": "The repeat may be printed matter (a label, table text, a scale-bar caption or a drawn line): where the "
               "two regions show camera noise, that noise does not repeat. Check by eye before treating it as a copy.",
    "periodic": "The image repeats at a regular step here (lanes, wells, ticks or tiles), and this repeat agrees about "
                "as well with its other neighbours along that step as with its twin: it may be the layout rather than "
                "a copy. Check by eye.",
    "channel": "One region looks like a single colour channel of the other, as when a channel is shown beside its "
               "merge. Check the legend before treating it as a copy.",
    "text": "The repeat rests on printed text: once the labels, numbers and scale-bar captions read in the image are "
            "left out, no repeated region remains. It may be the same label printed over two different pictures, "
            "or a copy of a picture too featureless to match without its labels. Check by eye.",
}
PAIR_NOTE = {
    "printed": "The two panels share near-identical printed marks, but where they show camera noise that noise does "
               "not repeat: they may be different pictures under the same labels. Check by eye.",
    "channel": "One panel looks like a single colour channel of the other, as when a channel is shown beside its "
               "merge. Check the legend before treating it as a copy.",
    "text": "The two panels match only through printed text: once the labels, numbers and scale-bar captions read in "
            "them are left out, they no longer match. They may be different pictures under the same labels, or one "
            "picture too featureless to match without its labels. Check by eye.",
    "plot": "The two panels look like plots drawn on one template (the same axes, gates and labels), but their "
            "individual plotted events do not coincide: they may be different samples shown on the same layout. "
            "Compare the scattered events by eye before treating it as a copy.",
}


# ================================================================================================ printed matter
# T1, camera-pixel agreement.  Re-align the two regions (sub-pixel for clones), keep only "camera pixels" - pixels
# whose fine layer reflects noise, not printed structure - and correlate the fine layer there.  A real copy carries
# its noise along; a printed repeat over two different backgrounds does not.  Two views of the camera pixels:
#   strict: away (HALO px) from every hard edge and every white or black overlay pixel;
#   calm:   where the image smoothed at the layer's outer scale is nearly flat, so no edge leaks into the fine layer
#           (keeps the dim background between the strokes of a white label, which the strict view erases).
# A view with N_CAM pixels judges; it says "independent" when the correlation is below R_CAM and no 24-px tile of
# camera pixels reaches R_TILE.  A repeat is recognised only when every judging view says independent (one agreeing view
# keeps it: a lasso or stamp copy, or a reused tile whose box runs along shared gutters into the neighbouring tiles,
# has a box mostly of uncopied background), and the structure veto does not hold: the fine layer over every textured
# pixel not near ink (white or a pure colour; black only on a light page), edges and blobs included, agreeing at
# R_STRUCT or more keeps it - a printed repeat agrees only on its ink, a camera copy also on its nuclei, bands and
# tissue, whatever down-scaling and JPEG did to the faint noise around them.
# T2, printed page (clones only, when no view has camera pixels): both regions are mostly white page with hard-edged
# marks that are several separate thin glyphs (not one blob such as a band) lying on one or two text lines (the marks'
# longest unbroken band of rows, or of columns, is at most LINE_MAX mark heights; a field of small cells fills the
# box), the ink is achromatic (typeset text is black or grey; stained cells and coloured dots are not), and the
# repeat lies on a row or a column.
# Duplicates: only near-identity maps (resampling and rotation destroy the noise) and only T1, on the duplicate
# check's coarser layer.
#
# HARD: Sobel >= 160 is a step of ~40 grey levels within a pixel (glyph and line edges).  HALO: the DoG 0.7/2.0
# response of a 200-level step is still ~5 grey levels 4 px away; the duplicate layer reaches further.  WHITE/BLACK:
# overlay ink and page.  CLIP: the calm view drops only clipped black, so a dim fluorescence background still counts.
# TEX: local RMS of the fine layer below which there is no camera noise.  CALM: slope of the smoothed image; at 1.5
# grey levels per px a 200-level step stops reaching the fine layer ~5 px away, camera noise has slopes ~0.3.
# Measured (dev halves): real camera copies decided by R_CAM correlate at 0.55 or more (synthetic: 0.55), recognised
# false alarms at 0.30 or less; the one real copy below R_CAM (a loosely boxed blot) is kept by a tile at 0.95,
# recognised false alarms' best tiles are 0.67 or less.  N_CAM: 150 pixels give ~30 independent samples (null spread
# ~0.18).  R_STRUCT: recognised false alarms 0.57 or less; planted real copies (down-scaled JPEG nuclear stains,
# lasso pastes) 0.61 or more - a thin margin.  Saturated blobs (BLOB_*) that both regions show at one place are
# picture, not ink: over-exposed nuclei of a down-scaled nuclear stain otherwise left too little to measure (planted
# copies then 0.82 or more, before 0.20-0.40).  T2: no real or synthetic copy reaching it passes; its thresholds sit at
# the edge of the false-alarm side (a change in rendering lets some false alarms back, never the other way).
# LINE_MAX: the text and label repeats it recognises reach 4.2 at most; planted fields of small grey or stained cells
# copied along a row on a clipped white page 5.9 or more (all 216 kept).  ANISO_MAX: the text and label repeats T2
# recognises on the bench sit at 4.3 or less; rows of blot bands on a white page (thin strips under a label column),
# whose edges all run along the lanes, sit higher.  Duplicates: 53 of 107 real
# duplicates are judged, the nearest 0.22 inside the keep side.
# Known limits (planted copies marked as print): a narrow clone-stamp stroke across a dark nuclear stain (1 of 150);
# a blot strip or lane group reused on a clipped white page (about 3% of those found).
HARD = 160
HALO_C, HALO_D = 4, 7
WHITE, BLACK, CLIP = 235, 20, 2
TEX1, TEX2 = 1.0, 0.5
CALM = 1.5
N_CAM = 150
R_CAM = 0.3
TILE, TILE_MIN = 24, 120
R_TILE = 0.7
R_STRUCT = 0.6
HALO_S = 4
PAGE_TONE, PAGE_MIN = 240, 0.3
HARD_MIN = 0.15
MARK_MIN, MARK_SHARE = 4, 0.9
CORE_MAX = 0.15
LINE_MAX = 5.0
CHROMA_MAX = 25
AXIS_TOL = 1.5
R0_MIN = 0.2            # the re-alignment must reproduce the repeat's agreement (real copies 0.33 or more)
SCALE_MAX = 1.12
ROT_MAX = 2.0           # degrees
ANISO_MAX = 4.5         # T2: hard-edge orientation energy, dominant / minor: a row of blot bands, not glyphs
BLOB_DT = 1.9           # structure veto: a saturated blob is at least ~4 px thick (distance-transform maximum) ...
BLOB_FILL = 0.5         # ... and fills half its box or is compact (DT / sqrt(area)) ...
BLOB_COMPACT = 0.25
BLOB_SIZE = 48          # ... and is at most this long (px): a nucleus or a clump, not a white page block


def _align_clone(img, src, dst):
    """Source crop, and the destination crop resampled onto it at the sub-pixel shift that best aligns their fine
    layers (integer search +-1 px, then a parabola).  (A, B, valid, r0) or None."""
    img = _bgr(img)
    g = _grey(img)
    H, W = g.shape
    F = _band(g)
    x, y, w, h = (int(round(v)) for v in src)
    best = None
    for ddx in (-1, 0, 1):
        for ddy in (-1, 0, 1):
            sx = int(round(dst[0] - src[0])) + ddx
            sy = int(round(dst[1] - src[1])) + ddy
            x0, y0 = max(x, 1, 1 - sx), max(y, 1, 1 - sy)
            x1, y1 = min(x + w, W - 1, W - 1 - sx), min(y + h, H - 1, H - 1 - sy)
            if x1 - x0 < 8 or y1 - y0 < 8:
                continue
            r = _ncc(F[y0:y1, x0:x1], F[y0 + sy:y1 + sy, x0 + sx:x1 + sx])
            if best is None or r > best[0]:
                best = (r, x0, y0, x1, y1, sx, sy)
    if best is None:
        return None
    r, x0, y0, x1, y1, sx, sy = best

    def at(dx, dy):
        return _ncc(F[y0:y1, x0:x1], F[y0 + sy + dy:y1 + sy + dy, x0 + sx + dx:x1 + sx + dx])
    left, right, up, down = at(-1, 0), at(1, 0), at(0, -1), at(0, 1)
    den = left - 2 * r + right
    fx = float(np.clip(0.5 * (left - right) / den, -0.5, 0.5)) if den < 0 else 0.0
    den = up - 2 * r + down
    fy = float(np.clip(0.5 * (up - down) / den, -0.5, 0.5)) if den < 0 else 0.0
    M = np.float32([[1, 0, x0 + sx + fx], [0, 1, y0 + sy + fy]])
    cB = cv2.warpAffine(img, M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                        borderMode=cv2.BORDER_REFLECT)
    cA = img[y0:y1, x0:x1]
    valid = np.zeros(cA.shape[:2], bool)
    e = 3 if min(cA.shape[:2]) > 12 else 0
    valid[e:cA.shape[0] - e, e:cA.shape[1] - e] = True
    return cA, cB, valid, r


def _align_dup(a, b, ma, mb, M, flip):
    """Both panels in the lower-resolution frame (as evidence.aligned), the overlap eroded and PDF text masked out.
    (A, B, valid, r0) cropped to the overlap, or None."""
    a, b = _bgr(a), _bgr(b)
    M = np.asarray(M, np.float64)
    a2 = np.ascontiguousarray(a[:, ::-1]) if flip else a
    ma2 = None if ma is None else (np.ascontiguousarray(ma[:, ::-1]) if flip else ma)
    scale = decompose(M)["scale"]
    if scale >= 1.0:
        ref, mov, Wm, tref, tmov = a2, b, cv2.invertAffineTransform(M), ma2, mb
    else:
        ref, mov, Wm, tref, tmov = b, a2, M, mb, ma2
    h, w = ref.shape[:2]
    s = min(scale, 1.0 / scale)
    src = cv2.GaussianBlur(mov, (0, 0), 0.5 / s) if s < 0.75 else mov
    warped = cv2.warpAffine(src, Wm, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    valid = cv2.warpAffine(np.full(mov.shape[:2], 255, np.uint8), Wm, (w, h), flags=cv2.INTER_NEAREST) > 0
    valid = cv2.erode(valid.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    if tmov is not None and tmov.shape == mov.shape[:2]:
        valid &= cv2.warpAffine(tmov.astype(np.uint8), Wm, (w, h), flags=cv2.INTER_NEAREST) == 0
    if tref is not None and tref.shape == ref.shape[:2]:
        valid &= ~tref.astype(bool)
    ys, xs = np.where(valid)
    if len(ys) < 400:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    cA, cB, v = ref[y0:y1, x0:x1], warped[y0:y1, x0:x1], valid[y0:y1, x0:x1]
    r0 = _ncc(_band(_grey(cA), 0.8, 3.0)[v], _band(_grey(cB), 0.8, 3.0)[v])
    return cA, cB, v, r0


def _views(c, coarse):
    c = _bgr(c)
    g = _grey(c)
    F = _band(g, 0.8, 3.0) if coarse else _band(g)
    halo, sig = (HALO_D, 3.0) if coarse else (HALO_C, 2.0)
    lo, hi = c.min(axis=2), c.max(axis=2)
    loc = np.sqrt(np.maximum(cv2.blur(F * F, (5, 5)), 0))
    k = np.ones((2 * halo + 1, 2 * halo + 1), np.uint8)
    printed = cv2.dilate(((lo >= WHITE) | (hi <= BLACK) | (_sobel(g) >= HARD)).astype(np.uint8), k) > 0
    strict = ~printed & (loc >= TEX1)
    smag = _sobel(cv2.GaussianBlur(g, (0, 0), sig)) / 8.0          # Sobel of a unit ramp is 8
    over = cv2.dilate(((lo >= WHITE) | (hi <= CLIP)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    calm = ~over & (smag <= CALM) & (loc >= TEX2)
    return g, F, (strict, calm)


def _judge(FA, FB, cam):
    """None when there are too few camera pixels to judge; True when their fine texture is independent."""
    if int(cam.sum()) < N_CAM:
        return None
    rg = _ncc(FA[cam], FB[cam])
    H, W = cam.shape
    best = -1.0
    for y in range(0, max(1, H - TILE // 2), TILE // 2):
        for x in range(0, max(1, W - TILE // 2), TILE // 2):
            m = cam[y:y + TILE, x:x + TILE]
            if m.sum() >= TILE_MIN:
                best = max(best, _ncc(FA[y:y + TILE, x:x + TILE][m], FB[y:y + TILE, x:x + TILE][m]))
    return rg < R_CAM and best < R_TILE


def _page(g):
    hist = np.bincount(np.clip(g, 0, 255).astype(int).ravel(), minlength=256).astype(float)
    tone = int(np.argmax(np.convolve(hist, np.ones(13), "same")))
    return tone, float((np.abs(g - tone) <= 6).mean())


def _marks(g, tone, valid):
    """Share of all non-page marks held by the largest one (a word is several glyphs; a band is one blob)."""
    nonpage = ((np.abs(g - tone) > 6) & valid).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(nonpage, 8)
    areas = sorted((int(st[k][4]) for k in range(1, n) if st[k][4] >= MARK_MIN), reverse=True)
    return areas[0] / sum(areas) if areas else 1.0


def _core(g, tone, valid):
    """Share of ink deeper than 2.5 px inside the ink: printed strokes are thin, bands and blots are not."""
    ink = ((g < tone - 40) & valid).astype(np.uint8)
    if ink.sum() < 20:
        return 0.0
    dist = cv2.distanceTransform(ink, cv2.DIST_L2, 3)
    return float((dist[ink > 0] > 2.5).mean())


def _lines(g, tone, valid):
    """How many mark heights (or widths) tall the marks' longest unbroken band of rows (or columns) is, in the more
    line-like direction: one or two lines of text are a few glyphs tall, a field of cells fills the whole box."""
    nonpage = ((np.abs(g - tone) > 6) & valid).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(nonpage, 8)
    keep = [k for k in range(1, n) if st[k][4] >= MARK_MIN]
    if not keep:
        return float("inf")
    m = np.isin(lab, keep)

    def longest(prof):
        best = cur = 0
        for v in prof:
            cur = cur + 1 if v else 0
            best = max(best, cur)
        return best
    rows = longest(m.any(axis=1)) / max(float(np.median(st[keep, 3])), 1.0)
    cols = longest(m.any(axis=0)) / max(float(np.median(st[keep, 2])), 1.0)
    return min(rows, cols)


def _aniso(g, valid):
    """Dominant over minor edge-orientation energy on the hard edges: glyph strokes run every way, a row of blot bands
    has long top and bottom edges."""
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    e = (np.hypot(gx, gy) >= HARD) & valid
    ex, ey = float((gx[e] ** 2).sum()), float((gy[e] ** 2).sum())
    return max(ex, ey) / max(min(ex, ey), 1e-6)


def _ink(c, tone):
    hi = c.max(axis=2)
    ink = ((c <= 20) | (c >= 235)).all(axis=2) & (hi > 20)
    if tone >= 128:
        ink |= hi <= 20
    return ink


def _sat_blobs(ink):
    """Filled blobs of saturated signal on a dark field (over-exposed nuclei, cells): thick and compact, unlike the
    thin strokes of a label or the long bar of a scale bar."""
    m = ink.astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    dist = cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
    out = np.zeros(ink.shape, bool)
    for k in range(1, n):
        x, y, w, h, a = st[k]
        sel = lab[y:y + h, x:x + w] == k
        fill = a / float(w * h)
        dt = float(dist[y:y + h, x:x + w][sel].max())
        if dt >= BLOB_DT and (fill >= BLOB_FILL or dt / np.sqrt(a) >= BLOB_COMPACT) and max(w, h) <= BLOB_SIZE \
                and not (fill >= 0.85 and max(w, h) >= 2.5 * min(w, h)):
            out[y:y + h, x:x + w] |= sel
    return out


def _struct(cA, cB, valid, tones) -> float | None:
    """Fine-layer agreement over textured pixels away from ink (edges and blobs included); None: too few pixels.
    Saturated blobs that both regions show at the same place (over-exposed nuclei on a dark field) are picture, not
    ink."""
    ms, Fs = [], []
    k = np.ones((2 * HALO_S + 1, 2 * HALO_S + 1), np.uint8)
    inks = [_ink(_bgr(cA), tones[0]), _ink(_bgr(cB), tones[1])]
    if max(tones) < 128 and inks[0].any() and inks[1].any():
        bA, bB = _sat_blobs(inks[0]), _sat_blobs(inks[1])
        k3 = np.ones((3, 3), np.uint8)
        inks[0] = inks[0] & ~(bA & (cv2.dilate(bB.astype(np.uint8), k3) > 0))
        inks[1] = inks[1] & ~(bB & (cv2.dilate(bA.astype(np.uint8), k3) > 0))
    for c, ink in ((cA, inks[0]), (cB, inks[1])):
        c = _bgr(c)
        f = _band(_grey(c))
        loc = np.sqrt(np.maximum(cv2.blur(f * f, (5, 5)), 0))
        ms.append(~(cv2.dilate(ink.astype(np.uint8), k) > 0) & (loc >= TEX1))
        Fs.append(f)
    m = valid & ms[0] & ms[1]
    return _ncc(Fs[0][m], Fs[1][m]) if int(m.sum()) >= N_CAM else None


def _chroma(c, valid, tone):
    c16 = _bgr(c).astype(np.int16)
    ink = (_grey(_bgr(c)) < tone - 40) & valid
    if ink.sum() < 10:
        return 0.0
    return float(np.median((c16.max(axis=2) - c16.min(axis=2))[ink]))


def _camera_verdicts(cA, cB, valid, coarse):
    gA, FA, (a1, a2) = _views(cA, coarse)
    gB, FB, (b1, b2) = _views(cB, coarse)
    return gA, gB, [v for v in (_judge(FA, FB, valid & a1 & b1), _judge(FA, FB, valid & a2 & b2)) if v is not None]


def _printed_clone(img, c, text_mask=None) -> bool:
    al = _align_clone(img, c.src, c.dst)
    if al is None or al[3] < R0_MIN:
        return False
    cA, cB, valid, _ = al
    gA, gB, judged = _camera_verdicts(cA, cB, valid, coarse=False)
    tones = (_page(gA[valid])[0], _page(gB[valid])[0])
    if judged:
        if not all(judged):
            return False
        r = _struct(cA, cB, valid, tones)
        return r is None or r < R_STRUCT
    # T2: no camera pixels to judge
    (ta, pa), (tb, pb) = _page(gA[valid]), _page(gB[valid])
    if min(ta, tb) < PAGE_TONE or min(pa, pb) < PAGE_MIN:
        return False
    if min(float((_sobel(gA)[valid] >= HARD).mean()), float((_sobel(gB)[valid] >= HARD).mean())) < HARD_MIN:
        return False
    if max(_marks(gA, ta, valid), _marks(gB, tb, valid)) > MARK_SHARE:
        return False
    if max(_core(gA, ta, valid), _core(gB, tb, valid)) > CORE_MAX:
        return False
    if max(_lines(gA, ta, valid), _lines(gB, tb, valid)) > LINE_MAX:
        return False
    if min(_aniso(gA, valid), _aniso(gB, valid)) >= ANISO_MAX:
        return False            # the marks' edges all run one way: blot bands (or rules), not glyphs
    if min(abs(c.shift[0]), abs(c.shift[1])) > AXIS_TOL:
        return False
    return max(_chroma(cA, valid, ta), _chroma(cB, valid, tb)) <= CHROMA_MAX


def _printed_dup(m) -> bool:
    geo = m.geo or decompose(np.asarray(m.M, np.float64))
    if not 1 / SCALE_MAX <= float(geo.get("scale", 1.0)) <= SCALE_MAX or abs(float(geo.get("rotation", 0.0))) > ROT_MAX:
        return False
    al = _align_dup(m.a.panel.image, m.b.panel.image, m.a.panel.text_mask, m.b.panel.text_mask, m.M, m.flip)
    if al is None or al[3] < R0_MIN:
        return False
    _, _, judged = _camera_verdicts(al[0], al[1], al[2], coarse=True)
    return bool(judged) and all(judged)


# ================================================================================================ periodic layout
# On the clone check's fine layer at its working scale, one box of the pair is a template; its correlation r(u) is
# traced along the line of the flagged shift (u = 0 the box, u = L its twin; best of +-PERP px across the line).  For
# each period p = L/k a "tooth" at j*p counts when a peak of r stands out there (prominence PROM_MIN, within +-TAU*p)
# and agrees about as well as the twin (RHO * r0).  The source, the twin and the teeth must make a contiguous run of
# N_REP equally spaced repeats (all k-1 teeth in between).  A template longer than one period is recounted with a
# one-period slice of the box (which must itself reproduce the twin).  Only what the repeats explain is recognised:
# where the box agrees with its twin (local agreement over 0.6, as the clone check's own region), a share REL_MAX or
# more agreeing with the twin clearly better (REL_D) than with every tooth keeps the repeat - a field reused in a row
# of tiles agrees with its neighbours only on the shared gutters, labels and scale bars, not on its cells.  A tooth
# that alone explains the twin (COPY_EPS) is a further copy of the box, as when one field is used in three tiles of a
# row; up to N_REP - 3 such copies are left out of the teeth.
# Measured (dev halves, 52 real clone findings): RHO loses the first real finding at 0.56 or less (margin 0.19),
# PROM_MIN at 0.025 (0.07), TAU nothing up to 0.30; N_REP = 3 would drop five real regions, all chains of three
# equal-step copies; R0_MIN nothing up to 0.5.  REL_MAX: planted copies kept at 0.32 or more (blot lanes; tiles 0.38,
# lane groups 0.50), the highest false alarm still recognised 0.27 - a thin margin.  COPY_EPS: of 511 planted fields
# used three times in a row of tiles, 117 are still marked as the layout (328 before).
# Known limits (planted copies marked as the layout): four or more equally spaced identical copies on one line;
# copies along the period of near-crystalline content (jitter under ~8%); a field used three times in a row of tiles
# (about a fifth); a lane group pasted along a blot strip whose bands sit on a clipped white page (about half: with
# no background texture, the other lanes agree with the copy about as well as its source does).
PERP = 2
PROM_MIN = 0.1
TAU = 0.12
P_MIN = 4.0
RHO = 0.75
N_REP = 4
R0P_MIN = 0.25
MIN_T = 6
TWIN_AGREE = 0.6
REL_D = 0.15
REL_MAX = 0.3
COPY_EPS = 0.1


def _working(img):
    g0 = gray(img)
    h0, w0 = g0.shape
    s = fit_scale(h0, w0, max_side=900, min_side=160)
    g = cv2.resize(g0, (int(w0 * s), int(h0 * s)), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC) \
        if s != 1 else g0
    h, w = g.shape
    return g, w / w0, h / h0


def _line_profile(R, box, shift):
    """r(u) along the shift line from the template-match surface R of the box (major-axis px)."""
    x, y = box[0], box[1]
    H, W = R.shape
    dx, dy = shift
    L = max(abs(dx), abs(dy))
    ux, uy = dx / L, dy / L
    horiz = abs(dx) >= abs(dy)
    span = (W if horiz else H) + 2
    us, rs = [], []
    for u in range(-span, span + 1):
        ix, iy = int(round(x + u * ux)), int(round(y + u * uy))
        if horiz:
            if not 0 <= ix < W:
                continue
            lo, hi = max(0, iy - PERP), min(H, iy + PERP + 1)
            if lo >= hi:
                continue
            v = R[lo:hi, ix].max()
        else:
            if not 0 <= iy < H:
                continue
            lo, hi = max(0, ix - PERP), min(W, ix + PERP + 1)
            if lo >= hi:
                continue
            v = R[iy, lo:hi].max()
        us.append(u)
        rs.append(float(v))
    if not us:
        return None
    return np.array(us), np.array(rs), L


def _template_profile(fine, box, shift):
    x, y, bw, bh = box
    T = fine[y:y + bh, x:x + bw]
    if float(T.std()) < 1e-3:
        return None
    R = cv2.matchTemplate(fine, T, cv2.TM_CCOEFF_NORMED)
    prof = _line_profile(R, box, shift)
    return None if prof is None else (T, R) + prof


def _peaks(us, r):
    """Local maxima of r (plateaus collapsed) with their topographic prominence."""
    n = len(r)
    out = []
    j = 0
    while j < n:
        k = j
        while k + 1 < n and r[k + 1] == r[j]:
            k += 1
        if (j == 0 or r[j - 1] < r[j]) and (k == n - 1 or r[k + 1] < r[j]):
            h = r[j]
            cols = []
            i, m = j - 1, None
            while i >= 0 and r[i] < h:
                m = r[i] if m is None else min(m, r[i])
                i -= 1
            if m is not None:
                cols.append(m)
            i, m = k + 1, None
            while i < n and r[i] < h:
                m = r[i] if m is None else min(m, r[i])
                i += 1
            if m is not None:
                cols.append(m)
            out.append((float(us[(j + k) // 2]), float(h), float(h - max(cols)) if cols else 0.0))
        j = k + 1
    return out


def _run(us, r, L, r0, k):
    """The run of equally spaced agreeing repeats for period L/k: [(j, u of the tooth)] for the teeth, or None when
    a tooth between the box and its twin is missing."""
    pk = [q for q in _peaks(us, r) if abs(q[0]) > 2 and q[2] >= PROM_MIN]
    lo, hi = float(us.min()), float(us.max())
    p = L / k

    def tooth(j):
        c = [q for q in pk if abs(q[0] - j * p) <= TAU * p]
        return max(c, key=lambda q: q[1]) if c else None
    out = []
    for j in range(1, k):
        t = tooth(j)
        if t is None or t[1] < RHO * r0:
            return None
        out.append((j, t[0]))
    for step, start in ((-1, -1), (1, k + 1)):
        j = start
        while lo - TAU * p <= j * p <= hi + TAU * p:
            t = tooth(j)
            if t is None or t[1] < RHO * r0:
                break
            out.append((j, t[0]))
            j += step
    return out


def _best_run(us, r, L, r0, only_k=None):
    """(run length, k) of the longest run over the periods p = L/k, or None."""
    best = None
    for k in ([only_k] if only_k else range(1, int(L / P_MIN) + 1)):
        js = _run(us, r, L, r0, k)
        if js is None:
            continue
        if best is None or k + 1 + len(js) - (k - 1) > best[0]:
            best = (k + 1 + len(js) - (k - 1), k)
    return best


def _periodic_one(img, src, shift) -> bool:
    g, sx, sy = _working(img)
    h, w = g.shape
    x, y, bw, bh = src
    x0, y0 = max(0, int(round(x * sx))), max(0, int(round(y * sy)))
    x1, y1 = min(w, int(round((x + bw) * sx))), min(h, int(round((y + bh) * sy)))
    shift = (shift[0] * sx, shift[1] * sy)
    if x1 - x0 < MIN_T or y1 - y0 < MIN_T or max(abs(shift[0]), abs(shift[1])) < 2 * P_MIN:
        return False
    fine = _band(g)
    prof = _template_profile(fine, (x0, y0, x1 - x0, y1 - y0), shift)
    if prof is None:
        return False
    T, R, us, r, L = prof
    near = np.abs(us - L) <= 2
    if not near.any():
        return False
    r0 = float(r[near].max())
    if r0 < R0P_MIN:
        return False
    best = _best_run(us, r, L, r0)
    if best is not None and best[0] < N_REP and best[1] >= 2:
        # a template longer than the period can only be moved a few periods inside the panel: count again with a
        # one-period slice (not for k = 1: a copy overlapping its own source looks periodic up to three repeats)
        k = best[1]
        p = L / k
        horiz = abs(shift[0]) >= abs(shift[1])
        n = (x1 - x0) if horiz else (y1 - y0)
        if n > p * (1 + TAU) and p >= MIN_T:
            m = int(round(p))
            prof2 = _template_profile(fine, (x0, y0, m, y1 - y0) if horiz else (x0, y0, x1 - x0, m), shift)
            if prof2 is not None:
                _, _, us2, r2, _ = prof2
                near2 = np.abs(us2 - L) <= 2
                r0s = float(r2[near2].max()) if near2.any() else -1.0
                if r0s >= max(R0P_MIN, RHO * r0):
                    b2 = _best_run(us2, r2, L, r0s, only_k=k)
                    if b2 is not None and b2[0] > best[0]:
                        best = b2
    if best is None or best[0] < N_REP:
        return False
    return not _twin_explained(fine, T, R, us, r, L, r0, best[1], (x0, y0), shift)


def _twin_explained(fine, T, R, us, r, L, r0, k, origin, shift) -> bool:
    """True when a sizeable part of the box agrees with its twin clearly better than with every repeat of the run:
    the repeats do not explain the copy."""
    from .clone import _local_ncc
    js = _run(us, r, L, r0, k) or []
    Hh, Ww = R.shape
    ux, uy = shift[0] / L, shift[1] / L
    x0, y0 = origin

    def best_at(u, tol):
        best = None
        for du in range(-int(np.ceil(tol)), int(np.ceil(tol)) + 1):
            cx, cy = x0 + (u + du) * ux, y0 + (u + du) * uy
            for dp in range(-PERP, PERP + 1):
                px = int(round(cx + (dp if abs(ux) < abs(uy) else 0)))
                py = int(round(cy + (dp if abs(ux) >= abs(uy) else 0)))
                if 0 <= px < Ww and 0 <= py < Hh and (best is None or R[py, px] > best[0]):
                    best = (R[py, px], px, py)
        return best

    def agree(pos):
        _, px, py = pos
        return cv2.GaussianBlur(_local_ncc(T, fine[py:py + T.shape[0], px:px + T.shape[1]]), (0, 0), 2)

    tw = best_at(L, 2)
    if tw is None:
        return False
    teeth = [t for t in (best_at(u, 2) for _, u in js) if t is not None]
    At = agree(tw)
    twin = At > TWIN_AGREE
    if not teeth or twin.sum() < 50:
        return False
    maps = [agree(t) for t in teeth]

    def unexplained(A):
        return round(float((twin & (At - A > REL_D)).sum() / twin.sum()), 3)
    # a tooth that alone explains the twin is a further copy of the box (a field used three times in a row of tiles),
    # not a layout repeat: with fewer than N_REP - 2 such copies, judge by the layout teeth alone
    own = [unexplained(A) for A in maps]
    copies = [i for i, u in enumerate(own) if u < COPY_EPS]
    rest = [A for i, A in enumerate(maps) if i not in copies]
    if copies and len(copies) < N_REP - 2 and rest:
        maps = rest
    return unexplained(np.max(maps, axis=0)) >= REL_MAX


def _periodic(img, c, text_mask=None) -> bool:
    """The pair is unordered: either box may serve as the template (one may sit at the panel edge)."""
    return _periodic_one(img, c.src, c.shift) or _periodic_one(img, c.dst, (-c.shift[0], -c.shift[1]))


# ================================================================================================ channel and merge
# On the two aligned regions (clone: the boxes, each side trimmed by TRIM; duplicate: evidence.aligned with the
# match's map), after a BLUR px blur and without printed white labels:
#   one-way prediction: fit each region's colour as a linear function of the other's (3x3 + offset).  A real copy,
#     even re-coloured or re-contrasted, is predicted about equally well both ways; a channel tile is predicted from
#     its merge (u_sub <= U_SUB_MAX unexplained) while the merge is not predicted from the tile
#     (u_sup >= RATIO_MIN * u_sub and >= U_SUP_MIN);
#   the unpredicted part is an added colour: off the tile's own colour axis by E_PERP_MIN grey levels, with a
#     principal colour direction that has no real negative part (NEG_MAX; fluorescence channels add light, while a
#     greyscale copy or a drawn annotation replaces pixels and leaves mixed signs).  Over the whole region it is
#     oriented by its bright tail (an added channel adds light) and must pass that way too;
#   the tile is one colour channel: second / first eigenvalue of its colour scatter at most RANK_MAX.
# The pair is a channel and its merge when that holds for the whole region, or block by block (BLOCK px) for VOTE_MIN
# of the content of the blocks where one side predicts the other (channel grids: a box spans several tiles), with
# the blocks' tiles still one colour together (UNION_MAX) and, for clones, at least two one-way blocks (one at the
# edge of a loose box is a strip of the neighbouring tile).  Never judged: a dark grey tile (on dark grey a drawn
# coloured arrow and an added colour are the same thing), and for duplicates a mirrored, rotated or stretched match
# (a channel and its merge share one orientation).
# Measured (dev halves): RATIO_MIN is the one constant real copies lean on (nearest real 1.54, the first lost at
# 1.0); E_PERP nearest real block 4.4; NEG look-alikes 0.26 or more; the block vote is 0.000 on every real and
# synthetic copy; RANK: no family member lost down to 0.03, attack tiles 0.10 or more.  Greyscale, JPEG-60 and
# per-channel-gain copies of 187 colourful panels: none taken for a channel and its merge.  PRIM_GREY: on a grey tile
# the merges of the bench add one pseudo-colour (0.57 or more of the colour on one channel); a drawn yellow, cyan or
# magenta mark is two (0.50 or less).  WHITISH: a thin white label on a one-colour tile, down-scaled and saved with
# JPEG's colour subsampling, takes the tile's hue and is no longer pure white; when such pixels are rare in the region
# they are masked as print too.
# Known limits (planted copies marked as a channel and its merge): a region cloned in one channel before the channels
# were merged, and a one-channel tile reused with a mark of another colour, are the same thing as a channel beside its
# merge (from a tenth to a half of such planted copies, by colour); a multi-colour copy whose coloured annotation
# lands on cells of a single stain (about 4%).
BLUR = 2.0
CH_WHITE = 200
MIN_PIX = 400
U_SUB_MAX = 0.15
RATIO_MIN = 3.0
U_SUP_MIN = 0.05
E_PERP_MIN = 6.0
NEG_MAX = 0.15
BLOCK = 48
SIG = 6.0
TRIM = 0.15
VOTE_MIN = 0.15
RANK_MAX = 0.05
UNION_MAX = 0.25
GREY_SUB = 0.98
DARK = 60
PRIM_GREY = 0.55        # on a grey tile the added colour is one pseudo-colour (family 0.57+; two-channel marks 0.50-)
WHITISH, WHITISH_RATIO, WHITISH_SHARE = 150, 0.45, 0.05
_GREY_AXIS = np.ones(3) / np.sqrt(3)


def _measure(xv, yv):
    """Both-way linear colour prediction of two aligned pixel sets (N x 3, blurred)."""
    if len(xv) < 50:
        return None

    def fit(src, dst):
        A = np.c_[src, np.ones(len(src))]
        coef, *_ = np.linalg.lstsq(A, dst, rcond=None)
        R = dst - A @ coef
        return R, float((R ** 2).sum() / max(((dst - dst.mean(axis=0)) ** 2).sum(), 1e-6))

    Ry, uy = fit(xv, yv)
    Rx, ux = fit(yv, xv)
    sub, usub, usup, Rsup = (xv, ux, uy, Ry) if ux <= uy else (yv, uy, ux, Rx)
    s = sub - sub.mean(axis=0)
    sig = float(np.sqrt((s ** 2).sum(axis=1).mean()))
    S = s.T @ s
    lam, V = np.linalg.eigh(S)
    axis = V[:, -1]
    r = dict(u_sub=usub, u_sup=usup, e_perp=0.0, neg=0.0, sig=sig, n=len(xv), S=S,
             rank=float(lam[-2] / max(lam[-1], 1e-9)), grey_sub=float(abs(axis @ _GREY_AXIS)),
             level=float(np.median(sub.mean(axis=1))))
    if sig >= 1.0:
        off = Rsup - np.outer(Rsup @ axis, axis)
        r["e_perp"] = float(np.sqrt((off ** 2).sum(axis=1).mean()))
        _, Vr = np.linalg.eigh(Rsup.T @ Rsup)
        u = Vr[:, -1]
        u = u * np.sign(u[np.argmax(np.abs(u))])
        r["neg"] = float(-u[u < 0].sum() / max(np.abs(u).sum(), 1e-9))
    # the residual's colour oriented by its bright tail (an added channel adds light), for the whole-region test
    _, Vr = np.linalg.eigh(Rsup.T @ Rsup)
    uu = Vr[:, -1]
    uu = uu * (1.0 if ((Rsup @ uu) ** 3).sum() >= 0 else -1.0)
    r["neg_tail"] = float(-uu[uu < 0].sum() / max(np.abs(uu).sum(), 1e-9))
    r["prim"] = float(np.abs(uu).max() / max(np.abs(uu).sum(), 1e-9))
    return r


def _one_way(r) -> bool:
    return (r is not None and r["u_sub"] <= U_SUB_MAX and r["u_sup"] >= max(RATIO_MIN * r["u_sub"], U_SUP_MIN)
            and r["e_perp"] >= E_PERP_MIN and r["neg"] <= NEG_MAX and r["rank"] <= RANK_MAX
            # a grey tile's overlay is one pseudo-colour; yellow, cyan or magenta over grey is a drawn mark
            and not (r["grey_sub"] >= GREY_SUB and r["prim"] < PRIM_GREY))


def _overlay_white(Z) -> np.ndarray:
    """Printed white: pure white, or - when rare in the region - bright and nearly grey (a thin white stroke after
    down-scaling and 4:2:0 JPEG takes the tile's colour); on a grey picture bright grey is the picture itself."""
    Z = Z.astype(np.float32)
    lo, hi = Z.min(axis=2), Z.max(axis=2)
    pure = lo > CH_WHITE
    soft = (hi >= WHITISH) & (lo >= WHITISH_RATIO * hi)
    return pure | soft if float((soft & ~pure).mean()) <= WHITISH_SHARE else pure


def _regions_measure(X, Y, Xb, Yb, valid):
    if X.ndim != 3 or X.shape != Y.shape or X.shape[2] != 3 or Xb.shape != X.shape or Yb.shape != X.shape:
        return None
    white = (_overlay_white(X) | _overlay_white(Y)).astype(np.uint8)
    k = 2 * int(np.ceil(2 * BLUR)) + 1
    keep = valid & ~(cv2.dilate(white, np.ones((k, k), np.uint8)) > 0)
    if int(keep.sum()) < MIN_PIX:
        return None
    whole = _measure(Xb[keep].astype(np.float64), Yb[keep].astype(np.float64))
    blocks = []
    H, W = keep.shape
    ys = np.linspace(0, H, max(1, round(H / BLOCK)) + 1).astype(int)
    xs = np.linspace(0, W, max(1, round(W / BLOCK)) + 1).astype(int)
    for a in range(len(ys) - 1):
        for b in range(len(xs) - 1):
            sl = (slice(ys[a], ys[a + 1]), slice(xs[b], xs[b + 1]))
            kk = keep[sl]
            if kk.sum() < max(200, 0.6 * kk.size):
                continue
            r = _measure(Xb[sl][kk].astype(np.float64), Yb[sl][kk].astype(np.float64))
            if r is not None:
                blocks.append(r)
    return whole, blocks


def _channel_decide(meas, min_one_way: int) -> bool:
    if meas is None:
        return False
    whole, blocks = meas
    if whole is not None and whole["grey_sub"] >= GREY_SUB and whole["level"] < DARK:
        return False            # a dark grey picture: an added colour and a drawn coloured mark look the same
    if whole is not None and whole["neg_tail"] > NEG_MAX:
        return False            # the extra colour replaces pixels: blocks cannot overrule that
    if _one_way(whole):
        return True
    matched = [r for r in blocks if r["sig"] >= SIG and r["u_sub"] <= U_SUB_MAX]
    one_way = [r for r in matched if _one_way(r)]
    if one_way:
        lam = np.linalg.eigvalsh(sum(r["S"] for r in one_way))
        if lam[-2] / max(lam[-1], 1e-9) > UNION_MAX:
            return False        # the one-way blocks' tiles together are not one colour
    if len(one_way) < min_one_way or len(matched) < 2:
        return False
    w = lambda r: r["sig"] ** 2 * r["n"]                            # noqa: E731 - weight by image content
    return sum(w(r) for r in one_way) / sum(w(r) for r in matched) >= VOTE_MIN


def _channel_clone(img, c, text_mask=None) -> bool:
    if img.ndim != 3 or img.shape[2] != 3:
        return False
    H, W = img.shape[:2]
    sx, sy, sw, sh = (int(round(v)) for v in c.src)
    dx, dy, dw, dh = (int(round(v)) for v in c.dst)
    w, h = min(sw, dw), min(sh, dh)
    x0, y0 = max(0, -sx, -dx), max(0, -sy, -dy)
    x1, y1 = min(w, W - sx, W - dx), min(h, H - sy, H - dy)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return False
    ty, tx = int(round(TRIM * (y1 - y0))), int(round(TRIM * (x1 - x0)))
    y0, y1, x0, x1 = y0 + ty, y1 - ty, x0 + tx, x1 - tx
    if x1 - x0 < 8 or y1 - y0 < 8:
        return False
    s_ = (slice(sy + y0, sy + y1), slice(sx + x0, sx + x1))
    d_ = (slice(dy + y0, dy + y1), slice(dx + x0, dx + x1))
    blurred = cv2.GaussianBlur(img.astype(np.float32), (0, 0), BLUR)
    valid = np.ones((y1 - y0, x1 - x0), bool)
    if text_mask is not None and text_mask.shape == img.shape[:2]:
        valid &= ~text_mask[s_] & ~text_mask[d_]
    return _channel_decide(_regions_measure(img[s_], img[d_], blurred[s_], blurred[d_], valid), min_one_way=2)


def channel_merge(m) -> bool:
    """Two matched panels that are a fluorescence channel (or greyscale view) and the merge that contains it."""
    from . import evidence
    try:
        a, b = m.a.panel.image, m.b.panel.image
        if a is None or b is None or a.ndim != 3 or b.ndim != 3:
            return False
        geo = decompose(np.asarray(m.M, np.float64))
        rot = (geo["rotation"] + 180) % 360 - 180
        if m.flip or abs(rot) > 3 or geo["aniso"] > 1.08:
            return False
        ref, warped, valid = evidence.aligned(a, b, np.asarray(m.M, np.float64), bool(m.flip))
        e = 2 * int(np.ceil(3 * BLUR)) + 1      # the black outside the warped panel must not blur into the overlap
        valid = cv2.erode(valid.astype(np.uint8), np.ones((e, e), np.uint8), borderValue=0) > 0
        rb = cv2.GaussianBlur(ref.astype(np.float32), (0, 0), BLUR)
        wb = cv2.GaussianBlur(warped.astype(np.float32), (0, 0), BLUR)
        return _channel_decide(_regions_measure(ref, warped, rb, wb, valid), min_one_way=1)
    except Exception:           # noqa: BLE001
        return False

