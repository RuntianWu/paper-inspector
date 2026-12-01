"""Two plots drawn on one template ("plot"): flow-cytometry dot and density plots of different samples.

The duplicate check matches such a pair because the template - frame, axes, tick labels, gate lines, quadrant labels -
carries the keypoints and the fine texture.  Whether the plotted EVENTS are the same is a separate question, asked of
the isolated event dots in the sparse parts of the clouds.  A re-used plot (recoloured, re-gated, retyped, with a cloud
added or events removed, resampled or JPEG'd) keeps most surviving events where they were, so its dots coincide far
more often at one offset than at the offsets around it; two acquisitions drawn on one template coincide only at the
rate their densities set, at every offset alike.

Steps:
  1. judge only upright pairs (no mirror, rotation <= ROT_MAX; any size, see step 3) where BOTH panels look like one
     plot: long thin straight lines, N_LINES across and down, spanning a box that covers BOX_MIN of the panel, with a
     frame side that runs across SPAN of the box both ways (a grid of plots has only lines one cell long, and a copy
     there may sit in another cell than the one the template map points to), a gate or second axis inside the box in
     both directions, and the box mostly bare page; on a dark page, one dark plot area only;
  2. event dots: 3x3 local maxima of the colour distance from the page colour, sparse (5x5 test), off the frame and
     gate lines and away from printed marks larger than a dot (the glyphs of quadrant labels and percentages repeat at
     the template position in both panels and would otherwise coincide like events); one dot per event: the maxima on
     one event's top (FOOT) merge at its centroid, so do maxima that touch, and a solid square-ish top up to BLOCK_EXT
     is one event, not a mark.  A flat-topped event - a square marker, or a 1-px dot that a PDF renderer enlarged 2-3x
     by nearest neighbour (an embedded 50-75 dpi image shown at 150 dpi) - otherwise gives several maxima picked by the
     JPEG noise, and CROWD then drops exactly the real events of a copy.  Likewise a compact mark up to EVENT_EXT wide
     that holds one top and is as sparse as a dot is a marker drawn larger than a dot (an anti-aliased disc, a plus
     sign, a ring, a square blurred by resampling) and one event at its top's centroid, still padded like a mark:
     otherwise such markers are all marks, and a copy shown at another size is judged on the JPEG ringing between them.
     A lone maximum (an event of one maximum) has two placements, its brightest pixel and the centroid of its 3x3
     neighbourhood above DOT_HALF of its peak: when a panel is shown at another size or JPEG'd again an event's
     brightest pixel can jump by a pixel while its centroid moves a few tenths, and when its events were rescaled
     against the frame the centroids can drift the more;
  3. the other panel's dots are mapped into the lower-resolution panel by the keypoint map (the sharper panel is first
     brought down to that resolution when the sizes differ more than RESAMPLE); reference dots where the other panel
     is crowded are dropped (CROWD); both panels need N_MIN dots in the overlap in both placements, not counting events
     from compact marks wider than EVENT_DOT (a marker re-drawn at another size moves its centroid by a pixel or more,
     and print that a relabelled copy changes makes such marks), otherwise no verdict;
  4. for each placement, coincidences are counted at every offset within +-SEARCH px of the map; the chance level at
     an offset is the mean count on a ring RING px around it; z = (count - chance) / sqrt(chance + 1), taken at the
     near offset with the most coincidences (within NEAR px of the map: where a copy of a whole plot lies) and at the
     offset with the most coincidences anywhere (events moved against the template);
  5. a template repeat: z_near < Z_NEAR and z_far < Z_FAR in both placements (z_near and z_far are each the larger of
     the two placements': a pair is lowered only when both say template).

Measured on the dev halves (245 duplicate findings audited by eye; 143 same-paper pairs of flow panels the duplicate
check matches; 1,727 planted copies of the 82 dev flow panels that it finds):
  - judged: 10 of 11 flow false alarms, 6 of 8 real flow copies (the other two are micrographs), no other finding;
    marked: the 10 flow false alarms, all 143 same-paper pairs, none of the real or planted copies (653 judged);
  - z_near: flow false alarms <= 3.36, same-paper pairs p95 3.00, max 3.93 (53 dots, on their brightest pixels); real
    copies >= 7.60 (an edited copy: gates moved, events removed, stretched 1.2x), planted copies >= 6.04;
  - z_far: flow false alarms <= 3.77, same-paper pairs <= 4.77; planted copies with events shifted 4-20 px against the
    template >= 13.58.  N_MIN: flow false alarms have 51 dots or more.  SPAN: single plots 0.95 or more, grids of
    plots 0.76 or less.  Swapping the two panels changes no verdict (2,044 pairs).
An adversarial round planted 2,901 copies of 60 synthetic flow plots made the ways real plots are re-used (1,415 judged)
and 276 pairs of one template with other events (126 judged): it marks 125 template pairs and 41 of the copies - events
rescaled 3-7% or moved 10-20% of the axis against an unchanged frame and ticks (33), and copies thinned to 10-50% of
their events, some also down-scaled and JPEG'd (8).  Such repeats are marked down, not removed (see lookalike.py).
Flat-topped events, swept as exact copies and as template pairs (square markers 1-5 px, anti-aliased discs, rings, plus
and cross signs, nearest-neighbour enlargements 1.5-3x of one or both panels before or after JPEG, q60-95): no judged
copy marked (1,422; with DOT_EXT, BLOCK_EXT and EVENT_EXT 0, 5 of 1,145), 775 of 845 judged template pairs marked (the
fewest where both panels are JPEG'd originals enlarged 2.08x or 2.5x, 16 of 48: both panels' dots then sit on the
originals' pixel lattice, which favours some offsets over the ring).  Markers drawn larger than a dot (13 shapes:
anti-aliased discs r 1-4 and squares, plus and cross signs, diamonds, rings, open squares, rectangles; black, coloured,
pseudocolour) in 8 synthetic flow templates, the copy shown at another size 5-25% apart (resampled or re-rendered), cut
out of a larger figure, JPEG'd on another 8x8 grid phase or several times, shifted half a pixel, greyed, re-gated,
thinned or sharpened: no judged copy marked (5,589, z_near >= 6.68; with EVENT_EXT 0, 93 of 5,467, and with DOT_EXT and
BLOCK_EXT 0 too, 232 of 5,245); 715 of 1,027 judged template pairs marked.  Markers at their limits (8-24 px squares,
discs, rings, plus signs and open squares, dense clouds, density and contour plots, histograms, mixed markers, low
quality, print changes; 5,571 copies and 1,131 template pairs matched): 6 of 4,083 judged copies marked (a ring, two
open squares, a diamond, a disc and a plus sign 10-21 px across, re-drawn or resampled to 80-90%; the previous version
marks them among its 501), 542 of 975 judged template pairs.
Real panels - the 82 dev flow panels, the 5 published copies and the 8 dev real copies, each shown 107 ways a re-used
plot reaches a page (another size, nearest-neighbour enlargement, JPEG on another grid phase or chained, cut out of a
larger figure, half-pixel shift, grey, unsharp mask, combinations), and the same-paper pairs and dev false alarms shown
the same ways: no copy of a dev panel marked (3,365 judged, z_near >= 4.67); of the edited copies 25 of 493 published
and 8 of 854 dev (the previous version 61 and 19, these among them), most resized to 75-85% or enlarged by nearest
neighbour after JPEG; 18,462 of 18,755 judged template pairs and 1,007 of 1,026 false alarms marked.
A second adversarial round (28,000 pairs: synthetic plots of 150-400 events with the in-box print changed, dark plots,
weak events beside the gates, the dev panels and published copies relabelled or with 40-60% of their events erased,
near-threshold thinned copies): 6 of 15,946 judged copies and 44 of 608 relabelled or thinned published copies marked
(the previous version 27 and 90), 1,308 of 2,971 template pairs; copies keeping 20-30% of their events, drawn with 2-4
px markers and shown at 80-90% at q60 with the print changed (7,200): 58 of 6,538 judged marked (the previous version
656), 361 of 624 template pairs; plots of 150,000-400,000 events: all 86 copies kept (z >= 41.9), 34 of 35 template
pairs marked.  Three copies of these rounds are marked here that the previous version keeps (a quarter of the events,
discs r 2.5-3, shown at 80% at q60, the print changed: z_near 2.6-3.9, z_far up to 5.97, where it had z_near 4.16 or
z_far 6.05-6.54 at a far offset).  The two placements: on the brightest pixels alone the rule marks 79 more real copies
(real panels 47, thinned 26, attack 3, markers 3), on the centroids alone 29 (thinned 20; published and dev panels shown
at 80-90% or JPEG'd again, 4, z 4.05-4.44 on their brightest pixels; the axis rescaled, 3, z 4.23-6.42; markers 2).
CROWD drops 1% of the coinciding events of a copy enlarged 2x or drawn with 3x3 squares (26% of a 1-px plot's, in either
placement).  The dot constants are a tuned point: with MARK_INK 30 or MARK_PAD 3 three flow false alarms and 11-13
same-paper pairs lose their verdict; with DOT_FLOOR 25 or TOL 1.5 the attack bench marks 49 or 56 copies, and one or two
planted copies are marked (z 3.69-3.78).  LINE_LEN, LINE_EXCESS, BOX_MIN and PAGE_MIN only narrow what counts as a plot:
switching any one off marks no copy on the dev bench (LINE_LEN 0 leaves 10 same-paper pairs high, LINE_EXCESS off marks
one more); INNER keeps three non-flow findings there out of the rule, and two planted copies from being marked.  The
tests leave DOT_INK (the page test), EDGE, and MARK_AREA or MARK_EXT one at a time (each catches the glyphs the other
misses) undecided; every other constant decides a test case of its own.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .imgutil import decompose

# ---- geometry: a template repeat is drawn upright (at any size: see RESAMPLE)
ROT_MAX = 2.0           # degrees
RESAMPLE = 1.25         # panels whose sizes differ more are compared at the lower resolution
# ---- furniture: frame and gate lines
LINE_INK = 60           # a line pixel differs from the page colour by at least this (any channel)
LINE_LEN = 0.4          # ... and its longest unbroken run (gaps <= 2 px) spans this share of the panel
LINE_EXCESS = 0.25      # ... and it is a line, not a dense band: its row has this much more ink than rows LINE_GAP away
LINE_GAP = 3
N_LINES = 2             # lines needed across and down (two frame sides, or an axis and a gate)
BOX_MIN = 0.4           # the box the lines span covers this share of the panel's width and height
SPAN = 0.85             # one plot: some line runs across this share of the box in each direction
INNER = 0.1             # a gate: a line at least this share of the box away from both of its edges, in both directions
PAGE_MIN = 0.5          # the box is mostly bare page (pixels within DOT_INK of the page colour)
DARK = 128              # a dark page (black plot areas with white margins): page colour below this in every channel
CELL = 0.02             # ... holds several plots when 2 or more separate dark areas each cover this share of the panel
CLOSE = 5               #     (dark areas: page pixels closed over gate lines and dots with a CLOSE x CLOSE square)
# ---- events
DOT_INK = 30            # page: pixels within this colour distance of the page colour
DOT_FLOOR = 15          # an event dot: a 3x3 local maximum of the colour distance from the page of at least this ...
DOT_HALF = 0.5          # ... in a sparse part of a cloud: at most DOT_SPARSE of its 5x5 neighbourhood reaches
DOT_SPARSE = 0.4        #     DOT_HALF of its own contrast
FURN_PAD = 2            # dots this close to a frame or gate line are not counted
EDGE = 2                # nor this close to the box
MARK_INK = 40           # printed marks: 8-connected ink at least this far from the page colour, off the lines ...
MARK_AREA = 12          # ... larger than a dot: more than this many pixels
MARK_EXT = 4            #     or wider or taller than this;
MARK_PAD = 2            # dots this close to a mark are not counted, nor this close to a compact mark taken for an
                        #   event (without: 17 thinned copies and 2 of 8-17 px rings and open squares marked, z
                        #   4.26-4.31 -> 3.69-3.92)
FOOT = 2                # an event's top: its pixels within DOT_HALF of the strongest ink this near (not its JPEG halo);
                        #   1 changes no dev or attack verdict; 3 marks 5 edited real copies and 1 marker copy (z
                        #   4.1-4.7 -> 3.4-3.9) and leaves one attack template pair high (z 3.98 -> 4.34)
DOT_EXT = 3             # the maxima on a top no wider than this merge at its centroid (a lone one stays put): 0 marks 8
                        #   edited real copies (z 4.0-4.7 -> 3.7-4.0) and 7 thinned ones and takes the weakest dev real
                        #   copy from 7.60 to 6.96, 4 to 7.14 (planted ones to 5.95-5.97)
BLOCK_EXT = 7           # a solid square-ish top up to this wide, as sparse as a dot, is one event, not a mark: 0 takes
                        #   grey 4-5 px squares for marks (two samples drawn with them stay high, and 4 more flat-topped
                        #   template pairs); 5 or 9 change only how many such plots are judged
BLOCK_CORE = 0.6        # solid: this share of the top survives an opening with a 3x3 square (glyph strokes do not);
                        #   0.4-0.8 mark no copy and change no dev verdict; 0 marks 5 edited real copies and 4 thinned
                        #   ones and leaves 2 dev flow false alarms and 4 same-paper pairs high
EVENT_DOT = 7           # events from compact marks wider than this do not count towards N_MIN: without, 2 marker copies
                        #   of 17-20 px markers re-drawn at 85% (z 3.48) and 9 thinned copies are judged and marked
EVENT_EXT = 31          # a compact mark (|w-h| <= 2) up to this wide holding one top, as sparse as a dot, is one event:
                        #   7 marks 454 copies drawn with 8-11 px markers and 478 thinned copies, 5 marks 2 marker
                        #   copies, 0 marks 93; 9 changes no copy; no dev or attack verdict changes
N_MIN = 50              # dots needed in each panel's share of the overlap
# ---- coincidence
SEARCH = 24             # offsets searched around the keypoint map, in the lower-resolution panel's pixels
TOL = 1.0               # a dot coincides with one of the other panel's within this distance
CROWD, CROWD_R = 3, 4.0  # a reference dot with more of the other panel's dots than CROWD within CROWD_R is not counted
RING = (3.0, 5.0)       # chance level at an offset: mean coincidences at offsets this far from it
NEAR = 2                # offsets within this of the keypoint map (Chebyshev, px) are "near"
MAX_REF = 20000         # reference dots counted at most, an evenly spread sample: the counts and the chance level
                        #   scale alike, so z falls by about sqrt(MAX_REF / n_ref) when it acts.  No pair on the benches
                        #   reaches it (n_ref <= 5,562) but the plots of 150,000-400,000 events made for it (n_ref <=
                        #   120,762: copies keep z >= 41.9, one template pair more is marked); a 3000x2000 panel of
                        #   150,000 markers takes 2.6 s and 1.5 GB with it, 11.5 s and 4.8 GB without
Z_NEAR = 4.0            # a template repeat: near the map the best offset beats chance by fewer Poisson SDs than this
Z_FAR = 6.0             # ... and anywhere in the search by fewer than this


def _bgr(c: np.ndarray) -> np.ndarray:
    return c if c.ndim == 3 else cv2.cvtColor(c, cv2.COLOR_GRAY2BGR)


def _page_colour(img: np.ndarray) -> np.ndarray:
    q = (img // 16).reshape(-1, 3).astype(np.int32)
    key = q[:, 0] * 256 + q[:, 1] * 16 + q[:, 2]
    k = np.bincount(key).argmax()
    return np.median(img.reshape(-1, 3)[key == k], axis=0).astype(np.float32)


def _lines(ink: np.ndarray, axis: int) -> list[tuple[int, int, int, int]]:
    """Long straight lines along rows (axis 0) or columns (axis 1): [(first row, last row, run start, run end)]."""
    m = ink >= LINE_INK
    if axis == 1:
        m = m.T
    n, L = m.shape
    frac = m.mean(axis=1)
    rows = []
    for y in range(n):
        nb = max(frac[y - LINE_GAP] if y - LINE_GAP >= 0 else 0.0, frac[y + LINE_GAP] if y + LINE_GAP < n else 0.0)
        if frac[y] - nb < LINE_EXCESS:
            continue
        d = np.diff(np.concatenate([[0], m[y].astype(np.int8), [0]]))
        best, cs, ce = (0, 0, 0), None, None
        for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            if cs is not None and s - ce <= 2:
                ce = e
            else:
                cs, ce = s, e
            if ce - cs > best[0]:
                best = (ce - cs, cs, ce)
        if best[0] >= LINE_LEN * L:
            rows.append((y, best[1], best[2]))
    groups: list[tuple[int, int, int, int]] = []
    for y, s, e in rows:
        if groups and y - groups[-1][1] <= 1:
            g = groups[-1]
            groups[-1] = (g[0], y, min(g[2], s), max(g[3], e))
        else:
            groups.append((y, y, s, e))
    return groups


def _inside(p: np.ndarray, box, m: float = EDGE) -> np.ndarray:
    if len(p) == 0:
        return np.zeros(0, bool)
    x0, y0, x1, y1 = box
    return (p[:, 0] > x0 + m) & (p[:, 0] < x1 - m) & (p[:, 1] > y0 + m) & (p[:, 1] < y1 - m)


def plot_view(img: np.ndarray, tmask: np.ndarray | None = None) -> dict | None:
    """Plot box and isolated event dots of one panel: dict(box, pts, wide, pts_pixel, wide_pixel) - the event dots with
    lone maxima at their 3x3 centroid (pts) and on their brightest pixel (pts_pixel), each clipped to the box, and
    whether each dot is a compact mark wider than EVENT_DOT - or None when it does not look like one plot."""
    img = _bgr(img)
    H, W = img.shape[:2]
    page = _page_colour(img)
    ink = np.abs(img.astype(np.float32) - page).max(axis=2)
    hl, vl = _lines(ink, 0), _lines(ink, 1)
    if len(hl) < N_LINES or len(vl) < N_LINES:
        return None
    ys = [(g[0] + g[1]) / 2 for g in hl]
    xs = [(g[0] + g[1]) / 2 for g in vl]
    box = (min(xs + [g[2] for g in hl]), min(ys + [g[2] for g in vl]),
           max(xs + [g[3] - 1 for g in hl]), max(ys + [g[3] - 1 for g in vl]))
    bw, bh = box[2] - box[0], box[3] - box[1]
    if bw < BOX_MIN * W or bh < BOX_MIN * H:
        return None
    if max(g[3] - g[2] for g in hl) < SPAN * bw or max(g[3] - g[2] for g in vl) < SPAN * bh:
        return None             # several plots in one panel
    if page.max() < DARK:
        dark = cv2.morphologyEx((ink < DOT_INK).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((CLOSE, CLOSE), np.uint8))
        _, _, st_c, _ = cv2.connectedComponentsWithStats(dark, connectivity=4)
        if int((st_c[1:, 4] >= CELL * H * W).sum()) >= 2:
            return None         # a grid of dark plots: the white margins between them bridge the gate lines
    if not any(min(x - box[0], box[2] - x) >= INNER * bw for x in xs) or \
            not any(min(y - box[1], box[3] - y) >= INNER * bh for y in ys):
        return None
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    if float((ink[y0:y1 + 1, x0:x1 + 1] < DOT_INK).mean()) < PAGE_MIN:
        return None
    furn = np.zeros((H, W), np.uint8)
    for g in hl:
        furn[g[0]:g[1] + 1, :] = 1
    for g in vl:
        furn[:, g[0]:g[1] + 1] = 1
    furn = cv2.dilate(furn, np.ones((2 * FURN_PAD + 1, 2 * FURN_PAD + 1), np.uint8)) > 0
    if tmask is not None and tmask.shape == (H, W):
        furn |= cv2.dilate(tmask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    # one dot per event: an event's top is its pixels within DOT_HALF of the strongest ink FOOT px around.  The maxima
    # on a top no wider than DOT_EXT (a flat-topped marker, a dot enlarged by resampling) merge at its centroid, and so
    # do maxima that touch (a flat plateau); a solid square-ish top up to BLOCK_EXT, as sparse as a dot, is one event
    # and not a printed mark.
    top = cv2.dilate(ink, np.ones((2 * FOOT + 1, 2 * FOOT + 1), np.uint8))
    foot = (ink >= DOT_HALF * top) & (ink >= DOT_FLOOR) & ~furn
    nf, fl, fs, _ = cv2.connectedComponentsWithStats(foot.astype(np.uint8), connectivity=8)
    ext = fs[:, 2:4].max(axis=1)
    core = cv2.morphologyEx(foot.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    small = ext <= DOT_EXT
    block = ~small & (ext <= BLOCK_EXT) & (np.abs(fs[:, 2] - fs[:, 3]) <= 1) & \
        (np.bincount(fl[core], minlength=nf) >= BLOCK_CORE * fs[:, 4])
    small[0] = block[0] = False
    for i in np.nonzero(block)[0]:      # no more of its surroundings at half its contrast than a 1-px dot may have
        x, y, w, h = fs[i, :4]
        sl = np.s_[max(0, y - 2):y + h + 2, max(0, x - 2):x + w + 2]
        own = fl[sl] == i
        block[i] = ((ink[sl] >= DOT_HALF * ink[sl][own].max()) & ~own).sum() < DOT_SPARSE * 25
    inblock = block[fl]
    rim = cv2.dilate(inblock.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0             # a block and its edge
    _, lab, st, _ = cv2.connectedComponentsWithStats(((ink >= MARK_INK) & ~furn & ~rim).astype(np.uint8),
                                                     connectivity=8)
    big = (st[:, 4] > MARK_AREA) | (st[:, 2] > MARK_EXT) | (st[:, 3] > MARK_EXT)
    big[0] = False
    # a marker drawn larger than a dot (an anti-aliased disc, a plus sign, a blurred square): a compact mark holding one
    # top, as sparse as a dot, is one event at its top's centroid, not a printed mark
    evt = np.zeros(nf, bool)
    evm = np.zeros(len(st), bool)
    wide = np.zeros(nf, bool)
    for i in np.nonzero(big & (st[:, 2:4].max(axis=1) <= EVENT_EXT) & (np.abs(st[:, 2] - st[:, 3]) <= 2))[0]:
        x, y, w, h = st[i, :4]
        sl = np.s_[max(0, y - 2):y + h + 2, max(0, x - 2):x + w + 2]
        own = lab[sl] == i
        t = np.unique(fl[sl][own])
        t = t[t > 0]
        if len(t) != 1 or block[t[0]] or not (fl[sl][~own] != t[0]).all():
            continue
        if ((ink[sl] >= DOT_HALF * ink[sl][own].max()) & ~own).sum() < DOT_SPARSE * 25:
            big[i] = False
            evm[i] = True
            evt[t[0]] = True
            wide[t[0]] = max(w, h) > EVENT_DOT
    inevt = evt[fl]
    pad = np.ones((2 * MARK_PAD + 1, 2 * MARK_PAD + 1), np.uint8)
    marks = cv2.dilate(big[lab].astype(np.uint8), pad) > 0
    emarks = cv2.dilate(evm[lab].astype(np.uint8), pad) > 0           # a compact mark taken for an event keeps its pad
    peak = (ink >= cv2.dilate(ink, np.ones((3, 3), np.uint8))) & (ink >= DOT_FLOOR) & ~furn & ~marks & ~inblock & \
        ~inevt & ~emarks
    yy, xx = np.where(peak)
    win = np.lib.stride_tricks.sliding_window_view(np.pad(ink, 2), (5, 5))[yy, xx]      # each dot's 5x5 neighbourhood
    keep = (win >= DOT_HALF * ink[yy, xx][:, None, None]).sum(axis=(1, 2)) <= DOT_SPARSE * 25
    yy, xx = yy[keep], xx[keep]
    one = small[fl[yy, xx]]
    one &= np.bincount(fl[yy[one], xx[one]], minlength=nf)[fl[yy, xx]] >= 2          # a lone peak stays put
    pk = np.zeros(ink.shape, np.uint8)
    pk[yy[~one], xx[~one]] = 1
    _, pl, pst, pcen = cv2.connectedComponentsWithStats(pk, connectivity=8)            # touching maxima: a plateau
    flat = ~one & (pst[pl[yy, xx], 4] >= 2)
    block[np.bincount(fl[marks & inblock], minlength=nf) > 0] = False                    # a block by a mark
    evt[np.bincount(fl[marks & inevt], minlength=nf) > 0] = False                       # an event by a mark
    ev = np.union1d(np.union1d(fl[yy[one], xx[one]], np.nonzero(block)[0]), np.nonzero(evt)[0])
    py, px = np.nonzero(foot)
    lb, wt = fl[py, px], ink[py, px] - DOT_HALF * top[py, px]
    sw = np.bincount(lb, wt, nf)[ev] + 1e-9
    cen = np.stack([np.bincount(lb, wt * px, nf)[ev], np.bincount(lb, wt * py, nf)[ev]], 1) / sw[:, None]
    # a lone maximum has two placements: the centroid of its 3x3 neighbourhood above DOT_HALF of its peak (pts) and its
    # brightest pixel (pts_pixel); every other event has one.  When a real panel is shown at another size or JPEG'd
    # again, an event's brightest pixel can jump by a whole pixel while its centroid moves by a few tenths, and on other
    # copies the centroid is the one that drifts: measure counts both and keeps the more copy-like
    lx, ly = xx[~one & ~flat], yy[~one & ~flat]
    w3 = np.lib.stride_tricks.sliding_window_view(np.pad(ink, 1), (3, 3))[ly, lx]
    w3 = np.clip(w3 - DOT_HALF * ink[ly, lx][:, None, None], 0, None)
    s3 = w3.sum(axis=(1, 2)) + 1e-9
    lone = np.stack([lx + (w3 * np.float32([-1, 0, 1])[None, None, :]).sum(axis=(1, 2)) / s3,
                     ly + (w3 * np.float32([-1, 0, 1])[None, :, None]).sum(axis=(1, 2)) / s3], 1)
    fixed = np.vstack([cen, pcen[np.unique(pl[yy[flat], xx[flat]])]])
    wd = np.concatenate([wide[ev] & evt[ev], np.zeros(len(fixed) - len(cen) + len(lx), bool)])
    out = dict(box=box)
    for key, at in (("", lone), ("_pixel", np.stack([lx, ly], 1))):
        pts = np.vstack([fixed, at.reshape(-1, 2)]).astype(np.float32)
        ok = _inside(pts, box)
        out["pts" + key], out["wide" + key] = pts[ok], wd[ok]
    return out


def _hits(pr: np.ndarray, pm: np.ndarray, S: int) -> np.ndarray:
    """hits[i, oy + S, ox + S]: reference dot i has one of the other panel's dots within TOL of pr[i] + (ox, oy)."""
    n = len(pr)
    out = np.zeros((n, 2 * S + 1, 2 * S + 1), bool)
    if n == 0 or len(pm) == 0:
        return out
    pairs = cKDTree(pr).query_ball_tree(cKDTree(pm), S * 1.4143 + TOL + 1)
    ii = np.repeat(np.arange(n), [len(p) for p in pairs])
    if len(ii) == 0:
        return out
    jj = np.fromiter((j for p in pairs for j in p), dtype=np.int64, count=len(ii))
    d = pm[jj] - pr[ii]
    r = np.round(d).astype(np.int64)
    for ex in (-1, 0, 1):
        for ey in (-1, 0, 1):
            o = r + np.array([ex, ey])
            ok = (np.hypot(*(d - o).T) <= TOL) & (np.abs(o) <= S).all(axis=1)
            out[ii[ok], o[ok, 1] + S, o[ok, 0] + S] = True
    return out


def _z(C: np.ndarray, S: int, at: tuple[int, int]) -> tuple[float, float, float]:
    """Coincidences at offset `at`, the chance level from the ring around it, and z."""
    i, j = at[1] + S, at[0] + S
    Y, X = np.mgrid[:C.shape[0], :C.shape[1]]
    dist = np.hypot(Y - i, X - j)
    chance = float(C[(dist >= RING[0]) & (dist <= RING[1])].mean())
    peak = float(C[i, j])
    return peak, chance, (peak - chance) / np.sqrt(chance + 1.0)


def measure(a, b, ma, mb, M, flip: bool, geo: dict | None = None) -> dict | None:
    """How the two panels' isolated event dots coincide: dict(judged, z_near, z_far, n, n_dot, ...; z_centroid and
    z_pixel: (z_near, z_far) of each placement), or None when the pair is not a pair of single plots.  M maps panel
    a's pixels into panel b's (imgdup.Match.M)."""
    if flip or a is None or b is None:
        return None
    M = np.asarray(M, np.float64)
    d = decompose(M)
    rot = float((geo or d).get("rotation", 0.0))
    if abs((rot + 180) % 360 - 180) > ROT_MAX:
        return None
    scale = float(d["scale"])
    # reference: the lower-resolution panel; T maps the other panel's pixels into it
    if scale >= 1.0:
        ref, mov, mref, mmov, T = a, b, ma, mb, cv2.invertAffineTransform(M)
    else:
        ref, mov, mref, mmov, T = b, a, mb, ma, M.copy()
    s = max(scale, 1.0 / scale)
    if s > RESAMPLE:
        f = 1.0 / s
        h, w = mov.shape[:2]
        mov = cv2.resize(_bgr(mov), (max(8, int(round(w * f))), max(8, int(round(h * f)))),
                         interpolation=cv2.INTER_AREA)
        if mmov is not None:
            mmov = cv2.resize(mmov.astype(np.uint8), (mov.shape[1], mov.shape[0]),
                              interpolation=cv2.INTER_NEAREST) > 0
        T = (np.vstack([T, [0, 0, 1]]) @ np.diag([1 / f, 1 / f, 1.0]))[:2]
    R, V = plot_view(ref, mref), plot_view(mov, mmov)
    if R is None or V is None:
        return None
    sets = [_dots(R, V, T, key) for key in ("", "_pixel")]     # the two placements of the lone maxima
    out = dict(n_ref=len(sets[0][0]), n_mov=len(sets[0][1]), n=min(min(len(pr), len(pm)) for pr, pm, _ in sets),
               n_dot=min(n_dot for _, _, n_dot in sets))
    if out["n_dot"] < N_MIN:    # marks wider than a dot (markers, but also print a relabelled copy changes) are no
        out["judged"] = False   # evidence by themselves: N_MIN counts the other events, in both placements
        return out
    zs = []
    for pr, pm, _ in sets:
        if len(pr) > MAX_REF:   # an evenly spread sample: the counts and the chance level scale alike
            pr = pr[np.linspace(0, len(pr) - 1, MAX_REF).astype(int)]
        C = _hits(pr, pm, SEARCH).sum(0)
        near = np.full(C.shape, -1)
        sl = slice(SEARCH - NEAR, SEARCH + NEAR + 1)
        near[sl, sl] = C[sl, sl]
        z = {}
        for name, grid in (("near", near), ("far", C)):
            i, j = np.unravel_index(np.argmax(grid), C.shape)
            at = (int(j - SEARCH), int(i - SEARCH))
            peak, chance, zz = _z(C, SEARCH, at)
            z.update({f"z_{name}": float(zz), f"at_{name}": at, f"peak_{name}": peak, f"chance_{name}": chance})
        zs.append(z)
    for name in ("near", "far"):        # the more copy-like placement: a template repeat only when both say so
        best = max(zs, key=lambda z: z[f"z_{name}"])
        out.update({f"{k}_{name}": best[f"{k}_{name}"] for k in ("z", "at", "peak", "chance")})
    out["z_centroid"], out["z_pixel"] = ((z["z_near"], z["z_far"]) for z in zs)
    out["judged"] = True
    return out


def _dots(R: dict, V: dict, T: np.ndarray, key: str) -> tuple[np.ndarray, np.ndarray, int]:
    """One placement of the dots (key "" or "_pixel"): the reference panel's dots and the other panel's mapped into
    it by T, each inside the other's box, the reference dots where the other panel is crowded dropped; and n_dot."""
    pr, wr, pm, wm = R["pts" + key], R["wide" + key], V["pts" + key], V["wide" + key]
    pr_m = cv2.transform(pr[None], cv2.invertAffineTransform(T))[0] if len(pr) else pr
    pm = cv2.transform(pm[None], T)[0] if len(pm) else pm
    if len(pr):
        k = _inside(pr_m, V["box"])
        pr, wr = pr[k], wr[k]
    if len(pm):
        k = _inside(pm, R["box"])
        pm, wm = pm[k], wm[k]
    if len(pr) and len(pm):
        k = cKDTree(pm).query_ball_point(pr, CROWD_R, return_length=True) <= CROWD
        pr, wr = pr[k], wr[k]
    return pr, pm, min(int((~wr).sum()), int((~wm).sum()))     # n_dot: events that are not marks wider than EVENT_DOT


def template_repeat(m) -> bool:
    """True when a duplicate match (imgdup.Match) looks like two plots drawn on one template with different events.
    Any error leaves the finding as it was."""
    try:
        r = measure(m.a.panel.image, m.b.panel.image, m.a.panel.text_mask, m.b.panel.text_mask, m.M, m.flip, m.geo)
    except Exception:           # noqa: BLE001 - never hide a finding because a guard failed
        return False
    return bool(r and r.get("judged") and r["z_near"] < Z_NEAR and r["z_far"] < Z_FAR)
