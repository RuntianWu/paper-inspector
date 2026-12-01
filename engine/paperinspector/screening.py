"""Paper-level screening: one score per paper, for ranking many papers without a person reading every report.

The finding severities are written for a reader of one paper: a high finding says "look here".  Screened over many
papers, most high findings are honest repeats (measured on non-retracted control papers of the real-paper benchmark,
`tools/real_screen.py`), and some kinds of evidence are far more telling than others.  So each image finding that
would count as a strong flag is given an evidence class, and a paper's score rests on its strongest independent
pieces of evidence:

  across        one picture shown in two different figures
  transformed   a copy that was rotated, flipped, rescaled, stretched or inverted (inside a picture or between two)
  within        two panels of one figure showing the same picture
  clone         a region repeated inside one picture
  band-row      one row of blot bands shown twice
  identical     two panels pixel-for-pixel identical (often legends, icons or one plot shown twice on purpose)
  other         any other strong image finding

A finding with an innocent reason (text, printed, periodic, channel, plot, a magnified view, an unconfirmed mirror,
a panel first read as a chart, a figure file the journal may have served twice, a match with the paper's own
raw-image supplement) and medium seams or blank patches give no evidence.  Pieces that share a panel or a set of
figures are one piece of evidence (one template drawn in three figures is one finding, not three), and a mirrored
copy turned a quarter turn (a transpose, as square layouts such as well plates align with themselves) weighs as a
copy inside one figure.  The weights and the level cut-offs are set on the dev halves (see `docs/ROADMAP.md`); the
finding-level report is unchanged.
"""
from __future__ import annotations

import re
from typing import Any, Optional

CLASSES = ("across", "transformed", "within", "clone", "band-row", "identical", "other")
WEIGHT = {"across": 3.0, "transformed": 3.0, "within": 1.0, "clone": 1.0, "band-row": 1.0, "identical": 0.5,
          "other": 1.0}
CRITICAL_BONUS = 1.0
FOLLOW = (1.0, 0.5, 0.25)        # strongest, second and third independent pieces of evidence
LEVELS = (("strong", 4.0), ("some", 2.0))
NOT_COUNTED = {"image.splice", "image.flat"}
_TRANSFORM = re.compile(r"rotat|mirror|flipped|turned|rescaled|stretched|negative", re.I)


def _field(f: Any, name: str, default=None):
    return f.get(name, default) if isinstance(f, dict) else getattr(f, name, default)


def _located(f, name: str) -> list[str]:
    """The distinct figures (name "figure") or panels ("panel") a finding's locations name, in order."""
    out = []
    for loc in _field(f, "locations", []) or []:
        v = loc.get(name) if isinstance(loc, dict) else getattr(loc, name, None)
        if v and v not in out:
            out.append(v)
    return out


def _figures(f) -> list[str]:
    return _located(f, "figure")


def innocent(data: dict) -> bool:
    """A reason the engine gives for the repeat to be innocent (the same reasons real_score.innocent_reason reads;
    the reasons kept in data["lookalike"] include "raw-image supplement", pipeline._mark_raw_supplement)."""
    return bool(data.get("lookalike") or data.get("magnified_view") or data.get("rescued_panel")
                or (data.get("relation") == "mirrored-clone" and data.get("noise_confirmed") is False)
                or data.get("relation") in ("channel-merge", "repeated-file") and not data.get("printed_twice"))


def features(f) -> Optional[dict]:
    """The evidence one finding gives (a Finding or its report dict), or None when it gives none."""
    check = _field(f, "check", "")
    sev = _field(f, "severity", "")
    if not check.startswith("image.") or _field(f, "kind", "integrity") != "integrity":
        return None
    if sev not in ("critical", "high", "medium"):
        return None
    data = _field(f, "data", None) or {}
    if innocent(data) or (sev == "medium" and check in NOT_COUNTED):
        return None
    rel = data.get("relation", "")
    title = _field(f, "title", "") or ""
    figs = _figures(f)
    rot = abs(float(data.get("rotation", 0.0) or 0.0))
    turn = abs(rot % 180 - 90)                     # 0 for a quarter turn either way
    scale = float(data.get("scale", 1.0) or 1.0)
    sx, sy = float(data.get("sx", scale) or scale), float(data.get("sy", scale) or scale)
    transformed = (bool(data.get("mirrored")) or rot > 3 or abs(scale - 1) > 0.06
                   or abs(sx - sy) > 0.08 * max(sx, sy) or rel in ("negative", "mirrored-clone")
                   or bool(_TRANSFORM.search(title)))
    if check == "image.duplicate_chart":
        cls = "identical"
    elif rel == "band-row":
        cls = "band-row"
    elif transformed and check in ("image.duplicate", "image.clone"):
        cls = "transformed"
    elif check == "image.clone":
        cls = "clone"
    elif check == "image.duplicate":
        cls = "across" if len(figs) >= 2 else "within"
    else:
        cls = "other"
    return {"class": cls, "severity": sev, "check": check, "relation": rel, "figures": figs,
            "panels": _located(f, "panel"), "ncc": data.get("ncc", data.get("ncc_texture")),
            "inliers": data.get("inliers"), "blocks": data.get("blocks"),
            "transpose": bool(data.get("mirrored")) and turn <= TRANSPOSE_TOL}


WEAK = {"transformed": 1.0, "clone": 0.5}     # the weight of a transformed copy on few keypoints (or a mirror inside
#   one picture, which has none), and of a repeat inside one picture over few blocks
INLIERS_MIN = 25    # keypoints a transformed copy between two panels must rest on: by eye on dev (step-1 audit of
#   retractions and the audit of controls), 28 real copies and 6 false alarms at 25 or more, 5 and 25 below
BLOCKS_MIN = 13     # keypoint blocks a repeat inside one picture must span: 18 real and 53 false at 13 or more, 5 and
#   91 below; mirrored repeats inside one picture: 1 real, 10 false
TRANSPOSE_TOL = 3.0     # degrees off a quarter turn for a mirrored copy to be a transpose: square layouts (well plates,
#   grids) align with themselves that way, and on dev the one control held at strong by a single transpose was a well
#   plate; weighed as a copy inside one figure, no real copy or retraction at strong was lost
# Left out on dev: a copy inside one figure on 60+ keypoints with texture at 0.85+ weighing 2 beside evidence that
# already reaches `some`.  It lifted 4 retractions to strong (1 on a figure the notice names) but also two controls
# with no copy (a workflow schematic re-drawing its plots; one test image shown denoised by several methods), whose
# pieces match as closely as the retractions' do.


def weight(x: dict) -> float:
    """How telling one piece of evidence is (see the module docstring and the constants above)."""
    cls = x["class"]
    w = WEIGHT[cls]
    if cls == "transformed" and x.get("transpose"):
        w = WEIGHT["within"]
    elif cls == "transformed" and (x.get("inliers") is None or x["inliers"] < INLIERS_MIN):
        w = WEAK["transformed"]
    elif cls == "clone" and (x.get("blocks") or 0) < BLOCKS_MIN:
        w = WEAK["clone"]
    return w + (CRITICAL_BONUS if x["severity"] == "critical" and w >= 2 else 0.0)


def _groups(evidence: list[dict]) -> list[list[dict]]:
    """Pieces joined into one when they share a panel or the same set of figures (and so on, transitively): one
    template or one picture matched in several figures is one piece of evidence."""
    xs = [x for x in evidence if x]
    up = list(range(len(xs)))

    def root(i: int) -> int:
        while up[i] != i:
            up[i] = up[up[i]]
            i = up[i]
        return i
    seen: dict[tuple, int] = {}
    for i, x in enumerate(xs):
        keys = [("panel", p) for p in x.get("panels") or []]
        keys.append(("figures", tuple(sorted(x["figures"])) or (x["check"],)))
        for k in keys:
            if k in seen:
                up[root(i)] = root(seen[k])
            else:
                seen[k] = i
    out: dict[int, list[dict]] = {}
    for i, x in enumerate(xs):
        out.setdefault(root(i), []).append(x)
    return list(out.values())


def score(evidence: list[dict]) -> dict:
    """{"score", "level" (strong / some / none), "evidence": the pieces it rests on} from `features` dicts.  Pieces
    are independent when they share no panel and involve different sets of figures; per group of joined pieces only
    the strongest counts."""
    top = sorted((max(g, key=weight) for g in _groups(evidence)), key=weight, reverse=True)[:len(FOLLOW)]
    s = sum(f * weight(x) for f, x in zip(FOLLOW, top))
    level = next((name for name, cut in LEVELS if s >= cut), "none")
    return {"score": round(s, 2), "level": level,
            "evidence": [{"class": x["class"], "severity": x["severity"], "figures": x["figures"]} for x in top]}


def paper(findings: list, coverage: Optional[str] = None, panels: Optional[int] = None) -> dict:
    """The screening result of a paper's findings (Finding objects or report dicts).  With the run's coverage
    ('full', 'text only', 'metadata only') and panel count, a paper whose figures were not examined (coverage not
    'full', or no panel at all) gets level 'unchecked' instead of 'none', so it never ranks beside papers that were
    screened and found clean.  Only 'none' is changed: evidence that was found keeps its level, and the score stays
    the number the evidence gives."""
    out = score([x for x in (features(f) for f in findings) if x])
    if out["level"] == "none" and (coverage not in (None, "full") or panels == 0):
        out["level"] = "unchecked"
    return out
