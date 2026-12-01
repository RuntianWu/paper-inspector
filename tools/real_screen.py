"""Paper-level screening on the real-paper benchmark: of the papers the screening score flags, how many are clean
controls, and how many image retractions does it catch at the same cut-off?

    python tools/real_screen.py --set rescan_out.json:tools/real_cases_more2_truth.json \\
        [--set screen_out.json:tools/real_cases_screen_truth.json ...] [--split dev] [--target 0.02]

Each --set pairs a `real_rescan.py --out` file (made with screening evidence: findings carry a 7th element) with the
truth file of its papers.  Printed, per split:
  by evidence class: retractions and controls with at least one piece of that class;
  the curve: for each cut-off on the score, the share of controls flagged (the false-alarm rate a screen of many
  papers sees) against the share of image retractions flagged anywhere and on a figure their notice names;
  the levels set in engine/paperinspector/screening.py, and the lowest cut-off whose control rate is at most
  --target, with a 95% interval for that rate (few controls give a wide interval).
Controls are not guaranteed clean, so the control rate is an upper bound on the false-alarm rate.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paperinspector import screening  # noqa: E402
import real_score as rs  # noqa: E402


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def _group(t: dict) -> str:
    return "control" if t.get("control_for") else "image" if t.get("image") else "other"


def load(sets: list[str], split: str, show: int = 20):
    """papers: doi -> {"group": image|control|other, "named": [...], "evidence": [features...]}.  Labelled papers
    missing from a rescan output (a scan error, no run) are counted and listed per group, so an outage that drops
    papers shows up as missing rather than as a lower rate; the numbers are unchanged."""
    papers = {}
    for spec in sets:
        out, truth_file = spec.split(":", 1)
        res = json.loads(Path(out).read_text())["findings"]
        truth = {k: v for k, v in json.loads(Path(truth_file).read_text()).items() if isinstance(v, dict)}
        missing: dict[str, list[str]] = {}
        for doi, t in truth.items():
            if split and t.get("split") != split:
                continue
            group = _group(t)
            if doi not in res:
                missing.setdefault(group, []).append(doi)
                continue
            fs = res[doi]
            if fs and len(fs[0]) < 7:
                raise SystemExit(f"{out}: findings have no screening evidence; rescan with this version")
            papers[doi] = {"group": group, "named": [str(x) for x in t.get("image") or []],
                           "evidence": [f[6] for f in fs if f[6]]}
        for group in ("image", "control", "other"):
            gone = sorted(missing.get(group, []))
            if gone:
                more = f" (and {len(gone) - show} more)" if len(gone) > show else ""
                print(f"{out}: {len(gone)} labelled {group} paper{'s' if len(gone) != 1 else ''} missing from the "
                      f"rescan: {', '.join(gone[:show])}{more}")
    return papers


def on_named(evidence: list[dict], named: list[str]) -> list[dict]:
    return [x for x in evidence if rs.fig_numbers(x["figures"]) & set(named)]


def report(papers: dict, target: float) -> None:
    by = {g: [p for p in papers.values() if p["group"] == g] for g in ("image", "control", "other")}
    ni, nc, no = len(by["image"]), len(by["control"]), len(by["other"])
    print(f"papers: {ni} image retractions, {nc} controls, {no} other retractions")
    if not ni or not nc:
        return
    print("by evidence class (papers with at least one piece):  retractions   controls")
    for cls in screening.CLASSES:
        r = sum(any(x["class"] == cls for x in p["evidence"]) for p in by["image"])
        c = sum(any(x["class"] == cls for x in p["evidence"]) for p in by["control"])
        print(f"  {cls:12s} {r:5d} ({100 * r / ni:3.0f}%)  {c:5d} ({100 * c / nc:4.1f}%)")
    s_img = [(screening.score(p["evidence"])["score"], screening.score(on_named(p["evidence"], p["named"]))["score"])
             for p in by["image"]]
    s_ctl = [screening.score(p["evidence"])["score"] for p in by["control"]]
    s_oth = [screening.score(p["evidence"])["score"] for p in by["other"]]
    cuts = sorted({s for s, _ in s_img} | set(s_ctl) | {0.0})
    print("cut-off  controls flagged       retractions flagged  on a named figure   other retractions")
    chosen = None
    for t in cuts:
        if t <= 0:
            continue
        c = sum(s >= t for s in s_ctl)
        r = sum(s >= t for s, _ in s_img)
        rn = sum(s >= t for _, s in s_img)
        o = sum(s >= t for s in s_oth)
        lo, hi = wilson(c, nc)
        mark = ""
        if chosen is None and c / nc <= target:
            chosen, mark = t, "  <- lowest cut-off at or under the target"
        print(f"  {t:5.2f}  {c:4d} ({100 * c / nc:4.1f}%, {100 * lo:3.1f}-{100 * hi:4.1f})  {r:4d} ({100 * r / ni:3.0f}%)"
              f"        {rn:4d} ({100 * rn / ni:3.0f}%)        {o:3d}/{no}{mark}")
    for name, cut in screening.LEVELS:
        c = sum(s >= cut for s in s_ctl)
        r = sum(s >= cut for s, _ in s_img)
        rn = sum(s >= cut for _, s in s_img)
        lo, hi = wilson(c, nc)
        print(f"level {name} (score >= {cut}): controls {c}/{nc} ({100 * c / nc:.1f}%, 95% {100 * lo:.1f}-"
              f"{100 * hi:.1f}%); retractions {r}/{ni} ({100 * r / ni:.0f}%), on a named figure {rn}/{ni}")
    cls_ctl = Counter(x["class"] for p in by["control"] if screening.score(p["evidence"])["level"] == "strong"
                      for x in screening.score(p["evidence"])["evidence"][:1])
    print("controls at the strong level, by their strongest evidence:", dict(cls_ctl))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", required=True, help="rescan_out.json:truth.json")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--target", type=float, default=0.02, help="control rate to aim for (default 2%%)")
    ap.add_argument("--known-real", help="JSON list of control DOIs found by eye to hold a real copy: also printed "
                                         "with those controls counted as correct flags, not false alarms")
    a = ap.parse_args()
    papers = load(a.set, a.split)
    report(papers, a.target)
    if a.known_real:
        real = set(json.loads(Path(a.known_real).read_text()))
        n = sum(1 for d, p in papers.items() if d in real and p["group"] == "control")
        print(f"\n--- the same, with the {n} controls found by eye to hold a real copy counted as image problems ---")
        for d, p in papers.items():
            if d in real and p["group"] == "control":
                p["group"], p["named"] = "image", []
        report(papers, a.target)


if __name__ == "__main__":
    main()
