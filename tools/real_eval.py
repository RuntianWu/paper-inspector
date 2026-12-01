"""Score a real_cases.py run against what the retraction notices actually say.

    python tools/real_eval.py --cases real_cases.json --home <PAPERINSPECTOR_HOME used for the run>
    python tools/real_eval.py --cases more.json --home <...> --truth tools/real_cases_more_truth.json

Results are shown per split ("dev" may be used to tune thresholds, "held-out" only to report) and per problem type.

Hit: an integrity image finding of medium or worse that touches a figure the notice names.  Papers often have many
figures, so a hit can also be luck: the chance level scores each control against the figures its matched retraction
names.
False-alarm load: integrity image findings (high or worse) in papers whose problem was not an image problem, and in
non-retracted controls.  Controls are not guaranteed clean, so every control hit deserves a look rather than a
count.
Scores are the content score: the 0-100 risk score without the retraction notice itself.
After these lines come the counting rules (strict, medium+, high+), the subsets by the truth field "visible" and by
figure source (PDF-cut or files), from real_score.py.

Strict reads each finding's innocent reason from the markers in its data (real_score.innocent_reason).  A report
made before the engine wrote all of them reads as "no reason" for the ones it lacks, and the marker fields cannot
show which: they are written only when they apply, and reports carry no marker version (the engine version did not
change).  So the rule is the report's "created" date: a report made before MARKERS_SINCE (or with no date) is scored
without reasons (five-element findings), and strict and its headline are then printed as unavailable for that split.
MARKERS_SINCE is the day after the last marker (magnified_view, lookalike "repeated-file") reached the engine, since
a report made that day may predate it; move it when a marker is added.  The marker fields alone would not do: the dev
reports of 2026-11-12 carry noise_confirmed and rescued_panel but no lookalike marker.  Rescore older runs with
real_rescan.py, which computes the reasons again.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import real_score  # noqa: E402

TRUTH = Path(__file__).with_name("real_cases_truth.json")
MARKERS_SINCE = "2026-11-17"      # reports made from this date on carry every innocent-reason marker strict reads


def fig_numbers(f: dict) -> set[str]:
    return real_score.fig_numbers(loc.get("figure") or loc.get("panel") or "" for loc in f.get("locations", []))


def scored(f: dict, reasons: bool = True) -> list:
    """A report finding as real_score counts it: [check, severity, relation, figures, title, innocent reason], or
    the first five when the report predates the reasons (`reasons` False)."""
    d = f.get("data") or {}
    out = [f["check"], f["severity"], d.get("relation", ""),
           sorted({loc.get("figure") or loc.get("panel") or "" for loc in f.get("locations", [])} - {""}),
           f.get("title", "")]
    return out + [real_score.innocent_reason(f["check"], d)] if reasons else out


def has_reasons(rep: dict) -> bool:
    """Was this report made by an engine that writes every innocent-reason marker (see the module docstring)?"""
    return (rep.get("created") or "") >= MARKERS_SINCE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--home", required=True)
    ap.add_argument("--truth", default=str(TRUTH), help="labels: doi -> {image: [figure numbers], kind, types, split}")
    a = ap.parse_args()
    truth = {k: v for k, v in json.loads(Path(a.truth).read_text()).items() if isinstance(v, dict)}
    rows = json.loads(Path(a.cases).read_text())
    hits: dict[str, list[int]] = defaultdict(lambda: [0, 0])           # split -> [hits, total]
    chance: dict[str, list[int]] = defaultdict(lambda: [0, 0])         # split -> [control hits, controls]
    by_type: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    load: dict[tuple[str, str], list] = defaultdict(list)            # (split, group) -> [(doi, strong flags)]
    scores: dict[tuple[str, str], list[int]] = defaultdict(list)     # (split, group) -> content scores
    res: dict[str, list] = {}                                        # doi -> scored image findings
    sources: dict[str, str] = {}                                     # doi -> "PDF-cut" | "files"
    groups: dict[str, str] = {}
    for r in rows:
        if "run" not in r:
            continue
        rep = json.loads((Path(a.home) / "runs" / r["run"] / "report.json").read_text())
        img = [f for f in rep["findings"] if f["check"].startswith("image.") and f.get("kind") == "integrity"]
        res[r["doi"]] = [scored(f, has_reasons(rep)) for f in img]
        sources[r["doi"]] = real_score.figure_source(rep.get("figures") or [])
        groups[r["doi"]] = r["group"]
        t = truth.get(r["doi"]) or {}
        split = t.get("split", "all")
        group = "image retraction" if t.get("image") else "control" if r["group"] == "control" else \
            "non-image retraction"
        scores[(split, group)].append(r["score"])
        # chance level: would this control's flags have "hit" the figures its matched retraction names?
        case = truth.get(t.get("control_for") or "") or {}
        if r["group"] == "control" and case.get("image"):
            chance[split][0] += any(f["severity"] in ("critical", "high", "medium")
                                    and fig_numbers(f) & set(case["image"]) for f in img)
            chance[split][1] += 1
        if t.get("image"):
            named = set(t["image"])
            ok = [f for f in img if f["severity"] in ("critical", "high", "medium") and fig_numbers(f) & named]
            hits[split][0] += bool(ok)
            hits[split][1] += 1
            for ty in t.get("types") or ["unlabelled"]:
                by_type[(split, ty)][0] += bool(ok)
                by_type[(split, ty)][1] += 1
            print(f"{'HIT ' if ok else 'MISS'} [{split}] {r['doi']}  named Fig {', '.join(sorted(named))}: "
                  + ("; ".join(f"{f['severity']} {f['title'][:70]}" for f in ok[:2]) or t.get("kind", "")[:80]))
        else:
            group = "control" if r["group"] == "control" else "non-image retraction"
            strong = [f for f in img if f["severity"] in ("critical", "high")]
            load[(split, group)].append((r["doi"], len(strong)))
    for split in sorted(set(hits) | {s for s, _ in load}):
        h, n = hits[split]
        print(f"\n== {split}\nimage retractions: the named figure was flagged in {h}/{n}")
        if chance[split][1]:
            print(f"  chance level: {chance[split][0]}/{chance[split][1]} controls are flagged on the figures their "
                  "matched retraction names")
        for (s, ty), (hh, nn) in sorted(by_type.items()):
            if s == split and ty != "unlabelled":
                print(f"  {ty}: {hh}/{nn}")
        for (s, g), v in sorted(load.items()):
            if s == split and v:
                flagged = sum(1 for _, k in v if k)
                print(f"{g}: {flagged}/{len(v)} papers with a high/critical image flag; "
                      + ", ".join(f"{d[-7:]}:{k}" for d, k in v))
        for (s, g), v in sorted(scores.items()):
            if s == split and v:
                v = sorted(v)
                print(f"score ({g}, without the retraction notice): median {v[len(v) // 2]}, "
                      f"{sum(x >= 40 for x in v)}/{len(v)} at 40 or more")
        for line in real_score.rule_lines(res, truth, groups, split, sources,
                                          needs=f"reports made from {MARKERS_SINCE} on, or a real_rescan.py rescan"):
            print(line)


if __name__ == "__main__":
    main()
