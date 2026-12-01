"""Counting rules for the real-paper benchmark, shared by real_rescan.py and real_eval.py.

A scored finding is a list [check, severity, relation, figures, title, why].  `why` is the reason the engine gives
for a finding that may be innocent ("" for none, see `innocent_reason`).  Files written before it existed hold five
elements: their reasons are unknown, not absent, so `rule_lines` shows the strict rule (and the headline) as
unavailable when any finding of the split has five elements, and prints medium+ and high+ only.  real_eval.py scores
reports made before the engine wrote every reason the same way (five elements).

Rules (a hit: a finding that counts under the rule and touches a figure the retraction notice names):
  strict   critical or high, plus medium with no innocent reason that is not a splice or a flat patch (the headline)
  medium+  critical, high or medium (the rule used so far)
  high+    critical or high
The chance level scores each control the same way, against the figures its matched retraction names.

Subsets:
  visible  the truth field "visible": the notice names a problem a one-paper scan can see (within), only reuse from
           other papers (cross), nothing a picture shows (none), or unclear; "unlabelled" when the field is absent.
           The chance group of a subset is the controls of the retractions in it.  "within" is the headline subset;
           "cross" and "none" should stay at chance.
  source   how the main figures were read: "PDF-cut" when more than half of the main (non-supplement) figures have a
           page number (cut out of the PDF), else "files" (the original figure files).  A majority, because a figure
           file that repeats another one is replaced by its PDF cut (sources.repeated_files) while the rest stay
           files.  There is no third "mixed" value: no saved dev report of either set mixes the two, and
           real_rescan.py's --main-from-pdf plan and its source-matched chance arm compare against "PDF-cut".
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Optional

RULES = ("strict", "medium+", "high+")
RULE_TEXT = {
    "strict": "critical/high, and medium with no innocent reason that is not a splice or flat patch",
    "medium+": "critical/high/medium (the lines above)",
    "high+": "critical/high",
}
SEVERE = ("critical", "high")
NOT_STRICT = {"image.splice", "image.flat"}     # at medium: lane edges and blank background on the controls
VISIBLE = ("within", "cross", "none", "unclear", "unlabelled")
SOURCES = ("PDF-cut", "files")

_FIG = re.compile(r"(?:\d+_)?F(S?\d+)")
_SUPP = re.compile(r"S(\d+)[a-z]*(?:[-.]|$)")   # S2, S2.a, S2-F3, S3a (an archive member), S3a-F1.b


def fig_numbers(figs) -> set[str]:
    """The figure numbers ("3", "S2") a list of figure ids names."""
    out = set()
    for f in figs:
        m = _FIG.match(f or "")
        if m:
            out.add(m.group(1))
    return out


def supplement_index(fid: str) -> Optional[int]:
    """k for a figure or panel id that came from the k-th supplementary file (S2, S2-F3.a, S3a-F1), else None."""
    m = _SUPP.match(fid or "")
    return int(m.group(1)) if m else None


def figure_source(figures: list) -> str:
    """"PDF-cut" when more than half of a report's main figures were cut from a PDF page, else "files" (also when it
    has no main figure)."""
    main = [f for f in figures if supplement_index(f.get("id", "")) is None]
    cut = sum((f.get("page") or 0) > 0 for f in main)
    return "PDF-cut" if 2 * cut > len(main) else "files"


def innocent_reason(check: str, data: Optional[dict]) -> str:
    """Why the engine says an image finding may be innocent, read from its data ("" for none).  Several reasons are
    joined with ",".
      printed, plot, channel, periodic  lookalike.py: printed marks, two plots on one template, a channel beside
                                        its merge, a regular layout (duplicates and clones)
      text                              the match rests on text read inside the images (pipeline._text_only_*)
      repeated-file                     two identical figure files the article PDF cannot settle (the journal may
                                        have uploaded one file twice)
      magnified                         a magnified view (inset or zoom panel) of another panel
      unconfirmed-mirror                a mirrored repeat the camera noise does not confirm
      rescued                           rests on a panel first read as a chart (pipeline._cap_rescued)"""
    d = data or {}
    why = []
    if d.get("lookalike"):
        why.append(str(d["lookalike"]))
    if d.get("magnified_view"):
        why.append("magnified")
    if d.get("relation") == "mirrored-clone" and d.get("noise_confirmed") is False:
        why.append("unconfirmed-mirror")
    if d.get("rescued_panel"):
        why.append("rescued")
    return ",".join(why)


def why(f) -> str:
    return (f[5] or "") if len(f) > 5 else ""


def counts(f, rule: str) -> bool:
    """Does finding `f` count under `rule`?  (A five-element finding counts under strict as having no reason;
    `rule_lines` does not print strict for such findings.)"""
    if f[1] in SEVERE:
        return True
    if f[1] != "medium" or rule == "high+":
        return False
    return rule == "medium+" or (not why(f) and f[0] not in NOT_STRICT)


def hit(findings: list, named, rule: str) -> bool:
    named = set(named)
    return any(counts(f, rule) and fig_numbers(f[3]) & named for f in findings)


def visible(t: Optional[dict]) -> str:
    v = (t or {}).get("visible")
    return v if v else "unlabelled"


def tally(res: dict, truth: dict, groups: dict, split: str, sources: Optional[dict] = None) -> dict:
    """Counts behind `rule_lines`: subset -> {"n": retractions, "c": controls, "hits": {rule: k}, "chance": {rule: k},
    "own": {source: controls}}, with subsets "all", "visible=<v>" and "source=<s>" (a control falls in the subset of
    its matched retraction; "own" counts how the controls themselves were read).  Also "_old": papers whose findings
    have no innocent-reason element, and "_reasons": {group: {reason: medium findings}}."""
    sources = sources or {}
    rows: dict = defaultdict(lambda: {"n": 0, "c": 0, "hits": Counter(), "chance": Counter(), "own": Counter()})
    old = 0
    reasons: dict[str, Counter] = defaultdict(Counter)
    for doi, fs in res.items():
        t = truth.get(doi) or {}
        if t.get("split", "all") != split:
            continue
        old += any(len(f) < 6 for f in fs)
        if t.get("image"):
            for k in ("all", f"visible={visible(t)}", f"source={sources.get(doi, 'unknown')}"):
                rows[k]["n"] += 1
                for rule in RULES:
                    rows[k]["hits"][rule] += hit(fs, t["image"], rule)
            grp = "image retractions"
        else:
            grp = "controls" if groups.get(doi) == "control" else "non-image retractions"
            case_doi = t.get("control_for") or ""
            case = truth.get(case_doi) or {}
            if case.get("image"):
                for k in ("all", f"visible={visible(case)}", f"source={sources.get(case_doi, 'unknown')}"):
                    rows[k]["c"] += 1
                    rows[k]["own"][sources.get(doi, "unknown")] += 1
                    for rule in RULES:
                        rows[k]["chance"][rule] += hit(fs, case["image"], rule)
        for f in fs:
            if f[1] == "medium" and why(f):
                for w in why(f).split(","):
                    reasons[grp][w] += 1
    out = dict(rows)
    out["_old"], out["_reasons"] = old, dict(reasons)
    return out


def rule_lines(res: dict, truth: dict, groups: dict, split: str, sources: Optional[dict] = None,
               notes: list = (), needs: str = "a 6-element file") -> list[str]:
    """The lines that score `res` (doi -> findings) under every rule, by visibility and by figure source.
    groups: doi -> "retracted" | "control"; sources: doi -> "PDF-cut" | "files" (as the paper was scored).
    When any finding of the split has no innocent-reason element, the strict rule and the headline are printed as
    unavailable ("strict: needs findings with innocent reasons (<needs>)") and only medium+ and high+ are scored."""
    rows = tally(res, truth, groups, split, sources)
    if "all" not in rows:
        return []
    a = rows["all"]
    unknown = f"strict: needs findings with innocent reasons ({needs})"
    shown = RULES[1:] if rows["_old"] else RULES
    out = ["counting rules: named-figure hits / image retractions, chance: controls flagged on the figures their "
           "matched retraction names"]
    if rows["_old"]:
        out.append(f"  {'strict':8s} unavailable: {rows['_old']} papers have findings without the innocent-reason "
                   f"element; {unknown}")
    for rule in shown:
        out.append(f"  {rule:8s} {a['hits'][rule]}/{a['n']}, chance {a['chance'][rule]}/{a['c']}   ({RULE_TEXT[rule]})")
    out += [f"  {n}" for n in notes]
    for grp in ("image retractions", "controls", "non-image retractions"):
        if rows["_reasons"].get(grp):
            out.append(f"  innocent reasons on medium image findings ({grp}): "
                       + ", ".join(f"{w} {k}" for w, k in rows["_reasons"][grp].most_common()))
    out.append("by subset (hits vs chance; the chance group is the controls of the retractions in the subset):")
    out.append(f"  {'subset':18s} {'retr':>4s} {'ctrl':>8s} | " + " | ".join(f"{r:12s}" for r in shown))
    order = ["all"] + [f"visible={v}" for v in VISIBLE] + [f"source={s}" for s in SOURCES + ("unknown",)]
    for k in order:
        r = rows.get(k)
        if r is None or not (r["n"] or r["c"]):
            continue
        cells = " | ".join(f"{r['hits'][rule]:>4d} vs {r['chance'][rule]:<4d}" for rule in shown)
        own = ""
        if k.startswith("source="):
            own = "   controls read as: " + ", ".join(f"{s} {n}" for s, n in sorted(r["own"].items()))
        out.append(f"  {k:18s} {r['n']:>4d} {r['c']:>8d} | {cells}{own}")
    w = rows.get("visible=within")
    if w is not None and w["n"]:
        head, r = "headline (strict, visible=within)", w
    else:
        head, r = "headline (strict, all papers: no \"visible\" labels in the truth file)", a
    out.append(f"{head}: unavailable; {unknown}" if rows["_old"] else
               f"{head}: {r['hits']['strict']}/{r['n']} against chance {r['chance']['strict']}/{r['c']}")
    return out
