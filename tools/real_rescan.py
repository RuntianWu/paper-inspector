"""Re-run the image checks on a finished real_cases.py run, offline, and score them like real_eval.py.

    python tools/real_rescan.py --cases more.json --home $PAPERINSPECTOR_HOME --truth tools/real_cases_more_truth.json
    python tools/real_rescan.py ... --split dev --out rescan.json
    python tools/real_rescan.py ... --main-from-pdf if-cut      # main figures cut again from each run's source.pdf
    python tools/real_rescan.py ... --scored rescan.json         # score an earlier --out file again, no rescan

Each run folder keeps its figures, its panel boxes and kinds, and its panel masks, so the image checks can be run again
on exactly what the scan saw without fetching or segmenting anything: all papers in a few minutes instead of hours.
With --retype each panel's kind is decided again by the current panel classifier (to measure a change to it).
That makes it the tool for tuning an image detector.  Tune on the "dev" split and quote "held-out" results, and quote
real_cases.py + real_eval.py numbers in documents (this tool skips the checks that need the PDF itself, such as one
embedded picture placed twice, and keeps those findings from the scan).

Supplementary files the current fetch would not take (`rejected_supplements`) are left out, with their figures and
findings.  Whether a PDF or Word supplement is another copy of the article is decided on its text against source.pdf
(the only copy of the article a run keeps); a run without one (or with a scanned one) falls back on the publisher's
retraction stamp on every page, and the papers the text rule could not check are counted and listed.  As in a scan
now, a region saved as two panels counts once (panels.distinct), and two main figure files with identical pixels
under two numbers are handled by sources.repeated_files against source.pdf: the picture is examined once (the other
copy keeps its number but loses its panels) and the repeat is one image.duplicate finding between the two numbers,
high when the PDF prints the picture under both, medium with the reason "repeated-file" when it cannot settle it; a
number whose file shows another picture than the PDF confidently prints is taken from the PDF instead, resampled to
the files' scale and segmented.

--main-from-pdf cuts the main (non-supplement) figures again from the run's source.pdf with the current engine, as a
scan without figure files does (pdfdoc, panel segmentation, then every image check, embedded-picture reuse included).
Supplement figures stay as saved: supplement PDFs keep the figures cut at scan time, with the pdfdoc of that time.
Runs without a source.pdf keep their saved figures, and a paper whose re-cut fails is listed as "recut failed" and
scored with its saved figures instead of stopping the run.
  never    (default) every figure as saved
  if-cut   only papers whose main figures were cut from the PDF (to measure a change to pdfdoc)
  matched  if-cut, plus every control whose matched retraction was cut from the PDF: a source-matched chance level
  always   every paper with a source.pdf
Scoring (rules, visibility subsets, figure source): real_score.py.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import real_score  # noqa: E402

REDONE = {"image.clone", "image.duplicate", "image.duplicate_chart", "image.flat", "image.splice"}
MAIN_FROM_PDF = ("never", "if-cut", "matched", "always")
_fig_numbers = real_score.fig_numbers


def _top_level(sources: list) -> dict[int, int]:
    """Position in report["sources"] -> k of the supplement's S<k> ids, for the files the fetch handed in.  An
    archive's members follow it in the list ("<archive label> / <member>") and share its k."""
    out, k, archive = {}, 0, None
    for i, s in enumerate(sources[1:], 1):
        label = s.get("label") or ""
        if archive is not None and label.startswith(archive + " / "):
            continue
        k += 1
        out[i] = k
        archive = label if s.get("kind") == "archive" else None
    return out


def rejected_supplements(run: Path, rep: dict) -> set[int]:
    """k of every supplement (S<k>) the current fetch would not take: on a publisher page, a figure image or a link
    that does not say supplement; the same supplement again from a second source under its label; a byte copy of the
    article PDF or of an earlier supplement; a PDF or Word file that holds the article's text from all through it
    (another rendering of the article or a draft, sources.ARTICLE_COPY; measured against source.pdf, the only copy of
    the article a run keeps).  Without article text (no source.pdf, or a scan), a PDF stamped as retracted on every
    page (sources.stamped_copy); `copy_unchecked` says when that fallback was all there was."""
    from paperinspector import fetch, sources
    src = rep.get("sources") or []
    bad: set[int] = set()
    kept: list[dict] = []
    pdf = run / "source.pdf"
    article = None
    for i, k in _top_level(src).items():
        s = src[i]
        name, label = s.get("name") or "", s.get("label") or ""
        if s.get("origin") == "publisher page" and (fetch._FIGURE_FILE.search(name) or not (
                fetch.SUPP_WORDS.search(label) or fetch.SUPP_WORDS.search(name))):
            bad.add(k)
            continue
        key = fetch._label_key(label)
        if key and any(o.get("origin") != s.get("origin") and fetch._label_key(o.get("label") or "") == key
                       for o in kept):
            bad.add(k)
            continue
        f = run / "supplements" / name
        if f.exists() and any(fetch._same_bytes(f, o) for o in [pdf] + [run / "supplements" / (x.get("name") or "")
                                                                       for x in kept]):
            bad.add(k)
            continue
        if f.exists() and f.suffix.lower() in (".pdf", ".docx"):
            if article is None:
                article = sources.article_grams(pdf if pdf.exists() else None)
            if sources.article_copy(f, article) or not article and sources.stamped_copy(f):
                bad.add(k)
                continue
        kept.append(s)
    return bad


def copy_unchecked(run_dir: str) -> str:
    """Why the text rule of `rejected_supplements` cannot check this run's PDF and Word supplements ("" when it can,
    or when there are none): "no source.pdf", or "too little article text" (a scan)."""
    from paperinspector import sources
    run = Path(run_dir)
    rep = json.loads((run / "report.json").read_text())
    if not any((run / "supplements" / (s.get("name") or "")).suffix.lower() in (".pdf", ".docx")
               and (run / "supplements" / (s.get("name") or "")).is_file() for s in (rep.get("sources") or [])[1:]):
        return ""
    if not (run / "source.pdf").exists():
        return "no source.pdf"
    return "" if sources.article_grams(run / "source.pdf") else "too little article text"


def _drop_supplements(rep: dict, bad: set[int]) -> None:
    """Remove the figures of rejected supplements, and the scan's findings on them, from a report (in place)."""
    def gone(fid: str) -> bool:
        return real_score.supplement_index(fid) in bad
    rep["figures"] = [f for f in rep["figures"] if not gone(f["id"])]
    rep["findings"] = [x for x in rep["findings"]
                       if not any(gone(l.get("figure") or l.get("panel") or "") for l in x.get("locations", []))]


def _repeated_files(figs: list, pdf: Path) -> list:
    """Main figures read from image files with identical pixels under two numbers, handled as sources.load now does
    (sources.repeated_files): the copy is marked (`sources.repeat_of`) and its saved panels are dropped, so the
    picture is examined once and pipeline._image_findings reports the repeat; the number source.pdf shows to be a
    packaging error is taken from the PDF, at the files' scale, and segmented."""
    from paperinspector import panels, pdfdoc, sources
    main = [f for f in figs if real_score.supplement_index(f.id) is None and not f.page]
    if len(main) < 2:
        return figs
    def printed() -> list:
        try:
            return pdfdoc.load(pdf).figures if pdf.exists() else []
        except Exception:                   # noqa: BLE001 - an unreadable PDF settles nothing
            return []
    kept, _ = sources.repeated_files(main, printed, has_pdf=pdf.exists())
    if len(kept) == len(main) and all(a is b for a, b in zip(kept, main)):
        return figs                     # (a repeat only marks its figure, which stays in the list)
    for f in kept:
        if f.page and not f.panels and sources.repeat_of(f) is None:
            panels.segment(f)
    i = next(k for k, f in enumerate(figs) if f is main[0])
    rest = [f for f in figs if not any(f is m for m in main)]
    return rest[:i] + kept + rest[i:]


def _main_from_pdf(pdf: Path, supplements: list) -> list:
    """The main figures cut from the article PDF, as sources.load and pipeline._analyse cut them when there are no
    figure files, with unique ids next to the saved supplement figures and their panels segmented."""
    from paperinspector import panels, pdfdoc, sources
    main = pdfdoc.load(pdf).figures
    sources._unique_ids(main + supplements)
    for f in main:
        panels.segment(f)
    return main


def _saved_figures(run: Path, rep: dict, main: bool = True, supplements: bool = True) -> list:
    """The figures a run saved (main ones, supplement ones or both), with their saved panels (one region saved twice
    counts once), typed again with the current classifier under --retype."""
    import cv2

    from paperinspector import panels
    from paperinspector.models import Box, Figure, Panel
    retype = os.environ.get("REAL_RESCAN_RETYPE") == "1"
    figs = []
    for f in rep["figures"]:
        if not (supplements if real_score.supplement_index(f["id"]) is not None else main):
            continue
        img = cv2.imread(str(run / "figures" / f"{Path(f['id']).name}.png"))
        if img is None:
            continue
        fig = Figure(f["id"], f.get("label", ""), f.get("page", 0), Box(*f["page_box"]), f.get("caption", ""), img)
        line_art = retype and panels.stats(img)["flat_light"] > 0.75
        same = panels.distinct([p["box"] for p in f["panels"]])     # one region saved twice is one panel
        for p in (f["panels"][i] for i in same):
            x, y, w, h = (int(v) for v in p["box"])
            crop = img[y:y + h, x:x + w]
            if crop.size:
                kind, rescued = panels.classify_detail(crop, line_art) if retype else \
                    (p.get("kind", "other"), bool(p.get("rescued")))
                fig.panels.append(Panel(p["id"], f["id"], Box(*p["box"]), kind, crop,
                                        panels.load_mask(run / "masks", p["id"], crop.shape), rescued=rescued))
        figs.append(fig)
    return figs


def rescan_detail(run_dir: str, main_from_pdf: bool = False) -> tuple[list, int, str, int]:
    """[[check, severity, relation, figures, title, innocent reason, screening evidence (screening.features, or
    None)]] for the integrity image findings, the content
    score, how the main figures were read ("PDF-cut" or "files"; "recut failed" when --main-from-pdf could not cut
    them again, and the saved figures were used), and how many main figures were analysed."""
    from paperinspector import imgchecks, pipeline, screening
    from paperinspector.models import Paper, risk_score
    run = Path(run_dir)
    rep = json.loads((run / "report.json").read_text())
    bad = rejected_supplements(run, rep)
    if bad:
        _drop_supplements(rep, bad)
    recut = main_from_pdf and (run / "source.pdf").exists()
    failed = False
    if recut:
        figs = _saved_figures(run, rep, main=False)
        try:
            figs = _main_from_pdf(run / "source.pdf", figs) + figs
        except Exception:                   # noqa: BLE001 - one broken PDF must not stop the whole rescan
            recut, failed = False, True
    if not recut:
        figs = _repeated_files(_saved_figures(run, rep), run / "source.pdf")
    source = "PDF-cut" if recut else "recut failed" if failed else real_score.figure_source(rep["figures"])
    n_main = sum(real_score.supplement_index(f.id) is None for f in figs)
    ev = Path(tempfile.mkdtemp())
    try:
        fs = pipeline._image_findings(Paper(source="paper", figures=figs), ev, lambda *a, **k: None)
        fs += imgchecks.check(Paper(source="paper", figures=figs), ev, fs, None)
        imgchecks.label_bik(fs)
        pipeline._cap_rescued(fs, [pn for f in figs for pn in f.panels])
    finally:
        shutil.rmtree(ev, ignore_errors=True)
    out = [[f.check, f.severity, (f.data or {}).get("relation", ""),
            sorted({l.figure for l in f.locations if l.figure}), f.title, real_score.innocent_reason(f.check, f.data),
            screening.features(f)]
           for f in fs if f.check.startswith("image.") and f.kind == "integrity"]
    # findings this rescan does not redo; one picture placed twice is redone when the figures were cut again
    kept = [x for x in rep["findings"] if not x["check"].startswith("record.")
            and (x["check"] not in REDONE
                 or not recut and (x.get("data") or {}).get("relation") == "same-embedded-image")]
    score = risk_score(kept + [{"check": f.check, "severity": f.severity, "confidence": f.confidence} for f in fs])
    return out, score, source, n_main


def rescan(run_dir: str, main_from_pdf: bool = False) -> tuple[list, int]:
    """The image findings and content score of `rescan_detail`."""
    out, score, _, _ = rescan_detail(run_dir, main_from_pdf)
    return out, score


def report(res: dict, scores: dict, groups: dict, truth: dict, split: str, sources: dict | None = None,
           notes: list = ()) -> None:
    hit = n = chance = nc = 0
    by_type: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    load: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    sc: dict[str, list[int]] = defaultdict(list)
    for doi, fs in res.items():
        t = truth.get(doi) or {}
        if t.get("split", "all") != split:
            continue
        if t.get("image"):
            ok = real_score.hit(fs, t["image"], "medium+")
            hit, n = hit + ok, n + 1
            for ty in t.get("types") or []:
                by_type[ty][0] += ok
                by_type[ty][1] += 1
            sc["image retraction"].append(scores[doi])
            continue
        g = "control" if groups[doi] == "control" else "non-image retraction"
        strong = [f for f in fs if f[1] in ("critical", "high")]
        load[g][0] += bool(strong)
        load[g][1] += 1
        load[g][2] += len(strong)
        sc[g].append(scores[doi])
        case = truth.get(t.get("control_for") or "") or {}
        if case.get("image"):
            chance += real_score.hit(fs, case["image"], "medium+")
            nc += 1
    print(f"\n== {split}\nimage retractions: the named figure was flagged in {hit}/{n}")
    if nc:
        print(f"  chance level: {chance}/{nc} controls are flagged on the figures their matched retraction names")
    for ty, (h, m) in sorted(by_type.items()):
        print(f"  {ty}: {h}/{m}")
    for g, (k, m, s) in sorted(load.items()):
        print(f"{g}: {k}/{m} papers with a high/critical image flag ({s} findings)")
    for g, v in sorted(sc.items()):
        v = sorted(v)
        print(f"score ({g}, without the retraction notice): median {v[len(v) // 2]}, "
              f"{sum(x >= 40 for x in v)}/{len(v)} at 40 or more")
    for line in real_score.rule_lines(res, truth, groups, split, sources, notes):
        print(line)


def _recut_plan(rows: list, saved: dict, truth: dict, mode: str, home: Path) -> set[str]:
    """DOIs whose main figures are cut again from their source.pdf under --main-from-pdf `mode`."""
    if mode == "never":
        return set()
    out = set()
    for r in rows:
        if not (home / "runs" / r["run"] / "source.pdf").exists():
            continue
        cut = saved[r["doi"]] == "PDF-cut"
        case = (truth.get(r["doi"]) or {}).get("control_for") or ""
        if mode == "always" or cut or mode == "matched" and r["group"] == "control" and saved.get(case) == "PDF-cut":
            out.add(r["doi"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True, help="the output of real_cases.py")
    ap.add_argument("--home", required=True, help="the PAPERINSPECTOR_HOME that run used")
    ap.add_argument("--truth", default=str(Path(__file__).with_name("real_cases_truth.json")))
    ap.add_argument("--split", default="", help="only papers of this split (dev, held-out)")
    ap.add_argument("--out", help="also write the findings and scores here (JSON)")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--retype", action="store_true", help="type every panel again with the current classifier")
    ap.add_argument("--main-from-pdf", choices=MAIN_FROM_PDF, default="never",
                    help="cut the main figures again from each run's source.pdf (see the module docstring)")
    ap.add_argument("--scored", help="score this earlier --out file instead of rescanning; a file whose findings "
                    "have five elements (written before the innocent reason existed) is scored under medium+ and "
                    "high+ only, and strict and the headline show as unavailable")
    a = ap.parse_args()
    if a.retype:
        os.environ["REAL_RESCAN_RETYPE"] = "1"         # read by the worker processes
    truth = {k: v for k, v in json.loads(Path(a.truth).read_text()).items() if isinstance(v, dict)}
    rows = [r for r in json.loads(Path(a.cases).read_text()) if "run" in r]
    if a.split:
        rows = [r for r in rows if (truth.get(r["doi"]) or {}).get("split", "all") == a.split]
    home = Path(a.home)
    saved = {r["doi"]: real_score.figure_source(json.loads((home / "runs" / r["run"] / "report.json").read_text())
                                                ["figures"]) for r in rows}
    if a.scored:
        old = json.loads(Path(a.scored).read_text())
        rows = [r for r in rows if r["doi"] in old["findings"]]
        res = {r["doi"]: old["findings"][r["doi"]] for r in rows}
        scores = {r["doi"]: old["scores"][r["doi"]] for r in rows}
        sources = {r["doi"]: (old.get("sources") or saved)[r["doi"]] for r in rows}
        a.main_from_pdf, recut = old.get("main_from_pdf", "never"), set(old.get("recut") or [])
        empty = set(old.get("recut_without_figures") or [])
        failed = set(old.get("recut_failed") or [])
        unchecked = {d: w for d, w in (old.get("copy_unchecked") or {}).items() if d in res}
    else:
        recut = _recut_plan(rows, saved, truth, a.main_from_pdf, home)
        res, scores, sources, empty, failed, unchecked = {}, {}, {}, set(), set(), {}
        with ProcessPoolExecutor(a.jobs) as ex:
            dirs = [str(home / "runs" / r["run"]) for r in rows]
            jobs = ex.map(rescan_detail, dirs, [r["doi"] in recut for r in rows])
            for r, (out, score, source, n_main) in zip(rows, jobs):
                if source == "recut failed":            # scored with its saved figures
                    failed.add(r["doi"])
                    source = saved[r["doi"]]
                res[r["doi"]], scores[r["doi"]], sources[r["doi"]] = out, score, source
                if r["doi"] in recut and not n_main and r["doi"] not in failed:
                    empty.add(r["doi"])
            for r, why in zip(rows, ex.map(copy_unchecked, dirs)):
                if why:
                    unchecked[r["doi"]] = why
    if a.out:
        Path(a.out).write_text(json.dumps({"findings": res, "scores": scores, "sources": sources,
                                           "main_from_pdf": a.main_from_pdf, "recut": sorted(recut),
                                           "recut_without_figures": sorted(empty), "recut_failed": sorted(failed),
                                           "copy_unchecked": unchecked}))
    groups = {r["doi"]: r["group"] for r in rows}
    notes = []
    if unchecked:
        by = defaultdict(list)
        for d, why in sorted(unchecked.items()):
            by[f"{groups[d]}, {why}"].append(d)
        notes.append(f"supplement copies: the text rule could not check the PDF and Word supplements of "
                     f"{len(unchecked)} papers (only the retraction-stamp fallback ran): "
                     + "; ".join(f"{k} {len(v)}: {', '.join(v)}" for k, v in sorted(by.items())))
    if a.main_from_pdf != "never":
        changed = [d for d in res if sources[d] != saved[d]]
        by = defaultdict(int)
        for d in changed:
            by[f"{groups[d]} {saved[d]} -> {sources[d]}"] += 1
        how = " (" + ", ".join(f"{k}: {v}" for k, v in sorted(by.items())) + ")" if by else ""
        notes.append(f"--main-from-pdf {a.main_from_pdf}: main figures cut again from source.pdf in {len(recut)} "
                     f"papers; {len(changed)} changed source{how}")
        if empty:
            notes.append(f"{len(empty)} of them got no main figure from their PDF (no placed picture): "
                         + ", ".join(sorted(empty)))
        if failed:
            notes.append(f"recut failed for {len(failed)} of them, scored with their saved figures: "
                         + ", ".join(sorted(failed)))
        if a.main_from_pdf == "matched":
            notes.append("chance level is source-matched: the controls of PDF-cut retractions were cut from their own "
                          "PDF when they have one")
    for split in sorted({(truth.get(d) or {}).get("split", "all") for d in res}):
        report(res, scores, groups, truth, split, sources, notes)


if __name__ == "__main__":
    main()
