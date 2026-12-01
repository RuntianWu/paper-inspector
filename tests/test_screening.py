"""Paper-level screening score (screening.py): which findings are evidence, how much each weighs, and where the score
shows up (the report, the batch CSV); and how a match with the paper's own raw-image supplement is reported
(pipeline._mark_raw_supplement), which screening then reads as no evidence."""
import json

import numpy as np

from paperinspector import exports, pipeline, screening, synth
from paperinspector.models import Box, Figure, Finding, Location, Paper, Panel


def f(check="image.duplicate", severity="high", figures=("F1", "F2"), title="F1.a and F2.b appear to show the same image",
      **data):
    return {"check": check, "severity": severity, "title": title, "kind": "integrity", "data": data,
            "locations": [{"figure": x, "panel": f"{x}.a"} for x in figures]}


def pair(a, b, severity="high", **data):
    """A match between panels a and b (ids like "F2.c"), as a report dict."""
    return {"check": "image.duplicate", "severity": severity, "title": f"{a} and {b} appear to show the same image",
            "kind": "integrity", "data": data,
            "locations": [{"figure": p.split(".")[0], "panel": p} for p in (a, b)]}


def test_each_kind_of_finding_gets_its_evidence_class():
    assert screening.features(f())["class"] == "across"
    assert screening.features(f(figures=("F1", "F1")))["class"] == "within"
    assert screening.features(f(mirrored=True, inliers=40))["class"] == "transformed"
    assert screening.features(f(rotation=90.0, inliers=40))["class"] == "transformed"
    assert screening.features(f(scale=1.3, inliers=40))["class"] == "transformed"
    assert screening.features(f("image.clone", figures=("F3",), title="F3.a: a region appears twice inside the image",
                                blocks=20))["class"] == "clone"
    assert screening.features(f("image.clone", figures=("F3",), relation="mirrored-clone", noise_confirmed=True,
                                title="F3.a: a region appears twice inside the image, mirrored left to right"))[
        "class"] == "transformed"
    assert screening.features(f(relation="band-row"))["class"] == "band-row"
    assert screening.features(f("image.duplicate_chart", severity="medium"))["class"] == "identical"


def test_findings_with_an_innocent_reason_or_weak_kinds_give_no_evidence():
    for d in ({"lookalike": "text"}, {"lookalike": "printed"}, {"magnified_view": True}, {"rescued_panel": True},
              {"relation": "channel-merge"}, {"relation": "repeated-file", "lookalike": "repeated-file"}):
        assert screening.features(f(**d)) is None, d
    assert screening.features(f("image.clone", relation="mirrored-clone", noise_confirmed=False)) is None
    assert screening.features(f("image.splice", severity="medium")) is None
    assert screening.features(f(severity="low")) is None
    assert screening.features({**f(), "kind": "quality"}) is None
    assert screening.features(f("data.duplicate_columns")) is None
    # a figure file served twice that the PDF does print twice is evidence
    assert screening.features(f(relation="repeated-file", printed_twice=True))["class"] == "across"


def test_weights_follow_how_telling_the_evidence_was_on_the_audits():
    w = lambda **k: screening.weight(screening.features(f(**k)))   # noqa: E731
    assert w(mirrored=True, inliers=60) == 3.0
    assert w(mirrored=True, inliers=60, severity="critical") == 4.0
    assert w(mirrored=True, inliers=10) == 1.0                  # few keypoints: often a drawn symmetric shape
    assert w(mirrored=True, inliers=10, severity="critical") == 1.0
    clone = lambda b: screening.weight(screening.features(f("image.clone", figures=("F3",), blocks=b,  # noqa: E731
                                                            title="F3.a: a region appears twice inside the image")))
    assert clone(30) == 1.0 and clone(8) == 0.5
    assert w() == 3.0 and w(figures=("F1", "F1")) == 1.0


def test_the_score_rests_on_independent_evidence_and_sets_a_level():
    assert screening.score([]) == {"score": 0.0, "level": "none", "evidence": []}
    one = screening.features(f(mirrored=True, inliers=60, severity="critical"))
    assert screening.score([one])["level"] == "strong"
    same_pair = [one, screening.features(f(mirrored=True, inliers=60))]            # same figures: counted once
    assert screening.score(same_pair)["score"] == 4.0
    other = screening.features(f(figures=("F3", "F4")))
    assert screening.score([one, other])["score"] == 4.0 + 0.5 * 3.0
    weak = [screening.features(f("image.clone", figures=(x,), blocks=5)) for x in ("F1", "F2", "F3", "F4")]
    assert screening.score(weak)["level"] == "none"           # many weak repeats inside pictures stay weak
    within = screening.features(f(figures=("F5", "F5")))
    assert screening.score([within, other])["level"] == "some"


def test_a_scan_reports_its_screening_score_and_the_batch_table_carries_it(tmp_path):
    pdf = tmp_path / "demo.pdf"
    synth.to_pdf_file(synth.demo_paper(), pdf)
    r = pipeline.scan(pdf)
    sc = r["screening"]
    assert set(sc) == {"score", "level", "evidence"} and sc["level"] in ("none", "some", "strong")
    assert sc["score"] > 0, "the demo paper's planted copies are evidence"
    assert sc == screening.paper(r["findings"]), "the report dicts give the same score as the findings"
    csv = exports.batch_csv([{"input": "demo", "status": "done", "run": r["id"], "score": r["score"]}],
                            pipeline.RUNS).decode("utf-8-sig")
    head, row = csv.splitlines()[:2]
    cols = head.split(",")
    assert "screening" in cols and "screening_level" in cols
    assert row.split(",")[cols.index("screening_level")] == sc["level"]
    json.dumps(r)


def test_one_picture_matched_in_several_figures_is_one_piece_of_evidence():
    """A template (or one picture) matched in three figures gives three pairs; they share panels, so they are one
    piece, as a copy shown twice is.  Pairs that share no panel and no set of figures stay independent."""
    ev = lambda *ps: [screening.features(x) for x in ps]   # noqa: E731
    template = ev(pair("F1.a", "F2.a"), pair("F1.a", "F3.a"), pair("F2.a", "F3.a"))
    assert all(x["panels"] for x in template)
    assert screening.score(template) == {"score": 3.0, "level": "some", "evidence": [
        {"class": "across", "severity": "high", "figures": ["F1", "F2"]}]}
    two = ev(pair("F1.a", "F2.a"), pair("F3.b", "F4.b"))
    assert screening.score(two)["score"] == 4.5 and screening.score(two)["level"] == "strong"
    chain = ev(pair("F1.a", "F2.a"), pair("F2.a", "F3.b"), pair("F3.b", "F4.c"), pair("F5.d", "F6.d"))
    assert screening.score(chain)["score"] == 4.5             # the chain F1-F2-F3-F4 counts once
    # the same set of figures is still one piece, panels or not
    assert screening.score(ev(pair("F1.a", "F2.a"), pair("F1.b", "F2.b")))["score"] == 3.0
    nopanel = [{**x, "panels": []} for x in ev(pair("F1.a", "F2.a"), pair("F3.b", "F4.b"))]
    assert screening.score(nopanel)["score"] == 4.5


def test_a_mirrored_copy_turned_a_quarter_turn_weighs_as_a_copy_inside_one_figure():
    """Square layouts (well plates, grids) align with their own transpose: mirrored and turned 90 degrees."""
    w = lambda **k: screening.weight(screening.features(f(**k)))   # noqa: E731
    for rot in (90.0, -90.0, 88.0, 270.0):
        x = screening.features(f(mirrored=True, rotation=rot, inliers=60))
        assert x["class"] == "transformed" and x["transpose"], rot
        assert w(mirrored=True, rotation=rot, inliers=60, severity="critical") == screening.WEIGHT["within"]
    assert screening.score([screening.features(f(mirrored=True, rotation=90.0, inliers=60,
                                                 severity="critical"))])["level"] == "none"
    # not a transpose: a plain quarter turn, a mirror alone, a mirror turned upside down, a mirror turned 85 degrees
    for k in ({"rotation": 90.0}, {"mirrored": True}, {"mirrored": True, "rotation": 180.0},
              {"mirrored": True, "rotation": 85.0}):
        assert not screening.features(f(inliers=60, **k))["transpose"], k
        assert w(inliers=60, severity="critical", **k) == 4.0, k


def _raw_case(label="S2 Raw images: image 1"):
    figs = [Figure("F7", "Fig 7", 1, Box(0, 0, 1, 1)), Figure("S1", "S1 Fig", 0, Box(0, 0, 1, 1)),
            Figure("S2-img1", label, 0, Box(0, 0, 1, 1)), Figure("S2-img2", label.replace("1", "2"), 0, Box(0, 0, 1, 1))]

    def dup(a, b, sev="high", **data):
        return Finding("image.duplicate", sev, f"{a} and {b} appear to show the same image", "Detail.", 0.8,
                       [Location(figure=p.rsplit(".", 1)[0], panel=p) for p in (a, b)],
                       data={"inliers": 80, "ncc_texture": 0.9, **data})
    fs = {"main-raw": dup("F7.a", "S2-img1.a"), "critical": dup("S1.b", "S2-img2.c", "critical", mirrored=True),
          "raw-raw": dup("S2-img1.a", "S2-img2.a"), "main-main": dup("F7.a", "F7.b"),
          "main-supp": dup("F7.a", "S1.a"), "text": dup("F7.c", "S2-img1.b", "medium", lookalike="text"),
          "inside-raw": Finding("image.clone", "high", "S2-img1.a: a region appears twice inside the image", "Detail.",
                                0.8, [Location(figure="S2-img1", panel="S2-img1.a")], data={"blocks": 20})}
    pipeline._mark_raw_supplement(list(fs.values()), figs)
    return fs


def test_a_match_with_the_papers_raw_image_supplement_is_kept_at_medium_with_the_reason():
    fs = _raw_case()
    for k in ("main-raw", "critical"):
        x = fs[k]
        assert x.severity == "medium" and x.data["lookalike"] == pipeline.RAW_SUPPLEMENT, k
        assert "raw images" in x.detail and x.data["inliers"] == 80
        assert screening.innocent(x.data) and screening.features(x) is None
    # the raw file's own repeats, matches between other figures and findings that carry a reason are left alone
    assert fs["raw-raw"].severity == "high" and "lookalike" not in fs["raw-raw"].data
    assert fs["main-main"].severity == "high" and fs["main-supp"].severity == "high"
    assert fs["inside-raw"].severity == "high" and "lookalike" not in fs["inside-raw"].data
    assert fs["text"].data["lookalike"] == "text" and fs["text"].detail == "Detail."
    for label in ("S2 Uncropped blots: image 1", "S2 Full-length gels: image 1", "S2 Original images: image 1",
                  "S2 File. Unprocessed western blots: image 1"):
        assert _raw_case(label)["main-raw"].data.get("lookalike") == pipeline.RAW_SUPPLEMENT, label
    for label in ("S2 Fig: image 1", "S2 Table: image 1", "S2 Drawn images: image 1"):
        assert _raw_case(label)["main-raw"].severity == "high", label


def test_a_main_figure_whose_label_says_original_is_no_raw_supplement():
    figs = [Figure("F1", "Fig 1 Original images", 1, Box(0, 0, 1, 1)), Figure("F2", "Fig 2", 1, Box(0, 0, 1, 1))]
    x = Finding("image.duplicate", "high", "F1.a and F2.a appear to show the same image", "", 0.8,
                [Location(figure="F1", panel="F1.a"), Location(figure="F2", panel="F2.a")], data={})
    pipeline._mark_raw_supplement([x], figs)
    assert x.severity == "high" and not x.data


def test_the_scan_marks_a_main_picture_shown_again_in_the_raw_image_supplement(tmp_path):
    img = synth.histology(np.random.default_rng(3))
    h, w = img.shape[:2]

    def run(label):
        main = Figure("F1", "Fig 1", 1, Box(0, 0, w, h), "", img.copy())
        main.panels.append(Panel("F1.a", "F1", Box(0, 0, w, h), "micrograph", img.copy()))
        raw = Figure("S3-img1", label, 0, Box(0, 0, w, h), "", img.copy())
        raw.panels.append(Panel("S3-img1.a", "S3-img1", Box(0, 0, w, h), "micrograph", img.copy()))
        fs = pipeline._image_findings(Paper(source="t", figures=[main, raw]), tmp_path, lambda *a, **k: None)
        return [x for x in fs if x.check == "image.duplicate"]
    plain = run("S3 Fig: image 1")
    assert plain and "lookalike" not in plain[0].data
    marked = run("S3 Raw images: image 1")
    assert len(marked) == len(plain) and marked[0].severity == "medium"
    assert marked[0].data["lookalike"] == pipeline.RAW_SUPPLEMENT and screening.paper(marked)["score"] == 0.0


def test_a_paper_whose_figures_were_not_examined_is_unchecked_never_none():
    """screening.paper with the run's coverage and panel count: 'unchecked' replaces 'none' only; the keys and the
    numeric score stay, and evidence that was found keeps its level."""
    for coverage, panels in (("metadata only", 0), ("text only", 0), ("full", 0)):
        sc = screening.paper([], coverage=coverage, panels=panels)
        assert sc == {"score": 0.0, "level": "unchecked", "evidence": []}
    assert screening.paper([], coverage="full", panels=3)["level"] == "none"
    assert screening.paper([])["level"] == "none", "without coverage the old result is unchanged"
    strong = [f(), f(figures=("F3", "F4"))]
    assert screening.paper(strong, coverage="text only", panels=0) == screening.paper(strong)


def _metadata_only_bundle(tmp_path):
    from paperinspector import fetch
    d = tmp_path / "bundle"
    (d / "supplements").mkdir(parents=True)
    meta = {"doi": "10.1234/closed", "title": "A closed paper", "references": [], "authors": [], "notices": [],
            "lookup_errors": []}
    b = fetch.Bundle(doi="10.1234/closed", dir=d, meta=meta)
    b.status = [{"source": "publisher page", "state": "failed", "message": "refused automated access"}]
    return b


def test_a_metadata_only_scan_is_unchecked_and_the_batch_table_says_what_was_examined(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "HOME", tmp_path)
    monkeypatch.setattr(pipeline, "RUNS", tmp_path / "runs")
    b = _metadata_only_bundle(tmp_path)
    monkeypatch.setattr(pipeline.fetch, "fetch", lambda doi, root, progress=None, **kw: b)
    meta_only = pipeline.scan_doi("10.1234/closed", online=False)
    assert meta_only["coverage"] == "metadata only" and meta_only["screening"]["level"] == "unchecked"
    assert set(meta_only["screening"]) == {"score", "level", "evidence"}
    pdf = tmp_path / "demo.pdf"
    synth.to_pdf_file(synth.demo_paper(), pdf)
    full = pipeline.scan(pdf)
    items = [{"input": "closed", "status": "done", "run": meta_only["id"], "score": meta_only["score"]},
             {"input": "demo", "status": "done", "run": full["id"], "score": full["score"]},
             {"input": "gone", "status": "error", "error": "no DOI found"}]
    import csv
    import io
    rows = list(csv.DictReader(io.StringIO(exports.batch_csv(items, pipeline.RUNS).decode("utf-8-sig"))))
    head = exports.BATCH_COLUMNS
    assert head[:11] == ["input", "doi", "status", "run", "title", "score", "screening", "screening_level", "serious",
                         "top_checks", "error"], "the earlier columns keep their places"
    assert head[11:] == ["coverage", "verdict", "figures", "panels", "unreachable"]
    closed, demo, gone = rows
    assert closed["coverage"] == "metadata only" and closed["screening_level"] == "unchecked"
    assert closed["verdict"].startswith("Not screened") and closed["figures"] == "0" and closed["panels"] == "0"
    assert closed["unreachable"] == "publisher page"
    assert demo["coverage"] == "full" and int(demo["figures"]) == len(full["figures"]) > 0
    assert int(demo["panels"]) == full["panels"] > 0 and demo["screening_level"] != "unchecked"
    assert gone["coverage"] == "" and gone["status"] == "error"
