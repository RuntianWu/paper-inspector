"""The real-paper benchmark's scoring (tools/real_score.py, real_rescan.py, real_eval.py): the three counting rules,
the innocent reason each finding carries, chance matching, the visibility and figure-source subsets, the supplements
a rescan leaves out, and the main figures cut again from a run's PDF."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import real_eval  # noqa: E402
import real_rescan  # noqa: E402
import real_score as rs  # noqa: E402
from paperinspector import pipeline, synth  # noqa: E402
from paperinspector.models import Box, Figure, Paper, Panel  # noqa: E402


def F(check="image.duplicate", sev="medium", figs=("F2",), why=""):
    return [check, sev, "", list(figs), "a finding", why]


# ------------------------------------------------------------------------------------------------ counting rules

@pytest.mark.parametrize("f, strict, medium, high", [
    (F(sev="critical"), True, True, True),
    (F(sev="high", why="plot"), True, True, True),          # a reason never lowers what the engine kept high
    (F(sev="medium"), True, True, False),
    (F(sev="medium", why="printed"), False, True, False),
    (F(sev="medium", why="magnified"), False, True, False),
    (F(sev="medium", why="unconfirmed-mirror"), False, True, False),
    (F(sev="medium", why="rescued"), False, True, False),
    (F("image.splice", "medium"), False, True, False),
    (F("image.flat", "medium"), False, True, False),
    (F("image.flat", "high"), True, True, True),
    (F(sev="low"), False, False, False),
    (F(sev="info"), False, False, False),
])
def test_each_rule_counts_its_own_findings(f, strict, medium, high):
    assert (rs.counts(f, "strict"), rs.counts(f, "medium+"), rs.counts(f, "high+")) == (strict, medium, high)


def test_five_element_findings_from_older_files_read_as_having_no_reason():
    old = F(sev="medium")[:5]
    assert rs.why(old) == "" and rs.counts(old, "strict") and rs.counts(old, "medium+")
    assert not rs.counts(["image.splice", "medium", "", ["F1"], "t"], "strict")
    # ... which is why rule_lines does not print strict for them (test_a_five_element_file_has_no_strict_line)


def test_a_hit_must_touch_a_named_figure():
    fs = [F(sev="high", figs=["F3", "S1-F2"]), F(sev="medium", figs=["P4.1"])]
    assert rs.hit(fs, ["3"], "high+") and not rs.hit(fs, ["2"], "high+")     # a supplement's F2 is not Figure 2
    assert not rs.hit(fs, ["4"], "medium+")                                   # an unnumbered figure names nothing
    assert rs.fig_numbers(["1_F2", "FS1", "F10-2", "S1-F3", "P3.1"]) == {"2", "S1", "10"}


def test_innocent_reasons_are_read_from_the_finding_data():
    assert rs.innocent_reason("image.duplicate", {"lookalike": "plot"}) == "plot"
    assert rs.innocent_reason("image.clone", {"lookalike": "periodic"}) == "periodic"
    assert rs.innocent_reason("image.duplicate", {"magnified_view": True}) == "magnified"
    assert rs.innocent_reason("image.clone", {"relation": "mirrored-clone", "noise_confirmed": False}) == \
        "unconfirmed-mirror"
    assert rs.innocent_reason("image.clone", {"relation": "mirrored-clone", "noise_confirmed": True}) == ""
    assert rs.innocent_reason("image.duplicate", {"lookalike": "printed", "rescued_panel": True}) == "printed,rescued"
    assert rs.innocent_reason("image.duplicate", {"lookalike": "repeated-file"}) == "repeated-file"   # sources.py
    assert not rs.counts(F(sev="medium", why="repeated-file"), "strict")
    assert rs.innocent_reason("image.duplicate", {"ncc_texture": 0.4, "scale": 1.5}) == ""
    assert rs.innocent_reason("image.duplicate", None) == ""


def _scan_pair(tmp_path, a, b):
    h, w = max(a.shape[0], b.shape[0]), a.shape[1] + b.shape[1] + 20
    canvas = np.full((h, w, 3), 255, np.uint8)
    canvas[:a.shape[0], :a.shape[1]] = a
    canvas[:b.shape[0], a.shape[1] + 20:] = b
    fig = Figure("F1", "Figure 1", 1, Box(0, 0, w, h), "", canvas)
    fig.panels += [Panel("F1.a", "F1", Box(0, 0, a.shape[1], a.shape[0]), "micrograph", a.copy()),
                   Panel("F1.b", "F1", Box(a.shape[1] + 20, 0, b.shape[1], b.shape[0]), "micrograph", b.copy())]
    fs = pipeline._image_findings(Paper(source="t", figures=[fig]), tmp_path, lambda *a, **k: None)
    return [f for f in fs if f.check == "image.duplicate"]


def test_the_scan_marks_a_magnified_view_in_its_data(tmp_path, monkeypatch):
    monkeypatch.setattr("paperinspector.imgutil.ocr_mask", lambda img: None)
    a = synth.fluorescence(np.random.default_rng(3), 320, 320)
    zoom = cv2.resize(a[40:200, 60:220], (288, 288), interpolation=cv2.INTER_CUBIC)
    fs = _scan_pair(tmp_path, a, zoom)
    assert len(fs) == 1 and fs[0].severity == "medium" and fs[0].data["magnified_view"] is True
    assert rs.innocent_reason(fs[0].check, fs[0].data) == "magnified"
    same = _scan_pair(tmp_path, a, a.copy())
    assert len(same) == 1 and same[0].severity in ("high", "critical") and "magnified_view" not in same[0].data


# ------------------------------------------------------------------------------------------------ chance and subsets

TRUTH = {
    "r1": {"image": ["2"], "split": "dev", "visible": "within"},
    "r2": {"image": ["1"], "split": "dev", "visible": "cross"},
    "r3": {"image": ["3"], "split": "dev"},                                  # no label yet
    "c1": {"split": "dev", "control_for": "r1"},
    "c2": {"split": "dev", "control_for": "r2"},
    "c3": {"split": "dev", "control_for": "r3"},
    "n1": {"split": "dev"},                                                  # a non-image retraction
    "h1": {"image": ["1"], "split": "held-out", "visible": "within"},
}
GROUPS = {"r1": "retracted", "r2": "retracted", "r3": "retracted", "c1": "control", "c2": "control",
          "c3": "control", "n1": "retracted", "h1": "retracted"}
RES = {
    "r1": [F(sev="medium", figs=["F2"])],                         # strict, medium+
    "r2": [F(sev="medium", figs=["F1"], why="plot")],             # medium+ only
    "r3": [F(sev="high", figs=["F1"])],                           # not the named figure: no hit
    "c1": [F("image.splice", "medium", figs=["F2"])],             # medium+ chance only
    "c2": [F(sev="critical", figs=["F1"])],                       # chance under every rule
    "c3": [F(sev="high", figs=["F3"])],
    "n1": [F(sev="high", figs=["F1"])],
    "h1": [F(sev="high", figs=["F1"])],
}
SOURCES = {"r1": "PDF-cut", "r2": "files", "r3": "PDF-cut", "c1": "files", "c2": "files", "c3": "PDF-cut"}


def test_controls_are_scored_on_their_matched_retractions_figures_under_each_rule():
    t = rs.tally(RES, TRUTH, GROUPS, "dev", SOURCES)
    a = t["all"]
    assert (a["n"], a["c"]) == (3, 3)
    assert dict(a["hits"]) == {"strict": 1, "medium+": 2, "high+": 0}
    assert dict(a["chance"]) == {"strict": 2, "medium+": 3, "high+": 2}
    assert t["_old"] == 0 and t["_reasons"] == {"image retractions": {"plot": 1}}


def test_subsets_follow_the_visible_label_and_the_matched_retraction():
    t = rs.tally(RES, TRUTH, GROUPS, "dev", SOURCES)
    w, c, u = t["visible=within"], t["visible=cross"], t["visible=unlabelled"]
    assert (w["n"], w["c"], w["hits"]["strict"], w["chance"]["strict"], w["chance"]["medium+"]) == (1, 1, 1, 0, 1)
    assert (c["n"], c["c"], c["hits"]["strict"], c["hits"]["medium+"], c["chance"]["high+"]) == (1, 1, 0, 1, 1)
    assert (u["n"], u["c"], u["hits"]["high+"], u["chance"]["high+"]) == (1, 1, 0, 1)
    assert "visible=none" not in t


def test_source_subsets_group_controls_by_their_retractions_source():
    t = rs.tally(RES, TRUTH, GROUPS, "dev", SOURCES)
    cut, files = t["source=PDF-cut"], t["source=files"]
    assert (cut["n"], cut["c"], dict(cut["own"])) == (2, 2, {"files": 1, "PDF-cut": 1})
    assert (files["n"], files["c"], dict(files["own"])) == (1, 1, {"files": 1})
    assert cut["chance"]["medium+"] == 2 and files["chance"]["strict"] == 1


def test_the_rule_lines_name_every_rule_and_the_headline():
    out = "\n".join(rs.rule_lines(RES, TRUTH, GROUPS, "dev", SOURCES, ["a note"]))
    assert "strict   1/3, chance 2/3" in out and "medium+  2/3, chance 3/3" in out and "high+    0/3, chance 2/3" in out
    assert "a note" in out and "unavailable" not in out and "without the innocent-reason element" not in out
    assert "headline (strict, visible=within): 1/1 against chance 0/1" in out
    assert "| strict       | medium+      | high+" in out
    plain = {k: dict(v, visible="") for k, v in TRUTH.items()}
    assert "headline (strict, all papers" in "\n".join(rs.rule_lines(RES, plain, GROUPS, "dev", SOURCES))


def test_a_five_element_file_has_no_strict_line():
    """Review probe: re-scoring a five-element file printed a strict line and headline that read every medium
    finding as having no innocent reason.  Strict and the headline are now unavailable; medium+ and high+ stay."""
    old = {d: [f[:5] for f in fs] for d, fs in RES.items()}
    old["r1"] = [F(sev="medium", figs=["F2"])]                    # one paper written with reasons is not enough
    old["h1"] = RES["h1"]                                         # another split is judged on its own findings
    lines = rs.rule_lines(old, TRUTH, GROUPS, "dev", SOURCES)
    out = "\n".join(lines)
    need = "strict: needs findings with innocent reasons (a 6-element file)"
    assert lines[1] == f"  strict   unavailable: 6 papers have findings without the innocent-reason element; {need}"
    assert "medium+  2/3, chance 3/3" in out and "high+    0/3, chance 2/3" in out
    assert "strict   1/3" not in out and "| strict" not in out and "| medium+      | high+" in out
    assert f"headline (strict, visible=within): unavailable; {need}" in out
    plain = {k: dict(v, visible="") for k, v in TRUTH.items()}
    assert "headline (strict, all papers: no \"visible\" labels in the truth file): unavailable" in \
        "\n".join(rs.rule_lines(old, plain, GROUPS, "dev", SOURCES))
    assert "unavailable" not in "\n".join(rs.rule_lines(old, TRUTH, GROUPS, "held-out", SOURCES))  # 6 elements
    assert "needs findings with innocent reasons (newer reports)" in \
        "\n".join(rs.rule_lines(old, TRUTH, GROUPS, "dev", SOURCES, needs="newer reports"))


def test_figure_source_and_supplement_ids():
    assert rs.figure_source([{"id": "F1", "page": 3}, {"id": "S1", "page": 0}]) == "PDF-cut"
    assert rs.figure_source([{"id": "F1", "page": 0}, {"id": "S1-F1", "page": 2}, {"id": "S2", "page": 0}]) == "files"
    assert rs.figure_source([]) == "files" and rs.figure_source([{"id": "S1", "page": 4}]) == "files"


@pytest.mark.parametrize("pages, source", [
    ([0, 0, 0, 0, 7], "files"),        # review probe: one repeated figure file replaced by its PDF cut, the rest files
    ([3, 0], "files"),                 # half is not a majority
    ([3, 4, 0], "PDF-cut"),
    ([2, 3, 4, 5], "PDF-cut"),
    ([0, 0], "files"),
])
def test_figure_source_follows_the_majority_of_main_figures(pages, source):
    figs = [{"id": f"F{k + 1}", "page": p} for k, p in enumerate(pages)] + [{"id": "S1-F1", "page": 9},
                                                                             {"id": "S2", "page": 9}]
    assert rs.figure_source(figs) == source
    assert [rs.supplement_index(x) for x in ("S2", "S2.a", "S12-F3.b", "S3a-F1", "S3ab", "F2", "FS1", "P3.1")] == \
        [2, 2, 12, 3, 3, None, None, None]


# ------------------------------------------------------------------------------------------------ run folders

def _panel_png(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


def _saved_figure(run: Path, fid: str, imgs: list, page: int = 0) -> dict:
    """A figure saved by a scan: its png and its panel boxes, side by side."""
    h = max(i.shape[0] for i in imgs)
    w = sum(i.shape[1] for i in imgs) + 20 * (len(imgs) - 1)
    canvas = np.full((h, w, 3), 255, np.uint8)
    pans, x = [], 0
    for k, i in enumerate(imgs):
        canvas[:i.shape[0], x:x + i.shape[1]] = i
        pans.append({"id": f"{fid}.{'abcd'[k]}", "box": [x, 0, i.shape[1], i.shape[0]], "kind": "micrograph"})
        x += i.shape[1] + 20
    _panel_png(run / "figures" / f"{fid}.png", canvas)
    return {"id": fid, "label": fid, "page": page, "page_box": [0, 0, w, h], "caption": "", "dpi": 0, "panels": pans}


def test_rejected_supplements_follow_the_fetch_and_number_archives_as_one(tmp_path):
    run = tmp_path
    (run / "supplements").mkdir()
    (run / "source.pdf").write_bytes(b"%PDF-1.4 the article")
    (run / "supplements" / "copy.pdf").write_bytes(b"%PDF-1.4 the article")
    (run / "supplements" / "s1.zip").write_bytes(b"zip")
    (run / "supplements" / "s2.png").write_bytes(b"png two")
    rep = {"sources": [
        {"name": "paper.pdf", "label": "Article", "kind": "article", "origin": "open access"},
        {"name": "s1.zip", "label": "Supplementary Data", "kind": "archive", "origin": "PMC"},          # S1
        {"name": "a.png", "label": "Supplementary Data / a.png", "kind": "image", "origin": "PMC"},    # its member
        {"name": "b.png", "label": "Supplementary Data / b.png", "kind": "image", "origin": "PMC"},    # its member
        {"name": "s2.png", "label": "Supplementary Figure 2", "kind": "image", "origin": "PMC"},       # S2
        {"name": "copy.pdf", "label": "Download PDF", "kind": "pdf", "origin": "PMC"},                # S3: the PDF
        {"name": "ar-g001.jpg", "label": "Figure 1", "kind": "image", "origin": "publisher page"},     # S4
        {"name": "s5.png", "label": "Supplementary Figure 2 (PNG 20 kb)", "kind": "image",
         "origin": "publisher page"},                                                                 # S5: S2 again
        {"name": "s6.docx", "label": "Supplementary Table 1", "kind": "document", "origin": "publisher page"},  # S6
    ]}
    assert real_rescan.rejected_supplements(run, rep) == {3, 4, 5}
    rep.update(figures=[{"id": i} for i in ("F1", "S1a", "S1b-F1", "S2", "S3-F1", "S4", "S5", "S6-img1")],
               findings=[{"check": "image.duplicate", "locations": [{"figure": "F1", "panel": "F1.a"},
                                                                      {"figure": "S3-F1", "panel": "S3-F1.a"}]},
                         {"check": "image.flat", "locations": [{"panel": "S5.a"}]},
                         {"check": "image.flat", "locations": [{"figure": "S1a", "panel": "S1a.a"}]}])
    real_rescan._drop_supplements(rep, {3, 4, 5})
    assert [f["id"] for f in rep["figures"]] == ["F1", "S1a", "S1b-F1", "S2", "S6-img1"]
    assert [f["locations"][0].get("figure") for f in rep["findings"]] == ["S1a"]


def _pdf_run(run: Path, rng, saved_page: int) -> list:
    """A run folder whose source.pdf has Figure 1 with panel D a copy of panel A, while its saved main figure (as if
    read from figure files) holds two unrelated panels.  Supplement S1 shows panel B of the PDF again."""
    ps = [synth.fluorescence(rng) for _ in range(4)]
    ps[3] = ps[0].copy()
    spec = synth.PaperSpec("A test paper", "Abstract.", ["Body text."], [synth.FigureSpec(1, "Cells.", ps, cols=2)])
    run.mkdir(parents=True)
    (run / "source.pdf").write_bytes(synth.render_pdf(spec))
    figs = [_saved_figure(run, "F1", [synth.fluorescence(rng), synth.fluorescence(rng)], saved_page),
            _saved_figure(run, "S1", [ps[1]])]
    rep = {"figures": figs, "findings": [], "sources": [
        {"name": "paper.pdf", "label": "Article", "kind": "article", "origin": "open access"},
        {"name": "s1.png", "label": "Supplementary Figure 1", "kind": "image", "origin": "PMC"}]}
    (run / "report.json").write_text(json.dumps(rep))
    return ps


def test_main_figures_are_cut_again_from_the_source_pdf(tmp_path):
    run = tmp_path / "runs" / "r"
    _pdf_run(run, np.random.default_rng(5), saved_page=0)
    out, _, source, n_main = real_rescan.rescan_detail(str(run), main_from_pdf=False)
    assert source == "files" and n_main == 1 and not any(f[0] == "image.duplicate" and f[1] != "info" for f in out)
    assert all(len(f) == 6 for f in out)
    out, score, source, n_main = real_rescan.rescan_detail(str(run), main_from_pdf=True)
    dups = [f for f in out if f[0] == "image.duplicate" and f[1] != "info"]
    assert source == "PDF-cut" and n_main == 1 and isinstance(score, int)
    assert any(f[3] == ["F1"] and f[1] in ("high", "critical") for f in dups)   # panel D is panel A, cut from the PDF
    assert any(f[3] == ["F1", "S1"] for f in dups)              # the saved supplement is still compared


def test_main_from_pdf_modes_choose_their_papers(tmp_path):
    for name in ("a", "b", "c", "d"):
        (tmp_path / "runs" / name).mkdir(parents=True)
    for name in ("a", "b", "c"):
        (tmp_path / "runs" / name / "source.pdf").write_bytes(b"%PDF")
    rows = [{"doi": "R", "group": "retracted", "run": "a"}, {"doi": "C", "group": "control", "run": "b"},
            {"doi": "R2", "group": "retracted", "run": "c"}, {"doi": "C2", "group": "control", "run": "d"}]
    saved = {"R": "PDF-cut", "C": "files", "R2": "files", "C2": "files"}
    truth = {"C": {"control_for": "R"}, "C2": {"control_for": "R"}}
    plan = {m: real_rescan._recut_plan(rows, saved, truth, m, tmp_path) for m in real_rescan.MAIN_FROM_PDF}
    assert plan == {"never": set(), "if-cut": {"R"}, "matched": {"R", "C"}, "always": {"R", "C", "R2"}}


def test_the_rescan_command_reports_a_source_matched_chance_level(tmp_path, monkeypatch, capsys):
    rng = np.random.default_rng(9)
    _pdf_run(tmp_path / "runs" / "ret", rng, saved_page=2)
    _pdf_run(tmp_path / "runs" / "ctl", rng, saved_page=0)
    cases = tmp_path / "cases.json"
    cases.write_text(json.dumps([{"doi": "R", "group": "retracted", "run": "ret"},
                                 {"doi": "C", "group": "control", "run": "ctl"}]))
    truth = tmp_path / "truth.json"
    truth.write_text(json.dumps({"R": {"image": ["1"], "split": "dev", "visible": "within"},
                                 "C": {"split": "dev", "control_for": "R"}}))
    out = tmp_path / "out.json"
    monkeypatch.setattr(sys, "argv", ["real_rescan.py", "--cases", str(cases), "--home", str(tmp_path), "--truth",
                                      str(truth), "--jobs", "1", "--main-from-pdf", "matched", "--out", str(out)])
    real_rescan.main()
    text = capsys.readouterr().out
    assert "image retractions: the named figure was flagged in 1/1" in text
    assert "chance level: 1/1 controls" in text
    assert "main figures cut again from source.pdf in 2 papers; 1 changed source (control files -> PDF-cut: 1)" in text
    assert "chance level is source-matched" in text
    assert "headline (strict, visible=within): 1/1 against chance 1/1" in text
    saved = json.loads(out.read_text())
    assert saved["sources"] == {"R": "PDF-cut", "C": "PDF-cut"} and saved["recut"] == ["C", "R"]
    for f in saved["findings"]["R"]:
        del f[5:]                                               # an older file: five elements
    out.write_text(json.dumps({"findings": saved["findings"], "scores": saved["scores"]}))
    monkeypatch.setattr(sys, "argv", ["real_rescan.py", "--cases", str(cases), "--home", str(tmp_path), "--truth",
                                      str(truth), "--scored", str(out)])
    real_rescan.main()
    text = capsys.readouterr().out
    need = "strict: needs findings with innocent reasons (a 6-element file)"
    assert f"strict   unavailable: 1 papers have findings without the innocent-reason element; {need}" in text
    assert f"headline (strict, visible=within): unavailable; {need}" in text and "against chance" not in text
    assert "medium+  1/1, chance 1/1" in text and "| strict" not in text
    assert "source=PDF-cut" in text and "controls read as: files 1" in text   # sources read from the saved reports


def test_real_eval_prints_the_rules_from_report_data(tmp_path, monkeypatch, capsys):
    new = real_eval.MARKERS_SINCE + "T09:00:00"
    reports = {
        "ret": {"created": new, "figures": [{"id": "F2", "page": 4}],
                "findings": [finding("medium", "F2", {"lookalike": "plot"})]},
        "ctl": {"created": new, "figures": [{"id": "F2", "page": 0}],
                "findings": [finding("medium", "F2"), finding("high", "F5", {"rescued_panel": True})]},
    }
    text = _real_eval(tmp_path, monkeypatch, capsys, reports)
    assert "image retractions: the named figure was flagged in 1/1" in text
    assert "chance level: 1/1 controls" in text
    assert "strict   0/1, chance 1/1" in text and "medium+  1/1, chance 1/1" in text
    assert "high+    0/1, chance 0/1" in text and "unavailable" not in text
    assert "innocent reasons on medium image findings (image retractions): plot 1" in text
    assert "source=PDF-cut" in text and "controls read as: files 1" in text
    assert "headline (strict, visible=within): 0/1 against chance 1/1" in text


def _real_eval(tmp_path, monkeypatch, capsys, reports: dict) -> str:
    for name, rep in reports.items():
        (tmp_path / "runs" / name).mkdir(parents=True)
        (tmp_path / "runs" / name / "report.json").write_text(json.dumps(rep))
    cases = tmp_path / "cases.json"
    cases.write_text(json.dumps([{"doi": "R", "group": "retracted", "run": "ret", "score": 30},
                                 {"doi": "C", "group": "control", "run": "ctl", "score": 20}]))
    truth = tmp_path / "truth.json"
    truth.write_text(json.dumps({"R": {"image": ["2"], "split": "dev", "visible": "within"},
                                 "C": {"split": "dev", "control_for": "R"}}))
    monkeypatch.setattr(sys, "argv", ["real_eval.py", "--cases", str(cases), "--home", str(tmp_path), "--truth",
                                      str(truth)])
    real_eval.main()
    return capsys.readouterr().out


def finding(sev, fig, data=None, check="image.duplicate"):
    return {"check": check, "severity": sev, "kind": "integrity", "title": "t", "data": data or {},
            "locations": [{"figure": fig, "panel": f"{fig}.a"}]}


@pytest.mark.parametrize("created", ["2026-11-12T12:56:31", "2026-11-16T23:59:59", None])
def test_real_eval_has_no_strict_line_for_reports_made_before_the_markers(tmp_path, monkeypatch, capsys, created):
    """The dev reports of 2026-11-12 carry noise_confirmed and rescued_panel but no lookalike marker, so the marker
    fields cannot tell an old report: its date does.  A report with no date counts as old."""
    reports = {
        "ret": {"figures": [{"id": "F2", "page": 4}], "findings": [finding("medium", "F2")]},
        "ctl": {"created": real_eval.MARKERS_SINCE + "T09:00:00", "figures": [{"id": "F2", "page": 0}],
                "findings": [finding("medium", "F2", {"lookalike": "printed"})]},
    }
    if created:
        reports["ret"]["created"] = created
    text = _real_eval(tmp_path, monkeypatch, capsys, reports)
    need = f"strict: needs findings with innocent reasons (reports made from {real_eval.MARKERS_SINCE} on, or a " \
           "real_rescan.py rescan)"
    assert f"strict   unavailable: 1 papers have findings without the innocent-reason element; {need}" in text
    assert f"headline (strict, visible=within): unavailable; {need}" in text
    assert "medium+  1/1, chance 1/1" in text and "high+    0/1, chance 0/1" in text
    assert "image retractions: the named figure was flagged in 1/1" in text
    assert real_eval.scored(finding("medium", "F2", {"lookalike": "plot"}), reasons=False) == \
        ["image.duplicate", "medium", "", ["F2"], "t"]
    assert real_eval.has_reasons({"created": real_eval.MARKERS_SINCE + "T00:00:00"})


def test_the_screening_table_counts_papers_at_each_cut_off(tmp_path, capsys):
    import real_screen as scr
    across = {"class": "across", "severity": "high", "check": "image.duplicate", "relation": "", "figures": ["F2", "F3"],
              "ncc": 0.9, "inliers": 80, "blocks": None}
    clone = {"class": "clone", "severity": "high", "check": "image.clone", "relation": "", "figures": ["F1"],
             "ncc": 0.9, "inliers": None, "blocks": 5}
    out = {"findings": {"10.1/r1": [["image.duplicate", "high", "", ["F2", "F3"], "F2.a and F3.b", "", across]],
                        "10.1/r2": [["image.clone", "high", "", ["F1"], "F1.a", "", clone]],
                        "10.1/c1": [["image.clone", "high", "", ["F1"], "F1.a", "", clone]],
                        "10.1/c2": []}}
    truth = {"10.1/r1": {"image": ["2"], "split": "dev"}, "10.1/r2": {"image": ["1"], "split": "dev"},
             "10.1/c1": {"image": [], "control_for": "10.1/r1", "split": "dev"},
             "10.1/c2": {"image": [], "control_for": "10.1/r2", "split": "dev"},
             "10.1/h": {"image": ["1"], "split": "held-out"}}
    (tmp_path / "o.json").write_text(json.dumps(out))
    (tmp_path / "t.json").write_text(json.dumps(truth))
    papers = scr.load([f"{tmp_path / 'o.json'}:{tmp_path / 't.json'}"], "dev")
    assert {p["group"] for p in papers.values()} == {"image", "control"} and len(papers) == 4
    scr.report(papers, 0.02)
    text = capsys.readouterr().out
    assert "2 image retractions, 2 controls" in text
    assert "3.00     0 ( 0.0%" in text, text                 # the cross-figure copy clears the target, the clone not
    lo, hi = scr.wilson(2, 100)
    assert 0.005 < lo < 0.02 < hi < 0.08


def test_the_screening_load_names_labelled_papers_missing_from_the_rescan(tmp_path, capsys):
    import real_screen as scr
    out = {"findings": {"10.1/r1": [], "10.1/c1": []}}
    truth = {"10.1/r1": {"image": ["2"], "split": "dev"}, "10.1/r2": {"image": ["1"], "split": "dev"},
             "10.1/r3": {"image": ["4"], "split": "dev"},
             "10.1/c1": {"image": [], "control_for": "10.1/r1", "split": "dev"},
             "10.1/c2": {"image": [], "control_for": "10.1/r2", "split": "dev"},
             "10.1/h": {"image": ["1"], "split": "held-out"}}
    (tmp_path / "o.json").write_text(json.dumps(out))
    (tmp_path / "t.json").write_text(json.dumps(truth))
    papers = scr.load([f"{tmp_path / 'o.json'}:{tmp_path / 't.json'}"], "dev")
    text = capsys.readouterr().out
    assert sorted(papers) == ["10.1/c1", "10.1/r1"]                     # the numbers rest on the same papers
    assert "2 labelled image papers missing from the rescan: 10.1/r2, 10.1/r3" in text
    assert "1 labelled control paper missing from the rescan: 10.1/c2" in text
    assert "10.1/h" not in text and "other" not in text                 # the other split is not counted as missing
    scr.load([f"{tmp_path / 'o.json'}:{tmp_path / 't.json'}"], "dev", show=1)
    assert "10.1/r2 (and 1 more)" in capsys.readouterr().out
