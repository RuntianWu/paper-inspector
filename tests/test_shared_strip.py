"""Two blots that share only one strip (a loading control under two different target blots) match as whole panels
in the panel comparison; they must be reported as that shared row of bands, boxed, not as the same image twice.
Whole copies - also brightened until bands saturate, re-compressed, mirrored, turned or rescaled - must stay whole."""
from __future__ import annotations

import dataclasses

import cv2
import numpy as np

from paperinspector import blotrows, imgchecks, imgdup, panels, pdfdoc, pipeline, synth
from paperinspector.models import Finding


def _paper(tmp_path, ims, name, cols=2):
    spec = synth.PaperSpec("Synthetic study", "Abstract.", ["Methods."],
                           [synth.FigureSpec(1, "Synthetic panels.", ims, cols=cols)])
    p = tmp_path / name
    synth.to_pdf_file(spec, p)
    paper = pdfdoc.load(p)
    for f in paper.figures:
        panels.segment(f)
    return paper


def _images(paper, ev):
    fs = pipeline._image_findings(paper, ev, lambda s, x: None)
    fs += imgchecks.check(paper, ev, fs)
    imgchecks.label_bik(fs)
    return fs


def _pair(fs, a="F1.a", b="F1.e"):
    return [f for f in fs if f.check == "image.duplicate" and {l.panel for l in f.locations} == {a, b}]


def _strip_paper(tmp_path, seed=42):
    rng = np.random.default_rng(seed)
    a, b = synth.reused_loading_control(rng)
    ims = [a, synth.blot(rng), synth.blot(rng), synth.blot(rng), b, synth.blot(rng)]
    return _paper(tmp_path, ims, f"strip-{seed}.pdf")


def _matches(paper):
    feats = [x for x in (imgdup.features(p) for f in paper.figures for p in f.panels) if x is not None]
    return {frozenset((m.a.panel.id, m.b.panel.id)): m for m in imgdup.find(feats)}


def _exposed(img, k, rng):
    """The same membrane at a longer exposure: every band k times darker (clipped), with a little fresh noise."""
    g = img[:, :, 0].astype(np.float32)
    bg = np.percentile(g, 90)
    out = bg - k * np.clip(bg - g, 0, None) + rng.normal(0, 1.5, g.shape)
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def test_shared_loading_control_is_one_band_row_not_the_same_image(tmp_path):
    paper = _strip_paper(tmp_path)
    ev = tmp_path / "ev"
    ev.mkdir()
    fs = _images(paper, ev)
    got = _pair(fs)
    assert len(got) == 1, [f.title for f in fs]
    f = got[0]
    assert f.data["relation"] == "band-row" and "share the same row of bands" in f.title
    assert "same image" not in f.title and "same image" not in f.detail
    assert f.data["bik"] == "I" and "same strip of bands" in f.detail
    assert "rest of the two panels does not match" in f.detail and "background around it" in f.detail
    assert f.data["overlap_a"] < 0.45 and f.data["overlap_b"] < 0.45
    # the band-row search confirmed the strip: its own measurements, not the panel match's
    assert "ncc_intensity" in f.data and "inliers" not in f.data
    h = paper.panel("F1.a").image.shape[0]
    for loc in f.locations:                     # the bottom strip only, not the whole panel
        assert loc.box[3] < 0.45 * h and loc.box[1] > 0.5 * h
    assert f.evidence and all((ev / e).exists() for e in f.evidence)
    # the whole-panel evidence is never drawn for a pair that is reported as a strip
    assert not [p.name for p in ev.iterdir() if p.name.startswith("dup-F1.a-F1.e")]


def _pasted_row(a, rng):
    """One image copied whole, with its upper row of bands (and the background around it) pasted over."""
    other = synth.blot(rng, h=110, ys=[30, 85])
    b = a.copy()
    b[12:50] = other[12:50]
    return b


def _erased_row(a, rng):
    """One image copied whole, with its upper row of bands painted out in the background grey."""
    b = a.copy()
    b[16:46] = int(np.percentile(a[:, :, 0], 85))
    return b


def test_whole_copies_of_stacked_blots_stay_whole(tmp_path):
    rng = np.random.default_rng(1)
    edits = (("contrast", lambda x: synth.adjust(x, 1.1, -5)), ("mirror", synth.flip_h),
             ("rot180", lambda x: synth.rotate(x, 180)), ("rescale", lambda x: synth.rescale(x, 1.3)),
             ("jpeg55", lambda x: synth.jpeg(x, 55)),
             # pushed until the bands saturate: their texture is gone, the background noise between them is not
             ("saturated", lambda x: synth.adjust(x, 3.2, -500)), ("exposed4", lambda x: _exposed(x, 4.0, rng)),
             # the same, and re-compressed: the noise is gone too, but the band intensities still agree
             ("saturated-jpeg40", lambda x: synth.jpeg(synth.adjust(x, 3.2, -500), 40)))
    for name, make in edits:
        tgt = synth.blot(rng, h=56, strengths=[1.0] * 6)
        a = synth.stacked_blot([tgt, synth.blot(rng, h=40, strengths=[0.35] * 6)])
        first = synth.jpeg(a, 95) if name == "jpeg55" else a
        ims = [first, synth.blot(rng), synth.blot(rng), synth.blot(rng), make(a), synth.blot(rng)]
        got = _pair(_images(_paper(tmp_path, ims, f"full-{name}.pdf"), tmp_path / "ev"))
        assert len(got) == 1, name
        assert got[0].data.get("relation") != "band-row" and "row of bands" not in got[0].title, (name, got[0].title)


def test_a_copy_with_one_row_pasted_over_or_painted_out_stays_whole(tmp_path):
    for seed in (42, 2):
        for name, edit in (("pasted", _pasted_row), ("erased", _erased_row)):
            rng = np.random.default_rng(seed)
            a = synth.blot(rng, h=110, ys=[30, 85])
            b = edit(a, rng)
            paper = _paper(tmp_path, [a, synth.blot(rng), synth.blot(rng), synth.blot(rng), b, synth.blot(rng)],
                           f"{name}-{seed}.pdf")
            m = _matches(paper).get(frozenset(("F1.a", "F1.e")))
            if m is not None:                       # the rows differ, but the background around them is the copy's
                assert blotrows.shared_strip(m) is None, (name, seed)
            for f in _pair(_images(paper, tmp_path / "ev")):
                assert f.data.get("relation") != "band-row", (name, seed, f.title)


def test_saturation_alone_does_not_make_a_row_differ(tmp_path, monkeypatch):
    # turned 180 degrees the band-row search cannot confirm any row; with the band-intensity test and the check of
    # the background around the rows switched off, only the noise between the saturated bands keeps it whole
    monkeypatch.setattr(blotrows, "STRIP_BACK", 1.01)
    monkeypatch.setattr(blotrows, "STRIP_DIFF_INT", 1.01)
    rng = np.random.default_rng(3)
    a = synth.stacked_blot([synth.blot(rng, h=56, strengths=[1.0] * 6), synth.blot(rng, h=40, strengths=[0.35] * 6)])
    b = synth.rotate(synth.adjust(a, 3.2, -500), 180)
    paper = _paper(tmp_path, [a, synth.blot(rng), synth.blot(rng), synth.blot(rng), b, synth.blot(rng)], "sat.pdf")
    m = _matches(paper)[frozenset(("F1.a", "F1.e"))]
    assert blotrows.shared_strip(m) is None


def test_saturated_and_recompressed_copies_keep_their_band_intensities(tmp_path):
    # JPEG takes the background noise too, so neither noise check can speak; the band intensities of the saturated
    # row still agree far better than two different blots' do
    for seed, q in ((1, 30), (9, 40)):
        rng = np.random.default_rng(seed)
        a = synth.stacked_blot([synth.blot(rng, h=56, strengths=[1.0] * 6),
                                synth.blot(rng, h=40, strengths=[0.35] * 6)])
        b = synth.jpeg(synth.adjust(a, 3.2, -500), q)
        paper = _paper(tmp_path, [a, synth.blot(rng), synth.blot(rng), synth.blot(rng), b, synth.blot(rng)],
                       f"satjpeg-{seed}.pdf")
        m = _matches(paper)[frozenset(("F1.a", "F1.e"))]
        assert blotrows.shared_strip(m) is None, (seed, q)


def test_shared_strip_leaves_other_matches_alone(tmp_path):
    rng = np.random.default_rng(4)
    c1, c2, t1, t2 = synth.blot(rng, h=40), synth.blot(rng, h=40), synth.blot(rng, h=56), synth.blot(rng, h=56)
    a = synth.stacked_blot([synth.blot(rng, h=56), synth.blot(rng, h=40)])
    f = synth.fluorescence(rng)
    cases = {"two separate strips": (synth.stacked_blot([c1, t1, c2]), synth.stacked_blot([c1, t2, c2])),
             "turned 90 degrees": (a, synth.rotate(a, 90)),
             "a colour micrograph": (f, synth.flip_h(f))}
    for name, (x, y) in cases.items():
        paper = _paper(tmp_path, [x, synth.blot(rng), synth.blot(rng), synth.blot(rng), y, synth.blot(rng)],
                       f"other-{len(name)}.pdf")
        m = _matches(paper).get(frozenset(("F1.a", "F1.e")))
        assert m is not None and blotrows.shared_strip(m) is None, name


def test_the_strip_box_stops_at_the_row_that_differs(tmp_path):
    rng = np.random.default_rng(15)
    t1, t2, c = synth.blot(rng, h=40, ys=[32]), synth.blot(rng, h=40, ys=[32]), synth.blot(rng, h=26)
    a, b = synth.stacked_blot([t1, c]), synth.stacked_blot([t2, c])
    paper = _paper(tmp_path, [a, synth.blot(rng), synth.blot(rng), synth.blot(rng), b, synth.blot(rng)], "tight.pdf")
    got = _pair(_images(paper, tmp_path / "ev"))
    assert len(got) == 1 and got[0].data["relation"] == "band-row"
    h = paper.panel("F1.a").image.shape[0]
    boundary = h * 40 / 66                      # where the target strip ends and the shared control begins
    for loc in got[0].locations:
        assert loc.box[1] >= boundary - 1, (loc.box, boundary)


def test_two_shared_rows_and_a_mirrored_strip_are_worded_as_strips(tmp_path):
    rng = np.random.default_rng(42)
    t1, t2, t3, c = synth.blot(rng, h=56), synth.blot(rng, h=56), synth.blot(rng, h=56), synth.blot(rng, h=40)
    ims = [synth.stacked_blot([t1, t2, c]), synth.blot(rng), synth.blot(rng), synth.blot(rng),
           synth.stacked_blot([t3, t2, c]), synth.blot(rng)]
    got = _pair(_images(_paper(tmp_path, ims, "two-rows.pdf"), tmp_path / "ev"))
    assert len(got) == 1 and "share the same 2 rows of bands" in got[0].title and got[0].data["rows"] == 2
    assert "loading control (actin" not in got[0].detail
    rng = np.random.default_rng(42)
    a, b = synth.reused_loading_control(rng)
    ims = [a, synth.blot(rng), synth.blot(rng), synth.blot(rng), synth.flip_h(b), synth.blot(rng)]
    got = _pair(_images(_paper(tmp_path, ims, "mirror.pdf"), tmp_path / "ev"))
    assert len(got) == 1 and "share the same row of bands (mirrored)" in got[0].title and got[0].data["bik"] == "II"
    assert "same image" not in got[0].detail and "the same strip of bands appears again" in got[0].detail


def test_shared_strip_needs_a_row_of_bands_that_differs(tmp_path):
    paper = _strip_paper(tmp_path)
    m = _matches(paper)[frozenset(("F1.a", "F1.e"))]
    s = blotrows.shared_strip(m)
    assert s is not None and s.frac_a < 0.45 and s.frac_b < 0.45
    assert s.ncc >= blotrows.STRIP_SAME and s.other <= blotrows.STRIP_DIFF
    # one row of bands copied whole: nothing to tell it from a strip, so it stays a whole-image match
    rng = np.random.default_rng(2)
    a = synth.blot(rng, lanes=6)
    ims = [a, synth.blot(rng), synth.blot(rng), synth.blot(rng), synth.flip_h(a), synth.blot(rng)]
    ms = _matches(_paper(tmp_path, ims, "single.pdf"))
    assert frozenset(("F1.a", "F1.e")) in ms and all(blotrows.shared_strip(x) is None for x in ms.values())


def test_a_second_copied_row_keeps_the_whole_image_finding(tmp_path, monkeypatch):
    paper = _strip_paper(tmp_path)
    m = _matches(paper)[frozenset(("F1.a", "F1.e"))]
    real = blotrows.pair_rows(m.a.panel, m.b.panel)
    assert real                                  # the strip itself is confirmed by the band-row search
    elsewhere = dataclasses.replace(real[0], box_a=[0.0, 0.0, real[0].box_a[2], 20.0],
                                    box_b=[0.0, 0.0, real[0].box_b[2], 20.0])
    monkeypatch.setattr(blotrows, "pair_rows", lambda a, b: real + [elsewhere])
    assert imgchecks.strip_finding(m, None) is None
    got = _pair(_images(paper, tmp_path / "ev"))
    assert len(got) == 1 and "appear to show the same image" in got[0].title


def test_a_strip_the_band_row_search_cannot_confirm_is_still_reported(tmp_path, monkeypatch):
    paper = _strip_paper(tmp_path)
    monkeypatch.setattr(blotrows, "pair_rows", lambda a, b: [])
    got = _pair(_images(paper, tmp_path / "ev"))
    assert len(got) == 1
    f = got[0]
    assert f.data["relation"] == "band-row" and "share the same row of bands" in f.title
    assert f.data["overlap_a"] < 0.45 and f.data["bik"] == "I" and f.evidence
    # built from the panel match, and it says what it measured: the strip's own background noise
    assert "inliers" in f.data and f.data["noise"] >= blotrows.FINE_MIN
    assert "background noise between its bands" in f.detail


def test_an_unconfirmed_strip_never_raises_the_old_finding(tmp_path, monkeypatch):
    paper = _strip_paper(tmp_path)
    m = _matches(paper)[frozenset(("F1.a", "F1.e"))]
    monkeypatch.setattr(blotrows, "pair_rows", lambda a, b: [])
    note = Finding("image.duplicate", "info", "t", "d", 0.5, data={"relation": "channel-merge"})
    assert imgchecks.strip_finding(m, None, note) is None          # a note does not become a warning
    medium = Finding("image.duplicate", "medium", "t", "d", 0.5)
    f = imgchecks.strip_finding(m, None, medium)
    assert f is not None and f.severity == "medium" and f.data["relation"] == "band-row"
    # the strip's background noise was compared and differs: the same bands imaged twice, not one picture twice
    real = blotrows.shared_strip(m)
    monkeypatch.setattr(blotrows, "shared_strip", lambda m_: dataclasses.replace(real, noise=0.1))
    assert imgchecks.strip_finding(m, None, medium) is None


def test_the_pipeline_hands_the_old_finding_to_the_strip_check(tmp_path, monkeypatch):
    paper = _strip_paper(tmp_path)
    monkeypatch.setattr(blotrows, "pair_rows", lambda a, b: [])
    real = pipeline._match_finding

    def medium(*a, **k):
        f = real(*a, **k)
        f.severity = "medium"
        return f
    monkeypatch.setattr(pipeline, "_match_finding", medium)
    got = _pair(_images(paper, tmp_path / "ev"))
    assert len(got) == 1 and got[0].data["relation"] == "band-row" and got[0].severity == "medium"

    def note(*a, **k):
        f = real(*a, **k)
        f.severity, f.data["relation"] = "info", "channel-merge"
        return f
    monkeypatch.setattr(pipeline, "_match_finding", note)
    got = _pair(_images(paper, tmp_path / "ev2"))
    assert len(got) == 1 and got[0].severity == "info" and got[0].data["relation"] == "channel-merge"


def test_a_strip_between_two_papers_is_rated_like_any_reuse_between_papers(tmp_path):
    m = _matches(_strip_paper(tmp_path))[frozenset(("F1.a", "F1.e"))]
    high = Finding("image.duplicate", "high", "t", "d", 0.5)
    assert imgchecks.strip_finding(m, None, high).severity == "high"                     # within one paper
    f = imgchecks.strip_finding(m, None, high, ("one.pdf: F1.a", "two.pdf: F1.e"), cross_paper=True)
    assert f.severity == "critical" and f.title.startswith("one.pdf: F1.a and two.pdf: F1.e share")


def test_a_failing_strip_check_keeps_the_whole_panel_finding(tmp_path, monkeypatch):
    paper = _strip_paper(tmp_path)

    def boom(*a, **k):
        raise RuntimeError("no")
    monkeypatch.setattr(imgchecks, "strip_finding", boom)
    got = _pair(_images(paper, tmp_path / "ev"))
    assert len(got) == 1 and "appear to show the same image" in got[0].title


def test_a_strip_shared_between_two_papers(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "HOME", tmp_path)
    monkeypatch.setattr(pipeline, "RUNS", tmp_path / "runs")
    rng = np.random.default_rng(42)
    a, b = synth.reused_loading_control(rng)
    pdfs = []
    for i, first in enumerate((a, b)):
        spec = synth.PaperSpec(f"Study {i}", "Abstract.", ["Methods."],
                               [synth.FigureSpec(1, "Blots.", [first, synth.blot(rng), synth.blot(rng),
                                                                synth.blot(rng)], cols=2)])
        p = tmp_path / f"paper{i}.pdf"
        synth.to_pdf_file(spec, p)
        pdfs.append(p)
    r = pipeline.scan_case(pdfs)
    got = [f for f in r["findings"] if f["check"] == "image.duplicate"
           and {l["panel"] for l in f["locations"]} == {"1_F1.a", "2_F1.a"}]
    assert len(got) == 1, [f["title"] for f in r["findings"]]
    f = got[0]
    assert f["data"]["relation"] == "band-row" and f["data"]["cross_paper"] is True and f["data"]["papers"] == [0, 1]
    assert "share the same row of bands" in f["title"] and "same image" not in f["title"]
    assert "paper0.pdf: 1_F1.a" in f["title"] and "paper1.pdf: 2_F1.a" in f["title"]
    assert f["severity"] == "critical" and "two different papers" in f["detail"]   # as for any reuse across papers
    ev = pipeline.RUNS / r["id"] / "evidence"
    assert f["evidence"] and all((ev / e).exists() for e in f["evidence"])
    assert not [p.name for p in ev.iterdir() if p.name.startswith("xdup-1_F1.a-2_F1.a")]
