"""The blink comparator and the AI investigator's compare tool line two panels up the way the scan did: the printed
panel letters and labels the scan ignored are kept with the run and ignored again, and a pair of blots that shares
only one strip of bands is reported as that strip."""
from __future__ import annotations

import shutil
import time
from pathlib import Path

import numpy as np
import pytest

from paperinspector import agent, imgchecks, panels
from paperinspector.models import Box, Panel


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


@pytest.fixture(scope="module")
def home(tmp_path_factory, monkeypatch_module):
    h = tmp_path_factory.mktemp("home")
    monkeypatch_module.setenv("PAPERINSPECTOR_HOME", str(h))
    import importlib

    import paperinspector.pipeline as pl
    importlib.reload(pl)
    import paperinspector.settings as st
    importlib.reload(st)
    import paperinspector.agent as ag
    importlib.reload(ag)
    import paperinspector.server as sv
    importlib.reload(sv)
    return h


@pytest.fixture(scope="module")
def client(home):
    import paperinspector.server as sv
    from fastapi.testclient import TestClient
    return TestClient(sv.app, headers={"X-Paper-Inspector": "1"})


@pytest.fixture(scope="module")
def demo(client, home):
    job = client.post("/api/demo").json()
    for _ in range(400):
        j = client.get(f"/api/jobs/{job['id']}").json()
        if j["status"] != "running":
            break
        time.sleep(0.25)
    assert j["status"] == "done", j
    return j["run"], home / "runs" / j["run"]


def test_the_scan_keeps_each_panels_mask(demo):
    _, run = demo
    kept = {p.stem for p in (run / "masks").iterdir()}
    assert {"F1.a", "F3.b", "F3.e", "F5.a"} <= kept          # every panel carries its printed letter


def test_a_pair_the_scan_found_turned_180_degrees_lines_up(client, demo):
    rid, _ = demo
    r = client.get(f"/api/runs/{rid}/compare?a=F3.b&b=F3.e").json()
    assert r["aligned"] and abs(abs(r["rotation"]) - 180) < 3 and r["ncc_texture"] > 0.6
    # the letters no longer drag the texture agreement of a copy down
    assert client.get(f"/api/runs/{rid}/compare?a=F1.a&b=F1.e").json()["ncc_texture"] > 0.9
    assert client.get(f"/api/runs/{rid}/compare?a=F1.a&b=F1.b").json()["aligned"] is False


def test_a_shared_strip_is_reported_as_the_strip(client, demo):
    rid, _ = demo
    r = client.get(f"/api/runs/{rid}/compare?a=F5.a&b=F5.e").json()
    assert r["aligned"] and r["shared_strip"] is True and r["rows"] == 1
    assert r["overlap_a"] < 0.45 and r["overlap_b"] < 0.45 and len(r["strip_a"]) == 4
    whole = client.get(f"/api/runs/{rid}/compare?a=F1.a&b=F1.e").json()
    assert "shared_strip" not in whole and whole["overlap_a"] > 0.9


def test_an_older_run_without_masks_still_compares(client, demo, tmp_path):
    import paperinspector.server as sv
    rid, run = demo
    shutil.move(str(run / "masks"), str(tmp_path / "masks"))
    sv._COMPARE.clear()
    try:
        r = client.get(f"/api/runs/{rid}/compare?a=F2.b&b=F2.d").json()
        assert r["aligned"]                                     # as before masks were kept
    finally:
        shutil.move(str(tmp_path / "masks"), str(run / "masks"))
        sv._COMPARE.clear()


def test_the_ai_compare_tool_uses_the_kept_masks(demo):
    _, run = demo
    ws = agent.Workspace(run)
    out = agent.run_tool(ws, "compare_panels", {"a": "F3.b", "b": "F3.e"})
    assert out[0]["text"].startswith("Aligned:") and "rotation 180" in out[0]["text"]
    strip = agent.run_tool(ws, "compare_panels", {"a": "F5.a", "b": "F5.e"})[0]["text"]
    assert "Only one strip" in strip
    assert agent.run_tool(ws, "compare_panels", {"a": "F1.a", "b": "F1.b"})[0]["text"].startswith("No shared")


def test_masks_round_trip_and_refuse_odd_names(tmp_path):
    img = np.zeros((40, 60, 3), np.uint8)
    tm = np.zeros((40, 60), bool)
    tm[2:12, 3:15] = True
    p = Panel("F1.a", "F1", Box(0, 0, 60, 40), "blot", img, tm)
    om = np.zeros((40, 60), bool)
    om[30:38, 40:58] = True
    p.overlay_mask = om                                         # an inset placed on top is ignored too
    bare = Panel("F1.b", "F1", Box(0, 0, 60, 40), "blot", img, None)
    panels.save_masks(tmp_path, [p, bare])
    back = panels.load_mask(tmp_path, "F1.a", (40, 60, 3))
    assert back is not None and np.array_equal(back, tm | om)
    assert panels.load_mask(tmp_path, "F1.b", (40, 60)) is None              # nothing to ignore: nothing kept
    assert panels.load_mask(tmp_path, "F1.a", (41, 60)) is None              # another size: not this panel
    assert panels.load_mask(tmp_path, "../F1.a", (40, 60)) is None
    assert panels.load_mask(tmp_path, ".hidden", (40, 60)) is None
    weird = Panel("../escape", "F1", Box(0, 0, 60, 40), "blot", img, tm)
    panels.save_masks(tmp_path, [weird])
    assert not (tmp_path.parent / "escape.png").exists()


def test_charts_can_still_be_compared_by_hand(tmp_path):
    rng = np.random.default_rng(3)
    from paperinspector import synth
    img = synth.photo(rng)
    a = Panel("F1.a", "F1", Box(0, 0, img.shape[1], img.shape[0]), "chart", img)
    b = Panel("F1.b", "F1", Box(0, 0, img.shape[1], img.shape[0]), "chart", img.copy())
    c = imgchecks.compare_panels(a, b)
    assert c.textured and c.match is not None                   # compared as a picture, whatever the scan called it


def test_a_failing_mask_save_does_not_sink_the_scan(home, monkeypatch, tmp_path):
    import paperinspector.pipeline as pl
    from paperinspector import synth

    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(panels, "save_masks", boom)
    p = tmp_path / "demo.pdf"
    synth.to_pdf_file(synth.demo_paper(), p)
    r = pl.scan(p)
    assert r["findings"] and not (Path(pl.RUNS) / r["id"] / "masks").exists()


def test_a_case_scan_keeps_masks_and_its_pairs_line_up(client, home, tmp_path):
    import paperinspector.pipeline as pl
    from paperinspector import synth
    pdfs = []
    for i in range(2):
        p = tmp_path / f"paper{i}.pdf"
        synth.to_pdf_file(synth.demo_paper(), p)
        pdfs.append(p)
    r = pl.scan_case(pdfs)
    run = Path(pl.RUNS) / r["id"]
    assert (run / "masks" / "1_F3.b.png").exists() and (run / "masks" / "2_F3.e.png").exists()
    c = client.get(f"/api/runs/{r['id']}/compare?a=1_F3.b&b=1_F3.e").json()
    assert c["aligned"] and abs(abs(c["rotation"]) - 180) < 3


def test_the_kept_masks_hold_only_what_the_scan_left_out_before_comparing(home, monkeypatch, tmp_path):
    """Text read inside the pixels is not kept with the run: the scan reads it on demand to re-check a finding, and
    the comparator reads it again, so an offline rescan of the saved figures compares what the scan compared."""
    import paperinspector.pipeline as pl
    from paperinspector import imgutil, synth

    def corner(img):                    # pretend a reader found a label in the bottom-right corner of every panel
        m = np.zeros(img.shape[:2], bool)
        m[-12:, -12:] = True
        return m
    monkeypatch.setattr(imgutil, "ocr_mask", corner)
    p = tmp_path / "demo.pdf"
    synth.to_pdf_file(synth.demo_paper(), p)
    r = pl.scan(p)
    run = Path(pl.RUNS) / r["id"]
    fig = next(f for f in r["figures"] if f["id"] == "F3")
    pm = next(x for x in fig["panels"] if x["id"] == "F3.b")
    shape = (int(pm["box"][3]), int(pm["box"][2]))
    m = panels.load_mask(run / "masks", "F3.b", shape)
    assert m is None or not m[-12:, -12:].all()


def test_odd_names_are_never_read_or_written(tmp_path):
    import cv2
    img = np.zeros((40, 60, 3), np.uint8)
    tm = np.ones((40, 60), bool)
    cv2.imwrite(str(tmp_path / ".hidden.png"), np.full((40, 60), 255, np.uint8))
    assert panels.load_mask(tmp_path, ".hidden", (40, 60)) is None             # a hidden file is not a mask
    panels.save_masks(tmp_path / "out", [Panel(".hidden", "F1", Box(0, 0, 60, 40), "blot", img, tm),
                                         Panel("", "F1", Box(0, 0, 60, 40), "blot", img, tm),
                                         Panel("a/b", "F1", Box(0, 0, 60, 40), "blot", img, tm)])
    assert list((tmp_path / "out").iterdir()) == []


def test_the_ai_tool_draws_the_strip_it_describes(demo, monkeypatch):
    _, run = demo
    ws = agent.Workspace(run)
    seen = {}
    real = agent.side_by_side

    def spy(a, b, box_a, box_b, *rest):
        seen["boxes"] = (box_a, box_b)
        return real(a, b, box_a, box_b, *rest)
    monkeypatch.setattr(agent, "side_by_side", spy)
    agent.run_tool(ws, "compare_panels", {"a": "F5.a", "b": "F5.e"})
    strip = imgchecks.compare_panels(ws.panel("F5.a"), ws.panel("F5.e")).strip
    assert strip is not None and seen["boxes"] == (strip.box_a, strip.box_b)


def test_the_evidence_pack_leaves_the_masks_out(demo, tmp_path):
    import zipfile

    from paperinspector import exports
    _, run = demo
    z = exports.evidence_zip(run, tmp_path)
    with zipfile.ZipFile(z) as zf:
        names = zf.namelist()
    assert names and not [n for n in names if "/masks/" in n]
    assert any("/figures/" in n for n in names)
