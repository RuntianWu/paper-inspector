"""Small aids for the person reading a report: extra image checks that stop are reported, not hidden; run search
counts every match; the PubPeer draft leaves out flags the engine itself thinks may be innocent; long figure legends
are kept; and every check in the catalogue has a short name in both apps."""
from __future__ import annotations

import importlib
import re
from pathlib import Path

import numpy as np
import pytest

from paperinspector import catalog, imgchecks, report
from paperinspector.models import CAPTION_MAX, Box, Figure, Finding, Paper

ROOT = Path(__file__).resolve().parents[1]
G = {"X-Paper-Inspector": "1"}


# ------------------------------------------------------------------ an extra image check that stops

def test_a_failed_extra_image_check_becomes_one_info_finding(monkeypatch):
    kept = Finding("image.clone", "high", "A region repeats", "Two blocks match.", 0.8)

    def boom(*a, **k):
        raise OSError(f"cannot read {Path.home() / 'scans' / 'x.png'}")
    monkeypatch.setattr(imgchecks, "mirrored_clones", lambda *a, **k: [kept])
    monkeypatch.setattr(imgchecks, "embedded_reuse", lambda *a, **k: [])
    monkeypatch.setattr(imgchecks, "negatives", boom)
    monkeypatch.setattr(imgchecks, "band_rows", lambda *a, **k: [])
    out = imgchecks.check(Paper("x.pdf"), None, [])
    assert kept in out                                   # the other steps' findings stay
    skipped = [f for f in out if f.check == "image.unchecked"]
    assert len(skipped) == 1 and skipped[0].severity == "info" and skipped[0].data["step"] == "negatives"
    assert "negatives" in skipped[0].title and "OSError" in skipped[0].detail
    assert str(Path.home()) not in skipped[0].detail and "~" in skipped[0].detail
    assert catalog.explain("image.unchecked")["known"]
    # nothing fails: no info finding
    monkeypatch.setattr(imgchecks, "negatives", lambda *a, **k: [])
    assert [f.check for f in imgchecks.check(Paper("x.pdf"), None, [])] == ["image.clone"]


# ------------------------------------------------------------------ run search counts every match

@pytest.fixture()
def sv(tmp_path, monkeypatch):
    monkeypatch.setenv("PAPERINSPECTOR_HOME", str(tmp_path))
    import paperinspector.pipeline as pl
    importlib.reload(pl)
    import paperinspector.settings as st
    importlib.reload(st)
    import paperinspector.server as server
    importlib.reload(server)
    yield server
    server.QUEUE.stop(timeout=5)
    server.POOL.shutdown(wait=True)


def test_search_total_counts_matches_the_limit_leaves_out(sv):
    import json

    from fastapi.testclient import TestClient
    from paperinspector import library
    for i in range(3):
        rid = f"2026110{i + 1}-100000-aaaa-00004{i}"
        d = sv.pipeline.RUNS / rid
        d.mkdir(parents=True)
        (d / "report.json").write_text(json.dumps({
            "id": rid, "created": f"2026-11-0{i + 1}T10:00:00", "paper": {"source": "p.pdf", "title": f"Paper {i}"},
            "findings": [], "score": 10 * i, "counts": {}, "meta": {}}))
    found, total = library.search_counted(limit=2)
    assert len(found) == 2 and total == 3
    assert len(library.search(limit=2)) == 2              # the old call is unchanged
    body = TestClient(sv.app).get("/api/runs/search", params={"limit": 2}).json()
    assert len(body["runs"]) == 2 and body["total"] == 3
    assert TestClient(sv.app).get("/api/runs/search", params={"q": "paper 1"}).json()["total"] == 1


# ------------------------------------------------------------------ PubPeer draft

def _lookalike(ruling=None):
    f = {"id": "001", "check": "image.duplicate", "severity": "medium", "kind": "integrity", "category": "image",
         "title": "F1.a and F2.b appear to show the same image", "detail": "The repeat may be printed matter.",
         "locations": [{"figure": "F1", "panel": "F1.a"}, {"figure": "F2", "panel": "F2.b"}],
         "data": {"ncc_texture": 0.7, "lookalike": "printed"}}
    if ruling:
        f["ruling"] = {"ruling": ruling, "note": ""}
    return f


def test_pubpeer_draft_leaves_out_reasoned_flags_unless_a_person_confirmed_them():
    plain = {**_lookalike(), "id": "002", "data": {"ncc_texture": 0.8},
             "title": "F3.c and F4.d appear to show the same image",
             "locations": [{"figure": "F3", "panel": "F3.c"}, {"figure": "F4", "panel": "F4.d"}]}
    assert "No issues worth raising" in report.pubpeer({"paper": {"title": "T"}, "findings": [_lookalike()]})
    both = report.pubpeer({"paper": {"title": "T"}, "findings": [_lookalike(), plain]})
    assert "F3.c" in both and "F1.a" not in both
    assert "F1.a" in report.pubpeer({"paper": {"title": "T"}, "findings": [_lookalike("confirmed")]})
    assert "No issues worth raising" in report.pubpeer({"paper": {"title": "T"},
                                                        "findings": [_lookalike("needs_raw_data")]})


# ------------------------------------------------------------------ figure legends

def test_long_figure_legends_are_kept_to_the_end():
    end = "Representative images; the same membrane was re-probed."
    fig = Figure("F1", "Figure 1", 1, Box(0, 0, 10, 10), "Figure 1. " + "word " * 900 + end,
                 np.zeros((10, 10, 3), np.uint8))
    assert len(fig.caption) > 4000 and fig.public()["caption"].endswith(end)
    huge = Figure("F2", "Figure 2", 1, Box(0, 0, 10, 10), "x" * 20000)
    assert len(huge.public()["caption"]) == CAPTION_MAX


# ------------------------------------------------------------------ short names in both apps

def _labels(path: Path, start: str, end: str) -> dict[str, str]:
    text = path.read_text()
    m = re.search(re.escape(start) + r"(.*?)" + end, text, re.S)
    assert m, f"no label map in {path.name}"
    return dict(re.findall(r'"([a-z]+\.[a-z_]+)":\s*"([^"]+)"', m.group(1)))


def test_every_catalogue_check_has_a_short_name_in_both_apps():
    web = _labels(ROOT / "web" / "src" / "api.ts", "export const CHECK_NAMES: Record<string, string> = {", r"\n\};")
    mac = _labels(ROOT / "mac" / "Sources" / "PaperInspector" / "Models.swift",
                  "let checkNames: [String: String] = [", r"\n\]")
    known = set(catalog._C)
    assert sorted(known - set(web)) == [], "checks with no short name in web/src/api.ts CHECK_NAMES"
    assert sorted(known - set(mac)) == [], "checks with no short name in Models.swift checkNames"
    assert sorted(set(web) - known) == [] and sorted(set(mac) - known) == [], "short names for unknown checks"
    assert web == mac, {k: (web[k], mac.get(k)) for k in web if web[k] != mac.get(k)}
    assert web["refs.unchecked"] and web["record.unchecked"]
