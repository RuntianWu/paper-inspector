"""When a paper's open-access package holds only its text and the publisher refuses automated readers, the figure
images come from Europe PMC's package; figure images there are never taken for supplementary material."""
from __future__ import annotations

import zipfile
from pathlib import Path

import cv2
import numpy as np

from paperinspector import fetch

JATS = """<article xmlns:xlink="http://www.w3.org/1999/xlink"><body>
<fig id="F1"><label>Figure 1</label><caption><p>Western blots of the treated cells.</p></caption>
<graphic xlink:href="art-07-1-g001"/></fig>
<fig id="F2"><label>Figure 2</label><caption><p>Micrographs.</p></caption>
<graphic xlink:href="art-07-1-g002"/></fig>
</body></article>"""


def _png(color: int) -> bytes:
    img = np.full((120, 160, 3), color, np.uint8)
    return cv2.imencode(".png", img)[1].tobytes()


def _jpg(color: int) -> bytes:
    img = np.full((120, 160, 3), color, np.uint8)
    return cv2.imencode(".jpg", img)[1].tobytes()


class FakeClient:
    """Serves Europe PMC's package: two figures (each also as a small GIF thumbnail) and one real supplement."""

    def __init__(self):
        self.asked = []

    def get(self, url):
        self.asked.append(url)
        return None

    def download(self, url, dest, browser=False, retries=2):
        self.asked.append(url)
        with zipfile.ZipFile(dest, "w") as z:
            z.writestr("art-07-1-g001.jpg", _jpg(90))
            z.writestr("art-07-1-g001.gif", b"GIF89a-thumbnail")
            z.writestr("art-07-1-g002.png", _png(160))
            z.writestr("art-07-1-g002.gif", b"GIF89a-thumbnail")
            z.writestr("art-07-1-s001.pdf", b"%PDF-1.4 supplementary methods")
        return dest


def _bundle(tmp_path: Path, pdf: bool) -> fetch.Bundle:
    (tmp_path / "supplements").mkdir()
    (tmp_path / "article.xml").write_text(JATS)
    b = fetch.Bundle("10.0000/art.1", tmp_path, xml="article.xml")
    if pdf:
        (tmp_path / "article.pdf").write_bytes(b"%PDF-1.4")
        b.pdf = "article.pdf"
    return b


def test_figures_come_from_europe_pmc_when_the_paper_has_none(tmp_path):
    b = _bundle(tmp_path, pdf=False)
    fetch._europepmc(FakeClient(), b, "PMC123", figures=True)
    assert [f["label"] for f in b.figures] == ["Figure 1", "Figure 2"]
    assert all(not f["file"].endswith(".gif") for f in b.figures)            # the full image, not its thumbnail
    assert "Western blots" in b.figures[0]["caption"]
    assert [s["name"] for s in b.supplements] == ["art-07-1-s001.pdf"]       # figures are not supplements
    assert any(s["source"] == "Europe PMC" and "2 figure images" in s["message"] for s in b.status)


def test_a_paper_with_a_pdf_keeps_its_figures_and_gets_no_figure_copies_as_supplements(tmp_path):
    b = _bundle(tmp_path, pdf=True)
    fetch._europepmc(FakeClient(), b, "PMC123", figures=True)
    assert b.figures == []                                                   # the PDF's figures are used
    assert [s["name"] for s in b.supplements] == ["art-07-1-s001.pdf"]


def test_the_early_call_takes_supplements_only(tmp_path):
    """The call made when PMC gave no text fetches text and supplements; figures wait for every other source."""
    b = _bundle(tmp_path, pdf=False)
    fetch._europepmc(FakeClient(), b, "PMC123")
    assert b.figures == [] and [s["name"] for s in b.supplements] == ["art-07-1-s001.pdf"]


class _QuietClient:
    should_cancel = None

    def check(self):
        pass

    def close(self):
        pass


def _fetch_with(monkeypatch, tmp_path, doi, plos_figures):
    """fetch() with every source stubbed: PMC gives only the XML (it withholds the images of retracted papers)."""
    calls = []

    def metadata(cl, b, progress):
        b.meta["pmcid"] = "PMC123"

    def pmc(cl, b, pmcid):
        (b.dir / "article.xml").write_text(JATS)
        b.xml = "article.xml"

    def plos(cl, b):
        if plos_figures and not b.figures:
            (b.dir / "fig1.tif").write_bytes(b"original")
            b.figures.append({"file": "fig1.tif", "label": "Figure 1", "caption": "from PLOS"})

    def epmc(cl, b, pmcid, figures=False):
        calls.append(figures)
    for name, fn in (("_metadata", metadata), ("_pmc_package", pmc), ("_plos", plos), ("_europepmc", epmc),
                     ("_oa_pdf", lambda cl, b: None), ("_landing", lambda cl, b: None)):
        monkeypatch.setattr(fetch, name, fn)
    monkeypatch.setattr(fetch, "_Client", _QuietClient)
    return fetch.fetch(doi, tmp_path), calls


def test_publisher_originals_come_before_europe_pmc_images(monkeypatch, tmp_path):
    b, calls = _fetch_with(monkeypatch, tmp_path, "10.1371/journal.pone.0000001", plos_figures=True)
    assert b.figures and b.figures[0]["caption"] == "from PLOS" and calls == []


def test_europe_pmc_images_are_the_last_resort(monkeypatch, tmp_path):
    b, calls = _fetch_with(monkeypatch, tmp_path, "10.18632/oncotarget.0001", plos_figures=False)
    assert calls == [True]
