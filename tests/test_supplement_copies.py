"""A supplementary file that is really a copy of something the scan already has (the article's own PDF, one of its
figure images, or the same supplement offered by a second source) is not taken: the copy would "match" its original
panel for panel and every figure would look duplicated."""
from __future__ import annotations

import zipfile
from pathlib import Path

from paperinspector import fetch

PAGE = """<html><head>
<meta name="citation_pdf_url" content="https://www.example.org/articles/s41598-017-06868-8.pdf">
</head><body>
<a href="/articles/s41598-017-06868-8.pdf">Download PDF</a>
<a href="/articles/s41598-017-06868-8.pdf?download=1">PDF</a>
<a href="/media/art-12-06-3685-g001.jpg">Figure 1. Cells supplemented with serum.</a>
<a href="/esm/41598_2017_6868_MOESM1_ESM.pdf">Supplementary Information</a>
<a href="/esm/41598_2017_6868_MOESM2_ESM.xlsx">Supplementary Dataset 1</a>
<a href="/esm/figure1.jpg">Supplementary Figure 1 (JPG 248 kb) (download JPG )</a>
</body></html>"""


class _Resp:
    def __init__(self, text, url):
        self.text, self.url = text, url


class FakeClient:
    def __init__(self, main_pdf: bytes):
        self.main_pdf = main_pdf
        self.downloaded = []
        self.last_error = ""

    def get(self, url, browser=False):
        return _Resp(PAGE, "https://www.example.org/articles/s41598-017-06868-8")

    def download(self, url, dest, browser=False, retries=2):
        self.downloaded.append(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(self.main_pdf if url.endswith("s41598-017-06868-8.pdf") else f"%PDF-1.4 {url}".encode())
        return dest


def _bundle(tmp_path: Path, main_pdf: bytes) -> fetch.Bundle:
    (tmp_path / "supplements").mkdir()
    b = fetch.Bundle("10.1038/s41598-017-06868-8", tmp_path)
    (tmp_path / "paper.pdf").write_bytes(main_pdf)
    b.pdf = "paper.pdf"
    return b


def test_the_articles_own_pdf_and_figure_images_are_not_supplements(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    main = b"%PDF-1.4 the article"
    b = _bundle(tmp_path, main)
    cl = FakeClient(main)
    fetch._landing(cl, b)
    names = sorted(s["name"] for s in b.supplements)
    assert names == ["41598_2017_6868_MOESM1_ESM.pdf", "41598_2017_6868_MOESM2_ESM.xlsx", "figure1.jpg"]
    assert not any("g001" in u or u.split("?")[0].endswith("06868-8.pdf") for u in cl.downloaded)


def test_the_advertised_pdf_is_skipped_even_when_its_bytes_differ(tmp_path, monkeypatch):
    """The scan's PDF may come from PMC (different bytes from the publisher's); the page's own PDF is still the
    article, whatever its link says."""
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    b = _bundle(tmp_path, b"%PDF-1.4 the PMC copy")
    cl = FakeClient(b"%PDF-1.4 the publisher copy")
    page = PAGE.replace(">Download PDF<", ">Download PDF (supplementary material included)<")
    monkeypatch.setattr(cl, "get", lambda url, browser=False: _Resp(page, "https://www.example.org/articles/x"))
    fetch._landing(cl, b)
    assert "s41598-017-06868-8.pdf" not in {s["name"] for s in b.supplements}


def test_a_supplement_with_the_same_bytes_as_the_article_is_skipped(tmp_path):
    main = b"%PDF-1.4 the article"
    b = _bundle(tmp_path, main)
    copy = tmp_path / "supplements" / "manuscript.pdf"
    copy.write_bytes(main)
    assert fetch._add_supp(b, copy, "publisher page", "Supplementary Information") is False
    other = tmp_path / "supplements" / "methods.pdf"
    other.write_bytes(b"%PDF-1.4 methods")
    assert fetch._add_supp(b, other, "publisher page", "Supplementary Information") is True
    assert [s["name"] for s in b.supplements] == ["methods.pdf"]


def test_the_same_supplement_from_a_second_source_is_skipped_by_its_label(tmp_path):
    b = _bundle(tmp_path, b"%PDF-1.4 the article")
    pmc = tmp_path / "supplements" / "x2.tif"
    pmc.write_bytes(b"TIFF supplementary figure one")
    assert fetch._add_supp(b, pmc, "PMC", "Supplementary Figure 1")
    jpg = tmp_path / "supplements" / "MOESM46_ESM.jpg"
    jpg.write_bytes(b"JPEG supplementary figure one")            # same picture, different encoding
    assert not fetch._add_supp(b, jpg, "publisher page", "Supplementary Figure 1 (JPG 248 kb) (download JPG ")
    two = tmp_path / "supplements" / "MOESM47_ESM.jpg"
    two.write_bytes(b"JPEG supplementary figure two")
    assert fetch._add_supp(b, two, "publisher page", "Supplementary Figure 2 (JPG 106 kb) (download JPG )")
    assert [s["name"] for s in b.supplements] == ["x2.tif", "MOESM47_ESM.jpg"]


def test_one_source_may_offer_two_files_under_one_label(tmp_path):
    b = _bundle(tmp_path, b"%PDF-1.4 the article")
    for name in ("a.xlsx", "b.xlsx"):
        p = tmp_path / "supplements" / name
        p.write_bytes(name.encode())
        assert fetch._add_supp(b, p, "PMC", "Supplementary Data")


def test_a_copy_inside_an_archive_is_dropped_and_not_counted(tmp_path):
    main = b"%PDF-1.4 the article"
    b = _bundle(tmp_path, main)
    z = tmp_path / "package.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("article.pdf", main)
        zf.writestr("table_s1.xlsx", b"PK table")
    assert fetch._unzip(b, z, "Europe PMC") == 1
    assert [s["name"] for s in b.supplements] == ["table_s1.xlsx"]
    assert not (tmp_path / "supplements" / "article.pdf").exists()


def test_supplement_words_ignore_article_identifiers():
    assert not fetch.SUPP_WORDS.search("/articles/s41598-017-06868-8.pdf")
    assert not fetch.SUPP_WORDS.search("/articles/s41419-018-0683-x.pdf")
    for text in ("Table S1", "Figure S12", "/doi/suppl/10.1/x", "srep11105-s1.pdf"):
        assert fetch.SUPP_WORDS.search(text), text
