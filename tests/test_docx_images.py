"""Pictures of a Word supplement: Word stores a drawing's picture twice (the drawing and an `mc:Fallback` copy for
older versions); only the picture the document shows is read, so the hidden copy is never compared with it."""
import re
import zipfile

import cv2
import numpy as np

from paperinspector import tables


def _word_file(tmp_path, fallback: bool, shared: bool = False):
    import docx
    from docx.shared import Inches

    img = (np.random.default_rng(0).random((90, 120, 3)) * 255).astype(np.uint8)
    cv2.imwrite(str(tmp_path / "a.png"), img)
    d = docx.Document()
    d.add_picture(str(tmp_path / "a.png"), width=Inches(1))
    plain = tmp_path / "plain.docx"
    d.save(str(plain))
    if not fallback:
        return plain
    with zipfile.ZipFile(plain) as z:
        parts = {n: z.read(n) for n in z.namelist()}
    doc = parts["word/document.xml"].decode()
    drawing = re.search(r"<w:drawing>.*?</w:drawing>", doc, re.S).group(0)
    rid = "rIdFB"
    alt = ('<mc:AlternateContent><mc:Choice Requires="wps">' + drawing + '</mc:Choice><mc:Fallback><w:pict>'
           f'<v:shape><v:imagedata r:id="{rid}" o:title=""/></v:shape></w:pict></mc:Fallback></mc:AlternateContent>')
    doc = doc.replace(drawing, alt)
    if shared:                          # the same copy also shown in the body: it is shown, so it is kept
        doc = doc.replace("</w:body>", f'<w:p><w:r><w:pict><v:shape><v:imagedata r:id="{rid}"/></v:shape></w:pict>'
                                       "</w:r></w:p></w:body>")
    parts["word/document.xml"] = doc.encode()
    parts["word/_rels/document.xml.rels"] = parts["word/_rels/document.xml.rels"].decode().replace(
        "</Relationships>", f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
                            'relationships/image" Target="media/image99.png"/></Relationships>').encode()
    media = next(n for n in parts if n.startswith("word/media/"))
    parts["word/media/image99.png"] = parts[media]
    out = tmp_path / ("shared.docx" if shared else "fallback.docx")
    with zipfile.ZipFile(out, "w") as z:
        for n, b in parts.items():
            z.writestr(n, b)
    return out


def test_a_plain_word_picture_is_read(tmp_path):
    assert len(tables.read_docx(_word_file(tmp_path, False), "S1")[2]) == 1


def test_the_hidden_fallback_copy_of_a_picture_is_not_read(tmp_path):
    p = _word_file(tmp_path, True)
    with zipfile.ZipFile(p) as z:
        assert tables._docx_fallback_only(z) == {"word/media/image99.png"}
        assert sum(n.startswith("word/media/") for n in z.namelist()) == 2
    assert len(tables.read_docx(p, "S1")[2]) == 1


def test_a_copy_the_document_also_shows_is_kept(tmp_path):
    p = _word_file(tmp_path, True, shared=True)
    with zipfile.ZipFile(p) as z:
        assert tables._docx_fallback_only(z) == set()
    assert len(tables.read_docx(p, "S1")[2]) == 2


def test_a_damaged_document_part_hides_nothing(tmp_path):
    p = tmp_path / "odd.docx"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("word/document.xml", "<mc:Fallback>")
        z.writestr("word/_rels/document.xml.rels", "not xml")
    with zipfile.ZipFile(p) as z:
        assert tables._docx_fallback_only(z) == set()
