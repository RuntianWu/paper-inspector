"""A repeat that looks like printed matter, a regular layout, a channel beside its merge or two plots drawn on one
template is still reported, at medium severity and with the reason; a real copy beside it keeps its own severity.
(The rules themselves are tested in test_lookalike_*.py and test_plot_repeat.py; here only how the scan reports what
they say.)"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from paperinspector import clone, lookalike, pipeline, synth
from paperinspector.models import Box, Figure, Paper, Panel


@pytest.fixture(autouse=True)
def _fresh_cache():
    clone._MIRROR_CACHE.clear()
    yield
    clone._MIRROR_CACHE.clear()


def _cloned(seed=1):
    img = synth.fluorescence(np.random.default_rng(seed))
    img[150:230, 190:270] = img[30:110, 20:100]
    return img


def _findings(tmp_path, imgs):
    h, w = imgs[0].shape[:2]
    canvas = np.hstack([np.pad(i, ((0, 0), (0, 20), (0, 0)), constant_values=255) for i in imgs])
    fig = Figure("F1", "Figure 1", 1, Box(0, 0, canvas.shape[1], h), "", canvas)
    for k, img in enumerate(imgs):
        fig.panels.append(Panel(f"F1.{'abc'[k]}", "F1", Box(k * (w + 20), 0, w, h), "micrograph", img.copy()))
    return pipeline._image_findings(Paper(source="t", figures=[fig]), tmp_path, lambda *a, **k: None)


@pytest.mark.parametrize("why", ["printed", "periodic", "channel"])
def test_a_look_alike_clone_is_reported_at_medium_with_its_reason(why, tmp_path, monkeypatch):
    img = _cloned()
    plain = [f for f in _findings(tmp_path, [img]) if f.check == "image.clone"]
    assert len(plain) == 1 and plain[0].severity in ("high", "critical") and "lookalike" not in plain[0].data
    clone._MIRROR_CACHE.clear()
    monkeypatch.setattr(lookalike, "clone_reason", lambda *a, **k: why)
    marked = [f for f in _findings(tmp_path, [img]) if f.check == "image.clone"]
    assert len(marked) == 1 and marked[0].severity == "medium"
    assert marked[0].data["lookalike"] == why and lookalike.NOTE[why] in marked[0].detail


def test_a_real_copy_beside_a_look_alike_keeps_its_severity(tmp_path, monkeypatch):
    """The panel holds a real copy and a stronger repeat the rules call the layout: the finding is the copy's."""
    img = _cloned(1)
    find = clone.find

    def with_layout(im, tm=None):
        cs = find(im, tm)
        layout = [dataclasses.replace(c, src=[10, 240, 50, 50], dst=[230, 240, 50, 50], shift=(220.0, 0.0),
                                      ncc=0.999, blocks=40, lookalike="periodic") for c in cs[:1]]
        return layout + cs
    monkeypatch.setattr(clone, "find", with_layout)
    fs = [f for f in _findings(tmp_path, [img]) if f.check == "image.clone"]
    assert len(fs) == 1 and fs[0].severity in ("high", "critical") and "lookalike" not in fs[0].data
    assert fs[0].data["ncc"] < 0.999 and fs[0].data["regions"] == 2      # judged on the copy, the layout listed


@pytest.mark.parametrize("why,via", [("printed", "dup_reason"), ("plot", "dup_reason"), ("channel", "channel_merge")])
def test_a_look_alike_pair_of_panels_is_reported_at_medium_with_its_reason(why, via, tmp_path, monkeypatch):
    img = synth.fluorescence(np.random.default_rng(3))
    plain = [f for f in _findings(tmp_path, [img, img.copy()]) if f.check == "image.duplicate"]
    assert plain and plain[0].severity in ("high", "critical") and "lookalike" not in plain[0].data
    monkeypatch.setattr(lookalike, via, (lambda m: why) if via == "dup_reason" else (lambda m: True))
    marked = [f for f in _findings(tmp_path, [img, img.copy()]) if f.check == "image.duplicate"]
    assert marked and marked[0].severity == "medium"
    assert marked[0].data["lookalike"] == why and lookalike.PAIR_NOTE[why] in marked[0].detail


def test_a_rule_that_fails_leaves_the_finding_as_it_was(tmp_path, monkeypatch):
    img = _cloned(2)

    def broken(*a, **k):
        raise RuntimeError("guard failed")
    for name in ("_periodic", "_printed_clone", "_channel_clone"):
        monkeypatch.setattr(lookalike, name, broken)
    fs = [f for f in _findings(tmp_path, [img]) if f.check == "image.clone"]
    assert len(fs) == 1 and fs[0].severity in ("high", "critical")
