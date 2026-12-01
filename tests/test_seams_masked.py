"""The splice check measures a seam only on the rows it can see: rows hidden as printed text (a label row across a
blot) neither agree nor disagree, and columns that are all text are skipped quietly."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from paperinspector import forensics, synth


@pytest.mark.parametrize("seed", range(4))
def test_a_splice_under_a_masked_label_row_is_still_found(seed):
    """Counting the hidden rows as disagreeing lost the splice once the label row covered almost half the blot."""
    rng = np.random.default_rng(seed)
    b1 = synth.blot(rng, lanes=8)
    b2 = synth.adjust(synth.blot(rng, lanes=8), 1.0, 25)
    spliced = synth.splice_lanes(b1, b2, 42, 4)
    tm = np.zeros(spliced.shape[:2], bool)
    tm[:int(0.45 * spliced.shape[0]), :] = True
    assert [round(s.pos) for s in forensics.seams(spliced, tm)] == [168]
    assert [round(s.pos) for s in forensics.seams(spliced)] == [168]


def test_a_clean_blot_with_a_masked_label_row_has_no_seam():
    rng = np.random.default_rng(9)
    b = synth.blot(rng, lanes=8)
    tm = np.zeros(b.shape[:2], bool)
    tm[:int(0.45 * b.shape[0]), :] = True
    assert forensics.seams(b, tm) == []


def test_a_masked_blot_measures_quietly():
    rng = np.random.default_rng(1)
    img = synth.blot(rng, lanes=8)
    half = np.zeros(img.shape[:2], bool)
    half[:, :120] = True
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert forensics.seams(img, np.ones(img.shape[:2], bool)) == []
        forensics.seams(img, half)
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]


def test_a_tall_label_box_leaves_too_few_rows_for_a_seam():
    """Columns almost entirely covered by a label have only a handful of rows left; a jump measured on those is not a
    seam (without the limit, this clean blot gets one at the box's edge)."""
    b = synth.blot(np.random.default_rng(2), lanes=8)
    tm = np.zeros(b.shape[:2], bool)
    tm[1:63, 168:180] = True
    assert forensics.seams(b, tm) == []
    assert forensics.seams(b) == []
