"""Two kinds of honest flatness and steps that real figures have and paint and splices do not:
- a blot strip's border with the white page around it is not a splice;
- the interior of saturated bands at a blot's own black point, and a blank margin, are not painted patches;
while a painted stroke (one connected run of a colour) and a splice between two blot backgrounds are still reported."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from paperinspector import forensics, synth


def _strip_on_page(rng, label_rows=0):
    """A blot strip with a white page margin on its left, the edge softened as a resampled figure's is."""
    b = synth.blot(rng, lanes=6)
    h = b.shape[0]
    img = np.concatenate([np.full((h, 30, 3), 255, np.uint8), b], axis=1)
    img = cv2.resize(cv2.resize(img, None, fx=0.8, fy=0.8, interpolation=cv2.INTER_AREA), (img.shape[1], h),
                     interpolation=cv2.INTER_LINEAR)
    if label_rows:
        img[:label_rows, 4:24] = 30                     # a printed label crossing the top rows of the margin
    return img


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("label_rows", [0, 12])
def test_a_strips_border_with_the_page_is_not_a_splice(seed, label_rows, monkeypatch):
    img = _strip_on_page(np.random.default_rng(seed), label_rows)
    assert not [s for s in forensics.seams(img) if 20 <= s.pos <= 40]
    monkeypatch.setattr(forensics, "BLANK_SHARE", 2.0)          # without the rule the border reads as a seam
    if seed == 0 and label_rows == 0:
        assert [s for s in forensics.seams(img) if 20 <= s.pos <= 40]


@pytest.mark.parametrize("seed", range(6))
def test_a_splice_inside_the_strip_is_still_found(seed):
    rng = np.random.default_rng(seed)
    a, b = synth.blot(rng, lanes=6), synth.adjust(synth.blot(rng, lanes=6), 1.0, 25)
    spliced = synth.splice_lanes(a, b, 42, 3)
    page = np.concatenate([np.full((spliced.shape[0], 30, 3), 255, np.uint8), spliced], axis=1)
    assert [round(s.pos) for s in forensics.seams(page) if s.pos > 60] == [30 + 126]


def _clipped_blot(seed, floor=32):
    """Strong bands clipped at the blot's own black point by a levels adjustment, the figure enlarged for print."""
    rng = np.random.default_rng(seed)
    b = synth.adjust(synth.blot(rng, lanes=6, h=90, strengths=[1.0] * 6), 1.6, -150)
    b = cv2.resize(np.maximum(b, floor), None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC).astype(np.float32)
    b += np.random.default_rng(seed).normal(0, 1.5, b.shape)
    return np.maximum(np.clip(b, 0, 255), floor).astype(np.uint8)


@pytest.mark.parametrize("seed", range(6))
def test_saturated_bands_at_the_blots_black_point_are_not_paint(seed, monkeypatch):
    img = _clipped_blot(seed)
    assert forensics.flat_patches(img) == []
    monkeypatch.setattr(forensics, "CLIP_SHARE", 2.0)            # without the rule the band interiors are flagged
    if seed in (1, 2):
        assert forensics.flat_patches(img)


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("kind", ["blot", "fluorescence"])
def test_a_painted_stroke_is_still_found(seed, kind):
    """The stroke is the darkest thing in the picture and comes in pieces; its own pieces never count as clipping."""
    rng = np.random.default_rng(seed)
    base = synth.blot(rng, lanes=6) if kind == "blot" else synth.fluorescence(rng)
    img = synth.paint_patch(base, rng, value=(40, 40, 40) if kind == "blot" else (12, 10, 8))
    now = len(forensics.flat_patches(img))
    orig = forensics._clip_level
    try:
        forensics._clip_level = lambda *a: False
        before = len(forensics.flat_patches(img))
    finally:
        forensics._clip_level = orig
    assert now == before


@pytest.mark.parametrize("seed", range(4))
def test_a_flat_blank_margin_is_background_not_paint(seed, monkeypatch):
    """A near-white margin (not pure white) along two sides of a noisy picture, and one more flat patch of it."""
    rng = np.random.default_rng(seed)
    img = synth.blot(rng, lanes=6, h=120)
    img[:, :12] = 250
    img[:10, :] = 250
    img[60:80, -20:] = 250
    img[-12:, :40] = 255                    # a white label box: 250 is not the picture's brightest level
    assert not [f for f in forensics.flat_patches(img) if f.box[0] > 200]
    monkeypatch.setattr(forensics, "BACKGROUND_X", 1e9)          # without the rule the patch is flagged
    assert [f for f in forensics.flat_patches(img) if f.box[0] > 200]


@pytest.mark.parametrize("seed", range(4))
def test_a_light_stroke_on_a_noisy_blot_is_still_paint(seed):
    rng = np.random.default_rng(seed)
    img = synth.paint_patch(synth.blot(rng, lanes=6, h=120), rng, value=(250, 250, 250))
    assert forensics.flat_patches(img)
