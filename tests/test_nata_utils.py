"""Tests for the LGE heart-only clean-up."""

import numpy as np

from myopari.processors.nata_utils import keep_heart_components


def _ring(vol, z, cx, cy, r_in=6, r_out=10):
    xx, yy = np.mgrid[: vol.shape[0], : vol.shape[1]]
    d = np.hypot(xx - cx, yy - cy)
    vol[(d < r_out) & (d >= r_in), z] = 2
    vol[d < r_in, z] = 1


def test_blob_far_from_the_heart_is_removed():
    seg = np.zeros((120, 120, 6), np.uint8)
    for z in (1, 2, 3):
        _ring(seg, z, 40, 40)
    _ring(seg, 4, 100, 100)  # kidney-like ring on a single slice
    seg[96:100, 96:100, 4] = 3
    out = keep_heart_components(seg)
    assert (out[..., 4] == 0).all()
    assert (out[..., 1:4] == seg[..., 1:4]).all()


def test_rv_not_touching_the_myocardium_is_kept_if_close():
    seg = np.zeros((120, 120, 3), np.uint8)
    for z in range(3):
        _ring(seg, z, 40, 40)
    seg[35:45, 56:62, :] = 4  # RV 6 voxels away from the myocardium
    out = keep_heart_components(seg)
    assert (out == 4).sum() == (seg == 4).sum()


def test_empty_segmentation_is_unchanged():
    seg = np.zeros((20, 20, 3), np.uint8)
    assert keep_heart_components(seg).sum() == 0
