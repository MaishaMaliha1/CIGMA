import pytest
pytest.importorskip("transformers")
import torch
from cigma.adapters.llava import _select_best_resolution, _resize_and_pad, _patchify
from cigma.adapters.internvl import _candidate_ratios, _closest_ratio


def test_llava_next_grid_helpers():
    best = _select_best_resolution((32, 32), [(336, 672), (672, 336), (672, 672)])
    assert best == (672, 672)
    x = torch.rand(1, 3, 32, 48, requires_grad=True)
    y = _resize_and_pad(x, (672, 672))
    assert y.shape == (1, 3, 672, 672)
    p = _patchify(y, (336, 336))
    assert p.shape == (4, 3, 336, 336)
    p.mean().backward()
    assert x.grad is not None


def test_internvl_dynamic_ratio_helpers():
    ratios = _candidate_ratios(1, 12)
    assert (1, 1) in ratios
    assert all(1 <= a * b <= 12 for a, b in ratios)
    r = _closest_ratio(2.0, ratios, 640, 320, 448)
    assert r[0] / r[1] >= 1.0
