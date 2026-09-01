import torch
from cigma.metrics import js_divergence,bir_from_fig_big

def test_js_identity():
    p=torch.tensor([[.2,.8]])
    assert torch.allclose(js_divergence(p,p),torch.zeros(1),atol=1e-7)
def test_bir_definition():
    assert abs(bir_from_fig_big([1.],[0.])-0)<1e-9
    assert abs(bir_from_fig_big([0.],[1.])-1)<1e-9
    assert abs(bir_from_fig_big([0.],[0.])-.5)<1e-9
