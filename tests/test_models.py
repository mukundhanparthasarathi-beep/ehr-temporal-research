import torch
from src.models import TemporalTransformer
from src.dataset import EHRDataset
from src.generate_data import generate

def test_shapes_gradients_and_padding_invariance():
    torch.manual_seed(1)
    model=TemporalTransformer(dropout=0).eval()
    d=EHRDataset(generate(8))
    p=model(d.codes,d.times)
    assert p.shape==(8,) and torch.isfinite(p).all()
    altered=d.times.clone(); altered[d.codes==0]=999
    torch.testing.assert_close(p,model(d.codes,altered),atol=1e-5,rtol=1e-5)
    p.sum().backward()
    assert model.event.weight.grad.abs().sum()>0

def test_order_model_ignores_time_and_parameter_budget_matches():
    torch.manual_seed(2)
    a=TemporalTransformer(use_time=False,dropout=0).eval()
    b=TemporalTransformer(use_time=True,dropout=0).eval()
    d=EHRDataset(generate(4))
    torch.testing.assert_close(a(d.codes,d.times),a(d.codes,d.times*5))
    assert sum(p.numel() for p in a.parameters())==sum(p.numel() for p in b.parameters())

def test_batch_composition_invariance():
    model=TemporalTransformer(dropout=0).eval()
    d=EHRDataset(generate(5))
    torch.testing.assert_close(model(d.codes[:1],d.times[:1]),model(d.codes,d.times)[:1],atol=1e-5,rtol=1e-5)
