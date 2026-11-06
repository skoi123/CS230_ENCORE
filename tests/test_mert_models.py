import importlib.util
from pathlib import Path
import unittest

import torch

spec=importlib.util.spec_from_file_location('mert_models',Path(__file__).resolve().parents[1]/'scripts/mert_models.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class MertModelTests(unittest.TestCase):
    def test_missing_windows_are_ignored(self):
        torch.manual_seed(230)
        pool=m.MertPool(layers=3,dimension=8)
        x=torch.randn(2,6,3,8)
        mask=torch.tensor([[True,False,True,False,False,False],[False]*6])
        a,w=pool(x,mask)
        changed=x.clone();changed[~mask]=1e6
        b,_=pool(changed,mask)
        torch.testing.assert_close(a,b)
        torch.testing.assert_close(a[1],torch.zeros(8))
        torch.testing.assert_close(w.sum(1),torch.tensor([1.,0.]))

    def test_layer_weighting_receives_training_gradient(self):
        torch.manual_seed(230)
        model=m.MertRegressor(metadata_dim=2,layers=3,dimension=8)
        model(torch.randn(4,6,3,8),torch.ones(4,6,dtype=torch.bool),torch.randn(4,2)).square().mean().backward()
        self.assertTrue(torch.isfinite(model.pool.layer_logits.grad).all())
        self.assertGreater(model.pool.layer_logits.grad.abs().sum().item(),0)

    def test_fixed_pool_is_available_window_mean(self):
        pool=m.MertPool(layers=3,dimension=8,learn_pooling=False)
        x=torch.randn(2,6,3,8)
        mask=torch.ones(2,6,dtype=torch.bool)
        pooled,_=pool(x,mask)
        torch.testing.assert_close(pooled,x.mean(dim=(1,2)))


if __name__=='__main__': unittest.main()
