"""Guard baseline comparability and residual/missing-audio semantics."""
import sys
from pathlib import Path
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from mert_models import MertRegressor
from regularized_mert_models import RegularizedMertRegressor,ResidualBlock,experiment_grid


class RegularizedMertTests(unittest.TestCase):
    def test_baseline_is_identical_to_original_model(self):
        torch.manual_seed(230);old=MertRegressor(metadata_dim=3,layers=2,dimension=8).eval()
        torch.manual_seed(230);new=RegularizedMertRegressor(3,experiment_grid()[0],layers=2,dimension=8).eval()
        self.assertEqual(set(old.state_dict()),set(new.state_dict()))
        for key,value in old.state_dict().items():torch.testing.assert_close(value,new.state_dict()[key],rtol=0,atol=0)
        x=torch.randn(4,6,2,8);mask=torch.ones(4,6,dtype=torch.bool);context=torch.randn(4,3)
        torch.testing.assert_close(old(x,mask,context),new(x,mask,context),rtol=0,atol=0)

    def test_residual_block_starts_as_identity_and_updates(self):
        block=ResidualBlock(8,.4).eval();x=torch.randn(4,8)
        torch.testing.assert_close(block(x),x,rtol=0,atol=0)
        optimizer=torch.optim.AdamW(block.parameters(),lr=.001)
        loss=block(x).square().mean();loss.backward();optimizer.step()
        self.assertGreater((block(x)-x).abs().sum().item(),0)

    def test_all_heads_ignore_missing_audio_and_have_finite_gradients(self):
        for spec in experiment_grid():
            model=RegularizedMertRegressor(3,spec,layers=2,dimension=8).eval()
            audio=torch.randn(3,6,2,8);mask=torch.ones(3,6,dtype=torch.bool);mask[0]=False
            context=torch.randn(3,3);pred=model(audio,mask,context)
            changed=audio.clone();changed[0]=1e6
            torch.testing.assert_close(pred,model(changed,mask,context))
            pred.square().mean().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))


if __name__=='__main__':unittest.main()
