import sys
from pathlib import Path
import unittest
import numpy as np
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from residual_fusion_models import ResidualFusionRegressor,follower_buckets,grad_reverse,residual_fusion_loss


def batch(seed=230):
    generator=torch.Generator().manual_seed(seed)
    audio=torch.randn(4,2,3,8,generator=generator)
    windows=torch.tensor([[True,True],[False,False],[True,False],[False,False]])
    context=torch.randn(4,5,generator=generator);lyrics=torch.randn(4,6,generator=generator)
    low=torch.tensor([True,True,False,False]);broad=torch.tensor([True,True,True,False])
    return audio,windows,context,lyrics,low,broad


def model(**kwargs):
    torch.manual_seed(230)
    return ResidualFusionRegressor(5,layers=3,audio_dim=8,lyric_dim=6,hidden=16,**kwargs)


class ResidualFusionTests(unittest.TestCase):
    def test_gradient_reversal_is_identity_forward_and_negated_backward(self):
        x=torch.tensor([1.,-2.,3.],requires_grad=True)
        y=grad_reverse(x,.5);torch.testing.assert_close(y,x)
        (y*torch.tensor([1.,2.,3.])).sum().backward()
        torch.testing.assert_close(x.grad,torch.tensor([-.5,-1.,-1.5]))

    def test_missing_content_cannot_affect_predictions(self):
        net=model().eval();audio,windows,context,lyrics,low,broad=batch()
        parts=net(audio,windows,context,lyrics,low,broad,return_parts=True)
        changed_audio=audio.clone();changed_audio[~windows]=float('nan')
        changed_lyrics=lyrics.clone();changed_lyrics[~low]=float('nan')
        torch.testing.assert_close(parts['prediction'],net(changed_audio,windows,context,changed_lyrics,low,broad))
        # Row 3 has neither modality: the prediction is exactly the metadata branch.
        self.assertFalse(parts['present'][3].item())
        self.assertEqual(parts['correction'][3].item(),0)
        torch.testing.assert_close(parts['prediction'][3],parts['base'][3])
        torch.testing.assert_close(parts['prediction'],parts['base']+parts['gate']*parts['correction'])

    def test_gate_range_and_ungated_ablation(self):
        audio,windows,context,lyrics,low,broad=batch()
        gate=model().eval()(audio,windows,context,lyrics,low,broad,return_parts=True)['gate']
        self.assertTrue(((gate>0)&(gate<1)).all())
        ungated=model(gated=False).eval()(audio,windows,context,lyrics,low,broad,return_parts=True)
        torch.testing.assert_close(ungated['gate'],torch.ones(4))
        self.assertIsNone(model(gated=False).gate)

    def test_adversary_trains_head_but_reverses_encoder_gradient(self):
        audio,windows,context,lyrics,low,broad=batch();buckets=torch.tensor([0,1,2,3])
        net=model().eval()
        parts=net(audio,windows,context,lyrics,low,broad,return_parts=True)
        F.cross_entropy(net.adversary(parts['content']),buckets).backward()
        plain_encoder=net.audio_projection[0].weight.grad.clone();plain_head=net.adversary[0].weight.grad.clone()
        net.zero_grad()
        parts=net(audio,windows,context,lyrics,low,broad,return_parts=True)
        F.cross_entropy(parts['adversary_logits'],buckets).backward()
        self.assertGreater(plain_encoder.abs().sum().item(),0)
        torch.testing.assert_close(net.audio_projection[0].weight.grad,-plain_encoder)
        torch.testing.assert_close(net.adversary[0].weight.grad,plain_head)
        self.assertIsNone(model(adversarial=False)(audio,windows,context,lyrics,low,broad,return_parts=True)['adversary_logits'])

    def test_loss_ignores_songs_without_content_and_respects_ablation(self):
        audio,windows,context,lyrics,low,broad=batch();target=torch.randn(4)
        net=model().eval();parts=net(audio,windows,context,lyrics,low,broad,return_parts=True)
        total,regression,adversarial=residual_fusion_loss(parts,target,torch.tensor([0,1,2,3]),adversarial_weight=.5)
        _,_,changed=residual_fusion_loss(parts,target,torch.tensor([0,1,2,0]),adversarial_weight=.5)
        torch.testing.assert_close(adversarial,changed)  # row 3 has no content
        torch.testing.assert_close(total,regression+.5*adversarial)
        torch.testing.assert_close(regression,F.huber_loss(parts['prediction'],target))
        off=residual_fusion_loss(parts,target,torch.tensor([0,1,2,3]),adversarial_weight=0)
        torch.testing.assert_close(off[0],regression)

    def test_modality_dropout_only_in_training_and_seeded(self):
        audio,windows,context,lyrics,low,broad=batch()
        net=model(modality_dropout=.5)
        net.eval();first=net(audio,windows,context,lyrics,low,broad);torch.testing.assert_close(first,net(audio,windows,context,lyrics,low,broad))
        net.train()
        torch.manual_seed(1);a=net(audio,windows,context,lyrics,low,broad,return_parts=True)
        torch.manual_seed(1);b=net(audio,windows,context,lyrics,low,broad,return_parts=True)
        torch.testing.assert_close(a['prediction'],b['prediction'])
        torch.testing.assert_close(a['present'],b['present'])
        # Dropout only removes content that was present.
        self.assertFalse((a['present']&~torch.tensor([True,True,True,False])).any())

    def test_follower_buckets_use_training_edges_only(self):
        values=np.arange(10.);train=np.array([True]*5+[False]*5)
        bucket,edges=follower_buckets(values,train,buckets=5)
        np.testing.assert_allclose(edges,np.quantile(values[:5],[.2,.4,.6,.8]))
        np.testing.assert_array_equal(bucket[:5],[0,1,2,3,4])
        self.assertTrue((bucket[5:]==4).all())
        self.assertEqual(follower_buckets(values*3+7,train)[0].tolist(),bucket.tolist())
        with self.assertRaises(ValueError):follower_buckets(values,np.zeros(10,bool))

    def test_family_names_build_the_intended_models(self):
        from encore_train import make_model as factory,parse
        from residual_fusion_models import residual_spec
        def make_model(family, metadata_dim, summaries_dim):
            return factory(family,parse(family)[1],metadata_dim,summaries_dim)
        full=make_model('residual_metadata_full',5,9)
        self.assertEqual((full.context_dim,full.use_audio,full.use_lyrics,full.gated,full.adversarial),(5,True,True,True,True))
        self.assertFalse(make_model('residual_metadata_noadv',5,9).adversarial)
        self.assertFalse(make_model('residual_metadata_nogate',5,9).gated)
        self.assertFalse(make_model('residual_metadata_audio_full',5,9).use_lyrics)
        self.assertEqual(make_model('residual_summaries_full',5,9).context_dim,9)
        for bad in ['residual_metadata','residual_other_full','residual_metadata_text_full']:
            with self.assertRaises(ValueError):residual_spec(bad)


if __name__=='__main__':unittest.main()
