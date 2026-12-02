import sys
from pathlib import Path
import unittest
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from multimodal_models import MultimodalRegressor
from artist_pairs import ArtistPairSampler, paired_loss, pair_metrics


class ResearchTests(unittest.TestCase):
    def test_missing_modalities_cannot_affect_predictions(self):
        for gated in (False,True):
            torch.manual_seed(230)
            model=MultimodalRegressor(4,gated=gated,layers=3,audio_dim=8,lyric_dim=6).eval()
            audio=torch.randn(3,2,3,8); windows=torch.tensor([[True,True],[False,False],[True,False]])
            context=torch.randn(3,4); lyrics=torch.randn(3,6); mask=torch.tensor([True,False,False])
            args=(audio,windows,context,lyrics,mask,mask)
            prediction=model(*args)
            changed_audio=audio.clone();changed_audio[~windows]=float('nan')
            changed_lyrics=lyrics.clone();changed_lyrics[~mask]=float('nan')
            torch.testing.assert_close(prediction,model(changed_audio,windows,context,changed_lyrics,mask,mask))
            if gated:
                _,weights=model(*args,return_gates=True)
                torch.testing.assert_close(weights.sum(1),torch.ones(3))
                torch.testing.assert_close(weights[1],torch.tensor([1.,0.,0.]))
                self.assertEqual(weights[2,2].item(),0)

    def test_pairs_remain_in_training_artist_and_are_reproducible(self):
        artists=np.array(['a','a','b','b','c','c','d'])
        train=np.array([True,True,True,True,False,False,True])
        sampler=ArtistPairSampler(artists,train)
        left,right=sampler.sample(1000,np.random.default_rng(230))
        self.assertTrue(np.all(train[left]&train[right]));self.assertTrue(np.all(left!=right))
        np.testing.assert_array_equal(artists[left],artists[right])
        repeated=sampler.sample(1000,np.random.default_rng(230))
        np.testing.assert_array_equal(left,repeated[0]);np.testing.assert_array_equal(right,repeated[1])

    def test_pair_difference_is_shift_invariant_with_gradient(self):
        left=torch.tensor([1.,2.],requires_grad=True);right=torch.tensor([0.,4.],requires_grad=True)
        a=torch.tensor([3.,1.]);b=torch.tensor([1.,2.])
        loss=paired_loss(left,right,a,b,'pairwise')
        torch.testing.assert_close(loss,paired_loss(left+17,right+17,a,b,'pairwise'))
        loss.backward();torch.testing.assert_close(left.grad,-right.grad)
        self.assertGreater(left.grad.abs().sum().item(),0)

    def test_ranking_ties_and_artist_macro(self):
        result=pair_metrics([0,1,1,0,1],[0,0,1,2,1],['a','a','a','b','b'])
        self.assertEqual(result['tied_targets'],1)
        self.assertAlmostEqual(result['ranking_accuracy'],.5)
        self.assertAlmostEqual(result['artist_macro_ranking_accuracy'],.375)


if __name__=='__main__': unittest.main()
