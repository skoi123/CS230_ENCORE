import sys
from pathlib import Path
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from semantic_lyric_encoder import chunk_text,masked_mean


class FakeTokenizer:
    def __call__(self,text,**kwargs):
        n=len(text.split());rows=[[i]*128 for i in range(max(1,n))]
        return {'input_ids':rows,'attention_mask':[[1]*128 for _ in rows]}


class SemanticTests(unittest.TestCase):
    def test_chunk_cap_preserves_first_and_last(self):
        chunks,info=chunk_text(FakeTokenizer(),' '.join(['x']*25),max_chunks=4)
        self.assertEqual(len(chunks),4);self.assertTrue(info['chunk_cap'])
        self.assertEqual(chunks[0]['input_ids'][0],0);self.assertEqual(chunks[-1]['input_ids'][0],24)

    def test_character_cap_is_explicit(self):
        _,info=chunk_text(FakeTokenizer(),'a b c d',max_characters=3)
        self.assertTrue(info['character_cap'])

    def test_padding_cannot_change_masked_mean(self):
        hidden=torch.tensor([[[1.,2.],[3.,4.],[999.,999.]]]);mask=torch.tensor([[1,1,0]])
        torch.testing.assert_close(masked_mean(hidden,mask),torch.tensor([[2.,3.]]))


if __name__=='__main__':unittest.main()
