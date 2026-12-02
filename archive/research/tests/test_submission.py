"""Submission integrity and cleanup guards without real data or model downloads."""
from pathlib import Path
import sys
import tempfile
import types
import unittest
import zipfile

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from encore_train import main,parse
from evaluation_metrics import score
from make_submission import build,verify
from summarize_results import load_summary


class SubmissionTests(unittest.TestCase):
    def test_saved_aggregate_results_and_receipts(self):
        rows,lock=load_summary(ROOT)
        self.assertEqual(len(rows),9)
        self.assertEqual(lock['primary'],'residual_summaries_full')

    def test_final_locked_run_rejects_training_before_loading_data(self):
        import encore_train
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);out=root/'runs/locked';out.mkdir(parents=True)
            (out/'test_lock.json').write_text('{}')
            previous=encore_train.ROOT;encore_train.ROOT=root
            try:
                with self.assertRaisesRegex(ValueError,'test-locked'):
                    main(types.SimpleNamespace(device='cpu',threads=1,out='locked'))
            finally:encore_train.ROOT=previous

    def test_model_option_typos_are_rejected(self):
        for name in ['residual_summaries_full@lma=1','residual_summaries_full@lam=-1',
                     'residual_summaries_full@loss=unknown','residual_summaries_full@pool=unknown']:
            with self.assertRaises(ValueError):parse(name)

    def test_metrics_match_original_definition(self):
        y=np.array([0.,1.,9.],dtype=np.float32);p=np.array([2.,0.,5.],dtype=np.float32)
        result=score(y,p,np.array(['a','a','b']))
        self.assertEqual(result['mae'],float(np.abs(y-p).mean()))
        self.assertEqual(result['artist_macro_mae'],2.75)
        self.assertTrue(np.isnan(score(y,np.ones(3),np.array(['a','a','b']))['spearman']))

    def test_package_contains_only_reviewable_sources_and_detects_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            package=Path(directory)/'code.zip';other=Path(directory)/'same.zip'
            manifest=build(ROOT,package);build(ROOT,other)
            self.assertEqual(package.read_bytes(),other.read_bytes())
            self.assertIn('scripts/encore_train.py',manifest['files'])
            self.assertFalse(any(name.startswith(('data/','runs/','output/','.git/')) for name in manifest['files']))
            with zipfile.ZipFile(package,'a') as archive:archive.writestr('unexpected.txt','changed')
            with self.assertRaisesRegex(ValueError,'membership'):verify(package)


if __name__=='__main__':unittest.main()
