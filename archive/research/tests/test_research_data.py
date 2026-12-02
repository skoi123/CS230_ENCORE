import sys
from pathlib import Path
import unittest
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from research_data import nested_group_masks


class NestedGroupTests(unittest.TestCase):
    def test_subsets_nested_component_atomic_label_independent(self):
        frame=pd.DataFrame(dict(split=['train']*8+['validation']*2,
            split_group_id=['a','a','b','c','d','d','e','f','v','v'],popularity=range(10)))
        masks=nested_group_masks(frame)
        self.assertFalse((masks[.25]&~masks[.5]).any());self.assertFalse((masks[.5]&~masks[1.]).any())
        for mask in masks.values():
            self.assertFalse(mask[-2:].any())
            self.assertEqual(frame.assign(chosen=mask).groupby('split_group_id').chosen.nunique().max(),1)
        changed=frame.copy();changed['popularity']=list(reversed(range(10)))
        for fraction,mask in nested_group_masks(changed).items():self.assertEqual(mask.tolist(),masks[fraction].tolist())

    def test_test_rows_rejected(self):
        frame=pd.DataFrame(dict(split=['train','test'],split_group_id=['a','b']))
        with self.assertRaises(ValueError):nested_group_masks(frame)


if __name__=='__main__':unittest.main()
