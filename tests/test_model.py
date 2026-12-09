import unittest, torch
from model import InterpretableVLA
from synthetic_data import MAX_LANG_LEN
class ModelTests(unittest.TestCase):
 def test_nine_frame_concept_output(self):
  out=InterpretableVLA()(torch.rand(1,9,3,32,32),torch.zeros(1,MAX_LANG_LEN,dtype=torch.long));self.assertEqual(tuple(out["concept_sparse"].shape),(1,9,6));self.assertEqual(tuple(out["lane_change_logits"].shape),(1,3))
