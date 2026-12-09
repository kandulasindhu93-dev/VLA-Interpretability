import unittest, torch
from model import InterpretableVLA
from explainability.spatial import spatial_saliency
class ExplainabilityTests(unittest.TestCase):
 def test_saliency(self):
  m=InterpretableVLA();x=torch.rand(9,3,32,32);ids=torch.zeros(8,dtype=torch.long);self.assertEqual(tuple(spatial_saliency(m,x,ids,0).shape),(32,32))
