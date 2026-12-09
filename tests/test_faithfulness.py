import unittest
from evaluation.deletion import deletion_auc
class FaithfulnessTests(unittest.TestCase):
 def test_auc(self): self.assertAlmostEqual(deletion_auc([[0,1,2]]),1.0)
