import unittest
from data.synthetic_dataset import SyntheticDatasetAdapter
class DataTests(unittest.TestCase):
 def test_common_contract(self):
  x=SyntheticDatasetAdapter(1)[0];self.assertEqual(tuple(x["frames"].shape),(10,3,32,32));self.assertIn("action",x)
