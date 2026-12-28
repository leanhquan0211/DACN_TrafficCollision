import unittest
from scripts.kaggle_e4_context_worker import effective_class_ids,CONTEXT_NAMES
class ContextParityTests(unittest.TestCase):
    def test_locked_runtime_retains_bicycle_context(self):
        names={0:'person',1:'bicycle',2:'car',3:'motorcycle',5:'bus',7:'truck',9:'traffic light'}
        self.assertEqual(effective_class_ids(names),[1,2,3,5,7])
    def test_alias_does_not_expand_to_people(self):
        self.assertIn('motorbike',CONTEXT_NAMES);self.assertNotIn('person',CONTEXT_NAMES)
if __name__=='__main__':unittest.main()
