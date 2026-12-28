import unittest
from unittest.mock import patch
from src.kaggle_multimodal import CausalMultimodalEncoder


class MultimodalPlatformTests(unittest.TestCase):
    def test_non_kaggle_compute_fails_before_weights_or_models(self):
        with patch.dict('os.environ',{'KAGGLE_KERNEL_RUN_TYPE':''}):
            with self.assertRaisesRegex(RuntimeError,'KAGGLE_ONLY_COMPUTE'):CausalMultimodalEncoder('missing-weight.pt')


if __name__=='__main__':unittest.main()
