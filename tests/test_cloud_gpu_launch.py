import unittest
from unittest.mock import patch
from pathlib import Path
from src.training_platform_guard import require_kaggle_compute


class LaunchContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):require_kaggle_compute()

    def test_physical_ordinal_rejected_before_any_child_process(self):
        from src.cloud_gpu_launch import run_cuda_workers
        with patch('scripts.maintenance.kaggle_multimodal_pipeline.spawn_and_wait') as launch:
            with self.assertRaises(ValueError):run_cuda_workers([['worker','--device','cuda:0'],['worker','--device','cuda:1']],Path('/tmp/not-created'))
            launch.assert_not_called()

    def test_isolated_workers_both_use_logical_zero(self):
        from src.cloud_gpu_launch import run_cuda_workers
        commands=[['worker','--device','cuda:0','--shard','0'],['worker','--device','cuda:0','--shard','1']]
        with patch('scripts.maintenance.kaggle_multimodal_pipeline.spawn_and_wait',return_value=None) as launch:
            run_cuda_workers(commands,Path('/tmp/not-created'));launch.assert_called_once_with(commands,Path('/tmp/not-created'))
