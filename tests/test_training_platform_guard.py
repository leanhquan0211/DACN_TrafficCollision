import unittest
from unittest.mock import patch
from pathlib import Path
from src.training_platform_guard import require_kaggle_training


class TrainingPlatformPolicy(unittest.TestCase):
    def test_windows_cannot_bypass_with_an_environment_flag(self):
        with patch('src.training_platform_guard.os.name','nt'), patch.dict('os.environ',{'KAGGLE_KERNEL_RUN_TYPE':'Batch'}):
            with self.assertRaisesRegex(RuntimeError,'KAGGLE_ONLY_TRAINING'):
                require_kaggle_training()

    def test_linux_without_a_kaggle_runtime_is_rejected(self):
        with patch('src.training_platform_guard.os.name','posix'), patch.dict('os.environ',{},clear=True):
            with self.assertRaisesRegex(RuntimeError,'KAGGLE_ONLY_TRAINING'):
                require_kaggle_training()

    def test_kaggle_runtime_contract_is_accepted(self):
        # A contract fixture only: no training or GPU use.
        with patch('src.training_platform_guard.os.name','posix'), patch.dict('os.environ',{'KAGGLE_KERNEL_RUN_TYPE':'Batch'}), patch('src.training_platform_guard.Path') as path:
            path.return_value.is_dir.return_value=True
            require_kaggle_training()

    def test_local_resume_rejected_before_reading_any_checkpoint(self):
        from scripts.resume_e4_b0_training import main
        with self.assertRaisesRegex(RuntimeError,'KAGGLE_ONLY_TRAINING'):
            main(Path('nonexistent.pt'))

    def test_temporal_fit_rejected_before_building_tensors(self):
        from scripts.train_and_eval_temporal import train_and_eval
        with patch('scripts.train_and_eval_temporal._build_tensors') as tensors:
            with self.assertRaisesRegex(RuntimeError,'KAGGLE_ONLY_TRAINING'):
                train_and_eval([], 'b3_gru')
            tensors.assert_not_called()

    def test_b0_local_dispatch_rejected_before_outputs(self):
        from scripts.run_e4_b0_training import guarded_training
        with patch('scripts.run_e4_b0_training.outputs') as outputs:
            with self.assertRaisesRegex(RuntimeError,'KAGGLE_ONLY_TRAINING'):
                guarded_training('local')
            outputs.assert_not_called()


if __name__ == '__main__':
    unittest.main()
