import tempfile
import unittest
from pathlib import Path
from src.cloud_phase_scratch import preserve_smoke_scratch


class CloudScratchTests(unittest.TestCase):
    def test_real_smoke_then_full_namespace_preserves_bytes(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as directory:
            root = Path(directory)
            source = root / 'linear_spatial_inference'
            target = root / 'linear_spatial_inference_smoke_preserved'
            (source / 'validation_0').mkdir(parents=True)
            marker = source / 'validation_0/binding.json'
            marker.write_bytes(b'{"phase":"smoke"}')
            result = preserve_smoke_scratch(source, target)
            self.assertFalse(result['deleted'])
            self.assertEqual((target / 'validation_0/binding.json').read_bytes(), b'{"phase":"smoke"}')
            # This is the actual subsequent worker initialization that failed before.
            (source / 'validation_0').mkdir(parents=True)
            with self.assertRaises(FileExistsError):
                preserve_smoke_scratch(source, target)


if __name__ == '__main__':
    unittest.main()
