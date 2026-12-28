import gzip
import hashlib
from pathlib import Path
import tempfile
import unittest
from src.e4_kaggle_inputs import normalize_prior_caches


class KaggleExpandedInputTests(unittest.TestCase):
    def test_zip_and_expanded_inputs_preserve_identical_plain_cache_bytes(self):
        content=b'{"frame_index":0,"timestamp_s":0,"b2_details":{}}\n'
        digest=hashlib.sha256(content).hexdigest()
        for expanded in [False,True]:
            with self.subTest(expanded=expanded),tempfile.TemporaryDirectory() as directory:
                root=Path(directory);folder=root/'caches';folder.mkdir()
                path=folder/'normal.jsonl.gz'
                if expanded:path.with_suffix('').write_bytes(content)
                else:path.write_bytes(gzip.compress(content))
                result=normalize_prior_caches(root,{'caches/normal.jsonl.gz':digest})
                self.assertEqual(gzip.decompress(path.read_bytes()),content)
                self.assertEqual(result[0]['action'],'expanded_jsonl_recompressed' if expanded else 'existing_gzip_verified')
                original=path.read_bytes()
                normalize_prior_caches(root,{'caches/normal.jsonl.gz':digest})
                self.assertEqual(path.read_bytes(),original)

    def test_wrong_cache_is_rejected_before_normalized_file_is_created(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'caches').mkdir();(root/'caches/normal.jsonl').write_bytes(b'wrong')
            with self.assertRaises(ValueError):normalize_prior_caches(root,{'caches/normal.jsonl.gz':'0'*64})
            self.assertFalse((root/'caches/normal.jsonl.gz').exists())

    def test_missing_cache_and_escaping_paths_fail_before_workers(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):normalize_prior_caches(directory,{'caches/missing.jsonl.gz':'0'*64})
            with self.assertRaises(ValueError):normalize_prior_caches(directory,{'../escape.jsonl.gz':'0'*64})


if __name__=='__main__':unittest.main()
