import copy
import hashlib
from pathlib import Path
import tempfile
import unittest
import zipfile
import numpy as np
from scripts.maintenance.kaggle_e4_parity_probe import encode_array,decode_array,materialize


class PixelTensorProbe(unittest.TestCase):
    def test_float32_roundtrip_is_bit_exact_for_noncontiguous_input(self):
        value=np.arange(120,dtype=np.float32).reshape(3,4,10)[:,:,::2]
        self.assertTrue(np.array_equal(decode_array(encode_array(value)),value))

    def test_wrong_sha_or_shape_cannot_be_used_as_reference(self):
        value=encode_array(np.arange(12,dtype=np.float32).reshape(3,4))
        for changed in [dict(value,sha256='0'*64),dict(value,shape=[3,5]),dict(value,dtype='float64')]:
            with self.subTest(changed=changed['shape']):
                with self.assertRaises(ValueError):decode_array(changed)

    def test_reference_budget_is_checked_before_decompression(self):
        with self.assertRaisesRegex(ValueError,'budget'):
            decode_array(dict(shape=[5_000_001],dtype='float32-le',sha256='0'*64,zlib_b64='invalid'))

    def test_archive_and_expanded_mount_materialize_same_verified_bytes(self):
        data=b'verified immutable source';sha=hashlib.sha256(data).hexdigest()
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);archive=root/'mount.zip'
            with zipfile.ZipFile(archive,'w') as z:z.writestr('code/app_best.pt',data)
            materialize(root,'app_best.pt',sha,root/'first.pt')
            expanded=root/'expanded';expanded.mkdir();(expanded/'app_best.pt').write_bytes(data)
            materialize(expanded,'app_best.pt',sha,root/'second.pt')
            self.assertEqual((root/'first.pt').read_bytes(),(root/'second.pt').read_bytes())

    def test_conflicting_mount_and_traversal_are_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'app_best.pt').write_bytes(b'wrong')
            with self.assertRaisesRegex(ValueError,'Conflicting'):
                materialize(root,'app_best.pt',hashlib.sha256(b'right').hexdigest(),root/'result.pt')
            with self.assertRaisesRegex(ValueError,'Flat'):
                materialize(root,'../secret','0'*64,root/'result.pt')


if __name__=='__main__':unittest.main()
