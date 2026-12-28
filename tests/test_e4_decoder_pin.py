import ast
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from scripts.maintenance.prepare_e4_decoder_pin import make_wrapper


class DecoderPinContract(unittest.TestCase):
    def exercise(self,mismatch=False,file_reference=False,version='5.0.0'):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);worker=root/'frozen_worker.py';worker.write_text('pass\n',encoding='utf-8')
            manifest=root/'manifest.json';manifest.write_text(json.dumps(dict(videos=[dict(video_id='dev')])));evidence=root/'pixels.json'
            frame=np.arange(12,dtype=np.uint8).reshape(2,2,3);expected='0'*64 if mismatch else hashlib.sha256(frame.tobytes()).hexdigest()
            class Capture:
                def __init__(self,*args):self.done=False
                def isOpened(self):return True
                def getBackendName(self):return 'FIXTURE'
                def read(self):
                    if self.done:return False,None
                    self.done=True;return True,frame
                def release(self):pass
            fake=SimpleNamespace(__file__=str(root/'cv2/__init__.py'),__version__=version,VideoCapture=Capture,getBuildInformation=lambda:'fixture only')
            pixels={'dev':[expected]}
            if file_reference:
                reference=root/'large_reference.json';reference.write_text(json.dumps(pixels),encoding='utf-8');pixels=reference
            source=make_wrapper(root,[str(worker),'--manifest',str(manifest)],pixels,root,evidence,required_version=version)
            ast.parse(source)
            original_argv=sys.argv[:];original_path=sys.path[:]
            try:
                with patch.dict(sys.modules,{'cv2':fake}):exec(source,{'__name__':'__main__'})
            finally:sys.argv=original_argv;sys.path[:]=original_path
            return json.loads(evidence.read_text())

    def test_fresh_wrapper_records_matching_pixels(self):
        result=self.exercise();self.assertEqual(result['checks'][0]['mismatching_frames'],[])
        self.assertEqual(result['checks'][0]['frames'],1)

    def test_mismatched_pixels_are_retained_as_failed_parity_evidence(self):
        result=self.exercise(True);self.assertEqual(result['checks'][0]['mismatching_frames'],[0])

    def test_pixel_manifest_is_read_from_file_not_embedded_in_process_arguments(self):
        result=self.exercise(file_reference=True);self.assertEqual(result['checks'][0]['mismatching_frames'],[])

    def test_candidate_version_is_explicit_without_changing_default_legacy_policy(self):
        result=self.exercise(file_reference=True,version='4.11.0');self.assertEqual(result['opencv'],'4.11.0')


if __name__=='__main__':unittest.main()
