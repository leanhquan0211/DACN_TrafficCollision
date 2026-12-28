"""Synthetic scope/lock/uncapped-event checks, executed on Kaggle only."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import src.cloud_locked_finalization as finalizer


def fixture():
    items=[];records={};bank={};cohorts={};cpos=[];cneg=[];npos=[];nneg=[]
    definitions=[('cpos',31,True,1.),('cneg',76,False,3662.0535278874136/76),('npos',217,True,1.),('nneg',9,False,237.24/9)]
    groups={'cpos':cpos,'cneg':cneg,'npos':npos,'nneg':nneg}
    for prefix,count,positive,duration in definitions:
        for index in range(count):
            vid=f'{prefix}{index}';groups[prefix].append(vid);native=[round(i*.125,6) for i in range(int(duration/.125)+1)]
            record=dict(frame_indices=list(range(len(native))),timestamps_s=native,native_pts_s=native)
            items.append(dict(video_id=vid,is_positive=positive,status='protected_eval_positive' if positive else 'protected_eval_normal',source=['ACCIDENT' if positive else 'UA-DETRAC',vid],declared_duration_s=duration,impact_frame=2 if positive else None))
            probabilities=[0.]*len(native)
            if positive:probabilities[2:4]=[.9,.7]
            elif prefix=='cneg' and index==0:probabilities[:8]=[.9,.7]*4
            records[vid]=record;bank[vid]=dict(probabilities=probabilities,phase_s=None)
    cohorts=dict(v033_cohort_c_strict=cpos[:26]+cneg,e4_new_test_full=npos+nneg,e4_new_test_temporal_clean=npos+nneg[:3])
    return dict(records=items,cohorts=cohorts,cohort_c_video_level_ids=cpos+cneg),records,{'expert_frame':bank}


class LockedFinalContinuationTests(unittest.TestCase):
    def evaluate(self,out,lock,final,records,bank):
        profile=dict(ensemble='expert_frame',high=.5,cooldown_s=0.,phase_gate=False,decision='causal_peak')
        profiles=dict(Primary=profile,Secondary=profile)
        with patch.object(finalizer,'predict',return_value={}),patch.object(finalizer,'ensembles',return_value=(bank,{})),contextlib.redirect_stdout(io.StringIO()):
            return finalizer.evaluate_locked_final(SimpleNamespace(legacy=None),final,records,[],dict(modes=['expert_frame'],seeds=[42]),profiles,{},lock,out)
    def test_original_scopes_uncapped_alerts_and_strict_video_separation(self):
        final,records,bank=fixture()
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory);lock=out/'locked.json';lock.write_text(json.dumps(dict(status='LOCKED_BEFORE_FINAL_MEDIA_READ',test_feature_reads_for_selection=0)))
            with patch.object(finalizer,'require_kaggle_compute'):report=self.evaluate(out,lock,final,records,bank)
            strict=report['cohorts']['v033_cohort_c_strict']['Primary'];new=report['cohorts']['e4_new_test_full']['Primary']
            self.assertEqual((strict['tp'],strict['fp'],strict['fn']),(26,4,0))
            self.assertEqual((new['tp'],new['fp'],new['fn']),(217,0,0))
            self.assertEqual(report['cohort_c_video_level']['Primary']['tp'],31)
            self.assertEqual(report['cohort_c_video_level']['Primary']['fp'],1)
            self.assertAlmostEqual(strict['false_alerts_per_hour'],4*3600/3662.0535278874136)
            self.assertTrue(report['target_met']['Primary'])
    def test_cannot_inflate_scores_by_dropping_a_positive(self):
        final,records,bank=fixture();final['cohorts']['e4_new_test_full'].pop(0)
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory);lock=out/'locked.json';lock.write_text(json.dumps(dict(status='LOCKED_BEFORE_FINAL_MEDIA_READ',test_feature_reads_for_selection=0)))
            with patch.object(finalizer,'require_kaggle_compute'),self.assertRaisesRegex(ValueError,'Frozen final GT scope changed'):self.evaluate(out,lock,final,records,bank)
    def test_no_final_prediction_before_a_valid_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory);lock=out/'locked.json';lock.write_text(json.dumps(dict(status='UNLOCKED',test_feature_reads_for_selection=0)))
            with patch.object(finalizer,'require_kaggle_compute'),patch.object(finalizer,'predict') as predict,self.assertRaisesRegex(ValueError,'original untuned validation lock'):
                finalizer.evaluate_locked_final(None,None,None,None,None,None,None,lock,out)
            predict.assert_not_called()
    def test_local_continuation_rejected_before_model_or_source_access(self):
        from scripts.maintenance.resume_multimodal_final import run
        with patch.dict('os.environ',{'KAGGLE_KERNEL_RUN_TYPE':''}),self.assertRaisesRegex(RuntimeError,'KAGGLE_ONLY_COMPUTE'):run(None)


if __name__=='__main__':unittest.main()
