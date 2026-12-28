import unittest
from scripts.maintenance.kaggle_point_detection_audit import diagnostic_slots,validate


class PointAuditTests(unittest.TestCase):
    def test_diagnostic_slots_are_existing_observations_not_injected_GT(self):
        r=dict(timestamps_s=[0.,.2,.4,.6,.8,1.],native_pts_s=[0.,.1,.2,.3,.4,.5,.6,.7,.8,.9,1.]);slots,impact=diagnostic_slots(r,dict(status='accepted_point',point_frame=5));self.assertEqual(impact,.5);self.assertEqual(slots,[2,3,4])
        self.assertEqual(diagnostic_slots(r,dict(status='accepted_author_normal_clip'))[0],[0,3,5])

    def test_boundary_rejects_protected_and_wrong_role(self):
        items=[dict(video_id=str(i),role='training',source=['s',str(i)],declared_media_sha256=str(i)) for i in range(4)];validate(items,items,[])
        with self.assertRaises(ValueError):validate(items,items,[dict(source=['s','1'])])
        bad=[dict(i) for i in items];bad[0]['role']='validation'
        with self.assertRaises(ValueError):validate(bad,items,[])


if __name__=='__main__':unittest.main()
