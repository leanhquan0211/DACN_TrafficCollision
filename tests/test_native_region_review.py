import unittest
from scripts.maintenance.kaggle_native_region_review import map_author_box,crop_bounds,frame_targets


class RegionTests(unittest.TestCase):
    def test_letterbox_mapping_and_bounds(self):
        self.assertEqual(map_author_box([0.,.25,1.,.75],1920,1080),[0.,345.,960.,615.]);box=map_author_box([.738,.178,.764,.203],1280,720);crop=crop_bounds(box);self.assertGreaterEqual(crop[0],0);self.assertLessEqual(crop[2],960);self.assertGreaterEqual(crop[2]-crop[0],128)
        with self.assertRaises(ValueError):map_author_box([0.,0.,0.,.5],1920,1080)

    def test_exact_author_native_frame_and_no_eof_insertion(self):
        native=[i/10 for i in range(31)];self.assertEqual(frame_targets(native,15)[4],15);self.assertIsNone(frame_targets(native,0)[0]);self.assertIsNone(frame_targets(native,30)[-1])


if __name__=='__main__':unittest.main()
