import unittest
import numpy as np
from src.scene_visual_features import parse_selection,SelectionLogParser,pack_features,unpack_features,DIMENSIONS


class VisualFeatureTests(unittest.TestCase):
    def test_source_index_and_rational_pts(self):
        line='[Parsed_select_0 @ abc] n:53.000000 pts:163072.000000 t:13.270833 -> select:1.000000 select_out:0'
        result=parse_selection(line,'1/12288');self.assertEqual(result[:2],(53,163072));self.assertAlmostEqual(result[2],163072/12288)
    def test_rejected_frame_has_no_metadata(self):
        self.assertIsNone(parse_selection('[Parsed_select_0 @ a] n:2.000000 pts:3.000000 t:0.1 -> select:0.000000 select_out:-1','1/30'))
        self.assertIsNone(parse_selection('unrelated log n:1 pts:1','1/30'))
    def test_interleaved_log_calls_preserve_all_source_metadata(self):
        parser=SelectionLogParser('1/30')
        self.assertEqual(parser.feed('[Parsed_select_0] n:0.000000 pts:3.000000 t:0.100000 ->'),[])
        self.assertEqual(parser.feed('[h264] unrelated thread message\n'),[])
        self.assertEqual(parser.feed(' select:1.000000 select_out:0\n'),[(0,3,.1)])
        self.assertEqual(parser.feed('n:1.000000 pts:6.000000 t:0.200000 -> select:0.000000 select_out:-1\n'),[])
        self.assertEqual(parser.records,2)
        self.assertEqual(parser.native_pts_ticks,[3,6])
    def test_quantized_tensor_roundtrip_and_shape_guard(self):
        x=np.linspace(-2,2,2*DIMENSIONS,dtype=np.float32).reshape(2,DIMENSIONS);r=unpack_features(pack_features(x),2)
        self.assertTrue(np.array_equal(r,x.astype(np.float16).astype(np.float32)))
        with self.assertRaises(ValueError):unpack_features(pack_features(x),3)
    def test_nonfinite_features_rejected(self):
        with self.assertRaises(ValueError):pack_features(np.full((1,DIMENSIONS),float('nan')))


if __name__=='__main__':unittest.main()
