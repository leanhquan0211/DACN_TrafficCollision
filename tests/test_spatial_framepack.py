import copy
import re
import subprocess
import unittest
from src.training_platform_guard import require_kaggle_compute


class FramepackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):require_kaggle_compute()

    def test_geometry_matches_actual_ffmpeg_rounding_and_bgr_pad(self):
        from src.spatial_framepack import letterbox_geometry
        from src.explicit_video_decoder import tools
        ffmpeg,_=tools()
        for width,height in [(1920,1080),(1280,718),(854,384),(2390,1330),(400,296)]:
            command=[ffmpeg,'-hide_banner','-loglevel','verbose','-f','lavfi','-i',f'color=c=red:s={width}x{height}:r=1','-filter_threads','1','-vf','scale=960:960:force_original_aspect_ratio=decrease,format=bgr24,pad=960:960:(ow-iw)/2:(oh-ih)/2:color=0x727272','-frames:v','1','-f','null','-'];r=subprocess.run(command,capture_output=True,text=True,check=True);match=re.search(r'w:(\d+) h:(\d+) -> w:960 h:960 x:(\d+) y:(\d+)',r.stderr)
            self.assertIsNotNone(match);observed=tuple(map(int,match.groups()));g=letterbox_geometry(width,height);self.assertEqual(observed,(g['width'],g['height'],g['x'],g['y']))

    def test_png_exact_roundtrip(self):
        from src.spatial_framepack import encode_bgr_png,decode_png_bgr
        raw=bytes(range(12));png,bgrsha,pngsha=encode_bgr_png(raw,size=2);self.assertEqual(decode_png_bgr(png,pngsha,bgrsha,size=2),raw)
        with self.assertRaises(ValueError):decode_png_bgr(png,'wrong',bgrsha,size=2)

    def test_corrected_point_and_previous_remain_inputs_not_new_labels(self):
        from src.spatial_framepack import examples_for
        r=dict(role='training',source=['s','v'],media_sha256='media',video_id='v',status='accepted_point',native_pts_s=[i*.1 for i in range(20)],frame_indices=[0,2,4,6,8,10,12,14,16,18],timestamps_s=[i*.2 for i in range(10)],point_timestamp_s=.5);item=dict(video_id='v',role='training',source=['s','v'],declared_media_sha256='media',status='accepted_point',point_frame=5,provenance='user_verified_point_bound_to_media_sha');rows=examples_for(r,item,[],'cache');self.assertEqual(len(rows),1);self.assertEqual(rows[0]['native_frame_index'],6);self.assertEqual(rows[0]['previous_native_frame_index'],4);self.assertEqual(rows[0]['author_point_native_frame'],5)
        normal=copy.deepcopy(r);normal['status']='accepted_author_normal_clip';normal['point_timestamp_s']=None;ni={**item,'status':'accepted_author_normal_clip'};rows=examples_for(normal,ni,[],'cache');self.assertEqual(len(rows),8);self.assertEqual(len({row['observation_index'] for row in rows}),8);self.assertTrue(all(row['label']==0 for row in rows))


if __name__=='__main__':unittest.main()
