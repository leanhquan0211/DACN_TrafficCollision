import unittest
from src.explicit_video_decoder import color_contract


class ExplicitDecoderTests(unittest.TestCase):
    def test_metadata_and_legacy_are_distinct(self):
        source=dict(pix_fmt='yuv420p',color_space='bt709',color_range='tv')
        self.assertEqual(color_contract(source,'metadata_sdr')['matrix'],'bt709')
        self.assertEqual(color_contract(source,'legacy_bt601_limited')['matrix'],'bt601')
    def test_full_range_not_silently_limited(self):
        self.assertEqual(color_contract(dict(pix_fmt='yuvj420p'),'metadata_sdr')['input_range'],'pc')
        self.assertEqual(color_contract(dict(pix_fmt='yuv420p',color_range='pc'),'metadata_sdr')['input_range'],'pc')
    def test_unvalidated_formats_fail(self):
        for data in [dict(pix_fmt='yuv420p10le'),dict(pix_fmt='yuv420p',color_transfer='smpte2084'),
                     dict(pix_fmt='yuv420p',color_space='bt2020nc'),dict(pix_fmt='yuv420p',tags=dict(rotate='90'))]:
            with self.assertRaises(ValueError):color_contract(data,'metadata_sdr')


if __name__=='__main__':unittest.main()
