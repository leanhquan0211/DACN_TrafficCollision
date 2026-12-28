import io
import unittest
from scripts.maintenance.ffmpeg_pixel_contract import read_frame


class RawFrameIntegrity(unittest.TestCase):
    def test_short_pipe_reads_are_reassembled_without_losing_frame_boundaries(self):
        class ShortReads(io.BytesIO):
            def read(self,n=-1):return super().read(min(n,2))
        stream=ShortReads(b'abcdefgh1234')
        self.assertEqual(read_frame(stream,6),b'abcdef')
        self.assertEqual(read_frame(stream,6),b'gh1234')
        self.assertIsNone(read_frame(stream,6))

    def test_partial_final_frame_is_rejected(self):
        stream=io.BytesIO(b'12345')
        with self.assertRaisesRegex(ValueError,'Truncated'):read_frame(stream,6)


if __name__=='__main__':unittest.main()
