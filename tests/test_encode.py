"""圧縮の指定(encode_args)のテスト。動画は作らず、GPU の有無は差し替えて確かめる。"""
import unittest
from unittest import mock

from tests.helpers import tp


def _avail(quality: bool):
    return {"gpu": {"vendor": "videotoolbox", "label": "Apple(VideoToolbox)", "codecs": ["h264", "h265"],
                    "quality": quality}, "cpu_codecs": ["h264", "h265"]}


class EncodeArgsTest(unittest.TestCase):
    def args(self, quality, **enc):
        with mock.patch.object(tp, "hw_encoders", return_value=_avail(quality)):
            return tp.encode_args({"hw": "gpu", **enc})

    def test_vt_quality_mode(self):
        """Apple シリコン: 画質優先も GPU(-q:v)"""
        a = self.args(True, mode="crf")
        self.assertIn("h264_videotoolbox", a)
        self.assertIn("-q:v", a)

    def test_vt_without_quality_falls_back_to_cpu(self):
        """Intel の Mac(0.9.139): -q:v が使えない GPU では、画質優先だけ CPU で圧縮する"""
        a = self.args(False, mode="crf")
        self.assertIn("libx264", a)
        self.assertNotIn("-q:v", a)
        b = self.args(False, mode="vbr", bitrate=3000)
        self.assertIn("h264_videotoolbox", b)
        c = self.args(False, mode="crf", codec="h265")
        self.assertIn("libx265", c)


if __name__ == "__main__":
    unittest.main()
