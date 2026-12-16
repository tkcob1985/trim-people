# 監視カメラデータ削減  Copyright (C) 2026 karry(tkcob)
# SPDX-License-Identifier: AGPL-3.0-or-later
"""ファイル名から録画の日時を読む(tp.name_datetime、0.9.102)。書き方を足したら、ここに例を足す。"""
import datetime
import unittest

from tests.helpers import tp

NOW = datetime.datetime(2026, 12, 3, 12, 0, 0)

OK = {
    "cam-20261203-143015-001.mp4": "2026-12-03T14:30:15",        # -YYYYMMDD-HHMMSS-
    "2026-12-03_14-30-15.mp4": "2026-12-03T14:30:15",            # YYYY-MM-DD_HH-MM-SS
    "ch1_20261203143015.mp4": "2026-12-03T14:30:15",             # _YYYYMMDDHHMMSS
    "ch01_20261203_143015.mp4": "2026-12-03T14:30:15",
    "2026-12-03 14.30.15.mp4": "2026-12-03T14:30:15",
    "2026.12.03_14:30:15.mp4": "2026-12-03T14:30:15",
    "20261203T143015.mp4": "2026-12-03T14:30:15",
    "ch01_20261203143015_20261203150000.mp4": "2026-12-03T14:30:15",   # 始まり_終わり
    "cam/2026-12-02/2026-12-02_23-59-59.MP4": "2026-12-02T23:59:59",
    "20261203_235959.mp4": "2026-12-03T23:59:59",                # 今日の中なら時刻が先でもよい(時計のずれ)
}
NG = {
    "IMG_0001.mp4": "対応していません",
    "120261203143015.mp4": "対応していません",                   # 前に数字が続く
    "2026120314301599.mp4": "対応していません",                  # 後ろに数字が続く
    "2026-12_03-14-30-15.mp4": "対応していません",               # 日付の中の区切りがそろっていない
    "20261203.mp4": "時刻が読めません",
    "2026-12-03_cam1.mp4": "時刻が読めません",
    "2026-13-03_14-30-15.mp4": "あり得ません",
    "20260230_120000.mp4": "あり得ません",
    "2026-12-03_25-00-00.mp4": "あり得ません",
    "2026-12-03_14-61-00.mp4": "あり得ません",
    "1999-01-01_00-00-00.mp4": "古すぎます",
    "20261204_000000.mp4": "今日より先",
    "20261203_143015_20261201_100000.mp4": "違う日時が 2 つ",   # 2 つ目が前
    "20261203_143015_20261210_100000.mp4": "違う日時が 2 つ",   # 1 日より後
}


CAMS = {
    "玄関横-20261128-122032-1795836032340-3.mp4": "玄関横",
    "test2/冷蔵庫G2-20261001-175433-1790844873975-3.mp4": "冷蔵庫G2",
    "ch01_20261203143015_20261203150000.mp4": "ch01",
    "Front Door 2026-12-03 14.30.15.mp4": "Front Door",
    "cam-1_2026-12-03.mp4": "cam-1",                             # 時刻が無くても日付より前を使う
    "\u304b\u3099レージ-20261203-143015.mp4": "がレージ",          # Mac の分かれた濁点
    "20261203_143015.mp4": "", "2026-12-03_cam1.mp4": "", "IMG_0001.mp4": "",   # 分からない
}


class TestNameDatetime(unittest.TestCase):
    def test_camera_name(self):
        for name, want in CAMS.items():
            with self.subTest(name=name):
                self.assertEqual(tp.camera_name(name), want)

    def test_ok(self):
        for name, want in OK.items():
            with self.subTest(name=name):
                self.assertEqual(tp.name_datetime(name, now=NOW), {"dt": want})

    def test_ng(self):
        for name, why in NG.items():
            with self.subTest(name=name):
                r = tp.name_datetime(name, now=NOW)
                self.assertNotIn("dt", r)
                self.assertIn(why, r["error"])


class TestSplitGroups(unittest.TestCase):
    """連結書き出しを日付・月ごとに分ける(tp.split_groups、0.9.104)。"""
    NAMES = ["a/cam-20261128-125031-1.mp4", "a/cam-20261001-122119-1.mp4", "b/2026-11-28_08-00-00.mp4",
             "IMG_0001.mp4", "cam-20261001-132118-1.mp4"]

    def test_day(self):
        g, bad = tp.split_groups(self.NAMES, "day")
        self.assertEqual(g, [("2026-10-01", [1, 4]), ("2026-11-28", [0, 2])])   # 日付の古い順、中は選んだ順
        self.assertEqual([i for i, _ in bad], [3])

    def test_month(self):
        g, bad = tp.split_groups(self.NAMES[:3], "month")
        self.assertEqual(g, [("2026-10", [1]), ("2026-11", [0, 2])])
        self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main()
