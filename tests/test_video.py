# 監視カメラデータ削減  Copyright (C) 2026 karry(tkcob)
# SPDX-License-Identifier: AGPL-3.0-or-later  (全文は LICENSE。このプログラムは無保証です)
"""動画まわり: 破損チェック・書き出し・キーフレーム。試験用の動画をその場で作る(数秒)。"""
import itertools
import subprocess
import tempfile
import unittest
from unittest import mock
from pathlib import Path

from tests.helpers import NoBoxModel, ffmpeg, make_clip, make_vfr_clip, tp


def duration(path: Path) -> float:
    import cv2
    cap = cv2.VideoCapture(str(path))
    n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS) or 1
    cap.release()
    return n / fps


class TestVideo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name)
        cls.clean = make_clip(d / "clean.mp4", seconds=10, gop=20)
        cls.broken = make_clip(d / "broken.mp4", seconds=10, gop=20, drop=(45, 145), codec="libx265")   # 2 秒台と 7 秒台が壊れる
        cls.audio = make_clip(d / "audio.mp4", seconds=10, gop=20, audio=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_keyframes(self):
        """キーフレームの時刻を正しく読める。"""
        keys = tp.keyframe_times(ffmpeg(), self.clean)
        self.assertEqual(len(keys), 10)                       # 1 秒ごと(20 コマ間隔・20 fps)
        self.assertAlmostEqual(keys[1] - keys[0], 1.0, places=2)

    def test_keyframe_usable(self):
        """最初の部分だけでキーフレーム方式が使えるかを決める(0.9.183)。最初の limit 秒だけ読める。
        キーが 1 秒おきなら解析間隔 1 秒で使える。4 秒おきなら使えない(全体を読まない)。短い録画は確かめない。"""
        keys = tp.keyframe_times(ffmpeg(), self.clean, limit=3.0)
        self.assertTrue(keys and max(keys) < 3.0 + 1e-6 and len(keys) <= 4, keys)
        sparse = make_clip(Path(self.tmp.name) / "sparse.mp4", seconds=10, gop=80)   # キーが 4 秒おき
        with mock.patch.object(tp, "KF_PROBE_SEC", 4.5):
            self.assertTrue(tp.keyframe_usable(ffmpeg(), self.clean, 1.0, 10.0))
            self.assertFalse(tp.keyframe_usable(ffmpeg(), sparse, 1.0, 10.0))
            self.assertTrue(tp.keyframe_usable(ffmpeg(), sparse, 4.0, 10.0), "解析間隔 4 秒なら使える")
            self.assertTrue(tp.keyframe_usable(ffmpeg(), sparse, 1.0, 9.0), "確かめる長さの 2 倍以下は確かめない")

    def test_keyframes_progress(self):
        """キーフレームの時刻を調べながら進み具合を知らせる(0.9.179)。結果は知らせないときと同じ。
        progress が例外を投げたら読むのをやめる(取り消し)。"""
        seen = []
        with mock.patch.object(tp.time, "time", side_effect=itertools.count(0, 1.0)):   # 0.5 秒ごとの間引きを毎回にする
            keys = tp.keyframe_times(ffmpeg(), self.clean, progress=seen.append, duration=10.0)
        self.assertEqual(keys, tp.keyframe_times(ffmpeg(), self.clean))
        self.assertTrue(seen and all(0 <= f <= 1 for f in seen) and seen == sorted(seen))
        self.assertGreater(seen[-1], 0.8)

        def stop(f):
            raise RuntimeError("取り消し")
        with mock.patch.object(tp.time, "time", side_effect=itertools.count(0, 1.0)):
            with self.assertRaises(RuntimeError):
                tp.keyframe_times(ffmpeg(), self.clean, progress=stop, duration=10.0)

    def test_damage_clean(self):
        """壊れていない動画では破損チェックが 0 か所で、コマの速さは一定(20 コマ/秒の 1 区間)。"""
        d = tp.find_damage(ffmpeg(), self.clean)
        self.assertEqual(d["spots"], [])
        self.assertEqual(len(d["rates"]), 1)
        self.assertAlmostEqual(d["rates"][0][2], 20, delta=0.5)
        self.assertEqual(d["suspects"], 0)

    def test_damage_broken(self):
        """コマを抜いた動画では壊れた箇所が見つかり、全体を解読する方法(damaged_gops)の判定に含まれる。"""
        d = tp.find_damage(ffmpeg(), self.broken)
        self.assertGreater(len(d["spots"]), 0)
        keys = tp.keyframe_times(ffmpeg(), self.broken)
        full = tp.damaged_gops(ffmpeg(), self.broken, [[0, 11]], keys)
        for a, b in d["spots"]:
            self.assertTrue(any(fa <= a + 1e-3 and b <= fb + 1e-3 for fa, fb in _merge(full)),
                            f"{a}〜{b} は全体解読の判定 {full} に無い")

    def test_damage_spots_are_tight(self):
        """破損チェックの範囲は、壊れたコマから次のキーフレームまでだけ(0.9.218)。書き出しはそれを調べ直さずに使う。"""
        ff = ffmpeg()
        seen = []
        d = tp.find_damage(ff, self.broken, progress=seen.append)
        self.assertEqual(len(d["spots"]), 2, d["spots"])
        for (a, b), t in zip(d["spots"], (2.25, 7.25)):      # 45 コマ目・145 コマ目が抜けている
            self.assertTrue(t - 0.06 <= a <= t + 0.01, d["spots"])
            self.assertAlmostEqual(b, int(t) + 1, places=2)
        self.assertTrue(seen and all(0 <= p <= 1 for p in seen) and max(seen) == 1.0, seen)
        keys = tp.keyframe_times(ff, self.broken)
        segs = [[keys[0], keys[-1] + 10]]
        want = tp.damage_holes(ff, self.broken, segs, keys, d["spots"])
        with mock.patch.object(tp, "_probe_gop", side_effect=AssertionError("調べ直した")):
            got = tp.known_holes(ff, self.broken, segs, keys, d)
            self.assertEqual(tp.known_holes(ff, self.broken, [[keys[4], keys[5]]], keys, d), [])   # 残す区間の外
        self.assertEqual(len(got), len(want))
        for (a, b), (x, y) in zip(got, want):
            self.assertAlmostEqual(a, x, places=2)
            self.assertIn(b, keys)                           # 終わりはキーフレームちょうど
            self.assertEqual(b, y)

    def test_export_copy(self):
        """高速モードで指定した区間だけを書き出せる。"""
        out = Path(self.tmp.name) / "out_copy.mp4"
        tp.export(self.clean, out, [(1.0, 3.0), (6.0, 8.0)], copy=True)
        self.assertTrue(out.exists())
        self.assertAlmostEqual(duration(out), 4.0, delta=1.2)   # キーフレームに揃えるので多少ずれる

    def test_export_reencode_with_audio(self):
        """標準モード(圧縮し直し)で音声付きの動画を書き出せる。"""
        out = Path(self.tmp.name) / "out_enc.mp4"
        tp.export(self.audio, out, [(1.0, 3.0), (6.0, 8.0)], copy=False)
        self.assertAlmostEqual(duration(out), 4.0, delta=0.3)
        self.assertTrue(tp.has_audio(ffmpeg(), out))

    def test_export_reencode_downscale(self):
        """標準モードで解像度を下げて書き出せる(縦横の比は元のまま)。元より大きい指定では大きくしない。"""
        import cv2
        d = Path(self.tmp.name)
        big = make_clip(d / "big.mp4", seconds=3, gop=20, size="1600x1200")

        def size(p):
            cap = cv2.VideoCapture(str(p))
            wh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            return wh
        out = d / "out_720.mp4"
        tp.export(big, out, [(0.5, 2.5)], copy=False, enc={"height": 720})
        self.assertEqual(size(out), (960, 720))
        self.assertAlmostEqual(duration(out), 2.0, delta=0.3)
        out2 = d / "out_small.mp4"                       # 元が 240p なら 720 を指定しても元のまま
        tp.export(self.clean, out2, [(1.0, 3.0)], copy=False, enc={"height": 720})
        self.assertEqual(size(out2), (320, 240))

    def test_out_height(self):
        """縮小する高さ: 選択肢の中で元より小さいときだけ。不正な値は元のまま(0)。"""
        self.assertEqual(tp.out_height({"height": 720}, 1440), 720)
        self.assertEqual(tp.out_height({"height": 1080}, 1080), 0)
        self.assertEqual(tp.out_height({"height": 1080}, 720), 0)
        self.assertEqual(tp.out_height({"height": 500}, 1440), 0)
        self.assertEqual(tp.out_height({"height": "x"}, 1440), 0)
        self.assertEqual(tp.out_height(None, 1440), 0)

    def test_export_copy_removes_damage(self):
        """高速モードで壊れた区間を含む範囲を書き出すと、壊れた部分が除かれて解読エラーが出ない。"""
        out = Path(self.tmp.name) / "out_broken.mp4"
        info = tp.export(self.broken, out, [(0.0, 10.0)], copy=True)
        self.assertGreater(info.get("removed", 0), 0)
        r = subprocess.run([ffmpeg(), "-v", "error", "-i", str(out), "-f", "null", "-"],
                           capture_output=True, text=True)
        self.assertNotIn("[hevc", r.stderr)

    def test_export_copy_uses_damage(self):
        """高速モードは、渡した破損チェックの結果で壊れた所を除く(全部のコマは調べない。0.9.214)。
        除くのは、コマが抜けた所から次のキーフレームまでだけ。前後の壊れていない区間は残す(0.9.217)。"""
        ff = ffmpeg()
        keys, d = tp.keyframe_times(ff, self.broken), tp.find_damage(ff, self.broken)
        segs = [[keys[0], keys[-1] + 10]]
        full = tp.damaged_gops(ff, self.broken, segs, keys)
        with mock.patch.object(tp, "damaged_gops", side_effect=AssertionError("全部のコマを調べた")):
            holes = tp.damage_holes(ff, self.broken, segs, keys, d["spots"])
            # 45 コマ目・145 コマ目(2.25 秒・7.25 秒)が抜けている
            self.assertEqual(len(holes), 2, holes)
            for (a, b), t in zip(holes, (2.25, 7.25)):
                self.assertTrue(t - 0.06 <= a <= t + 0.01, holes)
                self.assertAlmostEqual(b, int(t) + 1, places=2)
            self.assertEqual(tp.damage_holes(ff, self.broken, segs, keys, []), [])
            self.assertEqual(tp.damage_holes(ff, self.broken, [[keys[4], keys[5]]], keys, d["spots"]), [])   # 残す区間の外
            out = Path(self.tmp.name) / "out_quick.mp4"
            info = tp.export(self.broken, out, [(0.0, 10.0)], copy=True, damage=d)
        self.assertEqual(info["removed"], 2)
        self.assertLess(info["removed_sec"], 1.7)
        self.assertGreater(duration(out), 8.2)
        r = subprocess.run([ff, "-v", "error", "-i", str(out), "-f", "null", "-"], capture_output=True, text=True)
        self.assertNotIn("[hevc", r.stderr)
        # 全体が壊れていると言われても・全部のコマを調べた結果からでも、除く所は同じ
        self.assertEqual(tp.damage_holes(ff, self.broken, segs, keys, [[0.0, 10.0]]), holes)
        self.assertEqual(tp.damage_holes(ff, self.broken, segs, keys, full), holes)

    def test_long_expressions(self):
        """項がとても多い式も ffmpeg が受け付ける(0.9.216。以前は 100 個前後から書き出し全体が失敗した)。"""
        import random
        for n in (1, 8, 9, 100, 500):
            self.assertEqual(eval(tp.sum_expr(str(i) for i in range(n))), n * (n - 1) // 2)
        self.assertEqual(tp.sum_expr([]), "")
        rnd = random.Random(1)
        env = {"mod": lambda a, b: a % b, "between": lambda x, a, b: int(a <= x <= b)}
        for every in (1, 3, 10):
            for _ in range(20):
                use = [i for i in range(0, 200, every) if rnd.random() < 0.7]
                e = tp.drop_expr(200, every, use)
                self.assertEqual([n for n in range(200) if not eval(e, dict(env, n=n))], use, e)
        self.assertEqual(tp.drop_expr(50, 1, range(50)), "0")
        self.assertEqual(tp.drop_expr(50, 10, range(0, 50, 10)), "mod(n,10)")
        # 実際に書き出す: 残す区間が 400 個(標準モードのカット・早送り、音声つき。
        # 式が長いので、Windows のコマンドの長さの上限も超える)
        segs = [(i * 0.024, i * 0.024 + 0.012) for i in range(400)]
        for k, enc in enumerate(({"codec": "h264"}, {"codec": "h264", "gap": "fast", "tl": 10})):
            dst = Path(self.tmp.name) / f"long{k}.mp4"
            tp.export(self.audio, dst, segs, enc=enc)
            self.assertGreater(duration(dst), 1.0)

    def test_media_format(self):
        """動画の形式(連結で同じ形式かを見る)を読み取れる(0.9.54)。"""
        with tempfile.TemporaryDirectory() as d:
            v = Path(d) / "v.mp4"
            make_clip(v, seconds=2, gop=10, codec="libx265", audio=True)
            f = tp.media_format(tp.find_ffmpeg(), v)
            self.assertEqual(f["vcodec"], "hevc")
            self.assertTrue(f["width"] and f["height"])
            self.assertTrue(f["pix_fmt"])
            self.assertEqual((f["acodec"], f["ar"], f["ac"]), ("aac", 16000, "mono"))
    def test_export_copy_hevc_tag(self):
        """高速モードで H.265 を書き出すと、形式の印を hvc1 にする(0.9.51)。監視カメラの録画は hev1 で、そのまま写すと
        Mac の QuickTime・Safari(AVFoundation)では再生位置は進むのに絵が出なかった。"""
        d = Path(self.tmp.name)
        hev1 = d / "hev1.mp4"
        subprocess.run([ffmpeg(), "-v", "error", "-y", "-i", str(self.broken), "-c", "copy", "-tag:v", "hev1", str(hev1)], check=True)
        def tag(f):   # 映像の行の形式の印(ファイル名などは見ない)
            err = subprocess.run([ffmpeg(), "-hide_banner", "-i", str(f)], capture_output=True, text=True).stderr
            return next(line for line in err.splitlines() if "Video:" in line)
        self.assertIn("hev1", tag(hev1))
        out = d / "out_hev1.mp4"
        tp.export(hev1, out, [(0.0, 10.0)], copy=True)
        self.assertIn("hvc1", tag(out))
        self.assertNotIn("hev1", tag(out))


def gray_frame_count(path: Path) -> "tuple[int, int]":
    """(全部のコマ数, 灰色一色のコマ数)"""
    r = subprocess.run([ffmpeg(), "-hide_banner", "-v", "error", "-i", str(path), "-map", "0:v:0", "-vf",
                        "scale=64:36:flags=neighbor,signalstats,metadata=print:file=-", "-f", "null", "-"],
                       capture_output=True, text=True)
    n, g, st = 0, 0, None
    for line in r.stdout.splitlines() + ["pts_time:end"]:
        if "pts_time:" in line:
            if st is not None:
                n += 1
                g += tp.is_gray_frame(st)
            st = {}
        elif line.startswith("lavfi.signalstats."):
            k, v = line[len("lavfi.signalstats."):].split("=")
            st[k] = float(v)
    return n, g


class TestGrayFrames(unittest.TestCase):
    """壊れた所で解読器が出す灰色一色のコマを、標準モードの書き出しで前後の正常なコマに置き換える(0.9.39)。
    試験用に、3 秒の映像 → 灰色一色 1 秒 → 3 秒の映像 を作る(本物の壊れた録画の灰色と同じ 128 前後)"""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.src = Path(cls.tmp.name) / "gray.mp4"
        subprocess.run([ffmpeg(), "-v", "error", "-y",
                        "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=20:duration=3",
                        "-f", "lavfi", "-i", "color=c=0x808080:size=320x180:rate=20:duration=1",
                        "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=20:duration=3",
                        "-filter_complex", "[0:v][1:v][2:v]concat=n=3:v=1[v]", "-map", "[v]",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "20", str(cls.src)], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_is_gray_frame(self):
        self.assertTrue(tp.is_gray_frame({"YLOW": 128, "YHIGH": 128, "SATAVG": 0.0}))
        self.assertTrue(tp.is_gray_frame({"YLOW": 124, "YHIGH": 130, "SATAVG": 0.07}))   # 灰色の上に車だけ
        self.assertFalse(tp.is_gray_frame({"YLOW": 80, "YHIGH": 188, "SATAVG": 8.6}))    # 普通の昼
        self.assertFalse(tp.is_gray_frame({"YLOW": 20, "YHIGH": 60, "SATAVG": 0.0}))     # 夜の白黒
        self.assertFalse(tp.is_gray_frame({}))

    def test_damage_ranges(self):
        spots = [[10, 12], [14, 15], [40, 41]]
        self.assertEqual(tp.damage_ranges(spots), [[7, 18], [37, 44]])
        self.assertEqual(tp.damage_ranges(spots, [[0, 5]]), [])
        self.assertEqual(tp.damage_ranges(spots, [[38, 39]]), [[37, 44]])

    def test_gray_spans(self):
        spans = tp.gray_spans(ffmpeg(), self.src, [[0.0, 7.5]])
        self.assertEqual(len(spans), 1)
        self.assertAlmostEqual(spans[0][0], 3.0, delta=0.06)
        self.assertAlmostEqual(spans[0][1], 3.95, delta=0.06)
        # 範囲を途中から始めても時刻は元のまま
        spans2 = tp.gray_spans(ffmpeg(), self.src, [[2.5, 5.0]])
        self.assertAlmostEqual(spans2[0][0], 3.0, delta=0.06)

    def _export(self, gap):
        from unittest import mock
        out = Path(self.tmp.name) / f"out_{gap}.mp4"
        # 灰色は破損チェックで見つかる壊れた箇所の中だけを調べるので、そこに壊れた箇所があることにする
        with mock.patch.object(tp, "find_damage", return_value={"spots": [[3.0, 4.0]]}):
            info = tp.export(self.src, out, [(1.0, 6.0)], enc={"gap": gap, "tl": 10})
        return out, info

    def test_export_reencode_replaces_gray(self):
        """カット: 灰色のコマが無くなり、そのぶん直前のコマが繰り返されて長さとコマ数は変わらない。"""
        _, g0 = gray_frame_count(self.src)
        self.assertEqual(g0, 20)
        out, info = self._export("cut")
        self.assertEqual(info["gray"], 1)
        n, g = gray_frame_count(out)
        self.assertEqual(g, 0)
        self.assertAlmostEqual(n, 100, delta=2)              # 5 秒 × 20 コマ

    def test_export_timelapse_replaces_gray(self):
        """早送りで残す: 灰色のコマを使わず、長さは変わらない。"""
        out, info = self._export("fast")
        self.assertEqual(info["gray"], 1)
        n, g = gray_frame_count(out)
        self.assertEqual(g, 0)
        self.assertAlmostEqual(n / 20, 5 + 2 / 10, delta=0.2)   # 残す 5 秒 + 人がいない 2 秒 ÷ 10


class TestFrameTiming(unittest.TestCase):
    """コマの速さが途中で変わる録画でも、解析の時刻が本当の時刻になるか(2026-11-24 の修正)。"""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.vfr = make_vfr_clip(Path(cls.tmp.name) / "vfr.mp4", ((20, 10), (10, 10)))   # 20 コマ/秒 10 秒 + 10 コマ/秒 10 秒

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_vfr_times(self):
        """途中で 20 → 10 コマ/秒に落ちる 20 秒の動画を 1 秒ごとに解析すると、本当の時刻で 20 サンプルになる。"""
        d = tp.detect(self.vfr, NoBoxModel(), interval=1.0, imgsz=320)
        ts = [t for t, _ in d["motion"]]
        self.assertEqual(len(ts), 20, ts)
        for k, t in enumerate(ts):
            self.assertAlmostEqual(t, k, delta=0.15, msg=f"{k} 番目のサンプルの時刻 {t}")
        self.assertAlmostEqual(d["duration"], 20, delta=0.5)

    def test_frame_rate_spans(self):
        """破損チェックで、コマの速さが 20 → 10 コマ/秒に変わる位置(10 秒)が分かる。"""
        d = tp.find_damage(ffmpeg(), self.vfr)
        self.assertEqual(len(d["rates"]), 2, d["rates"])
        (a0, b0, f0), (a1, b1, f1) = d["rates"]
        self.assertAlmostEqual(f0, 20, delta=1)
        self.assertAlmostEqual(f1, 10, delta=1)
        self.assertAlmostEqual(b0, 10, delta=0.3)
        self.assertEqual(d["spots"], [])          # コマの速さが変わるだけでは「壊れた」扱いにしない

    def test_vfr_chunks_match(self):
        """分割して解析しても、分けない場合と同じ時刻のサンプルになる(区切りは時刻で決める)。"""
        whole = [t for t, _ in tp.detect(self.vfr, NoBoxModel(), interval=1.0, imgsz=320)["motion"]]
        plan = tp.plan_chunks(self.vfr, 1.0, 7.0)
        self.assertGreater(len(plan), 1)
        parts = [tp.detect(self.vfr, NoBoxModel(), interval=1.0, imgsz=320, time_range=r) for r in plan]
        merged = [t for t, _ in tp.merge_chunks(parts)["motion"]]
        self.assertEqual(merged, whole)

    def test_vfr_reencode_timing(self):
        """コマの速さが途中で変わる動画を標準モードで書き出しても、元の時刻どおりの長さになる。
        (以前は「N 枚目 ÷ 平均の速さ」で時刻を振り直していて、20 コマ/秒の部分は遅く、10 コマ/秒の部分は
        速く再生された。0.9.34 で修正)。出力のコマの速さは、いちばん速い部分の 20 コマ/秒にする。"""
        self.assertEqual(tp.output_rate(ffmpeg(), self.vfr, 15.0), 20)
        segs = [(5.0, 8.0), (13.0, 18.0)]                    # 20 コマ/秒で 3 秒 + 10 コマ/秒で 5 秒
        out = Path(self.tmp.name) / "vfr_cut.mp4"
        tp.export(self.vfr, out, segs, copy=False)
        t = tp.packet_times(ffmpeg(), out)
        self.assertAlmostEqual(t[-1] - t[0], 8.0, delta=0.15)
        self.assertAlmostEqual(len(t), 160, delta=3)         # 20 コマ/秒で一定(遅い部分は同じコマを繰り返す)
        out2 = Path(self.tmp.name) / "vfr_tl.mp4"             # 早送り ×10: 3 + 5 秒 + 人がいない 12 秒 ÷ 10
        tp.export(self.vfr, out2, segs, copy=False, enc={"gap": "fast", "tl": 10})
        t2 = tp.packet_times(ffmpeg(), out2)
        self.assertAlmostEqual(t2[-1] - t2[0], 9.2, delta=0.2)


class TestBrokenVideo(unittest.TestCase):
    """大きく壊れた録画(0.9.36)。監視カメラは動画の目次(moov)を先頭に書くので、目次は無事で中身だけが
    壊れる・途中で切れることがある。試験用の動画(2 分・音声付き・目次が先頭)をその場で壊して確かめる。"""
    @classmethod
    def setUpClass(cls):
        import random
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name)
        raw = make_clip(d / "raw.mp4", seconds=120, gop=20, audio=True)
        src = d / "src.mp4"
        subprocess.run([ffmpeg(), "-v", "error", "-y", "-i", str(raw), "-c", "copy", "-movflags", "+faststart", str(src)],
                       check=True, capture_output=True)
        data = src.read_bytes()
        i = data.index(b"mdat") + 4                       # 映像・音声のデータの始まり
        n = len(data) - i
        g = bytearray(data)
        a, b = i + n * 35 // 100, i + n * 65 // 100       # 中ほど(約 42〜78 秒)をでたらめに
        random.seed(1)
        g[a:b] = random.randbytes(b - a)
        cls.garbage = d / "garbage.mp4"
        cls.garbage.write_bytes(bytes(g))
        cls.truncated = d / "truncated.mp4"               # 半分で切れている
        cls.truncated.write_bytes(data[: i + n // 2])
        cls.noindex = d / "noindex.mp4"                    # 目次が壊れている
        h = bytearray(data)
        j = data.index(b"moov")
        h[j - 4: j + 4096] = bytes(4100)
        cls.noindex.write_bytes(bytes(h))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_detect_skips_broken_part(self):
        """中身が壊れた所を飛ばして、後ろの正常な部分も解析する(以前は壊れた所で打ち切っていた)。"""
        d = tp.detect(self.garbage, NoBoxModel(), interval=1.0, imgsz=320)
        ts = [t for t, _ in d["motion"]]
        self.assertGreater(ts[-1], 110, "最後まで解析していない")
        self.assertEqual(len(d["unreadable"]), 1, d["unreadable"])
        a, b = d["unreadable"][0]
        self.assertTrue(30 < a < 50 and 70 < b < 90, d["unreadable"])

    def test_detect_truncated(self):
        """途中で切れている録画は、ある所まで解析し、残りを読めない部分として記録する。"""
        d = tp.detect(self.truncated, NoBoxModel(), interval=1.0, imgsz=320)
        self.assertTrue(d["unreadable"] and d["unreadable"][-1][1] >= 119, d["unreadable"])

    def test_damage_finds_broken_contents(self):
        """破損チェックが、中身の壊れ・途中で切れている・開けない を見つける。"""
        g = tp.find_damage(ffmpeg(), self.garbage)
        self.assertTrue(any(a < 60 < b for a, b in g["spots"]), g["spots"])
        t = tp.find_damage(ffmpeg(), self.truncated)
        self.assertIsNotNone(t["missing"])
        self.assertAlmostEqual(t["missing"][1], 120, delta=1)
        e = tp.find_damage(ffmpeg(), self.noindex)
        self.assertTrue(e.get("error"))

    def test_export_reencode_broken(self):
        """標準モードの書き出しが、録画の別の所が大きく壊れていても失敗しない(音声付き、カット・早送り)。"""
        for gap in ("cut", "fast"):
            out = Path(self.tmp.name) / f"out_{gap}.mp4"
            tp.export(self.garbage, out, [(5.0, 15.0), (100.0, 110.0)], copy=False, enc={"gap": gap, "tl": 10})
            t = tp.packet_times(ffmpeg(), out)
            self.assertAlmostEqual(t[-1] - t[0], 20.0 if gap == "cut" else 20.0 + 100 / 10, delta=2.0, msg=gap)
            self.assertTrue(tp.has_audio(ffmpeg(), out))


def _merge(spans):
    out = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1] + 1e-3:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


if __name__ == "__main__":
    unittest.main()


class TestConcat(unittest.TestCase):
    """連結書き出し(0.9.57): 選んだ動画を順につなげて 1 本に書き出す。"""
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name)
        cls.a = make_clip(d / "a.mp4", seconds=8, gop=20, audio=True)
        cls.b = make_clip(d / "b.mp4", seconds=8, gop=20, audio=True)
        cls.big = make_clip(d / "big.mp4", seconds=8, gop=20, size="640x480")   # 同じ 4:3・音声なし

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def frames_and_errors(self, path: Path):
        out = subprocess.run([ffmpeg(), "-v", "error", "-i", str(path), "-map", "0:v", "-f", "framemd5", "-"],
                             capture_output=True, text=True)
        errs = [x for x in out.stderr.splitlines() if "monoton" not in x and "Last message" not in x]
        return sum(1 for x in out.stdout.splitlines() if x and not x.startswith("#")), errs

    def test_concat_copy(self):
        """高速モード: 同じ形式の 2 本をつなげると、それぞれの残す区間を合わせた長さになり、解読エラーが無い。"""
        out = Path(self.tmp.name) / "cc_copy.mp4"
        info = tp.concat_export([(self.a, [(1.0, 3.0)]), (self.b, [(4.0, 6.0)])], out, copy=True, enc={"audio": 64})
        self.assertEqual(info["parts"], 2)
        n, errs = self.frames_and_errors(out)
        self.assertEqual(errs, [])
        self.assertAlmostEqual(n, 80, delta=25)                 # 2 秒 × 2 本 × 20 コマ(キーフレームに揃えるので多少増える)
        self.assertTrue(tp.has_audio(ffmpeg(), out))

    def test_concat_reencode_sizes_and_audio(self):
        """標準モード: 大きさの違う動画は 1 本目の大きさにそろえ、音声の無い動画には無音を足してつなげる。"""
        out = Path(self.tmp.name) / "cc_enc.mp4"
        info = tp.concat_export([(self.a, [(1.0, 3.0)]), (self.big, [(2.0, 4.0)])], out, copy=False,
                                enc={"codec": "h264", "hw": "cpu", "mode": "crf", "crf": 23, "audio": 64})
        self.assertEqual(info["parts"], 2)
        n, errs = self.frames_and_errors(out)
        self.assertEqual(errs, [])
        self.assertAlmostEqual(n, 80, delta=3)
        fmt = tp.media_format(ffmpeg(), out)
        self.assertEqual((fmt["width"], fmt["height"]), (320, 240))
        self.assertTrue(tp.has_audio(ffmpeg(), out))
        self.assertAlmostEqual(duration(out), 4.0, delta=0.3)

    def test_concat_timelapse_and_skip(self):
        """早送りなら人のいない動画も全体を早送りで入れ、カットなら入れない。"""
        out = Path(self.tmp.name) / "cc_tl.mp4"
        info = tp.concat_export([(self.a, [(1.0, 3.0)]), (self.b, [])], out, copy=True,
                                enc={"audio": 64, "gap": "fast", "tl_key": 1})
        self.assertEqual((info["parts"], info["skipped"]), (2, []))
        info = tp.concat_export([(self.a, [(1.0, 3.0)]), (self.b, [])], out, copy=True, enc={"audio": 64})
        self.assertEqual((info["parts"], info["skipped"]), (1, [1]))

    def test_concat_split(self):
        """1 ファイルの大きさの上限を超えるときは、_01, _02 … のファイルに分け、どれも上限以下で、合わせると元のコマ数になる。"""
        out = Path(self.tmp.name) / "cc_split.mp4"
        items = [(self.a, [(0.0, 8.0)]), (self.b, [(0.0, 8.0)]), (self.a, [(0.0, 8.0)])]
        whole = tp.concat_export(items, Path(self.tmp.name) / "cc_whole.mp4", copy=True, enc={"audio": 64}, limit=0)
        self.assertEqual(len(whole["files"]), 1)
        n_all, _ = self.frames_and_errors(whole["files"][0])
        lim = int(whole["size"] / 2.5)
        info = tp.concat_export(items, out, copy=True, enc={"audio": 64}, limit=lim)
        files = info["files"]
        self.assertGreaterEqual(len(files), 3)
        self.assertEqual([f.name for f in files], [f"cc_split_{i:02d}.mp4" for i in range(1, len(files) + 1)])
        self.assertFalse(out.exists())                          # 分けたときは番号の無い名前は作らない
        total = 0
        for f in files:
            self.assertLessEqual(f.stat().st_size, lim)
            n, errs = self.frames_and_errors(f)
            self.assertEqual(errs, [])
            total += n
        self.assertEqual(total, n_all)
        # 収まるときは番号を付けない
        one = tp.concat_export(items[:1], Path(self.tmp.name) / "cc_one.mp4", copy=True, enc={"audio": 64}, limit=lim * 10)
        self.assertEqual([f.name for f in one["files"]], ["cc_one.mp4"])


class TestConcatNames(unittest.TestCase):
    """連結書き出しの名前(0.9.59): 作業用のフォルダで作ってから、出力フォルダを見て名前を決めて移す。"""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        (self.d / "work").mkdir()
        self.base = self.d / "連結_x.mp4"

    def tearDown(self):
        self.tmp.cleanup()

    def made(self, n):
        out = []
        for i in range(n):
            p = self.d / "work" / f"piece_{i:02d}.mp4"
            p.write_text(f"new{i}")
            out.append(p)
        return out

    def names(self):
        return sorted(p.name for p in self.d.glob("*.mp4"))

    def test_no_conflict(self):
        """ぶつからなければ、1 つなら番号なし、複数なら _01, _02 …。"""
        self.assertEqual([p.name for p in tp.place_outputs(self.made(1), self.base, "rename")], ["連結_x.mp4"])
        self.tearDown(); self.setUp()
        self.assertEqual([p.name for p in tp.place_outputs(self.made(3), self.base, "rename")],
                         ["連結_x_01.mp4", "連結_x_02.mp4", "連結_x_03.mp4"])

    def test_rename_whole_set(self):
        """名前を変えて保存: セットのどれか 1 つでもあれば、セット全体を (2)、(3) … の名前にする。"""
        (self.d / "連結_x_02.mp4").write_text("old")                  # 分けたものの一部だけがある
        out = tp.place_outputs(self.made(2), self.base, "rename")
        self.assertEqual([p.name for p in out], ["連結_x(2)_01.mp4", "連結_x(2)_02.mp4"])
        out = tp.place_outputs(self.made(1), self.base, "rename")    # (2) もあるので (3)
        self.assertEqual([p.name for p in out], ["連結_x(3).mp4"])
        self.assertEqual((self.d / "連結_x_02.mp4").read_text(), "old")   # 前のものは残す

    def test_overwrite_removes_stale(self):
        """上書き: 同じ名前を置き換え、前に書いたもので今回書かなかったもの(前は 4 つ・今回は 2 つ、番号なし)を消す。"""
        for n in ("連結_x.mp4", "連結_x_01.mp4", "連結_x_02.mp4", "連結_x_03.mp4", "連結_x_04.mp4", "連結_x(2).mp4"):
            (self.d / n).write_text("old")
        tp.place_outputs(self.made(2), self.base, "overwrite")
        self.assertEqual(self.names(), ["連結_x(2).mp4", "連結_x_01.mp4", "連結_x_02.mp4"])   # (2) は別の名前なので残る
        self.assertEqual((self.d / "連結_x_01.mp4").read_text(), "new0")


class TestAudioJitter(unittest.TestCase):
    """0.9.108: 監視カメラの録画は音の塊に付く時刻がまとめて同じになったり先に進んだりする。再圧縮でその揺れのたびに
    無音を入れて、音がとぎれとぎれになっていた(屋外のカメラの 15 秒で 12 か所、275 秒で 234 か所・31 秒)。"""

    def test_reencode_no_gaps_and_reads_only_needed_part(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d) / "jit.mp4", Path(d) / "out.mp4"
            # 30 秒の動画。音の時刻を 16 枠ごとに最大 0.3 秒先へ進めてから戻す(カメラの録画に似せる)
            subprocess.run([ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=20:duration=30",
                            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=30",
                            "-c:v", "libx264", "-preset", "ultrafast", "-g", "20", "-c:a", "aac", "-b:a", "32k",
                            "-bsf:a", "setts=ts='PTS+if(lt(mod(N,16),8),mod(N,8)*700,0)'", str(src)], check=True)
            tp.export(src, dst, [(5.0, 15.0)], copy=False, enc={"codec": "h264", "hw": "cpu", "audio": 64})
            a = np.frombuffer(subprocess.run([ffmpeg(), "-v", "error", "-i", str(dst), "-vn", "-f", "s16le", "-ac", "1",
                                              "-ar", "16000", "-"], capture_output=True).stdout, dtype=np.int16)
            z = (np.abs(a) <= 1).astype(np.int8)
            e = np.diff(np.concatenate([[0], z, [0]]))
            gaps = [(s, t) for s, t in zip(np.where(e == 1)[0], np.where(e == -1)[0]) if t - s >= 80 and s > 160]
            self.assertEqual(gaps, [], "途中に 5 ミリ秒以上の無音が無い")
            self.assertAlmostEqual(len(a) / 16000, 10.0, delta=0.15, msg="音声の長さが映像とそろう")
            self.assertAlmostEqual(duration(dst), 10.0, delta=0.15)
            # 音の時刻は「音の量の時刻」で作り直す(カメラの時刻は遅れているだけと見て下の縁に合わせる)
            clk = tp.audio_clock(ffmpeg(), src)
            self.assertEqual(len(clk["steps"]), 1, "音が欠けていない録画では合わせ直しは無い")

    def test_real_audio_gap_is_filled(self):
        """音が本当に 2 秒抜けている録画: その所で合わせ直し、書き出しでは抜けた分を無音で埋める(後ろの音がずれない)。"""
        import numpy as np
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d) / "gap.mp4", Path(d) / "out.mp4"
            subprocess.run([ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=20:duration=30",
                            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=28",
                            "-c:v", "libx264", "-preset", "ultrafast", "-g", "20", "-c:a", "aac", "-b:a", "32k",
                            "-bsf:a", "setts=ts='PTS+if(gte(N,150),32000,0)+if(lt(mod(N,16),8),mod(N,8)*700,0)'", str(src)],
                           check=True)
            steps = tp.audio_clock(ffmpeg(), src)["steps"]
            self.assertEqual(len(steps), 2)
            self.assertAlmostEqual(steps[1][0], 150 * 1024, delta=1100)        # 150 枠目(9.6 秒)で
            self.assertAlmostEqual(steps[1][1] - steps[0][1], 2.0, delta=0.05)  # 2 秒の抜け
            tp.export(src, dst, [(5.0, 20.0)], copy=False, enc={"codec": "h264", "hw": "cpu", "audio": 64})
            a = np.frombuffer(subprocess.run([ffmpeg(), "-v", "error", "-i", str(dst), "-vn", "-f", "s16le", "-ac", "1",
                                              "-ar", "16000", "-"], capture_output=True).stdout, dtype=np.int16)
            z = (np.abs(a) <= 1).astype(np.int8)
            e = np.diff(np.concatenate([[0], z, [0]]))
            gaps = [(s / 16000, (t - s) / 16000) for s, t in zip(np.where(e == 1)[0], np.where(e == -1)[0]) if t - s >= 80 and s > 160]
            self.assertEqual(len(gaps), 1)
            self.assertAlmostEqual(gaps[0][0], 4.6, delta=0.1)                 # 元の 9.6 秒 = 出力の 4.6 秒から
            self.assertAlmostEqual(gaps[0][1], 2.0, delta=0.1)
            self.assertAlmostEqual(len(a) / 16000, 15.0, delta=0.15)

    def test_switch_back_to_camera_timestamps(self):
        """作り直す前の仕組みに戻す切り替え(config.json の "audio_sync": "camera" = tp.AUDIO_SYNC)。音の量の時刻は使わず
        (audio_clock を呼ばない)、カメラの時刻のまま並べて、揺れでは無音を入れない(途切れない)。"""
        import numpy as np
        old, old_clock = tp.AUDIO_SYNC, tp.audio_clock
        try:
            tp.AUDIO_SYNC = "camera"
            tp.audio_clock = lambda *a, **k: self.fail("camera では音の量の時刻を使わない")
            with tempfile.TemporaryDirectory() as d:
                src, dst = Path(d) / "jit.mp4", Path(d) / "out.mp4"
                subprocess.run([ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=20:duration=20",
                                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=20",
                                "-c:v", "libx264", "-preset", "ultrafast", "-g", "20", "-c:a", "aac", "-b:a", "32k",
                                "-bsf:a", "setts=ts='PTS+if(lt(mod(N,16),8),mod(N,8)*700,0)'", str(src)], check=True)
                tp.export(src, dst, [(5.0, 15.0)], copy=False, enc={"codec": "h264", "hw": "cpu", "audio": 64})
                a = np.frombuffer(subprocess.run([ffmpeg(), "-v", "error", "-i", str(dst), "-vn", "-f", "s16le", "-ac", "1",
                                                  "-ar", "16000", "-"], capture_output=True).stdout, dtype=np.int16)
                z = (np.abs(a) <= 1).astype(np.int8)
                e = np.diff(np.concatenate([[0], z, [0]]))
                gaps = [1 for s, t in zip(np.where(e == 1)[0], np.where(e == -1)[0]) if t - s >= 80 and s > 160]
                self.assertEqual(gaps, [], "揺れで無音を入れない(0.9.107 までの途切れる仕組みではない)")
        finally:
            tp.AUDIO_SYNC, tp.audio_clock = old, old_clock
