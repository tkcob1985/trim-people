# 監視カメラデータ削減  Copyright (C) 2026 karry(tkcob)
# SPDX-License-Identifier: AGPL-3.0-or-later  (全文は LICENSE。このプログラムは無保証です)
"""残す区間の計算: Python(trim_people.build_segments)と画面(static/segments.js)が同じ結果になるか。"""
import json
import random
import unittest

from tests.helpers import ROOT, js_engine, run_js, tp

SEG_JS = ROOT / "static" / "segments.js"


def random_det(rng: random.Random, n: int = 400, interval: float = 1.0) -> dict:
    samples, motion = [], []
    classes = [0, 0, 0, 2, 16, 7, 6, 4, 60]    # 人が多め・乗り物(車・トラック・電車・飛行機)・動物・対象外(60)
    # 止まっている物(0.9.188): ほぼ同じ位置に少し揺れながら出る車・人(重なりの基準 0.8 の前後になるよう揺らす)
    still = [([rng.random() * 0.5, rng.random() * 0.5], rng.choice([2, 7, 0])) for _ in range(2)]
    for i in range(n):
        t = round(i * interval, 3)
        motion.append([t, round(rng.random() ** 3 * 0.1, 4)])
        if rng.random() < 0.25:
            boxes = []
            for (x, y), c in still:
                if rng.random() < 0.4:
                    j = lambda: rng.uniform(-0.015, 0.015)
                    boxes.append([round(x + j(), 4), round(y + j(), 4), round(x + 0.1 + j(), 4), round(y + 0.2 + j(), 4),
                                  round(0.2 + rng.random() * 0.8, 3), c])
            for _ in range(rng.randint(1, 3)):
                x1, y1 = rng.random() * 0.9, rng.random() * 0.9
                w, h = rng.random() * (1 - x1) * 0.5, rng.random() * (1 - y1) * 0.5
                boxes.append([round(x1, 4), round(y1, 4), round(x1 + w, 4), round(y1 + h, 4),
                              round(0.2 + rng.random() * 0.8, 3), rng.choice(classes)])
            samples.append({"t": t, "boxes": boxes})
    return {"samples": samples, "motion": motion, "duration": n * interval, "interval": interval}


def random_params(rng: random.Random) -> dict:
    roi = []
    for _ in range(rng.choice([0, 0, 1, 2])):
        if rng.random() < 0.5:     # 四角(0.9.70 まで)
            x1, y1 = rng.random() * 0.6, rng.random() * 0.6
            roi.append([round(x1, 3), round(y1, 3), round(x1 + 0.2 + rng.random() * 0.2, 3),
                        round(y1 + 0.2 + rng.random() * 0.2, 3)])
        else:                      # 多角形(0.9.71。へこんだ形・ねじれた形も)
            roi.append([[round(rng.random(), 3), round(rng.random(), 3)] for _ in range(rng.randint(3, 7))])
    roi_ex = []                    # 無視する範囲(0.9.84)。小さめの四角・多角形
    for _ in range(rng.choice([0, 0, 1, 2])):
        x1, y1 = rng.random() * 0.7, rng.random() * 0.7
        if rng.random() < 0.5:
            roi_ex.append([round(x1, 3), round(y1, 3), round(x1 + 0.1 + rng.random() * 0.3, 3),
                           round(y1 + 0.1 + rng.random() * 0.3, 3)])
        else:
            roi_ex.append([[round(x1 + rng.random() * 0.3, 3), round(y1 + rng.random() * 0.3, 3)]
                           for _ in range(rng.randint(3, 6))])
    cat_conf = {k: rng.choice([0.25, 0.5, 0.7]) for k in ("conf_a", "conf_v") if rng.random() < 0.7}   # 無ければ人と同じ
    return {**cat_conf, "conf": rng.choice([0.25, 0.35, 0.5]), "minbox": rng.choice([0, 0.001, 0.01]),
            "padb": rng.choice([0, 2, 4]), "pada": rng.choice([0, 2, 4]), "gap": rng.choice([0, 3, 10]),
            "minseg": rng.choice([0, 2]), "targets": rng.choice(["p", "pv", "pav", "a"]),
            "motion": rng.choice(["off", "or", "only"]), "mthr": rng.choice([0.01, 0.02, 0.05]), "roi": roi,
            "roi_pt": rng.choice(["center", "foot"]), "roi_ex": roi_ex, "still_v": rng.random() < 0.5,
            "class_off": rng.choice([[], [], [6], [4, 6], [2, 16], [0, 6]])}   # 詳細設定の数えない種類(0.9.136。人 0 は外せない)


def py_segments(det, p):
    return tp.build_segments(det, conf=p["conf"], min_box=p["minbox"], pad_before=p["padb"], pad_after=p["pada"],
                             merge_gap=p["gap"], min_segment=p["minseg"], targets=p["targets"],
                             motion=p["motion"], motion_thr=p["mthr"], roi=p["roi"], roi_pt=p["roi_pt"], roi_ex=p["roi_ex"],
                             conf_by={c: p["conf_" + c] for c in "av" if "conf_" + c in p}, still_v=p["still_v"])


class TestSegments(unittest.TestCase):
    def test_basic(self):
        """しきい値・前後の余白・空白のつなぎ方で区間が正しく作られる。"""
        det = {"samples": [{"t": 10.0, "boxes": [[0.1, 0.1, 0.3, 0.5, 0.9, 0]]},
                           {"t": 12.0, "boxes": [[0.1, 0.1, 0.3, 0.5, 0.8, 0]]},
                           {"t": 40.0, "boxes": [[0.1, 0.1, 0.3, 0.5, 0.2, 0]]}],   # しきい値未満
               "motion": [], "duration": 60.0, "interval": 1.0}
        segs = tp.build_segments(det, conf=0.35, pad_before=4, pad_after=4, merge_gap=10)
        self.assertEqual(segs, [(6.0, 17.0)])

    def test_conf_by_category(self):
        """種類ごとのしきい値: 人・動物・乗り物それぞれのしきい値で判定し、省いた種類は人と同じ。"""
        det = {"samples": [{"t": 5.0, "boxes": [[0.1, 0.1, 0.3, 0.5, 0.45, 0]]},    # 人 0.45
                           {"t": 20.0, "boxes": [[0.1, 0.1, 0.3, 0.5, 0.45, 2]]},   # 車 0.45
                           {"t": 40.0, "boxes": [[0.1, 0.1, 0.3, 0.5, 0.45, 16]]}],  # 犬 0.45
               "motion": [], "duration": 60.0, "interval": 1.0}
        kw = dict(conf=0.4, pad_before=0, pad_after=0, merge_gap=0, targets="pav")
        self.assertEqual(len(tp.build_segments(det, **kw)), 3)                                   # すべて人と同じ 0.4
        self.assertEqual(tp.build_segments(det, conf_by={"v": 0.6}, **kw), [(5.0, 6.0), (40.0, 41.0)])
        self.assertEqual(tp.build_segments(det, conf_by={"a": 0.6, "v": 0.6}, **kw), [(5.0, 6.0)])
        self.assertEqual(tp.build_segments(det, conf_by={"a": 0.3}, **{**kw, "conf": 0.5}), [(40.0, 41.0)])

    def test_roi(self):
        """検出する範囲の外の検出は使わない(複数の範囲も)。"""
        det = {"samples": [{"t": 5.0, "boxes": [[0.0, 0.0, 0.2, 0.2, 0.9, 0]]},      # 左上(中心 0.1, 0.1)
                           {"t": 30.0, "boxes": [[0.7, 0.7, 0.9, 0.9, 0.9, 0]]}],    # 右下(中心 0.8, 0.8)
               "motion": [], "duration": 60.0, "interval": 1.0}
        kw = dict(conf=0.35, pad_before=0, pad_after=0, merge_gap=0)
        self.assertEqual(len(tp.build_segments(det, **kw)), 2)                                   # 画面全体
        self.assertEqual(tp.build_segments(det, roi=[[0.5, 0.5, 1, 1]], **kw), [(30.0, 31.0)])   # 右下だけ
        self.assertEqual(len(tp.build_segments(det, roi=[[0, 0, .3, .3], [.5, .5, 1, 1]], **kw)), 2)

    def test_roi_polygon_and_foot(self):
        """多角形の範囲(斜めの帯)と、足元で判断する設定(0.9.71)。"""
        band = [[0.0, 0.6], [0.6, 0.0], [1.0, 0.0], [0.0, 1.0]]          # 左下から右上への斜めの帯(x + y が 0.6〜1.0)
        det = {"samples": [{"t": 5.0, "boxes": [[0.30, 0.30, 0.40, 0.50, 0.9, 0]]},   # 中心 (0.35, 0.40) 帯の中
                           {"t": 20.0, "boxes": [[0.05, 0.05, 0.15, 0.15, 0.9, 0]]},  # 中心 (0.1, 0.1) 帯の外(手前の左上)
                           {"t": 40.0, "boxes": [[0.20, 0.10, 0.30, 0.50, 0.9, 0]]}], # 中心 (0.25, 0.30) 外・足元 (0.25, 0.50) 中
               "motion": [], "duration": 60.0, "interval": 1.0}
        kw = dict(conf=0.35, pad_before=0, pad_after=0, merge_gap=0, roi=[band])
        self.assertEqual(tp.build_segments(det, **kw), [(5.0, 6.0)])
        self.assertEqual(tp.build_segments(det, roi_pt="foot", **kw), [(5.0, 6.0), (40.0, 41.0)])
        self.assertTrue(tp.in_poly(0.5, 0.5, [[0, 0], [1, 0], [1, 1], [0, 1]]))
        concave = [[0, 0], [1, 0], [1, 1], [0.5, 0.3], [0, 1]]           # へこんだ形: (0.5, 0.6) はへこみの外
        self.assertFalse(tp.in_poly(0.5, 0.6, concave))
        self.assertTrue(tp.in_poly(0.2, 0.3, concave))
        # 四角と多角形を混ぜても使える(以前の設定の四角はそのまま)
        self.assertEqual(len(tp.build_segments(det, **{**kw, "roi": [[0, 0, 0.2, 0.2], band]})), 2)

    def test_roi_ex(self):
        """無視する範囲(0.9.84): 枠がまるごと入っているときだけ数えない(範囲より大きい・はみ出す枠は数える)。"""
        obj = [0.50, 0.80, 0.53, 0.86, 0.45, 0]                          # 置物(小さく、ずっと同じ所)
        near = [0.45, 0.55, 0.60, 0.95, 0.80, 0]                         # そばを通る人(置物の範囲より大きい)
        det = {"samples": [{"t": float(t), "boxes": [obj]} for t in range(0, 60, 2)]
               + [{"t": 61.0, "boxes": [obj, near]}],
               "motion": [], "duration": 70.0, "interval": 1.0}
        kw = dict(conf=0.35, pad_before=0, pad_after=0, merge_gap=0)
        self.assertEqual(len(tp.build_segments(det, **kw)), 31)                             # 置物で区間だらけ
        ex = [[0.48, 0.78, 0.56, 0.88]]
        self.assertEqual(tp.build_segments(det, roi_ex=ex, **kw), [(61.0, 62.0)])          # そばを通る人だけ
        poly = [[0.48, 0.78], [0.56, 0.78], [0.56, 0.88], [0.48, 0.88]]
        self.assertEqual(tp.build_segments(det, roi_ex=[poly], **kw), [(61.0, 62.0)])      # 多角形でも同じ
        self.assertEqual(len(tp.build_segments(det, roi_ex=[[0.51, 0.78, 0.56, 0.88]], **kw)), 31)   # はみ出せば数える
        # 検出する範囲と一緒に使える(範囲の中で、無視する範囲にまるごと入らないものだけ)
        self.assertEqual(tp.build_segments(det, roi=[[0, 0.5, 1, 1]], roi_ex=ex, **kw), [(61.0, 62.0)])
        self.assertEqual(tp.build_segments(det, roi=[[0, 0, 1, 0.5]], roi_ex=ex, **kw), [])
        self.assertTrue(tp.in_ignore(obj, ex))
        self.assertFalse(tp.in_ignore(near, ex))
        self.assertFalse(tp.in_ignore(obj, []))

    def test_class_off(self):
        """詳細設定の数えない種類(0.9.136): 外した種類は数えない。人・対象外の ID・おかしな値は外せない。"""
        det = {"samples": [{"t": 5.0, "boxes": [[0.1, 0.1, 0.3, 0.3, 0.9, 2]]},      # 車
                           {"t": 20.0, "boxes": [[0.1, 0.1, 0.3, 0.3, 0.9, 6]]},     # 電車
                           {"t": 40.0, "boxes": [[0.1, 0.1, 0.3, 0.3, 0.9, 0]]}],    # 人
               "motion": [], "duration": 60.0, "interval": 1.0}
        kw = dict(conf=0.35, pad_before=0, pad_after=0, merge_gap=0, targets="pv")
        try:
            self.assertEqual(len(tp.build_segments(det, **kw)), 3)
            self.assertEqual(tp.set_class_off([6, "x", None, 99]), [6])
            self.assertEqual(tp.build_segments(det, **kw), [(5.0, 6.0), (40.0, 41.0)])
            self.assertEqual(tp.box_category([0, 0, 1, 1, 0.9, 6]), "")
            self.assertEqual(tp.set_class_off([0, 2, 6]), [2, 6])                    # 人は外せない
            self.assertEqual(tp.build_segments(det, **kw), [(40.0, 41.0)])
            self.assertEqual(tp.build_segments(det, **{**kw, "targets": "v"}), [])
        finally:
            tp.set_class_off([])
        self.assertEqual(len(tp.build_segments(det, **kw)), 3)

    def test_still_vehicle(self):
        """止まっている乗り物を無視(0.9.188): 30 秒以内に重なり 0.8 以上の乗り物の枠があれば、最初と今回のどちらも数えない。
        比べる相手はしきい値より低い枠も含む。走る車・人・30 秒より離れたもの・種類が違うもの(人)は数える。"""
        car = [0.40, 0.53, 0.44, 0.70]
        det = {"samples": [{"t": 100.0, "boxes": [car + [0.70, 2]]},                         # 止まっている物(1 回目)
                           {"t": 110.0, "boxes": [[0.401, 0.531, 0.44, 0.699, 0.30, 7]]},   # 同じ所・しきい値未満・トラック
                           {"t": 200.0, "boxes": [car + [0.75, 2]]},                         # 前の同じ枠から 90 秒(数える)
                           {"t": 300.0, "boxes": [[0.10, 0.10, 0.20, 0.30, 0.9, 2]]},       # 走る車
                           {"t": 300.8, "boxes": [[0.15, 0.12, 0.25, 0.32, 0.9, 2]]},       # (重なり 0.8 未満)
                           {"t": 400.0, "boxes": [car + [0.9, 0]]},                          # 同じ所の人
                           {"t": 420.0, "boxes": [car + [0.9, 0]]}],
               "motion": [], "duration": 600.0, "interval": 1.0}
        kw = dict(conf=0.5, pad_before=0, pad_after=0, merge_gap=0, targets="pv")
        self.assertEqual(len(tp.build_segments(det, **kw)), 5)              # 走る車の 2 回は 1 つの区間
        self.assertEqual(tp.build_segments(det, still_v=True, **kw),
                         [(200.0, 201.0), (300.0, 301.8), (400.0, 401.0), (420.0, 421.0)])
        self.assertEqual(len(tp.build_segments(det, still_v=True, **{**kw, "targets": "p"})), 2)   # 乗り物を選ばなければ関係なし
        self.assertAlmostEqual(tp.box_iou([0, 0, 1, 1], [0, 0, 1, 0.5]), 0.5)
        self.assertEqual(tp.box_iou([0, 0, 0.1, 0.1], [0.2, 0.2, 0.3, 0.3]), 0.0)

    def test_targets_and_motion(self):
        """検出対象(人・乗り物)と動き検出の切り替えが効く。"""
        det = {"samples": [{"t": 5.0, "boxes": [[0.1, 0.1, 0.3, 0.3, 0.9, 2]]}],     # 乗り物
               "motion": [[5.0, 0.0], [20.0, 0.05]], "duration": 30.0, "interval": 1.0}
        kw = dict(conf=0.35, pad_before=0, pad_after=0, merge_gap=0)
        self.assertEqual(tp.build_segments(det, targets="p", **kw), [])
        self.assertEqual(tp.build_segments(det, targets="v", **kw), [(5.0, 6.0)])
        self.assertEqual(tp.build_segments(det, targets="p", motion="or", **kw), [(20.0, 21.0)])
        self.assertEqual(tp.build_segments(det, targets="v", motion="only", **kw), [(20.0, 21.0)])

    @unittest.skipUnless(js_engine(), "JavaScript を動かす環境(node / Mac の osascript)がありません")
    def test_python_and_js_agree(self):
        """ランダムな検出結果と設定 120 通り(四角・多角形の範囲、中心・足元、無視する範囲)で、Python と画面(JS)の区間が一致する。"""
        rng = random.Random(20261124)
        cases = [(random_det(rng), random_params(rng)) for _ in range(120)]
        js = run_js([SEG_JS], "JSON.stringify(" + json.dumps(cases) +
                    ".map(([d, p]) => { TPSeg.setClassOff(p.class_off); return TPSeg.build(d, p).map(x => [x.s, x.e]); }))")
        for i, ((det, p), js_segs) in enumerate(zip(cases, js)):
            tp.set_class_off(p["class_off"])
            try:
                py = [[round(s, 6), round(e, 6)] for s, e in py_segments(det, p)]
            finally:
                tp.set_class_off([])
            jj = [[round(s, 6), round(e, 6)] for s, e in js_segs]
            self.assertEqual(py, jj, f"ケース {i} で不一致: 設定 {p}")

    def test_edits(self):
        """手動の調整(0.9.73): 広げる(add)・狭める(cut)・書き出さない(off)。広げて隣とつながる・途中を消すと 2 つになる。"""
        segs = [(10.0, 20.0), (25.0, 30.0)]
        ed = lambda **k: {"add": [], "cut": [], "off": [], **k}
        self.assertEqual(tp.apply_edits(segs, None, 60), segs)
        self.assertEqual(tp.apply_edits(segs, ed(add=[[9, 10], [30, 31]]), 60), [(9.0, 20.0), (25.0, 31.0)])
        self.assertEqual(tp.apply_edits(segs, ed(add=[[20, 25]]), 60), [(10.0, 30.0)])              # つながる
        self.assertEqual(tp.apply_edits(segs, ed(cut=[[10, 11], [29, 30]]), 60), [(11.0, 20.0), (25.0, 29.0)])
        self.assertEqual(tp.apply_edits(segs, ed(cut=[[14, 15]]), 60), [(10.0, 14.0), (15.0, 20.0), (25.0, 30.0)])
        self.assertEqual(tp.apply_edits(segs, ed(off=[[25, 30]]), 60), [(10.0, 20.0)])
        self.assertEqual(tp.apply_edits([], ed(add=[[40.2, 47.8]]), 60), [(40.2, 47.8)])                # 区間が 0 の動画に範囲を足す(0.9.193)
        self.assertEqual(tp.apply_edits(segs, ed(add=[[59, 70], [-3, 1]]), 60), [(0.0, 1.0), (10.0, 20.0), (25.0, 30.0), (59.0, 60.0)])
        # 区間の端に計算の誤差があっても(3 桁に丸めて保存した調整と)つながる。0.9.73 の確認中に修正: 始まりを 1 秒広げると
        # 1 秒だけの区間が別にでき、元の区間の前に「#1」として出ていた(ユーザーの録画の 15.010000000000002)
        self.assertEqual(tp.apply_edits([(15.010000000000002, 33.033)], ed(add=[[14.01, 15.01]]), 60), [(14.01, 33.033)])
        self.assertEqual(tp.apply_edits([(15.009999999999998, 33.033)], ed(add=[[33.033, 34.033]]), 60), [(15.009999999999998, 34.033)])
        # 設定が変わって自動の区間がずれても、時刻で覚えた調整は残る(off は重なる区間を書き出さない)
        self.assertEqual(tp.apply_edits([(8.0, 22.0)], ed(add=[[5, 8]], off=[[25, 30]]), 60), [(5.0, 22.0)])

    @unittest.skipUnless(js_engine(), "JavaScript を動かす環境(node / Mac の osascript)がありません")
    def test_edits_python_and_js_agree(self):
        """ランダムな区間と手動の調整 150 通りで、Python(書き出し)と画面(JS)の結果が一致する。"""
        rng = random.Random(20261202)

        def ranges(n, dur):
            out = []
            for _ in range(n):
                s = round(rng.random() * dur, 3)
                out.append([s, round(s + rng.random() * 8, 3)])
            return out
        cases = [([(15.010000000000002, 33.033)], {"add": [[14.01, 15.01]], "cut": [], "off": []}, 60.0),
                 ([(10.0, 20.000000000000004)], {"add": [[20.0, 21.0]], "cut": [[10.0, 11.0]], "off": []}, 60.0)]
        for _ in range(150):
            dur = rng.choice([60.0, 300.0])
            segs, t = [], 0.0                       # 自動の区間は重ならない(build_segments の結果と同じ形)
            for _ in range(rng.randint(0, 6)):
                s = round(t + rng.random() * 30, 3)
                t = round(s + 1 + rng.random() * 20, 3)
                if t > dur:
                    break
                segs.append((s, t))
            edits = {"add": ranges(rng.randint(0, 4), dur), "cut": ranges(rng.randint(0, 4), dur), "off": ranges(rng.randint(0, 2), dur)}
            cases.append((segs, edits, dur))
        js = run_js([SEG_JS], "JSON.stringify(" + json.dumps(cases) + ".map(([s, ed, d]) => TPSeg.edit("
                    "s.map(([a, b]) => ({ s: a, e: b, best: 0.5, bestT: a })), ed, d).filter(g => !g.off).map(g => [g.s, g.e])))")
        for i, ((segs, edits, dur), jj) in enumerate(zip(cases, js)):
            py = [[round(s, 6), round(e, 6)] for s, e in tp.apply_edits(segs, edits, dur)]
            self.assertEqual(py, [[round(s, 6), round(e, 6)] for s, e in jj], f"ケース {i} で不一致: {segs} {edits}")

    def test_pages_use_shared_code(self):
        """本番画面・比較画面が共通の segments.js を使っている(判定を各画面に書き直していない)。"""
        for page in ("index.html", "compare.html"):
            html = (ROOT / "static" / page).read_text(encoding="utf-8")
            self.assertIn('<script src="/static/segments.js"></script>', html, page)
            self.assertNotIn("p.targets.includes(boxCat(b))", html, f"{page} に判定の書き直しがある")


if __name__ == "__main__":
    unittest.main()


class TestEncodeArgs(unittest.TestCase):
    def test_parse_media_info(self):
        """ffmpeg の表示から動画の情報を取り出す(監視カメラの録画 2 種類の表示。0.9.72)。"""
        text = """Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'a.mp4':
    creation_time   : 2026-10-01T08:20:51.000000Z
  Duration: 00:30:00.05, start: 0.000000, bitrate: 745 kb/s
  Stream #0:0[0x1](eng): Video: hevc (Main) (hev1 / 0x31766568), yuv420p(tv), 2880x1620, 635 kb/s, 19.97 fps, 40 tbr, 1001 tbn (default)
  Stream #0:1[0x2](eng): Audio: pcm_mulaw (ulaw / 0x77616C75), 8000 Hz, mono, s16, 64 kb/s (default)"""
        d = tp.parse_media_info(text)
        self.assertEqual((d["duration"], d["kbps"], d["created"]), (1800.05, 745, "2026-10-01T08:20:51.000000Z"))
        self.assertEqual(d["video"], {"codec": "hevc", "profile": "Main", "tag": "hev1", "pix_fmt": "yuv420p",
                                      "width": 2880, "height": 1620, "fps": 19.97, "kbps": 635})
        self.assertEqual(d["audio"], {"codec": "pcm_mulaw", "profile": None, "rate": 8000, "channels": "mono", "kbps": 64})
        d = tp.parse_media_info("""  Duration: 00:00:06.00, start: 0.000000, bitrate: 120 kb/s
  Stream #0:0[0x1](und): Video: h264 (High) (avc1 / 0x31637661), yuv420p(progressive), 320x240, 110 kb/s, 20 fps, 20 tbr""")
        self.assertEqual((d["video"]["codec"], d["video"]["width"], d["video"]["fps"]), ("h264", 320, 20.0))
        self.assertIsNone(d["audio"])

    def test_timelapse_values(self):
        """早送りの設定: 範囲内の整数はそのまま、範囲外は端、無ければ既定(×20・すべて)。"""
        self.assertEqual(tp.timelapse({"gap": "fast", "tl": 1250, "tl_key": 75}), {"speed": 1250, "key": 75})
        self.assertEqual(tp.timelapse({"gap": "fast", "tl": 99999, "tl_key": -3}), {"speed": 3600, "key": 1})
        self.assertEqual(tp.timelapse({"gap": "fast"}), {"speed": 20, "key": 1})

    def test_videotoolbox_args(self):
        """Mac の GPU 圧縮: 画質は CPU と同じ画質になる値に換算し、平均ビットレートには上限を付ける。"""
        self.assertEqual(tp.vt_quality("h264", 23), 67)
        self.assertEqual(tp.vt_quality("h265", 28), 62)
        self.assertGreater(tp.vt_quality("h264", 18), tp.vt_quality("h264", 28))     # CRF が小さいほど高画質
        self.assertTrue(all(1 <= tp.vt_quality(c, q) <= 100 for c in ("h264", "h265") for q in (0, 51)))
        a = tp._gpu_args("videotoolbox", "h265", "vbr", 28, 2000, "veryfast")
        self.assertEqual(a[a.index("-maxrate") + 1], "3000k")
        a = tp._gpu_args("videotoolbox", "h264", "crf", 23, 3000, "veryfast")
        self.assertEqual(a[a.index("-q:v") + 1], "67")
