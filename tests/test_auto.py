# 監視カメラデータ削減  Copyright (C) 2026 karry(tkcob)
# SPDX-License-Identifier: AGPL-3.0-or-later  (全文は LICENSE。このプログラムは無保証です)
"""自動処理(見回り。0.9.82)。本物の設定ファイルと録画には触れない(一時フォルダを使う)。"""
import json
import os
import tempfile
import time
import unittest
from pathlib import Path

from tests.helpers import make_clip

import app as srv  # noqa: E402

H = {"X-TP": "1"}
NAME = "屋外-20261128-122032-1795836032340-3.mp4"


class TestAuto(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name)
        (d / "media" / "cam").mkdir(parents=True)
        make_clip(d / "media" / "cam" / NAME, seconds=6, gop=20)
        cls.saved = (srv.CONFIG_FILE, dict(srv.CFG))
        srv.CONFIG_FILE = d / "config.json"
        srv.CFG.update(media=d / "media", work=d / "media" / ".trim_people", out=d / "media" / "trimmed")
        cls.c = srv.app.test_client()

    @classmethod
    def tearDownClass(cls):
        srv.CONFIG_FILE, cfg = cls.saved
        srv.CFG.clear()
        srv.CFG.update(cfg)
        cls.tmp.cleanup()

    def tearDown(self):
        # このテストではワーカーを動かしていないので、予約したジョブを片付ける
        with srv.SLOTS:
            srv.PENDING.clear()
        srv.JOBS.clear()
        srv.AUTO.update(seen={}, log=[], last_scan=None)
        srv.auto_done_path().unlink(missing_ok=True)
        conf = srv.read_config()
        conf.pop("auto", None)
        srv.write_config(conf)
        srv.AUTO["out_dir"] = None

    def video(self) -> Path:
        return srv.CFG["media"] / "cam" / NAME

    def age(self, sec: float):
        t = time.time() - sec
        os.utime(self.video(), (t, t))

    def test_scan_waits_until_written_then_once(self):
        """書き終えて(更新から settle 分たち)、続けて 2 回の見回りで大きさが同じなら予約する。同じ録画は 2 回入れない。"""
        a = srv.read_auto({"auto": {"enabled": True, "scope": "all", "settle": 1}})
        self.age(10)                                                              # まだ書き込み中かもしれない
        now = time.time()
        self.assertEqual(srv.auto_scan(a, now), 0)
        self.assertEqual(srv.auto_scan(a, now + 5), 0)
        self.age(120)
        self.assertEqual(srv.auto_scan(a, time.time()), 0)                         # 1 回目は大きさを覚えるだけ
        self.assertEqual(srv.auto_scan(a, time.time()), 1)
        job = srv.JOBS["cam/" + NAME]
        self.assertEqual(job["kind"], "analyze")
        self.assertEqual(job["setting"]["name"], "自動処理")
        self.assertEqual(job["_params"]["analyze"]["model"], srv.current_settings()["model"])
        # 処理が終わっても(取り消しても)、同じ録画は自動では入れ直さない
        srv.JOBS.clear()
        self.assertEqual(srv.auto_scan(a, time.time()), 0)
        self.assertIn("cam/" + NAME, json.loads(srv.auto_done_path().read_text(encoding="utf-8")))
        # 毎日の処理(daily)は 1 回の見回りで入れる
        srv.auto_done_path().unlink()
        srv.AUTO["seen"] = {}
        self.assertEqual(srv.auto_scan(a, time.time(), daily=True), 1)

    def test_scan_scope_new_and_done(self):
        """scope = new はオンにした後に更新された録画だけ。書き出しのときは書き出し済みなら入れない。"""
        self.age(600)
        a = srv.read_auto({"auto": {"enabled": True, "scope": "new", "settle": 1, "since": time.time() - 60}})
        self.assertEqual(srv.auto_scan(a, time.time(), daily=True), 0)
        a = srv.read_auto({"auto": {"enabled": True, "scope": "all", "settle": 1, "action": "export"}})
        out = srv.out_path("cam/" + NAME)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"x")
        try:
            self.assertEqual(srv.auto_scan(a, time.time(), daily=True), 0)
        finally:
            out.unlink()
        self.assertEqual(srv.auto_scan(a, time.time() + 1, daily=True), 0)        # 済み(書き出し済み)と覚えた

    def test_api(self):
        r = self.c.post("/api/auto", headers=H, json={"enabled": True, "when": "daily", "time": "00:00", "since": 1})
        cfg = r.get_json()["config"]
        self.assertTrue(cfg["enabled"])
        self.assertGreater(cfg["since"], time.time() - 60)                        # オンにした時刻(body の値は使わない)
        self.assertEqual(cfg["last_daily"], time.strftime("%Y-%m-%d"))            # 今日の時刻を過ぎていれば次の日から
        self.assertGreater(r.get_json()["state"]["next"], time.time())
        r = self.c.post("/api/auto", headers=H, json={"enabled": False, "time": "25:00", "settle": 7, "action": "x"})
        cfg = r.get_json()["config"]
        self.assertEqual((cfg["enabled"], cfg["time"], cfg["settle"], cfg["action"]), (False, "02:00", 2, "analyze"))
        self.assertIsNone(r.get_json()["state"]["next"])

    def test_own_folders(self):
        """監視するフォルダ・出力フォルダを画面の動画フォルダと別にできる(0.9.82)。ジョブは自分のフォルダを持ち、
        画面の動画の状態には出ず、フォルダを切り替えても消えない。"""
        watch = Path(self.tmp.name) / "watch"
        (watch / "cam").mkdir(parents=True, exist_ok=True)
        src = watch / "cam" / NAME
        make_clip(src, seconds=6, gop=20)
        t = time.time() - 600
        os.utime(src, (t, t))
        out = Path(self.tmp.name) / "auto_out"
        # 確かめ: 無いフォルダ・出力が監視するフォルダと同じ
        bad = self.c.post("/api/auto", headers=H, json={"enabled": True, "media": str(watch / "nai")})
        self.assertEqual(bad.status_code, 400)
        bad = self.c.post("/api/auto", headers=H, json={"enabled": True, "media": str(watch), "out": str(watch)})
        self.assertEqual(bad.status_code, 400)
        r = self.c.post("/api/auto", headers=H, json={"enabled": False, "media": str(watch), "out": str(out), "scope": "all", "settle": 1})
        self.assertEqual(r.get_json()["roots"], {"media": str(watch.resolve()), "out": str(out.resolve())})
        a = srv.read_auto()
        self.assertEqual(srv.auto_scan(a, time.time(), daily=True), 1)
        rel = "cam/" + NAME
        job = srv.JOBS["auto:" + rel]                                             # 画面の動画と別の名前で予約
        self.assertEqual(job["_roots"]["media"], watch.resolve())
        self.assertTrue((watch / ".trim_people" / "auto" / "done.json").exists())  # 覚えるのは監視するフォルダの中
        with srv.use_roots(job["_roots"]):                                        # 処理中はそのジョブのフォルダ
            self.assertEqual(srv.video_path(rel), watch.resolve() / "cam" / NAME)
            self.assertEqual(srv.det_path(rel), watch.resolve() / ".trim_people" / f"{rel}.json")
            self.assertEqual(srv.out_path(rel).parent, out.resolve() / "cam")
        self.assertEqual(srv.det_path(rel).parent.parent, srv.CFG["work"])        # 外に出れば画面のフォルダに戻る
        q = self.c.get("/api/queue").get_json()["jobs"]
        self.assertEqual([j["folder"] for j in q if j["key"] == "auto:" + rel], [str(watch.resolve())])
        tree = self.c.get("/api/tree").get_json()
        self.assertIsNone(tree["dirs"][0]["files"][0]["job"])                     # 画面の同じ名前の動画には出さない
        # 画面のフォルダを切り替えても、自動処理の予約は残る(取り消さない)
        cfg = dict(srv.CFG)
        try:
            with srv.app.app_context():
                srv.set_dirs(watch, None, save=False)
            self.assertIn("auto:" + rel, srv.JOBS)
        finally:
            srv.CFG.update(cfg)

if __name__ == "__main__":
    unittest.main()
