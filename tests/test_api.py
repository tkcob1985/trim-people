# 監視カメラデータ削減  Copyright (C) 2026 karry(tkcob)
# SPDX-License-Identifier: AGPL-3.0-or-later  (全文は LICENSE。このプログラムは無保証です)
"""サーバー(app.py)の API。本物の設定ファイル(config.json)と録画には触れない(一時フォルダを使う)。"""
import json
import sys
import time
import os
import shutil
import tempfile
import subprocess
import threading
import unittest
from unittest import mock
from pathlib import Path

from tests.helpers import make_clip

import app as srv  # noqa: E402  (tests.helpers がプロジェクトのフォルダを読み込み先に加える)

H = {"X-TP": "1"}


class TestApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name)
        (d / "media" / "cam").mkdir(parents=True)
        make_clip(d / "media" / "cam" / "a.mp4", seconds=6, gop=20)
        make_clip(d / "media" / "cam" / "broken.mp4", seconds=6, gop=20, drop=(45,), codec="libx265")
        # 設定ファイル・動画フォルダを一時フォルダに差し替える
        cls.saved = (srv.CONFIG_FILE, dict(srv.CFG), srv.LOG_FILE)
        srv.CONFIG_FILE = d / "config.json"
        srv.LOG_FILE = d / "server.log"                    # 本物の記録(server.log)に書かない
        srv.CFG.update(media=d / "media", work=d / "media" / ".trim_people", out=d / "media" / "trimmed")
        cls.c = srv.app.test_client()

    @classmethod
    def tearDownClass(cls):
        srv.CONFIG_FILE, cfg, srv.LOG_FILE = cls.saved
        srv.CFG.clear()
        srv.CFG.update(cfg)
        cls.tmp.cleanup()

    def test_advanced_class_off(self):
        """詳細設定(0.9.136): 数えない種類を保存して返し、設定ファイルの書き出し・読み込みでも運べる。人は外せない。"""
        try:
            r = self.c.get("/api/config").get_json()
            self.assertEqual(r["class_off"], [])
            self.assertEqual({c["cat"] for c in r["classes"]}, {"a", "v"})
            self.assertIn({"id": 6, "name": "電車", "cat": "v"}, r["classes"])
            self.assertNotEqual(self.c.post("/api/advanced", json={"class_off": [6]}).status_code, 200)   # X-TP が無い
            self.assertEqual(self.c.post("/api/advanced", headers=H, json={"class_off": "6"}).status_code, 400)
            r = self.c.post("/api/advanced", headers=H, json={"class_off": [6, 0, 4]}).get_json()
            self.assertEqual(r["class_off"], [4, 6])
            self.assertEqual(srv.read_config()["class_off"], [4, 6])
            self.assertEqual(sorted(srv.tp.CLASS_OFF), [4, 6])
            data = json.loads(self.c.get("/api/settings/export").data)
            self.assertEqual(data["class_off"], [4, 6])
            self.c.post("/api/advanced", headers=H, json={"class_off": []})
            r = self.c.post("/api/settings/import", headers=H, json={"data": data, "parts": ["advanced"]}).get_json()
            self.assertIn("詳細設定", r["done"])
            self.assertEqual(sorted(srv.tp.CLASS_OFF), [4, 6])
        finally:
            srv.tp.set_class_off([])

    def test_damage_time_without_waiting(self):
        """破損チェックの時間に順番待ちを含めない・残り時間は同時に 2 本までで計算する(0.9.219)。"""
        rel = "cam/broken.mp4"
        src = srv.video_path(rel)
        job = {"kind": "damage", "path": rel, "_cancel": False}
        for _ in range(srv.DAMAGE_LANES):
            srv.DAMAGE_LOCK.acquire()
        th = threading.Thread(target=srv.check_damage, args=(job, src, rel, lambda p: None))
        try:
            th.start()
            time.sleep(0.6)
            self.assertNotIn("_ps", job)                  # まだ計り始めていない
            self.assertIn("順番待ち", job["phase"])
            t = time.time()
        finally:
            for _ in range(srv.DAMAGE_LANES):
                srv.DAMAGE_LOCK.release()
        th.join(60)
        self.assertGreaterEqual(job["_ps"], t - 0.05)
        jobs = {f"j{i}": {"id": i, "key": f"j{i}", "kind": "damage", "path": rel, "state": "queued", "progress": 0.0,
                          "_media": srv.CFG["media"], "_params": {}} for i in range(8)}
        with mock.patch.object(srv, "JOBS", jobs), mock.patch.object(srv, "job_eta", return_value=(10.0, False)), \
                mock.patch.dict(srv.CFG, workers=4):
            eta = self.c.get("/api/queue").get_json()["eta"]
        self.assertAlmostEqual(eta["remaining"], 40.0)    # 8 本 × 10 秒 ÷ 2 本

    @unittest.skipUnless(shutil.which("node"), "node がありません")
    def test_total_progress_never_drops(self):
        """全体の進み具合は、残りの見込みが延びても下がらない。予約が増えたときだけ計算し直す(0.9.219)。"""
        html = (Path(srv.__file__).parent / "static" / "index.html").read_text(encoding="utf-8")
        fn = html[html.index("function steadyProgress("):]
        fn = fn[:fn.index("\n}\n") + 3]
        js = fn + """
        let p = null, out = [];
        const raw = (el, rem, total) => ({ frac: rem == null ? 0.1 : el / (el + rem), done: 0, total, rem });
        [[10,10,5],[11,30,5],[12,60,5],[13,null,5],[40,40,5],[70,5,5],[75,0,5],[76,76,9]].forEach(([el, rem, n]) => {
          p = steadyProgress(p, raw(el, rem, n), el); out.push(p.frac); });
        console.log(JSON.stringify(out));"""
        r = subprocess.run(["node", "-e", js], capture_output=True, text=True, encoding="utf-8")
        f = json.loads(r.stdout)
        self.assertEqual(f[:7], sorted(f[:7]), f)
        self.assertGreater(f[1], f[0])                    # 下がらないだけでなく、少しずつ進む
        self.assertEqual(f[6], 1.0)
        self.assertAlmostEqual(f[7], 0.5)                 # 予約が増えた: 計算し直す

    def test_damage_after_analyze(self):
        """解析のあとの破損チェックと、書き出しでの結果の使い方(0.9.214)。調べ済みなら調べ直さない。設定でやめられる。"""
        rel = "cam/broken.mp4"
        src = srv.video_path(rel)
        srv.damage_path(rel).unlink(missing_ok=True)
        srv._WANT_DMG.clear()
        job = {"kind": "analyze", "path": rel, "_cancel": False}
        copy = {"copy": True}
        try:
            self.assertTrue(srv.damage_wanted(rel, src))
            self.assertTrue(srv.damage_wanted(rel, src, copy))
            d = srv.damage_for_export(job, src, rel, copy, lambda p: None)      # まだ → 調べて保存する
            self.assertTrue(d["spots"])
            self.assertTrue(srv.damage_path(rel).exists())
            self.assertFalse(srv.damage_wanted(rel, src))
            with unittest.mock.patch.object(srv.tp, "find_damage", side_effect=AssertionError("調べ直した")):
                self.assertEqual(srv.damage_for_export(job, src, rel, copy, lambda p: None)["spots"], d["spots"])
            r = self.c.post("/api/advanced", headers=H, json={"damage_auto": False, "export_check": "full"}).get_json()
            self.assertEqual((r["damage_auto"], r["export_check"]), (False, "full"))
            self.assertEqual(srv.read_config()["export_check"], "full")
            self.assertIsNone(srv.damage_for_export(job, src, rel, copy, lambda p: None))   # 全部のコマを調べる
            self.assertTrue(srv.damage_for_export(job, src, rel, {}, lambda p: None))       # 標準モードは結果を使う
            srv.damage_path(rel).unlink()
            srv._WANT_DMG.clear()
            self.assertFalse(srv.damage_wanted(rel, src))
            self.assertEqual(self.c.post("/api/advanced", headers=H, json={"export_check": "x"}).status_code, 400)
            with unittest.mock.patch.object(srv.tp, "find_damage", side_effect=RuntimeError("試験")):
                self.assertIsNone(srv.damage_for_export(job, src, rel, {}, lambda p: None))  # 失敗しても書き出しは続ける
        finally:
            self.c.post("/api/advanced", headers=H, json={"damage_auto": True, "export_check": "quick"})
            srv.damage_path(rel).unlink(missing_ok=True)
            srv._WANT_DMG.clear()

    def test_update_check(self):
        """新しいバージョンの確認(0.9.204): 知らせる条件・間隔・「しない」・失敗したとき。インターネットには出ない。"""
        saved = dict(srv.UPDATE_LAST), srv.fetch_latest, srv.update_source, srv.CFG.get("update_check")
        srv.update_source = lambda: ("owner/repo", False)
        try:
            srv.UPDATE_LAST.update(at=0.0, latest="", tried=0.0, error="")
            self.assertEqual(self.c.post("/api/advanced", headers=H, json={"update_check": "zzz"}).status_code, 400)
            r = self.c.post("/api/advanced", headers=H, json={"update_check": "day"}).get_json()["update"]
            self.assertEqual((r["every"], r["available"], r["url"]), ("day", False, "https://github.com/owner/repo"))
            self.assertEqual(srv.read_config()["update_check"], "day")
            now = time.time()
            self.assertTrue(srv.update_due(now))
            srv.fetch_latest = lambda: "99.0.10"
            r = self.c.post("/api/update/check", headers=H, json={}).get_json()
            self.assertTrue(r["ok"] and r["available"])
            self.assertEqual(srv.read_config()["update_last"]["latest"], "99.0.10")
            self.assertFalse(srv.update_due(now + 3600))
            self.assertTrue(srv.update_due(now + 86400 + 60))
            self.assertAlmostEqual(r["next"], r["at"] + 86400, delta=1)                     # 次回の予定
            self.c.post("/api/advanced", headers=H, json={"update_check": "off"})
            self.assertFalse(srv.update_due(now + 1e9))
            r = self.c.get("/api/update").get_json()
            self.assertEqual(r["next"], 0)
            self.assertEqual((r["available"], r["newer"]), (False, True))                  # 「しない」なら知らせない
            self.c.post("/api/advanced", headers=H, json={"update_check": "week"})
            srv.fetch_latest = lambda: srv.installed_version()                              # 同じ版
            self.assertFalse(self.c.post("/api/update/check", headers=H, json={}).get_json()["available"])

            def boom():
                raise OSError("offline")
            srv.fetch_latest = boom
            r = self.c.post("/api/update/check", headers=H, json={}).get_json()
            self.assertFalse(r["ok"])
            self.assertTrue(r["error"])
            t = srv.UPDATE_LAST["tried"]
            srv.UPDATE_LAST["at"] = 0.0
            self.assertFalse(srv.update_due(t + 60))                                        # 失敗のあとは間をあける
            self.assertTrue(srv.update_due(t + srv.UPDATE_RETRY + 1))
        finally:
            srv.UPDATE_LAST.clear()
            srv.UPDATE_LAST.update(saved[0])
            srv.fetch_latest, srv.update_source = saved[1], saved[2]
            srv.CFG.pop("update_check", None)
            if saved[3]:
                srv.CFG["update_check"] = saved[3]

    def test_log_gpu_memory(self):
        """ログの環境の GPU のメモリ(0.9.154): 読めればその行が入る。読めなくても報告は作れる。Windows は DXGI で専用・共有。"""
        self.assertEqual(srv._gib(16 * 2**30), "16 GB")
        self.assertEqual(srv._gib(int(15.91 * 2**30)), "15.9 GB")
        vram = srv.gpu_memory()
        self.assertIsInstance(vram, str)
        env = srv.env_summary()
        self.assertEqual(("GPU のメモリ: " + vram) in env, bool(vram))
        if sys.platform.startswith("win") and vram:
            self.assertIn("専用 ", vram)
        # OS の名前・機種・コアの数(0.9.161)
        osl = srv.os_label()
        self.assertIn(f"OS: {osl}", env)
        if sys.platform == "darwin":
            self.assertRegex(osl, r"^macOS \d+")
            self.assertEqual(srv.MAC_OS_NAMES[26], "Tahoe")
        if sys.platform.startswith("win"):
            self.assertRegex(osl, r"^Windows")
        mach = srv.machine_label()
        self.assertEqual(("機種: " + mach) in env, bool(mach))
        cores = srv.cpu_cores()
        if cores:
            self.assertRegex(cores, r"^\d+ コア")
            self.assertIn(cores + "・", env)
        # GPU のドライバー(0.9.156): 読めればその行が入る。Windows 以外は出さない
        drv = srv.gpu_drivers()
        self.assertIsInstance(drv, str)
        self.assertEqual(("GPU のドライバー: " + drv) in env, bool(drv))
        if not sys.platform.startswith("win"):
            self.assertEqual(drv, "")
        # 搭載メモリ(0.9.155): Windows は BIOS の記録から。OS が使える量より少なくはない
        inst = srv.installed_memory()
        if sys.platform.startswith("win"):
            import psutil
            self.assertGreaterEqual(inst, psutil.virtual_memory().total)
            self.assertEqual("搭載 " in env, inst - psutil.virtual_memory().total >= 2**30)
        else:
            self.assertEqual(inst, 0)

    def test_log_shows_settings_in_use(self):
        """ログの「右パネルの値」は実際に使う値(0.9.164): config.json に残る YOLO11 の名前は YOLO26 に読み替えて出す。"""
        conf = srv.read_config()
        saved = conf.get("settings")
        try:
            conf["settings"] = {**srv.DEFAULT_SETTINGS, "model": "yolo11s.pt"}
            srv.write_config(conf)
            line = [l for l in srv.env_summary().splitlines() if l.startswith("右パネルの値: ")][0]
            self.assertIn('"model": "yolo26s.pt"', line)
            self.assertNotIn("yolo11", line)
        finally:
            conf = srv.read_config()
            if saved is None:
                conf.pop("settings", None)
            else:
                conf["settings"] = saved
            srv.write_config(conf)

    def test_activity_log(self):
        """ログ(0.9.140): 設定の変更・画面のエラーを記録し、報告の文章に環境と記録が入る。細かさ・オフ・消す・期間。"""
        alog = srv.alog
        saved_dir, saved_state = alog.DIR, dict(alog.STATE)
        with tempfile.TemporaryDirectory() as td:
            alog.DIR = Path(td) / "logs"
            alog.configure(True, "std", 7)        # この PC の config.json のログの設定に左右されないように
            try:
                r = self.c.get("/api/config").get_json()
                self.assertEqual(r["log"]["level"], "std")
                self.assertTrue(r["log"]["on"])
                r = self.c.post("/api/advanced", headers=H, json={"log": {"on": True, "level": "std", "days": 3}}).get_json()
                self.assertEqual(r["log"]["days"], 3)
                self.assertEqual(srv.read_config()["log_days"], 3)
                srv.save_conf("keyframe", True)                       # 標準では設定の変更を書く
                self.c.post("/api/log/client", headers=H, json={"msg": "x is undefined", "src": "a.js", "line": 3,
                                                                 "stack": f"at f ({Path.home()}/x.js)"})
                rep = self.c.get("/api/log?ua=TestBrowser").get_json()["report"]
                self.assertIn("監視カメラデータ削減 " + srv.VERSION, rep)
                self.assertIn("ブラウザ: TestBrowser", rep)
                self.assertIn("keyframe:", rep)
                self.assertIn("x is undefined", rep)
                self.assertIn("~/x.js", rep)
                self.assertNotIn(str(Path.home()), rep)               # ユーザー名を含むフォルダの場所は ~ に
                self.assertLess(rep.index("x is undefined"), rep.index("keyframe:"))   # 新しいものほど上(0.9.142)
                self.assertIn("    at f (~/x.js)", rep.split("x is undefined", 1)[1].split("\n")[1])   # 続きの行は件の下のまま
                # 簡易: 設定の変更は書かない(エラーは書く)
                self.c.post("/api/advanced", headers=H, json={"log": {"level": "basic"}})
                srv.save_conf("chunk_min", 7)
                self.assertNotIn("chunk_min:", self.c.get("/api/log").get_json()["report"])
                # オフ: 何も書かない。おかしな値は無視
                r = self.c.post("/api/advanced", headers=H, json={"log": {"on": False, "level": "zzz", "days": 99}}).get_json()
                self.assertEqual((r["log"]["on"], r["log"]["level"], r["log"]["days"]), (False, "basic", 3))
                before = alog.size()
                self.c.post("/api/log/client", headers=H, json={"msg": "off"})
                self.assertEqual(alog.size(), before)
                self.assertFalse(srv.read_config()["log_on"])
                # 消す
                self.assertGreaterEqual(self.c.post("/api/log/clear", headers=H).get_json()["removed"], 1)
                self.assertEqual(alog.files(), [])
                # 残す期間を過ぎたファイルは消す
                alog.configure(True, "std", 3)
                alog.DIR.mkdir(exist_ok=True)
                old = alog.DIR / "activity-2000-01-01.log"
                old.write_text("x\n", encoding="utf-8")
                alog.prune()
                self.assertFalse(old.exists())
                self.assertEqual(alog.config_diff({"a": 1, "recent": [1], "s": {"x": 1}}, {"a": 2, "recent": [2], "s": {"x": 1, "y": 2}}),
                                 ["a: 1 → 2", "s.y: (なし) → 2"])
            finally:
                alog.DIR = saved_dir
                alog.STATE.update(saved_state)

    def test_config_backup(self):
        """設定ファイルが壊れていたら、1 つ前の正常な内容(config.json.bak)を使う(0.9.60)。"""
        srv.write_config({"a": 1})
        srv.write_config({"a": 2})                         # .bak には a = 1 が残る
        self.assertEqual(srv.read_config()["a"], 2)
        good = srv.CONFIG_FILE.read_text(encoding="utf-8")
        srv.CONFIG_FILE.write_text('{"a": 3, "broken', encoding="utf-8")   # 書いている途中で落ちた
        self.assertEqual(srv.read_config()["a"], 1)
        srv.CONFIG_FILE.write_text(good, encoding="utf-8")
        self.assertFalse(srv.CONFIG_FILE.with_name("config.json.writing").exists())

    def test_output_names_without_people(self):
        """書き出しは元の名前(_people を付けない。0.9.67)。以前の名前(_people)も書き出し済みとして数え、
        同じフォルダに「_2」付きの名前の録画があれば、それは別の動画の書き出しとして数えず、番号も重ねない。"""
        media, out = srv.CFG["media"], srv.CFG["out"]
        (media / "cam2").mkdir(exist_ok=True)
        (out / "cam2").mkdir(parents=True, exist_ok=True)
        try:
            (media / "cam2" / "c.mp4").write_bytes(b"x")
            (media / "cam2" / "c_2.mp4").write_bytes(b"x")                 # 「_2」付きの名前の録画
            self.assertEqual(srv.out_path("cam2/c.mp4"), out / "cam2" / "c.mp4")
            for n in ("c_people.mp4", "c_people_2.mp4", "c_2.mp4", "c_3.mp4"):
                (out / "cam2" / n).write_bytes(b"o")
            names = sorted(p.name for p in srv.out_versions("cam2/c.mp4"))
            self.assertEqual(names, ["c_3.mp4", "c_people.mp4", "c_people_2.mp4"])   # c_2.mp4 は録画 c_2 の書き出し
            self.assertEqual([p.name for p in srv.out_versions("cam2/c_2.mp4")], ["c_2.mp4"])
            (out / "cam2" / "c.mp4").write_bytes(b"o")
            self.assertEqual(srv.export_dest("cam2/c.mp4", "rename").name, "c_4.mp4")   # c_2 は録画と重なるので飛ばす
        finally:
            shutil.rmtree(media / "cam2"); shutil.rmtree(out / "cam2")

    def test_out_same_as_media_refused(self):
        """出力フォルダを動画フォルダと同じにはできない(元の録画を上書きしないように。0.9.67)。"""
        media = str(srv.CFG["media"])
        r = self.c.post("/api/config", headers=H, json={"media": media, "out": media})
        self.assertEqual(r.status_code, 400)
        self.assertIn("同じにはできません", r.get_json()["error"])
        self.assertNotEqual(srv.CFG["out"].resolve(), srv.CFG["media"].resolve())

    def test_leftovers(self):
        """途中で止まった処理が残したファイルを見つけて消す。このアプリが作る名前のもの以外は触らない(0.9.60)。"""
        out, work = srv.CFG["out"], srv.CFG["work"]
        (out / "sub" / ".連結の作業_x").mkdir(parents=True, exist_ok=True)
        (out / "sub" / ".連結の作業_x" / "part0000.mp4").write_bytes(b"x" * 100)
        (out / ".書きかけ_a_people.mp4").write_bytes(b"x" * 10)
        (out / "a_people.mp4").write_bytes(b"done")                       # 完成したファイル: 触らない
        work.mkdir(parents=True, exist_ok=True)
        (work / "cam").mkdir(exist_ok=True)
        (work / "cam" / "a.mp4.json.writing").write_text("{", encoding="utf-8")
        self.assertEqual([x for x in self.c.get("/api/leftovers").get_json()["items"] if str(out) in x["path"]], [])  # 書いたばかり = 使っている最中かもしれない
        old = time.time() - 600
        for p in [out / "sub" / ".連結の作業_x", out / "sub" / ".連結の作業_x" / "part0000.mp4", out / ".書きかけ_a_people.mp4",
                  work / "cam" / "a.mp4.json.writing"]:
            os.utime(p, (old, old))
        r = self.c.get("/api/leftovers").get_json()
        kinds = sorted(x["kind"] for x in r["items"] if str(srv.CFG["out"]) in x["path"] or str(work) in x["path"])
        self.assertEqual(kinds, ["書きかけの書き出し", "書きかけの解析結果など", "連結書き出しの作業フォルダ"])
        r = self.c.post("/api/leftovers/delete", headers={"X-TP": "1"}).get_json()
        self.assertGreaterEqual(r["deleted"], 3)
        self.assertFalse((out / ".書きかけ_a_people.mp4").exists())
        self.assertFalse((out / "sub" / ".連結の作業_x").exists())
        self.assertTrue((out / "a_people.mp4").exists())
        (out / "a_people.mp4").unlink()

    def test_server_log(self):
        """記録(server.log、0.9.86): 再起動を断った理由を残す。1 MB を超えたら .1 に移して新しく始める。"""
        log = srv.LOG_FILE
        log.unlink(missing_ok=True)
        saved = (srv.CAN_RESTART, dict(srv.JOBS), srv.LOG_MAX)
        try:
            srv.CAN_RESTART = False
            self.assertEqual(self.c.post("/api/restart", headers=H).status_code, 400)
            self.assertIn("start.bat / start.command から起動していない", log.read_text(encoding="utf-8"))
            srv.CAN_RESTART = True                          # 実行中のジョブがあるので、本当には再起動しない
            srv.JOBS["x"] = {"state": "running", "kind": "analyze", "path": "cam/a.mp4"}
            self.assertEqual(self.c.post("/api/restart", headers=H).status_code, 409)
            self.assertIn("ジョブが 1 件(analyze running cam/a.mp4)", log.read_text(encoding="utf-8"))
            srv.LOG_MAX = 10                                # 小さくして、移すところを確かめる
            srv.log_event("あたらしい記録")
            self.assertEqual(log.read_text(encoding="utf-8").count("\n"), 1)
            self.assertIn("ジョブが 1 件", log.with_name("server.log.1").read_text(encoding="utf-8"))
        finally:
            srv.CAN_RESTART, jobs, srv.LOG_MAX = saved
            srv.JOBS.clear()
            srv.JOBS.update(jobs)

    def test_post_needs_header(self):
        """POST は X-TP ヘッダーが無いと断る(他のサイトからの操作を防ぐ)。"""
        r = self.c.post("/api/settings", json={"conf": 0.5})
        self.assertEqual(r.status_code, 403)

    def test_delete_detections(self):
        """選んだ動画の解析結果を消す(0.9.122)。本番・比較の解析結果と破損チェックの結果(0.9.123)を消し、手動の調整・録画は残す。
        空になったフォルダは片付ける(0.9.123)。予約中・実行中の動画は消さない。X-TP ヘッダーが無ければ断る。"""
        rel = "cam/a.mp4"
        work = srv.root("work")
        det = srv.det_path(rel)
        cmp = work / "compare" / rel / "yolo26s_480_1.0.json"
        dmg = srv.damage_path(rel)
        edits = srv.edits_path(rel)
        other = srv.damage_path("cam/broken.mp4")          # 選んでいない動画の破損チェック(残る)
        for p, txt in ((det, '{"version": 3}'), (cmp, "{}"), (dmg, "{}"), (edits, '{"add": [[0, 1]]}')):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(txt, encoding="utf-8")
        # 選んでいない動画の破損チェックは、ツリーに出る本物の形で保存する(版・大きさ・更新時刻つき)
        srv.save_damage("cam/broken.mp4", srv.CFG["media"] / "cam/broken.mp4", {"ver": srv.tp.DAMAGE_VERSION, "spots": [], "rates": []})
        self.assertTrue(other.exists())
        self.assertNotEqual(self.c.post("/api/detections/delete", json={"paths": [rel]}).status_code, 200)
        # 実行中の動画は消さない
        job = {"id": 99999, "kind": "analyze", "path": rel, "state": "running"}
        with srv.LOCK:
            srv.JOBS[99999] = job
        try:
            r = self.c.post("/api/detections/delete", headers=H, json={"paths": [rel]}).get_json()
            self.assertEqual((r["deleted"], r["busy"]), (0, 1))
            self.assertTrue(det.exists())
        finally:
            with srv.LOCK:
                srv.JOBS.pop(99999, None)
        r = self.c.post("/api/detections/delete", headers=H, json={"paths": [rel, "cam/nothing.mp4", "../x.mp4"]}).get_json()
        self.assertEqual((r["deleted"], r["none"], r["busy"]), (1, 1, 0))
        self.assertGreater(r["bytes"], 0)
        self.assertFalse(det.exists())
        self.assertFalse(dmg.exists(), "破損チェックの結果も消す")
        self.assertFalse((work / "compare").exists(), "空になった compare のフォルダも片付ける")
        self.assertTrue(other.exists(), "選んでいない動画の破損チェックは残す")
        self.assertTrue(edits.exists(), "手動の調整は残す")
        self.assertTrue((srv.CFG["media"] / rel).exists(), "録画は残す")
        # 解析結果が無く破損チェックの結果だけある動画も消せる(0.9.176、ユーザー指定)。
        # 画面のボタンはツリーの analyzed / damage を見て押せるようにするので、その値も確かめる
        def tree_file(path):
            stack = [self.c.get("/api/tree").get_json()]
            while stack:
                n = stack.pop()
                if isinstance(n, dict):
                    if n.get("path") == path and "analyzed" in n:
                        return n
                    stack.extend(n.values())
                elif isinstance(n, list):
                    stack.extend(n)
        f = tree_file("cam/broken.mp4")
        self.assertIsNotNone(f)
        self.assertFalse(f["analyzed"])
        self.assertTrue(f["damage"], "破損チェックの結果だけある動画は damage が入る(削除ボタンが押せる)")
        # 最後の 1 つを消すと、空になった .trim_people そのものも片付ける
        edits.unlink()
        for d in (edits.parent, edits.parent.parent):
            d.rmdir()
        r = self.c.post("/api/detections/delete", headers=H, json={"paths": ["cam/broken.mp4"]}).get_json()
        self.assertEqual(r["deleted"], 1)
        self.assertFalse(work.exists(), ".trim_people も空になったら消す")
        self.assertFalse(tree_file("cam/broken.mp4")["damage"], "消したら破損未チェックに戻る")

    def test_tree(self):
        """フォルダツリーに動画が出る。"""
        r = self.c.get("/api/tree")
        self.assertEqual(r.status_code, 200)
        names = json.dumps(r.get_json(), ensure_ascii=False)
        self.assertIn("a.mp4", names)

    def test_treescan_skips_missing_dirs(self):
        """一覧の控え(TreeScan)は、親フォルダの一覧に無いフォルダを問い合わせない(0.9.184。遠くの NAS では無いフォルダへの
        問い合わせも 1 往復かかり、解析結果の置き場の無いフォルダ約 480 個に約 25 秒かかっていた)。同時に取る prefetch も同じ結果。"""
        media = srv.CFG["media"]
        calls = []
        orig = os.scandir

        def spy(p):
            calls.append(str(p))
            return orig(p)
        with mock.patch.object(srv.os, "scandir", spy):
            sc = srv.TreeScan([media])
            self.assertEqual(sc.listing(media / "no_such" / "deeper"), {})
            self.assertNotIn(str(media / "no_such"), calls, "親の一覧に無いフォルダは問い合わせない")
            self.assertIn(str(media), calls)
            self.assertIn("a.mp4", sc.listing(media / "cam"))
            sc2 = srv.TreeScan([media])
            sc2.prefetch([media / "cam", media / "nothing"])
            self.assertEqual(set(sc2.listing(media / "cam")), set(sc.listing(media / "cam")))
            outside = srv.TreeScan([media / "cam"])     # 控えの外のフォルダは今までどおり問い合わせる
            outside.listing(media.parent / "elsewhere_xyz")
            self.assertIn(str(media.parent / "elsewhere_xyz"), calls)
        self.assertEqual(json.dumps(srv.build_tree(media), sort_keys=True, default=str),
                         json.dumps(srv.build_tree(media), sort_keys=True, default=str))

    def test_tree_progress(self):
        """一覧の進み具合(0.9.178。フォルダの切り替え中に画面に出す): 作っている最中はフォルダ・動画の数を返し、
        終わったら running=False。途中で失敗しても登録が残らない。"""
        self.assertEqual(self.c.get("/api/tree/progress").get_json(), {"running": False})
        seen = []
        orig = srv.file_info

        def spy(*a, **k):   # 一覧を作っている最中に進み具合を聞く
            seen.append(self.c.get("/api/tree/progress").get_json())
            return orig(*a, **k)
        with mock.patch.object(srv, "file_info", spy):
            self.c.get("/api/tree")
        self.assertTrue(seen and all(p["running"] for p in seen))
        self.assertGreaterEqual(seen[-1]["dirs"], 1)
        fs = [p["files"] for p in seen]
        self.assertEqual(fs, sorted(fs), "数は減らない")
        # 0.9.185: 数はフォルダの一覧を取るたびに足す(先にまとめて取るので、組み立てる前に動画の数がそろう)
        self.assertEqual(fs[-1], self.c.get("/api/tree").get_json()["count"], "最後は一覧の本数と同じ")
        self.assertEqual(self.c.get("/api/tree/progress").get_json(), {"running": False})
        with mock.patch.object(srv, "file_info", side_effect=RuntimeError("x")):
            with self.assertRaises(RuntimeError):
                srv.build_tree(srv.CFG["media"])
        self.assertEqual(srv.TREE_SCANS, [], "失敗しても登録が残らない")

    def test_scan_keyframes_prep(self):
        """キーフレームを調べている間は job["prep"] に「キーフレームを調べています ○%」を出し、終わったら消す。
        取り消されたら止める(0.9.179、ユーザー指定。遠くの NAS で 0% のまま始まらないように見えた)。"""
        job = {"_cancel": False, "prep": None}
        seen = []

        def fake(ffmpeg, src, progress=None, duration=0.0):
            progress(0.4)
            seen.append(job["prep"])
            return [0.0, 1.0]
        src = srv.CFG["media"] / "cam" / "a.mp4"
        with mock.patch.object(srv.tp, "keyframe_times", fake):
            self.assertEqual(srv.scan_keyframes(job, src), [0.0, 1.0])
            self.assertIn("キーフレームを調べています 40%", seen[0])
            self.assertIsNone(job["prep"])
            job["_cancel"] = True
            with self.assertRaises(srv.Cancelled):
                srv.scan_keyframes(job, src)
            self.assertIsNone(job["prep"], "取り消しても残らない")
        # 0.9.183: 解析間隔を渡すと、最初の部分で使えないと分かれば全体を読まずに None(全フレーム方式)
        job["_cancel"] = False
        seen.clear()
        with mock.patch.object(srv.tp, "keyframe_usable", return_value=False), \
                mock.patch.object(srv.tp, "keyframe_times", fake):
            self.assertIsNone(srv.scan_keyframes(job, src, 1.0))
            self.assertEqual(seen, [], "全体は読まない")
            self.assertIsNone(job["prep"])
        with mock.patch.object(srv.tp, "keyframe_usable", return_value=True), \
                mock.patch.object(srv.tp, "keyframe_times", fake):
            self.assertEqual(srv.scan_keyframes(job, src, 1.0), [0.0, 1.0])
        html = (Path(srv.BASE) / "static" / "index.html").read_text(encoding="utf-8")
        self.assertIn("function runText(j, k) { return j.prep ? j.prep", html)

    def test_crumb_buttons_visible(self):
        """プレビューの上のボタン(解析設定を比較・エクスプローラーで表示)は白地 + 濃い枠で、周りと見分けられる(0.9.186、ユーザーの指摘)。"""
        html = (Path(srv.BASE) / "static" / "index.html").read_text(encoding="utf-8")
        self.assertIn(".zoombar button.sm, #crumb button { background: var(--panel); border-color: var(--muted); }", html)
        self.assertIn("#crumb button { border-color: var(--muted); }", html)

    def test_tree_cover_ui(self):
        """起動したとき・↻ で動画の一覧を読み込んでいる間は、画面を暗くして進み具合を出す(0.9.180、ユーザー指定)。"""
        html = (Path(srv.BASE) / "static" / "index.html").read_text(encoding="utf-8")
        for s in ('id="treeCover"', "loadTree({ cover: true })", "$('#reloadTree').onclick = () => loadTree({ cover: true })",
                  "$('#treeCover').hidden = true", "function treeProgText(p)", "saveTreeCount();"):
            self.assertIn(s, html)
        self.assertIn(".then(() => loadTree({ cover: true }))", html, "起動したとき")

    def test_dir_switch_busy_ui(self):
        """フォルダの切り替え中は窓を閉じられない・ぐるぐると経過を出す(0.9.178、ユーザー指定)。"""
        html = (Path(srv.BASE) / "static" / "index.html").read_text(encoding="utf-8")
        for s in ("setDirBusy(true)", "/api/tree/progress", "ioDlg.addEventListener('cancel'", "tp-spin"):
            self.assertIn(s, html)

    def test_tree_skips_at_folders(self):
        """「.」「@」で始まるフォルダは読まない(0.9.177、ユーザー指定。Synology の @SSRECMETA に約 32 万ファイルあり、
        NAS 越しで切り替えに 5 分かかっていた)。ツリーにも、フォルダの一括予約(iter_videos)にも出ない。
        また、フォルダの一覧の控え(TreeScan)を使ったツリーの値が、1 本ずつ調べた値(file_info)と同じ。"""
        media = srv.CFG["media"]
        src = media / "cam" / "a.mp4"
        made = [media / "@SSRECMETA" / "Preview" / "x.mp4", media / "cam" / "@eaDir" / "y.mp4",
                media / ".hidden" / "z.mp4"]
        try:
            for p in made:
                p.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, p)
            # 解析済み・書き出し済み・破損チェック済みの印が、控えを使っても同じになるか
            det = srv.det_path("cam/a.mp4")
            det.parent.mkdir(parents=True, exist_ok=True)
            det.write_text('{"version": %d}' % srv.tp.DET_VERSION, encoding="utf-8")
            out = srv.out_path("cam/a.mp4")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"x")
            (out.parent / "a_2.mp4").write_bytes(b"xx")
            srv.save_damage("cam/a.mp4", src, {"ver": srv.tp.DAMAGE_VERSION, "spots": [[1, 2]], "rates": []})
            tree = self.c.get("/api/tree").get_json()
            names = json.dumps(tree, ensure_ascii=False)
            for bad in ("@SSRECMETA", "@eaDir", ".hidden", "x.mp4", "y.mp4", "z.mp4"):
                self.assertNotIn(bad, names)
            self.assertEqual(sorted(srv.rel_of(p) for p in srv.iter_videos(media)), ["cam/a.mp4", "cam/broken.mp4"])
            cam = next(d for d in tree["dirs"] if d["name"] == "cam")
            for f in cam["files"]:
                self.assertEqual(f, srv.file_info(media / f["path"]), f["path"])
            a = next(f for f in cam["files"] if f["name"] == "a.mp4")
            self.assertTrue(a["analyzed"])
            self.assertEqual((a["outputs"], a["damage"]["spots"]), (2, 1))
            self.assertEqual(tree["exported"], 1)
        finally:
            for p in made:
                shutil.rmtree(p.parents[1] if p.parent.name == "Preview" else p.parent, ignore_errors=True)
            for p in (srv.det_path("cam/a.mp4"), srv.damage_path("cam/a.mp4"),
                      srv.out_path("cam/a.mp4"), srv.out_path("cam/a.mp4").parent / "a_2.mp4"):
                p.unlink(missing_ok=True)

    def test_settings_roi(self):
        """検出する範囲は 0〜1 に収め、左上・右下の順にそろえ、小さすぎる範囲は捨てる。"""
        r = self.c.post("/api/settings", headers=H,
                        json={"roi": [[0.8, 0.9, 0.2, 0.1], [-1, 0, 2, 0.5], [0.5, 0.5, 0.501, 0.9], "x"]})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["roi"], [[0.2, 0.1, 0.8, 0.9], [0.0, 0.0, 1.0, 0.5]])
        self.assertEqual(self.c.get("/api/settings").get_json()["roi"], [[0.2, 0.1, 0.8, 0.9], [0.0, 0.0, 1.0, 0.5]])
        # 多角形(0.9.71): 0〜1 に収め、続けて同じ点・最後の閉じる点を除く。3 点未満・面積ほぼ 0・角が多すぎる分は捨てる
        poly = [[0.1, 0.2], [0.1, 0.2], [1.5, 0.3], [0.5, 0.9], [0.1, 0.2]]
        r = self.c.post("/api/settings", headers=H, json={"roi": [poly, [[0, 0], [1, 1]], [[0, 0], [0.5, 0.5], [1, 1]],
                                                                  [0.2, 0.1, 0.8, 0.9]], "roi_pt": "foot"})
        self.assertEqual(r.get_json()["roi"], [[[0.1, 0.2], [1.0, 0.3], [0.5, 0.9]], [0.2, 0.1, 0.8, 0.9]])
        self.assertEqual(r.get_json()["roi_pt"], "foot")
        self.assertEqual(self.c.post("/api/settings", headers=H, json={"roi_pt": "x"}).get_json()["roi_pt"], "center")
        self.c.post("/api/settings", headers=H, json={"roi": []})
        self.assertEqual(self.c.get("/api/settings").get_json()["roi"], [])

    def test_settings_enc_height(self):
        """書き出しの解像度は 0 / 1080 / 720 だけ。それ以外は元のまま(0)。"""
        for v, want in ((720, 720), ("1080", 1080), (999, 0), ("x", 0), (0, 0)):
            r = self.c.post("/api/settings", headers=H, json={"enc_height": v})
            self.assertEqual(r.status_code, 200)
            self.assertEqual(self.c.get("/api/settings").get_json()["enc_height"], want)

    def test_settings_model_only_yolo26(self):
        """使えるモデルは YOLO26 だけ(0.9.89)。以前の YOLO11 は同じ大きさの YOLO26 に、知らない名前は標準に。
        本番の設定・名前付きの設定・ジョブの解析の値のどれでも同じ。"""
        for v, want in (("yolo26m.pt", "yolo26m.pt"), ("yolo11s.pt", "yolo26s.pt"), ("yolo11n.pt", "yolo26n.pt"),
                        ("yolo11m.pt", "yolo26m.pt"), ("yolov8x.pt", "yolo26s.pt"), ("", "yolo26s.pt")):
            r = self.c.post("/api/settings", headers=H, json={"model": v})
            self.assertEqual(r.status_code, 200)
            self.assertEqual(self.c.get("/api/settings").get_json()["model"], want, v)
            self.assertEqual(srv.analysis_params({"analyze": {"model": v}})["model"], want, v)
        conf = {"presets": {"古い": {**srv.DEFAULT_SETTINGS, "model": "yolo11m.pt"}}}
        self.assertEqual(srv.load_presets(conf, "analysis")["古い"]["model"], "yolo26m.pt")
        self.assertEqual(srv.MODELS_USABLE, ("yolo26n.pt", "yolo26s.pt", "yolo26m.pt"))

    def test_settings_timelapse_range(self):
        """早送りの倍率は範囲内の整数なら何でも(スライダー)。範囲外は端に収め、数でなければ既定。"""
        for k, v, want in (("tl_speed", 105, 105), ("tl_speed", "2000", 2000), ("tl_speed", 3600, 3600), ("tl_speed", 5000, 3600),
                           ("tl_speed", 5, 10), ("tl_speed", "x", 20),
                           ("tl_key", 7, 7), ("tl_key", 0, 1), ("tl_key", 300, 300), ("tl_key", 500, 300), ("tl_key", None, 1)):
            r = self.c.post("/api/settings", headers=H, json={k: v})
            self.assertEqual(r.status_code, 200)
            self.assertEqual(self.c.get("/api/settings").get_json()[k], want, (k, v))

    def test_edits_saved_and_used(self):
        """手動の調整は動画ごとに保存され、予約の書き出し(segments_for に rel を渡す)で使われる(0.9.73)。"""
        rel = "cam/a.mp4"
        self.assertEqual(self.c.get("/api/edits/" + rel).get_json(), {"add": [], "cut": [], "off": []})
        r = self.c.post("/api/edits/" + rel, headers=H, json={"add": [[30.0, 31.0], [5, 4], "x"], "cut": [[10.5, 11.0]], "off": []})
        self.assertEqual(r.get_json(), {"add": [[30.0, 31.0]], "cut": [[10.5, 11.0]], "off": []})
        self.assertTrue(srv.edits_path(rel).exists())
        det = {"samples": [{"t": 10.0, "boxes": [[0.1, 0.1, 0.3, 0.5, 0.9, 0]]}], "motion": [], "duration": 60.0, "interval": 1.0}
        params = {"trim": {"conf": 0.35, "padb": 0, "pada": 0, "gap": 0}}
        self.assertEqual(srv.segments_for(det, params), [(10.0, 11.0)])                         # rel なし = 自動のまま
        self.assertEqual(srv.segments_for(det, params, rel), [(10.0, 10.5), (30.0, 31.0)])      # 手動の調整を当てる
        self.assertEqual(srv.segments_for(det, {**params, "segments": [[1, 2]]}, rel), [(1.0, 2.0)])   # 画面から送った区間はそのまま
        # 動画ごとの設定(0.9.192): 調整したときの設定で自動の区間を作る。予約の値・ルールの値が違っても区間は変わらない
        pin = {"conf": 0.35, "padb": 0, "pada": 0, "gap": 0, "targets": "p", "motion": "off", "zzz": 1}
        r = self.c.post("/api/edits/" + rel, headers=H, json={"cut": [[10.5, 11.0]], "trim": pin}).get_json()
        self.assertEqual(r["trim"], {"conf": 0.35, "padb": 0.0, "pada": 0.0, "gap": 0.0, "targets": "p", "motion": "off"})
        other = {"trim": {"conf": 0.99, "padb": 4, "pada": 4, "gap": 10}}                       # 自動の区間が無くなる値
        self.assertEqual(srv.segments_for(det, other, rel), [(10.0, 10.5)])
        self.assertEqual(srv.segments_for(det, other), [])                                      # rel なし = 渡した値のまま
        r = self.c.post("/api/enqueue", headers=H, json={"kind": "export", "paths": [rel, "cam/broken.mp4"], **other}).get_json()
        self.assertEqual(r["pinned"], 1)                                                        # 動画ごとの設定で書き出す本数
        for k in (rel, "cam/broken.mp4"):                                                       # ワーカーは動かしていないので消すだけ
            srv.JOBS.pop(k, None)
        try:
            r = self.c.post("/api/advanced", headers=H, json={"edit_pin": False}).get_json()
            self.assertFalse(r["edit_pin"])
            self.assertFalse(srv.read_config()["edit_pin"])
            self.assertEqual(srv.segments_for(det, other, rel), [])                             # 0.9.191 までと同じ
            self.assertIsNone(srv.pinned_trim(rel))
        finally:
            self.assertTrue(self.c.post("/api/advanced", headers=H, json={"edit_pin": True}).get_json()["edit_pin"])
        r = self.c.post("/api/edits/" + rel, headers=H, json={"add": [], "cut": [], "off": [], "trim": pin}).get_json()
        self.assertNotIn("trim", r)                                                             # 調整が無ければ持たない
        self.c.post("/api/edits/" + rel, headers=H, json={})                                    # 空 → ファイルを消す
        self.assertFalse(srv.edits_path(rel).exists())
        self.assertEqual(self.c.get("/api/edits/../x.mp4").status_code, 404)

    def test_media_info(self):
        """動画の情報の API(解像度・形式・大きさ。0.9.72)。動画フォルダの外は読めない。"""
        d = self.c.get("/api/info/cam/a.mp4").get_json()
        self.assertEqual((d["video"]["codec"], d["video"]["width"]), ("h264", 320))
        self.assertEqual(d["size"], (srv.CFG["media"] / "cam" / "a.mp4").stat().st_size)
        self.assertEqual(self.c.get("/api/info/../x.mp4").status_code, 404)

    def test_damage(self):
        """破損チェックの API: 未確認 → 調べる → 結果が保存される。"""
        r = self.c.get("/api/damage/cam/broken.mp4")
        self.assertEqual(r.get_json(), {"checked": False})
        r = self.c.post("/api/damage/cam/broken.mp4", headers=H, json={})
        d = r.get_json()
        self.assertTrue(d["checked"])
        self.assertGreater(len(d["spots"]), 0)
        self.assertEqual(self.c.get("/api/damage/cam/broken.mp4").get_json()["spots"], d["spots"])   # 保存される
        r = self.c.post("/api/damage/cam/a.mp4", headers=H, json={})
        self.assertEqual(r.get_json()["spots"], [])

    def test_tour_seen(self):
        """チュートリアルの「ようこそ」を出したことを config.json に覚える(0.9.48)。"""
        self.assertFalse(self.c.get("/api/config").get_json()["tour_seen"])
        self.assertEqual(self.c.post("/api/tour_seen").status_code, 403)          # X-TP が要る
        self.assertEqual(self.c.post("/api/tour_seen", headers=H).status_code, 200)
        self.assertTrue(self.c.get("/api/config").get_json()["tour_seen"])
        self.assertTrue(json.loads(srv.CONFIG_FILE.read_text(encoding="utf-8"))["tour_seen"])

    def test_whatsnew(self):
        """新しい版の変更点(0.9.190): 前に見た版より新しく今の版までの記録を返す。初めて・同じ版なら空。見たら覚える。"""
        self.assertEqual(srv.ver_tuple("0.9.184〜0.9.185"), (0, 9, 185))
        self.assertEqual(srv.ver_tuple(""), ())
        self.assertLess(srv.ver_tuple("0.9.99"), srv.ver_tuple("0.9.100"))
        w = self.c.get("/api/whatsnew").get_json()
        self.assertEqual((w["prev"], w["entries"]), (None, []))                    # 初めての PC は出さない
        self.assertEqual(self.c.post("/api/whatsnew/seen").status_code, 403)       # X-TP が要る
        self.c.post("/api/whatsnew/seen", headers=H)
        w = self.c.get("/api/whatsnew").get_json()
        self.assertEqual((w["prev"], w["entries"]), (srv.VERSION, []))            # 見た版と同じ
        cur = srv.ver_tuple(srv.VERSION)
        old = ".".join(map(str, cur[:-1] + (max(0, cur[-1] - 3),)))
        srv.save_conf("seen_version", old)
        w = self.c.get("/api/whatsnew").get_json()
        self.assertEqual(w["prev"], old)
        self.assertTrue(w["entries"])
        vs = [srv.ver_tuple(e["ver"]) for e in w["entries"]]
        self.assertTrue(all(srv.ver_tuple(old) < v <= cur for v in vs))
        if w["kind"] == "dev":
            self.assertEqual(vs[0], cur)                                           # いちばん新しい = 今の版
        with mock.patch.object(srv, "WHATSNEW_MAX", 1):
            w2 = self.c.get("/api/whatsnew").get_json()
            self.assertEqual((len(w2["entries"]), w2["more"]), (1, len(w["entries"]) - 1 + w["more"]))
        self.c.post("/api/whatsnew/seen", headers=H)
        self.assertEqual(self.c.get("/api/whatsnew").get_json()["entries"], [])
        html = (Path(srv.BASE) / "static" / "index.html").read_text(encoding="utf-8")
        for s in ('id="whatsNew"', "async function showWhatsNew()", ".then(restoreFromCompare).then(showWhatsNew)"):
            self.assertIn(s, html)

    def test_pin_keeps_global_settings_ui(self):
        """📌 の動画を選んでいる間も、サーバーの右パネルの値・一括の予約はふだんの値(0.9.197): 保存は globalSettings、
        予約・連結は globalTrim、focus で読み直すときは控えに入れる、名前付きの設定の比較・保存もふだんの値。"""
        html = (Path(srv.BASE) / "static" / "index.html").read_text(encoding="utf-8")
        for s in ("const globalSettings = () => pinActive() ? { ...panelSettings(), ...state.pinSaved } : panelSettings();",
                  "saveT = setTimeout(() => post('/api/settings', globalSettings())",
                  "state.pinSaved = pickKeys(s, PIN_KEYS);",
                  "post('/api/batch', { kind, folder: n.path, force, analyze: analyzeOpts(), trim: globalTrim(),",
                  "post('/api/enqueue', { kind, paths: sel, analyze: analyzeOpts(), trim: globalTrim(),",
                  "post('/api/concat/info', { trim: state.cc.run ? state.cc.run.trim : globalTrim() })",
                  "!sameSettings(globalSettings(), pk.list[pk.cur], KIND_KEYS[kind])"):
            self.assertIn(s, html)
        self.assertNotIn("post('/api/settings', panelSettings())", html)                  # どこからもパネルの値をそのまま保存しない
        # 📌 の値を読み込む・ふだんの値に戻すときの短い知らせ(0.9.198)
        for s in ("function pinDiffText(a, b)", "function pinRestore(reset = false)",
                  "toast('📌 この動画だけの設定を右に読み込みました: ' + diff, 6000)", "if (state.pinSaved) { pinRestore(); }"):
            self.assertIn(s, html)

    def test_font_size_setting(self):
        """文字の大きさ(小・中・大。0.9.201)。どの画面も最初に font-size.js を読み、文字の大きさは --fs の倍率付きで書く
        (決まった px のまま残すと、その所だけ大きさが変わらない)。中 = 1 倍。"""
        import re
        js = (Path(srv.BASE) / "static" / "font-size.js").read_text(encoding="utf-8")
        self.assertIn("const SCALE = { small: 0.9, medium: 1, large: 1.15 };", js)
        for name in ("index.html", "compare.html", "manual.html", "changes.html", "terms.html"):
            html = (Path(srv.BASE) / "static" / name).read_text(encoding="utf-8")
            self.assertIn('<meta charset="utf-8">\n<script src="/static/font-size.js"></script>', html, name)
            self.assertEqual(re.findall(r"font-size:\s*\d+(?:\.\d+)?px", html), [], name)
            self.assertEqual(re.findall(r"(?<![\w.-])font:\s*\d+(?:\.\d+)?px", html), [], name)
        html = (Path(srv.BASE) / "static" / "index.html").read_text(encoding="utf-8")
        for v in ("small", "medium", "large"):
            self.assertIn(f'name="fsSel" value="{v}"', html)

    def test_theme_all_pages(self):
        """画面の明るさ(0.9.202): どの画面も </style> の直後に共通の theme.js を読み、詳細設定で選んだ明るさに従う。"""
        js = (Path(srv.BASE) / "static" / "theme.js").read_text(encoding="utf-8")
        self.assertIn("localStorage.setItem('tp_theme', v)", js)
        for name in ("index.html", "compare.html", "manual.html", "changes.html", "terms.html"):
            html = (Path(srv.BASE) / "static" / name).read_text(encoding="utf-8")
            self.assertIn('</style>\n<script src="/static/theme.js"></script>', html, name)
        html = (Path(srv.BASE) / "static" / "index.html").read_text(encoding="utf-8")
        self.assertNotIn("r.media.mediaText = want", html)          # 本番画面だけの書き換えは共通の部品へ移した

    def test_toast_time_bar(self):
        """短い知らせの下に、消えるまでの残り時間の線(0.9.199)。本番画面・比較画面とも、知らせの長さで縮む。"""
        for name in ("index.html", "compare.html"):
            html = (Path(srv.BASE) / "static" / name).read_text(encoding="utf-8")
            for s in ("bar.className = 'tbar'; bar.style.animationDuration = ms + 'ms';", "@keyframes tp-tbar", "#toast .tbar {"):
                self.assertIn(s, html, name)

    def test_terms(self):
        """利用規約への同意(0.9.49): 版を config.json に覚え、違う版は断る。"""
        t = self.c.get("/api/config").get_json()["terms"]
        self.assertEqual((t["current"], t["agreed"]), (srv.terms_version(), 0))
        self.assertGreaterEqual(t["current"], 1)
        self.assertEqual(self.c.post("/api/terms", json={"version": t["current"]}).status_code, 403)       # X-TP が要る
        self.assertEqual(self.c.post("/api/terms", headers=H, json={"version": t["current"] + 1}).status_code, 400)
        self.assertEqual(self.c.post("/api/terms", headers=H, json={}).status_code, 400)
        r = self.c.post("/api/terms", headers=H, json={"version": t["current"]})
        self.assertEqual(r.status_code, 200)
        t2 = self.c.get("/api/config").get_json()["terms"]
        self.assertEqual(t2["agreed"], t["current"])
        self.assertIsNotNone(t2["agreed_at"])
        self.assertEqual(json.loads(srv.CONFIG_FILE.read_text(encoding="utf-8"))["terms"]["agreed"], t["current"])
        self.assertEqual((t["need"], t["reason"], t2["need"], t2["reason"]), (True, "new", False, ""))
        # 環境が変わった(別の PC にコピー・別のユーザー)・規約の版が上がった → もう一度同意を求める(0.9.50)
        conf = json.loads(srv.CONFIG_FILE.read_text(encoding="utf-8"))
        self.assertEqual(conf["terms"]["env"], srv.env_mark())
        self.assertEqual(len(srv.env_mark()), 16)
        conf["terms"]["env"] = "0123456789abcdef"
        srv.CONFIG_FILE.write_text(json.dumps(conf), encoding="utf-8")
        t3 = self.c.get("/api/config").get_json()["terms"]
        self.assertEqual((t3["need"], t3["reason"]), (True, "env"))
        conf["terms"]["env"], conf["terms"]["agreed"] = srv.env_mark(), t["current"] - 1
        srv.CONFIG_FILE.write_text(json.dumps(conf), encoding="utf-8")
        t4 = self.c.get("/api/config").get_json()["terms"]
        self.assertEqual((t4["need"], t4["reason"]), (True, "version" if t["current"] > 1 else "new"))
        del conf["terms"]["env"]                                   # 0.9.49 の記録(印なし)は初めての同意として扱う
        conf["terms"]["agreed"] = t["current"]
        srv.CONFIG_FILE.write_text(json.dumps(conf), encoding="utf-8")
        t5 = self.c.get("/api/config").get_json()["terms"]
        self.assertEqual((t5["need"], t5["reason"]), (True, "new"))

    def test_damage_batch(self):
        """破損・コマの速さのチェックを一括予約でき、ツリーに結果(壊れた箇所の数)が出る。"""
        import time as _t
        r = self.c.post("/api/enqueue", headers=H, json={"kind": "damage", "paths": ["cam/a.mp4", "cam/broken.mp4"]})
        self.assertEqual(r.get_json()["added"], 2)
        # このテストではワーカーを動かしていないので、予約したジョブをその場で実行する
        for rel in ("cam/a.mp4", "cam/broken.mp4"):
            job = srv.JOBS["damage:" + rel]
            srv.run_damage(job, srv.video_path(rel), rel, lambda p: None)
            job["state"] = "done"
        files = {f["name"]: f for d in self.c.get("/api/tree").get_json()["dirs"] for f in d["files"]}
        self.assertEqual(files["a.mp4"]["damage"]["spots"], 0)
        self.assertGreater(files["broken.mp4"]["damage"]["spots"], 0)
        tree = self.c.get("/api/tree").get_json()
        self.assertEqual(tree["dmg_checked"], 2)
        self.assertEqual(tree["dmg_bad"], 1)
        # チェック済みはフォルダの一括予約で省く
        r = self.c.post("/api/batch", headers=H, json={"kind": "damage", "folder": ""})
        self.assertEqual(r.get_json()["skipped_done"], 2)

    def test_export_name_when_exists(self):
        """同じ名前の書き出しファイルがあるとき: 上書きなら元の名前、名前を変えるなら _2, _3 …。一覧はいちばん新しいもの。"""
        import os
        import time as _t
        rel = "cam/a.mp4"
        base = srv.out_path(rel)
        base.parent.mkdir(parents=True, exist_ok=True)
        self.assertEqual(srv.export_dest(rel, "rename"), base)          # まだ無いときは元の名前
        base.write_bytes(b"old")
        self.assertEqual(srv.export_dest(rel, "overwrite"), base)
        second = srv.export_dest(rel, "rename")
        self.assertEqual(second.name, "a_2.mp4")
        second.write_bytes(b"new")
        os.utime(second, (_t.time() + 5, _t.time() + 5))
        self.assertEqual(srv.export_dest(rel, "rename").name, "a_3.mp4")
        f = [x for d in self.c.get("/api/tree").get_json()["dirs"] for x in d["files"] if x["name"] == "a.mp4"][0]
        self.assertEqual(f["output"], "cam/a_2.mp4")
        self.assertEqual(f["outputs"], 2)
        # 設定として保存できる(不正な値は上書き)
        self.assertEqual(self.c.post("/api/settings", headers=H, json={"exists": "rename"}).get_json()["exists"], "rename")
        self.assertEqual(self.c.post("/api/settings", headers=H, json={"exists": "x"}).get_json()["exists"], "overwrite")
        base.unlink(); second.unlink()

    def test_path_outside_media_is_refused(self):
        """動画フォルダの外は読めない。"""
        r = self.c.get("/api/damage/../config.json")
        self.assertIn(r.status_code, (400, 404))

    def test_queue_out_free(self):
        """処理キューの応答に、出力フォルダ・動画フォルダのドライブの空き容量が入る(0.9.95・0.9.96)。
        測るのは裏のスレッド(応答を待たせない)なので、初めは None のことがあり、測り終われば値が出る。
        出力フォルダがまだ無くても親で測る。"""
        self.assertIn("out_free", self.c.get("/api/queue").get_json())
        srv.drive_free(srv.CFG["out"], srv._OUT_FREE, wait=True)
        srv.drive_free(srv.CFG["media"], srv._MEDIA_FREE, wait=True)
        q = self.c.get("/api/queue").get_json()
        self.assertGreater(q["out_free"]["free"], 0)
        self.assertGreaterEqual(q["out_free"]["total"], q["out_free"]["free"])
        self.assertGreater(q["media_free"]["free"], 0)       # 動画フォルダのドライブも(0.9.96)
        cache = {"t": 0.0, "dir": None, "v": None}
        self.assertGreater(srv.drive_free(Path(srv.CFG["out"]) / "まだ無い" / "フォルダ", cache, wait=True)["free"], 0)
        # 5 秒以内はもう一度測らない(前の値をそのまま返す)
        cache["v"] = {"free": 1, "total": 2}
        self.assertEqual(srv.drive_free(Path(srv.CFG["out"]) / "まだ無い" / "フォルダ", cache)["free"], 1)

    def test_pause(self):
        """一時停止中は新しいジョブを始めず、再開すると戻る。止めていた時間が数えられる。"""
        import time as _t
        job = {"kind": "analyze"}
        self.assertTrue(srv.can_start(job))
        r = self.c.post("/api/pause", headers=H, json={"paused": True})
        self.assertTrue(r.get_json()["paused"])
        self.assertTrue(self.c.get("/api/queue").get_json()["paused"])
        self.assertFalse(srv.can_start(job))
        before = srv.paused_total()
        _t.sleep(0.3)
        self.assertGreater(srv.paused_total() - before, 0.25)
        r = self.c.post("/api/pause", headers=H, json={"paused": False})
        self.assertFalse(r.get_json()["paused"])
        self.assertTrue(srv.can_start(job))
        self.assertFalse(self.c.post("/api/pause", json={"paused": True}).status_code == 200)   # X-TP 無しは断る

    def test_segments_for_roi(self):
        """サーバーの区間計算でも検出する範囲が効く。"""
        det = {"samples": [{"t": 5.0, "boxes": [[0.0, 0.0, 0.2, 0.2, 0.9, 0]]},
                           {"t": 30.0, "boxes": [[0.7, 0.7, 0.9, 0.9, 0.9, 0]]}],
               "motion": [], "duration": 60.0, "interval": 1.0}
        trim = {"conf": 0.35, "padb": 0, "pada": 0, "gap": 0}
        self.assertEqual(len(srv.segments_for(det, {"trim": trim})), 2)
        self.assertEqual(srv.segments_for(det, {"trim": trim | {"roi": [[0.5, 0.5, 1, 1]]}}), [(30.0, 31.0)])
        tri = [[0.5, 0.5], [1, 0.5], [1, 1]]                                  # 右下の三角(多角形)
        self.assertEqual(srv.segments_for(det, {"trim": trim | {"roi": [tri]}}), [(30.0, 31.0)])

    def test_segments_for_roi_ex(self):
        """サーバーの区間計算・設定の保存でも無視する範囲が効く(0.9.84)。"""
        det = {"samples": [{"t": 5.0, "boxes": [[0.50, 0.80, 0.53, 0.86, 0.9, 0]]},
                           {"t": 30.0, "boxes": [[0.45, 0.55, 0.60, 0.95, 0.9, 0]]}],
               "motion": [], "duration": 60.0, "interval": 1.0}
        trim = {"conf": 0.35, "padb": 0, "pada": 0, "gap": 0}
        self.assertEqual(srv.segments_for(det, {"trim": trim | {"roi_ex": [[0.48, 0.78, 0.56, 0.88]]}}), [(30.0, 31.0)])
        self.assertEqual(srv.segments_for(det, {"trim": trim | {"roi_ex": "x"}}), [(5.0, 6.0), (30.0, 31.0)])
        r = self.c.post("/api/settings", headers=H, json={"roi_ex": [[0.56, 0.88, 0.48, 0.78], "x"]})
        self.assertEqual(r.get_json()["roi_ex"], [[0.48, 0.78, 0.56, 0.88]])
        self.assertIn("roi_ex", srv.params_from_settings(srv.current_settings())["trim"])
        self.c.post("/api/settings", headers=H, json={"roi_ex": []})
        self.assertEqual(self.c.get("/api/settings").get_json()["roi_ex"], [])

    def test_segments_for_still_v(self):
        """サーバーの区間計算・設定の保存・名前付きの設定でも「止まっている乗り物を無視」が効く(0.9.188)。"""
        car = [0.40, 0.53, 0.44, 0.70, 0.9, 2]
        det = {"samples": [{"t": 5.0, "boxes": [car]}, {"t": 20.0, "boxes": [car]},
                           {"t": 40.0, "boxes": [[0.1, 0.1, 0.2, 0.2, 0.9, 2]]}],
               "motion": [], "duration": 60.0, "interval": 1.0}
        trim = {"conf": 0.35, "padb": 0, "pada": 0, "gap": 0, "targets": "v"}
        self.assertEqual(len(srv.segments_for(det, {"trim": trim})), 3)
        self.assertEqual(srv.segments_for(det, {"trim": trim | {"still_v": True}}), [(40.0, 41.0)])
        try:
            r = self.c.post("/api/settings", headers=H, json={"still_v": 1})
            self.assertIs(r.get_json()["still_v"], True)
            self.assertIs(srv.params_from_settings(srv.current_settings())["trim"]["still_v"], True)
            self.c.post("/api/presets", headers=H, json={"kind": "analysis", "action": "save", "name": "試験_止",
                                                         "settings": {"conf": 0.5, "still_v": True}})
            ps = self.c.get("/api/presets?kind=analysis").get_json()["presets"]
            self.assertIs(ps["試験_止"]["still_v"], True)
        finally:
            self.c.post("/api/settings", headers=H, json={"still_v": False})
            self.c.post("/api/presets", headers=H, json={"kind": "analysis", "action": "delete", "name": "試験_止"})
        self.assertIs(self.c.get("/api/settings").get_json()["still_v"], False)

    def test_rules_carry_roi(self):
        """設定適用のルール(以前のファイル名のルール)で選んだ解析の設定の、検出する範囲も予約に乗る(0.9.71 で修正)。"""
        tri = [[0.5, 0.5], [1, 0.5], [1, 1]]
        conf = {"presets": {"外": {**srv.DEFAULT_SETTINGS, "roi": [tri], "roi_pt": "foot"}},
                "rules": {"enabled": True, "analysis": {"default": None, "rules": [{"match": "cam", "preset": "外"}]},
                          "export": {"default": None, "rules": []}}}
        out = srv.params_for("cam/a.mp4", {"trim": {"conf": 0.4}}, srv.read_rules(conf), conf)
        self.assertEqual((out["trim"]["roi"], out["trim"]["roi_pt"]), ([tri], "foot"))
        self.assertEqual(out["trim"]["roi_ex"], [])                       # 無視する範囲は持っていない設定では無し
        conf["presets"]["外"]["roi_ex"] = [tri]
        out = srv.params_for("cam/a.mp4", {"trim": {"conf": 0.4}}, srv.read_rules(conf), conf)
        self.assertEqual(out["trim"]["roi_ex"], [tri])

    def test_concat_dest_is_out_root(self):
        """連結の出力は出力フォルダの直下(録画のフォルダ分けを作らない。0.9.66)。通常の書き出しはフォルダ分けのまま。"""
        self.assertEqual(srv.concat_dest("test2/sub/a.mp4"), srv.CFG["out"] / "連結_a.mp4")
        self.assertEqual(srv.out_path("test2/a.mp4"), srv.CFG["out"] / "test2" / "a.mp4")

    def test_concat_info_and_old_det(self):
        """古い版(2)の解析結果は未解析として扱い、今の版(3)は連結の情報(形式・長さ・残す長さ)を返す(0.9.54)。"""
        rel = "cam/a.mp4"
        dp = srv.det_path(rel)
        dp.parent.mkdir(parents=True, exist_ok=True)
        det = {"duration": 6.0, "fps": 20, "width": 320, "height": 240, "interval": 1.0, "version": 2,
               "samples": [{"t": 2.0, "boxes": [[0.1, 0.1, 0.3, 0.3, 0.9, 0]]}], "motion": []}
        try:
            dp.write_text(json.dumps(det), encoding="utf-8")
            self.assertFalse(srv.det_ok(rel))
            self.assertIsNone(srv.load_det(rel))
            tree = json.dumps(self.c.get("/api/tree").get_json())
            self.assertNotIn('"analyzed": true', tree)
            r = self.c.post("/api/concat/info", headers=H, json={"trim": {"conf": 0.35, "padb": 1, "pada": 1, "gap": 0}})
            self.assertEqual(r.get_json()["files"], {})
            fmt = srv.tp.media_format(srv.tp.find_ffmpeg(), srv.CFG["media"] / rel)
            det.update(version=srv.tp.DET_VERSION, format=fmt)
            dp.write_text(json.dumps(det), encoding="utf-8")
            os_t = dp.stat().st_mtime + 5
            import os
            os.utime(dp, (os_t, os_t))      # 書き換えたと分かるように更新日時を変える
            self.assertTrue(srv.det_ok(rel))
            r = self.c.post("/api/concat/info", headers=H, json={"trim": {"conf": 0.35, "padb": 1, "pada": 1, "gap": 0}})
            d = r.get_json()
            self.assertEqual(d["limit"], 3 * 1024 ** 3)
            i = d["files"][rel]
            self.assertEqual((i["format"]["vcodec"], i["format"]["width"], i["format"]["height"]), ("h264", fmt["width"], fmt["height"]))
            self.assertAlmostEqual(i["kept"], 3.0, places=1)    # 2 秒の人(間隔 1 秒ぶん)+ 前後 1 秒ずつ = 1〜4 秒
            self.assertEqual(i["duration"], 6.0)
            self.assertIsNone(i["dt"])      # 「a.mp4」には日時が無い(0.9.102)
            self.assertIn("対応していません", i["dt_error"])
            # 日付ごとに分けるとき、日時を読めない動画があれば受け付けない(0.9.104)
            r = self.c.post("/api/concat/export", headers=H, json={"paths": [rel], "settings": {}, "split": "day"})
            self.assertEqual(r.status_code, 400)
            self.assertIn("日時を読めない", r.get_json()["error"])
            r = self.c.post("/api/concat/export", headers=H, json={"paths": [rel], "settings": {}, "split": "week"})
            self.assertEqual(r.status_code, 400)
        finally:
            dp.unlink(missing_ok=True)

    def test_concat_conditions(self):
        """連結で混ぜてよい条件(0.9.208): 基本は同じ形式。any_format は標準モードだけで比率が同じなら可。same_cam は別のカメラを断る。"""
        base = {"vcodec": "h264", "width": 320, "height": 240, "pix_fmt": "yuv420p", "profile": "High", "acodec": "aac", "ar": 8000, "ac": "mono"}
        fmts = {"玄関-20261201-100000.mp4": base, "玄関-20261201-110000.mp4": {**base, "width": 640, "height": 480},
                "車庫-20261201-100000.mp4": base, "玄関-20261201-120000.mp4": {**base, "width": 640, "height": 360}}
        a, big, other, wide = fmts
        made = []
        try:
            for rel, f in fmts.items():
                v, dp = srv.CFG["media"] / rel, srv.det_path(rel)
                dp.parent.mkdir(parents=True, exist_ok=True)
                v.write_bytes(b"x")
                dp.write_text(json.dumps({"duration": 6.0, "fps": 20, "width": f["width"], "height": f["height"], "interval": 1.0,
                                          "version": srv.tp.DET_VERSION, "samples": [], "motion": [], "format": f}), encoding="utf-8")
                made += [v, dp]
            # 条件に合えば次の確認(日時の分け方が不正)まで進む。ジョブは入れない
            def why(paths, **kw):
                copy = kw.pop("copy", False)
                r = self.c.post("/api/concat/export", headers=H, json={"paths": paths, "settings": {"copy": copy}, "split": "week", **kw})
                self.assertEqual(r.status_code, 400)
                return r.get_json()["error"]
            passed = "分け方が不正"
            self.assertIn("形式が違う", why([a, big]))
            self.assertIn(passed, why([a, big], any_format=True, same_cam=True))
            self.assertIn("形式が違う", why([a, big], any_format=True, copy=True))
            self.assertIn("比率が違う", why([a, wide], any_format=True))
            self.assertIn("先頭(日付より前)が違う", why([a, other], same_cam=True))
            self.assertIn(passed, why([a, other]))
            self.assertIn(passed, why([a, other], copy=True))
        finally:
            for p in made:
                p.unlink(missing_ok=True)

    def test_concat_current(self):
        """書き出し中の連結の選択と設定を返す(画面を読み込み直したときに戻す。0.9.209)。終わったものは返さない。"""
        self.assertIsNone(self.c.get("/api/concat/current").get_json()["job"])
        p = {"paths": ["cam/a.mp4", "cam/b.mp4"], "trim": {"conf": 0.4}, "export_preset": "夜", "limit": 5, "split": "day", "open_done": True,
             "_dst": "x", "_ui": {"settings": {"copy": False, "crf": 20}, "same_cam": True, "any_format": False}}
        job = {"id": 999, "kind": "concat", "state": "running", "_params": p}
        srv.JOBS["concat"] = job
        try:
            j = self.c.get("/api/concat/current").get_json()["job"]
            self.assertEqual((j["paths"], j["settings"], j["preset"], j["split"], j["same_cam"], j["any_format"], j["limit"]),
                             (p["paths"], p["_ui"]["settings"], "夜", "day", True, False, 5))
            job["state"] = "done"
            self.assertIsNone(self.c.get("/api/concat/current").get_json()["job"])
        finally:
            del srv.JOBS["concat"]


if __name__ == "__main__":
    unittest.main()


class TestPages(unittest.TestCase):
    def test_version(self):
        """バージョン(VERSION ファイル)が「数.数.数」の形で、画面に渡される。"""
        import re
        c = srv.app.test_client()
        v = c.get("/api/config").get_json()["version"]
        self.assertRegex(v, r"^\d+\.\d+\.\d+$")
        self.assertEqual(v, (Path(srv.__file__).resolve().parent / "VERSION").read_text(encoding="utf-8").strip())

    def test_manual_page(self):
        """マニュアルの画面が開ける。"""
        c = srv.app.test_client()
        r = c.get("/manual")
        self.assertEqual(r.status_code, 200)
        self.assertIn("使い方マニュアル", r.get_data(as_text=True))
        self.assertIn("著作権とライセンス", r.get_data(as_text=True))
        r.close()

    def test_manual_easy_links(self):
        """かんたん版(0.9.83)の「くわしく」のリンク先は、くわしい版の中にある。見出しの id は重ならない。"""
        import re
        html = (Path(srv.BASE) / "static" / "manual.html").read_text(encoding="utf-8")
        self.assertIn('id="easy"', html)
        full = html[html.index('<div id="full"'):]
        links = re.findall(r'<a href="#([\w-]+)" data-full>', html)
        self.assertGreater(len(links), 3)
        for h in links:
            self.assertIn(f'id="{h}"', full, h)
        ids = re.findall(r'<h[23] id="([\w-]+)"', html)
        self.assertEqual(len(ids), len(set(ids)))

    def test_changelog(self):
        """公開版の変更履歴(0.9.133): CHANGES.md が無ければ CHANGELOG.md を、公開した版ごとのまとめとして読む。"""
        text = """# 変更履歴

前置きの文。

## 次の公開版(未定)

まだ決めていない。

- 新しい機能

## 1.0.12(2027-01-10)

- 早送りの `書き出し`
- 不具合の修正
"""
        es = srv.parse_changelog(text)
        self.assertEqual([(e["ver"], e["date"], e["title"]) for e in es],
                         [("", "", "次の公開版(未定)"), ("1.0.12", "2027-01-10", "1.0.12(2027-01-10)")])
        self.assertEqual(es[0]["summary"], "まだ決めていない。")
        self.assertEqual(es[1]["items"], ["早送りの `書き出し`", "不具合の修正"])
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            self.assertEqual(srv.load_changes(base), ("none", []))
            (base / "CHANGELOG.md").write_text(text, encoding="utf-8")
            kind, es2 = srv.load_changes(base)
            self.assertEqual((kind, len(es2)), ("public", 2))
            (base / "CHANGES.md").write_text("## 変更の記録(新しい順)\n\n- 2026-12-01(Mac)【0.9.45】: 開発用。\n", encoding="utf-8")
            kind, es3 = srv.load_changes(base)
            self.assertEqual((kind, es3[0]["ver"]), ("dev", "0.9.45"))   # 開発用があればそちらを使う

    def test_changes(self):
        """変更履歴(0.9.46): CHANGES.md の記録を新しい順に読み、画面が開ける。"""
        text = """# まとめ
## 変更の記録(新しい順)

- 2026-12-01(Mac)【0.9.45】: ボタンを追加。`muteBtn` で音声を切り替え。説明も
- 2026-11-30(Windows)【0.9.44】: 一文だけ。
- 2026-11-23: バージョンの無い記録

## 別の節
- 2026-01-01【9.9.9】: 読まない
"""
        es = srv.parse_changes(text)
        self.assertEqual([e["ver"] for e in es], ["0.9.45", "0.9.44", ""])
        self.assertEqual(es[0]["summary"], "ボタンを追加。")
        self.assertIn("`muteBtn`", es[0]["detail"])
        self.assertEqual((es[1]["where"], es[1]["summary"], es[1]["detail"]), ("Windows", "一文だけ。", "一文だけ。"))
        self.assertEqual((es[2]["date"], es[2]["where"]), ("2026-11-23", ""))
        c = srv.app.test_client()
        d = c.get("/api/changes").get_json()
        self.assertEqual(d["version"], srv.VERSION)
        if (Path(srv.BASE) / "CHANGES.md").exists():                # 開発用
            self.assertEqual(d["kind"], "dev")
            self.assertEqual(d["entries"][0]["ver"], srv.VERSION)     # いちばん新しい記録 = 今のバージョン
        else:                                                       # 公開版(CHANGELOG.md だけ)
            self.assertEqual(d["kind"], "public")
            self.assertTrue(d["entries"])
        r = c.get("/changes")
        self.assertEqual(r.status_code, 200)
        self.assertIn("変更履歴", r.get_data(as_text=True))
        r.close()

    def test_terms_page(self):
        """利用規約の画面が開け、保証しない・責任を負わない・修正の義務がないことが書いてある。"""
        c = srv.app.test_client()
        r = c.get("/terms")
        self.assertEqual(r.status_code, 200)
        html = r.get_data(as_text=True)
        r.close()
        for w in ("利用規約", 'id="terms" data-version=', "保証しません", "責任を負いません", "直す義務", "karry(tkcob)"):
            self.assertIn(w, html)
        index = (Path(srv.__file__).resolve().parent / "static" / "index.html").read_text(encoding="utf-8")
        self.assertIn('href="/terms"', index)          # 同意したあともいつでも見られる

    def test_license(self):
        """ライセンスの全文(LICENSE)があり、主なソースの先頭にライセンスの表記がある。"""
        root = Path(srv.__file__).resolve().parent
        self.assertIn("GNU AFFERO GENERAL PUBLIC LICENSE", (root / "LICENSE").read_text(encoding="utf-8"))
        files = [root / "app.py", root / "trim_people.py", root / "activity_log.py", *sorted((root / "static").glob("*.js")),
                 *sorted((root / "static").glob("*.html"))]
        missing = [f.name for f in files if "SPDX-License-Identifier: AGPL-3.0-or-later" not in f.read_text(encoding="utf-8")[:400]]
        self.assertEqual(missing, [])

    def test_help_ids_exist(self):
        """「?」の説明が付く設定項目(help.js の HELP)が、本番画面にすべてある。"""
        import re
        root = Path(srv.__file__).resolve().parent / "static"
        help_js = (root / "help.js").read_text(encoding="utf-8")
        html = (root / "index.html").read_text(encoding="utf-8")
        ids = re.findall(r"^\s{4}(\w+): \['", help_js, re.M)
        self.assertGreater(len(ids), 20)
        missing = [i for i in ids if f'id="{i}"' not in html]
        self.assertEqual(missing, [], "本番画面に無い項目の説明がある")

    def test_tour_targets_exist(self):
        """チュートリアルが照らす場所(id・class)が本番画面にある。"""
        import re
        root = Path(srv.__file__).resolve().parent / "static"
        tour = (root / "tour.js").read_text(encoding="utf-8")
        html = (root / "index.html").read_text(encoding="utf-8")
        for sel in re.findall(r"sel: '([^']+)'", tour):
            last = sel.split()[-1]
            if last.startswith("#"):
                self.assertIn(f'id="{last[1:]}"', html, sel)
            else:
                name = last.split(".")[-1]
                self.assertRegex(html, rf'class="[^"]*\b{re.escape(name)}\b', sel)


class TestFfmpegChoice(unittest.TestCase):
    """0.9.107: ffmpeg は pip で入れた imageio-ffmpeg の同梱版(9.0 系)を先に使い、版と部品を確かめる。"""

    def test_prefers_imageio_and_tp_ffmpeg(self):
        import imageio_ffmpeg
        old = os.environ.pop("TP_FFMPEG", None)
        try:
            self.assertEqual(srv.tp.find_ffmpeg(), imageio_ffmpeg.get_ffmpeg_exe())   # PATH に別の ffmpeg があっても
            os.environ["TP_FFMPEG"] = sys.executable                               # 試験用の指定が一番先
            self.assertEqual(srv.tp.find_ffmpeg(), sys.executable)
            os.environ["TP_FFMPEG"] = str(Path(tempfile.gettempdir()) / "無いファイル.exe")   # 無ければ使わない
            self.assertEqual(srv.tp.find_ffmpeg(), imageio_ffmpeg.get_ffmpeg_exe())
        finally:
            os.environ.pop("TP_FFMPEG", None)
            if old is not None:
                os.environ["TP_FFMPEG"] = old

    def test_version_ok(self):
        ok = srv.tp.ffmpeg_version_ok
        self.assertTrue(ok("9.0.2-essentials_build-www.gyan.dev"))
        self.assertTrue(ok("9.0"))
        self.assertTrue(ok("n9.0.1"))
        self.assertFalse(ok("7.1-essentials_build-www.gyan.dev"))
        self.assertFalse(ok("9.1"))
        self.assertFalse(ok(""))
        self.assertTrue(ok(srv.tp.ffmpeg_version(srv.tp.find_ffmpeg())), "同梱の ffmpeg が確認済みの版")

    def test_pkg_mismatch(self):
        from importlib import metadata
        with tempfile.TemporaryDirectory() as d:
            req = Path(d) / "requirements.txt"
            req.write_text("# コメント\n"
                           f"flask=={metadata.version('flask')}\n"           # 同じ → 出さない
                           "imageio-ffmpeg==0.0.1\n"                          # 違う
                           "tp-no-such-package==1.0\n"                        # 入っていない
                           'flask==0.0.1; sys_platform == "no-such-os"\n',  # この PC に関係ない行
                           encoding="utf-8")
            got = {m["name"]: m for m in srv.pkg_mismatch(req)}
        self.assertEqual(set(got), {"imageio-ffmpeg", "tp-no-such-package"})
        self.assertEqual(got["imageio-ffmpeg"]["want"], "0.0.1")
        self.assertIsNone(got["tp-no-such-package"]["have"])
        self.assertEqual(srv.pkg_mismatch(), [], "この PC の部品は requirements.txt どおり")


class TestPageScripts(unittest.TestCase):
    """画面の中のスクリプト(<script> … </script>)と static/*.js に文法の誤りが無い(0.9.122。書き間違いで本番の画面が
    動かなくなったことがあるため)。node で文法だけ確かめる(動かさない)。node が無い PC では飛ばす。"""

    @unittest.skipUnless(shutil.which("node"), "node がありません")
    def test_no_syntax_errors(self):
        import re
        import subprocess
        base = Path(srv.BASE) / "static"
        with tempfile.TemporaryDirectory() as d:
            files = []
            for page in sorted(base.glob("*.html")):
                for k, m in enumerate(re.finditer(r"<script>([\s\S]*?)</script>", page.read_text(encoding="utf-8"))):
                    f = Path(d) / f"{page.stem}_{k}.js"
                    f.write_text(m.group(1), encoding="utf-8")
                    files.append(f)
            files += sorted(base.glob("*.js"))
            for f in files:
                p = subprocess.run(["node", "--check", str(f)], capture_output=True, text=True, encoding="utf-8", errors="replace")
                self.assertEqual(p.returncode, 0, f"{f.name}: {p.stderr[:400]}")


class TestSetupScript(unittest.TestCase):
    def test_setup_bat(self):
        """setup.bat(0.9.145): 改行は CRLF(LF だと goto の飛び先を見失うことがある)、.venv を作る前に、このフォルダのツールが
        動いていないか確かめる(動いたままだと .venv の python.exe を作り直せず失敗していた)、ある .venv はそのまま使う。"""
        raw = (Path(srv.BASE) / "Windows" / "setup.bat").read_bytes()
        self.assertNotIn(b"\n", raw.replace(b"\r\n", b""), "setup.bat の改行が CRLF でない")
        s = raw.decode("utf-8")
        self.assertIn("goto :running", s)
        self.assertIn(":running", s)
        self.assertLess(s.index("goto :running"), s.index("-m venv .venv"))       # 作り直す前に確かめる
        self.assertLess(s.index("goto :havevenv"), s.index("-m venv .venv"))      # ある .venv は作り直さない

    def test_setup_command(self):
        """setup.command(0.9.146): .venv を作る・部品を更新する前に、このフォルダのツールが動いていないか確かめる。"""
        s = (Path(srv.BASE) / "Mac" / "setup.command").read_text(encoding="utf-8")
        self.assertIn('if [ -n "$RUNNING" ]', s)
        self.assertLess(s.index('if [ -n "$RUNNING" ]'), s.index("-m venv .venv"))
        self.assertLess(s.index('if [ -n "$RUNNING" ]'), s.index("pip install"))

    def test_python_recommended(self):
        """Python 3.14 がおすすめ(0.9.150〜0.9.151): setup.bat・setup.command は 3.14 から選び、3.14 でないときと
        .venv が古いときに知らせる。環境チェックは 3.14 より古ければ切り替え方を添える(動くので ok のまま)。
        Intel の Mac は 3.12 だけなので添えない(0.9.165)。"""
        import platform
        bat = (Path(srv.BASE) / "Windows" / "setup.bat").read_text(encoding="utf-8")
        self.assertIn("(3.14 3.13 3.12)", bat)
        self.assertIn("call :pynote", bat)
        self.assertIn("call :venvnote", bat)
        cmd = (Path(srv.BASE) / "Mac" / "setup.command").read_text(encoding="utf-8")
        self.assertLess(cmd.index("Versions/3.14/bin/python3.14"), cmd.index("Versions/3.12/bin/python3.12"))
        self.assertIn('[ -n "$OLDPY" ] && pynote', cmd)
        r = srv.app.test_client().get("/api/health", headers={"X-TP": "1"}).get_json()
        py = next(i for i in r["items"] if i["name"] == "Python")
        self.assertEqual(py["status"], "ok")
        intel_mac = sys.platform == "darwin" and platform.machine() == "x86_64"
        self.assertEqual("おすすめは 3.14" in py["detail"], sys.version_info[:2] < (3, 14) and not intel_mac)

    def test_first_run_settings_are_defaults(self):
        """初めて使うとき(0.9.226): 画面の部品の初期値と DEFAULT_SETTINGS が同じで、設定がまだ無くてもサーバーの既定値を
        読み込んでから保存する(0.9.225 までは選択肢の一番上が保存され、音声なし・高速モデルで始まっていた)。"""
        import re
        page = (Path(srv.BASE) / "static" / "index.html").read_text(encoding="utf-8")
        checked = 0
        for key, want in srv.DEFAULT_SETTINGS.items():
            sel = re.search(rf'<select id="{key}"[^>]*>(.*?)</select>', page, re.S)
            rng = re.search(rf'<input type="range" id="{key}"[^>]*>', page)
            if sel:
                opts = re.findall(r'<option value="([^"]*)"([^>]*)>', sel.group(1))
                got = next((v for v, a in opts if re.search(r"\bselected\b", a)), opts[0][0])
                self.assertEqual(got, str(want), f"画面の {key} の初期値が既定と違う")
            elif rng:
                got = re.search(r'\bvalue="([^"]*)"', rng.group(0)).group(1)
                self.assertEqual(float(got), float(want), f"画面の {key} の初期値が既定と違う")
            else:
                continue
            checked += 1
        self.assertGreater(checked, 15)
        load = page[page.index("async function loadSettings()"):page.index("addEventListener('focus', loadSettings)")]
        self.assertLess(load.index("applySettings(s);"), load.index("if (first)"))   # 読み込んでから保存

    def test_health_info_is_not_warning(self):
        """環境チェックの「お知らせ」: 未ダウンロードのモデルと、Mac で使えない「読み込みに GPU」は ⚠ に数えない。
        Windows などで読み込みに GPU が使えないとき・GPU で検出できないときは、これまでどおり ⚠。"""
        from unittest import mock
        no_hw = {"ok": False, "label": "", "reason": "テスト"}
        gpu = {"available": True, "name": "テスト", "backend": "mps", "reason": ""}
        enc = {"gpu": {"label": "テスト", "codecs": ["h264"], "quality": True}}
        disk = mock.Mock(free=100e9)

        def check(platform, gpu_info=gpu):
            with mock.patch.object(srv, "MODELS_USABLE", ("no_such_model.pt",)), \
                 mock.patch.object(srv, "HWDEC_SUPPORT", no_hw), mock.patch.object(srv, "GPU_INFO", gpu_info), \
                 mock.patch.object(srv, "PKG_MISMATCH", []), mock.patch.object(srv.sys, "platform", platform), \
                 mock.patch.object(srv.tp, "hw_encoders", return_value=enc), \
                 mock.patch.object(srv.tp, "import_check", return_value=None), \
                 mock.patch.object(srv.tp, "find_ffmpeg", return_value="ffmpeg"), \
                 mock.patch.object(srv.tp, "ffmpeg_version", return_value=srv.tp.FFMPEG_VERIFIED), \
                 mock.patch.object(srv.shutil, "disk_usage", return_value=disk):
                r = srv.app.test_client().get("/api/health", headers={"X-TP": "1"}).get_json()
            return r["status"], {i["name"]: i["status"] for i in r["items"]}

        status, items = check("darwin")
        self.assertEqual(items["no_such_model.pt(no_such_model)"], "info")
        self.assertEqual(items["動画の読み込みに GPU"], "info")
        self.assertEqual(status, "ok")
        self.assertEqual(check("linux")[1]["動画の読み込みに GPU"], "warn")
        self.assertEqual(check("linux")[0], "warn")
        self.assertEqual(check("darwin", {**gpu, "available": False})[0], "warn")
        page = (Path(srv.BASE) / "static" / "index.html").read_text(encoding="utf-8")
        self.assertIn("info: 'ⓘ'", page)    # 画面にも印がある

    def test_launchers_in_os_folders(self):
        """起動用のファイル(0.9.175): Windows 用は Windows フォルダ、Mac 用は Mac フォルダに置き、どれも 1 つ上の
        ツールのフォルダに移ってから動く。いちばん上のフォルダには残さない。.bat は CRLF、.command は実行できる印つき。"""
        import os, stat
        base = Path(srv.BASE)
        for name in ("setup", "start", "stop", "test"):
            self.assertFalse((base / f"{name}.bat").exists(), f"{name}.bat がいちばん上に残っている")
            self.assertFalse((base / f"{name}.command").exists(), f"{name}.command がいちばん上に残っている")
            raw = (base / "Windows" / f"{name}.bat").read_bytes()
            self.assertNotIn(b"\n", raw.replace(b"\r\n", b""), f"{name}.bat の改行が CRLF でない")
            self.assertIn(b'cd /d "%~dp0.."\r\n', raw)
            c = base / "Mac" / f"{name}.command"
            self.assertIn('cd "$(dirname "$0")/.." || exit 1\n', c.read_text(encoding="utf-8"))
            if os.name != "nt":
                self.assertTrue(c.stat().st_mode & stat.S_IXUSR, f"{name}.command に実行できる印が無い")
        self.assertIn("chmod +x Mac/*.command", (base / "Mac" / "setup.command").read_text(encoding="utf-8"))

    def test_launch_files_do_not_point_to_dev_docs(self):
        """準備・起動のファイルは、公開版に無い開発用の文書(SPEC.md)を案内しない(0.9.224)。"""
        files = [f for d in ("Windows", "Mac") for f in (Path(srv.BASE) / d).iterdir() if f.suffix in (".bat", ".command")]
        self.assertTrue(files)
        for f in files:
            self.assertNotIn("SPEC.md", f.read_text(encoding="utf-8"), f.name)

    def test_start_opens_given_port(self):
        """start.bat / start.command は、--port で指定した番号の画面を開く(0.9.224)。無ければ 8765。"""
        win = sys.platform == "win32"
        name = "Windows/start.bat" if win else "Mac/start.command"
        with open(Path(srv.BASE) / name, encoding="utf-8", newline="") as f:
            s = f.read()
        body = s[s.index(":port\r\n"):] if win else s[s.index("PORT=8765;"):s.index("(sleep 5; open")]
        if win:   # 動いている start.bat の続きの位置(何文字目か)がずれないように、app.py の行の位置は変えない(0.9.223 までと同じ)
            self.assertEqual(s.index(".venv\\Scripts\\python app.py %*"), 833)
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / ("t.bat" if win else "t.sh")
            with open(f, "w", encoding="utf-8", newline="") as h:
                h.write("@echo off\r\ncall :port %*\r\necho %PORT% %*\r\nexit /b 0\r\n" + body if win else body + 'echo "$PORT $*"\n')
            for args, port in (([], "8765"), (["--port", "8899"], "8899"), (["--port=8899"], "8899"),
                               (["--dir", "C:/a b", "--port", "9000", "--accel", "cpu"], "9000")):
                r = subprocess.run(["cmd", "/c", str(f), *args] if win else ["/bin/bash", str(f), *args],
                                   capture_output=True, text=True, encoding="utf-8", errors="replace")
                self.assertEqual(r.stdout.split()[0], port, (args, r.stdout, r.stderr))
                if args:
                    self.assertIn(args[-1], r.stdout)      # サーバーに渡す引数はそのまま

    def test_port_check_allows_time_wait(self):
        """起動時のポートの確かめ(0.9.225): Mac では前のサーバーの接続が TIME_WAIT で約 30 秒残り、REUSEADDR が無いと
        画面からの再起動が失敗していた。Windows 以外は REUSEADDR を付け、それでも動いているサーバー(LISTEN)は断られること。"""
        import socket
        src = (Path(srv.BASE) / "app.py").read_text(encoding="utf-8")
        main = src[src.index("def main():"):]
        self.assertIn("SO_EXCLUSIVEADDRUSE", main)
        self.assertIn("socket.SO_REUSEADDR", main[:main.index("s.bind(")])
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            return   # Windows は SO_EXCLUSIVEADDRUSE のまま(TIME_WAIT の振る舞いが違う)

        def try_bind(port):
            t = socket.socket()
            t.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                t.bind(("127.0.0.1", port))
                return True
            except OSError:
                return False
            finally:
                t.close()
        s = socket.socket()
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", 0))
        s.listen()
        port = s.getsockname()[1]
        c = socket.create_connection(("127.0.0.1", port))
        a, _ = s.accept()
        self.assertFalse(try_bind(port))      # 動いているサーバーがあれば断られる(二重起動の防止)
        a.close(); s.close(); time.sleep(0.2); c.close()   # サーバー側が先に閉じる → サーバー側に TIME_WAIT
        self.assertTrue(try_bind(port))       # TIME_WAIT だけなら使える

    def test_stop_port_without_admin(self):
        """stop.py --port(0.9.225): Mac では PC 全体の接続の一覧(psutil.net_connections)が管理者でないと断られる。
        そのときは自分の python のプロセスを 1 つずつ調べて、そのポートで待ち受けているサーバーを見つけること。"""
        import importlib.util
        from unittest import mock
        import psutil
        spec = importlib.util.spec_from_file_location("tp_stop", Path(srv.BASE) / "stop.py")
        stop = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(stop)
        p = subprocess.Popen([sys.executable, "-c",
                              "import socket,sys,time\ns=socket.socket();s.bind(('127.0.0.1',0));s.listen()\n"
                              "print(s.getsockname()[1],flush=True)\ntime.sleep(60)"],
                             stdout=subprocess.PIPE, text=True)
        try:
            port = int(p.stdout.readline())
            with mock.patch.object(psutil, "net_connections", side_effect=psutil.AccessDenied()):
                pids = {q.pid for q in stop.server_procs(port)}
            self.assertIn(p.pid, pids)
        finally:
            p.kill(); p.wait()

    def test_start_checks_venv_python(self):
        """start・stop(0.9.153): .venv を作った Python が消えていたら、起動の前(ブラウザを開く前)に気づいて直し方を出す。"""
        for name in ("start.bat", "stop.bat"):
            raw = (Path(srv.BASE) / "Windows" / name).read_bytes()
            self.assertNotIn(b"\n", raw.replace(b"\r\n", b""), f"{name} の改行が CRLF でない")
            s = raw.decode("ascii")
            check = s.index(r'.venv\Scripts\python -c "1" >nul 2>nul || goto :nopython')
            self.assertIn(":nopython", s)
            self.assertLess(check, s.index(r".venv\Scripts\python app.py" if name == "start.bat" else r".venv\Scripts\python stop.py"))
            self.assertLess(s.index("exit /b 0"), s.index("\r\n:nopython"))     # 普通に終わったとき案内に落ちない
        s = (Path(srv.BASE) / "Windows" / "start.bat").read_text(encoding="ascii")
        self.assertLess(s.index("goto :nopython"), s.index("start http://127.0.0.1"))
        c = (Path(srv.BASE) / "Mac" / "start.command").read_text(encoding="utf-8")
        self.assertLess(c.index('.venv/bin/python -c "1"'), c.index('open "http://127.0.0.1'))

