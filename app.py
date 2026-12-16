#!/usr/bin/env python3
# 監視カメラデータ削減  Copyright (C) 2026 karry(tkcob)
# SPDX-License-Identifier: AGPL-3.0-or-later  (全文は LICENSE。このプログラムは無保証です)
"""
trim_people をブラウザから操作する Web UI。

  python app.py                     # ./videos フォルダの動画を対象に起動
  python app.py --dir ~/Movies/cam  # 任意のフォルダを対象に起動(サブフォルダも表示)

起動後 http://127.0.0.1:8765 を開いてください。

動画は --dir からの相対パス(例 "2026-11/cam1/a.mp4")で識別します。
  解析結果: <dir>/.trim_people/<相対パス>.json
  出力    : <out>/<相対フォルダ>/<名前>.mp4   (既定 <dir>/trimmed。0.9.66 までは <名前>_people.mp4)
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import shutil
import tempfile
import subprocess
import sys
import threading
import time
import traceback
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

# ---- サーバーの記録(0.9.86、ユーザー指定「再起動できないことがある」を調べるため) ----
# 起動・再起動の求め・断った理由・起動の失敗(エラーの全文)を server.log に追記する。
# 部品(cv2・flask など)の読み込みに失敗しても記録できるよう、それらより先に用意する。
# 1 MB を超えたら server.log.1 に移して新しく始める(古い記録は 1 つだけ残す)
LOG_FILE = Path(__file__).resolve().parent / "server.log"
import activity_log as alog   # 動作の記録(画面の「ログ」。0.9.140)。標準ライブラリだけなので部品より先に読める


def _alog_conf_from_file():
    """config.json のログの設定(log_on・log_level・log_days)を、起動の記録より先に反映する。"""
    try:
        c = json.loads((Path(__file__).resolve().parent / "config.json").read_text(encoding="utf-8"))
        alog.configure(c.get("log_on", True), c.get("log_level"), c.get("log_days"))
    except Exception:  # noqa: BLE001  無い・壊れている: 既定(オン・標準・7 日)
        pass


_alog_conf_from_file()
LOG_MAX = 1_000_000
_T0 = time.time()                    # プロセスが始まった時刻(起動にかかった時間を記録するため)


def log_event(msg: str):
    """server.log に 1 件追記する(時刻・プロセスの番号付き)。記録できなくても処理は止めない。"""
    try:
        if LOG_FILE.exists() and LOG_FILE.stat().st_size > LOG_MAX:
            os.replace(LOG_FILE, LOG_FILE.with_name(LOG_FILE.name + ".1"))
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} [{os.getpid()}] {msg.rstrip()}\n")
    except OSError:
        pass
    alog.write(msg, "basic", "サーバー")


def _log_uncaught(kind, value, tb):
    """捕まえていないエラー(起動中の失敗など)を記録してから、いつも通り画面(黒い窓)にも出す。"""
    if not issubclass(kind, KeyboardInterrupt):
        log_event("エラーで止まりました:\n" + "".join(traceback.format_exception(kind, value, tb)))
    sys.__excepthook__(kind, value, tb)


def _log_thread_error(a):
    if a.exc_type is not SystemExit:
        log_event(f"スレッド {a.thread.name if a.thread else '?'} でエラー:\n"
                  + "".join(traceback.format_exception(a.exc_type, a.exc_value, a.exc_traceback)))
    threading.__excepthook__(a)


if __name__ == "__main__":
    sys.excepthook = _log_uncaught
    threading.excepthook = _log_thread_error
    log_event(f"起動を始めます(Python {sys.version.split()[0]}、"
              f"{'start.bat / start.command から' if os.environ.get('TP_LAUNCHER') == '1' else '直接'}起動)")
    import atexit
    atexit.register(lambda: log_event("終了しました"))   # 再起動(os._exit)のときは呼ばれない。そちらは別に記録する

import cv2
from flask import Flask, abort, jsonify, request, send_file

import trim_people as tp

BASE = Path(__file__).resolve().parent
# バージョン(VERSION ファイルが唯一の置き場所)。変更のたびに一番下の数を上げる(他はユーザーが指定。CLAUDE.md)
try:
    VERSION = (BASE / "VERSION").read_text(encoding="utf-8").strip()
except OSError:
    VERSION = "?"
app = Flask(__name__, static_folder=str(BASE / "static"), static_url_path="/static")

CFG = {"media": BASE / "videos", "work": BASE / "videos/.trim_people",
       "out": BASE / "videos/trimmed", "out_custom": False, "device": "auto", "device_manual": False,
       "accel": "cpu",             # 人物検出に使う装置: cpu / gpu。config.json の "accel"(無ければ GPU があれば gpu)
       "hwdec": "off",             # 動画の解読にも GPU を使う: off / half(同時処理数の半分)/ all(すべて)。config.json の "hwdec"
       "chunk_min": 10,            # 長い動画を何分ごとに分けて解析するか(0 = 分けない)。config.json の "chunk_min"
       "keyframe": False,          # キーフレームだけ読んで解析する(キー間隔が長い所は全フレームで補う)。config.json の "keyframe"
       "workers": 1, "compare_workers": 1,
       "export_first": True}       # 書き出しを解析より先に処理する
CONFIG_FILE = BASE / "config.json"   # 前回のフォルダ設定と最近使ったフォルダ
JOBS: dict[str, dict] = {}            # 相対パス -> 最新のジョブ
PENDING: list = []                  # 開始待ちのジョブ [(job, params)]。開始順は pending_key() で決める
MODELS: dict[str, object] = {}
SEQ = itertools.count(1)
LOCK = threading.Lock()
ACTIVE = ("queued", "loading", "running")

# ---- 並行処理 ----
# 複数の動画を同時に処理する。同時に動かす本数(1〜MAX_WORKERS)は画面から変更でき、
# config.json の "workers" に保存する。動画の読み込み(CPU)は並行して進み、
# 人物検出(GPU)は GPU_LOCK で順番に使う(YOLO のモデルはスレッド間で同時に使えないため)。
MAX_WORKERS = 4
SLOTS = threading.Condition()       # 開始待ち・実行中の管理
RUNNING_JOBS: list = []             # 実行中のジョブ
MODEL_LOCK = threading.Lock()       # モデルの読み込みを 1 回にする
GPU_LOCK = threading.Lock()         # 人物検出は 1 本ずつ
CONFIG_LOCK = threading.Lock()      # config.json の書き込み


class LockedModel:
    """predict() を GPU_LOCK の中で呼ぶ YOLO モデルの包み。"""
    def __init__(self, model):
        self.model = model

    def predict(self, *args, **kwargs):
        with GPU_LOCK:
            return self.model.predict(*args, **kwargs)


class ModelPool:
    """同じモデルを必要な数だけ用意し、空いているものを使う(DirectML 用)。
    検出の前後処理(画像の縮小・結果の整理。CPU)を並行させ、GPU での計算だけを
    1 つずつにする(trim_people._enable_directml の run のロック)。7840HS で同時 3 本が約 6% 速くなった。"""
    def __init__(self, first, factory):
        self.factory = factory
        self.free = [first]
        self.count = 1
        self.cv = threading.Condition()

    def predict(self, *args, **kwargs):
        with self.cv:
            while not self.free and self.count >= MAX_WORKERS:
                self.cv.wait()
            m = self.free.pop() if self.free else None
            if m is None:
                self.count += 1
        if m is None:
            try:
                m = self.factory()
            except Exception:
                with self.cv:
                    self.count -= 1
                    self.cv.notify()
                raise
        try:
            return m.predict(*args, **kwargs)
        finally:
            with self.cv:
                self.free.append(m)
                self.cv.notify()


# ---- 分割解析 ----
# 長い動画は CFG["chunk_min"] 分ごとに区切り、空いている枠(同時に処理する本数の範囲内)が
# 残りの区切りを手伝う。開始待ちのジョブがあればそちらを先に始める(順番は今までどおり)。
CHUNK_TASKS: list = []               # 手伝い待ちの区切り [{"job", "run"}]
HELPERS = {"n": 0}                   # 区切りを手伝っている枠の数

HWDEC = {"active": 0}                # 今 GPU で解読している解析の数
HWDEC_SUPPORT: dict = {"ok": False, "label": "", "reason": ""}   # この PC で GPU での解読が使えるか(起動時に調べる)
HWDEC_LOCK = threading.Lock()


def hwdec_mode(v) -> str:
    """読み込みに GPU を使う設定を off / half / all にそろえる(以前の true / false も受け付ける。true は half)。"""
    if v is True:
        return "half"
    if v in (None, False, 0, "", "0", "false", "off"):
        return "off"
    return v if v in ("half", "all") else ("half" if str(v).lower() in ("true", "1", "on") else "off")


def acquire_hwdec(want: "str | None" = None) -> bool:
    """GPU で解読してよいか(空きがあれば枠を取る)。release_hwdec() で返す。
    want: None = 本番の設定どおり / "off" = 使わない / "half" = 同時処理数の半分まで(1 本のときも 1 つ) / "all" = すべて
    この PC で GPU での解読が使えない(Mac など。tp.hwdec_support())ときは、いつも使わない"""
    if not HWDEC_SUPPORT["ok"]:
        return False
    if want is None:
        slots = hwdec_slots()
    else:
        mode = hwdec_mode(want)
        slots = 0 if mode == "off" else 10 ** 6 if mode == "all" else max(1, CFG["workers"] // 2)
    with HWDEC_LOCK:
        hw = HWDEC["active"] < slots
        HWDEC["active"] += hw
    return hw


def release_hwdec(hw: bool):
    with HWDEC_LOCK:
        HWDEC["active"] -= hw


def hwdec_slots() -> int:
    """GPU で解読する解析の上限。GPU の動画回路は 1 つなので、全部を GPU にすると頭打ちになる。
    同時処理数の半分を GPU、残りを CPU で解読するのが最も速かった(7840HS: 3 本で 1 本、4 本で 2 本)。"""
    # half: 7840HS では GPU の動画回路が 1 つで頭打ちになるため半分が最速だった。
    # all: CPU が非力な PC(i3-8130U など)では、CPU で解読する区切りが CPU を使い切って GPU 側の処理まで
    #      待たせたので、すべて GPU にする(2026-11-24 の修正後も、すべて GPU のほうが速いとユーザーが確認)
    return {"off": 0, "half": CFG["workers"] // 2, "all": 10 ** 6}[hwdec_mode(CFG["hwdec"])]


class Cancelled(Exception):
    pass


# ------------------------------------------------------------ 一時停止 ----
# 処理キュー全体の一時停止。止めている間は:
#   - 新しいジョブ・区切りを始めない(can_start / next_chunk_task)
#   - 実行中のジョブは進み具合の報告(prog)のところで待つ(解析は 8 サンプルごとに報告するので 1 秒以内に止まる)
#   - 書き出しなどの ffmpeg はプロセスごと止める(psutil の suspend。止めないと裏で進み続ける)
# 止めていた時間は、解析時間・速度の実績・残り時間の計算から除く(paused_total)
PAUSE = {"on": False, "since": 0.0, "total": 0.0}


def paused_total() -> float:
    """これまでに一時停止していた時間の合計(秒。止めている最中の分も含む)。差を取って使う。"""
    return PAUSE["total"] + (time.time() - PAUSE["since"] if PAUSE["on"] else 0.0)


def _suspend(procs, on: bool):
    try:
        import psutil
    except ImportError:
        return
    for p in procs:
        try:
            (psutil.Process(p.pid).suspend if on else psutil.Process(p.pid).resume)()
        except Exception:  # noqa: BLE001  終わったプロセスなど
            pass


def set_paused(on: bool):
    with SLOTS:
        if on and not PAUSE["on"]:
            PAUSE.update(on=True, since=time.time())
            _suspend(tp.list_procs(), True)
        elif not on and PAUSE["on"]:
            PAUSE["total"] += time.time() - PAUSE["since"]
            PAUSE["on"] = False
            _suspend(tp.list_procs(), False)
        SLOTS.notify_all()


# 一時停止中に起動した ffmpeg は、すぐ止める
tp.ON_POPEN.append(lambda p: _suspend([p], True) if PAUSE["on"] else None)


def wait_if_paused(job):
    """一時停止中なら再開まで待つ(取り消されたら Cancelled)。"""
    if not PAUSE["on"]:
        return
    job["paused"] = True
    try:
        while PAUSE["on"]:
            if job["_cancel"]:
                raise Cancelled()
            time.sleep(0.25)
    finally:
        job["paused"] = False


# ------------------------------------------------------------ paths ----

# ---- 処理するフォルダ(0.9.82)----
# ふつうは画面で選んだ動画・作業・出力フォルダ(CFG)。自動処理は専用のフォルダ(監視するフォルダ・出力フォルダ)で
# 処理できるように、ジョブが自分のフォルダ(job["_roots"] = {"media", "work", "out"})を持ち、処理している間は
# そのスレッドだけ root() がそのフォルダを返す(use_roots)。画面の操作(リクエスト)はいつも CFG
_ROOTS = threading.local()


def root(k: str) -> Path:
    """今のスレッドで使うフォルダ("media" / "work" / "out")。"""
    r = getattr(_ROOTS, "v", None)
    return r[k] if r else CFG[k]


@contextmanager
def use_roots(roots: "dict | None"):
    prev = getattr(_ROOTS, "v", None)
    _ROOTS.v = roots
    try:
        yield
    finally:
        _ROOTS.v = prev


def roots_now() -> dict:
    """今のフォルダ(画面で選んだもの)の写し。"""
    return {k: CFG[k] for k in ("media", "work", "out")}


def _inside(p: Path, root: Path) -> bool:
    try:
        p.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def video_path(rel: str) -> Path:
    p = root("media") / rel
    if not rel or not _inside(p, root("media")) or not p.is_file():
        abort(404, "動画が見つかりません")
    return p


def folder_path(rel: str) -> Path:
    p = root("media") / rel if rel else root("media")
    if not _inside(p, root("media")) or not p.is_dir():
        abort(404, "フォルダが見つかりません")
    return p


def det_path(rel: str) -> Path:
    return root("work") / f"{rel}.json"


def out_path(rel: str) -> Path:
    """書き出しの名前: 出力フォルダ/録画と同じフォルダ分け/元の名前.mp4(0.9.67 から。それまでは 元の名前_people.mp4。
    動画フォルダと出力フォルダは同じにできないので、元の録画を上書きすることはない)"""
    r = Path(rel)
    return root("out") / r.parent / f"{r.stem}.mp4"


class TreeScan:
    """フォルダツリーを作る間だけ使う、フォルダの中身の控え(0.9.177、ユーザー指定)。
    NAS などネットワーク越しのフォルダでは、ファイル 1 つの問い合わせ(stat・exists・is_dir)ごとに時間がかかる
    (DS718+ で 1 回 約 2 ミリ秒。動画 3,800 本で約 30 秒)。そこでフォルダごとに 1 回だけ一覧(os.scandir)を取り、
    大きさ・更新時刻・フォルダかどうかは一覧に付いてくる値を使う(Windows では追加の問い合わせが要らない)。
    一覧に無いファイル(まだ解析していない・書き出していない)は問い合わせない"""

    def __init__(self, roots: "list | None" = None):
        self._dirs: dict = {}
        # 0.9.184: この中のフォルダは、親フォルダの一覧に無ければ問い合わせない(無いフォルダへの問い合わせも 1 往復かかる。
        # 遠くの NAS(往復 約 55 ミリ秒)で、解析結果・破損チェックの置き場の無いフォルダ約 480 個に約 25 秒かかっていた)
        self._roots = [os.path.normcase(str(r)).rstrip("\\/") for r in (roots or [])]
        # 進み具合は、動画フォルダの中の一覧を取るたびに数える(0.9.185。prefetch で先にまとめて取るので、
        # ツリーを組み立てるときに数えると、取り終わるまで「フォルダ 1 個・動画 0 本」のままだった)。
        # roots の 1 つ目が動画フォルダ、残り(作業・出力フォルダ)の中は数えない
        self._count_lock = threading.Lock()
        self.t0 = time.time()        # 進み具合(0.9.178): 始めた時刻・読んだフォルダの数・見つけた動画の数
        self.n_dirs = 0
        self.n_files = 0

    def listing(self, d: Path) -> dict:
        """フォルダの中身 {名前: os.DirEntry}。フォルダが無い・読めなければ空。"""
        k = str(d)
        if k not in self._dirs:
            par = d.parent
            if par != d and self._inside(par) and d.name not in self.listing(par):
                self._dirs[k] = {}       # 親の一覧に無い = 無いフォルダ(問い合わせない)
                return self._dirs[k]
            try:
                with os.scandir(d) as it:
                    self._dirs[k] = {e.name: e for e in it}
            except OSError:
                self._dirs[k] = {}
            else:
                self._count(d, self._dirs[k])
        return self._dirs[k]

    def _count(self, d: Path, ents: dict):
        """動画フォルダの中の一覧なら、フォルダの数と動画の数を進み具合に足す"""
        if not self._roots:
            return
        k = os.path.normcase(str(d)).rstrip("\\/")
        r0 = self._roots[0]
        if not (k == r0 or k.startswith(r0 + os.sep)):
            return
        if any(k == r or k.startswith(r + os.sep) for r in self._roots[1:]):
            return
        n = sum(1 for name in ents if Path(name).suffix.lower() in tp.VIDEO_EXTS and not name.startswith("."))
        with self._count_lock:
            self.n_dirs += 1
            self.n_files += n

    def prefetch(self, dirs: list):
        """いくつかのフォルダの一覧を同時に取っておく(0.9.184)。遠くの NAS では 1 回の問い合わせのほとんどが往復の
        待ち時間なので、8 つずつ同時に問い合わせると速い。取れなかったものは、使うときに改めて取る"""
        todo = [d for d in dirs if str(d) not in self._dirs]
        if len(todo) < 2:
            return
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(self.listing, todo))

    def _inside(self, d: Path) -> bool:
        """d が控えを使う場所(roots のどれか、またはその中)か"""
        k = os.path.normcase(str(d)).rstrip("\\/")
        return any(k == r or k.startswith(r + os.sep) for r in self._roots)

    def stat(self, p: Path):
        """ファイルの stat。無ければ None。"""
        e = self.listing(p.parent).get(p.name)
        if e is None:
            return None
        try:
            return e.stat()
        except OSError:
            return None


def out_versions(rel: str, scan: "TreeScan | None" = None) -> "list[Path]":
    """この動画の書き出したファイル(名前を変えて保存した _2, _3 … を含む)。0.9.66 までの名前(元の名前_people.mp4、
    _people_2 …)も、書き出し済みの印のために数える。「元の名前_2.mp4」は、同じフォルダに「_2」付きの名前の録画が
    あれば、その録画の書き出しなので数えない。scan を渡すと、フォルダの一覧の控えを使う(0.9.177)"""
    base = out_path(rel)
    if scan is not None:
        names = list(scan.listing(base.parent))
    elif not base.parent.is_dir():
        return []
    else:
        names = [p.name for p in base.parent.iterdir()]
    stem = re.escape(base.stem)
    pat = re.compile(stem + r"(?:_people)?(?:_(\d+))?\.mp4$")
    src_dir = root("media") / Path(rel).parent
    exists = (lambda q: scan.stat(q) is not None) if scan is not None else (lambda q: q.exists())
    out = []
    for name in names:
        m = pat.fullmatch(name)
        if not m:
            continue
        p = base.parent / name
        if m.group(1) and "_people" not in name[len(base.stem):] \
                and any(exists(src_dir / (p.stem + e)) for e in tp.VIDEO_EXTS):
            continue
        out.append(p)
    return out


def latest_output(rel: str, scan: "TreeScan | None" = None, versions: "list[Path] | None" = None) -> "Path | None":
    """いちばん新しく書き出したファイル(無ければ None)。versions = out_versions の結果(あれば調べ直さない)。"""
    vs = out_versions(rel, scan) if versions is None else versions
    if not vs:
        return None
    if scan is None:
        return max(vs, key=lambda p: p.stat().st_mtime)
    return max(vs, key=lambda p: (scan.stat(p) or os.stat_result((0,) * 10)).st_mtime)


def export_dest(rel: str, exists: str) -> Path:
    """書き出し先。同名のファイルがあるとき: overwrite = 上書き(元の名前)/ rename = 空いている名前
    (名前_2.mp4、_3 …。「_2」付きの名前の録画が同じフォルダにあっても、その書き出しと重ならない番号にする)。"""
    base = out_path(rel)
    if exists != "rename" or not base.exists():
        return base
    src_dir = root("media") / Path(rel).parent
    n = 2
    while (base.parent / f"{base.stem}_{n}.mp4").exists() \
            or any((src_dir / f"{base.stem}_{n}{e}").exists() for e in tp.VIDEO_EXTS):
        n += 1
    return base.parent / f"{base.stem}_{n}.mp4"


_DET_OK: dict = {}


def det_ok(rel: str, scan: "TreeScan | None" = None) -> bool:
    """今の版(tp.DET_VERSION)の解析結果があるか。古い版(0.9.53 以前の 2 など)は未解析として扱う(0.9.54)。
    一覧の更新のたびに呼ばれるので、ファイルの先頭だけを読み、更新日時ごとに覚えておく。
    scan を渡すと、フォルダの一覧の控えで有無と更新日時を見る(0.9.177)"""
    p = det_path(rel)
    if scan is not None:
        st = scan.stat(p)
        if st is None:
            return False
    else:
        try:
            st = p.stat()
        except OSError:
            return False
    k = (rel, st.st_mtime, st.st_size)
    if k not in _DET_OK:
        with open(p, "rb") as f:
            head = f.read(4096).decode("utf-8", "replace")
        m = re.search(r'"version": *(\d+)', head)
        if not m:   # 先頭に無ければ全体を読む
            m = re.search(r'"version": *(\d+)', p.read_text(encoding="utf-8"))
        _DET_OK[k] = bool(m) and int(m.group(1)) >= tp.DET_VERSION
    return _DET_OK[k]


def load_det(rel: str):
    """解析結果。無い・古い版なら None(未解析として扱う)。"""
    if not det_ok(rel):
        return None
    return json.loads(det_path(rel).read_text(encoding="utf-8"))


SKIP_DIR_PREFIX = (".", "@")
"""名前がこれで始まるフォルダは中を読まない(動画を探さない)。「.」は隠しフォルダ・このツールの .trim_people、
「@」は NAS が自動で作る管理用のフォルダ(Synology の @SSRECMETA = Surveillance Station のプレビュー・サムネイル・
記録、@eaDir = サムネイルなど)。@SSRECMETA は録画 1 か月半で約 32 万ファイルあり、読むと NAS 越しで
フォルダの切り替えに 5 分かかっていた(0.9.177、ユーザー指定。SPEC 4)"""


def _skip_set() -> set:
    """中を読まないフォルダ(出力・作業フォルダ・自動処理の出力)の、比べるための形の集まり。
    0.9.191: 場所を確かめた形(resolve)と、設定に書いたままの形の両方を入れる。skip_dir はふつうのフォルダを
    名前のまま比べる(0.9.177)ので、動画フォルダの途中にショートカットがあると(Mac の /tmp → /private/tmp など)
    確かめた形だけでは一致せず、出力フォルダの中まで読んでいた"""
    out = set()
    for d in (root("out"), root("work"), AUTO.get("out_dir")):
        if d:
            out.add(os.path.normcase(str(Path(d))))
            out.add(os.path.normcase(str(Path(d).resolve())))
    return out


def skip_dir(p: Path, skips: "set | None" = None, entry: "os.DirEntry | None" = None) -> bool:
    """このフォルダの中を読まないか。名前が「.」「@」で始まる(SKIP_DIR_PREFIX)か、出力・作業フォルダ。
    0.9.177: NAS で 1 フォルダごとに場所を確かめる(resolve)と遅いので、ショートカット(シンボリックリンク・
    ジャンクション)のときだけ確かめ、ふつうのフォルダは名前のまま比べる"""
    if p.name.startswith(SKIP_DIR_PREFIX):
        return True
    skips = _skip_set() if skips is None else skips
    link = entry.is_symlink() or entry.is_junction() if entry is not None else (p.is_symlink() or p.is_junction())
    return os.path.normcase(str(p.resolve() if link else p)) in skips


def iter_videos(folder: Path, _skips: "set | None" = None):
    """フォルダ以下の動画を再帰的に列挙(出力・作業フォルダ、「.」「@」で始まるフォルダは除外)。"""
    skips = _skip_set() if _skips is None else _skips
    with os.scandir(folder) as it:
        ents = sorted(it, key=lambda e: e.name.lower())
    for e in ents:
        p = Path(e.path)
        if e.is_dir():
            if not skip_dir(p, skips, e):
                yield from iter_videos(p, skips)
        elif p.suffix.lower() in tp.VIDEO_EXTS and not e.name.startswith("."):
            yield p


def rel_of(p: Path) -> str:
    return p.relative_to(root("media")).as_posix()


def file_info(p: Path, scan: "TreeScan | None" = None, st: "os.stat_result | None" = None) -> dict:
    """ツリー・画面に出す動画の情報。scan・st(この動画の stat)を渡すと、フォルダの一覧の控えを使い、
    NAS への問い合わせを減らす(0.9.177)"""
    rel = rel_of(p)
    j = JOBS.get(rel)
    if j and j.get("_media") != root("media"):
        j = None
    st = st or p.stat()
    outs = out_versions(rel, scan)
    o = latest_output(rel, scan, outs)
    return {"name": p.name, "path": rel, "size": st.st_size,
            "analyzed": det_ok(rel, scan),
            "output": o.relative_to(root("out")).as_posix() if o else None,
            "outputs": len(outs),
            "job": public_job(j) if j else None,
            "damage": damage_summary(rel, p, scan, st),
            "dmg_job": public_job(JOBS["damage:" + rel]) if JOBS.get("damage:" + rel) else None}


TREE_SCANS: list = []   # 作っている最中のツリーの TreeScan(0.9.178。フォルダを切り替えたときの進み具合 /api/tree/progress)


def build_tree(folder: Path, scan: "TreeScan | None" = None, skips: "set | None" = None) -> dict:
    """動画フォルダのツリー。「.」「@」で始まるフォルダ・出力・作業フォルダは読まない(skip_dir)。
    0.9.177: フォルダごとに 1 回だけ一覧を取り(TreeScan)、ファイルごとの問い合わせをしない"""
    if scan is None:   # いちばん上の呼び出し: 進み具合を見られるように登録しておく(0.9.178)
        scan = TreeScan([root("media"), root("work"), root("out")])
        TREE_SCANS.append(scan)
        try:
            return build_tree(folder, scan, skips)
        finally:
            TREE_SCANS.remove(scan)
    skips = _skip_set() if skips is None else skips
    node = {"name": folder.name if folder != root("media") else root("media").name,
            "path": "" if folder == root("media") else rel_of(folder),
            "dirs": [], "files": []}
    entries = sorted(scan.listing(folder).values(), key=lambda x: x.name.lower())
    subs = [Path(e.path) for e in entries if e.is_dir() and not skip_dir(Path(e.path), skips, e)]
    if subs:   # 0.9.184: 中のフォルダと、その解析結果・破損チェック・書き出しの置き場の一覧を同時に取っておく
        scan.prefetch([d for p in subs for d in (p, det_path(rel_of(p) + "/x").parent,
                                                  damage_path(rel_of(p) + "/x").parent, out_path(rel_of(p) + "/x").parent)])
    subset = set(map(str, subs))
    for e in entries:
        p = Path(e.path)
        if e.is_dir():
            if str(p) in subset:
                child = build_tree(p, scan, skips)
                if child["count"]:
                    node["dirs"].append(child)
        elif p.suffix.lower() in tp.VIDEO_EXTS and not e.name.startswith("."):
            try:
                st = e.stat()
            except OSError:
                continue          # 一覧を取った後に消えた
            node["files"].append(file_info(p, scan, st))
    allf = node["files"]
    node["count"] = len(node["files"]) + sum(d["count"] for d in node["dirs"])
    node["analyzed"] = sum(f["analyzed"] for f in allf) + sum(d["analyzed"] for d in node["dirs"])
    node["exported"] = sum(bool(f["output"]) for f in allf) + sum(d["exported"] for d in node["dirs"])
    node["dmg_checked"] = sum(f["damage"] is not None for f in allf) + sum(d["dmg_checked"] for d in node["dirs"])
    node["dmg_bad"] = sum(bool(f["damage"] and f["damage"]["spots"]) for f in allf) + sum(d["dmg_bad"] for d in node["dirs"])
    node["busy"] = sum(bool(f["job"] and f["job"]["state"] in ACTIVE) for f in allf) \
        + sum(d["busy"] for d in node["dirs"])
    return node


# ------------------------------------------------------------ jobs ----

def public_job(j: dict) -> dict:
    return {k: v for k, v in j.items() if not k.startswith("_")}


# 使えるモデルは YOLO26 だけ(0.9.89、ユーザー判断: 目視で比べて YOLO26 の方が誤検出が少なかった)。
# 以前の YOLO11 は選べない。YOLO11 で解析した結果の表示名だけ残す
MODELS_USABLE = ("yolo26n.pt", "yolo26s.pt", "yolo26m.pt")
MODEL_NAME = {"yolo26n.pt": "高速", "yolo26s.pt": "標準", "yolo26m.pt": "高精度",
              "yolo11n.pt": "高速(YOLO11)", "yolo11s.pt": "標準(YOLO11)", "yolo11m.pt": "高精度(YOLO11)"}


def clean_model(v) -> str:
    """使うモデルの名前をそろえる。以前の YOLO11(設定・名前付きの設定・比較のパターンに残っているもの)は
    同じ大きさの YOLO26 に読み替える(yolo11s → yolo26s)。知らない名前は既定(標準)。"""
    v = str(v or "")
    if v.startswith("yolo11"):
        v = "yolo26" + v[len("yolo11"):]
    return v if v in MODELS_USABLE else "yolo26s.pt"


def setting_label(kind: str, params: dict) -> dict:
    """キューに出す「どの設定で処理するか」。{"name": 表示名, "detail": 中身の説明}"""
    a = params.get("analyze") or {}
    an = a.get("preset")
    adesc = f"{MODEL_NAME.get(a.get('model'), str(a.get('model', '')).replace('.pt', ''))}・{a.get('interval', '')}秒・{a.get('imgsz', '')}"
    m = a.get("method")
    if isinstance(m, dict):    # 比較画面のパターンの方法
        adesc += (f" / {'GPU' if m.get('accel') == 'gpu' else 'CPU'}" + ("・キーフレーム" if m.get("keyframe") else "")
                  + ({"half": "・GPU 解読(半分)", "all": "・GPU 解読(すべて)"}.get(hwdec_mode(m.get("hwdec")), "")) + (f"・{m['chunk_min']}分ごと" if m.get("chunk_min") else ""))
    if kind == "bench":
        return {"name": "速さの測定", "detail": adesc}
    if kind == "concat":
        d = setting_label("export", params)
        n = len(params.get("paths") or [])
        return {"name": f"連結書き出し({n} 本)" + (f" / {params['export_preset']}" if params.get("export_preset") else ""),
                "detail": d["detail"]}
    if kind == "damage":
        return {"name": "破損・コマの速さのチェック", "detail": "録画の壊れた箇所とコマの速さを調べる(解析の設定は使わない)"}
    if kind in ("analyze", "compare"):
        # 比較解析は名前が無いので、解析の設定と方法をそのまま出す
        return {"name": an or (adesc if kind == "compare" else "右パネルの値"), "detail": adesc}
    t = params.get("trim") or {}
    e = params.get("enc") or {}
    if params.get("copy"):
        edesc = "高速モード"
    else:
        rate = f"CRF{e.get('crf', 23)}" if e.get("mode", "crf") == "crf" else f"{str(e.get('mode')).upper()} {e.get('bitrate')}k"
        edesc = f"{str(e.get('codec', 'h264')).upper().replace('H26', 'H.26')}・{'GPU' if e.get('hw') == 'gpu' else 'CPU'}・{rate}"
        if e.get("height"):
            edesc += f"・{e['height']}p"
    tl = tp.timelapse(e)
    if tl:
        edesc += f"・早送り(キーフレーム {tl['key']} 枚に 1 枚)" if params.get("copy") else f"・早送り ×{tl['speed']}"
    edesc += f"・音声{e.get('audio', 64)}k" if e.get("audio") is not None else ""
    en = params.get("export_preset")
    name = " / ".join(x for x in (an, en) if x) or "右パネルの値"
    return {"name": name, "detail": f"しきい値 {t.get('conf', '')} ・ {edesc}"}


def enqueue(kind: str, rel: str, params: dict, strict: bool = True, key: "str | None" = None,
            roots: "dict | None" = None) -> bool:
    """key: キュー上の識別子(既定は動画の相対パス)。比較解析は設定ごとに別の key を使う。
    roots: このジョブで使うフォルダ(自動処理。省くと画面で選んでいるフォルダ)。"""
    key = key or rel
    with LOCK:
        cur = JOBS.get(key)
        if cur and cur["state"] in ACTIVE:
            if strict:
                abort(409, "この動画は処理中または予約済みです")
            return False
        job = {"id": next(SEQ), "key": key, "path": rel, "kind": kind, "state": "queued",
               "phase": None, "prep": None, "progress": 0.0, "error": None, "note": None,
               "added": time.time(), "_cancel": False, "_media": (roots or CFG)["media"], "_roots": roots,
               "_params": params, "setting": setting_label(kind, params),
               "parts": None}   # 進み具合の内訳 [{w: 割合, p: 進み, dev: "gpu"|"cpu"|None}](読み込み・圧縮の担当)
        job["_order"] = job["id"]      # 開始順(「先に処理」で前に移動できる)
        JOBS[key] = job
    with SLOTS:
        PENDING.append((job, params))
        SLOTS.notify_all()
    return True


def analysis_params(params: dict) -> dict:
    a = params.get("analyze") or {}
    return {"model": clean_model(a.get("model", DEFAULT_SETTINGS["model"])), "interval": float(a.get("interval", 0.5)),
            "imgsz": int(a.get("imgsz", 640))}


# ------------------------------------------------------------ 残り時間の予測 ----
# 「実時間 1 秒で何秒分の動画を処理できたか」を設定ごとに実測して覚えておき、
# 待機中のジョブの動画の長さから残り時間を見積もる。速度は config.json に保存。

RATES: dict[str, float] = {}       # key -> 動画秒 / 実時間秒
KEPT = {"ratio": None}             # 書き出しで残る割合(未解析ファイルの書き出し見積もり用)
_DUR_CACHE: dict = {}
_KEPT_CACHE: dict = {}


def analyze_key(a: dict, m: "dict | None" = None) -> str:
    # GPU・キーフレーム方式で解析したときの速さは別に覚える(CPU・全フレームは以前のキーのまま)
    m = m or production_method()
    return (f"analyze:{a['model']}:{a['imgsz']}:{a['interval']}" + (":gpu" if m["accel"] == "gpu" else "")
            + (":kf" if m["keyframe"] else ""))


def production_method() -> dict:
    """本番の解析の方法(処理キュー欄の設定)。"""
    return {"accel": CFG["accel"], "keyframe": bool(CFG["keyframe"]), "hwdec": hwdec_mode(CFG["hwdec"]),
            "chunk_min": int(CFG["chunk_min"])}


def method_params(params: dict) -> "dict | None":
    """予約で指定された解析の方法(比較画面のパターンごと)。無ければ None。GPU が使えなければ CPU、
    GPU での読み込みが使えなければ使わない。"""
    m = (params.get("analyze") or {}).get("method")
    if not isinstance(m, dict):
        return None
    accel = "gpu" if m.get("accel") == "gpu" and GPU_INFO["available"] else "cpu"
    try:
        chunk = max(0, min(60, int(m.get("chunk_min", 0))))
    except (TypeError, ValueError):
        chunk = 0
    hw = hwdec_mode(m.get("hwdec")) if HWDEC_SUPPORT["ok"] else "off"   # 読み込みに GPU が使えない PC(Mac など)は使わない
    return {"accel": accel, "keyframe": bool(m.get("keyframe")), "hwdec": hw, "chunk_min": chunk}


def method_tag(m: "dict | None") -> str:
    """比較用の解析結果のファイル名に付ける方法の印(方法の指定が無い以前の形式は空)。"""
    if not m:
        return ""
    hw = hwdec_mode(m["hwdec"])
    return f"_{m['accel']}" + ("_kf" if m["keyframe"] else "") + {"off": "", "half": "_hw", "all": "_hwall"}[hw] + \
        (f"_c{m['chunk_min']}" if m["chunk_min"] else "")


def det_method(det: dict) -> dict:
    """解析結果がどの方法で作られたか(記録が無い以前の結果は、残っている情報から推定)。"""
    if isinstance(det.get("method"), dict):
        return det["method"]
    return {"accel": det.get("accel", "cpu"), "keyframe": det.get("read") in ("keyframe", "mixed"),
            "hwdec": "half" if det.get("hwdec") else "off", "chunk_min": 10 if det.get("chunks") else 0}


def same_method(a: dict, b: dict, duration: float) -> bool:
    """同じ方法とみなせるか。分割は「実際に分かれるかどうか」で比べる(短い動画はどの長さでも分かれない)。"""
    def chunked(m):
        return m["chunk_min"] > 0 and duration / (m["chunk_min"] * 60) >= 1.5
    return (a["accel"] == b["accel"] and bool(a["keyframe"]) == bool(b["keyframe"])
            and hwdec_mode(a["hwdec"]) == hwdec_mode(b["hwdec"]) and chunked(a) == chunked(b))


def scan_keyframes(job, src: Path, interval: "float | None" = None) -> "list | None":
    """キーフレーム方式の準備: キーフレームの時刻を調べる(ファイルを最後まで読む)。その間は画面に
    「キーフレームを調べています ○%」と出す(job["prep"]。0.9.179、ユーザー指定。遠くの NAS では 1 本 30 分・64 MB を
    読むのに約 38 秒かかり、その間ずっと 0% のままで、始まらないように見えた)"""
    job["prep"] = "キーフレームを調べています(動画を最初から最後まで読みます)"
    if interval:   # 0.9.183: 最初の 1 分で使えないと分かれば、全体を読まない(None = 全フレーム方式で解析する)
        job["prep"] = "キーフレームを調べています(最初の部分で、キーフレーム方式が使えるか確かめます)"
        try:
            if not tp.keyframe_usable(tp.find_ffmpeg(), src, interval, media_duration(src)):
                return None
        finally:
            job["prep"] = None
        if job["_cancel"]:
            raise Cancelled()
        job["prep"] = "キーフレームを調べています(動画を最初から最後まで読みます)"

    def pc(f):
        if job["_cancel"]:
            raise Cancelled()
        job["prep"] = f"キーフレームを調べています {int(f * 100)}%(動画を最初から最後まで読みます)"
    try:
        return tp.keyframe_times(tp.find_ffmpeg(), src, progress=pc, duration=media_duration(src))
    finally:
        job["prep"] = None


def detect_any(src: Path, model, a: dict, device: str, use_kf: bool, keys=None, **kw) -> dict:
    """キーフレーム方式がオンで、その録画に向いていればキーフレーム方式、そうでなければ全フレーム方式で解析。"""
    on_open = kw.pop("on_open", None)
    if use_kf:
        d = tp.detect_keyframes(src, model, interval=a["interval"], imgsz=a["imgsz"], device=device, on_open=on_open,
                                keys=keys, **kw)
        if d is not None:
            return d
    d = tp.detect(src, model, interval=a["interval"], imgsz=a["imgsz"], device=device, on_open=on_open, **kw)
    d["read"] = "all"
    return d


def export_key(params: dict) -> str:
    tl = tp.timelapse(params.get("enc"))
    if params.get("copy"):      # 破損チェックの結果を使うとずっと速いので、速さは別に記録(:q、0.9.214)
        return "export:copy" + (":tl" if tl else "") + ("" if CFG.get("export_check") == "full" else ":q")
    if tl:
        e = params.get("enc") or {}
        return f"export:enc:{e.get('codec', 'h264')}:{e.get('speed', 'veryfast')}:{e.get('hw', 'cpu')}:tl"
    e = params.get("enc") or {}
    hw = e.get("hw", "cpu")
    if e.get("codec", "h264") == "h264" and e.get("speed", "veryfast") == "veryfast" and hw == "cpu" and not e.get("height"):
        return "export:enc"            # 以前からの既定(H.264・速い・CPU)は以前のキーのまま
    h = f":{e['height']}p" if e.get("height") else ""     # 縮小すると速さが変わるので別に記録
    return f"export:enc:{e.get('codec', 'h264')}:{e.get('speed', 'veryfast')}:{hw}{h}"


def media_duration(p: Path) -> float:
    try:
        st = p.stat()
    except OSError:
        return 0.0
    k = (str(p), st.st_mtime, st.st_size)
    if k not in _DUR_CACHE:
        cap = cv2.VideoCapture(str(p))
        fps, n = cap.get(cv2.CAP_PROP_FPS) or 0, cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        cap.release()
        _DUR_CACHE[k] = n / fps if fps else 0.0
    return _DUR_CACHE[k]


def edits_path(rel: str) -> Path:
    """手動の調整(残す区間を広げる・狭める・書き出さない。0.9.73)の保存先。"""
    return root("work") / "edits" / f"{rel}.json"


EDIT_KEYS = ("add", "cut", "off")
# 動画ごとの設定(0.9.192、ユーザー指定 2026-12-14): 手動で調整した動画は、調整したときの残す区間の設定(右パネルの
# 1・2 のうち区間を決める値)を edits の "trim" に記録し、書き出しはその値で自動の区間を作る。名前付きの設定・
# 設定適用のルール・右パネルをあとで変えても、その動画の区間は変わらない。詳細設定の edit_pin で 0.9.191 までの
# 仕組み(予約したときの値・ルールの値で作る)に戻せる
PIN_KEYS = ("conf", "conf_a", "conf_v", "minbox", "padb", "pada", "gap", "minseg", "targets", "motion", "mthr",
            "roi", "roi_pt", "roi_ex", "still_v")


def clean_pin(v) -> "dict | None":
    """動画ごとの設定をそろえる(知らない項目は捨てる)。数の項目は数、範囲はリストのときだけ。"""
    if not isinstance(v, dict):
        return None
    out = {}
    for k in PIN_KEYS:
        x = v.get(k)
        if x is None:
            continue
        if k in ("targets", "motion", "roi_pt"):
            out[k] = str(x)
        elif k in ("roi", "roi_ex"):
            if isinstance(x, list):
                out[k] = x
        elif k == "still_v":
            out[k] = bool(x)
        else:
            try:
                out[k] = float(x)
            except (TypeError, ValueError):
                pass
    return out or None


def clean_edits(v) -> dict:
    """手動の調整をそろえる: 各 [[始まり, 終わり], ...](秒、0 以上・始まり < 終わり、0.001 秒単位、各 1000 個まで)。
    "trim" = 動画ごとの設定(0.9.192。調整が 1 つも無ければ持たない)"""
    out = {}
    for k in EDIT_KEYS:
        lst = []
        for r in (v or {}).get(k) or [] if isinstance(v, dict) else []:
            try:
                s, e = round(max(0.0, float(r[0])), 3), round(float(r[1]), 3)
            except (TypeError, ValueError, IndexError):
                continue
            if e > s:
                lst.append([s, e])
        out[k] = lst[:1000]
    pin = clean_pin(v.get("trim")) if isinstance(v, dict) else None
    if pin and any(out[k] for k in EDIT_KEYS):
        out["trim"] = pin
    return out


def pinned_trim(rel: str) -> "dict | None":
    """この動画の動画ごとの設定(0.9.192)。無い・詳細設定で使わないなら None。"""
    return load_edits(rel).get("trim") if CFG.get("edit_pin", True) else None


def load_edits(rel: str) -> dict:
    try:
        return clean_edits(json.loads(edits_path(rel).read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return clean_edits({})


def segments_for(det: dict, params: dict, rel: "str | None" = None):
    """書き出す区間。params["segments"] があればそのまま(画面の「この動画を書き出す」は手動の調整を当てた区間を送る)。
    無ければ設定(trim)で自動の区間を作り、rel があれば手動の調整(load_edits)を当てる(0.9.73)。"""
    if params.get("segments") is not None:
        return [(float(s), float(e)) for s, e in params["segments"]]
    if rel:
        ed = load_edits(rel)
        if ed.get("trim") and CFG.get("edit_pin", True):   # 動画ごとの設定(0.9.192)で自動の区間を作る
            params = {**params, "trim": {**(params.get("trim") or {}), **ed["trim"]}}
        return tp.apply_edits(_auto_segments(det, params), ed, float(det.get("duration") or 0))
    return _auto_segments(det, params)


def _auto_segments(det: dict, params: dict):
    t = params.get("trim") or {}
    conf = float(t.get("conf", 0.4))
    return tp.build_segments(
        det, conf=conf, min_box=float(t.get("minbox", 0)),
        conf_by={c: float(t.get("conf_" + c, conf)) for c in "av"},   # 動物・乗り物のしきい値(無ければ人と同じ)
        pad_before=float(t.get("padb", 2)), pad_after=float(t.get("pada", 2)),
        merge_gap=float(t.get("gap", 3)), min_segment=float(t.get("minseg", 0)),
        targets=str(t.get("targets", "p")), motion=str(t.get("motion", "off")),
        motion_thr=float(t.get("mthr", 0.02)), roi=clean_roi(t.get("roi")), roi_pt=clean_roi_pt(t.get("roi_pt")),
        roi_ex=clean_roi(t.get("roi_ex")), still_v=bool(t.get("still_v", False)))


def kept_seconds(rel: str, params: dict):
    """解析済みなら書き出す長さ(秒)。未解析なら None。"""
    dp = det_path(rel)
    if not det_ok(rel):
        return None
    ep = edits_path(rel)
    k = (rel, dp.stat().st_mtime, json.dumps(params.get("trim"), sort_keys=True),
         json.dumps(params.get("segments")), ep.stat().st_mtime if ep.exists() else 0,
         tuple(sorted(tp.CLASS_OFF)), CFG.get("edit_pin", True))   # 詳細設定の数えない種類(0.9.136)・動画ごとの設定(0.9.192)
    if k not in _KEPT_CACHE:
        _KEPT_CACHE[k] = sum(e - s for s, e in segments_for(load_det(rel), params, rel))
    return _KEPT_CACHE[k]


def save_rates():
    with CONFIG_LOCK:
        conf = read_config()
        conf.update(rates=dict(RATES), kept_ratio=KEPT["ratio"])
        write_config(conf)


def learn(key: str, media_sec: float, wall: float):
    if media_sec <= 0 or wall < 0.5:
        return
    r = media_sec / wall
    RATES[key] = r if key not in RATES else RATES[key] * 0.6 + r * 0.4
    save_rates()


LIVE: dict[str, float] = {}        # 実行中の工程の今の速度(実績がまだない設定の代用)


def phase_progress(job, p: float):
    job["_pp"] = p
    el = time.time() - job["_ps"]
    if p >= 0.05 and el >= 1:
        LIVE[job["_pkey"]] = p * job["_pwork"] / el


def rate_for(key: str):
    """(速度, 目安かどうか)。同じ設定の実績がなければ、実行中の速度や近い設定で代用。"""
    if key in RATES:
        return RATES[key], False
    if key in LIVE:
        return LIVE[key], True
    if ":q" in key and key.replace(":q", "") in RATES:   # まだ実績が無い: 全部のコマを調べていたころの速さで代用
        return RATES[key.replace(":q", "")], True
    if key.startswith("analyze:"):
        others = [v for k, v in RATES.items() if k.startswith("analyze:")]
        if others:
            return sum(others) / len(others), True
    return None, True


def start_phase(job, name: str, work: float, key: str):
    job.update(phase={"analyze": "解析", "damage": "破損チェック"}.get(name, "書き出し"),
               _pname=name, _ps=time.time(), _pp=0.0, _pwork=work, _pkey=key, _ppause=paused_total())


def finish_phase(job, lane_sec: "float | None" = None):
    learn(job["_pkey"], job["_pwork"], lane_sec if lane_sec is not None
          else time.time() - job["_ps"] - (paused_total() - job.get("_ppause", paused_total())))


def job_plan(job):
    """ジョブの残り工程 [(工程名, 動画秒, 速度キー)] と、見積もりが目安かどうか。"""
    with use_roots(job.get("_roots")):
        return _job_plan(job)


def _job_plan(job):
    params, rel = job["_params"], job["path"]
    dur = media_duration(job["_media"] / rel)
    if job["kind"] == "damage":
        return [("damage", dur, "damage")], True
    if job["kind"] == "concat":
        left = sum(media_duration(job["_media"] / p) for p in params["paths"] if damage_wanted(p, job["_media"] / p, params))
        return ([("damage", left, "damage")] if left else []) + [("export", params.get("_work", 1.0), export_key(params) + ":concat")], True
    akey = analyze_key(analysis_params(params), method_params(params))
    if job["kind"] == "compare":
        return [("analyze", dur, akey)], False
    if job["kind"] == "analyze":                     # 解析のあとに破損チェック(0.9.214)
        return [("analyze", dur, akey)] + ([("damage", dur, "damage")] if damage_wanted(rel, job["_media"] / rel) else []), False
    kept, approx, plan = kept_seconds(rel, params), False, []
    if kept is None:                                 # 未解析: 解析してから書き出し
        plan.append(("analyze", dur, akey))
        kept, approx = dur * (KEPT["ratio"] if KEPT["ratio"] is not None else 0.5), True
    tl = tp.timelapse(params.get("enc"))
    if tl and dur:                                   # 早送り: 人がいない部分も詰めて書き出す(run_export と同じ量)
        kept = max(kept + (dur - kept) / tl["speed"], 1.0)
    if kept > 0:
        if damage_wanted(rel, job["_media"] / rel, params):   # 破損チェックがまだ: 書き出す前に調べる(0.9.214)
            plan.append(("damage", dur, "damage"))
        plan.append(("export", kept, export_key(params)))
    return plan, approx


def job_eta(job):
    """(残り秒 or None, 目安かどうか)"""
    if job["state"] not in ACTIVE:
        return 0.0, False
    if job["kind"] == "bench":         # 速さの測定: 実際の進み方だけで見積もる
        pp = job.get("progress", 0.0)
        el = time.time() - (job.get("started") or time.time()) - (paused_total() - job.get("_pause0", paused_total()))
        return (el * (1 - pp) / pp, True) if job["state"] == "running" and pp >= 0.02 else (None, True)
    plan, approx = job_plan(job)
    running = job["state"] == "running" and job.get("_pname")
    names = [p[0] for p in plan]
    if running and job["_pname"] in names:          # 終わった工程は除く
        plan = plan[names.index(job["_pname"]):]
    total = 0.0
    for i, (name, work, key) in enumerate(plan):
        rate, a = rate_for(key)
        if running and i == 0:
            pp, el = job.get("_pp", 0.0), time.time() - job["_ps"] - (paused_total() - job.get("_ppause", paused_total()))
            by_rate = work * (1 - pp) / rate if rate else None
            if pp >= 0.01 and el >= 1:
                # 実際の進み方からの見積もり。始まった直後はぶれるので、
                # 進むにつれて実績ベースから実測ベースへ徐々に切り替える
                live = el * (1 - pp) / pp
                w = min(1.0, pp / 0.25)
                total += live if by_rate is None else w * live + (1 - w) * by_rate
                continue
            if by_rate is None:
                return None, True
            total += by_rate
            approx = approx or a
            continue
        if rate is None:
            return None, True
        total += work / rate
        approx = approx or a
    return total, approx


def compare_path(rel: str, a: dict, m: "dict | None" = None) -> Path:
    """比較用の解析結果の保存先(本番の解析結果とは別)。方法の指定があればファイル名に印を付ける。"""
    name = f"{a['model'].replace('.pt', '')}_{a['imgsz']}_{a['interval']}{method_tag(m)}.json"
    return root("work") / "compare" / rel / name


def same_analysis(det: dict, a: dict, m: "dict | None" = None) -> bool:
    ok = (det.get("model", "yolo11n.pt") == a["model"] and int(det.get("imgsz", 640)) == a["imgsz"]
          and abs(float(det["interval"]) - a["interval"]) < 1e-6)
    if ok and m is not None:
        ok = same_method(det_method(det), m, float(det.get("duration") or 0))
    return ok


def get_model(job, name: str, accel: str):
    """モデル(同時に使える包み)を返す。初めてなら読み込む(その間ジョブは「モデル読込中」)。"""
    mkey = f"{name}|{accel}"
    if mkey not in MODELS:
        job["state"] = "loading"
        with MODEL_LOCK:
            if mkey not in MODELS:
                first = tp.load_model(name, accel)
                MODELS[mkey] = (ModelPool(first, lambda: tp.load_model(name, accel))
                                if tp.parallel_predict_ok(accel) else LockedModel(first))
        job["state"] = "running"
    return MODELS[mkey]


def run_analyze(job, src: Path, rel: str, params: dict, prog, dest: "Path | None" = None):
    a = analysis_params(params)
    # 解析の方法: 比較画面のパターンで指定があればそれ、無ければ本番の設定
    # (方法の指定が無い比較解析は以前どおり: 全フレーム・分けない)
    m = method_params(params)
    explicit = m is not None
    if not explicit:
        m = production_method()
        if job["kind"] == "compare":
            m.update(keyframe=False, chunk_min=0)
    accel = m["accel"]
    mkey = f"{a['model']}|{accel}"
    get_model(job, a["model"], accel)
    # 解析のあとに続けて破損チェックもする(0.9.214、ユーザー指定)。調べ済みの録画・比較解析・詳細設定でオフならしない
    check = dest is None and job["kind"] != "compare" and damage_wanted(rel, src)
    prog_all = prog
    if check:
        prog = lambda p: prog_all(p * ANALYZE_SHARE)   # noqa: E731
    start_phase(job, "analyze", media_duration(src), analyze_key(a, m))

    job["parts"] = [{"w": 1.0, "p": 0.0, "dev": None}]
    job["det_dev"] = accel          # 人物検出の担当(cpu / gpu)

    def cb(p):
        phase_progress(job, p)
        if job["parts"] and len(job["parts"]) == 1:
            job["parts"][0]["p"] = round(p, 4)
        prog(p)

    device = CFG["device"] if CFG["device_manual"] else tp.predict_device(accel)
    use_kf = m["keyframe"]
    want_hw = m["hwdec"] if explicit else None
    plan = (tp.plan_chunks(src, a["interval"], m["chunk_min"] * 60) if m["chunk_min"] > 0 else [None])
    t0 = time.time()
    if len(plan) > 1:
        det, lane_sec, hw = analyze_chunks(job, src, a, MODELS[mkey], device, plan, cb, use_kf, want_hw)
        det["chunks"] = len(plan)
    else:
        hw = acquire_hwdec(want_hw)
        job["parts"][0]["dev"] = "gpu" if hw else "cpu"   # 実際の解読方法は on_open で決め直す
        try:
            keys = scan_keyframes(job, src, a["interval"]) if use_kf else None   # 0.9.179: 調べている間も画面に出す
            use_kf = use_kf and keys is not None   # 0.9.183: 最初の部分で使えないと分かった録画は全フレーム方式で
            det = detect_any(src, MODELS[mkey], a, device, use_kf, keys=keys, progress=cb, hwdec=hw,
                             on_open=lambda ok: job["parts"][0].update(dev="gpu" if ok else "cpu"))
        finally:
            release_hwdec(hw)
        lane_sec = None
    finish_phase(job, lane_sec)
    det["model"] = a["model"]
    det["imgsz"] = a["imgsz"]
    det["accel"] = accel
    det["hwdec"] = hw
    det["method"] = m          # 指定された解析の方法(比較画面で同じ方法の結果かを見分ける)
    det["preset"] = (params.get("analyze") or {}).get("preset")   # 解析に使った名前付きの設定(参考)
    t1 = time.time()
    det["elapsed"] = round(t1 - t0 - (paused_total() - job.get("_pause0", paused_total())), 2)   # 一時停止した時間は除く
    det["analyzed_at"] = t1
    un = [u for u in det.get("unreadable") or [] if u[1] - u[0] >= 2]
    if un:   # 壊れていて読めなかった部分(解析は飛ばして続けた)。完了の表示に出す(0.9.36)
        job["note"] = f"完了(壊れて読めない部分 {len(un)} か所・{sum(b - a for a, b in un) / 60:.0f} 分を飛ばして解析)"
    # 解析中に他の処理が並行していたか(していれば解析時間は参考値)
    det["overlapped"] = any(j is not job and j.get("started") and j["started"] < t1
                            and (j.get("finished") or t1) > t0 for j in list(JOBS.values()))
    try:   # 動画の形式(連結書き出しで同じ形式の動画だけを選べるように、0.9.54)
        det["format"] = tp.media_format(tp.find_ffmpeg(), src)
    except Exception:
        det["format"] = None
    dp = dest or det_path(rel)
    dp.parent.mkdir(parents=True, exist_ok=True)
    write_text_safe(dp, json.dumps(det))
    thumb.cache_clear()
    if check:   # 解析結果を保存してから(破損チェックに失敗しても、解析は無駄にしない)
        d = try_damage(job, src, rel, lambda p: prog_all(ANALYZE_SHARE + p * (1 - ANALYZE_SHARE)))
        if d and d["spots"] and job["kind"] == "analyze":
            job["note"] = (job["note"][:-1] + "・" if job.get("note") else "完了(") + f"壊れた箇所 {len(d['spots'])} か所)"
    return det


def analyze_chunks(job, src: Path, a: dict, model, device: str, plan: list, cb, use_kf: bool = False,
                   want_hw: "bool | None" = None):
    """区切りごとに解析して 1 つにまとめる。1 つ目はこのジョブの枠で、残りは CHUNK_TASKS に
    出して、このジョブの枠と空いている枠で分担する。戻り値: (結果, 各区切りの所要時間の合計, GPU 解読を使ったか)"""
    n = len(plan)
    results: list = [None] * n
    prog = [0.0] * n
    # 重さ = 区切りの長さ(秒)。最後の区切りの終わりは動画の長さ + 60 秒(plan_chunks の余裕)なので戻して数える
    weight = [min(b, plan[-1][1] - 60.0) - a_ for a_, b in plan]
    total = sum(weight) or 1
    state = {"done": 0, "lane": 0.0, "hw": False, "errors": []}
    done_cv = threading.Condition()
    job["parts"] = [{"w": round(w / total, 4), "p": 0.0, "dev": None} for w in weight]

    def report():
        cb(sum(p * w for p, w in zip(prog, weight)) / total)   # 取り消されていれば Cancelled

    def run_one(i):
        hw = acquire_hwdec(want_hw)
        t, pz = time.time(), paused_total()
        job["parts"][i]["dev"] = "gpu" if hw else "cpu"

        def pc(p):
            prog[i] = p
            job["parts"][i]["p"] = round(p, 4)
            if job["_cancel"] or state["errors"]:
                raise Cancelled()
            # 区切りの途中の進み具合も、そのつど全体の % に反映する(以前は区切りが終わるたびに
            # まとめて増えていた)。どの枠(スレッド)から呼ばれても、全区切りの合計から計算し直す
            report()

        try:
            # 実際に GPU で解読できたかでバーの色を決め直す(GPU 側の準備に失敗すると CPU になる)
            results[i] = detect_any(src, model, a, device, use_kf, keys=keys,
                                    progress=pc, hwdec=hw, time_range=plan[i],
                                    on_open=lambda ok: job["parts"][i].update(dev="gpu" if ok else "cpu"))
            prog[i] = 1.0
        finally:
            release_hwdec(hw)
            with done_cv:
                state["lane"] += time.time() - t - (paused_total() - pz)   # 一時停止した時間は除く
                state["hw"] = state["hw"] or hw
                state["done"] += 1
                done_cv.notify_all()

    def helper_run(i):
        try:
            run_one(i)
        except Cancelled:
            pass
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            state["errors"].append(e)

    keys = scan_keyframes(job, src, a["interval"]) if use_kf else None   # キーフレームの時刻は 1 回だけ調べる
    use_kf = use_kf and keys is not None   # 0.9.183: 最初の部分で使えないと分かった録画は全フレーム方式で
    tasks = [{"job": job, "i": i, "run": (lambda i=i: helper_run(i))} for i in range(1, n)]
    job["phase"] = f"解析({n} 分割)"
    with SLOTS:
        CHUNK_TASKS.extend(tasks)
        SLOTS.notify_all()
    try:
        run_one(0)
        report()
        while True:                      # 手伝われていない区切りは自分で
            with SLOTS:
                mine = next((t for t in CHUNK_TASKS if t["job"] is job), None)
                if mine:
                    CHUNK_TASKS.remove(mine)
            if not mine:
                break
            run_one(mine["i"])
            report()
        with done_cv:                    # 手伝い中の区切りが終わるのを待つ
            while state["done"] < n:
                done_cv.wait(timeout=0.5)
                report()
        if state["errors"]:
            raise state["errors"][0]
    except BaseException:
        with SLOTS:                      # まだ始まっていない区切りは取り下げる
            CHUNK_TASKS[:] = [t for t in CHUNK_TASKS if t["job"] is not job]
        state["errors"].append(RuntimeError("中止"))   # 手伝い中の区切りも止める
        raise
    return tp.merge_chunks(results), state["lane"], state["hw"]


# ---- 速さの測定(ベンチマーク) ----
# 使う人の PC と動画で、「人物検出 CPU / GPU」×「動画の読み込みに GPU(使わない / 半分 / すべて)」×
# 「同時に処理する本数 1〜4」を実際に解析して速さを測る。同時 k 本は、動画の別々の部分 k か所を
# 同時に解析して再現する。結果は保存しない(解析結果も速度の記録も変えない)。
BENCH_CLIP = 30.0          # 1 本(レーン)あたりに解析する動画の長さ(秒)
HWDEC_LABEL = {"off": "使わない", "half": "半分", "all": "すべて GPU"}


def bench_lanes(src: Path, interval: float, k: int, clip: float):
    """同時 k 本ぶんの区切り [(開始秒, 終了秒)]。動画の別々の部分を使う(短ければ重なる)。"""
    dur = media_duration(src)
    n = min(dur, max(interval, clip))
    room = max(interval, dur - n)
    lanes = []
    for i in range(k):
        s0 = (i * n) % room if dur > n else 0.0
        s0 = (s0 // interval) * interval
        lanes.append((s0, min(dur, s0 + n)))
    return lanes, None


def bench_hw_modes(k: int) -> tuple:
    """速さの測定で試す「読み込みに GPU」。この PC で使えなければ(Mac など)「使わない」だけ。"""
    if not HWDEC_SUPPORT["ok"]:
        return ("off",)
    return ("off", "all") if k == 1 else ("off", "half", "all")


def run_bench(job, src: Path, params: dict, prog):
    a = analysis_params(params)
    accels = ["gpu", "cpu"] if GPU_INFO["available"] else ["cpu"]
    res = {"clip": BENCH_CLIP, "rows": [], "notes": [], "best": None,
           "model": a["model"], "interval": a["interval"], "imgsz": a["imgsz"]}
    job["bench"] = res
    if not HWDEC_SUPPORT["ok"]:
        res["notes"].append(f"読み込みに GPU は試しません({HWDEC_SUPPORT['reason']})")
    # 進み具合の重み: 同時 k 本は k 本ぶんの動画を解析するので重さ k(最大の計画で数える)
    # 省いた組み合わせ(速くならない本数・遅い CPU)は、省いた時点で分母から引く(0.9.111。以前は分母に残ったまま
    # 終わるので、どの測定も 70% 前後から最後にいきなり 100% になった)
    plan = [(acc, k, hw) for acc in accels for k in range(1, MAX_WORKERS + 1) for hw in bench_hw_modes(k)]
    total = [float(sum(k for _, k, _ in plan))]
    done_w = [0.0]
    res["runs_max"] = len(plan)      # 画面に「何通り目 / 最大何通り」を出す(省くと最大が減る)
    res["runs_done"] = 0

    def skip_rest(acc, k_from):
        """検出 acc の同時 k_from 本以上を省くので、その分を分母から引く"""
        skipped = [(a_, k) for a_, k, _ in plan if a_ == acc and k >= k_from]
        total[0] -= sum(k for _, k in skipped)
        res["runs_max"] -= len(skipped)

    def warm(model, k, device, frame):
        """同時 k 本ぶんのモデルを用意して一度ずつ動かす(初回の準備時間を測定に入れない)。"""
        ths = [threading.Thread(target=lambda: tp.predict_fixed(
            model, [frame], 8, classes=tp.DETECT_CLASSES, conf=0.2, imgsz=a["imgsz"],
            device=device, verbose=False)) for _ in range(k)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()

    def run_one(acc, k, hw, model, device):
        lanes, _ = bench_lanes(src, a["interval"], k, BENCH_CLIP)
        use_hw = [hw == "all" or (hw == "half" and i < k // 2) for i in range(k)]
        actual = [False] * k
        prog_l = [0.0] * k
        errors = []

        def lane(i):
            def pc(p):
                prog_l[i] = p
                if job["_cancel"]:
                    raise Cancelled()
                prog(min(1.0, (done_w[0] + sum(prog_l)) / max(total[0], 1e-9)))
            try:
                tp.detect(src, model, interval=a["interval"], imgsz=a["imgsz"], device=device,
                          progress=pc, hwdec=use_hw[i], time_range=lanes[i],
                          on_open=lambda ok: actual.__setitem__(i, ok))
            except Cancelled:
                errors.append(None)
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                errors.append(e)

        t0, pz = time.time(), paused_total()
        ths = [threading.Thread(target=lane, args=(i,)) for i in range(k)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        wall = time.time() - t0 - (paused_total() - pz)          # 一時停止した時間は除く
        if job["_cancel"]:
            raise Cancelled()
        if errors:
            raise errors[0]
        done_w[0] += k
        res["runs_done"] += 1
        media = sum(b - f for f, b in lanes)
        row = {"accel": acc, "workers": k, "hwdec": hw, "speed": round(media / wall, 2),
               "wall": round(wall, 1), "media": round(media, 1),
               "hw_req": sum(use_hw), "hw_ok": sum(a_ and b_ for a_, b_ in zip(use_hw, actual))}
        res["rows"].append(row)
        best = max(res["rows"], key=lambda r: r["speed"])
        res["best"] = res["rows"].index(best)
        print(f"[速さの測定] 検出 {acc.upper()}・読み込み {HWDEC_LABEL[hw]}・同時 {k} 本: "
              f"{row['speed']:.1f} 倍速({wall:.1f} 秒)", file=sys.stderr)
        return row["speed"]

    cap = cv2.VideoCapture(str(src))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("動画を読み込めません")
    best_k1 = {}
    for acc in accels:
        model = get_model(job, a["model"], acc)
        device = CFG["device"] if CFG["device_manual"] else tp.predict_device(acc)
        job["phase"] = f"速さの測定(検出 {acc.upper()})"
        prev = 0.0
        for k in range(1, MAX_WORKERS + 1):
            warm(model, k, device, frame)
            modes = bench_hw_modes(k)
            sp = max(run_one(acc, k, hw, model, device) for hw in modes)
            if k == 1:
                best_k1[acc] = sp
                if acc == "cpu" and best_k1.get("gpu") and sp < best_k1["gpu"] * 0.5:
                    res["notes"].append(f"CPU での検出は GPU の半分以下の速さ({sp:.1f} 倍速 / "
                                        f"{best_k1['gpu']:.1f} 倍速)だったので、同時 2 本以上は省きました")
                    skip_rest(acc, 2)
                    prog(min(1.0, done_w[0] / max(total[0], 1e-9)))
                    break
            elif sp < prev * 1.03:
                res["notes"].append(f"検出 {acc.upper()} は同時 {k} 本で速くならなかったので、それより多い本数は省きました")
                skip_rest(acc, k + 1)
                prog(min(1.0, done_w[0] / max(total[0], 1e-9)))
                break
            prev = max(prev, sp)
    prog(1.0)
    b = res["rows"][res["best"]]
    job["note"] = (f"最速: 検出 {b['accel'].upper()}・読み込み {HWDEC_LABEL[b['hwdec']]}・"
                   f"同時 {b['workers']} 本(約 {b['speed']:.1f} 倍速)")


def run_export(job, src: Path, rel: str, params: dict, prog):
    det = load_det(rel)
    if det is None:                      # 未解析なら先に解析
        det = run_analyze(job, src, rel, params, lambda p: prog(p * 0.6))
        base, span = 0.6, 0.4
    else:
        base, span = 0.0, 1.0
    segs = segments_for(det, params, rel)
    if params.get("segments") is None and pinned_trim(rel):   # 予約の値・ルールの値ではなく動画ごとの設定で作った(0.9.192)
        alog.write(f"動画ごとの設定で書き出します: {rel} {json.dumps(pinned_trim(rel), ensure_ascii=False)}", "std", "処理")
    kept, dur = sum(e - s for s, e in segs), media_duration(src)
    if dur:   # 残る割合を覚えておき、未解析ファイルの見積もりに使う
        r = kept / dur
        KEPT["ratio"] = r if KEPT["ratio"] is None else KEPT["ratio"] * 0.8 + r * 0.2
    tl = tp.timelapse(params.get("enc"))
    if not segs and not tl:
        job["note"] = "人物なし(出力なし)"
        return
    # 壊れた所は破損チェックの結果で決める(0.9.214)。まだ調べていなければ、ここで調べて残す
    damage = damage_for_export(job, src, rel, params, lambda p: prog(base + p * span * 0.1))
    # 早送りで残すときの書き出しの量は、残す区間 + 人がいない部分を詰めた長さ(人がいなければ全体が早送り)
    start_phase(job, "export", max(kept + ((dur - kept) / tl["speed"] if tl and dur else 0), 1.0), export_key(params))
    e = params.get("enc") or {}
    gpu_enc = (not params.get("copy") and e.get("hw") == "gpu" and tp.hw_encoders()["gpu"]
               and e.get("codec", "h264") in tp.hw_encoders()["gpu"]["codecs"]
               and (e.get("mode", "crf") != "crf" or tp.hw_encoders()["gpu"].get("quality", True)))
    job["parts"] = [{"w": 1.0, "p": 0.0, "dev": "gpu" if gpu_enc else "cpu"}]
    job["det_dev"] = None

    def cb(p):
        phase_progress(job, p)
        job["parts"][0]["p"] = round(p, 4)
        prog(max(job.get("progress") or 0.0, base + p * span))   # 先に破損チェックで進んだ分は戻さない

    dst = export_dest(rel, (params.get("enc") or {}).get("exists", "overwrite"))
    # 書きかけの名前で書き、終わってから本来の名前に置き換える(落ちても本来の名前の書きかけが「出力済み」に
    # 見えない。上書きでも前のファイルは最後まで残る。0.9.60)
    tmp = dst.with_name(EXPORT_PREFIX + dst.name)
    try:
        info = tp.export(src, tmp, segs, copy=bool(params.get("copy")), progress=cb,
                         enc=params.get("enc"), damage=damage)
        os.replace(tmp, dst)
        if info.get("removed"):
            job["note"] = f"完了(壊れた映像 {info['removed']} か所・{info['removed_sec']:.0f} 秒を除外)"
        elif info.get("gray"):    # 標準モード: 灰色一色のコマを直前のコマで埋めた(0.9.39)
            job["note"] = (("人物なし(全体を早送りで書き出し。" if tl and not segs else "完了(")
                           + f"壊れて灰色になるコマ {info['gray']} か所・約 {info['gray_sec']:.0f} 秒を前後の正常なコマで埋めました)")
        elif tl and not segs:
            job["note"] = "人物なし(全体を早送りで書き出し)"
    except BaseException:
        tmp.unlink(missing_ok=True)   # 書きかけのファイルを残さない
        raise
    finish_phase(job)


def pending_key(job):
    """開始順: 「先に処理」したジョブ → (書き出しを優先がオンなら)書き出し → その他。同じ中は予約順。"""
    rank = 0 if job.get("_front") else 1 if CFG["export_first"] and job["kind"] in ("export", "concat") else 2
    return (rank, job["_order"])


def pending_sorted() -> list:
    """開始待ちのジョブを開始する順に並べたもの(SLOTS を持った状態で呼ぶ)。"""
    return sorted((it for it in PENDING if it[0]["state"] == "queued" and not it[0]["_cancel"]),
                  key=lambda it: pending_key(it[0]))


def can_start(job) -> bool:
    """先頭のジョブを今開始してよいか(SLOTS を持った状態で呼ぶ)。
    - 開始は pending_key() の順(先頭のジョブから。追い越しはしない)
    - 比較解析は「比較解析の同時実行数」、それ以外は「同時に処理する本数」まで
    - 比較解析の同時実行数が 1 のときは計測モード: 他の処理と重ねない
      (解析時間を正確に測るため。実行中は他の処理も開始しない)"""
    if PAUSE["on"] or any(j.get("_exclusive") for j in RUNNING_JOBS):
        return False
    if job["kind"] == "bench":        # 速さの測定: 他の処理と重ねない(正しく測るため)
        return not RUNNING_JOBS and not HELPERS["n"]
    if job["kind"] == "compare":
        if CFG["compare_workers"] == 1:
            return not RUNNING_JOBS and not HELPERS["n"]
        return sum(j["kind"] == "compare" for j in RUNNING_JOBS) < CFG["compare_workers"]
    return sum(j["kind"] != "compare" for j in RUNNING_JOBS) + HELPERS["n"] < CFG["workers"]


def next_chunk_task():
    """空いている枠で手伝える区切り(SLOTS を持った状態で呼ぶ)。
    計測モードの比較解析が動いているときは、その解析自身の区切りだけを手伝う(分割の効果も含めて測るため)。"""
    if not CHUNK_TASKS or PAUSE["on"]:
        return None
    excl = [j for j in RUNNING_JOBS if j.get("_exclusive")]
    if excl:
        tasks = [t for t in CHUNK_TASKS if t["job"] is excl[0]]
        return tasks[0] if tasks and HELPERS["n"] < CFG["workers"] - 1 else None
    if sum(j["kind"] != "compare" for j in RUNNING_JOBS) + HELPERS["n"] >= CFG["workers"]:
        return None
    return CHUNK_TASKS[0]


JOB_KIND_NAME = {"analyze": "解析", "export": "書き出し", "bench": "速さの測定", "concat": "連結書き出し",
                 "damage": "破損チェック", "compare": "比較の解析"}


def job_elapsed(job) -> str:
    try:
        return f"{time.time() - job['started']:.1f} 秒"
    except Exception:  # noqa: BLE001
        return "?"


def job_brief(job, params) -> str:
    """記録用に、処理の主な設定を 1 行で(フォルダの場所は含めない)。"""
    try:
        s = {k: v for k, v in (params or {}).items() if not k.startswith("_") and k not in ("segments", "paths")}
        if "paths" in (params or {}):
            s["paths"] = f"{len(params['paths'])} 本"
        meth = {k: CFG.get(k) for k in ("workers", "accel", "hwdec", "keyframe", "chunk_min")}
        return alog.shorten("設定 " + json.dumps(s, ensure_ascii=False, default=str)
                             + " / 方法 " + json.dumps(meth, ensure_ascii=False, default=str), 800)
    except Exception:  # noqa: BLE001
        return ""


def worker():
    while True:
        # 開始順の先頭のジョブが開始できるようになるまで待つ
        with SLOTS:
            task = None
            while True:
                # 取り消されたジョブ・置き換えられたジョブは待ち行列から外す
                PENDING[:] = [it for it in PENDING
                              if not it[0]["_cancel"] and JOBS.get(it[0]["key"]) is it[0]]
                order = pending_sorted()
                if order and can_start(order[0][0]):
                    break
                task = next_chunk_task()     # 開始できるジョブが無ければ、解析中の動画の区切りを手伝う
                if task:
                    CHUNK_TASKS.remove(task)
                    HELPERS["n"] += 1
                    break
                SLOTS.wait(timeout=1)
            if not task:                     # ジョブを開始(ロックを持ったまま取り出す)
                item = order[0]
                PENDING.remove(item)
                job, params = item
                job["_exclusive"] = (job["kind"] == "bench"
                                     or job["kind"] == "compare" and CFG["compare_workers"] == 1)
                RUNNING_JOBS.append(job)
                SLOTS.notify_all()
        if task:
            try:
                with use_roots(task["job"].get("_roots")):
                    task["run"]()
            finally:
                with SLOTS:
                    HELPERS["n"] -= 1
                    SLOTS.notify_all()
            continue
        try:
            job.update(state="running", progress=0.0, started=time.time(), _thread=threading.get_ident(),
                       _pause0=paused_total())
            if alog.enabled("std"):
                brief = job_brief(job, params)
                alog.write(f"{JOB_KIND_NAME.get(job['kind'], job['kind'])}を開始: {job.get('path') or ''}"
                           + (f"\n{brief}" if brief else ""), "std", "処理")

            def prog(p, job=job):
                if job["_cancel"]:
                    raise Cancelled()
                wait_if_paused(job)
                job["progress"] = round(p, 4)

            _ROOTS.v = job.get("_roots")      # 自分のフォルダを持つジョブ(自動処理)はそのフォルダで(finally で戻す)
            src = video_path(job["path"])
            # 処理中にフォルダが切り替わった場合に備え、開始時のフォルダで固定
            if not job.get("_roots") and job.get("_media") and job["_media"] != CFG["media"]:
                raise Cancelled()
            if job["kind"] == "analyze":
                run_analyze(job, src, job["path"], params, prog)
            elif job["kind"] == "bench":
                run_bench(job, src, params, prog)
            elif job["kind"] == "concat":
                run_concat(job, params, prog)
            elif job["kind"] == "damage":
                run_damage(job, src, job["path"], prog)
            elif job["kind"] == "compare":
                run_analyze(job, src, job["path"], params, prog,
                            dest=compare_path(job["path"], analysis_params(params), method_params(params)))
            else:
                run_export(job, src, job["path"], params, prog)
            job.update(state="done", progress=1.0, phase=None, finished=time.time())
            alog.write(f"{JOB_KIND_NAME.get(job['kind'], job['kind'])}が終わりました({job_elapsed(job)}): {job.get('path') or ''}",
                       "std", "処理")
        except Cancelled:
            job.update(state="cancelled", phase=None, finished=time.time())
            alog.write(f"{JOB_KIND_NAME.get(job['kind'], job['kind'])}を取り消し({job_elapsed(job)}): {job.get('path') or ''}",
                       "std", "処理")
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            job.update(state="error", error=getattr(e, "description", None) or str(e),
                       phase=None, finished=time.time())
            alog.write(f"{JOB_KIND_NAME.get(job['kind'], job['kind'])}が失敗しました({job_elapsed(job)}): {job.get('path') or ''}\n"
                       + traceback.format_exc(), "basic", "エラー")
        finally:
            _ROOTS.v = None
            with SLOTS:
                RUNNING_JOBS.remove(job)
                SLOTS.notify_all()


def set_workers(n: int, save: bool = True, key: str = "workers"):
    """key: "workers"(通常の処理) または "compare_workers"(比較解析)"""
    n = max(1, min(MAX_WORKERS, int(n)))
    with SLOTS:
        CFG[key] = n
        SLOTS.notify_all()
    if save:
        with CONFIG_LOCK:
            conf = read_config()
            conf[key] = n
            write_config(conf)


# ------------------------------------------------------------ folders ----

# ---- 途中で落ちても壊れないように書く(0.9.60) ----
# 書きかけの名前で書き終えてから、一瞬で本来の名前に置き換える(os.replace)。落ちても本来の名前のファイルは
# 前の内容のまま(または無いまま)で、書きかけのファイルだけが残る。残ったものは画面を開いたときに探して、
# ユーザーに確かめてから消す(find_leftovers)
WRITING_SUFFIX = ".writing"            # 解析結果・設定ファイルの書きかけ(<名前>.writing)
EXPORT_PREFIX = ".書きかけ_"            # 書き出しの書きかけ(出力フォルダの .書きかけ_<名前>.mp4)


def write_text_safe(path: Path, text: str):
    tmp = path.with_name(path.name + WRITING_SUFFIX)
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def config_bak() -> Path:
    """1 つ前の正常な設定ファイル(config.json.bak)。"""
    return CONFIG_FILE.with_name(CONFIG_FILE.name + ".bak")


def write_config(conf: dict):
    """設定ファイルを書く。書く前に今の正常な内容を config.json.bak に残す(壊れていたらそちらから読む)。"""
    try:
        json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        shutil.copyfile(CONFIG_FILE, config_bak())
    except Exception:  # noqa: BLE001  無い・壊れている: 残さない
        pass
    if alog.enabled("std"):
        try:
            diff = alog.config_diff(read_config(), conf)
        except Exception:  # noqa: BLE001
            diff = []
    write_text_safe(CONFIG_FILE, json.dumps(conf, ensure_ascii=False, indent=2))
    if alog.enabled("std") and diff:
        alog.write("設定を変更: " + diff[0] + "".join("\n" + d for d in diff[1:]), "std", "設定")


def read_config() -> dict:
    try:
        return json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except Exception:  # noqa: BLE001  壊れている: 1 つ前の正常な内容(config.json.bak)を使う
        try:
            conf = json.loads(config_bak().read_text(encoding="utf-8"))
            print("config.json が壊れていたので、1 つ前の内容(config.json.bak)を使います", file=sys.stderr)
            return conf
        except Exception:  # noqa: BLE001
            return {}


def set_dirs(media: Path, out: "Path | None", save: bool = True):
    """動画フォルダ・出力フォルダを切り替える。out=None なら <動画フォルダ>/trimmed。"""
    media = media.expanduser().resolve()
    if not media.is_dir():
        abort(400, f"フォルダが見つかりません: {media}")
    if any(j["state"] in ACTIVE and not j["_cancel"] and not j.get("_roots") for j in JOBS.values()):
        abort(409, "処理中の予約があるため切り替えできません。先に取り消してください")
    out = out.expanduser().resolve() if out else None
    if out == media:   # 書き出しは元と同じ名前(0.9.67)なので、同じフォルダだと録画を上書きしてしまう
        abort(400, "出力フォルダを動画フォルダと同じにはできません(書き出したファイルが元の録画を上書きしてしまうため)。"
                   "別のフォルダを選ぶか、空欄(動画フォルダの中の trimmed)にしてください")
    CFG.update(media=media, out=out or media / "trimmed", out_custom=bool(out),
               work=media / ".trim_people")
    for d in (CFG["out"], CFG["work"]):
        d.mkdir(parents=True, exist_ok=True)
    for k in [k for k, j in JOBS.items() if not j.get("_roots")]:
        del JOBS[k]
    thumb.cache_clear()
    if save:
        with CONFIG_LOCK:
            conf = read_config()
            recent = [str(media)] + [r for r in conf.get("recent", []) if r != str(media)]
            conf.update(media=str(media), out=str(out) if out else None, recent=recent[:10])
            write_config(conf)


def pick_folder(prompt: str, start: Path) -> "str | None":
    """OS のフォルダ選択ダイアログを出す(macOS / Windows)。キャンセル時は None。"""
    if sys.platform.startswith("win"):
        return pick_folder_windows(prompt, start)
    if sys.platform != "darwin":
        abort(400, "フォルダ選択ダイアログは macOS / Windows のみ対応です。パスを入力してください")
    # 文字列は埋め込まず引数で渡す(日本語や記号を含むパスでも壊れないように)
    script = ('on run argv\n'
              '  tell me to activate\n'
              '  return POSIX path of (choose folder with prompt (item 1 of argv) '
              'default location (POSIX file (item 2 of argv)))\n'
              'end run')
    p = subprocess.run(["osascript", "-e", script, prompt, str(start)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode != 0:
        if "-128" in p.stderr:     # ユーザーがキャンセル
            return None
        print("osascript error:", p.stderr.strip(), file=sys.stderr)
        abort(500, "フォルダ選択ダイアログを開けませんでした: " + p.stderr.strip())
    return p.stdout.strip().rstrip("/") or "/"


def pick_folder_windows(prompt: str, start: Path) -> "str | None":
    """Windows: PowerShell の FolderBrowserDialog を最前面に出す。キャンセル時は None。"""
    # 文字列はスクリプトに埋め込まず環境変数で渡す(日本語や記号を含むパスでも壊れないように)
    script = (
        "[Console]::OutputEncoding = [Text.Encoding]::UTF8\n"
        "Add-Type -AssemblyName System.Windows.Forms\n"
        "$owner = New-Object System.Windows.Forms.Form -Property @{TopMost=$true; ShowInTaskbar=$false}\n"
        "$d = New-Object System.Windows.Forms.FolderBrowserDialog\n"
        "$d.Description = $env:TP_PROMPT\n"
        "$d.SelectedPath = $env:TP_START\n"
        "$d.ShowNewFolderButton = $true\n"
        "if ($d.ShowDialog($owner) -eq 'OK') { Write-Output $d.SelectedPath }\n"
        "$owner.Dispose()\n")
    env = dict(os.environ, TP_PROMPT=prompt, TP_START=str(start))
    p = subprocess.run(["powershell", "-NoProfile", "-STA", "-NonInteractive", "-Command", script],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", env=env,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if p.returncode != 0:
        print("folder dialog error:", p.stderr.strip(), file=sys.stderr)
        abort(500, "フォルダ選択ダイアログを開けませんでした: " + p.stderr.strip())
    return p.stdout.strip() or None


def reveal(path: Path, select: bool):
    """Finder / エクスプローラーでフォルダを開く。select=True ならファイルを選択状態で表示。"""
    if sys.platform == "darwin":
        cmd = ["open", "-R", str(path)] if select else ["open", str(path)]
    elif sys.platform.startswith("win"):
        # explorer は "/select,パス" 全体を引用符で囲まれると解釈できないので、文字列で渡す
        cmd = f'explorer /select,"{path}"' if select else f'explorer "{path}"'
    else:
        cmd = ["xdg-open", str(path.parent if select else path)]
    subprocess.Popen(cmd)


# ------------------------------------------------------------ routes ----

@app.before_request
def csrf_guard():
    # 他のサイトから localhost へ勝手に POST されないよう、独自ヘッダーを必須にする
    # (独自ヘッダー付きのクロスオリジン要求はブラウザが事前確認で止める)
    if request.method == "POST" and request.headers.get("X-TP") != "1":
        abort(403, "不正な要求です")
    if request.method == "POST" and alog.enabled("detail") and not request.path.startswith("/api/log"):
        body = request.get_data(as_text=True)[:300] if request.mimetype == "application/json" else f"({request.mimetype})"
        alog.write(f"POST {request.path} {body}", "detail", "画面")


@app.get("/api/config")
def get_config():
    return jsonify(media=str(CFG["media"]), out=str(CFG["out"]), out_custom=CFG["out_custom"],
                   recent=read_config().get("recent", []), platform=sys.platform,
                   app_dir=str(BASE),     # 停止中の案内(start.bat の場所 = この下の Windows / Mac フォルダ。0.9.175)に使う
                   encoders=tp.hw_encoders(),   # 使える圧縮方式(GPU の種類と形式)
                   home=str(Path.home()), version=VERSION,
                   tour_seen=bool(read_config().get("tour_seen")),   # チュートリアルの「ようこそ」を出したか
                   terms=terms_state(),                              # 利用規約の版と、この PC で同意した版
                   pkg_mismatch=PKG_MISMATCH,                         # requirements.txt と違う部品(0.9.107)
                   **advanced_state())                                # 詳細設定(0.9.136)


def advanced_state() -> dict:
    """詳細設定の今の値と選択肢。classes = 動物・乗り物の種類 [{id, name, cat}]、class_off = 数えない種類の ID。"""
    return {"classes": [{"id": c, "name": tp.CLASS_NAMES.get(c, str(c)), "cat": tp.CLASS_CAT[c]}
                        for c in tp.DETECT_CLASSES if tp.CLASS_CAT[c] in ("a", "v")],
            "class_off": sorted(tp.CLASS_OFF),
            "edit_pin": CFG.get("edit_pin", True),           # 手動で調整した動画は動画ごとの設定で(0.9.192)
            "damage_auto": CFG.get("damage_auto", True),     # 解析のあとに破損チェックも(0.9.214)
            "export_check": CFG.get("export_check", "quick"),   # 高速モードの壊れた所の調べ方(0.9.214)
            "update": update_state(),                        # 新しいバージョンの確認(0.9.204)
            "log": {**alog.STATE, "levels": [list(kv) for kv in alog.LEVEL_NAMES.items()],   # 並び順を保つため [[key, 名前]]
                     "days_choices": list(alog.DAYS_CHOICES)}}


# ------------------------------------------------------------ ログ(0.9.140) ----
# 画面の「ログ」: 環境の要約と最近の記録をまとめた文章を返す。利用者がコピーして作者に送る(どこにも自動では送らない)

def cpu_name() -> str:
    import platform
    try:
        if sys.platform == "darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                  timeout=5).stdout.strip() or platform.machine()
        if sys.platform.startswith("win"):
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:  # noqa: BLE001
        pass
    return platform.processor() or platform.machine()


MAC_OS_NAMES = {11: "Big Sur", 12: "Monterey", 13: "Ventura", 14: "Sonoma", 15: "Sequoia", 26: "Tahoe"}


def os_label() -> str:
    """ログの環境用の OS(0.9.161): 版の数に名前も(例 macOS 26.6.2 Tahoe、Windows 11 Pro 25H2 26200.7462)。"""
    import platform
    if sys.platform == "darwin":
        v = platform.mac_ver()[0]
        try:
            name = MAC_OS_NAMES.get(int(v.split(".")[0]), "")
        except ValueError:
            name = ""
        return f"macOS {v}" + (f" {name}" if name else "")
    if sys.platform.startswith("win"):
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows NT\CurrentVersion") as k:
                def val(n):
                    try:
                        return str(winreg.QueryValueEx(k, n)[0]).strip()
                    except OSError:
                        return ""
                build, ubr = val("CurrentBuildNumber"), val("UBR")
                prod = val("ProductName")
                if build.isdigit() and int(build) >= 22000:      # Windows 11 も ProductName は「Windows 10 …」のまま
                    prod = prod.replace("Windows 10", "Windows 11")
                return " ".join(x for x in (prod, val("DisplayVersion"), build + (f".{ubr}" if ubr else "")) if x)
        except Exception:  # noqa: BLE001
            pass
    return platform.platform()


def machine_label() -> str:
    """ログの環境用の機種(0.9.161): Mac は「MacBook Pro(Mac14,7)」、Windows は BIOS のメーカーと型番。
    製造番号・注文番号などの個体を特定できるものは入れない。分からなければ空。"""
    try:
        if sys.platform == "darwin":
            r = subprocess.run(["system_profiler", "SPHardwareDataType", "-json"], capture_output=True, text=True, timeout=15)
            d = (json.loads(r.stdout or "{}").get("SPHardwareDataType") or [{}])[0]
            name, model = d.get("machine_name", ""), d.get("machine_model", "")
            return f"{name}({model})" if name and model else (name or model)
        if sys.platform.startswith("win"):
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\BIOS") as k:
                def val(n):
                    try:
                        return str(winreg.QueryValueEx(k, n)[0]).strip()
                    except OSError:
                        return ""
                maker, prod = val("SystemManufacturer"), val("SystemProductName")
                junk = ("To be filled by O.E.M.", "System manufacturer", "System Product Name", "Default string")
                return " ".join(x for x in (maker, prod) if x and x not in junk)
    except Exception:  # noqa: BLE001
        pass
    return ""


def cpu_cores() -> str:
    """ログの環境用のコアの数(0.9.161): 「8 コア(高性能 4・高効率 4)」。Apple シリコン以外は種類の内訳なし。"""
    try:
        if sys.platform == "darwin":
            def sc(n):
                r = subprocess.run(["sysctl", "-n", n], capture_output=True, text=True, timeout=5).stdout.strip()
                return int(r) if r.isdigit() else 0
            total, p, e = sc("hw.physicalcpu"), sc("hw.perflevel0.physicalcpu"), sc("hw.perflevel1.physicalcpu")
            if total and p and e:
                return f"{total} コア(高性能 {p}・高効率 {e})"
            return f"{total} コア" if total else ""
        import psutil
        n = psutil.cpu_count(logical=False)
        return f"{n} コア" if n else ""
    except Exception:  # noqa: BLE001
        return ""


def installed_memory() -> int:
    """搭載しているメモリの量(バイト。0.9.155)。Windows は GetPhysicallyInstalledSystemMemory(BIOS の記録)。
    psutil の量は OS が使える分で、内蔵 GPU に取り分けた分などが引かれている。Windows 以外は 0(OS の量と同じなので)。"""
    if not sys.platform.startswith("win"):
        return 0
    import ctypes
    kb = ctypes.c_ulonglong()
    if not ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(kb)):
        return 0
    return kb.value * 1024


def _gib(n) -> str:
    return f"{n / 2**30:.1f}".rstrip("0").rstrip(".") + " GB"


def _dxgi_adapters() -> list:
    """Windows: DXGI(タスクマネージャーと同じ所)で GPU ごとの [名前, 専用メモリ, 共有メモリ](バイト)。
    ソフトウェアの描画(Microsoft Basic Render Driver)は除く。内蔵 GPU の「専用」は BIOS でメインメモリから取り分けた量。"""
    import ctypes
    from ctypes import wintypes

    class LUID(ctypes.Structure):
        _fields_ = [("Low", wintypes.DWORD), ("High", wintypes.LONG)]

    class DESC1(ctypes.Structure):   # DXGI_ADAPTER_DESC1
        _fields_ = [("Description", ctypes.c_wchar * 128), ("VendorId", ctypes.c_uint), ("DeviceId", ctypes.c_uint),
                    ("SubSysId", ctypes.c_uint), ("Revision", ctypes.c_uint), ("DedicatedVideoMemory", ctypes.c_size_t),
                    ("DedicatedSystemMemory", ctypes.c_size_t), ("SharedSystemMemory", ctypes.c_size_t),
                    ("AdapterLuid", LUID), ("Flags", ctypes.c_uint)]

    class GUID(ctypes.Structure):
        _fields_ = [("a", ctypes.c_uint32), ("b", ctypes.c_uint16), ("c", ctypes.c_uint16), ("d", ctypes.c_ubyte * 8)]

    def call(obj, idx, restype, *argtypes):   # COM のメソッドを、仮想関数表の番号で呼ぶ
        fn = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents[idx]
        return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(fn)

    iid = GUID(0x770AAE78, 0xF26F, 0x4DBA, (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87))  # IDXGIFactory1
    fac = ctypes.c_void_p()
    if ctypes.windll.dxgi.CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(fac)) != 0:
        return []
    out = []
    try:
        for i in range(16):
            ad = ctypes.c_void_p()
            if call(fac, 12, ctypes.c_long, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p))(fac, i, ctypes.byref(ad)) != 0:
                break   # EnumAdapters1: これ以上ない
            try:
                d = DESC1()
                if call(ad, 10, ctypes.c_long, ctypes.POINTER(DESC1))(ad, ctypes.byref(d)) == 0 \
                        and not d.Flags & 2 and d.VendorId != 0x1414:   # GetDesc1。2 = ソフトウェア、0x1414 = Microsoft
                    out.append([d.Description, d.DedicatedVideoMemory, d.SharedSystemMemory])
            finally:
                call(ad, 2, ctypes.c_ulong)(ad)   # Release
    finally:
        call(fac, 2, ctypes.c_ulong)(fac)
    return out


def _registry_adapters() -> list:
    """Windows: DXGI が使えないとき、グラフィックスのドライバーがレジストリに書いたメモリの量(専用のみ)。"""
    import winreg
    out = []
    base = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base) as k:
        for i in range(64):
            try:
                sub = winreg.EnumKey(k, i)
            except OSError:
                break
            if not sub.isdigit():
                continue
            try:
                with winreg.OpenKey(k, sub) as s:
                    name = winreg.QueryValueEx(s, "DriverDesc")[0]
                    try:   # 64 ビットの値(新しいドライバー)。無ければ 32 ビットの値(4 GB までしか表せない)
                        size = int(winreg.QueryValueEx(s, "HardwareInformation.qwMemorySize")[0])
                    except OSError:
                        v = winreg.QueryValueEx(s, "HardwareInformation.MemorySize")[0]
                        size = int.from_bytes(v[:4], "little") if isinstance(v, bytes) else int(v)
                    out.append([name, size, None])
            except (OSError, ValueError, TypeError):
                continue
    return out


def gpu_drivers() -> str:
    """ログの環境用(0.9.156): Windows のグラフィックスドライバーの版と日付(レジストリ。ドライバーが書く)。
    GPU で落ちる・遅い・圧縮が選べないなどは、ドライバーの版で決まることが多いので、報告で切り分けに使う。
    外した機器の古い記録が残ることがあるので、DXGI で今ある GPU の名前と合うものだけ(DXGI が使えなければ全部)。
    Mac はドライバーが OS に含まれるので空(OS の版で分かる)。"""
    if not sys.platform.startswith("win"):
        return ""
    import winreg
    try:
        present = {a[0] for a in _dxgi_adapters()}
    except Exception:  # noqa: BLE001
        present = set()
    out = []
    base = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base) as k:
            for i in range(64):
                try:
                    sub = winreg.EnumKey(k, i)
                except OSError:
                    break
                if not sub.isdigit():
                    continue
                try:
                    with winreg.OpenKey(k, sub) as s:
                        def val(n):
                            try:
                                return str(winreg.QueryValueEx(s, n)[0]).strip()
                            except OSError:
                                return ""
                        name, ver = val("DriverDesc"), val("DriverVersion")
                        if not name or not ver or (present and name not in present) or val("ProviderName") == "Microsoft":
                            continue
                        extra = []
                        m, d, y = (val("DriverDate").split("-") + ["", "", ""])[:3]   # 例 11-18-2026
                        if y:
                            extra.append(f"{y}-{m.zfill(2)}-{d.zfill(2)}")
                        if val("RadeonSoftwareVersion"):                                # AMD の配布の版(Adrenalin)
                            extra.append(f"AMD Software {val('RadeonSoftwareVersion')}")
                        out.append(f"{name} {ver}" + (f"({'、'.join(extra)})" if extra else ""))
                except OSError:
                    continue
    except OSError:
        return ""
    return "、".join(dict.fromkeys(out))


def gpu_memory() -> str:
    """ログの環境用(0.9.154): GPU のメモリ(VRAM)の量。分からなければ空。"""
    try:
        if sys.platform.startswith("win"):
            ads = []
            try:
                ads = _dxgi_adapters()
            except Exception:  # noqa: BLE001
                pass
            if not ads:
                ads = _registry_adapters()
            return "、".join(f"{n} 専用 {_gib(d)}" + (f"・共有 {_gib(s)}" if s else "") for n, d, s in ads if d or s)
        if sys.platform == "darwin":
            import platform
            if platform.machine() == "arm64":
                return "Apple シリコン(メインメモリと共有。上の「メモリ」と同じ)"
            r = subprocess.run(["system_profiler", "SPDisplaysDataType", "-json"], capture_output=True, text=True, timeout=15)
            ds = json.loads(r.stdout or "{}").get("SPDisplaysDataType") or []
            return "、".join(f"{d.get('sppci_model', 'GPU')} " + (f"専用 {d['spdisplays_vram']}" if d.get("spdisplays_vram")
                                                                  else f"共有 {d.get('spdisplays_vram_shared', '?')}")
                            for d in ds)
    except Exception:  # noqa: BLE001
        pass
    return ""


def env_summary(browser: str = "") -> str:
    """報告用の環境の要約(フォルダの場所・ファイル名は含めない)。"""
    import platform
    from importlib import metadata
    lines = [f"監視カメラデータ削減 {VERSION}"]
    try:
        lines.append(f"OS: {os_label()}({platform.machine()})")
    except Exception:  # noqa: BLE001
        pass
    mach = machine_label()
    if mach:
        lines.append(f"機種: {mach}")
    mem = ""
    try:
        import psutil
        usable = psutil.virtual_memory().total   # OS が使える量(内蔵 GPU に取り分けた分などを除く)
        mem = f"・メモリ {usable / 2**30:.0f} GB"
        inst = installed_memory()
        if inst and inst - usable >= 2**30:      # 0.9.155: 搭載している量と違えば両方(例 64 GB のうち 16 GB を内蔵 GPU に)
            mem = f"・メモリ 搭載 {inst / 2**30:.0f} GB(OS が使えるのは {usable / 2**30:.0f} GB。残りは内蔵 GPU などに取り分け)"
    except Exception:  # noqa: BLE001
        pass
    cores = cpu_cores()
    lines.append(f"CPU: {cpu_name()}・{cores + '・' if cores else ''}{os.cpu_count()} スレッド{mem}")
    vers = []
    for pkg in ("torch", "ultralytics", "opencv-python", "numpy", "flask", "imageio-ffmpeg", "onnxruntime-directml"):
        try:
            vers.append(f"{pkg} {metadata.version(pkg)}")
        except metadata.PackageNotFoundError:
            pass
    lines.append(f"Python {sys.version.split()[0]}: " + "、".join(vers))
    try:
        lines.append(f"ffmpeg: {tp.ffmpeg_version(tp.find_ffmpeg()) or '動かない'}")
    except Exception as e:  # noqa: BLE001
        lines.append(f"ffmpeg: 見つからない({e})")
    g = GPU_INFO
    lines.append("人物検出の GPU: " + (f"{g['name']}({g.get('backend')})" if g["available"] else f"使えない({g['reason']})"))
    vram = gpu_memory()
    if vram:
        lines.append(f"GPU のメモリ: {vram}")
    drv = gpu_drivers()
    if drv:
        lines.append(f"GPU のドライバー: {drv}")
    try:
        enc = tp.hw_encoders()["gpu"]
        lines.append("書き出しの GPU: " + (f"{enc['label']} {'/'.join(enc['codecs'])}" + ("" if enc.get("quality", True) else "(画質優先は不可)")
                                         if enc else "使えない"))
    except Exception:  # noqa: BLE001
        pass
    lines.append("読み込みの GPU: " + (HWDEC_SUPPORT["label"] if HWDEC_SUPPORT["ok"] else f"使えない({HWDEC_SUPPORT['reason']})"))
    lines.append("解析の方法: " + json.dumps({k: CFG.get(k) for k in ("accel", "hwdec", "keyframe", "chunk_min", "workers", "compare_workers")},
                                            ensure_ascii=False, default=str))
    conf = read_config()
    if conf.get("settings"):   # 実際に使う値(古いモデル名などを読み替えた後。0.9.164。以前は config.json の値をそのまま出し、
        #                          YOLO11 の設定が残る PC では「yolo11s.pt」と出て、YOLO11 で動いているように見えた)
        lines.append("右パネルの値: " + alog.shorten(json.dumps(current_settings(), ensure_ascii=False), 600))
    if tp.CLASS_OFF:
        lines.append("数えない種類: " + "・".join(tp.CLASS_NAMES.get(c, str(c)) for c in sorted(tp.CLASS_OFF)))
    if PKG_MISMATCH:
        lines.append("版の違う部品: " + "、".join(f"{m['name']}(入っている {m['have']}・必要 {m['want']})" for m in PKG_MISMATCH))
    busy = [j for j in JOBS.values() if j.get("state") in ("running", "queued")]
    lines.append(f"処理キュー: 実行中・待機中 {len(busy)} 件")
    if browser:
        lines.append(f"ブラウザ: {browser[:200]}")
    return alog.mask("\n".join(lines))


@app.get("/api/log")
def log_get():
    """ログの画面用。report = コピーして送る文章(環境の要約 + 最近の記録)。"""
    st = alog.STATE
    head = (f"―― 監視カメラデータ削減のログ({time.strftime('%Y-%m-%d %H:%M')}。記録の細かさ: {alog.LEVEL_NAMES[st['level']]}"
            f"・残す期間 {st['days']} 日)――")
    body = alog.read_tail() or "(記録はまだありません)"
    report = f"{head}\n{env_summary(request.args.get('ua', ''))}\n\n―― 記録(新しいものほど上)――\n{body}"
    return jsonify(report=report, size=alog.size(), files=len(alog.files()), **{"log": dict(st)})


@app.post("/api/log/clear")
def log_clear():
    n = alog.clear()
    return jsonify(ok=True, removed=n)


_CLIENT_ERR = {"t": 0.0, "n": 0}


@app.post("/api/log/client")
def log_client():
    """画面のスクリプトのエラーを記録する(1 分に 20 件まで)。body: {msg, src, line, col, stack, page}"""
    b = request.get_json(silent=True) or {}
    now = time.time()
    if now - _CLIENT_ERR["t"] > 60:
        _CLIENT_ERR.update(t=now, n=0)
    _CLIENT_ERR["n"] += 1
    if _CLIENT_ERR["n"] <= 20:
        where = f"{b.get('page', '')} {b.get('src', '')}:{b.get('line', '')}:{b.get('col', '')}".strip()
        alog.write(f"画面のエラー({alog.shorten(str(where), 200)}): {alog.shorten(str(b.get('msg', '')), 500)}"
                   + (f"\n{alog.shorten(str(b.get('stack')), 2000)}" if b.get("stack") else ""), "basic", "エラー")
    return jsonify(ok=True)


@app.post("/api/advanced")
def advanced_route():
    """詳細設定を変える(0.9.136)。body: {class_off: [数えない種類の ID]}。解析し直さずに区間が変わる。"""
    body = request.get_json(silent=True) or {}
    if "class_off" in body:
        if not isinstance(body["class_off"], list):
            abort(400, "class_off はリストで指定してください")
        save_conf("class_off", tp.set_class_off(body["class_off"]))
        thumb.cache_clear()           # 枠を描いた小さな画像も描き直す
    if "edit_pin" in body:            # 手動で調整した動画を動画ごとの設定で(0.9.192)。False で 0.9.191 までの仕組み
        CFG["edit_pin"] = bool(body["edit_pin"])
        save_conf("edit_pin", CFG["edit_pin"])        # 変えたことは write_config がログに書く
    if "damage_auto" in body:         # 解析のあとに破損チェックもするか(0.9.214)
        CFG["damage_auto"] = bool(body["damage_auto"])
        save_conf("damage_auto", CFG["damage_auto"])
    if "export_check" in body:        # 高速モードの書き出しの壊れた所の調べ方(0.9.214): quick / full
        if body["export_check"] not in EXPORT_CHECKS:
            abort(400, "export_check は quick / full で指定してください")
        CFG["export_check"] = body["export_check"]
        save_conf("export_check", CFG["export_check"])
    if "update_check" in body:        # 新しいバージョンの確認(0.9.204): off / day / week / month
        if body["update_check"] not in UPDATE_EVERY:
            abort(400, "update_check は off / day / week / month で指定してください")
        CFG["update_check"] = body["update_check"]
        save_conf("update_check", CFG["update_check"])
        UPDATE_WAKE.set()             # 期限が来ていれば、すぐ確かめる
    if isinstance(body.get("log"), dict):   # ログ(0.9.140): {on, level, days}
        lg = body["log"]
        was_on = alog.STATE["on"]
        if was_on and lg.get("on") is False:
            alog.write("ログの記録をオフにしました(ここから先は書きません)", "basic", "記録")
        st = alog.configure(lg.get("on"), lg.get("level"), lg.get("days"))
        with CONFIG_LOCK:
            conf = read_config()
            conf.update(log_on=st["on"], log_level=st["level"], log_days=st["days"])
            write_config(conf)
        if st["on"] and not was_on:
            alog.write("ログの記録をオンにしました", "basic", "記録")
    return jsonify(ok=True, **advanced_state())


def terms_version() -> int:
    """利用規約(static/terms.html の data-version)の版。読めなければ 1。"""
    try:
        m = re.search(r'id="terms" data-version="(\d+)"', (BASE / "static" / "terms.html").read_text(encoding="utf-8"))
        return int(m.group(1)) if m else 1
    except OSError:
        return 1


def _machine_id() -> str:
    """OS が持っている PC ごとの ID(Windows: レジストリの MachineGuid、Mac: IOPlatformUUID、Linux: machine-id)。
    読めなければ PC の名前。利用規約の同意を PC ごとにするために使う(元の値は保存しない。env_mark())"""
    try:
        if sys.platform.startswith("win"):
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography", 0,
                                winreg.KEY_READ | winreg.KEY_WOW64_64KEY) as k:
                return str(winreg.QueryValueEx(k, "MachineGuid")[0])
        if sys.platform == "darwin":
            out = subprocess.run(["ioreg", "-rd1", "-c", "IOPlatformExpertDevice"], capture_output=True,
                                 text=True, timeout=5).stdout
            m = re.search(r'"IOPlatformUUID" = "([^"]+)"', out)
            if m:
                return m.group(1)
        for f in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
            if Path(f).is_file():
                return Path(f).read_text().strip()
    except Exception:  # noqa: BLE001
        pass
    import platform
    return "host:" + platform.node()


@lru_cache(maxsize=1)
def env_mark() -> str:
    """利用規約の同意に一緒に記録する「この PC・このユーザー」の印(0.9.50)。PC の ID と OS のユーザー名から作った
    ハッシュ値(元に戻せない)。ツールのフォルダごと別の PC にコピーしたとき・別のユーザーで使ったときに変わり、
    もう一度同意を求める。メモリの増設・OS やブラウザの更新・フォルダの移動では変わらない"""
    import getpass
    import hashlib
    try:
        user = getpass.getuser()
    except Exception:  # noqa: BLE001
        user = ""
    return hashlib.sha256(f"trim-people-terms|{_machine_id()}|{user}".encode()).hexdigest()[:16]


def terms_state() -> dict:
    """利用規約の状態。need = 同意を求めるか、reason = 求める理由
    (new: まだ同意していない / version: 規約の版が上がった / env: 同意した PC・ユーザーと違う)"""
    t = read_config().get("terms") or {}
    cur, agreed = terms_version(), int(t.get("agreed") or 0)
    # 印の無い記録(0.9.49 で同意したもの)は、どの PC か分からないので初めての同意として扱う(「環境が変わった」とは出さない)
    reason = ("new" if not agreed or not t.get("env") else
              "env" if t.get("env") != env_mark() else
              "version" if agreed < cur else "")
    return {"current": cur, "agreed": agreed, "agreed_at": t.get("agreed_at"), "need": bool(reason), "reason": reason}


@app.post("/api/terms")
def terms_agree():
    """利用規約に同意した(0.9.49)。{"version": 同意した版} を、この PC・ユーザーの印(env_mark、0.9.50)と一緒に
    config.json に覚える(同じ PC・ユーザーならブラウザが変わっても聞き直さない。規約の版が上がった・
    別の PC やユーザーになったときは、画面がもう一度同意を求める)。"""
    v = (request.get_json(silent=True) or {}).get("version")
    if v != terms_version():
        abort(400, "利用規約の版が違います。画面を読み込み直してください")
    save_conf("terms", {"agreed": v, "agreed_at": round(time.time()), "env": env_mark()})
    return jsonify(terms_state())


@app.get("/terms")
def terms_page():
    """利用規約(画面左上の「利用規約」・マニュアルから。初回は本番画面で同意を求める)。"""
    return send_file(BASE / "static" / "terms.html")


@app.post("/api/tour_seen")
def tour_seen():
    """チュートリアルの「ようこそ」を出したことを config.json に覚える(0.9.48)。以前はブラウザ(localStorage)だけに
    覚えていたので、別のブラウザ・別のアドレス(localhost と 127.0.0.1)・閲覧データの消去のあとはまた出た"""
    save_conf("tour_seen", True)
    return jsonify(ok=True)


@app.post("/api/config")
def post_config():
    body = request.get_json(silent=True) or {}
    media = (body.get("media") or "").strip()
    if not media:
        abort(400, "動画フォルダを指定してください")
    out = (body.get("out") or "").strip()
    set_dirs(Path(media), Path(out) if out else None)
    return get_config()


@app.post("/api/pick")
def pick():
    body = request.get_json(silent=True) or {}
    which = body.get("which", "media")
    start = CFG["out"] if which in ("out", "auto_out") else CFG["media"]
    if body.get("start") and Path(str(body["start"])).expanduser().is_dir():
        start = Path(str(body["start"])).expanduser()
    prompt = {"out": "出力フォルダを選択", "auto_media": "自動処理で監視するフォルダを選択",
              "auto_out": "自動処理の出力フォルダを選択"}.get(which, "動画フォルダを選択")
    return jsonify(path=pick_folder(prompt, start if start.exists() else Path.home()))


@app.post("/api/reveal")
def reveal_route():
    """body: {target: media|folder|file|out|output, path: 相対パス}"""
    body = request.get_json(silent=True) or {}
    target, rel = body.get("target"), body.get("path", "")
    if target == "media":
        reveal(CFG["media"], False)
    elif target == "folder":
        reveal(folder_path(rel), False)
    elif target == "file":
        reveal(video_path(rel), True)
    elif target == "out":
        reveal(CFG["out"], False)
    elif target == "output":
        p = CFG["out"] / rel
        if not _inside(p, CFG["out"]) or not p.exists():
            abort(404, "出力ファイルが見つかりません")
        reveal(p, True)
    else:
        abort(400, "target が不正です")
    return jsonify(ok=True)


@app.get("/")
def index():
    return send_file(BASE / "static" / "index.html")


@app.get("/sw.js")
def service_worker():
    """サーバー停止中でも画面を出すための Service Worker(static/sw.js)。
    サイト全体を受け持たせるため / 直下で配信する。"""
    r = send_file(BASE / "static" / "sw.js", mimetype="application/javascript")
    r.headers["Cache-Control"] = "no-cache"
    return r


@app.get("/api/tree")
def tree():
    return jsonify(build_tree(CFG["media"]))


@app.get("/api/tree/progress")
def tree_progress():
    """動画の一覧を作っている最中なら、その進み具合(0.9.178。フォルダの切り替えで画面に出す)。
    いくつか同時に作っているときは、いちばん新しく始めたもの"""
    if not TREE_SCANS:
        return jsonify(running=False)
    sc = TREE_SCANS[-1]
    return jsonify(running=True, dirs=sc.n_dirs, files=sc.n_files, sec=round(time.time() - sc.t0, 1))


@app.get("/api/file/<path:rel>")
def file_route(rel):
    return jsonify(file_info(video_path(rel)))


@app.post("/api/upload")
def upload():
    dest = folder_path(request.form.get("folder", ""))
    saved = []
    for f in request.files.getlist("files"):
        name = Path(f.filename or "").name
        if not name or Path(name).suffix.lower() not in tp.VIDEO_EXTS:
            continue
        f.save(dest / name)
        saved.append(rel_of(dest / name))
    return jsonify(saved)


@app.get("/media/<path:rel>")
def media(rel):
    return send_file(video_path(rel), conditional=True)


@app.get("/output/<path:rel>")
def output(rel):
    p = CFG["out"] / rel
    if not _inside(p, CFG["out"]) or not p.is_file():
        abort(404)
    return send_file(p, conditional=True)


@app.post("/api/analyze/<path:rel>")
def analyze(rel):
    video_path(rel)
    enqueue("analyze", rel, request.get_json(silent=True) or {})
    return jsonify(ok=True)


@app.post("/api/export/<path:rel>")
def export(rel):
    video_path(rel)
    enqueue("export", rel, request.get_json(silent=True) or {})
    return jsonify(ok=True)


@app.post("/api/batch")
def batch():
    """フォルダ以下の動画をまとめて予約。
    body: {kind: analyze|export, folder: 相対パス, force: bool, analyze: {...}, trim: {...}, copy: bool}
    """
    body = request.get_json(silent=True) or {}
    kind = body.get("kind")
    if kind not in ("analyze", "export", "damage"):
        abort(400, "kind が不正です")
    force = bool(body.get("force"))
    params = {k: body.get(k) for k in ("analyze", "trim", "copy", "enc", "export_preset")}
    conf = read_config()
    rules = read_rules(conf)
    added = skipped_done = skipped_busy = pinned = 0
    for p in iter_videos(folder_path(body.get("folder", ""))):
        rel = rel_of(p)
        done = (det_ok(rel) if kind == "analyze" else out_path(rel).exists() if kind == "export"
                else damage_summary(rel, p) is not None)
        if done and not force:
            skipped_done += 1
        elif kind == "damage":
            if enqueue("damage", rel, {}, strict=False, key="damage:" + rel):
                added += 1
            else:
                skipped_busy += 1
        elif enqueue(kind, rel, params_for(rel, params, rules, conf) if rules["enabled"] else params, strict=False):
            added += 1
            pinned += kind == "export" and bool(pinned_trim(rel))
        else:
            skipped_busy += 1
    return jsonify(added=added, skipped_done=skipped_done, skipped_busy=skipped_busy, pinned=pinned)


@app.post("/api/enqueue")
def enqueue_many():
    """チェックした動画をまとめて予約(済みのものもやり直す)。
    body: {kind: analyze|export, paths: [...], analyze: {...}, trim: {...}, copy: bool}
    """
    body = request.get_json(silent=True) or {}
    kind = body.get("kind")
    if kind not in ("analyze", "export", "damage"):
        abort(400, "kind が不正です")
    params = {k: body.get(k) for k in ("analyze", "trim", "copy", "enc", "export_preset")}
    conf = read_config()
    rules = read_rules(conf)
    added = busy = missing = pinned = 0
    for rel in body.get("paths") or []:
        p = CFG["media"] / rel
        if not _inside(p, CFG["media"]) or not p.is_file():
            missing += 1
        elif kind == "damage":           # 破損チェックは解析・書き出しと別の予約(同じ動画でも並べられる)
            if enqueue("damage", rel, {}, strict=False, key="damage:" + rel):
                added += 1
            else:
                busy += 1
        elif enqueue(kind, rel, params_for(rel, params, rules, conf) if rules["enabled"] else params, strict=False):
            added += 1
            pinned += kind == "export" and bool(pinned_trim(rel))   # 動画ごとの設定で書き出す本数(0.9.192)
        else:
            busy += 1
    return jsonify(added=added, skipped_busy=busy, missing=missing, pinned=pinned)


@app.post("/api/detections/delete")
def detections_delete():
    """選んだ動画の解析結果のファイルを消す(0.9.122、ユーザー指定「書き出したら用済みの人もいる」)。
    body: {paths: [相対パス]}。消すのは本番の解析結果(.trim_people/<相対パス>.json)・比較画面の解析結果
    (.trim_people/compare/<相対パス>/)・破損チェックの結果(.trim_people/damage/<相対パス>.json。0.9.123、ユーザー指定)。
    元の録画・書き出したファイル・手動の調整は残す。消したあと中身が空になったフォルダ(.trim_people の中の
    フォルダ分け、.trim_people そのものも)は片付ける(0.9.123、ユーザー指定)。
    解析・書き出し・比較の予約中・実行中の動画は消さない(使っている最中のため。破損チェックの予約中も)。
    戻り値: {deleted: 消した本数, bytes: 消した大きさ, busy: 使用中で飛ばした本数, none: 消すものが無かった本数}"""
    body = request.get_json(silent=True) or {}
    with LOCK:
        active = {j.get("path") for j in JOBS.values()
                  if j["state"] in ACTIVE and j.get("kind") in ("analyze", "export", "compare", "bench", "concat", "damage")}
        active |= {p for j in JOBS.values() if j["state"] in ACTIVE and j.get("kind") == "concat"
                   for p in ((j.get("_params") or {}).get("paths") or [])}
    work = root("work")
    deleted = nbytes = busy = none = 0
    dirs = set()
    for rel in body.get("paths") or []:
        rel = str(rel)
        if not _inside(CFG["media"] / rel, CFG["media"]):
            continue
        if rel in active:
            busy += 1
            continue
        found = False
        for t in (det_path(rel), damage_path(rel)):
            try:
                n = t.stat().st_size
                t.unlink()
                nbytes += n
                found = True
                dirs.add(t.parent)
            except FileNotFoundError:
                pass
        cmp_dir = work / "compare" / rel
        if cmp_dir.is_dir() and _inside(cmp_dir, work):
            nbytes += sum(f.stat().st_size for f in cmp_dir.rglob("*") if f.is_file())
            shutil.rmtree(cmp_dir, ignore_errors=True)
            found = True
            dirs.add(cmp_dir.parent)
        if found:
            deleted += 1
        else:
            none += 1
    # 空になったフォルダを、.trim_people まで上へたどって片付ける(中に何か残っているフォルダはそのまま)
    for d in sorted(dirs, key=lambda x: len(x.parts), reverse=True):
        while _inside(d, work):
            try:
                d.rmdir()                  # 空のときだけ消える
            except OSError:
                break
            if d.resolve() == work.resolve():
                break
            d = d.parent
    return jsonify(deleted=deleted, bytes=nbytes, busy=busy, none=none)


@app.post("/api/bench")
def bench_route():
    """選んだ動画で速さを測る(処理キューに入れ、他の処理と重ねずに実行)。body: {path, analyze: {...}}"""
    body = request.get_json(silent=True) or {}
    rel = str(body.get("path") or "")
    p = CFG["media"] / rel
    if not rel or not _inside(p, CFG["media"]) or not p.is_file():
        abort(404, "動画が見つかりません")
    enqueue("bench", rel, {"analyze": body.get("analyze") or {}}, key="bench:" + rel)
    return jsonify(ok=True)


_OUT_FREE = {"t": 0.0, "dir": None, "v": None}
_MEDIA_FREE = {"t": 0.0, "dir": None, "v": None}


def out_free() -> "dict | None":
    """出力フォルダのドライブの空き容量(画面の上に「残り ○ GiB」と出す。0.9.95)。"""
    return drive_free(CFG["out"], _OUT_FREE)


def media_free() -> "dict | None":
    """動画フォルダのドライブの空き容量(0.9.96)。"""
    return drive_free(CFG["media"], _MEDIA_FREE)


def drive_free(d, cache: dict, wait: bool = False) -> "dict | None":
    """フォルダ d のドライブの空き容量 {free, total}(前に測った値)。5 秒より古ければ、裏のスレッドで測り直す。
    NAS が止まっているとドライブへの問い合わせが数十秒返らないことがあるので、画面への応答(/api/queue)は
    待たせない(0.9.96)。フォルダを切り替えた直後・初めては None(次の読み込みで出る)。wait=True は測り終わるまで待つ(テスト用)。
    フォルダがまだ無ければ、あるところまで親をたどる。読めなければ None。測るのは C:・Z: で 1 回 0.03 ミリ秒ほど"""
    now = time.time()
    if cache["dir"] != d:
        cache.update(dir=d, v=None, t=0.0)
    if now - cache["t"] >= 5 and not cache.get("busy"):
        cache.update(busy=True, t=now)

        def measure():
            p, v = Path(d), None
            try:
                while not p.exists() and p.parent != p:
                    p = p.parent
                u = shutil.disk_usage(p)
                v = {"free": u.free, "total": u.total}
            except OSError:
                v = None
            finally:
                if cache["dir"] == d:
                    cache.update(v=v, t=time.time())
                cache["busy"] = False
        th = threading.Thread(target=measure, daemon=True, name="drive_free")
        th.start()
        if wait:
            th.join()
    return cache["v"]


@app.get("/api/queue")
def queue_route():
    jobs, approx, unknown, running, waiting, dmg = [], False, 0, [], [], []
    with SLOTS:   # 待機中のジョブの開始順
        pos = {id(it[0]): n for n, it in enumerate(pending_sorted(), 1)}
    order = sorted(JOBS.values(), key=lambda j: (pos.get(id(j), 0), j["id"]))
    for j in order:
        pj = public_job(j)
        if j.get("_media") != CFG["media"]:
            pj["folder"] = str(j["_media"])     # 画面で選んでいるのと別のフォルダの録画(自動処理)
        if id(j) in pos:
            pj["pos"] = pos[id(j)]
        if j["state"] in ACTIVE:
            try:
                eta, a = job_eta(j)
            except Exception:  # noqa: BLE001  見積もり失敗で一覧を壊さない
                eta, a = None, True
            pj.update(eta=eta, eta_approx=a)
            if eta is None:
                unknown += 1
            else:
                (waiting if j["state"] == "queued" else running).append(eta)
                approx = approx or a
                if j["kind"] == "damage":
                    dmg.append(eta)
        jobs.append(pj)
    # 並行処理を考えた全体の残り時間: 実行中の残りを「レーン」とし、待機中のジョブを
    # 空きの早いレーンから順に割り当てて、最後に終わるレーンの時刻を全体の残りとする
    lanes = running + [0.0] * max(0, CFG["workers"] - len(running))
    for w in waiting:
        lanes.sort()
        lanes[0] += w
    total = max(lanes) if (running or waiting) else 0.0
    if dmg:   # 破損チェックは同時処理の数によらず DAMAGE_LANES 本ずつしか進まない(0.9.219)
        total = max(total, sum(dmg) / DAMAGE_LANES, max(dmg))
    return jsonify(jobs=jobs, workers=CFG["workers"], compare_workers=CFG["compare_workers"], out_free=out_free(), media_free=media_free(),
                   export_first=CFG["export_first"], max_workers=MAX_WORKERS,
                   accel=CFG["accel"], gpu=GPU_INFO, hwdec=CFG["hwdec"], hwdec_support=HWDEC_SUPPORT, can_restart=CAN_RESTART,
                   paused=PAUSE["on"],
                   chunk_min=CFG["chunk_min"], keyframe=CFG["keyframe"], stale=code_stamp() > STARTED_STAMP + 1, boot=BOOT_ID,
                   method=production_method(),
                   eta={"remaining": total, "approx": approx, "unknown": unknown})


@app.post("/api/pause")
def pause_route():
    """処理キュー全体の一時停止 / 再開。body: {paused: bool}"""
    body = request.get_json(silent=True) or {}
    set_paused(bool(body.get("paused")))
    return jsonify(paused=PAUSE["on"])


@app.post("/api/workers")
def workers_route():
    """同時に処理する本数を変える(1〜MAX_WORKERS)。実行中の処理はそのまま続く。"""
    body = request.get_json(silent=True) or {}
    try:
        for key in ("workers", "compare_workers"):
            if key in body:
                set_workers(int(body[key]), key=key)
    except (TypeError, ValueError):
        abort(400, "本数が不正です")
    if "export_first" in body:
        set_export_first(bool(body["export_first"]))
    if "accel" in body:
        set_accel(str(body["accel"]))
    if "hwdec" in body:
        set_hwdec(body["hwdec"])
    if "keyframe" in body:
        CFG["keyframe"] = bool(body["keyframe"])
        save_conf("keyframe", CFG["keyframe"])
    if "chunk_min" in body:
        try:
            CFG["chunk_min"] = max(0, min(60, int(body["chunk_min"])))
        except (TypeError, ValueError):
            abort(400, "分割の長さが不正です")
        save_conf("chunk_min", CFG["chunk_min"])
    return jsonify(workers=CFG["workers"], compare_workers=CFG["compare_workers"],
                   export_first=CFG["export_first"], accel=CFG["accel"], hwdec=CFG["hwdec"],
                   keyframe=bool(CFG["keyframe"]),   # 画面はこれが無いと「サーバーが古い」と表示する
                   chunk_min=CFG["chunk_min"])


def code_stamp() -> float:
    """プログラムのファイルの最終更新時刻。起動後に変わっていれば「再起動が必要です」(画面右上)。"""
    files = [BASE / "app.py", BASE / "trim_people.py"]
    return max((f.stat().st_mtime for f in files if f.exists()), default=0.0)


STARTED_STAMP = code_stamp()
BOOT_ID = f"{os.getpid()}-{time.time():.0f}"   # サーバーを起動するたびに変わる(画面が入れ替わりに気づくため)

RESTART_CODE = 3                     # この終了コードで終わると start.bat / start.command が起動し直す
CAN_RESTART = os.environ.get("TP_LAUNCHER") == "1"   # start.bat / start.command から起動したか


def pkg_mismatch(req_path: Path = BASE / "requirements.txt") -> "list[dict]":
    """入っている部品の版が requirements.txt と違うもの [{name, want, have}](have が None は入っていない)。
    git pull や zip の差し替えのあと、setup.bat を実行し直すまで古いままのため、画面と環境チェックで知らせる(0.9.107)。
    自動ではダウンロードしない(知らないうちに始まると会社の PC などで困る)。この PC に関係ない行(sys_platform)は見ない"""
    from importlib import metadata
    try:
        from packaging.requirements import Requirement
    except ImportError:
        return []
    out = []
    try:
        lines = req_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    for line in lines:
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        try:
            r = Requirement(line)
        except Exception:  # noqa: BLE001
            continue
        if r.marker is not None and not r.marker.evaluate():
            continue
        pins = [s.version for s in r.specifier if s.operator == "=="]
        if not pins:
            continue
        try:
            have = metadata.version(r.name)
        except metadata.PackageNotFoundError:
            have = None
        if have != pins[0]:
            out.append({"name": r.name, "want": pins[0], "have": have})
    return out


PKG_MISMATCH = pkg_mismatch()   # 起動したときに 1 回(setup.bat をし直したら再起動で消える)


@app.post("/api/restart")
def restart_route():
    """サーバーを再起動する(start.bat / start.command から起動した場合のみ)。
    実行中・待機中のジョブがあるときは断る(再起動すると取り消されるため)。"""
    if not CAN_RESTART:
        log_event("再起動を求められたが断った: start.bat / start.command から起動していない")
        abort(400, "Windows フォルダの start.bat(Mac は Mac フォルダの start.command)から起動したときだけ、画面から再起動できます")
    with LOCK:
        busy = [j for j in JOBS.values() if j["state"] in ACTIVE]
    if busy:
        log_event(f"再起動を求められたが断った: 処理キューに実行中・待機中のジョブが {len(busy)} 件("
                  + "、".join(f"{j.get('kind', '?')} {j['state']} {j.get('path', '')}" for j in busy[:5])
                  + (" ほか" if len(busy) > 5 else "") + ")")
        abort(409, f"処理キューに実行中・待機中のジョブが {len(busy)} 件あります。終わってから(または取り消してから)再起動してください")
    log_event(f"画面から再起動を求められました。終了コード {RESTART_CODE} で終わり、起動ファイルが起動し直します")
    print("\n画面から再起動を求められました。起動し直します…", flush=True)
    threading.Timer(0.5, lambda: os._exit(RESTART_CODE)).start()   # 応答を返してから終了
    return jsonify(ok=True)


GPU_INFO: dict = {"available": False, "backend": "", "name": "", "reason": ""}


def set_accel(v: str, save: bool = True):
    """人物検出に使う装置(cpu / gpu)。次に始まる解析から使われる(実行中の解析はそのまま)。"""
    if v == "gpu" and not GPU_INFO["available"]:
        if save:
            abort(400, "GPU は使えません: " + GPU_INFO["reason"])
        v = "cpu"
    CFG["accel"] = "gpu" if v == "gpu" else "cpu"
    if save:
        save_conf("accel", CFG["accel"])


def set_hwdec(on, save: bool = True):
    """動画の解読にも GPU を使うか。次に始まる解析から使われる。この PC で使えなければいつも off。"""
    CFG["hwdec"] = hwdec_mode(on) if HWDEC_SUPPORT["ok"] else "off"
    if save:
        save_conf("hwdec", CFG["hwdec"])


def save_conf(key: str, value):
    with CONFIG_LOCK:
        conf = read_config()
        conf[key] = value
        write_config(conf)


def set_export_first(on: bool, save: bool = True):
    with SLOTS:
        CFG["export_first"] = on
        SLOTS.notify_all()
    if save:
        with CONFIG_LOCK:
            conf = read_config()
            conf["export_first"] = on
            write_config(conf)


@app.post("/api/queue/front")
def queue_front():
    """待機中のジョブを待ち行列の先頭に移動する(書き出し優先よりも先)。body: {key}"""
    key = (request.get_json(silent=True) or {}).get("key")
    with SLOTS:
        j = JOBS.get(key)
        if not j or j["state"] != "queued":
            abort(404, "待機中のジョブではありません")
        j["_order"] = min((it[0]["_order"] for it in PENDING), default=0) - 1
        j["_front"] = True
        SLOTS.notify_all()
    return jsonify(ok=True)


@app.post("/api/cancel")
def cancel():
    """body: {paths: [...]} または {all: true}。実行中のジョブも中断する。"""
    body = request.get_json(silent=True) or {}
    targets = JOBS.keys() if body.get("all") else body.get("paths", [])
    n = 0
    for rel in list(targets):
        j = JOBS.get(rel)
        if j and j["state"] in ACTIVE:
            j["_cancel"] = True
            if j["state"] == "queued":
                j.update(state="cancelled", finished=time.time())
            elif PAUSE["on"] and j.get("_thread"):
                # 一時停止で止めている ffmpeg を動かし、進み具合の報告で取り消しに気づかせる(その後 ffmpeg は止める)
                _suspend(tp.list_procs(j["_thread"]), False)
            n += 1
    if PAUSE["on"] and body.get("all"):
        _suspend(tp.list_procs(), False)
    with SLOTS:
        SLOTS.notify_all()
    return jsonify(cancelled=n)


# ------------------------------------------------------------ 本番設定 ----

DEFAULT_SETTINGS = {"model": "yolo26s.pt",   # 0.9.77 から YOLO26 の標準(以前は yolo11n)。0.9.89 から YOLO11 は選べない
                    "interval": 0.5, "imgsz": 640, "conf": 0.4,
                    "conf_a": 0.4, "conf_v": 0.4,   # 動物・乗り物のしきい値(conf は人。無い設定では conf と同じにする)
                    "minbox": 0.0, "padb": 2.0, "pada": 2.0, "gap": 3.0, "minseg": 0.0,
                    "copy": False,
                    "targets": "p",      # 検出対象: p=人 a=動物 v=乗り物
                    "motion": "off",     # 動き検出: off / or(検出対象または動き) / only(動きのみ)
                    "mthr": 0.02,        # 動きとみなす変化量(画面の割合)
                    "roi": [],           # 検出する範囲(0〜1。四角 [x1, y1, x2, y2] か多角形 [[x, y], ...])。空なら画面全体
                    "roi_pt": "center",  # 範囲に入るかを枠のどこで判断するか: center(中心)/ foot(足元。0.9.71)
                    "roi_ex": [],        # 無視する範囲(0.9.84。形は roi と同じ)。この中にまるごと入る枠は数えない
                    "still_v": False,    # 止まっている乗り物を無視(0.9.188。trim_people.still_boxes)
                    # 再エンコード(標準モード)の書き出し。trim_people.encode_args() を参照
                    "enc_codec": "h264",     # h264 / h265
                    "enc_mode": "crf",       # crf(画質優先)/ vbr(平均ビットレート)/ cbr(固定ビットレート)
                    "crf": 23,               # 画質(小さいほど高画質)
                    "bitrate": 3000,         # kbps(vbr / cbr)
                    "enc_speed": "veryfast",  # 圧縮の速さ
                    "enc_hw": "cpu",          # 圧縮に使う装置: cpu / gpu
                    "enc_height": 0,          # 解像度(高さ)。0 = 元のまま / 1080 / 720(元より小さいときだけ縮小)
                    "gap_mode": "cut",        # 人がいない部分: cut(カット)/ fast(早送りで残す。早送りの部分は無音)
                    "tl_speed": 20,           # 早送りの倍率(標準モード)。trim_people.TL_SPEED_RANGE の範囲
                    "tl_key": 1,              # 高速モードの早送り: キーフレームを何枚に 1 枚残すか。trim_people.TL_KEY_RANGE の範囲
                    "audio_br": 64,           # 音声のビットレート kbps(0 = 音声なし。高速モードでも使う)
                    "exists": "overwrite"}    # 同名の書き出しファイルがあるとき: overwrite(上書き)/ rename(名前を変えて保存)           # 音声のビットレート kbps(0 = 音声なし。高速モードでも使う)


ROI_MAX, ROI_MAX_PTS = 8, 32   # 範囲の数・多角形の角の数の上限


def _clean_poly(r) -> "list | None":
    """多角形 [[x, y], ...] をそろえる(0〜1 に収める・続けて同じ点は 1 つに)。3 点未満・面積がほぼ 0 なら None。"""
    pts = []
    for q in r[:ROI_MAX_PTS]:
        if not isinstance(q, (list, tuple)) or len(q) < 2:
            return None
        try:
            x, y = (round(min(1.0, max(0.0, float(a))), 4) for a in q[:2])
        except (TypeError, ValueError):
            return None
        if not pts or pts[-1] != [x, y]:
            pts.append([x, y])
    if len(pts) > 1 and pts[0] == pts[-1]:
        pts.pop()
    area = abs(sum(pts[i - 1][0] * pts[i][1] - pts[i][0] * pts[i - 1][1] for i in range(len(pts)))) / 2
    return pts if len(pts) >= 3 and area >= 0.0001 else None


def clean_roi_pt(v) -> str:
    return v if v in ("center", "foot") else "center"


def clean_roi(v) -> list:
    """検出する範囲をそろえる(最大 ROI_MAX 個)。四角 [x1, y1, x2, y2] は 0〜1 に収めて左上・右下の順に、
    多角形 [[x, y], ...](0.9.71)は _clean_poly。小さすぎる・不正な範囲は捨てる。"""
    out = []
    for r in v if isinstance(v, list) else []:
        if isinstance(r, list) and r and isinstance(r[0], (list, tuple)):
            poly = _clean_poly(r)
            if poly:
                out.append(poly)
            continue
        try:
            x1, y1, x2, y2 = (min(1.0, max(0.0, float(a))) for a in r[:4])
        except (TypeError, ValueError):
            continue
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        if x2 - x1 >= 0.01 and y2 - y1 >= 0.01:
            out.append([round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)])
    return out[:ROI_MAX]


def coerce_setting(k: str, v):
    """設定値の型をそろえる(不正な値は既定値)。"""
    if k == "targets":
        return "".join(c for c in "pav" if c in str(v))
    if k in ("roi", "roi_ex"):
        return clean_roi(v)
    if k == "roi_pt":
        return clean_roi_pt(v)
    if k == "motion":
        return v if v in ("off", "or", "only") else "off"
    if k == "enc_codec":
        return v if v in ("h264", "h265", "av1") else "h264"
    if k == "enc_hw":
        return v if v in ("cpu", "gpu") else "cpu"
    if k == "exists":
        return v if v in ("overwrite", "rename") else "overwrite"
    if k == "gap_mode":
        return v if v in tp.GAP_MODES else "cut"
    if k == "tl_speed":
        return tp.tl_value(v, tp.TL_SPEED_RANGE, 20)
    if k == "tl_key":
        return tp.tl_value(v, tp.TL_KEY_RANGE, 1)
    if k == "enc_height":
        return int(v) if str(v).isdigit() and int(v) in tp.ENC_HEIGHTS else 0
    if k == "audio_br":
        return int(v) if str(v).isdigit() and int(v) in tp.AUDIO_RATES else 64
    if k == "enc_mode":
        return v if v in ("crf", "vbr", "cbr") else "crf"
    if k == "enc_speed":
        return v if v in tp.ENC_SPEEDS else "veryfast"
    if k == "model":
        return clean_model(v)
    if k in ("copy", "still_v"):
        return bool(v)
    if k in ("imgsz", "crf", "bitrate"):
        return int(float(v))
    return float(v)


def fill_cat_conf(src: dict, s: dict) -> dict:
    """動物・乗り物のしきい値が無い(以前の)設定では、人のしきい値(conf)と同じにする(結果が変わらないように)。"""
    for k in ("conf_a", "conf_v"):
        if k in s and k not in (src or {}):
            s[k] = s["conf"]
    return s


def current_settings() -> dict:
    s = dict(DEFAULT_SETTINGS)
    saved = read_config().get("settings") or {}
    s.update({k: v for k, v in saved.items() if k in DEFAULT_SETTINGS})
    s["model"] = clean_model(s["model"])      # 以前の YOLO11 の設定は YOLO26 に(0.9.89)
    return fill_cat_conf(saved, s)


@app.get("/api/settings")
def get_settings():
    # saved=False: まだ一度も保存されていない(ブラウザ側の値を初回保存してもらう)
    return jsonify(current_settings() | {"saved": "settings" in read_config()})


@app.post("/api/settings")
def post_settings():
    body = request.get_json(silent=True) or {}
    s = current_settings()
    for k, v in body.items():
        if k in DEFAULT_SETTINGS:
            s[k] = coerce_setting(k, v)
    with CONFIG_LOCK:
        conf = read_config()
        conf["settings"] = s
        write_config(conf)
    return jsonify(s)


# ------------------------------------------------------------ 名前付きの設定 ----
# 設定を名前を付けて保存しておき、選ぶと本番の設定(右パネル)に読み込む。2 種類ある:
#   解析の設定(analysis): 解析の設定と残す区間の調整   config.json の "presets"、選んだ名前 "preset"
#   書き出しの設定(export): 高速モード・圧縮・音声     config.json の "export_presets"、選んだ名前 "export_preset"
# (以前の名前付きの設定は解析の設定として扱い、中の書き出しの値は使わない)

ANALYSIS_KEYS = ("model", "interval", "imgsz", "conf", "conf_a", "conf_v", "minbox", "padb", "pada", "gap", "minseg",
                 "targets", "motion", "mthr", "roi", "roi_pt", "roi_ex", "still_v")
EXPORT_KEYS = ("copy", "enc_hw", "enc_codec", "enc_mode", "crf", "bitrate", "enc_speed", "enc_height", "audio_br", "exists",
               "gap_mode", "tl_speed", "tl_key")
PRESET_STORE = {"analysis": ("presets", "preset", ANALYSIS_KEYS),
                "export": ("export_presets", "export_preset", EXPORT_KEYS)}


def clean_settings(body: dict, keys=None) -> dict:
    """設定項目(keys。無ければすべて)だけを型をそろえて取り出す(足りないものは既定値)。"""
    keys = keys or tuple(DEFAULT_SETTINGS)
    s = {k: DEFAULT_SETTINGS[k] for k in keys}
    for k, v in (body or {}).items():
        if k in s:
            s[k] = coerce_setting(k, v)
    return fill_cat_conf(body, s)


def preset_kind(v) -> str:
    return v if v in PRESET_STORE else "analysis"


def load_presets(conf: dict, kind: str) -> dict:
    store_key, _, keys = PRESET_STORE[kind]
    out = {}
    for n, st in (conf.get(store_key) or {}).items():
        p = {k: v for k, v in (st or {}).items() if k in keys}
        if kind == "analysis" and "conf" in p:     # 以前の設定: 動物・乗り物のしきい値は人と同じ
            p = {"conf_a": p["conf"], "conf_v": p["conf"], **p}
        if kind == "analysis" and p:               # 0.9.70 までの設定: 範囲は枠の中心で判断していた
            p.setdefault("roi_pt", "center")
            p.setdefault("roi_ex", [])             # 0.9.83 までの設定: 無視する範囲は無し
            p.setdefault("still_v", False)         # 0.9.187 までの設定: 止まっている乗り物も数える
        if "model" in p:                           # 0.9.88 までの設定: YOLO11 は YOLO26 に
            p["model"] = clean_model(p["model"])
        out[n] = p
    return out


@app.get("/api/presets")
def get_presets():
    kind = preset_kind(request.args.get("kind"))
    conf = read_config()
    return jsonify(presets=load_presets(conf, kind), current=conf.get(PRESET_STORE[kind][1]), kind=kind)


@app.post("/api/presets")
def post_presets():
    """body: {kind: analysis|export, action: save|delete|select, name, settings?, select?}
    save: 名前を付けて保存(同じ名前は上書き) / delete: 削除 / select: 選んだ名前を覚える(null で名前なし)"""
    body = request.get_json(silent=True) or {}
    kind = preset_kind(body.get("kind"))
    store_key, cur_key, keys = PRESET_STORE[kind]
    action, name = body.get("action"), body.get("name")
    if name is not None:
        name = str(name).strip()[:40]
        if not name and action != "select":
            abort(400, "名前を入力してください")
    with CONFIG_LOCK:
        conf = read_config()
        presets = conf.get(store_key) or {}
        if action == "save":
            presets[name] = clean_settings(body.get("settings"), keys)
            if body.get("select", True):      # 比較画面からの保存は、本番で選んでいる設定を変えない
                conf[cur_key] = name
        elif action == "delete":
            presets.pop(name, None)
            if conf.get(cur_key) == name:
                conf[cur_key] = None
        elif action == "select":
            if name and name not in presets:
                abort(404, f"設定「{name}」はありません")
            conf[cur_key] = name or None
        else:
            abort(400, "action が不正です")
        conf[store_key] = presets
        write_config(conf)
    return jsonify(presets=load_presets(conf, kind), current=conf.get(cur_key), kind=kind)


# ------------------------------------------------------------ 設定適用のルール ----
# ファイル名(フォルダ名を含む相対パス)に指定の文字が入っていたら、その名前付きの設定を使う。
# config.json の "rules": {"enabled": bool,
#   "analysis": {"default": 名前 or null, "rules": [{"match": 文字, "preset": 名前}, ...]},
#   "export":   {...同じ形...}}
# 上から順に調べて最初に当てはまったもの。当てはまらなければ default、default が null なら
# 予約したときの右パネルの値を使う。大文字・小文字は区別しない

def read_rules(conf: "dict | None" = None) -> dict:
    r = (conf or read_config()).get("rules") or {}
    out = {"enabled": bool(r.get("enabled"))}
    for kind in ("analysis", "export"):
        k = r.get(kind) or {}
        out[kind] = {"default": k.get("default") or None,
                     "rules": [{"match": str(x.get("match", "")), "preset": x.get("preset")}
                               for x in (k.get("rules") or []) if str(x.get("match", "")).strip() and x.get("preset")]}
    return out


def match_preset(rules: dict, kind: str, rel: str) -> "str | None":
    """この動画に使う名前付きの設定の名前(無ければ None = 右パネルの値)。"""
    name = rel.lower()
    for r in rules[kind]["rules"]:
        if r["match"].strip().lower() in name:
            return r["preset"]
    return rules[kind]["default"]


def params_for(rel: str, params: dict, rules: dict, conf: dict) -> dict:
    """ルールで選んだ設定で、予約の値(analyze / trim / copy / enc)を置き換える。"""
    out = dict(params)
    an = match_preset(rules, "analysis", rel)
    ap = load_presets(conf, "analysis").get(an) if an else None
    if ap:
        out["analyze"] = {"model": ap["model"], "interval": ap["interval"], "imgsz": ap["imgsz"], "preset": an}
        out["trim"] = {k: ap[k] for k in ("conf", "conf_a", "conf_v", "minbox", "padb", "pada", "gap", "minseg",
                                          "targets", "motion", "mthr")}
        # 検出する範囲も名前付きの設定のものを使う(0.9.70 までは渡しておらず、ルールで選んだ設定でも画面全体になっていた)
        out["trim"]["roi"] = ap.get("roi", [])
        out["trim"]["roi_pt"] = ap.get("roi_pt", "center")
        out["trim"]["roi_ex"] = ap.get("roi_ex", [])
        out["trim"]["still_v"] = ap.get("still_v", False)
    ex = match_preset(rules, "export", rel)
    ep = load_presets(conf, "export").get(ex) if ex else None
    if ep:
        out["copy"] = ep["copy"]
        out["enc"] = {"codec": ep["enc_codec"], "mode": ep["enc_mode"], "crf": ep["crf"], "bitrate": ep["bitrate"],
                      "speed": ep["enc_speed"], "hw": ep["enc_hw"], "audio": ep["audio_br"],
                      "height": ep.get("enc_height", 0), "gap": ep.get("gap_mode", "cut"),
                      "tl": ep.get("tl_speed", 20), "tl_key": ep.get("tl_key", 1)}
        out["export_preset"] = ex
    return out


@app.get("/api/rules")
def get_rules():
    return jsonify(read_rules())


@app.post("/api/rules")
def post_rules():
    """ルール全体を置き換える。body は read_rules() と同じ形。"""
    body = request.get_json(silent=True) or {}
    with CONFIG_LOCK:
        conf = read_config()
        conf["rules"] = read_rules({"rules": body})
        write_config(conf)
    return jsonify(conf["rules"])


# ------------------------------------------------------------ 動作環境のチェック ----

@app.get("/api/health")
def health():
    """必要なソフト・部品が入っているか。items: [{group, name, status: ok|info|warn|ng, detail}]
    info = お知らせ(その PC では正常なこと。全体の ⚠ には数えない)"""
    from importlib import metadata
    items = []

    def add(group, name, status, detail=""):
        items.append({"group": group, "name": name, "status": status, "detail": detail})

    py_ok = (3, 12) <= sys.version_info[:2] <= (3, 14)   # 確かめた版は 3.12〜3.14(0.9.144)
    import platform
    intel_mac = sys.platform == "darwin" and platform.machine() == "x86_64"   # Intel の Mac は 3.12 だけ
    note = ""
    if not py_ok:
        note = "(確かめた版は 3.12〜3.14 です。Windows フォルダの setup.bat(Mac は Mac フォルダの setup.command)は、それ以外の版では準備しません)"
    elif sys.version_info[:2] < (3, 14) and not intel_mac:
        # 0.9.151: おすすめは 3.14(0.9.150)。このままでも動くので ok のまま、切り替え方を添える
        note = "(このままで動きます。おすすめは 3.14 です。切り替えるには 3.14 を入れ、ツールを止めて .venv フォルダを削除し、setup をもう一度。マニュアルの「動作を確かめた PC」)"
    add("基本", "Python", "ok" if py_ok else "warn", sys.version.split()[0] + note)
    try:
        ff = tp.find_ffmpeg()
        ver = tp.ffmpeg_version(ff)
        if not ver:
            add("基本", "ffmpeg(動画の書き出し)", "ng", f"動きません({ff})")
        elif tp.ffmpeg_version_ok(ver):
            add("基本", "ffmpeg(動画の書き出し)", "ok", f"{ver}({ff})。確認済みの版は {tp.FFMPEG_VERIFIED} 系")
        else:
            # 確認済みの版と違う(古い imageio-ffmpeg・TP_FFMPEG で別の版を指定・PATH の別の ffmpeg しか無い など。0.9.107)
            add("基本", "ffmpeg(動画の書き出し)", "warn",
                f"{ver}({ff})。確認済みの版は {tp.FFMPEG_VERIFIED} 系です。書き出しの結果が変わることがあります"
                + ("(環境変数 TP_FFMPEG で指定されています)" if os.environ.get("TP_FFMPEG") else
                   "(Windows フォルダの setup.bat(Mac は Mac フォルダの setup.command)をもう一度実行してください)"))
    except Exception as e:  # noqa: BLE001
        add("基本", "ffmpeg(動画の書き出し)", "ng", f"見つかりません: {e}")
    for m in PKG_MISMATCH:   # requirements.txt と違う部品(0.9.107)
        add("基本", f"部品の版({m['name']})", "warn",
            f"入っているのは {m['have'] or 'なし'}、必要なのは {m['want']}。Windows フォルダの stop.bat でサーバーを止めてから setup.bat をもう一度"
            "実行し、start.bat で起動してください(Mac は Mac フォルダの stop.command で止めてから setup.command、start.command で起動)")
    pkgs = [("flask", "画面(サーバー)", True), ("ultralytics", "人物検出(YOLO)", True), ("torch", "人物検出の土台(PyTorch)", True),
            ("opencv-python", "動画の読み込み(OpenCV)", True), ("numpy", "計算", True),
            ("imageio-ffmpeg", "ffmpeg の同梱版", True), ("psutil", "停止・状態の確認", True)]
    if sys.platform.startswith("win"):
        pkgs += [("onnxruntime-directml", "GPU での人物検出(DirectML)", False), ("onnx", "GPU 用のモデル変換", False)]
    for pkg, label, required in pkgs:
        try:
            add("部品", f"{label}", "ok", f"{pkg} {metadata.version(pkg)}")
        except metadata.PackageNotFoundError:
            add("部品", f"{label}", "ng" if required else "warn",
                f"{pkg} が入っていません(Windows フォルダの setup.bat(Mac は Mac フォルダの setup.command)をもう一度実行してください)" if required
                else f"{pkg} が入っていません(GPU を使わないなら不要。使うなら Windows フォルダの setup.bat を再実行)")
    # 入っていても読み込めないことがある(Windows の共通部品 = Visual C++ 再頒布可能パッケージが無い PC など)。
    # 別のプロセスで実際に読み込んで確かめる(並行に。数秒〜十数秒)
    mods = [("torch", "人物検出の土台(PyTorch)"), ("cv2", "動画の読み込み(OpenCV)"), ("ultralytics", "人物検出(YOLO)")]
    if sys.platform.startswith("win"):
        mods.append(("onnxruntime", "GPU での人物検出(DirectML)"))
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(len(mods)) as ex:
        errs = list(ex.map(lambda m: tp.import_check(m[0]), mods))
    for (mod, label), err in zip(mods, errs):
        if err is None:
            add("読み込み", label, "ok", f"{mod} を読み込めました")
        else:
            gpu_only = mod == "onnxruntime"
            add("読み込み", label, "warn" if gpu_only and "No module named" in err else "ng",
                f"{mod} を読み込めません: {err[:200]}" + tp.vcredist_hint(err))
    for m in MODELS_USABLE:
        ok = (BASE / m).exists()
        add("モデル", f"{MODEL_NAME.get(m, m)}({m.replace('.pt', '')})", "ok" if ok else "info",   # 使うときに自動で入るので注意ではない
            "あり" if ok else "未ダウンロード(初めて使うときに自動でダウンロード。ネット接続が必要)")
    g = GPU_INFO
    add("GPU", "人物検出に GPU", "ok" if g["available"] else "warn",
        f"{g['name']}({ {'dml': 'DirectML', 'cuda': 'CUDA', 'mps': 'Apple MPS'}.get(g.get('backend'), '') })" if g["available"]
        else f"使えません(CPU で検出します): {g['reason']}")
    enc = tp.hw_encoders()
    gpu = enc["gpu"]
    add("GPU", "書き出しの圧縮に GPU", "ok" if gpu else "warn",
        f"{gpu['label']}: {' / '.join(c.upper().replace('H26', 'H.26') for c in gpu['codecs'])}"
        + ("" if gpu.get("quality", True) else "(画質優先は使えないため CPU で圧縮。平均・固定ビットレートは GPU)") if gpu
        else "使えません(CPU で圧縮します)")
    hs = HWDEC_SUPPORT
    add("GPU", "動画の読み込みに GPU", "ok" if hs["ok"] else "info" if sys.platform == "darwin" else "warn",   # Mac ではどの機種でも使えない(正常)
        hs["label"] if hs["ok"] else f"使えません(CPU で読み込みます): {hs['reason']}")
    for label, path in (("動画フォルダ", CFG["media"]), ("出力フォルダ", CFG["out"])):
        try:
            free = shutil.disk_usage(path).free / 1e9
            add("フォルダ", label, "ok" if free >= 10 else "warn",
                f"{path}(空き {free:.0f} GB{'。残りが少なくなっています' if free < 10 else ''})")
        except Exception as e:  # noqa: BLE001
            add("フォルダ", label, "ng", f"{path} を開けません: {e}")
    worst = "ng" if any(i["status"] == "ng" for i in items) else "warn" if any(i["status"] == "warn" for i in items) else "ok"
    return jsonify(items=items, status=worst)


# ------------------------------------------------------------ 設定のエクスポート / インポート ----
# 設定をファイル(JSON)に書き出して、別の PC や後で読み込めるようにする。
# フォルダの場所・速度の記録など PC ごとに違うものは含めない。
EXPORT_PARTS = {
    "analysis_presets": ("presets",),            # 名前付きの解析の設定
    "export_presets": ("export_presets",),       # 名前付きの書き出しの設定
    "rules": ("rules",),                         # 設定適用のルール
    "current": ("settings", "preset", "export_preset"),   # 右パネルの今の値と選んでいる名前
    "method": ("accel", "keyframe", "hwdec", "chunk_min", "workers", "compare_workers", "export_first"),  # 解析の方法・同時処理数
    "advanced": ("class_off", "edit_pin", "damage_auto", "export_check", "update_check", "log_on", "log_level", "log_days"),   # 詳細設定(数えない種類 0.9.136・動画ごとの設定 0.9.192・ログ 0.9.140)
}


@app.get("/api/settings/export")
def settings_export():
    conf = read_config()
    data = {"app": "trim-people", "format": 1, "exported_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    for keys in EXPORT_PARTS.values():
        for k in keys:
            if k in conf:
                data[k] = conf[k]
    r = app.response_class(json.dumps(data, ensure_ascii=False, indent=2), mimetype="application/json")
    r.headers["Content-Disposition"] = f'attachment; filename="trim-people-settings-{time.strftime("%Y%m%d-%H%M")}.json"'
    return r


@app.post("/api/settings/import")
def settings_import():
    """body: {data: エクスポートした JSON, parts: [EXPORT_PARTS のキー], replace: bool}
    名前付きの設定は、replace=False なら追加(同じ名前は上書き)、True なら置き換え。それ以外は置き換え。
    解析の方法は、この PC で GPU が使えなければ CPU にする。"""
    body = request.get_json(silent=True) or {}
    data = body.get("data") or {}
    if not isinstance(data, dict) or data.get("app") != "trim-people":
        abort(400, "監視カメラデータ削減の設定ファイルではありません")
    parts = [p for p in (body.get("parts") or []) if p in EXPORT_PARTS]
    replace = bool(body.get("replace"))
    done = []
    with CONFIG_LOCK:
        conf = read_config()
        for part in parts:
            if part in ("analysis_presets", "export_presets"):
                key = EXPORT_PARTS[part][0]
                kind = "analysis" if part == "analysis_presets" else "export"
                incoming = {str(n)[:40]: clean_settings(v, PRESET_STORE[kind][2])
                            for n, v in (data.get(key) or {}).items() if isinstance(v, dict)}
                conf[key] = incoming if replace else {**(conf.get(key) or {}), **incoming}
                done.append(f"{'解析' if kind == 'analysis' else '書き出し'}の設定 {len(incoming)} 件")
            elif part == "rules" and "rules" in data:
                conf["rules"] = read_rules({"rules": data["rules"]})
                done.append("設定適用のルール")
            elif part == "current":
                if isinstance(data.get("settings"), dict):
                    conf["settings"] = clean_settings({**current_settings(), **data["settings"]})
                for k in ("preset", "export_preset"):
                    if k in data:
                        conf[k] = data[k]
                done.append("右パネルの値")
            elif part == "method":
                for k in EXPORT_PARTS["method"]:
                    if k in data:
                        conf[k] = data[k]
                if conf.get("accel") == "gpu" and not GPU_INFO["available"]:
                    conf["accel"] = "cpu"
                done.append("解析の方法・同時処理数")
            elif part == "advanced":
                if isinstance(data.get("class_off"), list):
                    conf["class_off"] = tp.set_class_off(data["class_off"])
                    thumb.cache_clear()
                if isinstance(data.get("edit_pin"), bool):
                    conf["edit_pin"] = CFG["edit_pin"] = data["edit_pin"]
                if isinstance(data.get("damage_auto"), bool):
                    conf["damage_auto"] = CFG["damage_auto"] = data["damage_auto"]
                if data.get("export_check") in EXPORT_CHECKS:
                    conf["export_check"] = CFG["export_check"] = data["export_check"]
                if data.get("update_check") in UPDATE_EVERY:
                    conf["update_check"] = CFG["update_check"] = data["update_check"]
                if any(k in data for k in ("log_on", "log_level", "log_days")):
                    st = alog.configure(data.get("log_on"), data.get("log_level"), data.get("log_days"))
                    conf.update(log_on=st["on"], log_level=st["level"], log_days=st["days"])
                done.append("詳細設定")
        write_config(conf)
    # 解析の方法・同時処理数は動いているサーバーにもすぐ反映
    if "method" in parts:
        set_accel(conf.get("accel", CFG["accel"]), save=False)
        set_hwdec(conf.get("hwdec", CFG["hwdec"]), save=False)
        CFG["keyframe"] = bool(conf.get("keyframe", CFG["keyframe"]))
        CFG["chunk_min"] = int(conf.get("chunk_min", CFG["chunk_min"]))
        set_workers(conf.get("workers", CFG["workers"]), save=False)
        set_workers(conf.get("compare_workers", CFG["compare_workers"]), save=False, key="compare_workers")
        set_export_first(bool(conf.get("export_first", CFG["export_first"])), save=False)
    return jsonify(ok=True, done=done)


# ------------------------------------------------------------ 設定の比較 ----

def compare_source(rel: str, a: dict, m: "dict | None" = None):
    """この解析設定(と方法)の結果がどこにあるか: ("production"|"compare"|None, パス)"""
    det = load_det(rel)
    if det and same_analysis(det, a, m):
        return "production", det_path(rel)
    cp = compare_path(rel, a, m)
    return ("compare", cp) if cp.exists() else (None, cp)


def compare_job_key(rel: str, a: dict, m: "dict | None" = None) -> str:
    return f"compare:{rel}:{compare_path(rel, a, m).name}"


@app.post("/api/compare/status")
def compare_status():
    """body: {path, patterns: [{analyze: {...}}, ...]} → 各パターンの解析状況"""
    body = request.get_json(silent=True) or {}
    rel = body.get("path", "")
    video_path(rel)
    out = []
    for p in body.get("patterns") or []:
        a, m = analysis_params(p), method_params(p)
        src, path = compare_source(rel, a, m)
        mtime = path.stat().st_mtime if src else None   # 再解析で結果が変わったら取り直す目印
        j = JOBS.get(compare_job_key(rel, a, m))
        pj = JOBS.get(rel)   # 本番の解析中なら、そちらの進み具合を見せる
        if src == "production" and pj and pj["state"] in ACTIVE and pj["kind"] in ("analyze", "export"):
            j = pj
        out.append({"source": src, "mtime": mtime, "job": public_job(j) if j else None})
    return jsonify(out)


@app.post("/api/compare/run")
def compare_run():
    """未解析のパターンだけ比較解析を予約(force なら再解析)。"""
    body = request.get_json(silent=True) or {}
    rel = body.get("path", "")
    video_path(rel)
    added = 0
    for p in body.get("patterns") or []:
        a, m = analysis_params(p), method_params(p)
        src, _ = compare_source(rel, a, m)
        if src and not body.get("force"):
            continue
        pa = dict(a, method=m) if m else a
        if src == "production":
            # 本番と同じ解析設定・方法 → 本番の解析をやり直す(結果は本番に入る)
            ok = enqueue("analyze", rel, {"analyze": pa}, strict=False)
        else:
            ok = enqueue("compare", rel, {"analyze": pa}, strict=False, key=compare_job_key(rel, a, m))
        added += ok
    return jsonify(added=added)


@app.post("/api/compare/result")
def compare_result():
    body = request.get_json(silent=True) or {}
    rel = body.get("path", "")
    video_path(rel)
    src, p = compare_source(rel, analysis_params(body), method_params(body))
    if not src:
        abort(404, "未解析です")
    det = json.loads(p.read_text(encoding="utf-8"))
    det["source"] = src
    return jsonify(det)


@app.post("/api/compare/adopt")
def compare_adopt():
    """比較用の解析結果を、この動画の本番の解析結果にする(元の本番結果は比較用に退避)。"""
    body = request.get_json(silent=True) or {}
    rel = body.get("path", "")
    video_path(rel)
    a = analysis_params(body)
    src, p = compare_source(rel, a, method_params(body))
    if src == "production":
        return jsonify(ok=True, note="すでに本番の解析結果です")
    if not src:
        abort(404, "この設定の解析結果がありません")
    old = load_det(rel)
    if old:   # 今の本番結果を捨てずに比較用として残す
        oa = {"model": old.get("model", "yolo11n.pt"), "imgsz": int(old.get("imgsz", 640)),
              "interval": float(old["interval"])}
        bp = compare_path(rel, oa, det_method(old))
        bp.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(det_path(rel), bp)
    dp = det_path(rel)
    dp.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(p, dp)
    thumb.cache_clear()
    return jsonify(ok=True)


@app.get("/compare")
def compare_page():
    return send_file(BASE / "static" / "compare.html")


@app.get("/manual")
def manual_page():
    """使い方マニュアル(画面上部の「📖 マニュアル」)。"""
    return send_file(BASE / "static" / "manual.html")


def parse_changes(text: str) -> list[dict]:
    """CHANGES.md の「変更の記録(新しい順)」を読み、[{ver, date, where, summary, detail}, ...] にする(新しい順)。
    1 行が 1 件: 「- 2026-12-01(Mac)【0.9.45】: 内容」。バージョンの無い古い記録(0.9.1 より前)は ver が空。
    summary は内容の最初の文(「。」まで)、detail は内容の全文"""
    out, on = [], False
    for line in text.splitlines():
        if line.startswith("## "):
            on = line.startswith("## 変更の記録")
            continue
        if not on or not line.startswith("- "):
            continue
        m = re.match(r"- (\d{4}-\d{2}-\d{2})(?:\(([^)]*)\))?(?:【([^】]*)】)?: ?(.*)", line)
        if not m:
            continue
        date, where, ver, body = m.groups()
        cut, depth = -1, 0                      # かっこの外の最初の「。」で区切る(かっこの中の「。」では切らない)
        for i, ch in enumerate(body):
            depth += 1 if ch in "(（「" else -1 if ch in ")）」" else 0
            if ch == "。" and depth <= 0:
                cut = i
                break
        summary = body[:cut + 1] if 0 <= cut < len(body) - 1 else body
        out.append({"ver": ver or "", "date": date, "where": where or "", "summary": summary, "detail": body})
    return out


def parse_changelog(text: str) -> list[dict]:
    """公開用の CHANGELOG.md を読み、公開した版ごとに [{ver, date, title, summary, items, detail}, ...] にする(書いてある順 = 新しい順)。
    見出し「## 1.0.12(2027-01-10)」が 1 件(前に公開した版からの変更をまとめたもの。PUBLISH.md「バージョンと変更履歴」)。
    番号の無い見出し(「## 次の公開版(未定)」)は ver が空で title だけ。summary は見出しの下の文、items は箇条書き"""
    out, cur = [], None
    for line in text.splitlines():
        if line.startswith("## "):
            title = line[3:].strip()
            m = re.match(r"(\d+\.\d+\.\d+)\s*(?:[(（](\d{4}-\d{2}-\d{2})[)）])?", title)
            cur = {"ver": m.group(1) if m else "", "date": (m.group(2) or "") if m else "", "where": "", "title": title,
                   "summary": "", "items": []}
            out.append(cur)
        elif cur is not None and line.startswith("- "):
            cur["items"].append(line[2:].strip())
        elif cur is not None and line.strip() and not line.startswith("#"):
            cur["summary"] = (cur["summary"] + " " + line.strip()).strip()
    for e in out:
        e["detail"] = "\n".join(e["items"])
    return out


def load_changes(base: Path) -> tuple[str, list[dict]]:
    """変更履歴の中身。開発用(CHANGES.md がある)は細かな版ごと、公開版(CHANGES.md は入れず CHANGELOG.md だけ)は
    公開した版ごとのまとめ(0.9.133、ユーザー判断「公開用は細かいバージョンをまとめての表示でいい」)"""
    for name, kind, parse in (("CHANGES.md", "dev", parse_changes), ("CHANGELOG.md", "public", parse_changelog)):
        try:
            return kind, parse((base / name).read_text(encoding="utf-8"))
        except OSError:
            continue
    return "none", []


@app.get("/api/changes")
def changes_api():
    """変更履歴(画面左上のバージョンのボタン → /changes)。"""
    kind, entries = load_changes(BASE)
    return jsonify({"version": VERSION, "kind": kind, "entries": entries})


def ver_tuple(v: str) -> tuple:
    """バージョンの文字("0.9.189"。「0.9.184〜0.9.185」なら最後の番号)を比べられる形に。読めなければ ()"""
    found = re.findall(r"\d+(?:\.\d+)+", str(v or ""))
    return tuple(int(x) for x in found[-1].split(".")) if found else ()


# ---- 新しいバージョンの確認(0.9.204、ユーザー指定) ----
# 知らせてページを開くだけで、プログラムの入れ替えはしない。版の番号(VERSION)を読むだけで、こちらの情報は送らない。
# Git で入れた PC は、そのリポジトリの origin を git で読む(非公開の開発用もその PC のログインで読める)。
# ZIP で入れた PC は公開用のリポジトリの VERSION を読む
UPDATE_REPO = "tkcob1985/trim-people"
UPDATE_EVERY = {"off": 0, "day": 86400, "week": 7 * 86400, "month": 30 * 86400}
UPDATE_DEFAULT = "week"
UPDATE_RETRY = 6 * 3600            # 確かめられなかったとき、次に試すまで(秒)
UPDATE_LAST = {"at": 0.0, "latest": "", "tried": 0.0, "error": ""}   # at・latest は config.json の "update_last" にも残す
UPDATE_LOCK = threading.Lock()
UPDATE_WAKE = threading.Event()


def run_git(*args: str) -> str:
    """このツールのフォルダで git を動かす。ログインの窓や入力待ちは出さない。"""
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="never")
    r = subprocess.run(["git", "-C", str(BASE), *args], capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=40, env=env, stdin=subprocess.DEVNULL,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if r.returncode:
        raise RuntimeError(f"git {args[0]} に失敗しました")   # git の文にはアドレスが入ることがあるので出さない
    return r.stdout.strip()


@lru_cache(maxsize=1)
def update_source() -> tuple:
    """(リポジトリ "持ち主/名前", git で読むか)"""
    if (BASE / ".git").exists():
        try:
            m = re.search(r"github\.com[:/]([\w.-]+/[\w.-]+?)(?:\.git)?/?$", run_git("remote", "get-url", "origin"))
            if m:
                return m.group(1), True
        except Exception:  # noqa: BLE001  git が無いなど: 公開用を見る
            pass
    return UPDATE_REPO, False


def fetch_latest() -> str:
    """配っている最新のバージョン。読めなければ例外。"""
    repo, use_git = update_source()
    if use_git:
        # 専用の名前で受け取る(手元のブランチ・ファイルは変えない)
        run_git("fetch", "--quiet", "--no-tags", "origin", "+refs/heads/main:refs/trim-people/latest")
        text = run_git("show", "refs/trim-people/latest:VERSION")
    else:
        import urllib.request
        with urllib.request.urlopen(f"https://raw.githubusercontent.com/{repo}/main/VERSION", timeout=15) as r:
            text = r.read(100).decode("utf-8", "replace")
    text = text.strip()
    if not re.fullmatch(r"\d+(\.\d+){1,3}", text):
        raise RuntimeError("バージョンの番号を読めませんでした")
    return text


def check_update() -> bool:
    """最新のバージョンを確かめて覚える。確かめられたら True。"""
    with UPDATE_LOCK:
        UPDATE_LAST["tried"] = time.time()
        try:
            latest = fetch_latest()
        except Exception as e:  # noqa: BLE001  つながらない・まだ公開されていないなど
            UPDATE_LAST["error"] = "確認できませんでした(インターネットにつながっていないか、配布先を開けません)"
            alog.write(f"新しいバージョンを確認できませんでした: {type(e).__name__}: {alog.shorten(str(e), 200)}", "std", "更新")
            return False
        UPDATE_LAST.update(at=time.time(), latest=latest, error="")
        save_conf("update_last", {"at": round(UPDATE_LAST["at"]), "latest": latest})
        return True


def installed_version() -> str:
    """フォルダにある版(更新したあと再起動するまでは、動いている VERSION より新しい)。"""
    try:
        return (BASE / "VERSION").read_text(encoding="utf-8").strip()
    except OSError:
        return VERSION


def update_state() -> dict:
    """画面に出す値。available = フォルダにある版より新しい版があるか(「しない」のときは知らせない)。"""
    repo, use_git = update_source()
    every = CFG.get("update_check", UPDATE_DEFAULT)
    latest = UPDATE_LAST["latest"]
    return {"every": every, "latest": latest, "at": UPDATE_LAST["at"], "error": UPDATE_LAST["error"], "git": use_git,
            "available": every != "off" and bool(latest) and ver_tuple(latest) > ver_tuple(installed_version()),
            "newer": bool(latest) and ver_tuple(latest) > ver_tuple(installed_version()),
            "next": update_next(time.time()), "url": f"https://github.com/{repo}"}


def update_next(now: float) -> float:
    """次に確かめる予定の時刻(今より前なら、もう時期が来ている)。「しない」なら 0。"""
    every = UPDATE_EVERY.get(CFG.get("update_check", UPDATE_DEFAULT), 0)
    if not every:
        return 0.0
    at, tried = UPDATE_LAST["at"], UPDATE_LAST["tried"]
    due = at + every if 0 <= now - at else now           # 時計が戻っていたときは確かめ直す
    if UPDATE_LAST["error"] and 0 <= now - tried:        # 失敗したあとは間をあける
        due = max(due, tried + UPDATE_RETRY)
    return due


def update_due(now: float) -> bool:
    return 0 < update_next(now) <= now


def update_loop():
    """起動の少しあとと、そのあと 10 分ごとに、確かめる時期が来ているかを見る。"""
    UPDATE_WAKE.wait(5)
    while True:
        UPDATE_WAKE.clear()
        try:
            if update_due(time.time()):
                check_update()
        except Exception as e:  # noqa: BLE001  見回りは止めない
            alog.write(f"新しいバージョンの確認でエラー: {type(e).__name__}: {e}", "basic", "更新")
        UPDATE_WAKE.wait(600)


@app.get("/api/update")
def update_api():
    return jsonify(update_state())


@app.post("/api/update/check")
def update_check_api():
    """詳細設定の「今すぐ確認」。「しない」のときも、押したときだけは確かめる。"""
    ok = check_update()
    return jsonify(ok=ok, **update_state())


WHATSNEW_MAX = 40   # 新しい版の変更点に出す件数の上限(それより多い分は「ほか ○ 件」で変更履歴へ)


@app.get("/api/whatsnew")
def whatsnew_api():
    """前に画面を開いたときから版が変わっていれば、その間の変更点(0.9.190、ユーザー指定)。画面を開いたときに
    プレビューの場所に出す。前に見た版は config.json の "seen_version"(PC ごと)。初めての PC(記録が無い)は
    出さない(「ようこそ」とチュートリアルがあるため)。開発版は CHANGES.md の細かな版ごと、公開版は CHANGELOG.md の
    公開した版ごとのまとめ(load_changes)"""
    prev = read_config().get("seen_version")
    out = {"version": VERSION, "prev": prev, "kind": "none", "entries": [], "more": 0}
    cur, old = ver_tuple(VERSION), ver_tuple(prev)
    if not prev or not cur or not old or cur <= old:
        return jsonify(out)
    kind, entries = load_changes(BASE)
    new = [e for e in entries if old < ver_tuple(e.get("ver")) <= cur]
    out.update(kind=kind, entries=new[:WHATSNEW_MAX], more=max(0, len(new) - WHATSNEW_MAX))
    return jsonify(out)


@app.post("/api/whatsnew/seen")
def whatsnew_seen():
    """今の版の変更点を出したことを覚える(次からは、また版が変わるまで出さない)"""
    save_conf("seen_version", VERSION)
    return jsonify(ok=True, version=VERSION)


@app.get("/changes")
def changes_page():
    """変更履歴の画面(0.9.46。画面左上のバージョンを押すと別のタブで開く)。"""
    return send_file(BASE / "static" / "changes.html")


@app.post("/api/queue/clear")
def clear_finished():
    for rel in [r for r, j in JOBS.items() if j["state"] not in ACTIVE]:
        del JOBS[rel]
    return jsonify(ok=True)


# ------------------------------------------------------------ 連結書き出し ----
# 選んだ動画をつなげて 1 本に書き出す(0.9.54 で選択の画面、0.9.57 で書き出し)。
CONCAT_LIMIT = tp.CONCAT_LIMIT   # 連結の 1 ファイルの大きさの上限の最大(3GiB)。画面で 500MiB〜3GiB を選ぶ(0.9.58)
_CINFO: dict = {}


def concat_info(rel: str, p: Path, trim: dict):
    """連結で選ぶための情報: 形式・長さ・大きさ・残す長さ(秒)。今の版で未解析なら None"""
    if not det_ok(rel):
        return None
    st, dst = p.stat(), det_path(rel).stat()
    k = (rel, dst.st_mtime, dst.st_size)
    if k not in _CINFO:
        det = load_det(rel)
        _CINFO[k] = {"format": det.get("format"), "duration": float(det.get("duration") or 0)}
    kept = kept_seconds(rel, {"trim": trim})
    nd = tp.name_datetime(p.name)     # ファイル名の日時(0.9.102、「日付で分ける」用): {"dt": …} か {"error": …}
    return {**_CINFO[k], "size": st.st_size, "kept": round(kept or 0.0, 2),
            "dt": nd.get("dt"), "dt_error": nd.get("error"),
            "cam": tp.camera_name(p.name)}     # ファイル名から読んだカメラの名前(0.9.208。分からなければ "")


@app.post("/api/concat/info")
def api_concat_info():
    """連結書き出しモードで、解析済みの動画すべての情報を返す(trim = 右パネルの区間の設定)。"""
    body = request.get_json(silent=True) or {}
    trim = body.get("trim") or {}
    files = {}
    for p in iter_videos(CFG["media"]):
        rel = rel_of(p)
        try:
            i = concat_info(rel, p, trim)
        except Exception as e:      # 壊れた解析結果など: 選べない動画として返す
            i = {"error": str(e)}
        if i is not None:
            files[rel] = i
    return jsonify(files=files, limit=CONCAT_LIMIT)


def enc_from_settings(s: dict) -> "tuple[bool, dict]":
    """書き出しの設定(名前付きの設定・右パネルの値。config.json の settings と同じ形)→ (高速モードか, enc)。"""
    e = clean_settings(s or {}, EXPORT_KEYS)
    return bool(e["copy"]), {"codec": e["enc_codec"], "mode": e["enc_mode"], "crf": e["crf"], "bitrate": e["bitrate"],
                              "speed": e["enc_speed"], "hw": e["enc_hw"], "audio": e["audio_br"], "height": e["enc_height"],
                              "exists": e["exists"], "gap": e["gap_mode"], "tl": e["tl_speed"], "tl_key": e["tl_key"]}


def concat_dest(first: str) -> Path:
    """連結の出力の基本の名前: 出力フォルダの直下の 連結_<最初の動画の名前>.mp4(0.9.66。録画のフォルダ分けは作らない)。
    実際の名前(分けたときの _01 …、同じ名前があるときの (2) …)は、書き終えてから決める(tp.place_outputs)。"""
    return CFG["out"] / f"連結_{Path(first).stem}.mp4"


@app.post("/api/concat/export")
def api_concat_export():
    """連結書き出しを処理キューに入れる。body: {paths: [選んだ順], settings: 書き出しの設定, preset: 名前 or null,
    trim: 区間の設定, same_cam: ファイル名の先頭が同じ動画だけか, any_format: 比率が同じなら形式が違ってもよいか(標準モードだけ), est: 見込みの大きさ(バイト), limit: 1 ファイルの大きさの上限(バイト。500MiB〜3GiB)}。
    キューが空のときだけ受け付ける(連結書き出しモードの決まり)。"""
    body = request.get_json(silent=True) or {}
    paths = [str(x) for x in body.get("paths") or []]
    if not paths:
        abort(400, "つなげる動画を選んでください")
    if any(j["state"] in ACTIVE for j in JOBS.values()):
        abort(409, "処理キューに実行中・待機中のジョブがあります。終わってから書き出してください")
    for rel in paths:
        p = CFG["media"] / rel
        if not _inside(p, CFG["media"]) or not p.is_file():
            abort(404, f"動画が見つかりません: {rel}")
        if not det_ok(rel):
            abort(400, f"今の版で解析されていない動画があります: {rel}")
    copy, enc = enc_from_settings(body.get("settings") or {})
    # つなげられる形式か(画面と同じ決まり、0.9.208): 基本は形式がすべて同じ。標準モードで any_format なら、縦横の比率が 1% 以内
    any_format = bool(body.get("any_format")) and not copy
    fmts = [(load_det(rel) or {}).get("format") or {} for rel in paths]
    f0 = fmts[0]
    for rel, f in zip(paths[1:], fmts[1:]):
        if not f.get("width") or not f0.get("width"):
            abort(400, f"形式が分からない動画があります(解析し直してください): {rel}")
        if not any_format and any(f.get(k) != f0.get(k) for k in tp.CONCAT_FORMAT_KEYS):
            abort(400, f"1 本目と形式が違う動画があります: {rel}")
        if any_format and abs(f["width"] * f0["height"] - f0["width"] * f["height"]) > 0.01 * f0["width"] * f["height"]:
            abort(400, f"縦横の比率が違う動画はつなげられません: {rel}")
    if body.get("same_cam"):      # 「ファイル名の先頭が同じ動画だけ」。名前から分からない動画は数えない
        cams = sorted({c for c in map(tp.camera_name, paths) if c})
        if len(cams) > 1:
            abort(400, f"ファイル名の先頭(日付より前)が違う動画が混ざっています: {'、'.join(cams)}")
    # 日付・月ごとに分ける(0.9.104): ファイル名の日時で分け、1 本でも読めなければ受け付けない(ユーザー判断)
    split = str(body.get("split") or "")
    if split and split not in tp.SPLIT_UNITS:
        abort(400, "分け方が不正です")
    if split:
        gs, bad = tp.split_groups(paths, split)
        if bad:
            abort(400, f"ファイル名から日時を読めない動画が {len(bad)} 本あります({tp.SPLIT_UNITS[split]}ごとに分けるときは選択から外してください): "
                  + "、".join(f"{Path(paths[i]).name}({why})" for i, why in bad[:3]) + (" …" if len(bad) > 3 else ""))
        groups = [{"key": k, "paths": [paths[i] for i in ix]} for k, ix in gs]
    else:
        groups = [{"key": "", "paths": paths}]
    for g in groups:
        g["dst"] = str(concat_dest(g["paths"][0]))
    dst = Path(groups[0]["dst"])
    try:
        limit = int(body.get("limit") or CONCAT_LIMIT)
    except (TypeError, ValueError):
        abort(400, "1 ファイルの大きさの上限が不正です")
    limit = max(tp.CONCAT_LIMIT_MIN, min(CONCAT_LIMIT, limit))
    # 空き容量: 部品・つないだ 1 本・分けたファイルが同じフォルダに一時的に並ぶので、見込みの約 3 倍(+ 余裕 200MB)。
    # 日付・月ごとのときは 1 つずつ作るので、全体の見込み + いちばん大きいまとまりの 2 倍(長さの割合で配分)
    est = max(0.0, float(body.get("est") or 0))
    if len(groups) > 1:
        durs = [sum(media_duration(CFG["media"] / r) for r in g["paths"]) for g in groups]
        need = est + 2 * est * max(durs) / (sum(durs) or 1) + 200 * 1024 ** 2
    else:
        need = est * 3 + 200 * 1024 ** 2
    dst.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(dst.parent).free
    if free < need:
        abort(400, f"出力先の空き容量が足りません(空き {free / 1024 ** 3:.2f} GiB、必要な見込み {need / 1024 ** 3:.2f} GiB)")
    trim = body.get("trim") or {}
    # 書き出しの量の見積もり(残り時間の表示用): 各動画の書き出す長さの合計
    work = 0.0
    for rel in paths:
        dur, kept = media_duration(CFG["media"] / rel), kept_seconds(rel, {"trim": trim}) or 0.0
        tl = tp.timelapse(enc)
        work += kept + ((dur - kept) / tl["speed"] if tl and dur else 0.0)
    params = {"paths": paths, "trim": trim, "copy": copy, "enc": enc, "export_preset": body.get("preset"),
              "limit": limit, "open_done": bool(body.get("open_done")), "_dst": str(dst), "_work": max(work, 1.0),
              "split": split, "groups": groups,
              "_ui": {"settings": body.get("settings") or {}, "same_cam": bool(body.get("same_cam")), "any_format": any_format}}
    enqueue("concat", paths[0], params, key="concat")
    with LOCK:
        JOBS["concat"].update(split=split, groups=len(groups))     # 画面の進み具合・取り消しの文に使う
    return jsonify(ok=True, dest=str(dst), folder=str(dst.parent), groups=len(groups))


@app.get("/api/concat/current")
def api_concat_current():
    """予約中・実行中の連結書き出しの選択と設定(0.9.209、ユーザー指定)。画面を読み込み直したときに、書き出し中の状態へ戻す。
    無ければ {"job": null}。"""
    with LOCK:
        j = next((j for j in JOBS.values() if j["kind"] == "concat" and j["state"] in ACTIVE), None)
        p = j["_params"] if j else None
    if not p:
        return jsonify(job=None)
    return jsonify(job={"id": j["id"], "paths": p["paths"], "trim": p["trim"], "preset": p["export_preset"], "limit": p["limit"],
                        "split": p["split"], "open_done": p["open_done"], **p["_ui"]})


def run_concat(job, params: dict, prog):
    """連結書き出し: 選んだ順に 1 本ずつ書き出した部品をつなげて 1 本にする(trim_people.concat_export)。
    日付・月ごと(params["groups"] が 2 つ以上、0.9.104)は、まとまりごとに順に 1 本ずつ作る。
    途中で取り消したときは、書き終えたまとまりのファイルは残す(作業中のまとまりは何も残らない)。"""
    paths, trim = params["paths"], params.get("trim") or {}
    groups = params.get("groups") or [{"key": "", "paths": paths, "dst": params["_dst"]}]
    segs, dur = {}, {}
    for rel in paths:
        det = load_det(rel)
        if det is None:
            raise RuntimeError(f"解析結果がありません: {rel}")
        segs[rel] = segments_for(det, {"trim": trim}, rel)
        dur[rel] = max(media_duration(CFG["media"] / rel), 1.0)   # 書き出しは元の録画を全部読むので長さで配分
    # 壊れた所は破損チェックの結果で決める(0.9.214)。まだ調べていない動画は、つなぐ前にまとめて調べる。
    # 書き出さない動画(人が映っていない・早送りなし)は調べない
    used = [r for r in paths if segs[r] or tp.timelapse(params.get("enc"))]
    todo = [r for r in used if damage_wanted(r, CFG["media"] / r, params)]
    damages, pre = {}, 0.1 if todo else 0.0
    for i, r in enumerate(todo):
        job["sub"] = f"破損チェック {i + 1} / {len(todo)} 本目"
        damages[r] = damage_for_export(job, CFG["media"] / r, r, params, lambda p, i=i: prog(pre * (i + p) / len(todo)))
    job.pop("sub", None)
    for r in used:
        if r not in damages:
            damages[r] = damage_for_export(job, CFG["media"] / r, r, params, lambda p: None)
    start_phase(job, "export", params.get("_work", 1.0), export_key(params) + ":concat")
    job["parts"] = [{"w": 1.0, "p": 0.0, "dev": None}]
    job["det_dev"] = None
    total = sum(dur.values()) or 1.0
    tl = tp.timelapse(params.get("enc"))
    unit = tp.SPLIT_UNITS.get(params.get("split") or "", "")
    files, empty, done_w = [], [], 0.0
    sums = {"parts": 0, "skipped": 0, "removed": 0, "removed_sec": 0.0, "gray": 0, "size": 0}
    for gi, g in enumerate(groups):
        gw = sum(dur[r] for r in g["paths"]) / total
        if len(groups) > 1:
            job["sub"] = f"{gi + 1} / {len(groups)} 個目の{unit}({g['key']})"
        if not tl and not any(segs[r] for r in g["paths"]):   # 人が映っていない日・月(カット)は作らない
            empty.append(g["key"])
            done_w += gw
            continue

        def cb(p, b=done_w, w=gw):
            q = b + p * w
            phase_progress(job, q)
            job["parts"][0]["p"] = round(q, 4)
            prog(pre + q * (1 - pre))
        # 作業用のフォルダで全部作ってから、名前を決めて出力フォルダへ移す(失敗しても出力フォルダには何も残らない)
        info = tp.concat_export([(CFG["media"] / r, segs[r]) for r in g["paths"]], Path(g["dst"]),
                                copy=bool(params.get("copy")), enc=params.get("enc"), progress=cb,
                                damages=[damages.get(r) for r in g["paths"]],
                                weights=[dur[r] for r in g["paths"]], limit=int(params.get("limit") or CONCAT_LIMIT),
                                exists=(params.get("enc") or {}).get("exists", "overwrite"))
        files += info["files"]
        for k in sums:
            sums[k] += len(info["skipped"]) if k == "skipped" else (info.get(k) or 0)
        done_w += gw
        job["dest"] = str(files[0])
        job["note"] = f"{unit}ごとに書き出し中: {len(files)} ファイル書き終えました(最後: {files[-1].name})" if len(groups) > 1 else None
    job.pop("sub", None)
    if not files:
        raise RuntimeError("書き出せる動画がありません(どの動画にも人などが検出されませんでした)")
    head = f"{sums['parts']} 本をつなげて書き出し({sums['size'] / 1024 ** 3:.2f} GiB → "
    if len(groups) > 1:
        notes = [head + f"{len(groups) - len(empty)} 個の{unit}に分けて {len(files)} ファイル: {files[0].name} 〜 {files[-1].name})"]
        if empty:
            notes.append(f"人が映っていない{unit}({'、'.join(empty)})は書き出しませんでした")
    else:
        notes = [head + (files[0].name if len(files) == 1 else f"{len(files)} ファイルに分割: {files[0].name} 〜 {files[-1].name}") + ")"]
    if sums["skipped"]:
        notes.append(f"人が映っていない {sums['skipped']} 本は入れませんでした")
    if sums["removed"]:
        notes.append(f"壊れた映像 {sums['removed']} か所・{sums['removed_sec']:.0f} 秒を除外")
    if sums["gray"]:
        notes.append(f"壊れた所の灰色のコマ {sums['gray']} か所を前後のコマで埋めた")
    job["note"] = "。".join(notes)
    job["dest"] = str(files[0])
    finish_phase(job)
    if params.get("open_done"):   # 書き終えたらエクスプローラー(Finder)で、できたファイルを選んで表示する
        try:
            reveal(files[0], True)
        except OSError:
            pass


def find_leftovers() -> "list[dict]":
    """前回、途中で止まった・落ちた処理が残したファイル(このアプリが作る名前のものだけ)。
    出力フォルダの書きかけの書き出し(.書きかけ_*)・連結の作業フォルダ(.連結の作業_*)、解析結果などの書きかけ
    (*.writing・破損チェックの *.tmp)、設定ファイルの書きかけ、Windows などの一時フォルダの作業フォルダ(trim_people_作業_*)。
    最近 2 分以内に書き込まれたものは、別に動いているこのアプリ(画面の自動テストが起動したもの・別のサーバー)が
    使っている最中かもしれないので含めない。
    戻り値: [{"path", "size": バイト, "kind": 説明}]"""
    now = time.time()

    def recent(p: Path) -> bool:
        try:
            ts = [p.stat().st_mtime] + ([f.stat().st_mtime for f in p.rglob("*")] if p.is_dir() else [])
        except OSError:
            return True
        return now - max(ts) < 120

    def size_of(p: Path) -> int:
        try:
            return p.stat().st_size if p.is_file() else sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
        except OSError:
            return 0
    found = []
    seen = set()

    def add(p: Path, kind: str):
        if p in seen or not p.exists() or recent(p):
            return
        seen.add(p)
        found.append({"path": str(p), "size": size_of(p), "kind": kind})
    out = CFG["out"]
    if out.is_dir():
        for root, dirs, files in os.walk(out):
            for d in list(dirs):
                if d.startswith(tp.CONCAT_WORK_PREFIX):
                    add(Path(root) / d, "連結書き出しの作業フォルダ")
                    dirs.remove(d)
            for f in files:
                if f.startswith(EXPORT_PREFIX):
                    add(Path(root) / f, "書きかけの書き出し")
    work = CFG["work"]
    if work.is_dir():
        for f in work.rglob("*"):
            if f.is_file() and (f.name.endswith(WRITING_SUFFIX) or f.suffix == ".tmp"):
                add(f, "書きかけの解析結果など")
    for f in (CONFIG_FILE.with_name(CONFIG_FILE.name + WRITING_SUFFIX),):
        add(f, "書きかけの設定ファイル")
    tmpdir = Path(tempfile.gettempdir())
    for d in tmpdir.glob(tp.TEMP_PREFIX + "*"):
        add(d, "一時フォルダの作業フォルダ")
    return found


@app.get("/api/leftovers")
def api_leftovers():
    """途中で止まった処理が残したファイルの一覧(処理キューに実行中・待機中のジョブがあるときは調べない)。"""
    if any(j["state"] in ACTIVE for j in JOBS.values()):
        return jsonify(busy=True, items=[])
    return jsonify(busy=False, items=find_leftovers())


@app.post("/api/leftovers/delete")
def api_leftovers_delete():
    """途中で止まった処理が残したファイルを消す(ユーザーが画面で確かめたあと)。消す前に調べ直し、
    このアプリが作る名前のものだけを消す(画面から送られたパスは使わない)。"""
    if any(j["state"] in ACTIVE for j in JOBS.values()):
        abort(409, "処理キューに実行中・待機中のジョブがあるので消せません")
    n, size, failed = 0, 0, []
    for it in find_leftovers():
        p = Path(it["path"])
        try:
            shutil.rmtree(p) if p.is_dir() else p.unlink()
            n += 1
            size += it["size"]
        except OSError as e:
            failed.append(f"{p.name}: {e}")
    return jsonify(deleted=n, size=size, failed=failed)


@app.get("/api/detections/<path:rel>")
def detections(rel):
    video_path(rel)
    det = load_det(rel)
    if det is None:
        abort(404, "未解析です")
    return jsonify(det)


# ------------------------------------------------------------ 自動テスト ----
# 画面(環境チェック)から自動テスト(tests/)を実行する。別のプロセスで動かし、結果を JSON で返す(約 2 秒)。
# テストは一時フォルダで動き、録画・config.json・処理キューには触れない
SELFTEST_LOCK = threading.Lock()


@app.post("/api/selftest")
def selftest():
    runner = BASE / "tests" / "run.py"
    if not runner.exists():
        abort(404, "テストのファイル(tests/)がありません")
    if not SELFTEST_LOCK.acquire(blocking=False):
        abort(409, "自動テストを実行中です")
    try:
        env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
        try:
            p = subprocess.run([sys.executable, str(runner)], cwd=str(BASE), capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=600, env=env)
        except subprocess.TimeoutExpired:
            abort(500, "自動テストが 10 分で終わりませんでした")
        try:
            r = json.loads(p.stdout)
        except ValueError:
            abort(500, "自動テストを実行できませんでした: " + (p.stderr or p.stdout)[-800:])
        print(f"[自動テスト] {r['passed']}/{r['total']} 件成功・失敗 {r['failed']}・省略 {r['skipped']}・"
              f"{r['elapsed']:.1f} 秒", file=sys.stderr)
        return jsonify(r)
    finally:
        SELFTEST_LOCK.release()


# ------------------------------------------------------------ 破損チェック ----
# 録画の壊れた箇所を探す(プレビュー画面の「破損チェック」。tp.find_damage、30 分で数秒〜30 秒ほど)。
# 結果は <作業フォルダ>/damage/<相対パス>.json に、元の動画の大きさ・更新時刻と一緒に保存する
DAMAGE_LANES = 2         # 同時に調べる本数(1 本で解読を 4 並行するので 2 本まで)
DAMAGE_LOCK = threading.Semaphore(DAMAGE_LANES)


def damage_path(rel: str) -> Path:
    return root("work") / "damage" / f"{rel}.json"


def load_damage(rel: str, src: Path):
    p = damage_path(rel)
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    st = src.stat()
    if d.get("ver") != tp.DAMAGE_VERSION or d.get("size") != st.st_size or abs(d.get("mtime", 0) - st.st_mtime) > 1:
        return None                     # 動画が変わった・調べ方が変わった → 調べ直す
    return d


def save_damage(rel: str, src: Path, d: dict):
    """破損チェックの結果を保存(元の動画の大きさ・更新時刻と一緒に。変わったら調べ直す扱い)。"""
    st = src.stat()
    d.update(size=st.st_size, mtime=st.st_mtime, checked_at=time.time())
    p = damage_path(rel)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)
    _DMG_CACHE.pop(rel, None)
    _WANT_DMG.pop((str(root("work")), rel), None)


_DMG_CACHE: dict = {}


def damage_summary(rel: str, src: Path, scan: "TreeScan | None" = None, src_st: "os.stat_result | None" = None):
    """ツリーに出す破損チェックの結果。未チェック(または動画が変わった)なら None、
    済みなら {"spots": 壊れた箇所の数, "sec": 合計秒, "vfr": コマの速さが変わるか}。ファイルの更新時刻でキャッシュ。
    scan・src_st(録画の stat)を渡すと、フォルダの一覧の控えを使う(0.9.177)"""
    p = damage_path(rel)
    try:
        dst = scan.stat(p) if scan is not None else p.stat()
        if dst is None:
            return None
        sst = src_st or src.stat()
        key = (dst.st_mtime, sst.st_mtime, sst.st_size)
    except OSError:
        return None
    c = _DMG_CACHE.get(rel)
    if c and c[0] == key:
        return c[1]
    d = load_damage(rel, src)
    out = None
    if d:
        rs = d.get("rates") or []
        mx = max((r[2] for r in rs), default=0)
        out = {"spots": len(d["spots"]) or (1 if d.get("error") else 0),
               "sec": round(sum(b - a for a, b in d["spots"]), 1),
               "vfr": any(r[2] < mx * 0.9 for r in rs), "error": bool(d.get("error"))}
    _DMG_CACHE[rel] = (key, out)
    return out


ANALYZE_SHARE = 0.9       # 解析のあとに破損チェックもするとき、進み具合のうち解析の分
EXPORT_CHECKS = ("quick", "full")    # 高速モードの書き出しの壊れた所の調べ方: 破損チェックの結果を使う / 全部のコマを調べる
_WANT_DMG: dict = {}      # damage_wanted の控え {(作業フォルダ, rel): (時刻, 要るか)}


def damage_wanted(rel: str, src: Path, export: "dict | None" = None) -> bool:
    """破損チェックをこれからするか(調べ済みなら False)。export = 書き出しの設定(None なら解析のあとのチェック)。
    残り時間の見積もりで何度も聞かれるので、結果を 20 秒覚える(遠くの NAS で問い合わせを増やさない)。"""
    if export is None and not CFG.get("damage_auto", True):
        return False
    if export is not None and export.get("copy") and CFG.get("export_check") == "full":
        return False                     # 高速モードで全部のコマを調べる設定: 結果は使わない
    k, now = (str(root("work")), rel), time.time()
    c = _WANT_DMG.get(k)
    if c and now - c[0] < 20:
        return c[1]
    try:
        want = load_damage(rel, src) is None
    except OSError:
        want = False
    if len(_WANT_DMG) > 5000:
        _WANT_DMG.clear()
    _WANT_DMG[k] = (now, want)
    return want


def try_damage(job, src: Path, rel: str, prog) -> "dict | None":
    """解析・書き出しの途中でする破損チェック。失敗しても元の処理は続ける(None)。取り消しはそのまま伝える。"""
    try:
        return check_damage(job, src, rel, prog)
    except Cancelled:
        raise
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        alog.write(f"破損チェックに失敗しました(元の処理は続けます): {rel}\n{e}", "basic", "エラー")
        return None


def damage_for_export(job, src: Path, rel: str, params: dict, prog) -> "dict | None":
    """書き出し(tp.export)に渡す破損チェックの結果。まだなら調べて保存する。
    None = 使わない(全部のコマを調べる設定・調べられなかった・開けない)→ 高速モードは残す区間の全コマを調べる。"""
    if params.get("copy") and CFG.get("export_check") == "full":
        return None
    d = load_damage(rel, src) or try_damage(job, src, rel, prog)
    return None if not d or d.get("error") else d


def check_damage(job, src: Path, rel: str, prog) -> dict:
    """破損・コマの速さを調べて保存する。一時停止・取消は prog で。"""
    job["phase"] = "破損チェックの順番待ち"
    job["parts"] = [{"w": 1.0, "p": 0.0, "dev": "cpu"}]

    def cb(p):
        phase_progress(job, p)
        job["parts"][0]["p"] = round(p, 4)
        prog(p)
    with DAMAGE_LOCK:
        prog(0.0)                        # 順番を待つ間に取り消されていたら始めない
        # 時間は順番が来てから計る(待つ時間まで数えると、速さの実績と残り時間が狂う。0.9.219)
        start_phase(job, "damage", media_duration(src), "damage")
        d = tp.find_damage(tp.find_ffmpeg(), src, progress=cb)
    save_damage(rel, src, d)
    finish_phase(job)
    return d


def run_damage(job, src: Path, rel: str, prog):
    """処理キューで破損・コマの速さのチェック(一括予約用)。"""
    d = check_damage(job, src, rel, prog)
    n = len(d["spots"])
    rs = d.get("rates") or []
    mx = max((r[2] for r in rs), default=0)
    ch = sum(r[2] < mx * 0.9 for r in rs)
    job["note"] = ("開けません(動画の目次が壊れています)" if d.get("error") else
                   (f"壊れた箇所 {n} か所" if n else "壊れた箇所なし")
                   + ("・途中で切れている" if d.get("missing") else "")
                   + (f"・コマの速さが変わる所 {ch} か所" if ch else ""))


_INFO: dict = {}


@app.get("/api/info/<path:rel>")
def media_info_get(rel):
    """動画の情報(プレビューの上に出す。0.9.72)。ファイルの大きさ・更新日時ごとに覚えておく。"""
    src = video_path(rel)
    st = src.stat()
    k = (rel, st.st_mtime, st.st_size)
    if k not in _INFO:
        if len(_INFO) > 500:
            _INFO.clear()
        _INFO[k] = tp.media_info(tp.find_ffmpeg(), src) | {"size": st.st_size}
    return jsonify(_INFO[k])


@app.get("/api/edits/<path:rel>")
def edits_get(rel):
    """この動画の手動の調整(0.9.73)。無ければ空。"""
    video_path(rel)
    return jsonify(load_edits(rel))


@app.post("/api/edits/<path:rel>")
def edits_post(rel):
    """手動の調整を保存する(すべて空ならファイルを消す)。"""
    video_path(rel)
    ed = clean_edits(request.get_json(silent=True))
    p = edits_path(rel)
    if not any(ed.values()):
        p.unlink(missing_ok=True)
    else:
        p.parent.mkdir(parents=True, exist_ok=True)
        write_text_safe(p, json.dumps(ed, ensure_ascii=False))
    return jsonify(ed)


@app.get("/api/damage/<path:rel>")
def damage_get(rel):
    """調べ済みなら結果、まだなら {"checked": false}。"""
    src = video_path(rel)
    d = load_damage(rel, src)
    return jsonify(d | {"checked": True} if d else {"checked": False})


@app.post("/api/damage/<path:rel>")
def damage_run(rel):
    src = video_path(rel)
    with DAMAGE_LOCK:
        try:
            d = tp.find_damage(tp.find_ffmpeg(), src)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            abort(500, f"破損チェックに失敗しました: {e}")
    save_damage(rel, src, d)
    n = len(d["spots"])
    print(f"[破損チェック] {rel}: {n} か所(合計 {sum(b - a for a, b in d['spots']):.0f} 秒)・"
          f"確かめた区間 {d['suspects']}・{d['elapsed']:.1f} 秒", file=sys.stderr)
    return jsonify(d | {"checked": True})


# 種類ごとの枠の色(BGR): 人=緑 動物=青 乗り物=橙
CAT_COLOR = {"p": (60, 220, 60), "a": (250, 165, 96), "v": (11, 158, 245)}


@lru_cache(maxsize=512)
def thumb(rel: str, t: float, conf: float, width: int, cats: str = "p", conf_a=None, conf_v=None) -> bytes:
    cap = cv2.VideoCapture(str(video_path(rel)))
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        abort(404)
    h, w = frame.shape[:2]
    det = load_det(rel)
    if det and conf <= 1:
        near = [s for s in det["samples"] if abs(s["t"] - t) <= det["interval"] / 2 + 1e-3]
        if near:
            th = max(2, w // 300)
            for b in min(near, key=lambda s: abs(s["t"] - t))["boxes"]:
                x1, y1, x2, y2, c = b[:5]
                cat = tp.box_category(b)
                if not cat or c < {"a": conf_a, "v": conf_v}.get(cat, conf) or cat not in cats:
                    continue
                col = CAT_COLOR.get(cat, (60, 220, 60))
                p1, p2 = (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h))
                cv2.rectangle(frame, p1, p2, col, th)
                cv2.putText(frame, f"{c:.2f}", (p1[0], max(p1[1] - 6, 14)),
                            cv2.FONT_HERSHEY_SIMPLEX, th * 0.35, col, th)
    frame = cv2.resize(frame, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()


@app.get("/api/thumb/<path:rel>")
def thumb_route(rel):
    t = round(float(request.args.get("t", 0)), 2)
    conf = float(request.args.get("conf", 9))       # 9 = 枠なし
    width = min(int(request.args.get("w", 320)), 1280)
    cats = "".join(c for c in "pav" if c in request.args.get("cats", "p"))
    # 動物・乗り物のしきい値(省くと人と同じ)
    ca, cv = (round(float(request.args.get(k, conf)), 2) for k in ("conf_a", "conf_v"))
    resp = app.response_class(thumb(rel, t, round(conf, 2), width, cats, ca, cv), mimetype="image/jpeg")
    resp.headers["Cache-Control"] = "max-age=3600"
    return resp


# ------------------------------------------------------------ 右パネルの値 → 予約の値 ----

TRIM_KEYS = ("conf", "conf_a", "conf_v", "minbox", "padb", "pada", "gap", "minseg", "roi", "roi_pt", "roi_ex", "targets",
             "motion", "mthr", "still_v")


def params_from_settings(s: dict, label: "str | None" = None) -> dict:
    """保存してある右パネルの値(config.json の settings)から、予約の値(画面の analyzeOpts / trimOpts / encOpts と同じ形)
    を作る。自動処理で使う(ブラウザを開いていなくても同じ設定で処理できるように)"""
    copy, enc = enc_from_settings(s)
    return {"analyze": {"model": s["model"], "interval": s["interval"], "imgsz": s["imgsz"], "preset": label},
            "trim": {k: s[k] for k in TRIM_KEYS}, "copy": copy, "enc": enc, "export_preset": label}


# ------------------------------------------------------------ 自動処理(0.9.82) ----
# 動画フォルダを見回り、増えた録画を自動で解析(または解析して書き出し)の予約に入れる。サーバーが動いていれば
# ブラウザを閉じていても動く。設定は config.json の "auto"。予約に入れた録画は <作業フォルダ>/auto/done.json に
# 大きさ・更新日時と一緒に覚え、同じ録画は 2 回入れない(失敗・取消した録画も自動ではやり直さない = 繰り返し失敗しない)。
# 書き込み中の録画を拾わないように、最後の更新から settle 分たち、かつ(見つけたらすぐのとき)前回の見回りと
# 大きさ・更新日時が同じものだけを入れる。

AUTO_DEFAULT = {"enabled": False,
                "media": "",           # 監視するフォルダ(0.9.82。空 = 画面で選んでいる動画フォルダ)
                "out": "",             # 書き出し先(空 = 監視するフォルダ/trimmed。監視するフォルダも空なら画面の出力フォルダ)
                "action": "analyze",   # analyze(解析だけ)/ export(解析して書き出す)
                "when": "new",         # new(見つけたらすぐ。1 分ごとに見回る)/ daily(毎日 time に 1 回)
                "time": "02:00",
                "scope": "new",        # new(オンにした後に増えた録画だけ)/ all(済んでいない録画すべて)
                "settle": 2,           # 最後の更新から何分たったら書き終えたとみなすか
                "since": 0.0,          # オンにした時刻(scope = new の境目)
                "last_daily": ""}      # 毎日の処理をした日(YYYY-MM-DD)
AUTO_SETTLE = (1, 2, 5, 10, 30)
AUTO_SCAN_SEC = 60
AUTO = {"out_dir": None, "last_scan": None, "next": None, "msg": "", "log": [], "added": 0, "seen": {}, "force": False, "scanning": False}
AUTO_WAKE = threading.Event()
AUTO_LOCK = threading.Lock()


def read_auto(conf: "dict | None" = None) -> dict:
    a = dict(AUTO_DEFAULT)
    a.update({k: v for k, v in ((conf or read_config()).get("auto") or {}).items() if k in AUTO_DEFAULT})
    a["enabled"] = bool(a["enabled"])
    a["media"], a["out"] = str(a["media"] or "").strip(), str(a["out"] or "").strip()
    a["action"] = a["action"] if a["action"] in ("analyze", "export") else "analyze"
    a["when"] = a["when"] if a["when"] in ("new", "daily") else "new"
    a["scope"] = a["scope"] if a["scope"] in ("new", "all") else "new"
    a["time"] = a["time"] if isinstance(a["time"], str) and re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", a["time"]) else "02:00"
    try:
        a["settle"] = int(a["settle"]) if int(a["settle"]) in AUTO_SETTLE else 2
        a["since"] = float(a["since"] or 0)
    except (TypeError, ValueError):
        a["settle"], a["since"] = 2, 0.0
    return a


def _daily_target(a: dict, now: float) -> float:
    """今日の処理の時刻(epoch)。"""
    h, m = map(int, a["time"].split(":"))
    lt = time.localtime(now)
    return time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, h, m, 0, 0, 0, -1))


def auto_next(a: dict, now: float) -> "float | None":
    """次に見回る時刻(画面の表示用)。"""
    if not a["enabled"]:
        return None
    if a["when"] == "new":
        return (AUTO["last_scan"] or now) + AUTO_SCAN_SEC
    t = _daily_target(a, now)
    return t if now < t and a["last_daily"] != time.strftime("%Y-%m-%d", time.localtime(now)) else t + 86400


def auto_roots(a: dict) -> dict:
    """自動処理で使うフォルダ {media, work, out}。"""
    media = Path(a["media"]).expanduser().resolve() if a["media"] else CFG["media"]
    out = Path(a["out"]).expanduser().resolve() if a["out"] else (media / "trimmed" if a["media"] else CFG["out"])
    return {"media": media, "work": media / ".trim_people", "out": out}


def auto_check_dirs(a: dict) -> dict:
    """フォルダを確かめる(だめなら 400)。"""
    r = auto_roots(a)
    if a["enabled"] and a["media"] and not r["media"].is_dir():   # オフにするときは確かめない(NAS が止まっていても切れる)
        abort(400, f"監視するフォルダが見つかりません: {r['media']}")
    if r["out"] in (r["media"], CFG["media"]):
        abort(400, "出力フォルダを監視するフォルダ・画面の動画フォルダと同じにはできません(書き出したファイルは元の録画と同じ名前なので、"
                   "録画を上書きしてしまうため)")
    return r


def auto_done_path() -> Path:
    return root("work") / "auto" / "done.json"


def load_auto_done() -> dict:
    try:
        d = json.loads(auto_done_path().read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def save_auto_done(d: dict):
    p = auto_done_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    write_text_safe(p, json.dumps(d, ensure_ascii=False))


def auto_scan(a: dict, now: float, daily: bool = False) -> int:
    """動画フォルダを見回り、済んでいない録画を予約に入れる。戻り値: 入れた本数。"""
    conf = read_config()
    rules = read_rules(conf)
    base = params_from_settings(current_settings(), "自動処理")
    kind = a["action"]
    roots = auto_roots(a)
    AUTO["out_dir"] = roots["out"]
    for d in (roots["work"], roots["out"]):
        d.mkdir(parents=True, exist_ok=True)
    with use_roots(roots):
        return _auto_scan(a, now, daily, kind, roots, base, rules, conf)


def _auto_scan(a, now, daily, kind, roots, base, rules, conf) -> int:
    same = roots["media"] == CFG["media"]      # 画面と同じフォルダなら、画面の予約と同じ名前(重ねて予約しない)
    done = load_auto_done()
    changed = False
    added = 0
    seen = {}
    for p in iter_videos(roots["media"]):
        rel = rel_of(p)
        try:
            st = p.stat()
        except OSError:
            continue
        sig = [st.st_size, round(st.st_mtime, 2)]
        if done.get(rel) == sig:
            continue
        if a["scope"] == "new" and st.st_mtime < a["since"]:
            continue
        if now - st.st_mtime < a["settle"] * 60:        # まだ書き込み中かもしれない
            continue
        seen[rel] = sig
        if not daily and AUTO["seen"].get(rel) != sig:   # 前回の見回りでも同じ大きさのときだけ(次の見回りで入れる)
            continue
        if det_ok(rel) if kind == "analyze" else bool(out_versions(rel)):
            done[rel] = sig                              # もう済んでいる(画面から処理した)
            changed = True
            continue
        params = params_for(rel, base, rules, conf) if rules["enabled"] else base
        if enqueue(kind, rel, params, strict=False, key=rel if same else "auto:" + rel, roots=roots):
            done[rel] = sig
            changed = True
            added += 1
            AUTO["log"].insert(0, {"t": now, "path": rel, "kind": kind, "folder": str(roots["media"])})
            del AUTO["log"][100:]
    AUTO["seen"] = seen
    if changed:
        save_auto_done(done)
    return added


def auto_loop():
    """自動処理の見回り(サーバーの起動時に 1 本だけ動かす)。"""
    while True:
        AUTO_WAKE.wait(15)
        AUTO_WAKE.clear()
        try:
            a = read_auto()
            now = time.time()
            force, AUTO["force"] = AUTO["force"], False
            if a["enabled"] or force:
                today = time.strftime("%Y-%m-%d", time.localtime(now))
                if a["when"] == "new":
                    due = AUTO["last_scan"] is None or now - AUTO["last_scan"] >= AUTO_SCAN_SEC
                else:
                    due = now >= _daily_target(a, now) and a["last_daily"] != today
                if due or force:
                    with AUTO_LOCK:
                        AUTO["scanning"] = True
                        try:
                            n = auto_scan(a, now, daily=a["when"] == "daily" or force)
                        finally:
                            AUTO["scanning"] = False
                    AUTO["last_scan"], AUTO["added"] = now, AUTO["added"] + n
                    AUTO["msg"] = f"{time.strftime('%H:%M', time.localtime(now))} に見回り、{n} 本を予約しました" if n \
                        else f"{time.strftime('%H:%M', time.localtime(now))} に見回りました(新しい録画なし)"
                    if a["when"] == "daily" and due:
                        with CONFIG_LOCK:
                            conf = read_config()
                            conf["auto"] = read_auto(conf) | {"last_daily": today}
                            write_config(conf)
            a = read_auto()
            AUTO["next"] = auto_next(a, time.time())
            AUTO["out_dir"] = auto_roots(a)["out"]    # 画面の一覧に自動処理の出力フォルダを出さないため
        except Exception as e:      # フォルダが読めない(NAS が止まっている)など。次の見回りでまた試す
            AUTO["scanning"] = False
            AUTO["last_scan"] = time.time()
            AUTO["msg"] = f"見回りできませんでした: {e}"
            traceback.print_exc()


@app.get("/api/auto")
def auto_get():
    a = read_auto()
    r = auto_roots(a)
    return jsonify(config=a, roots={"media": str(r["media"]), "out": str(r["out"])}, state={"last_scan": AUTO["last_scan"], "next": auto_next(a, time.time()), "msg": AUTO["msg"],
                                    "added": AUTO["added"], "scanning": AUTO["scanning"], "log": AUTO["log"][:30]})


@app.post("/api/auto")
def auto_post():
    """自動処理の設定を保存する。body: AUTO_DEFAULT の項目の一部。scan: true なら今すぐ見回る。"""
    body = request.get_json(silent=True) or {}
    now = time.time()
    with CONFIG_LOCK:
        conf = read_config()
        old = read_auto(conf)
        new = read_auto({"auto": old | {k: v for k, v in body.items() if k in AUTO_DEFAULT and k not in ("since", "last_daily")}})
        roots = auto_check_dirs(new)
        if new["enabled"] and (not old["enabled"] or auto_roots(old)["media"] != roots["media"]):
            new["since"] = now          # オンにした(監視するフォルダを変えた)時刻。これより後に増えた録画が対象
            AUTO["seen"] = {}
        AUTO["out_dir"] = roots["out"]
        if new["when"] == "daily" and (new["time"] != old["time"] or new["when"] != old["when"] or not old["enabled"]):
            # 今日の時刻を過ぎてから設定したときは、次の日から(設定した直後に動き出さないように)
            new["last_daily"] = time.strftime("%Y-%m-%d", time.localtime(now)) if now >= _daily_target(new, now) else ""
        conf["auto"] = new
        write_config(conf)
    if body.get("scan"):
        AUTO["force"] = True
    AUTO["last_scan"] = None if new["when"] == "new" else AUTO["last_scan"]
    AUTO_WAKE.set()
    return auto_get()


@app.errorhandler(400)
@app.errorhandler(403)
@app.errorhandler(404)
@app.errorhandler(409)
@app.errorhandler(500)
def err(e):
    orig = getattr(e, "original_exception", None)
    if e.code == 500 and orig is not None:
        alog.write(f"{request.method} {request.path} でエラー:\n"
                   + "".join(traceback.format_exception(type(orig), orig, orig.__traceback__)), "basic", "エラー")
    elif e.code != 404 or alog.enabled("detail"):
        alog.write(f"{request.method} {request.path} → {e.code} {e.description}", "std" if e.code != 404 else "detail", "応答")
    return jsonify(error=e.description), e.code


def main():
    ap = argparse.ArgumentParser(description="trim_people Web UI")
    ap.add_argument("--dir", help="動画フォルダ(既定: 前回ブラウザで選んだフォルダ、なければ ./videos)")
    ap.add_argument("--out", help="出力フォルダ(既定: <動画フォルダ>/trimmed)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--device", default="auto", help="(上級者向け)PyTorch のデバイスを直接指定: cpu / mps / cuda:0")
    ap.add_argument("--accel", choices=["cpu", "gpu"],
                    help="人物検出に使う装置(既定: 画面で選んだもの)")
    args = ap.parse_args()

    # 二重起動の防止: Windows では同じポートで 2 つ目のサーバーも起動できてしまい、
    # 古いサーバーが応答し続ける(画面だけ新しく、処理は古いまま)ことがあるため先に確かめる
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
        s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
    else:
        # 0.9.225: Mac では前のサーバーが閉じた接続が TIME_WAIT で約 30 秒残り、REUSEADDR が無いと
        # 「使用中」になって画面からの再起動が 10 秒待って失敗していた。動いているサーバー(LISTEN)が
        # あるときは REUSEADDR があっても断られるので、二重起動の防止はそのまま効く
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    t_start = time.time()
    for i in range(20):              # 画面から再起動した直後は前のサーバーの終了を少し待つ
        try:
            s.bind(("127.0.0.1", args.port))
            if i:
                log_event(f"ポート {args.port} が空くのを {time.time() - t_start:.1f} 秒待ちました")
            break
        except OSError as e:
            if i == 19:
                s.close()
                log_event(f"起動できません: ポート {args.port} が {time.time() - t_start:.1f} 秒待っても空きませんでした({e})")
                sys.exit(f"ポート {args.port} はすでに使われています。監視カメラデータ削減がもう起動していないか確認し、"
                         f"古いウィンドウを閉じてから(または Windows / Mac フォルダの stop.bat / stop.command で止めてから)起動し直してください。")
            time.sleep(0.5)
    s.close()

    conf = read_config()
    RATES.update(conf.get("rates") or {})
    KEPT["ratio"] = conf.get("kept_ratio")
    if args.dir:
        media, out = Path(args.dir), Path(args.out) if args.out else None
    elif conf.get("media") and Path(conf["media"]).is_dir():
        media, out = Path(conf["media"]), Path(conf["out"]) if conf.get("out") else None
    else:
        media, out = BASE / "videos", Path(args.out) if args.out else None
    media.mkdir(parents=True, exist_ok=True)
    if out and out.expanduser().resolve() == media.expanduser().resolve():
        print("出力フォルダが動画フォルダと同じなので、動画フォルダの中の trimmed に書き出します(録画の上書きを防ぐため)",
              file=sys.stderr)
        out = None
    CFG["device"] = args.device          # 上級者向け: PyTorch のデバイスを直接指定(auto なら使わない)
    CFG["device_manual"] = args.device != "auto"
    with app.app_context():
        set_dirs(media, out, save=bool(args.dir))

    set_workers(conf.get("workers", 1), save=False)
    set_workers(conf.get("compare_workers", 1), save=False, key="compare_workers")
    set_export_first(conf.get("export_first", True), save=False)
    GPU_INFO.update(tp.gpu_info())
    HWDEC_SUPPORT.update(tp.hwdec_support())
    threading.Thread(target=tp.hw_encoders, daemon=True).start()   # 使える GPU エンコーダーを先に調べておく(約 1 秒)
    set_accel(args.accel or conf.get("accel") or ("gpu" if GPU_INFO["available"] else "cpu"), save=False)
    set_hwdec(conf.get("hwdec", "half" if tp.default_hwdec() else "off"), save=False)
    CFG["chunk_min"] = int(conf.get("chunk_min", 10))
    CFG["keyframe"] = bool(conf.get("keyframe", False))
    tp.set_class_off(conf.get("class_off"))   # 詳細設定の数えない種類(0.9.136)
    CFG["edit_pin"] = conf.get("edit_pin", True) is not False   # 手動で調整した動画は動画ごとの設定で(0.9.192)
    CFG["damage_auto"] = conf.get("damage_auto", True) is not False   # 解析のあとに破損チェックも(0.9.214)
    CFG["export_check"] = conf["export_check"] if conf.get("export_check") in EXPORT_CHECKS else "quick"
    # 再圧縮の音声の時刻の合わせ方(0.9.108)。"camera" で以前(0.9.107 まで)の仕組みに戻す。画面には出さない
    if conf.get("audio_sync") in ("samples", "camera"):
        tp.AUDIO_SYNC = conf["audio_sync"]
    for _ in range(MAX_WORKERS):
        threading.Thread(target=worker, daemon=True).start()
    CFG["update_check"] = conf["update_check"] if conf.get("update_check") in UPDATE_EVERY else UPDATE_DEFAULT
    if isinstance(conf.get("update_last"), dict):
        UPDATE_LAST.update(at=conf["update_last"].get("at") or 0, latest=str(conf["update_last"].get("latest") or ""))
    threading.Thread(target=update_loop, daemon=True).start()  # 新しいバージョンの確認(0.9.204。「しない」なら何もしない)
    threading.Thread(target=auto_loop, daemon=True).start()    # 自動処理の見回り(0.9.82。オフなら何もしない)
    gpu = (f"使える({GPU_INFO['name']})" if GPU_INFO["available"] else f"使えない({GPU_INFO['reason']})")
    print(f"動画フォルダ: {CFG['media']}\n出力フォルダ: {CFG['out']}\n"
          f"GPU: {gpu} / 人物検出: {CFG['accel'].upper()} / 解読に GPU: {dict(off='使わない', half='半分', all='すべて')[CFG['hwdec']]}"
          + (f" / PyTorch デバイス指定: {CFG['device']}" if CFG["device_manual"] else "") + "\n"
          f"→ http://127.0.0.1:{args.port} を開いてください")
    log_event(f"起動しました(バージョン {VERSION}、ポート {args.port}、起動まで {time.time() - _T0:.1f} 秒、"
              f"人物検出 {CFG['accel'].upper()})")
    app.run(host="127.0.0.1", port=args.port, threaded=True)


if __name__ == "__main__":
    main()
