#!/usr/bin/env python3
# 監視カメラデータ削減  Copyright (C) 2026 karry(tkcob)
# SPDX-License-Identifier: AGPL-3.0-or-later  (全文は LICENSE。このプログラムは無保証です)
"""
監視カメラ映像(mp4)から「人が写っていないシーン」を自動で削除するツール。

仕組み:
  1. 動画を一定間隔(既定 0.5 秒)でサンプリングし、YOLO で人物(person)を検出
  2. 人物が写っている時刻の前後に余白(既定 2 秒)を付けて区間化し、近い区間は結合
  3. ffmpeg でその区間だけを切り出して 1 本の mp4 に連結

使い方 (コマンドライン):
  python trim_people.py input.mp4                 # -> input_people.mp4
  python trim_people.py recordings/               # フォルダ内の mp4 を一括処理
  python trim_people.py input.mp4 --dry-run       # 検出区間を表示するだけ
  python trim_people.py input.mp4 --copy          # 再エンコードなしで高速出力(切れ目はキーフレーム単位)

ブラウザから操作する場合は app.py を使ってください。
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Callable, Optional

import cv2

if sys.platform.startswith("win"):
    # Ultralytics の自動インストールを止める。onnxruntime-directml(GPU 用)が入っていると
    # 「onnxruntime が無い」と判断して CPU 版を上書きインストールし、GPU が使えなくなるため
    os.environ.setdefault("YOLO_AUTOINSTALL", "False")
# Ultralytics がインターネットに出ないようにする(0.9.135)。既定のままだと検出のたびに匿名の利用統計
# (モデル名・CPU・Python の版など。映像は含まない)を Google Analytics に送り、PyPI の新しい版も確かめる。
# このツールは録画も利用状況も PC の外に出さないので止める。モデルの初回のダウンロードはこの設定でも動く
os.environ.setdefault("YOLO_OFFLINE", "1")

PERSON_CLASS_ID = 0  # COCO の "person"

# 検出対象の種類(COCO のクラス ID)。解析では 3 種類まとめて検出し、どれを使うかは後から選ぶ
CATEGORIES = {
    "p": ("人", [0]),
    "a": ("動物", [14, 15, 16, 17, 18, 19, 20, 21, 22, 23]),   # 鳥 猫 犬 馬 羊 牛 象 熊 シマウマ キリン
    "v": ("乗り物", [1, 2, 3, 4, 5, 6, 7, 8]),                 # 自転車 車 バイク 飛行機 バス 電車 トラック 船
}
DETECT_CLASSES = sorted(c for _, ids in CATEGORIES.values() for c in ids)
CLASS_CAT = {c: k for k, (_, ids) in CATEGORIES.items() for c in ids}
# 種類ごとの名前(詳細設定の画面に出す。static/segments.js の CLASS_NAME と同じ)
CLASS_NAMES = {0: "人", 1: "自転車", 2: "車", 3: "バイク", 4: "飛行機", 5: "バス", 6: "電車", 7: "トラック", 8: "船",
               14: "鳥", 15: "猫", 16: "犬", 17: "馬", 18: "羊", 19: "牛", 20: "象", 21: "熊", 22: "シマウマ", 23: "キリン"}
# 詳細設定で「数えない」にした種類(0.9.136、ユーザー指定)。動物・乗り物の中の種類だけ(人は外せない)。
# 解析ではいつも全部の種類を記録するので、変えても解析し直さずに区間が変わる。app.py が config.json の
# "class_off" を set_class_off で入れる。static/segments.js の setClassOff と同じ
CLASS_OFF: set = set()


def set_class_off(ids) -> list:
    """数えない種類を入れ替える。動物・乗り物の種類 ID だけを受け付け、並べ替えたリストを返す。"""
    ok = set()
    for c in ids or []:
        try:
            c = int(c)
        except (TypeError, ValueError):
            continue
        if CLASS_CAT.get(c) in ("a", "v"):
            ok.add(c)
    CLASS_OFF.clear()
    CLASS_OFF.update(ok)
    return sorted(ok)
DET_VERSION = 3          # 2: 3 種類の検出 + 動きの量を記録 / 3: 動画の形式(format)も記録(0.9.54、連結書き出し用。2 以前は未解析として扱う)
VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".avi", ".m4v")
ProgressCB = Optional[Callable[[float], None]]


# ---------------------------------------------------------------- 検出 ----

def pick_device(requested: str = "auto") -> str:
    """(旧方式)PyTorch のデバイスを選ぶ。今は resolve_accel() / predict_device() を使う。"""
    if requested != "auto":
        return requested
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda:0"
        if torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


@lru_cache(maxsize=1)
def gpu_info() -> "dict":
    """人物検出に GPU を使えるか(Mac / Windows 共通の窓口)。
    {"available": bool, "backend": "cuda" | "mps" | "dml" | "", "name": 表示名, "reason": 使えない理由}
      cuda: NVIDIA(PyTorch)  mps: Apple シリコン(PyTorch)  dml: Windows の DirectML(AMD・Intel・NVIDIA)"""
    try:
        import torch
        if torch.cuda.is_available():
            return {"available": True, "backend": "cuda", "name": torch.cuda.get_device_name(0), "reason": ""}
        if torch.backends.mps.is_available():
            import platform  # Intel の Mac(非推奨。0.9.138)でも AMD などの GPU で MPS が使えることがある
            name = "Apple シリコンの GPU(MPS)" if platform.machine() == "arm64" else "Mac の GPU(MPS)"
            return {"available": True, "backend": "mps", "name": name, "reason": ""}
    except Exception:
        pass
    if not sys.platform.startswith("win"):
        return {"available": False, "backend": "", "name": "", "reason": "この PC には使える GPU がありません"}
    try:
        import onnxruntime as ort
    except ModuleNotFoundError:
        return {"available": False, "backend": "", "name": "",
                "reason": "onnxruntime-directml が未インストール(Windows フォルダの setup.bat をもう一度実行してください)"}
    except Exception as e:  # noqa: BLE001  入っているが読み込めない(Windows の共通部品が無いなど)
        return {"available": False, "backend": "", "name": "",
                "reason": f"onnxruntime-directml を読み込めません: {str(e)[:160]}" + vcredist_hint(str(e))}
    if "DmlExecutionProvider" not in ort.get_available_providers():
        return {"available": False, "backend": "", "name": "",
                "reason": "DirectML が使えません(onnxruntime-directml を入れてください)"}
    return {"available": True, "backend": "dml", "name": _gpu_name(), "reason": ""}


VCREDIST_URL = "https://aka.ms/vs/17/release/vc_redist.x64.exe"


def vcredist_hint(err: str) -> str:
    """部品の読み込みエラーが、Windows の共通部品(Visual C++ 再頒布可能パッケージ)不足らしいときの案内。"""
    e = err.lower()
    if sys.platform.startswith("win") and ("dll" in e or "winerror 126" in e or "winerror 1114" in e
                                           or "only be initialized once" in e or "c10" in e):
        return f"(Microsoft Visual C++ 再頒布可能パッケージが入っていない可能性があります: {VCREDIST_URL})"
    return ""


def import_check(module: str) -> "str | None":
    """部品を別のプロセスで読み込んでみる(読み込みに失敗すると同じプロセスでは二度と読み込めないため)。
    問題なければ None、失敗したらエラーの最後の行。"""
    try:
        p = subprocess.run([sys.executable, "-c", f"import {module}"], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=180,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except Exception as e:  # noqa: BLE001
        return str(e)
    if p.returncode == 0:
        return None
    lines = [x for x in (p.stderr or "").strip().splitlines() if x.strip()]
    return lines[-1] if lines else f"終了コード {p.returncode}"


def resolve_accel(accel: str) -> str:
    """"auto" を実際の装置("gpu" / "cpu")にする。GPU が使えなければ "cpu"。"""
    if accel in ("auto", "gpu"):
        return "gpu" if gpu_info()["available"] else "cpu"
    return "cpu"


def predict_device(accel: str) -> str:
    """model.predict() に渡す PyTorch のデバイス名。DirectML は ONNX Runtime 側で GPU を使うので "cpu"。"""
    if accel != "gpu":
        return "cpu"
    b = gpu_info()["backend"]
    return {"cuda": "cuda:0", "mps": "mps"}.get(b, "cpu")


def parallel_predict_ok(accel: str) -> bool:
    """モデルを複数用意して、検出の前後処理を並行させてよいか(DirectML のみ実測で効果あり)。
    PyTorch(CPU / CUDA / MPS)は 1 つのモデルを交代で使う(以前どおり)。"""
    return accel == "gpu" and gpu_info()["backend"] == "dml"


def default_hwdec() -> bool:
    """動画の解読に GPU を使う設定の既定値。Windows はオン(7840HS で実測して速い)、
    Mac はオフ(M2 では VideoToolbox での解読がかえって遅かった)。"""
    return sys.platform.startswith("win")


_HWDEC_SUPPORT: "list[dict]" = []


def hwdec_support() -> dict:
    """この PC の OpenCV が動画の読み込み(解読)に GPU を使えるか。{"ok", "label", "reason"}
    Windows は D3D11 で使える(実測済み)。それ以外は小さな試験用の動画を GPU 指定で開いて、実際に GPU で
    解読されたかを確かめる。pip の OpenCV(4.11)は Mac の VideoToolbox に対応しておらず、GPU 指定でも
    黙って CPU で解読していた(2026-11-24 に M2 で確認)。OpenCV が将来対応すれば自動で「使える」になる。"""
    if _HWDEC_SUPPORT:
        return _HWDEC_SUPPORT[0]
    if sys.platform.startswith("win"):
        res = {"ok": True, "label": "D3D11(Windows)", "reason": ""}
    else:
        res = {"ok": False, "label": "", "reason": ("この PC の OpenCV は GPU での読み込み(Mac の VideoToolbox)に対応していません"
                                                   if sys.platform == "darwin" else
                                                   "この PC の OpenCV は GPU での読み込みに対応していません")}
        try:
            import tempfile
            with tempfile.TemporaryDirectory() as d:
                clip = Path(d) / "probe.mp4"
                subprocess.run([find_ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i",
                                "testsrc=size=320x240:rate=10", "-t", "1", "-c:v", "libx264",
                                "-pix_fmt", "yuv420p", str(clip)],
                               check=True, capture_output=True, timeout=30)
                cap = cv2.VideoCapture(str(clip), cv2.CAP_FFMPEG,
                                       [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY])
                ok = cap.isOpened() and cap.grab() and hw_active(cap)
                cap.release()
            if ok:
                res = {"ok": True, "label": "VideoToolbox(Mac)" if sys.platform == "darwin" else "GPU", "reason": ""}
        except Exception as e:  # noqa: BLE001  確かめられなければ使えない扱い(CPU で読み込む)
            res["reason"] += f"(確認できませんでした: {str(e)[:80]})"
    _HWDEC_SUPPORT.append(res)
    return res


_GPU_NAME: "list[str]" = []


def _gpu_name() -> str:
    if not _GPU_NAME:
        try:
            p = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command",
                                "[Console]::OutputEncoding=[Text.Encoding]::UTF8;"
                                "(Get-CimInstance Win32_VideoController).Name -join ' / '"],
                               capture_output=True, text=True, encoding="utf-8", errors="replace",
                               timeout=15, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            _GPU_NAME.append(p.stdout.strip())
        except Exception:
            _GPU_NAME.append("")
    return _GPU_NAME[0]


# GPU(DirectML)が失敗したときの案内。長く動かしたサーバーで失敗し、再起動すると同じ設定で成功した(2026-11-25)
DML_RETRY_HINT = "サーバーを再起動(画面右上の「⟳ 再起動」)すると直ることがあります"


def _sentence(t: str) -> str:
    """文の終わりに「。」を 1 つだけ付ける。"""
    return t.strip().rstrip("。.") + "。"


def _windows_text(e: UnicodeDecodeError) -> str:
    """onnxruntime が Windows の日本語のエラー文(Shift_JIS)を UTF-8 として読めずに出した UnicodeDecodeError から、
    元の文章を読み直す(DirectML の失敗理由がそのままでは「'utf-8' codec can't decode」としか分からないため)。"""
    raw = e.object if isinstance(e.object, (bytes, bytearray)) else b""
    for enc in ("utf-8", "cp932"):
        try:
            return bytes(raw).decode(enc).strip()
        except UnicodeDecodeError:
            continue
    return bytes(raw).decode("cp932", "replace").strip() or str(e)


def _enable_directml():
    """ONNX Runtime のセッションを DirectML(GPU)優先で作るようにする。
    Ultralytics は CUDA が無いと CPU だけを指定するので、そこを DirectML に差し替える。"""
    import onnxruntime as ort
    if getattr(ort.InferenceSession, "_tp_dml", False):
        return
    base = ort.InferenceSession

    import threading

    class DmlSession(base):
        _tp_dml = True
        # DirectML のセッションを複数スレッドから同時に実行すると落ちる(実測)ので、
        # GPU での計算(run)だけを 1 つずつにする。前後の処理(縮小・結果の整理)は並行できる。
        # セッションを作る(__init__)のも同じ鍵で 1 つずつにする: 別のスレッドが計算している最中に作ると
        # プロセスごと落ちる(Segmentation fault・「GPU デバイス インスタンスが中断されています」。7840HS で
        # YOLO11 同士でも再現、2026-12-03 / 0.9.88)。作る途中で run が呼ばれることがあるので RLock
        _run_lock = threading.RLock()

        def run(self, *a, **kw):
            with DmlSession._run_lock:
                try:
                    return super().run(*a, **kw)
                except UnicodeDecodeError as e:
                    raise RuntimeError(f"GPU(DirectML)での計算に失敗しました: {_sentence(_windows_text(e))}{DML_RETRY_HINT}") from None
                except Exception as e:
                    if "DmlExecutionProvider" not in self.get_providers():
                        raise
                    raise RuntimeError(f"GPU(DirectML)での計算に失敗しました: {_sentence(str(e))}{DML_RETRY_HINT}") from e

        def _create_inference_session(self, *a, **kw):
            try:
                return super()._create_inference_session(*a, **kw)
            except UnicodeDecodeError as e:   # このあと onnxruntime が CPU に切り替えて続ける(EP Error の表示)
                raise RuntimeError(f"GPU(DirectML)の準備に失敗しました: {_sentence(_windows_text(e))}{DML_RETRY_HINT}") from None

        def __init__(self, path, sess_options=None, providers=None, **kw):
            if providers == ["CPUExecutionProvider"]:
                providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
                if sess_options is not None:      # DirectML の必須設定
                    sess_options.enable_mem_pattern = False
                    sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            with DmlSession._run_lock:
                super().__init__(path, sess_options, providers=providers, **kw)

    ort.InferenceSession = DmlSession


def onnx_path(name: str) -> Path:
    """GPU 用に変換したモデルの保存先(解像度・枚数は可変なので 1 モデル 1 ファイル)。"""
    p = Path(name)
    if not p.is_absolute():
        p = Path(__file__).resolve().parent / p
    return p.with_name(p.stem + "_dml.onnx")


def load_model(name: str = "yolo26s.pt", accel: str = "cpu"):
    """accel: "cpu" / "gpu"。GPU は CUDA・MPS なら PyTorch のまま(predict の device で指定)、
    DirectML なら ONNX Runtime(初回はモデルを ONNX に変換して保存)。"""
    from ultralytics import YOLO  # 起動を速くするため遅延 import
    if accel != "gpu":
        return YOLO(name)
    info = gpu_info()
    if not info["available"]:
        raise RuntimeError("GPU で検出できません: " + info["reason"])
    if info["backend"] != "dml":
        return YOLO(name)
    out = onnx_path(name)
    if not out.exists():
        print(f"GPU 用にモデルを変換しています({name} → {out.name})…", file=sys.stderr)
        f = YOLO(name).export(format="onnx", dynamic=True, imgsz=640, simplify=True, verbose=False)
        tmp = out.with_suffix(".tmp")
        shutil.move(str(f), tmp)
        tmp.replace(out)
    _enable_directml()
    return YOLO(str(out), task="detect")


def predict_fixed(model, frames: list, batch: int, **kwargs) -> list:
    """いつも batch 枚にそろえて検出する(足りなければ最後の絵を繰り返し、余分な結果は捨てる)。
    DirectML(ONNX Runtime)は枚数が変わると極端に遅い: i3-8130U・UHD 620 で 8 枚 0.8 秒に対し、
    4 枚は毎回 13 秒、5 枚は 49 秒。区切りの最後の端数で数十秒止まり、GPU が休んで見えた原因(2026-11-24)。"""
    n = len(frames)
    if 0 < n < batch:
        frames = frames + [frames[-1]] * (batch - n)
    return model.predict(frames, **kwargs)[:n]


# 動いている ffmpeg(処理キューの一時停止で、プロセスごと止める・再開するため)。
# {pid: (Popen, 起動したスレッドの ID)}。終わったものは list_procs() のときに外す
PROCS: dict = {}
PROCS_LOCK = threading.Lock()
ON_POPEN: "list[Callable]" = []           # 起動したときに呼ぶ(一時停止中なら、すぐ止めるため。app.py が登録)


def _popen(*args, **kw) -> subprocess.Popen:
    p = subprocess.Popen(*args, **kw)
    with PROCS_LOCK:
        PROCS[p.pid] = (p, threading.get_ident())
    for f in ON_POPEN:
        try:
            f(p)
        except Exception:  # noqa: BLE001
            pass
    return p


def list_procs(thread: "int | None" = None) -> "list[subprocess.Popen]":
    """動いている ffmpeg。thread を指定すると、そのスレッドが起動したものだけ。"""
    with PROCS_LOCK:
        for pid in [k for k, (p, _) in PROCS.items() if p.poll() is not None]:
            del PROCS[pid]
        return [p for p, t in PROCS.values() if thread is None or t == thread]


def hw_active(cap) -> bool:
    """開いた動画が実際に GPU の動画回路で解読されているか。GPU で開くよう頼んでも、
    GPU 側の準備に失敗すると OpenCV は何も言わずに CPU での解読に切り替えるので、開いた後に確かめる。"""
    try:
        return cap.get(cv2.CAP_PROP_HW_ACCELERATION) not in (0, -1)
    except Exception:  # noqa: BLE001
        return False


def open_video(video: Path, hwdec: bool = False) -> "cv2.VideoCapture":
    """動画を開く。hwdec=True なら GPU の動画回路で解読(使えなければ CPU で解読。hw_active() で確認できる)。"""
    if hwdec:
        cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG,
                               [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY])
        if cap.isOpened():
            return cap
        cap.release()
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"動画を開けません: {video}")
    return cap


def detect(video: Path, model, *, interval: float = 0.5, imgsz: int = 640,
           device: str = "cpu", batch: int = 8, conf_floor: float = 0.2,
           progress: ProgressCB = None, hwdec: bool = False,
           time_range: "tuple[float, float] | None" = None,
           on_open: "Callable[[bool], None] | None" = None) -> dict:
    """動画を interval 秒ごとに解析し、検出結果と動きの量を返す。

    samples: 何か(人・動物・乗り物)が検出されたサンプルのみ
      [{"t": 秒, "boxes": [[x1, y1, x2, y2, conf, class_id], ...]}]  (座標は 0-1 に正規化)
    motion: すべてのサンプルについて、前のサンプルからの画面の変化量(0-1)
      [[t, 変化した画素の割合], ...]
    時刻は各コマに記録された本当の時刻(CAP_PROP_POS_MSEC)。サンプルは「interval 秒ごとの目盛り」に
    最初に届いたコマ。監視カメラは夜や動きが少ないときにコマの速さを落とす(20 → 10 コマ/秒)ことがあり、
    以前の「コマの番号 ÷ 平均のコマの速さ」では時刻が最大 2 分ずれていた(2026-11-24、室内のカメラで確認)。
    hwdec: 動画の解読(デコード)を GPU の動画回路で行う(Windows: D3D11。Mac は使えない)
    time_range: (開始秒, 終了秒) だけを解析する(分割解析用。plan_chunks() の値)。終了は含まない。
      目盛りは動画の先頭から数えるので、分けても分けなくても同じ目盛りのコマを使う。動きの量のため 1 つ前のサンプルも読む
    on_open: 動画を開いたあと、実際に GPU で解読しているか(True / False)を知らせる
    """
    cap = open_video(video, hwdec)
    hw = hw_active(cap)
    if hwdec and not hw:
        print(f"GPU での解読を開始できなかったため CPU で解読します: {Path(video).name}", file=sys.stderr)
    if on_open:
        on_open(hw)
    t_start, t_pred = time.time(), [0.0]     # 時間の内訳(検出の順番待ちを含む / それ以外 = 主に読み込み)
    stall = {"t": t_start, "max": 0.0, "at": 0.0}   # 読み込みで一番長くかかった 1 回分(検出 8 枚分の読み込み)

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0          # 平均のコマの速さ(長さの計算と、時刻が読めないときだけ使う)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = total / fps if total else 0.0
    eps = 1e-3

    samples: list[dict] = []
    motion: list[list[float]] = []
    frames, times = [], []
    prev_small = None
    t0, t1 = time_range if time_range else (0.0, None)
    t0 = max(0.0, t0)
    end = t1 if t1 is not None else float("inf")
    if t0 > 0:                       # 1 つ前のサンプルの少し前から読む(動きの量の比較用。結果には入れない)
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t0 - interval * 1.5) * 1000)
    grid = lambda t: int((t + eps) // interval)        # 時刻 → 目盛りの番号
    first = -(-int(round(t0 / interval * 1e6)) // 10 ** 6) if t0 > 0 else 0   # t0 以上の最初の目盛り(切り上げ)
    next_k = first - 1 if t0 > 0 else 0                # 次にサンプルを取る目盛り(t0 > 0 なら 1 つ前から)
    span = max(1e-6, (end if t1 is not None else duration or 1.0) - t0)
    mw = 160
    mh = max(1, round(mw * height / width)) if width else 90

    def flush():
        if not frames:
            return
        tp0 = time.time()
        if tp0 - stall["t"] > stall["max"]:
            stall.update(max=tp0 - stall["t"], at=times[0])
        results = predict_fixed(model, frames, batch, classes=DETECT_CLASSES, conf=conf_floor,
                                imgsz=imgsz, device=device, verbose=False)
        t_pred[0] += time.time() - tp0
        stall["t"] = time.time()
        for t, r in zip(times, results):
            if r.boxes is None or len(r.boxes) == 0:
                continue
            xyxy = r.boxes.xyxyn.cpu().tolist()
            confs = r.boxes.conf.cpu().tolist()
            clss = r.boxes.cls.cpu().tolist()
            samples.append({
                "t": round(t, 3),
                "boxes": [[round(v, 4) for v in b] + [round(c, 3), int(k)]
                          for b, c, k in zip(xyxy, confs, clss)],
            })
        frames.clear()
        times.clear()

    # 読み込みの失敗: 録画の壊れた箇所では、Intel の GPU 解読(UHD 620 で確認)が数コマ続けて失敗を返し、
    # その後はまた読める(CPU の解読は崩れた絵を返すだけで失敗しない)。以前は 1 回の失敗で動画の終わりと
    # 見なしていたため、区切りの残りを読まずに終わり、30 分のうち 7 分しか解析されないことがあった。
    # そこで、続けて失敗した回数が一定(約 5 秒分)を超えるか、動画の終わりに達したときだけ終わりとする。
    # さらに、長く読めない(中身が壊れている・0 で埋まっている・ファイルが途中で切れている)のに動画の目次では
    # まだ続きがあるときは、次のキーフレームへ飛んで読めるか試し、読めればそこから続ける(0.9.36。以前は
    # 終わりと見なして残りを解析せず、壊れた所より後ろに映った人が残す区間に入らなかった)。
    # 読めなかった範囲は結果の "unreadable" に [開始秒, 終了秒] で残す
    max_fail = max(30, round(fps * 5))
    fails = 0              # 続けて失敗した回数
    lost = []              # 読めなかったコマの時刻(秒)。報告用
    unreadable: list[list[float]] = []
    keys: "list[float] | None" = None
    resumed = None         # 飛んだ先で読めたとき、読めなくなった時刻
    n = int(cap.get(cv2.CAP_PROP_POS_FRAMES) or 0)     # 読んだコマの数(時刻が読めないときの予備)
    last_t = t0

    def resume(after: float) -> bool:
        """after より後のキーフレームへ順に飛び、読めるところを探す(見つかれば 1 コマ読んだ状態で True)。"""
        nonlocal keys
        if keys is None:
            try:
                keys = keyframe_times(find_ffmpeg(), Path(video))
            except Exception:
                keys = []
        for k in keys:
            if k <= after + 0.5:
                continue
            if k >= end - eps:
                return False
            cap.set(cv2.CAP_PROP_POS_MSEC, (k + 0.001) * 1000)
            for _ in range(3):
                if cap.grab():
                    return True
        return False

    try:
        pending = False        # resume() で読んだコマがある
        while True:
            if pending:
                pending = False
            elif not cap.grab():
                fails += 1
                lost.append(last_t)
                if duration and last_t >= duration - 1.0:
                    break
                if fails >= max_fail:
                    if resume(last_t):
                        resumed, fails, pending = last_t, 0, True
                        continue
                    if duration and duration - last_t > 2.0:     # 最後まで読めない(途中で切れている など)
                        unreadable.append([round(last_t, 2), round(min(duration, end), 2)])
                    break
                continue
            fails = 0
            n += 1
            ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            t = ms / 1000 if ms and ms > 0 else (n - 1) / fps
            if resumed is not None:
                unreadable.append([round(resumed, 2), round(t, 2)])
                lost = [x for x in lost if x < resumed]
                resumed = None
            last_t = t
            if t >= end - eps:
                break
            k = grid(t)
            if k < next_k:           # まだ次の目盛りに届いていない
                continue
            ok, frame = cap.retrieve()
            if not ok:
                continue
            next_k = k + 1           # 目盛りを飛び越えた(コマが抜けた)ときも 1 つだけ取る
            small = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(frame, (mw, mh)), cv2.COLOR_BGR2GRAY), (5, 5), 0)
            if t < t0 - eps:         # 1 つ前のサンプル: 動きの比較の基準にするだけ
                prev_small = small
                next_k = max(next_k, first)
                continue
            frames.append(frame)
            times.append(t)
            # 動きの量: 縮小・ぼかした白黒画像を前のサンプルと比べ、変化した画素の割合
            score = 0.0 if prev_small is None else float((cv2.absdiff(small, prev_small) > 25).mean())
            motion.append([round(t, 3), round(score, 4)])
            prev_small = small
            if len(frames) >= batch:
                flush()
                if progress:
                    progress(min((t - t0) / span, 1.0))
        flush()
    finally:
        cap.release()
    # 本当の終わりで出た失敗(打ち切りまでの分)は数えない
    if fails:
        lost = lost[:-fails]
    if lost:
        print(f"[読めないコマ] {Path(video).name} {len(lost)} コマ(壊れた箇所を飛ばして続けました。"
              f"最初 {int(lost[0] // 60)}分{int(lost[0] % 60):02d}秒付近)", file=sys.stderr)
    wall = time.time() - t_start
    # 遅さの原因を調べるための内訳(サーバーの画面に出る): 検出 = 人物検出(順番待ちを含む)、読み込み = それ以外
    print(f"[内訳] {Path(video).name} {int(t0 // 60)}分〜 解読:{'GPU' if hw else 'CPU'} "
          f"全体 {wall:.1f}秒 = 検出 {t_pred[0]:.1f}秒 + 読み込みなど {wall - t_pred[0]:.1f}秒"
          f"(読み込みの最長 {stall['max']:.1f}秒: 動画の {int(stall['at'] // 60)}分{int(stall['at'] % 60):02d}秒付近)", file=sys.stderr)
    if progress:
        progress(1.0)
    return {
        "duration": duration or last_t, "fps": fps, "width": width,
        "height": height, "interval": interval, "conf_floor": conf_floor,
        "version": DET_VERSION, "samples": samples, "motion": motion, "timing": "pts",
        "unreadable": unreadable,
    }


KF_PROBE_SEC = 60.0   # キーフレーム方式が使えるかを先に確かめるときに読む長さ(秒。0.9.183)


def keyframe_usable(ffmpeg: str, src: Path, interval: float, duration: float) -> bool:
    """最初の KF_PROBE_SEC 秒のキーフレームだけを見て、キーフレーム方式が使える録画か(0.9.183、ユーザー指定)。
    キーの間隔が解析間隔より長すぎる録画(例: 3 秒おきのキーで 1 秒間隔)では keyframe_plan が None になり、全フレーム方式に
    なる。それなのに先にファイルを最後まで読んでキーの時刻を調べていた(遠くの NAS で 30 分 64 MB に約 38 秒の無駄)。
    短い録画(確かめる長さの 2 倍以下)は確かめずに True(全体を読んでも短い)。使えると判断したときは今までどおり全体を調べる"""
    if duration <= KF_PROBE_SEC * 2:
        return True
    keys = keyframe_times(ffmpeg, src, limit=KF_PROBE_SEC)
    return keyframe_plan(keys, interval, 0.0, KF_PROBE_SEC) is not None


def keyframe_plan(keys: "list[float]", interval: float, t0: float, t1: float):
    """キーフレーム方式の計画。戻り値: (使うキーフレームの時刻, 全フレームで補う区間 [(開始秒, 終了秒)])。
    補う区間が多すぎる(キー間隔が解析間隔より長い録画)なら None(= 全フレーム方式を使う)。
    - キー間隔が解析間隔より短ければ、間隔を空けて間引く(例: 解析 2 秒・キー 1 秒 → 1 つおき)
    - キーとキーの間が「解析間隔の 2 倍 + 少し」より空いている所は、その間を全フレームで読んで補う
      (1 秒間隔なら 2 秒の空きはそのまま、3 秒以上の空きを補う。前後の余白があるので 2 秒の空きは影響しない)"""
    ks = [k for k in keys if t0 - 1e-6 <= k < t1 - 1e-6]
    if not ks:
        return None
    use: list[float] = []
    for k in ks:
        if not use or k - use[-1] >= interval * 0.95:
            use.append(k)
    limit = interval * 2 + 0.3
    fills = []
    bounds = [t0] + use + [t1]
    for a, b in zip(bounds, bounds[1:]):
        if b - a > limit:
            fills.append((a, b))
    filled = sum(b - a for a, b in fills)
    if filled > (t1 - t0) * 0.5:          # 半分以上を補うなら、最初から全フレームで読む方が速い
        return None
    return use, fills


# キーフレーム方式で GPU 解読に使う ffmpeg の方法(Windows のみ。Mac は「読み込みに GPU」自体を使わない)
KF_HWACCEL = "d3d11va" if sys.platform.startswith("win") else None


def detect_keyframes(video: Path, model, *, interval: float = 1.0, imgsz: int = 640,
                     device: str = "cpu", batch: int = 8, conf_floor: float = 0.2,
                     progress: ProgressCB = None, hwdec: bool = False,
                     time_range: "tuple[float, float] | None" = None, keys: "list[float] | None" = None,
                     width: int = 0, on_open: "Callable[[bool], None] | None" = None) -> "dict | None":
    """キーフレームだけを解読して解析する(キー間隔が長い所は全フレームで補う)。detect() と同じ形の結果。
    キーフレームはそれだけで絵になるので、間のフレームを解読しなくてよい(1 秒間隔のキーなら解読量は約 1/15〜1/20)。
    フレームは元の解像度のまま受け取る(width で縮小もできるが、1280 に縮めると遠くの小さな人の確信度が
    0.28 → 0.16 に下がり、しきい値ぎりぎりの人を見逃した。全フレーム方式と同じ結果にするため縮小しない)。
    この録画に向かない(キー間隔が長すぎる)場合は None を返すので、detect() を使うこと。
    hwdec: キーフレームの解読も GPU で行う(Windows の D3D11。ffmpeg の -hwaccel d3d11va)。H.265 のキーフレームは
      重く、CPU だと全フレームを GPU で読むより遅かった(7840HS・2560×1440 で 5 分ぶん 14.0 秒 → GPU 3.8 秒)。
      GPU の準備に失敗すると ffmpeg が自動で CPU で解読し、on_open(False) で知らせる
    on_open: 実際に GPU で解読しているか(True / False)を知らせる(detect() と同じ)"""
    import threading
    import numpy as np
    ffmpeg = find_ffmpeg()
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    duration = total / fps if total else 0.0
    t0, t1 = time_range if time_range else (0.0, duration + 1)
    t1 = min(t1, duration + 1)
    keys = keys if keys is not None else keyframe_times(ffmpeg, video)
    plan = keyframe_plan(keys, interval, t0, t1)
    if plan is None:
        return None
    use, fills = plan
    import bisect
    taken: set = set()

    if not w0 or not h0:
        return None
    if width and width < w0:
        w, h = width, max(2, round(width * h0 / w0 / 2) * 2)
        vscale = f",scale={w}:{h}"
    else:
        w, h, vscale = w0, h0, ""
    mw = 160
    mh = max(1, round(mw * h0 / w0)) if w0 else 90
    hw = bool(hwdec) and KF_HWACCEL is not None
    cmd = [ffmpeg, "-hide_banner", "-nostats", "-skip_frame", "nokey"]
    if hw:     # 解読した絵は自動で CPU 側に戻る(-hwaccel_output_format を付けない)ので、後の処理は CPU と同じ
        cmd += ["-hwaccel", KF_HWACCEL]
    if t0 > 0:
        cmd += ["-ss", f"{max(0.0, t0 - 0.05):.3f}"]
    cmd += ["-copyts", "-i", str(video), "-an", "-map", "0:v:0"]
    if t1 <= duration:
        cmd += ["-to", f"{t1:.3f}"]
    # 受け渡しは BGR のまま(全フレーム方式の OpenCV と同じ色変換)。NV12 で渡してこちらで変換すると
    # 1 本では速い(1.2 → 1.6 倍)が、色の変換が少し違い、しきい値ぎりぎりの検出がずれた(屋外で取りこぼし 4 → 15 秒)
    cmd += ["-vf", f"showinfo{vscale},format=bgr24", "-fps_mode", "passthrough",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = _popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    pts: list[float] = []
    if on_open:
        on_open(hw)

    def read_err():                          # showinfo の時刻(stderr は必ず読み続ける)
        nonlocal hw
        for line in iter(p.stderr.readline, b""):
            m = re.search(rb"pts_time:([\d.]+)", line)
            if m:
                pts.append(float(m.group(1)))
            elif hw and (b"Failed setup for format" in line or b"hwaccel initialisation returned error" in line):
                hw = False                   # GPU の準備に失敗(ffmpeg は CPU で続ける)
                print(f"GPU での解読を開始できなかったため CPU で解読します: {Path(video).name}", file=sys.stderr)
                if on_open:
                    on_open(False)
    th = threading.Thread(target=read_err, daemon=True)
    th.start()

    samples: list[dict] = []
    motion: list[list[float]] = []
    frames, times = [], []
    prev_small = None
    span = max(1e-6, t1 - t0)
    share = 1.0 - min(0.9, sum(b - a for a, b in fills) / span)   # 進み具合のうちキーフレームの分

    def flush():
        if not frames:
            return
        results = predict_fixed(model, frames, batch, classes=DETECT_CLASSES, conf=conf_floor,
                                imgsz=imgsz, device=device, verbose=False)
        for t, r in zip(times, results):
            if r.boxes is None or len(r.boxes) == 0:
                continue
            samples.append({"t": round(t, 3), "boxes": [
                [round(v, 4) for v in b] + [round(c, 3), int(k)]
                for b, c, k in zip(r.boxes.xyxyn.cpu().tolist(), r.boxes.conf.cpu().tolist(),
                                   r.boxes.cls.cpu().tolist())]})
        frames.clear()
        times.clear()

    size = w * h * 3
    n = 0
    try:
        while True:
            buf = p.stdout.read(size)
            if len(buf) < size:
                break
            # showinfo の行が追いつくのを少し待つ(フレームと時刻を対応させる)
            for _ in range(200):
                if len(pts) > n:
                    break
                time.sleep(0.005)
            t = pts[n] if len(pts) > n else None
            n += 1
            if t is None or not (t0 - 1e-3 <= t < t1 - 1e-3):
                continue
            # 使うキーフレームか(パケットの時刻と表示の時刻は丸めが違うことがあるので近さで判定)
            i = bisect.bisect_left(use, t - 0.02)
            if i >= len(use) or abs(use[i] - t) > 0.02 or use[i] in taken:
                continue
            taken.add(use[i])
            frame = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            frames.append(frame)
            times.append(t)
            small = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(frame, (mw, mh)), cv2.COLOR_BGR2GRAY), (5, 5), 0)
            score = 0.0 if prev_small is None else float((cv2.absdiff(small, prev_small) > 25).mean())
            motion.append([round(t, 3), round(score, 4)])
            prev_small = small
            if len(frames) >= batch:
                flush()
                if progress:
                    progress(min((t - t0) / span, 1.0) * share)
        flush()
    except BaseException:
        p.kill()
        raise
    finally:
        p.stdout.close()
        p.wait()
        th.join(timeout=5)

    # キー間隔が長い所を全フレームで補う(本当の時刻で目盛りを取る detect() に任せる)。
    # 中身が壊れた所はキーフレームの印も読めずキー間隔が長く見えるので、ここで補う側に回る(読めなかった範囲も受け取る)
    fill_unread: list[list[float]] = []
    done_fill = 0.0
    for a, b in fills:
        if b - a < interval:
            continue

        def sub(pp, a=a, b=b):
            if progress:
                progress(share + (1 - share) * min(1.0, (done_fill + pp * (b - a)) / max(1e-6, sum(y - x for x, y in fills))))
        d = detect(video, model, interval=interval, imgsz=imgsz, device=device, batch=batch,
                   conf_floor=conf_floor, progress=sub, hwdec=hwdec, time_range=(a, b))
        lo, hi = a + interval * 0.5, b - interval * 0.5        # キーフレームと近すぎるものは除く
        samples += [s for s in d["samples"] if lo <= s["t"] <= hi]
        motion += [m for m in d["motion"] if lo <= m[0] <= hi]
        fill_unread += d.get("unreadable", [])
        done_fill += b - a
    samples.sort(key=lambda s: s["t"])
    motion.sort(key=lambda m: m[0])
    # 読めなかったキーフレームが 2 枚以上続く所(中身が壊れている など)を "unreadable" に残す(0.9.36)
    unreadable: list[list[float]] = list(fill_unread)
    run: list[float] = []
    for k in [k for k in use if t0 - 1e-3 <= k < t1 - 1e-3] + [None]:
        if k is not None and k not in taken:
            run.append(k)
            continue
        if len(run) >= 2:
            unreadable.append([round(run[0], 2), round(k if k is not None else min(duration or run[-1], t1), 2)])
        run = []
    unreadable.sort()
    if progress:
        progress(1.0)
    return {
        "unreadable": unreadable,
        "duration": duration, "fps": fps, "width": w0, "height": h0, "interval": interval,
        "conf_floor": conf_floor, "version": DET_VERSION, "samples": samples, "motion": motion,
        "read": "keyframe", "timing": "pts", "keyframes_used": len(use), "filled": [[round(a, 2), round(b, 2)] for a, b in fills],
    }


def plan_chunks(video: Path, interval: float, chunk_sec: float) -> "list[tuple[float, float]]":
    """分割解析の区切り [(開始秒, 終了秒), ...](終了は含まない)。区切りはサンプルの目盛り(interval の倍数)に
    そろえ、長さをほぼ均等にする(例: 29 分を 10 分単位 → 約 9.7 分 × 3)。最後の区切りは動画の終わりまで。
    時刻で区切るので、途中でコマの速さが変わる録画でも区切りの位置がずれない。分割しないなら 1 つだけ。"""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    duration = total / fps if total else 0.0
    tail = duration + 60.0                   # 終わりは少し余裕を持たせる(長さの見積もりが短めでも取りこぼさない)
    n = max(1, round(duration / chunk_sec)) if chunk_sec > 0 and duration else 1
    if n == 1:
        return [(0.0, tail)]
    marks = int(duration // interval) + 1    # 目盛りの数
    bounds = [round(marks * i / n) * interval for i in range(n)] + [tail]
    return [(a, b) for a, b in zip(bounds, bounds[1:]) if b > a]


def merge_chunks(parts: "list[dict]") -> dict:
    """分割解析の結果(区切りの順)を 1 つにまとめる。"""
    det = dict(parts[0])
    det["samples"] = [x for p in parts for x in p["samples"]]
    det["motion"] = [x for p in parts for x in p["motion"]]
    det["duration"] = max(p["duration"] for p in parts)
    reads = {p.get("read", "all") for p in parts}
    det["read"] = reads.pop() if len(reads) == 1 else "mixed"
    det["filled"] = [f for p in parts for f in p.get("filled", [])]
    un: list[list[float]] = []
    for a, b in sorted(u for p in parts for u in p.get("unreadable", [])):   # 区切りをまたぐ範囲はつなげる
        if un and a <= un[-1][1] + 1.0:
            un[-1][1] = max(un[-1][1], b)
        else:
            un.append([a, b])
    det["unreadable"] = un
    return det


def box_category(b) -> str:
    """枠の種類("p"/"a"/"v")。以前の解析結果(クラス ID なし)は人とみなす。数えない種類(CLASS_OFF)は ""。"""
    if len(b) <= 5:
        return "p"
    c = int(b[5])
    return "" if c in CLASS_OFF else CLASS_CAT.get(c, "")


def in_poly(x: float, y: float, pts) -> bool:
    """点が多角形(pts = [[x, y], ...])の中か(交差の数で調べる)。static/segments.js の inPoly と同じ計算。"""
    inside = False
    j = len(pts) - 1
    for i in range(len(pts)):
        xi, yi = pts[i]
        xj, yj = pts[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def in_roi(b, roi, pt: str = "center") -> bool:
    """枠が検出する範囲(0〜1)のどれかに入るか。空なら画面全体。static/segments.js の inRoi と同じ。
    roi の 1 つは四角 [x1, y1, x2, y2](0.9.70 まで)か多角形 [[x, y], [x, y], ...](0.9.71 から。3 点以上)。
    pt: 枠のどこで判断するか。"center"(枠の中心)/ "foot"(足元 = 枠の下の辺の真ん中。斜めに見下ろすカメラで
    地面を囲むとき向け。0.9.71)"""
    if not roi:
        return True
    cx = (b[0] + b[2]) / 2
    cy = b[3] if pt == "foot" else (b[1] + b[3]) / 2
    return any(in_poly(cx, cy, r) if isinstance(r[0], (list, tuple)) else (r[0] <= cx <= r[2] and r[1] <= cy <= r[3])
               for r in roi)


def _in_region(x: float, y: float, r) -> bool:
    return in_poly(x, y, r) if isinstance(r[0], (list, tuple)) else (r[0] <= x <= r[2] and r[1] <= y <= r[3])


def in_ignore(b, roi_ex) -> bool:
    """枠が無視する範囲(0.9.84)のどれかに「まるごと」入っているか(枠の 4 つの角がすべて同じ範囲の中)。
    検出する範囲と逆に、人と間違えられる置物などを囲んで外すためのもの。まるごとで判断するので、範囲より大きく写る
    (近くを通る)人は外さない。static/segments.js の inIgnore と同じ"""
    if not roi_ex:
        return False
    x1, y1, x2, y2 = b[:4]
    corners = ((x1, y1), (x2, y1), (x2, y2), (x1, y2))
    return any(all(_in_region(x, y, r) for x, y in corners) for r in roi_ex)


# 止まっている乗り物を無視(0.9.188、ユーザー指定): 前後 STILL_SEC 秒以内の別の時刻に、同じ位置・同じ大きさ
# (重なり IoU が STILL_IOU 以上)の乗り物の枠があれば、その枠を数えない(最初と今回のどちらも)。比べる相手は
# 解析結果にある乗り物の枠すべて(しきい値より低いものも)。屋外で物を車と間違え続けるもの向け。玄関横の録画で
# 誤検出の枠は前の枠と 0.93 以上重なり、走っている車はほとんど重ならなかった(SPEC 4)。static/segments.js と同じ
STILL_SEC = 30.0
STILL_IOU = 0.8


def box_iou(a, b) -> float:
    """2 つの枠の重なり(重なった面積 ÷ 合わせた面積。0〜1)。static/segments.js の iou と同じ計算"""
    ix = min(a[2], b[2]) - max(a[0], b[0])
    iy = min(a[3], b[3]) - max(a[1], b[1])
    if ix <= 0 or iy <= 0:
        return 0.0
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def still_boxes(det: dict) -> set:
    """止まっている乗り物の枠(サンプルの番号, 枠の番号)の集まり。static/segments.js の stillSet と同じ"""
    samples = det["samples"]
    veh = [[(k, b) for k, b in enumerate(s["boxes"]) if box_category(b) == "v"] for s in samples]
    out = set()
    for i, s in enumerate(samples):
        if not veh[i]:
            continue
        t = s["t"]
        for j in range(i + 1, len(samples)):      # 後ろの時刻とだけ比べ、合えば両方に印(前とは前の番で比べ済み)
            if samples[j]["t"] - t > STILL_SEC:
                break
            for k, b in veh[i]:
                for k2, b2 in veh[j]:
                    if box_iou(b, b2) >= STILL_IOU:
                        out.add((i, k))
                        out.add((j, k2))
    return out


def hit_times(det: dict, conf: float = 0.4, min_box: float = 0.0, targets: str = "p",
              motion: str = "off", motion_thr: float = 0.02, roi=None, conf_by: "dict | None" = None,
              roi_pt: str = "center", roi_ex=None, still_v: bool = False) -> list[float]:
    """残す対象のサンプル時刻。static/segments.js の hits と同じ判定。
    conf: しきい値(人。conf_by に無い種類もこの値)
    conf_by: 種類ごとのしきい値 {"a": 動物, "v": 乗り物}(無ければ conf と同じ)
    targets: 検出対象 "p"(人) "a"(動物) "v"(乗り物) の組み合わせ
    motion: "off"(検出対象のみ) / "or"(検出対象 または 動き) / "only"(動きのみ)
    motion_thr: 画面のこの割合以上が変化したら「動きあり」
    roi: 検出する範囲(in_roi)。動きの量は画面全体のまま(範囲を変えても再解析しないため)
    roi_pt: 範囲に入るかを枠のどこで判断するか("center" / "foot")
    roi_ex: 無視する範囲(in_ignore。0.9.84)。この中にまるごと入る枠は数えない
    still_v: 止まっている乗り物を無視する(still_boxes。0.9.188)"""
    hits = set()
    if motion != "only":
        still = still_boxes(det) if still_v and "v" in targets else set()
        for i, s in enumerate(det["samples"]):
            for k, b in enumerate(s["boxes"]):
                if (i, k) in still:
                    continue
                x1, y1, x2, y2, c = b[:5]
                cat = box_category(b)
                if cat and cat in targets and c >= (conf_by or {}).get(cat, conf) and (x2 - x1) * (y2 - y1) >= min_box                         and in_roi(b, roi, roi_pt) and not in_ignore(b, roi_ex):
                    hits.add(s["t"])
                    break
    if motion in ("or", "only"):
        hits.update(t for t, sc in det.get("motion") or [] if sc >= motion_thr)
    return sorted(hits)


EDIT_EPS = 0.001   # 手動の調整は 3 桁に丸めて保存するので、これ以内の隙間は接しているとみなす(segments.js と同じ)


def edit_segments(segs, edits: "dict | None", duration: float) -> "list[tuple[float, float, bool]]":
    """手動の調整(0.9.73)を自動の区間に当てる。static/segments.js の edit と同じ計算(同じ順番)。
    edits = {"add": [[s, e], ...](この時間も残す), "cut": [[s, e], ...](この時間は消す),
             "off": [[s, e], ...](この時間に重なる区間は書き出さない = 区間のチェックを外したもの)}(秒。動画ごとに保存)
    戻り値: [(始まり, 終わり, 書き出さないか), ...]。自動の区間と add をつなげ(重なる・接するものは 1 つに)、cut を
    順に引き、0.05 秒より短いものは捨てる。時刻で覚えるので、設定を変えて自動の区間が変わっても調整は残る"""
    e_ = edits or {}
    items = [(float(s), float(e)) for s, e in segs]
    items += [(max(0.0, float(s)), min(float(duration), float(e))) for s, e in e_.get("add") or []]
    merged: list[list[float]] = []
    for s, e in sorted(items):
        if e <= s:
            continue
        if merged and s <= merged[-1][1] + EDIT_EPS:          # 丸めの誤差(15.010000000000002 と 15.01)でも接する
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    for cs, ce in e_.get("cut") or []:
        cs, ce = float(cs), float(ce)
        nxt = []
        for s, e in merged:
            if ce <= s or cs >= e:
                nxt.append([s, e])
                continue
            if cs > s:
                nxt.append([s, cs])
            if ce < e:
                nxt.append([ce, e])
        merged = nxt
    off = [(float(s), float(e)) for s, e in e_.get("off") or []]
    return [(s, e, any(os_ < e and oe > s for os_, oe in off)) for s, e in merged if e - s >= 0.05]


def apply_edits(segs, edits: "dict | None", duration: float) -> "list[tuple[float, float]]":
    """手動の調整を当てた、書き出す区間(edit_segments のうち書き出すもの)。調整が無ければそのまま。"""
    if not edits or not any(edits.get(k) for k in ("add", "cut", "off")):
        return [(float(s), float(e)) for s, e in segs]
    return [(s, e) for s, e, off in edit_segments(segs, edits, duration) if not off]


def build_segments(det: dict, *, conf: float = 0.4, min_box: float = 0.0,
                   pad_before: float = 2.0, pad_after: float = 2.0,
                   merge_gap: float = 3.0, min_segment: float = 0.0, targets: str = "p",
                   motion: str = "off", motion_thr: float = 0.02, roi=None,
                   conf_by: "dict | None" = None, roi_pt: str = "center", roi_ex=None,
                   still_v: bool = False) -> list[tuple[float, float]]:
    """検出結果 → 前後余白付きの区間に変換し、近い区間を結合。static/segments.js の build と同じ。"""
    duration, interval = det["duration"], det["interval"]
    segs: list[list[float]] = []
    for t in hit_times(det, conf, min_box, targets, motion, motion_thr, roi, conf_by, roi_pt, roi_ex, still_v):
        s = max(0.0, t - pad_before)
        e = min(duration, t + interval + pad_after)
        if segs and s - segs[-1][1] <= merge_gap:
            segs[-1][1] = max(segs[-1][1], e)
        else:
            segs.append([s, e])
    return [(s, e) for s, e in segs if e - s >= min_segment]


# ---------------------------------------------------------------- 出力 ----

# 確認済みの ffmpeg の版(上と真ん中の数。0.9.107 で 7.1 → 9.0。Windows の 9.0.2 と Mac の 9.0 は同じ扱い)。
# imageio-ffmpeg(requirements.txt)に同梱の版。M2・Core i3-8130U・Ryzen 7 7840HS で比べた結果は SPEC 9.5
FFMPEG_VERIFIED = "9.0"


def find_ffmpeg() -> str:
    """使う ffmpeg。0.9.107 から、pip で入れた imageio-ffmpeg の同梱版を先に使う(以前は PATH の ffmpeg が先で、
    Homebrew などの別の版を黙って使っていた)。PATH の ffmpeg は imageio-ffmpeg が無いときの予備だけ。
    試験で別の版を使うときは、環境変数 TP_FFMPEG に ffmpeg のファイルの場所を指定する(版の比較など)。"""
    exe = os.environ.get("TP_FFMPEG")
    if exe and os.path.isfile(exe):
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    raise RuntimeError("ffmpeg が見つかりません。Windows フォルダの setup.bat(Mac は Mac フォルダの setup.command)をもう一度実行して、"
                       "imageio-ffmpeg を入れてください。")


def ffmpeg_version(ffmpeg: str) -> str:
    """ffmpeg の版の文字(例 "9.0.2-essentials_build-www.gyan.dev")。分からなければ ""。"""
    try:
        p = subprocess.run([ffmpeg, "-hide_banner", "-version"], capture_output=True, text=True, timeout=15,
                           encoding="utf-8", errors="replace")
        line = (p.stdout.splitlines() or [""])[0]
        return line.replace("ffmpeg version ", "").split(" Copyright")[0].strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def ffmpeg_version_ok(ver: str) -> bool:
    """確認済みの版(FFMPEG_VERIFIED)と、上と真ん中の数が同じか(9.0.2 も 9.0 も 9.0 系)。"""
    m = re.match(r"n?(\d+)\.(\d+)", ver or "")
    return bool(m) and f"{m.group(1)}.{m.group(2)}" == FFMPEG_VERIFIED


def has_audio(ffmpeg: str, video: Path) -> bool:
    p = subprocess.run([ffmpeg, "-hide_banner", "-i", str(video)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    return "Audio:" in p.stderr


# MP4 にそのまま(コピーで)入れられる音声の形式
MP4_AUDIO = {"aac", "mp3", "alac", "ac3", "eac3", "opus", "flac"}


def audio_format(ffmpeg: str, video: Path) -> "tuple[int, str] | None":
    """最初の音声の (サンプリング周波数, チャンネル配置 "mono" / "stereo")。無ければ None。"""
    p = subprocess.run([ffmpeg, "-hide_banner", "-i", str(video)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    m = re.search(r"Audio: [^,]+, (\d+) Hz, ([\w.()]+)", p.stderr)
    return (int(m.group(1)), "mono" if m.group(2) == "mono" else "stereo") if m else None


def media_format(ffmpeg: str, video: Path) -> dict:
    """動画の形式(連結書き出しで「同じ形式か」を見るため。解析の結果に format として記録、0.9.54)。
    {"vcodec": "hevc", "width": 2560, "height": 1440, "pix_fmt": "yuv420p", "profile": "Main",
     "acodec": "aac" | None, "ar": 16000 | None, "ac": "mono" | "stereo" | None}"""
    p = subprocess.run([ffmpeg, "-hide_banner", "-i", str(video)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = {"vcodec": None, "width": None, "height": None, "pix_fmt": None, "profile": None,
           "acodec": None, "ar": None, "ac": None}
    m = re.search(r"Video: (\w+)(?: \(([^)]*)\))?[^,\n]*, (\w+)[^\n]*?, (\d{2,5})x(\d{2,5})", p.stderr)
    if m:
        out.update(vcodec=m.group(1), profile=m.group(2), pix_fmt=m.group(3),
                   width=int(m.group(4)), height=int(m.group(5)))
    m = re.search(r"Audio: (\w+)[^\n]*?, (\d+) Hz, ([\w.()]+)", p.stderr)
    if m:
        out.update(acodec=m.group(1), ar=int(m.group(2)), ac="mono" if m.group(3) == "mono" else "stereo")
    return out


def parse_media_info(text: str) -> dict:
    """ffmpeg -i の表示から、画面に出す動画の情報を取り出す(0.9.72。分からない項目は None)。
    {"container", "duration", "kbps", "created", "video": {codec, profile, tag, pix_fmt, width, height, fps, kbps} | None,
     "audio": {codec, profile, rate, channels, kbps} | None}"""
    def num(pat, s, conv=float):
        m = re.search(pat, s)
        return conv(m.group(1)) if m else None
    out = {"container": None, "duration": None, "kbps": None, "created": None, "video": None, "audio": None}
    m = re.search(r"Input #0, ([^,\n]+)", text)
    if m:
        out["container"] = m.group(1)
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", text)
    if m:
        out["duration"] = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    out["kbps"] = num(r"Duration:[^\n]*bitrate: (\d+) kb/s", text, int)
    m = re.search(r"creation_time\s*: (\S+)", text)
    if m:
        out["created"] = m.group(1)
    line = next((ln for ln in text.splitlines() if re.search(r"Stream #\S+.*?: Video: ", ln)), None)
    if line:
        m = re.search(r"Video: (\w+)(?: \(([^)]*)\))?(?: \((\w+) / 0x[0-9A-Fa-f]+\))?(?:, (\w+))?", line)
        size = re.search(r", (\d{2,5})x(\d{2,5})", line)
        out["video"] = {"codec": m.group(1), "profile": m.group(2), "tag": m.group(3), "pix_fmt": m.group(4),
                        "width": int(size.group(1)) if size else None, "height": int(size.group(2)) if size else None,
                        "fps": num(r", ([\d.]+) fps", line), "kbps": num(r", (\d+) kb/s", line, int)}
    line = next((ln for ln in text.splitlines() if re.search(r"Stream #\S+.*?: Audio: ", ln)), None)
    if line:
        m = re.search(r"Audio: (\w+)(?: \(([^)]*)\))?", line)
        ch = re.search(r"Hz, ([^,]+),", line)
        out["audio"] = {"codec": m.group(1), "profile": m.group(2) if m.group(2) and " / " not in m.group(2) else None,
                        "rate": num(r", (\d+) Hz", line, int), "channels": ch.group(1).strip() if ch else None,
                        "kbps": num(r", (\d+) kb/s", line, int)}
    return out


def media_info(ffmpeg: str, video: Path) -> dict:
    """動画の情報(解像度・圧縮の形式・コマの速さ・ビットレート・音声など。parse_media_info)。"""
    p = subprocess.run([ffmpeg, "-hide_banner", "-i", str(video)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    return parse_media_info(p.stderr)


def video_codec(ffmpeg: str, video: Path) -> "str | None":
    """最初の映像の形式名(例 "hevc", "h264")。映像が無ければ None。"""
    p = subprocess.run([ffmpeg, "-hide_banner", "-i", str(video)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    m = re.search(r"Video: (\w+)", p.stderr)
    return m.group(1) if m else None


def audio_codec(ffmpeg: str, video: Path) -> "str | None":
    """最初の音声の形式名(例 "aac", "pcm_mulaw")。音声が無ければ None。"""
    p = subprocess.run([ffmpeg, "-hide_banner", "-i", str(video)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    m = re.search(r"Audio: (\w+)", p.stderr)
    return m.group(1) if m else None


def _run(cmd: list[str], total: float = 0.0, progress: ProgressCB = None):
    """ffmpeg を実行。total(出力秒数)が分かれば進捗を通知。"""
    import threading
    from collections import deque
    # -max_error_rate 1.0: 解読エラーの多い録画(中身が大きく壊れている など)でも最後まで書き出す。
    # 既定(2/3)を超えると ffmpeg は最後に「Conversion failed!」で失敗扱いになり、残す区間と関係ない所の
    # 壊れ方でも書き出し全体が失敗していた(標準モードは録画全体を読むため。0.9.36)
    cmd = cmd[:1] + ["-max_error_rate", "1.0", "-nostats", "-progress", "pipe:1"] + cmd[1:]
    p = _popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    # 警告・エラー(stderr)は別スレッドで読み続ける。読まずにいると、壊れた録画で警告が大量に出たとき
    # パイプがいっぱいになって ffmpeg が止まり、進み具合(stdout)を待つこちらと互いに待ち続ける
    # (Windows はパイプが小さいので起きやすい。実際に 100% のまま止まった)。最後の部分だけ覚えておく
    err_tail: deque = deque(maxlen=200)
    reader = threading.Thread(target=lambda: err_tail.extend(p.stderr), daemon=True)
    reader.start()
    try:
        for line in p.stdout:
            m = re.match(r"out_time_us=(\d+)", line)
            if m and progress and total > 0:
                progress(min(int(m.group(1)) / 1e6 / total, 1.0))
    except BaseException:  # 取消など: ffmpeg を止めてから伝播
        p.kill()
        p.wait()
        raise
    rc = p.wait()
    reader.join(timeout=5)
    if rc != 0:
        raise RuntimeError("ffmpeg が失敗しました:\n" + "".join(err_tail)[-2000:])


def export(src: Path, dst: Path, segs, *, copy: bool = False, crf: int = 23,
           preset: str = "veryfast", progress: ProgressCB = None, enc: "dict | None" = None,
           damage: "dict | None" = None) -> dict:
    """書き出す。戻り値: {"removed": 除外した壊れた区間の数, "removed_sec": その合計秒数}(高速モード)
    標準モードは {"gray": 灰色一色のコマを前後のコマで埋めた範囲の数, "gray_sec": その合計秒数} も
    enc: 再エンコードの設定(encode_args() を参照)。無ければ H.264・CRF crf・preset
    damage: 破損チェック(find_damage)の結果。渡すと壊れた所を調べ直さない(0.9.214)。None なら、
            高速モードは残す区間の全部のコマを調べ、標準モードはその場で破損チェックをする"""
    ffmpeg = find_ffmpeg()
    dst.parent.mkdir(parents=True, exist_ok=True)
    total = sum(e - s for s, e in segs)
    tl = timelapse(enc)
    if tl and not copy:          # 出力の長さ = 残す区間 + 人がいない部分 ÷ 倍率(進み具合の計算用)
        cap = cv2.VideoCapture(str(src))
        fps0, n0 = cap.get(cv2.CAP_PROP_FPS) or 30.0, cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        cap.release()
        dur0 = n0 / fps0 if n0 else total
        total += sum(max(0.0, min(b, dur0) - a) for a, b in gaps_between(segs)) / tl["speed"]
    info = {"removed": 0, "removed_sec": 0.0}
    if copy:
        info = _export_copy(ffmpeg, src, dst, segs, progress, audio_bitrate(enc) if enc else ENC_DEFAULT["audio"], tl, damage)
    else:
        info.update(_export_reencode(ffmpeg, src, dst, segs, enc or {"crf": crf, "speed": preset}, total, progress, damage))
    if progress:
        progress(1.0)
    return info


ENC_DEFAULT = {"codec": "h264", "mode": "crf", "crf": 23, "bitrate": 3000, "speed": "veryfast",
               "hw": "cpu", "audio": 64, "height": 0,
               "gap": "cut", "tl": 20, "tl_key": 1}
# 人がいない部分(残す区間の外)の扱い: "cut" = カット / "fast" = 早送りで残す(タイムラプス。早送り部分は無音)
GAP_MODES = ("cut", "fast")
# 早送りの倍率(標準モード。コマの速さが変わる録画ではおおよそ)と、高速モードでキーフレームを何枚に 1 枚残すか。
# 0.9.65 から範囲内の整数なら何でもよい(画面はきりの良い値で止まるスライダー。以前は決まった値だけ)
TL_SPEED_RANGE = (10, 3600)   # 0.9.70 で上限を 2000 → 3600(1 時間 → 1 秒)
TL_KEY_RANGE = (1, 300)       # 0.9.70 で上限を 200 → 300


def tl_value(v, rng: "tuple[int, int]", default: int) -> int:
    """早送りの倍率・間引きの値を範囲に収める(数でなければ default)。"""
    try:
        v = int(v)
    except (TypeError, ValueError):
        return default
    return max(rng[0], min(rng[1], v))
ENC_HEIGHTS = (0, 1080, 720)     # 書き出しの解像度(高さ)。0 = 元のまま。小さくするだけで、大きくはしない
ENC_SPEEDS = ("ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow")
AUDIO_RATES = (0, 32, 48, 64, 96, 128)       # kbps。0 = 音声なし

# GPU のエンコーダー(装置の種類 → 形式 → ffmpeg のエンコーダー名)。実際に使えるかは hw_encoders() で試す
HW_ENCODERS = {
    "videotoolbox": {"label": "Apple(VideoToolbox)", "h264": "h264_videotoolbox", "h265": "hevc_videotoolbox"},
    "amf": {"label": "AMD(AMF)", "h264": "h264_amf", "h265": "hevc_amf", "av1": "av1_amf"},
    "nvenc": {"label": "NVIDIA(NVENC)", "h264": "h264_nvenc", "h265": "hevc_nvenc", "av1": "av1_nvenc"},
    "qsv": {"label": "Intel(Quick Sync)", "h264": "h264_qsv", "h265": "hevc_qsv", "av1": "av1_qsv"},
}
CPU_ENCODERS = {"h264": "libx264", "h265": "libx265", "av1": "libsvtav1"}


def _encoder_works(ffmpeg: str, name: str, extra: "tuple" = ()) -> bool:
    """エンコーダーが実際に使えるか(ffmpeg に入っていても、ハードが対応していないと失敗する)。
    extra: 一緒に試す引数(VideoToolbox の画質指定 -q:v など)"""
    try:
        p = subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi",
                            "-i", "color=c=gray:size=640x360:rate=15:d=0.5", "-pix_fmt", "yuv420p",
                            "-c:v", name, *extra, "-f", "null", "-"], capture_output=True, timeout=30,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return p.returncode == 0
    except Exception:
        return False


@lru_cache(maxsize=1)
def hw_encoders() -> dict:
    """使える圧縮方式。{"gpu": {"vendor", "label", "codecs": [...]} または None, "cpu_codecs": [...]}
    GPU は最初に H.264 が使えた種類を採用(Mac は VideoToolbox、Windows は AMD → NVIDIA → Intel の順に試す)。"""
    ffmpeg = find_ffmpeg()
    order = ["videotoolbox"] if sys.platform == "darwin" else ["amf", "nvenc", "qsv"]
    gpu = None
    for v in order:
        enc = HW_ENCODERS[v]
        if _encoder_works(ffmpeg, enc["h264"]):
            codecs = [c for c in ("h264", "h265", "av1") if c in enc and (c == "h264" or _encoder_works(ffmpeg, enc[c]))]
            # 画質優先(-q:v)は Apple シリコンの VideoToolbox だけ。Intel の Mac では開けずに
            # 空のファイルになった(MacBook Pro 2017・Core i5-7360U・macOS 13.6、2026-12-08)。使えなければ画質優先は CPU で
            quality = v != "videotoolbox" or _encoder_works(ffmpeg, enc["h264"], ("-q:v", "60"))
            gpu = {"vendor": v, "label": enc["label"], "codecs": codecs, "quality": quality}
            break
    cpu = [c for c, n in CPU_ENCODERS.items() if c != "av1" or _encoder_works(ffmpeg, n)]
    return {"gpu": gpu, "cpu_codecs": cpu}


def encode_args(enc: "dict | None") -> list[str]:
    """再エンコードの映像の設定 → ffmpeg の引数。
    hw:    cpu(x264 / x265。画質が安定)/ gpu(GPU のエンコーダー。速い。使えなければ CPU)
    codec: h264(互換性重視)/ h265(同じ画質でファイルが小さい。Apple でも再生できるよう hvc1 タグ)/
           av1(さらに小さい。GPU が対応している場合のみ)
    mode:  crf(画質優先。場面に応じてビットレートが変わる)/ vbr(平均ビットレート指定)/ cbr(固定ビットレート)
    crf:   画質(小さいほど高画質・大きいファイル。H.264 は 23、H.265・AV1 は 28 前後が標準的。GPU では量子化の値に換算)
    bitrate: kbps(vbr / cbr のとき)
    speed: 圧縮の速さ(veryfast / medium / slow。遅いほど同じ画質でファイルが小さい)"""
    e = {**ENC_DEFAULT, **{k: v for k, v in (enc or {}).items() if v is not None}}
    codec = e["codec"] if e["codec"] in ("h264", "h265", "av1") else "h264"
    speed = e["speed"] if e["speed"] in ENC_SPEEDS else "veryfast"
    crf = int(float(e["crf"]))
    b = max(100, int(float(e["bitrate"])))
    mode = e["mode"] if e["mode"] in ("crf", "vbr", "cbr") else "crf"
    avail = hw_encoders()
    gpu = avail["gpu"] if e["hw"] == "gpu" else None
    if gpu and codec in gpu["codecs"] and (mode != "crf" or gpu.get("quality", True)):
        args = _gpu_args(gpu["vendor"], codec, mode, crf, b, speed)
    else:
        if codec not in avail["cpu_codecs"]:
            raise RuntimeError("AV1 で書き出すには、AV1 に対応した GPU が必要です(「圧縮に使う装置」を GPU に)")
        args = _cpu_args(codec, mode, crf, b, speed)
    args += ["-pix_fmt", "yuv420p"]
    if codec == "h265":
        args += ["-tag:v", "hvc1"]
    return args


def _cpu_args(codec, mode, crf, b, speed):
    if codec == "av1":                       # SVT-AV1(ffmpeg に入っている場合のみ)
        pre = {"ultrafast": 12, "superfast": 11, "veryfast": 10, "faster": 9, "fast": 8, "medium": 6,
               "slow": 4, "slower": 3, "veryslow": 2}[speed]
        a = ["-c:v", "libsvtav1", "-preset", str(pre)]
        return a + (["-crf", str(min(63, crf + 7))] if mode == "crf" else ["-b:v", f"{b}k"])
    a = ["-c:v", CPU_ENCODERS[codec], "-preset", speed]
    if mode == "vbr":
        a += ["-b:v", f"{b}k", "-maxrate", f"{int(b * 1.5)}k", "-bufsize", f"{b * 2}k"]
    elif mode == "cbr":
        a += ["-b:v", f"{b}k", "-minrate", f"{b}k", "-maxrate", f"{b}k", "-bufsize", f"{b}k"]
        if codec == "h264":
            a += ["-x264-params", "nal-hrd=cbr"]
    else:
        a += ["-crf", str(crf)]
    if codec == "h265":
        a += ["-x265-params", "log-level=error"]
    return a


def amf_av1_qp(crf: int) -> int:
    """「画質」(H.264 / H.265 の CRF と同じ目盛り)を、AMD の AV1 の量子化の値(0〜255)に換算する。
    同じ「画質」の GPU の H.265 とほぼ同じ SSIM になる値(7840HS・Radeon 780M、屋外のカメラ 2560×1440 と室内 2880×1620 で
    実測、2026-11-27): H.265 の 23 / 28 / 33 / 38 ≈ AV1 の 49〜60 / 95〜107 / 143 / 176〜182。
    以前の「× 5」では 28 が 140 になり、H.265 の 33 程度の荒さだった"""
    return max(1, min(255, round(crf * 8.3 - 135)))


def _gpu_args(vendor, codec, mode, crf, b, speed):
    """GPU エンコーダーの引数。AMD は 7840HS(Radeon 780M)、Intel は UHD 620(H.264 / H.265 の画質優先)、
    Apple は M2 で確認。NVIDIA は未確認。"""
    name = HW_ENCODERS[vendor][codec]
    fast, slow = speed in ("ultrafast", "superfast", "veryfast", "faster"), speed in ("slow", "slower", "veryslow")
    vbr = ["-b:v", f"{b}k", "-maxrate", f"{int(b * 1.5)}k", "-bufsize", f"{b * 2}k"]
    cbr = ["-b:v", f"{b}k", "-maxrate", f"{b}k", "-bufsize", f"{b}k"]
    if vendor == "amf":
        a = ["-c:v", name, "-quality", "speed" if fast else "quality" if slow else "balanced"]
        if mode == "crf":                    # 量子化の値を固定(AV1 は 0〜255 なので換算)
            q = amf_av1_qp(crf) if codec == "av1" else crf
            a += ["-rc", "cqp", "-qp_i", str(q), "-qp_p", str(q)] + ([] if codec == "av1" else ["-qp_b", str(q)])
        else:
            # enforce_hrd を付けないと、この解像度では指定より約 0.9Mbps 多くなった。VBR は vbr_peak だと
            # 平均が指定の 1.5 倍前後になり、vbr_latency で指定どおりになった(いずれも Radeon 780M で実測)
            a += ["-rc", "vbr_latency" if mode == "vbr" else "cbr"] + (vbr if mode == "vbr" else cbr) + ["-enforce_hrd", "1"]
        return a
    if vendor == "nvenc":
        a = ["-c:v", name, "-preset", "p2" if fast else "p6" if slow else "p4"]
        if mode == "crf":
            return a + ["-rc", "vbr", "-cq", str(crf), "-b:v", "0"]
        return a + ["-rc", "vbr" if mode == "vbr" else "cbr"] + (vbr if mode == "vbr" else cbr)
    if vendor == "qsv":
        a = ["-c:v", name, "-preset", "veryfast" if fast else "slow" if slow else "medium"]
        if mode == "crf":
            return a + ["-global_quality", str(qsv_quality(codec, crf))]
        return a + (vbr if mode == "vbr" else cbr + ["-minrate", f"{b}k"])
    # videotoolbox(Mac)
    a = ["-c:v", name]
    if mode == "crf":
        return a + ["-q:v", str(vt_quality(codec, crf))]
    # 平均ビットレート: 上限(1.5 倍)を付けないと H.265 で指定より 3〜4 割多くなった。付けると H.264 / H.265 とも
    # 指定の ±1% に(M2・屋外のカメラ 1440p の 90 秒で 2 / 4 Mbps を実測、2026-11-24)。固定ビットレートは ±10% 程度
    return a + (vbr if mode == "vbr" else ["-b:v", f"{b}k", "-constant_bit_rate", "1"])


def qsv_quality(codec: str, crf: int) -> int:
    """「画質」の値(CRF)→ Intel Quick Sync の画質(-global_quality。小さいほど高画質)。
    CPU(x264 / x265 veryfast)の同じ CRF とほぼ同じ画質(SSIM)になる値(Core i3-8130U・UHD 620、
    屋外のカメラ 2560×1440 の 12 秒 × 2 か所で実測、2026-12-01):
      H.264: CRF 18 / 23 / 28 ≈ 18 / 23 / 29(ほぼ同じ値)   H.265: CRF 23 / 28 / 33 ≈ 26 / 31 / 36(3 を足す)
    以前はそのまま渡していたので、H.265 は CPU より高画質・約 2 倍の大きさになっていた。同じ画質でも
    ファイルは CPU の約 1.2 倍(H.264)・約 1.4 倍(H.265)。AV1(Arc など)は未測定のためそのまま"""
    if codec == "h265":
        return max(1, min(51, crf + 3))
    if codec == "h264":
        return max(1, min(51, crf + (1 if crf >= 26 else 0)))
    return crf


def vt_quality(codec: str, crf: int) -> int:
    """「画質」の値(CRF)→ VideoToolbox の画質(-q:v、1〜100。大きいほど高画質)。
    CPU(x264 / x265 veryfast)の同じ CRF とほぼ同じ画質(SSIM)になる値(M2・屋外のカメラ 1440p で実測、2026-11-24):
      H.264: CRF 18 / 23 / 28 ≈ q 75 / 67 / 59     H.265: CRF 23 / 28 / 33 ≈ q 70 / 62 / 54
    Apple のエンコーダーは同じ画質に多くのデータを使うため、ファイルは CPU の約 3〜4 倍になる
    (以前の換算は H.264 はほぼ同じ画質、H.265 は画質が低くなっていた)。"""
    base = 67 if codec == "h264" else 62 if codec == "h265" else 60
    std = 23 if codec == "h264" else 28
    return max(1, min(100, round(base - (crf - std) * 1.6)))


def needs_av1_crop(enc: "dict | None") -> bool:
    """AMD の AV1 は高さを 16 の倍数(幅は 64 の倍数)にそろえて書き出し、足りない分が黒い帯になる
    (2880×1620 → 1632。Edge でも黒い帯が見えた)。その場合は先に少しだけ切り落としてそろえる。"""
    e = {**ENC_DEFAULT, **{k: v for k, v in (enc or {}).items() if v is not None}}
    gpu = hw_encoders()["gpu"] if e["hw"] == "gpu" else None
    return bool(gpu and gpu["vendor"] == "amf" and e["codec"] == "av1" and "av1" in gpu["codecs"])


def out_height(enc: "dict | None", src_h: int) -> int:
    """再エンコードで縮小する高さ(0 = 元のまま)。元より小さいときだけ縮小する(大きくはしない)。"""
    try:
        h = int((enc or {}).get("height") or 0)
    except (TypeError, ValueError):
        return 0
    return h if h in ENC_HEIGHTS and 0 < h < src_h else 0


def timelapse(enc: "dict | None") -> "dict | None":
    """早送りで残す設定なら {"speed": 倍率, "key": キーフレームを何枚に 1 枚}、カットなら None。"""
    e = enc or {}
    if e.get("gap") != "fast":
        return None
    return {"speed": tl_value(e.get("tl"), TL_SPEED_RANGE, 20), "key": tl_value(e.get("tl_key"), TL_KEY_RANGE, 1)}


def gaps_between(segs) -> "list[tuple[float, float]]":
    """残す区間の外(人がいない部分)。最後は動画の終わりまで(長さが分からないので十分大きな値)。"""
    out, cur = [], 0.0
    for s, e in sorted(segs):
        if s > cur + 1e-3:
            out.append((cur, s))
        cur = max(cur, e)
    out.append((cur, 1e7))
    return out


def sum_expr(terms) -> str:
    """ffmpeg の式の足し算 a+b+c+… を、かっこで半分ずつに分けて組む(0.9.216)。そのまま並べると、ffmpeg は
    100 個前後から「Error in parsing expr」で受け付けず、書き出し全体が失敗する(項の入れ子の深さの上限)。"""
    terms = list(terms)
    if len(terms) <= 8:
        return "+".join(terms)
    h = len(terms) // 2
    return f"({sum_expr(terms[:h])})+({sum_expr(terms[h:])})"


def drop_expr(nkeys: int, every: int, use) -> str:
    """高速モードの早送りで捨てるキーフレームの式(n = 何枚目か。0 でなければ捨てる)。every 枚に 1 枚を残し、
    そのうち use に無いもの(壊れた箇所)は続いている範囲でまとめて捨てる(0.9.216。以前は残すものを 1 枚ずつ並べた)。"""
    keep = set(use)
    runs: "list[list[int]]" = []
    last = None                                    # 直前に見た every の倍数を捨てたか
    for n in range(0, nkeys, every):
        if n in keep:
            last = None
        elif last is None:
            runs.append([n, n]); last = n
        else:
            runs[-1][1] = last = n
    terms = ([f"mod(n,{every})"] if every > 1 else []) + [f"between(n,{a},{b})" for a, b in runs]
    return sum_expr(terms) or "0"


def _out_time_expr(gaps, speed: "int | None", var: str = "T") -> str:
    """元の時刻 → 書き出した動画の時刻(人がいない部分は 1 / speed に縮める。speed が None ならカット = 0 秒に)の
    ffmpeg の式。コマの時刻を元の時刻から計算するので、コマの速さが途中で変わる録画でも音声とずれない。"""
    c = 1 - 1 / speed if speed else 1.0
    terms = sum_expr(f"clip({var}-{a:.3f},0,{b - a:.3f})" for a, b in gaps)
    return f"({var}-{c:.6f}*({terms}))" if terms else var


def audio_bitrate(enc: "dict | None") -> int:
    a = (enc or {}).get("audio", ENC_DEFAULT["audio"])
    try:
        return int(a) if int(a) in AUDIO_RATES else ENC_DEFAULT["audio"]
    except (TypeError, ValueError):
        return ENC_DEFAULT["audio"]


def packet_times(ffmpeg: str, src: Path) -> list[float]:
    """映像の各コマの時刻(秒、並べたもの)。パケットの情報だけを読むのでデコードはしない(30 分で約 0.2 秒)。"""
    p = subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(src), "-map", "0:v:0",
                        "-c", "copy", "-f", "framecrc", "-"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    num, den, out = 1, 1, []
    for line in p.stdout.splitlines():
        m = re.match(r"#tb 0: (\d+)/(\d+)", line)
        if m:
            num, den = int(m.group(1)), int(m.group(2))
        elif line and not line.startswith("#"):
            out.append(int(line.split(",")[2]) * num / den)
    return sorted(out)


def output_rate(ffmpeg: str, src: Path, fps: float, times: "list[float] | None" = None):
    """再エンコードの出力のコマの速さ(Fraction)。ふつうは元の値(OpenCV の fps)。
    コマの速さが途中で変わる録画(夜に 20 → 10 コマ/秒など)では OpenCV の fps は全体の平均(例 17.6)になり、
    それで一定にすると速い部分のコマが間引かれるので、いちばん速い部分の速さ(切り上げ、例 20)にする
    (遅い部分は同じコマを繰り返して埋める。時刻は元のままなので長さや音声とのずれは出ない)。"""
    import math
    from fractions import Fraction
    base = Fraction(fps or 30.0).limit_denominator(100000)
    spans = [f for a, b, f in frame_rate_spans(times if times is not None else packet_times(ffmpeg, src)) if b - a >= 10]
    peak = max(spans, default=0.0)
    return Fraction(math.ceil(peak - 0.05)) if peak > float(base) * 1.05 else base


# 再圧縮の音声の時刻(0.9.108)。監視カメラの録画は、音の塊(AAC の 1 枠 = 64 ミリ秒)に付く時刻が本当の時刻より
# 0〜0.7 秒(室内のカメラは 1.2 秒)遅れて付いている(何枠かまとめて同じ時刻になり、そのあと飛ぶ)。音そのものは
# 欠けておらず、音の量(サンプル数)で数えた時刻は録画全体でも 0.1 秒しかずれない。カメラの時刻どおりに並べると
# (以前の async=1)揺れのたびに無音が入って音がとぎれとぎれになり、揺れを無視して並べると区間ごとに 0.2〜0.3 秒
# 音が遅れた。そこで audio_clock() で「音の量の時刻」を作り直し(本当に音が欠けている所だけ合わせ直す)、
# その時刻で区間を選ぶ。時刻が正しくなるので、aresample は既定の合わせ方(0.1 秒より大きなずれを無音で埋める
# = 区間のつなぎ目の小さな食い違いがたまらない)に戻した
ARESAMPLE_ASYNC = "async=1"
# 音声の時刻の合わせ方を、音の量から作り直す前の仕組みに戻す切り替え(ユーザー指定 2026-12-03「一応以前の仕組みに
# 戻せるように」= 途切れを直した後・作り直す前の版)。"samples" = 音の量から作り直す(既定)/ "camera" = カメラの
# 時刻のまま並べ、1.5 秒より大きなずれ(本当に音が欠けている所)だけ無音で埋める(途切れないが、区間ごとに
# カメラの時刻の遅れの分 = 0.2〜0.3 秒ほど音が遅れることがある)。0.9.107 までの途切れる仕組みには戻さない。
# config.json の "audio_sync" で選ぶ(app.py が起動時に入れる。画面には出さない)。コマンドでは環境変数 TP_AUDIO_SYNC
AUDIO_SYNC = os.environ.get("TP_AUDIO_SYNC", "samples")
ARESAMPLE_ASYNC_CAMERA = "async=1:min_hard_comp=1.5"
READ_MARGIN = 3.0      # カットの再圧縮で、残す区間の前後に余分に読む秒数(キーフレーム・音声の塊の境目のため)
AUDIO_CLOCK_STEP = 0.1  # 音の量の時刻を合わせ直すずれ(秒)。これより小さな下の縁の変化は無視する
_AUDIO_CLOCK: dict = {}


def audio_clock(ffmpeg: str, src: Path) -> "dict | None":
    """音声の「本当の時刻」の作り直し方(0.9.108)。音声を最初から解読して、枠ごとのカメラの時刻と
    音の量で数えた時刻(最初の枠の時刻 + それまでのサンプル数 ÷ 周波数)の差を調べる。カメラの時刻は遅れることは
    あっても進むことは無いので、差の下の縁(5 秒の範囲の最小)を本当の時刻とのずれとみなし、それが
    AUDIO_CLOCK_STEP より大きく変わった所(音が本当に欠けている・カメラの時計が少しずつずれる所)だけ合わせ直す。
    戻り値: {"steps": [(そのサンプル数から, ずれの秒)...]}(最初は 0 サンプルから)。音声が無い・読めなければ None。
    30 分の録画で 0.5〜0.7 秒(音声だけ解読)。同じファイル(大きさ・更新日時)なら覚えておく"""
    try:
        st = Path(src).stat()
    except OSError:
        return None
    key = (str(src), st.st_size, st.st_mtime)
    if key in _AUDIO_CLOCK:
        return _AUDIO_CLOCK[key]
    p = subprocess.run([ffmpeg, "-hide_banner", "-nostats", "-i", str(src), "-vn", "-map", "0:a:0", "-af", "ashowinfo",
                        "-f", "null", "-"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    pts, ns, sr = [], [], 0
    for m in re.finditer(r"pts_time:(-?[\d.]+).*?rate:(\d+) .*?nb_samples:(\d+)", p.stderr):
        pts.append(float(m.group(1))); sr = int(m.group(2)); ns.append(int(m.group(3)))
    if len(pts) < 2 or not sr:
        _AUDIO_CLOCK[key] = None
        return None
    cum, dev = 0, []
    for t, n in zip(pts, ns):
        dev.append((cum, t - pts[0] - cum / sr))
        cum += n
    # 1 秒(音の量の時刻)ごとの最小、そこから 5 秒先までの最小 = 下の縁
    low: dict = {}
    for c, d in dev:
        s = c // sr
        low[s] = min(low.get(s, d), d)
    secs = sorted(low)
    env = [min(low[x] for x in secs[i:i + 6]) for i in range(len(secs))]
    steps, cur = [(0, round(env[0], 4))], env[0]
    for s, e in zip(secs, env):
        if abs(e - cur) > AUDIO_CLOCK_STEP:
            # 合わせ直す位置を枠単位で探す: その前後 2 秒の枠のうち、ずれが新旧の中間を最後に下回った(下がるときは
            # 上回った)枠の次から。カメラの時刻は遅れるだけなので、音が抜けた後の枠はどれも新しいずれ以上になる
            mid, at = (cur + e) / 2, int(s * sr)
            near = [(c, d) for c, d in dev if (s - 2) * sr <= c < (s + 2) * sr]
            before = [c for c, d in near if (d < mid if e > cur else d > mid)]
            if before:
                after = [c for c, d in near if c > before[-1]]
                at = after[0] if after else at
            cur = e
            steps.append((int(at), round(e, 4)))
    if len(steps) > 300:        # 時計が大きく揺れる録画: 式が長くなりすぎるので、合わせ直しを間引く
        steps = steps[:1] + steps[1::len(steps) // 300 + 1]
    res = {"steps": steps}
    _AUDIO_CLOCK[key] = res
    return res


def audio_time_expr(clock: "dict | None") -> str:
    """asetpts に渡す「本当の時刻」の式(audio_clock)。入力は最初から(-ss 無し)読む音声であること"""
    if not clock:
        return "PTS"
    steps = clock["steps"]
    terms = ["STARTPTS*TB", "NB_CONSUMED_SAMPLES/SR", f"({steps[0][1]})"]
    prev = steps[0][1]
    for k, off in steps[1:]:
        terms.append(f"if(gte(NB_CONSUMED_SAMPLES,{k}),{off - prev:.4f},0)")
        prev = off
    return f"({sum_expr(terms)})/TB"


LONG_GRAPH = 20000   # これより長い式は、コマンドに書かずファイルで渡す(Windows のコマンドは約 32,000 文字まで。0.9.216)


def _export_reencode(ffmpeg, src, dst, segs, enc, total, progress, damage: "dict | None" = None):
    """select フィルタでフレーム単位に正確に切り出して再エンコード。
    早送りで残す設定(timelapse())なら、人がいない部分は speed 倍に詰めて残す: そこからは
    「speed ÷ コマの速さ」秒ごとに 1 コマだけ選び、時刻を 1 / speed に縮める(コマの速さが変わる録画でも
    おおよその倍率になる)。音声は残す区間だけ使い、早送りの部分は無音で埋める。
    早送りの部分に倍率の文字は描かない(ユーザー判断。カメラが左下に出す名前などと重なるため)"""
    from fractions import Fraction
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    # 切り出したコマの時刻は元の時刻から計算し(_out_time_expr)、出力のコマの速さは一定にする。
    # 一定にしない(-fps_mode vfr)と、select を通したあとフレームレートの情報が消え、エンコーダーが
    # 1 秒のフレーム数を 16016 などと誤解して、ビットレートが極端に小さくなった(x265・AMD で実測)。
    # 以前はカットのとき「N 枚目 ÷ 平均の速さ」で時刻を振り直していたため、コマの速さが途中で変わる録画では
    # 映像が音声より最大 1 秒以上遅れ、遅い部分(夜の 10 コマ/秒)は速回しになった(0.9.34 で修正)
    times = packet_times(ffmpeg, src)
    fr = output_rate(ffmpeg, src, fps, times)
    rate = f"{fr.numerator}/{fr.denominator}"
    expr = sum_expr(f"between(t,{s:.3f},{e:.3f})" for s, e in segs) or "0"
    tl = timelapse(enc)
    # 壊れた箇所で解読器が出す灰色一色のコマは使わない(0.9.39)。select で落とすと、出力のコマの速さを一定に
    # する(-r)ときに直前のコマが繰り返されるので、灰色がちらつかず直前の正常なコマで止まって見える。
    # 早送りの部分は、灰色のコマを飛ばして次の正常なコマが選ばれる(少し時刻がずれるが、ユーザーの了承済み)。
    # 灰色のコマは壊れた箇所(find_damage)の中にしか無かったので、その前後だけ解読して時刻を調べる
    pre = 0.05                                             # 進み具合のうち事前の調べ(数秒〜数十秒)の分
    spots = (damage or find_damage(ffmpeg, src)).get("spots", [])
    rngs = damage_ranges(spots, None if tl else segs)
    grays = gray_spans(ffmpeg, src, rngs, (lambda p: progress(p * pre)) if progress else None) if rngs else []
    if not tl:   # カット: 残す区間と重なるものだけ
        grays = [(x, y) for x, y in grays if any(x <= e and s <= y for s, e in segs)]
    gray = sum_expr(f"between(t,{x - 0.001:.3f},{y + 0.001:.3f})" for x, y in grays)
    info = {"gray": len(grays), "gray_sec": round(sum(y - x for x, y in grays) + len(grays) / float(fr), 1)}
    if progress:
        enc_progress = progress
        progress = lambda p: enc_progress(pre + p * (1 - pre))   # noqa: E731
    # 解像度を下げる(縦横の比は元のまま、幅は偶数にそろえる)。AMD の AV1 の切り落としは縮小した後の大きさで行う
    oh = out_height(enc, src_h)
    scale = f",scale=-2:{oh}:flags=lanczos" if oh else ""
    if enc.get("size"):      # 連結書き出し: 1 本目と同じ大きさにそろえる(縦横の比率は同じ動画だけを選ぶ)
        w_, h_ = enc["size"]
        scale = f",scale={w_}:{h_}:flags=lanczos,setsar=1"
    crop = ",crop=trunc(iw/64)*64:trunc(ih/16)*16" if needs_av1_crop(enc) else ""   # 中央を残す
    abr = audio_bitrate(enc)
    audio = abr > 0 and bool(segs) and has_audio(ffmpeg, src)
    # 音声の最初に元の配置(モノラル / ステレオ)・周波数へそろえる。中身が壊れた録画では、解読した音声が
    # 「37 チャンネル」などのでたらめな形になることがあり、そのままだと変換できずに書き出し全体が失敗した(0.9.36)
    afix = ""
    if audio:
        af = audio_format(ffmpeg, src)
        if af:
            afix = ("pan=mono|c0=c0" if af[1] == "mono" else "pan=stereo|c0=c0|c1=c1") + f",aresample={af[0]},"
    ain = 1 if (audio and not tl and segs) else 0                # 音声を読む入力(カットは 2 つ目 = 最初から)
    camera = AUDIO_SYNC == "camera"
    aexpr = audio_time_expr(audio_clock(ffmpeg, src)) if audio and not camera else "PTS"
    ares = ARESAMPLE_ASYNC_CAMERA if camera else ARESAMPLE_ASYNC
    if tl:
        gaps = gaps_between(segs)
        step = tl["speed"] / float(fr)                       # 人がいない部分で 1 コマ残す間隔(元の秒)
        sel = f"if({expr},1,if(isnan(prev_selected_t),1,gte(t-prev_selected_t,{step * 0.999:.4f})))"
        if gray:
            sel = f"if({gray},0,{sel})"
        graph = f"[0:v]select='{sel}',setpts='{_out_time_expr(gaps, tl['speed'])}/TB'{scale}{crop}[v]"
        if audio:   # 残す区間の音声を同じ時刻に置き、早送りの部分(音声の無い所)は無音で埋める。
            # 最後が早送りのときも映像の終わりまで無音を足す(足さないと音声だけ数秒短くなった)。
            # 長さは目次(パケットの時刻)から計算する。途中からデータが無い録画では映像の方が短くなるので、
            # 書き出した後で音声を映像の長さに切りそろえる(_trim_audio_to_video)。
            # (apad を無限に続けて -shortest で止める方法は、ffmpeg 7.1 で終わらなくなった)
            end = times[-1] if times else 0.0
            out_len = end - (1 - 1 / tl["speed"]) * sum(min(max(end - a, 0.0), b - a) for a, b in gaps)
            graph += (f";[{ain}:a]{afix}asetpts='{aexpr}',aselect='{expr}',asetpts='{_out_time_expr(gaps, tl['speed'])}/TB',"
                      f"aresample={ares}:first_pts=0,apad=whole_dur={out_len:.3f}[a]")
    else:
        gaps = gaps_between(segs)
        sel = f"({expr})*not({gray})" if gray else expr
        graph = f"[0:v]select='{sel}',setpts='{_out_time_expr(gaps, None)}/TB'{scale}{crop}[v]"
        if audio:   # 映像と同じ式で元の時刻から置く(区間のつなぎ目の小さな隙間・重なりは aresample で整える)
            graph += (f";[{ain}:a]{afix}asetpts='{aexpr}',aselect='{expr}',asetpts='{_out_time_expr(gaps, None)}/TB',"
                      f"aresample={ares}:first_pts=0[a]")
    # カットのときは、残す区間の少し前から少し後ろまでだけ読む(0.9.108)。以前は録画を最後まで解読していたので、
    # 残す区間が前の方で終わる録画では、進み具合が 100% になってから長く待った(30 分の録画で 399〜414 秒だけ
    # 残すと、全体 96 秒のうち 70 秒が区間の後ろの解読)。-copyts で元の時刻のまま読むので、select・setpts の式は同じ。
    # 早送りは区間の外も使うので、今までどおり全部読む
    # 音声は「音の量の時刻」を数えるため、いつも最初から読む(カットでは 2 つ目の入力 = 音声だけ。最後の区間の
    # 少し後ろまで。音声だけなので解読は軽い)
    inp = ["-i", str(src)]
    if not tl and segs:
        a0 = max(0.0, segs[0][0] - READ_MARGIN)
        inp = ["-copyts", "-ss", f"{a0:.3f}", "-t", f"{segs[-1][1] + READ_MARGIN - a0:.3f}", "-i", str(src)]
        if audio:
            inp += ["-t", f"{segs[-1][1] + READ_MARGIN:.3f}", "-i", str(src)]
    cmd = [ffmpeg, "-y", "-hide_banner", *inp,
           "-filter_complex", graph, "-map", "[v]", "-r", rate]
    at = cmd.index("-filter_complex")
    if audio:
        cmd += ["-map", "[a]", "-c:a", "aac", "-b:a", f"{abr}k"]
    cmd += encode_args(enc) + ["-movflags", "+faststart", str(dst)]
    if len(graph) > LONG_GRAPH:   # 残す区間がとても多いとき(0.9.216): 式をファイルで渡す
        with tempfile.TemporaryDirectory(prefix=TEMP_PREFIX) as td:
            f = Path(td) / "graph.txt"
            f.write_text(graph, encoding="utf-8")
            cmd[at:at + 2] = ["-/filter_complex", str(f)]
            _run(cmd, total, progress)
    else:
        _run(cmd, total, progress)
    if audio and tl:
        _trim_audio_to_video(ffmpeg, dst)
    return info


# 連結書き出しの 1 ファイルの大きさの上限(0.9.58 から画面のスライダーで 500MiB〜3GiB。超えたら別のファイルに続ける。
# 3GiB は FAT32 の USB メモリの 4GiB までの余裕を残した値)
CONCAT_LIMIT = 3 * 1024 ** 3
CONCAT_LIMIT_MIN = 500 * 1024 ** 2
# 作業用のフォルダの名前の始まり(途中で落ちて残ったものを、画面を開いたときに探して確かめてから消す。0.9.60)
CONCAT_WORK_PREFIX = ".連結の作業_"     # 連結書き出し(出力フォルダの中)
TEMP_PREFIX = "trim_people_作業_"       # 高速モードの書き出しなど(Windows などの一時フォルダの中)


def concat_size(src: Path, enc: "dict | None") -> "tuple[int, int]":
    """標準モードの連結で、すべての動画をそろえる大きさ(1 本目を書き出すときの大きさ。縮小の設定に従う)。"""
    cap = cv2.VideoCapture(str(src))
    w0, h0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    if not w0 or not h0:
        raise RuntimeError(f"動画の大きさが分かりません: {Path(src).name}")
    oh = out_height(enc, h0) or h0
    return int(round(w0 * oh / h0 / 2)) * 2, oh - oh % 2


def concat_export(items, dst: Path, *, copy: bool, enc: "dict | None", progress: ProgressCB = None,
                  weights=None, limit: int = CONCAT_LIMIT, partdir: "Path | None" = None,
                  exists: str = "overwrite", damages: "list | None" = None) -> dict:
    """選んだ動画を順につなげて 1 本に書き出す(連結書き出し)。items = [(動画, 残す区間), ...]。
    1. 1 本ずつ今の書き出し(export。壊れた所の処理・早送り・音声の補正を含む)で部品を作る。標準モードでは
       すべて 1 本目と同じ大きさ(concat_size)にそろえて圧縮するので、圧縮し直さずにつなげられる
    2. 音声の有無・周波数・チャンネルが違う部品は、音声だけ 1 本目の形にそろえる(映像はそのまま)
    3. 部品を MPEG-TS に変えてから(H.264 / H.265)圧縮し直さずに 1 本につなぐ(MP4 のままつなぐと、
       作り方の違う部品の間で解読エラーが出たことがあるため。早送りの部品と同じ)
    4. つないだ 1 本が limit(1 ファイルの大きさの上限)を超えるときは、キーフレームの所で区切って
       名前の後ろに _01, _02 … を付けた複数のファイルに分ける(圧縮し直さない。split_by_size)。
       収まるときは番号なしの 1 ファイル
    5. ここまでは作業用の一時フォルダの中で行い、全部できてから、そのときの出力フォルダを見て名前を決めて
       まとめて移す(place_outputs。exists = 同じ名前があるときの扱い。書き出しの途中にできたファイルともぶつからない)
    残す区間が無い動画は、カットなら入れない(skipped)。早送りなら全体を早送りで入れる。
    damages = 動画ごとの破損チェックの結果(export の damage。items と同じ並び)。
    部品は partdir(既定: 出力と同じフォルダ。空き容量を同じドライブで確かめるため)の一時フォルダに作り、最後に消す。
    戻り値: {"parts": 入れた本数, "skipped": [入れなかった順番], "files": [書き出したファイル],
             "removed", "removed_sec", "gray", "gray_sec", "size": 合計バイト}"""
    ffmpeg = find_ffmpeg()
    dst.parent.mkdir(parents=True, exist_ok=True)
    tl = timelapse(enc)
    enc = dict(enc or {})
    if not copy:
        enc["size"] = concat_size(items[0][0], enc)
    n = len(items)
    weights = list(weights or [1.0] * n)
    total_w = sum(weights) or 1.0
    info = {"parts": 0, "skipped": [], "files": [], "removed": 0, "removed_sec": 0.0, "gray": 0, "gray_sec": 0.0, "size": 0}
    with tempfile.TemporaryDirectory(dir=partdir or dst.parent, prefix=CONCAT_WORK_PREFIX) as td:
        parts = []
        for k, (src, segs) in enumerate(items):
            base, span = sum(weights[:k]) / total_w * 0.95, weights[k] / total_w * 0.95
            if not segs and not tl:
                info["skipped"].append(k)
                continue
            part = Path(td) / f"part{k:04d}.mp4"
            _ensure_space(Path(td), 512 * 1024 ** 2, f"{k + 1} 本目を書き出す前")
            r = export(Path(src), part, segs, copy=copy, enc=enc, damage=damages[k] if damages else None,
                       progress=(lambda p, b=base, w=span: progress(b + p * w)) if progress else None)
            for key in ("removed", "removed_sec", "gray", "gray_sec"):
                info[key] += r.get(key, 0) or 0
            parts.append(part)
        if not parts:
            raise RuntimeError("書き出せる動画がありません(どの動画にも人などが検出されませんでした)")
        _harmonize_audio(ffmpeg, parts, audio_bitrate(enc))
        psize = sum(p.stat().st_size for p in parts)
        _ensure_space(Path(td), psize * 1.05 + 256 * 1024 ** 2, "つなぐ前")
        vcodec = video_codec(ffmpeg, parts[0])
        if vcodec in ("h264", "hevc"):
            joined = []
            for part in parts:
                ts = part.with_suffix(".ts")
                _run([ffmpeg, "-y", "-hide_banner", "-i", str(part), "-map", "0", "-c", "copy", "-f", "mpegts", str(ts)])
                part.unlink(missing_ok=True)
                joined.append(ts)
        else:   # AV1 などは MKV に変えてからつなぐ(MP4 のままだと、コマの速さが違う部品の時刻の単位が
            # 食い違い、20 秒の動画が 2 分 44 秒になった。MKV は時刻の単位がどの部品も 1/1000 秒で共通)
            joined = []
            for part in parts:
                mk = part.with_suffix(".mkv")
                _run([ffmpeg, "-y", "-hide_banner", "-i", str(part), "-map", "0", "-c", "copy", str(mk)])
                part.unlink(missing_ok=True)
                joined.append(mk)
        listfile = Path(td) / "list.txt"
        listfile.write_text("".join(f"file '{p.as_posix()}'\n" for p in joined), encoding="utf-8")
        # H.265 は形式の印を hvc1 にする(Mac の QuickTime Player などで絵が出るように。0.9.51 と同じ)
        tag = ["-tag:v", "hvc1"] if vcodec == "hevc" else []
        whole = Path(td) / "whole.mp4"
        _run([ffmpeg, "-y", "-hide_banner", "-f", "concat", "-safe", "0", "-i", str(listfile),
              "-map", "0", "-c", "copy", *tag, "-movflags", "+faststart", str(whole)])
        for p in joined:
            p.unlink(missing_ok=True)
        info["parts"] = len(parts)
        if not limit or whole.stat().st_size <= limit:
            made = [whole]
        else:
            _ensure_space(Path(td), whole.stat().st_size * 1.02 + 64 * 1024 ** 2, "ファイルに分ける前")
            made = split_by_size(ffmpeg, whole, Path(td) / "piece.mp4", limit, tag)
            whole.unlink(missing_ok=True)
        info["size"] = sum(f.stat().st_size for f in made)
        info["files"] = place_outputs(made, dst, exists)
    if progress:
        progress(1.0)
    return info


def _ensure_space(folder: Path, need: float, what: str):
    """空き容量が need バイト以上あるか確かめ、足りなければ止める(連結書き出しの途中。見込みは目安なので)。"""
    free = shutil.disk_usage(folder).free
    if free < need:
        raise RuntimeError(f"出力先の空き容量が足りなくなったため止めました({what}。空き {free / 1024 ** 3:.2f} GiB、"
                           f"必要 {need / 1024 ** 3:.2f} GiB)")


def concat_pieces(base: Path) -> "list[Path]":
    """この名前の連結のファイル(1 ファイル = base、分けたもの = base_01, base_02 …)のうち、今あるもの。"""
    if not base.parent.is_dir():
        return []
    pat = re.compile(re.escape(base.stem) + r"(?:_\d{2,3})?" + re.escape(base.suffix))
    return [p for p in base.parent.iterdir() if pat.fullmatch(p.name)]


def place_outputs(made, base: Path, exists: str) -> "list[Path]":
    """作業用のフォルダで作ったファイル(made。1 つなら番号なし、複数なら _01, _02 …)を、出力フォルダへ移す。
    名前は移すときに、そのときの出力フォルダを見て決める:
    - rename(名前を変えて保存): base の名前のセット(base.mp4 / base_01 …)が 1 つでもあれば、base(2)、base(3) …
      のうち、セットのどれも無い名前にする(セットの一部だけが別の名前になることは無い。番号の _01 と見分けが
      つくよう、名前を変えた印はかっこ書き)
    - それ以外(上書き): base の名前で置き換え、前に同じ名前で書いたもので今回書かなかったもの
      (前は 5 つに分け今回は 3 つ、前は 1 ファイルで今回は分けた、など)を消す"""
    made = list(made)
    stem = base.stem
    if exists == "rename":
        n = 1
        while concat_pieces(base.with_name(f"{stem}{'' if n == 1 else f'({n})'}{base.suffix}")):
            n += 1
        if n > 1:
            stem = f"{stem}({n})"
    target = base.with_name(stem + base.suffix)
    names = [target] if len(made) == 1 else split_names(target, len(made))
    old = concat_pieces(target)
    for src, dst in zip(made, names):
        src.replace(dst)
    for p in old:
        if p not in names:
            p.unlink(missing_ok=True)
    return names


# ファイル名の日時(0.9.102、連結書き出しの「日付で分ける」用)。カメラ・NAS・NVR で書き方が少しずつ違うので、
# 「年 4 桁・月・日・時・分・秒(各 2 桁)」の並びを、区切り(- _ . 空白、日付と時刻の間は T も)の有無を問わず読む。
# 日付の中・時刻の中の区切りはそろっていること(2026-12-03 / 14-30-15 など)。前後に数字が続く所は読まない(通し番号の一部を
# 日付と取り違えないため)。対応していない書き方は、報告を受けてから足す(tests/test_name_datetime.py の例も足す)。
_NAME_DT = re.compile(r"(?<!\d)(\d{4})([-_.]?)(\d{2})\2(\d{2})(?:[-_. T]?)(\d{2})([-_.:]?)(\d{2})\6(\d{2})(?!\d)")
_NAME_DATE = re.compile(r"(?<!\d)(20\d{2})([-_.]?)(\d{2})\2(\d{2})(?!\d)")


def name_datetime(name: str, now=None) -> dict:
    """ファイル名(パスでもよい。名前の部分だけ見る)から録画の日時を読む。
    → {"dt": "2026-12-03T14:30:15"} または {"error": "読めない理由"}。
    あり得ない値(13 月・2 月 30 日・25 時など)・2000 年より前・今日より先の日付・食い違う日時が 2 つ、はエラー
    (「始まり_終わり」の形 = 2 つ目が 1 日以内の後、なら始まりを使う)。"""
    import datetime as _dt
    stem = Path(name).name
    stem = stem[:stem.rfind(".")] if "." in stem else stem
    now = now or _dt.datetime.now()
    found, bad = [], None
    for m in _NAME_DT.finditer(stem):
        y, mo, d, h, mi, se = (int(m.group(i)) for i in (1, 3, 4, 5, 7, 8))
        try:
            found.append(_dt.datetime(y, mo, d, h, mi, se))
        except ValueError:
            bad = bad or m.group(0)
    if not found:
        if bad:
            return {"error": f"日時の値があり得ません({bad})"}
        if _NAME_DATE.search(stem):
            return {"error": "日付はありますが、時刻が読めません"}
        return {"error": "ファイル名の日時の書き方に対応していません"}
    # 録画機によっては「始まり_終わり」の 2 つを名前に入れる。2 つで、後ろが 1 日以内の後なら始まりを使う
    if len(set(found)) > 1 and not (len(found) == 2 and 0 < (found[1] - found[0]).total_seconds() <= 86400):
        return {"error": "ファイル名に違う日時が 2 つあります"}
    t = found[0]
    if t.year < 2000:
        return {"error": f"日時が古すぎます({t:%Y-%m-%d})"}
    if t.date() > now.date():
        return {"error": f"今日より先の日付です({t:%Y-%m-%d})"}
    return {"dt": t.strftime("%Y-%m-%dT%H:%M:%S")}


def camera_name(name: str) -> str:
    """ファイル名(パスでもよい)から、カメラの名前とみなす部分 = 日付らしい並びより前を読む(0.9.208、連結書き出しの
    「ファイル名の先頭が同じ動画だけ」用)。「玄関横-20261128-122032-….mp4」→「玄関横」。日付が無い・日付で始まる名前は ""(分からない)。"""
    stem = unicodedata.normalize("NFC", Path(name).name)      # Mac は「が」を 2 文字に分けて持つことがある
    stem = stem[:stem.rfind(".")] if "." in stem else stem
    at = [m.start() for m in (_NAME_DT.search(stem), _NAME_DATE.search(stem)) if m]
    return stem[:min(at)].strip(" -_.") if at else ""


# 連結で「同じ形式」とみなす項目(画面の ccSameFormat と同じ)
CONCAT_FORMAT_KEYS = ("vcodec", "width", "height", "pix_fmt", "profile", "acodec", "ar", "ac")


SPLIT_UNITS = {"day": "日付", "month": "月"}


def split_groups(names, split: str) -> "tuple[list[tuple[str, list[int]]], list[tuple[int, str]]]":
    """連結書き出しを日付・月ごとに分ける(0.9.104)。names = 選んだ順のファイル名(パス可)、split = "day" | "month"。
    → (見出し(日付 "2026-12-03" / 月 "2026-12")の古い順に [(見出し, [names の番号(選んだ順)])], 日時を読めない [(番号, 理由)])。"""
    n = 10 if split == "day" else 7
    groups, bad = {}, []
    for i, name in enumerate(names):
        r = name_datetime(name)
        if "dt" not in r:
            bad.append((i, r["error"]))
            continue
        groups.setdefault(r["dt"][:n], []).append(i)
    return sorted(groups.items()), bad


def split_names(dst: Path, n: int) -> "list[Path]":
    """分けたファイルの名前: dst の名前の後ろに _01, _02 …(100 個以上なら _001 …。名前順に並ぶよう桁をそろえる)。"""
    w = max(2, len(str(n)))
    return [dst.with_name(f"{dst.stem}_{i:0{w}d}{dst.suffix}") for i in range(1, n + 1)]


def split_points(ffmpeg: str, src: Path, limit: int, margin: float = 0.97) -> "list[float]":
    """1 ファイルが limit を超えないように区切る時刻(映像のキーフレーム。先頭の 0 を含む)。
    パケットの大きさを足し上げ(解読しない)、limit × margin(入れ物の分の余裕)を超える手前のキーフレームで区切る。
    1 つのキーフレーム区間だけで超えるときは、そこで区切る(それ以上は分けられない)。"""
    p = subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(src), "-map", "0", "-c", "copy",
                        "-f", "framecrc", "-"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    tb, kind, pk, keys = {}, {}, [], []
    for line in p.stdout.splitlines():
        m = re.match(r"#tb (\d+): (\d+)/(\d+)", line)
        if m:
            tb[m.group(1)] = int(m.group(2)) / int(m.group(3))
            continue
        m = re.match(r"#media_type (\d+): (\w+)", line)
        if m:
            kind[m.group(1)] = m.group(2)
            continue
        if not line or line.startswith("#"):
            continue
        f = [x.strip() for x in line.split(",")]
        st, dts, pts, size = f[0], int(f[1]), int(f[2]), int(f[4])
        pk.append((dts * tb.get(st, 1.0), size))
        if kind.get(st) == "video" and "F=" not in line:       # F= が無い = キーフレーム
            keys.append(pts * tb.get(st, 1.0))
    pk.sort()
    keys = sorted(set(keys))
    if not keys:
        return [0.0]
    import bisect
    times = [t for t, _ in pk]
    cum = [0]
    for _, sz in pk:
        cum.append(cum[-1] + sz)
    def bytes_between(a, b):
        return cum[bisect.bisect_left(times, b)] - cum[bisect.bisect_left(times, a)]
    cuts, start = [0.0], 0.0
    for i, k in enumerate(keys):
        if k <= start:
            continue
        if bytes_between(start, k) > limit * margin:
            prev = keys[i - 1] if i and keys[i - 1] > start else k
            cuts.append(prev)
            start = prev
            # 区切った直後のキーフレーム区間だけで超える場合は、次のキーフレームでも区切る
            if bytes_between(start, k) > limit * margin and k > start:
                cuts.append(k)
                start = k
    return cuts


def split_by_size(ffmpeg: str, src: Path, dst: Path, limit: int, tag=()) -> "list[Path]":
    """src を split_points の時刻で区切り、dst の名前に _01, _02 … を付けたファイルに書き出す(圧縮し直さない)。"""
    cuts = split_points(ffmpeg, src, limit)
    names = split_names(dst, len(cuts))
    for i, (a, out) in enumerate(zip(cuts, names)):
        cmd = [ffmpeg, "-y", "-hide_banner"] + (["-ss", f"{a + 0.001:.3f}"] if a > 0 else []) + ["-i", str(src)]
        if i + 1 < len(cuts):
            cmd += ["-t", f"{max(0.01, cuts[i + 1] - a - 0.002):.3f}"]
        _run(cmd + ["-map", "0", "-c", "copy", *tag, "-avoid_negative_ts", "make_zero", "-movflags", "+faststart", str(out)])
    return names


def _harmonize_audio(ffmpeg: str, parts, abr: int):
    """連結の部品の音声をそろえる: 最初に音声のある部品の形(周波数・チャンネル)に合わせ、
    音声の無い部品には無音を足す。音声がどの部品にも無ければ何もしない。映像は圧縮し直さない。"""
    fmts = [audio_format(ffmpeg, p) for p in parts]
    target = next((f for f in fmts if f), None)
    if not target:
        return
    for p, f in zip(parts, fmts):
        if f == target:
            continue
        tmp = p.with_name(p.stem + ".a" + p.suffix)
        if f is None:   # 無音を足す(長さは映像に合わせる)
            cmd = [ffmpeg, "-y", "-hide_banner", "-i", str(p), "-f", "lavfi", "-i", f"anullsrc=r={target[0]}:cl={target[1]}",
                   "-map", "0:v:0", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", f"{abr or 64}k", "-shortest"]
        else:
            cmd = [ffmpeg, "-y", "-hide_banner", "-i", str(p), "-map", "0:v:0", "-map", "0:a:0", "-c:v", "copy",
                   "-c:a", "aac", "-b:a", f"{abr or 64}k", "-ar", str(target[0]), "-ac", "1" if target[1] == "mono" else "2"]
        _run(cmd + ["-movflags", "+faststart", str(tmp)])
        tmp.replace(p)


def _trim_audio_to_video(ffmpeg: str, dst: Path):
    """音声が映像より 1 秒以上長ければ、映像の長さに切りそろえる(圧縮し直さない。途中からデータが無い録画用)。"""
    v = packet_times(ffmpeg, dst)
    if not v:
        return
    vlen = v[-1] + (v[-1] - v[-2] if len(v) > 1 else 0.0)
    p = subprocess.run([ffmpeg, "-hide_banner", "-i", str(dst), "-map", "0:a:0", "-c", "copy", "-f", "null", "-"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    m = re.findall(r"time=(\d+):(\d+):([\d.]+)", p.stderr)
    if not m:
        return
    alen = int(m[-1][0]) * 3600 + int(m[-1][1]) * 60 + float(m[-1][2])
    if alen <= vlen + 1.0:
        return
    tmp = dst.with_name(dst.stem + ".trim" + dst.suffix)
    _run([ffmpeg, "-y", "-hide_banner", "-i", str(dst), "-map", "0", "-c", "copy", "-t", f"{vlen:.3f}",
          "-movflags", "+faststart", str(tmp)])
    tmp.replace(dst)


def keyframe_times(ffmpeg: str, src: Path, progress: "Callable[[float], None] | None" = None,
                   duration: float = 0.0, limit: float = 0.0) -> list[float]:
    """映像のキーフレームの時刻(秒)。パケットの情報だけを読むのでデコードはしない(ただしファイルは最後まで読む)。
    progress: 読み進んだ割合(0〜1)を知らせる(0.9.179。NAS など遅い場所では 1 本読むのに数十秒かかり、
      その間ずっと 0% のままに見えたため)。duration(秒)が要る。例外を投げれば読むのをやめる(取り消し)
    limit: 最初の limit 秒だけ読む(0.9.183。キーフレーム方式が使える録画かを先に確かめるため)"""
    lim = ["-t", f"{limit:.3f}"] if limit > 0 else []
    p = _popen([ffmpeg, "-hide_banner", "-loglevel", "error", *lim, "-i", str(src), "-map", "0:v:0",
                "-c", "copy", "-f", "framecrc", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
               text=True, encoding="utf-8", errors="replace",
               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    num, den = 1, 1
    keys = []
    last = time.time()
    try:
        for line in p.stdout:
            m = re.match(r"#tb 0: (\d+)/(\d+)", line)
            if m:
                num, den = int(m.group(1)), int(m.group(2))
            elif line.strip() and not line.startswith("#"):
                f = line.split(",")
                if "F=" not in line:   # F= が無い = キーフレーム
                    keys.append(int(f[2]) * num / den)
                if progress and duration > 0 and time.time() - last >= 0.5:
                    last = time.time()
                    progress(min(1.0, max(0.0, int(f[2]) * num / den / duration)))
        p.wait()
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()
    return sorted(keys)


def snap_to_keyframes(segs, keys: list[float], duration: float) -> list[list[float]]:
    """区間の始まりを直前のキーフレーム、終わりを直後のキーフレームに合わせる(重なれば結合)。"""
    import bisect
    out: list[list[float]] = []
    for s, e in segs:
        i = bisect.bisect_right(keys, s + 1e-6) - 1
        ks = keys[i] if i >= 0 else 0.0
        j = bisect.bisect_left(keys, e - 1e-6)
        ke = keys[j] if j < len(keys) else duration
        if out and ks <= out[-1][1] + 1e-6:
            out[-1][1] = max(out[-1][1], ke)
        else:
            out.append([ks, ke])
    return out


def damaged_gops(ffmpeg: str, src: Path, segs, keys: list[float], progress: ProgressCB = None) -> list[tuple[float, float]]:
    """区間を一度デコードして、壊れたフレーム(参照フレームが見つからない等)を含む
    キーフレーム〜次のキーフレームの範囲を返す。監視カメラの録画にはこうした破損が
    混じることがあり、そのまま無劣化で繋ぐと Mac の再生(ハードウェアデコード)が止まる。"""
    import bisect
    bad: set[int] = set()
    total = sum(e - s for s, e in segs) or 1
    done = 0.0
    for s, e in segs:
        p = _popen([ffmpeg, "-hide_banner", "-v", "info", "-ss", f"{s + 0.001:.3f}", "-i", str(src),
                              # showinfo は既定で 1 枚ごとに画像全体のチェックサムを計算し、解読だけの約 3 倍の
                              # 時間がかかった(30 分 2880×1620 で 141 秒 → 解読だけなら 48 秒)。時刻だけ使うので計算しない
                              "-t", f"{e - s:.3f}", "-map", "0:v:0", "-vf", "showinfo=checksum=0", "-f", "null", "-"],
                             stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
        last = 0.0
        try:
            for line in p.stderr:
                m = re.search(r"pts_time:([\d.]+)", line)
                if m:
                    last = float(m.group(1))
                    if progress:
                        progress(min(1.0, (done + last) / total))
                    continue
                low = line.lower()
                if "[hevc" in low or "[h264" in low:
                    if "error" in low or "could not find ref" in low or "missing" in low or "invalid" in low:
                        # 解読の警告と時刻(showinfo)の行は順番がぴったりそろわず、壊れた箇所を前後 1 区間ずれて
                        # 判定することがあった(実行するたびに変わる。1 スレッドでも同じ)。前後のキーフレーム区間も
                        # 除けば毎回の判定をすべて含む(30 分で除く長さ 25 秒 → 59 秒)
                        i = bisect.bisect_right(keys, s + last + 1e-6) - 1
                        bad.update((i - 1, i, i + 1))
        except BaseException:
            p.kill()
            raise
        p.wait()
        done += e - s
    out = []
    for i in sorted(x for x in bad if -1 <= x < len(keys)):   # 前後に広げた分が範囲外になったものは除く
        a = keys[i] if i >= 0 else 0.0
        b = keys[i + 1] if i + 1 < len(keys) else float("inf")
        out.append((a, b))
    return out


def _probe_gop(ffmpeg: str, src: Path, a: float, b: "float | None") -> "tuple[bool, list[float]]":
    """キーフレーム a から b の手前まで(None = 最後まで)だけを読んで解読する。戻り値: (全部きれいに解読できたか, コマの時刻)。
    先に圧縮し直さずに切り出し、それを別に解読する。録画から直に解読すると、-t を付けても解読器が先読みして、
    次の区間の壊れを拾う(壊れていない手前の区間まで壊れていると出た。-t を -i の前に置いても同じ)"""
    cut = subprocess.run([ffmpeg, "-hide_banner", "-v", "error", "-ss", f"{a + 0.001:.3f}", "-i", str(src),
                          *(["-t", f"{max(0.001, b - a - 0.002):.3f}"] if b is not None else []),
                          "-map", "0:v:0", "-c", "copy", "-f", "nut", "pipe:1"], capture_output=True)
    p = subprocess.run([ffmpeg, "-hide_banner", "-v", "info", "-f", "nut", "-i", "pipe:0",
                        "-map", "0:v:0", "-c", "copy", "-f", "framecrc", "pipe:1",
                        "-map", "0:v:0", "-vf", "showinfo=checksum=0", "-fps_mode", "passthrough", "-f", "null", "-"],
                       input=cut.stdout, capture_output=True)
    out, err = p.stdout.decode("utf-8", "replace"), p.stderr.decode("utf-8", "replace")
    num, den, pts = 1, 1, []
    for line in out.splitlines():
        m = re.match(r"#tb 0: (\d+)/(\d+)", line)
        if m:
            num, den = int(m.group(1)), int(m.group(2))
        elif line and not line.startswith("#"):
            pts.append(int(line.split(",")[2]) * num / den)
    words = ("error", "could not find ref", "missing", "invalid")
    bad = any(("[hevc" in x or "[h264" in x) and any(w in x for w in words)
              for x in (line.lower() for line in err.splitlines()))
    shown = len(re.findall(r"pts_time:", err))
    pts.sort()
    return bool(pts) and not bad and shown >= len(pts), [a + t - pts[0] for t in pts]


def damage_holes(ffmpeg: str, src: Path, segs, keys: "list[float]", spots,
                 progress: ProgressCB = None, workers: int = 4) -> "list[tuple[float, float]]":
    """高速モードで除く範囲(0.9.217 で「本当に壊れた所だけ」に)。spots = 壊れていそうな所(破損チェックの結果、または
    damaged_gops)。その中と前後 1 区間のキーフレーム区間を 1 つずつ単独で解読し、
    - きれいに解読できた区間は残す(前後 1 区間ずつ必ず除くのはやめた。あれは続けて解読するときの判定のずれを
      補うためで、単独で調べればずれない)
    - 壊れた区間も、先頭からきれいに解読できるコマまでは残し、その後ろだけを除く(後ろのコマは前のコマの差分なので、
      途中で切っても残した分は正しく再生できる)"""
    import bisect
    from concurrent.futures import ThreadPoolExecutor
    last = len(keys) - 1
    cand: "set[int]" = set()
    for a, b in spots:
        # 時刻の丸めで隣の区間を数えないように、少し内側で見る
        i = bisect.bisect_right(keys, a + 0.05) - 1
        j = max(i, bisect.bisect_right(keys, b - 0.05) - 1)
        cand.update(range(i - 1, j + 2))
    end = lambda i: keys[i + 1] if i < last else float("inf")
    idx = [i for i in sorted(cand) if 0 <= i <= last and any(keys[i] < e and s < end(i) for s, e in segs)]
    done = [0]
    lock = threading.Lock()

    def one(i: int) -> "tuple[float, float] | None":
        a, b = keys[i], end(i)
        ok, pts = _probe_gop(ffmpeg, src, a, b if i < last else None)
        hole = None if ok else (a, b)
        if not ok and len(pts) > 2:
            # 先頭から何コマまできれいかを二分探索(lo コマは残せる、hi コマは残せない)
            cut = lambda n: (pts[n - 1] + pts[n]) / 2
            lo, hi = 0, len(pts)
            while hi - lo > 1:
                m = (lo + hi) // 2
                if _probe_gop(ffmpeg, src, a, cut(m))[0]:
                    lo = m
                else:
                    hi = m
            if lo >= 2:
                # 次のコマとの間が空いていても(そこでコマが抜けている)、残す長さは 1 コマ分だけ延ばす
                step = sorted(y - x for x, y in zip(pts, pts[1:]))[len(pts) // 2 - 1]
                hole = (min(cut(lo), pts[lo - 1] + step), b)
        with lock:
            done[0] += 1
            if progress:
                progress(done[0] / len(idx))
        return hole

    with ThreadPoolExecutor(max(1, workers)) as ex:
        return [h for h in ex.map(one, idx) if h]


def known_holes(ffmpeg: str, src: Path, segs, keys: "list[float]", damage: dict,
                progress: ProgressCB = None) -> "list[tuple[float, float]]":
    """破損チェックの結果から、高速モードで除く範囲を決める(0.9.218)。破損チェックで絞り込んだ所(holes)は
    調べ直さず、終わりだけこの一覧のキーフレームにそろえる(ずれると 1 つ前のキーフレームから切り出される)。
    中身の壊れ・途中で切れている所(holes に無い)だけ damage_holes で調べる"""
    if damage.get("holes") is None:
        return damage_holes(ffmpeg, src, segs, keys, damage.get("spots") or [], progress)
    hit = lambda a, b: any(a < e and s < b for s, e in segs)
    out = {}
    for a, b in damage["holes"]:
        k = min(keys, key=lambda t: abs(t - b))
        b = k if abs(k - b) < 0.05 else float("inf") if b > keys[-1] else b
        if hit(a, b):
            out[b] = a
    rest = (damage.get("unreadable") or []) + ([damage["missing"]] if damage.get("missing") else [])
    for a, b in damage_holes(ffmpeg, src, segs, keys, rest, progress) if rest else []:
        out[b] = min(a, out.get(b, a))
    return sorted((a, b) for b, a in out.items())


def is_gray_frame(st: dict) -> bool:
    """解読器が足りない参照コマの代わりに出す「灰色一色のコマ」か(signalstats の値から)。
    明るさの 10%・90% の値がどちらも 128 前後(118〜138)で、色がほぼ無い。灰色の中に小さな点が残るので、
    最小・最大ではなく 10%・90% の値で見る。灰色の上に動いた所(車など)だけが描かれたコマも、
    大部分が灰色ならここに入る(屋外のカメラ 30 分で 14 コマ。書き出すとちらつくので同じく除く)。
    普通の映像は 10%〜90% の幅が 100 前後あり、いちばん狭いものでも 40 以上だった"""
    try:
        return st["YLOW"] >= 118 and st["YHIGH"] <= 138 and st["SATAVG"] < 2
    except KeyError:
        return False


def gray_spans(ffmpeg: str, src: Path, ranges, progress: ProgressCB = None) -> "list[tuple[float, float]]":
    """ranges([[開始秒, 終了秒], ...])の中で、灰色一色のコマ(is_gray_frame)が続く範囲 [(最初のコマの時刻,
    最後のコマの時刻), ...] を返す。壊れた録画をソフトウェアで解読すると、キーフレーム区間の参照コマが
    見つからない所は 1 秒ほど灰色一色になり、標準モードで書き出すと灰色がちらついて見えた(0.9.39)。
    縮小(64×36)して調べるので、解読の時間とほぼ同じ(M2、30 分のうち壊れた箇所の前後 13 分で約 40 秒)。
    時刻は -copyts で元のまま。全体を解読した結果と 3,515 コマすべて一致した(屋外のカメラ 30 分)"""
    out: "list[tuple[float, float]]" = []
    total = sum(b - a for a, b in ranges) or 1.0
    done = 0.0
    for a, b in ranges:
        p = _popen([ffmpeg, "-hide_banner", "-loglevel", "error", "-copyts", "-ss", f"{a:.3f}", "-t", f"{b - a:.3f}",
                    "-i", str(src), "-map", "0:v:0",
                    "-vf", "scale=64:36:flags=neighbor,signalstats,metadata=print:file=-", "-f", "null", "-"],
                   stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace")
        run: "list[float] | None" = None          # 続いている灰色の範囲 [最初, 最後]
        t, st = None, {}

        def close(t, st):
            nonlocal run
            if t is None:
                return
            if is_gray_frame(st):
                if run:
                    run[1] = t
                else:
                    run = [t, t]
            elif run:
                out.append((run[0], run[1]))
                run = None
        try:
            for line in p.stdout:
                m = re.search(r"pts_time:([-\d.]+)", line)
                if m:
                    close(t, st)
                    t, st = float(m.group(1)), {}
                    if progress:
                        progress(min(1.0, (done + max(0.0, t - a)) / total))
                    continue
                m = re.match(r"lavfi\.signalstats\.(\w+)=([-\d.]+)", line)
                if m:
                    st[m.group(1)] = float(m.group(2))
        except BaseException:
            p.kill()
            p.wait()
            raise
        p.wait()
        close(t, st)
        if run:
            out.append((run[0], run[1]))
        done += b - a
    out.sort()
    merged: "list[list[float]]" = []
    for x, y in out:                               # 範囲の重なり(前後に広げた所)をまとめる
        if merged and x <= merged[-1][1] + 1e-3:
            merged[-1][1] = max(merged[-1][1], y)
        else:
            merged.append([x, y])
    return [(x, y) for x, y in merged]


def damage_ranges(spots, segs=None, margin: float = 3.0) -> "list[list[float]]":
    """壊れた箇所(find_damage の spots)を前後 margin 秒広げてまとめる。segs があれば、それと重なる所だけ。"""
    out: "list[list[float]]" = []
    for a, b in sorted(spots):
        a, b = max(0.0, a - margin), b + margin
        if segs is not None and not any(a < e and s < b for s, e in segs):
            continue
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


DAMAGE_VERSION = 4       # 2: コマの速さの区間(rates)も記録 / 3: 中身の壊れ・途中で切れている・開けないも調べる(0.9.36)
                         # 4: 壊れた箇所を「壊れたコマから次のキーフレームまで」にした。holes も記録(0.9.218)


def frame_rate_spans(times: "list[float]", smooth: int = 15, min_len: float = 3.0) -> "list[list[float]]":
    """各コマの時刻(並べたもの)から、コマの速さがほぼ同じ区間 [[開始秒, 終了秒, コマ/秒], ...] を作る。
    コマとコマの間隔から速さ(1 ÷ 間隔)を出し、前後 smooth コマの中央値でならす(1 コマだけの抜けは無視)。
    ならした速さが区間の速さから 1 割(最低 1 コマ/秒)以上変わったら区切り、min_len 秒より短い区間は前に含める。
    監視カメラは夜や動きが少ないときにコマの速さを落とす(例: 20 → 10 コマ/秒)ので、どこで変わったかを見るため。"""
    import statistics
    if len(times) < 3:
        return []
    dts = [max(1e-3, b - a) for a, b in zip(times, times[1:])]
    rates = [1.0 / d for d in dts]
    h = smooth // 2
    med = [statistics.median(rates[max(0, i - h):i + h + 1]) for i in range(len(rates))]
    bounds = [0]                                   # 区切りのコマの番号
    ref = med[0]
    for i, r in enumerate(med):
        if abs(r - ref) > max(1.0, ref * 0.1):
            bounds.append(i)
            ref = r
    bounds.append(len(times) - 1)
    spans = []
    for x, y in zip(bounds, bounds[1:]):
        a, b = times[x], times[y]
        if spans and b - a < min_len:              # 短すぎる区間は前に含める
            spans[-1][1] = b
            continue
        spans.append([a, b])
    out = []
    import bisect
    for a, b in spans:
        n = bisect.bisect_left(times, b) - bisect.bisect_left(times, a)
        fps = n / (b - a) if b > a else 0.0
        if out and abs(fps - out[-1][2]) <= max(1.0, out[-1][2] * 0.1):   # 前と同じ速さならつなげる
            pa, _, pf = out[-1]
            out[-1] = [pa, b, (pf * (a - pa) + fps * (b - a)) / (b - pa)]
        else:
            out.append([a, b, fps])
    return [[round(x, 2), round(y, 2), round(f, 1)] for x, y, f in out]


def find_damage(ffmpeg: str, src: Path, progress: ProgressCB = None, workers: int = 4) -> dict:
    """録画の壊れた箇所(解読エラーが出るキーフレーム区間)を速く探す(プレビュー画面の「破損チェック」)。

    1. パケットの情報だけを読み(解読しない。30 分で約 0.3 秒)、時刻が飛んでいる所(コマの抜け)を探す
    2. 飛びを含むキーフレーム区間だけを 1 区間ずつ解読して、解読エラーが出るか確かめる(並行。約 1〜3 秒)
    監視カメラの録画(屋外のカメラ 30 分 × 3 本、2026-11-24)では、壊れた箇所は必ずコマが抜けて時刻が飛んでいた
    (全体を解読する damaged_gops() と同じ 23 か所。飛びの無い約 1,700 区間を 1 つずつ解読してもエラー 0)。
    飛びの約 7 割はカメラがコマを落としただけで解読には問題がないので、2 で確かめる。
    時刻の飛びを伴わない壊れ方は見つけられない。
    3. 見つかった区間と前後 1 区間を 1 つずつ単独で調べ、本当に壊れた所(壊れたコマから次のキーフレームまで)だけに
       絞る(damage_holes。0.9.218)。2 だけだと、壊れていない手前の区間も先読みで拾い、実際の約 2 倍の長さに見えた
    戻り値: {"spots": [[開始秒, 終了秒], ...], "holes": 3 の結果(つなげる前。書き出しで使う), "suspects": 確かめた区間の数, "keys": キーフレームの数,
             "duration": 秒, "elapsed": かかった秒, "ver": DAMAGE_VERSION}"""
    import bisect
    import statistics
    from concurrent.futures import ThreadPoolExecutor
    t0 = time.time()
    p = subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(src), "-map", "0:v:0",
                        "-c", "copy", "-f", "framecrc", "-"], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    num, den = 1, 1
    rows: list[tuple[float, bool]] = []          # (時刻, キーフレームか)
    for line in p.stdout.splitlines():
        m = re.match(r"#tb 0: (\d+)/(\d+)", line)
        if m:
            num, den = int(m.group(1)), int(m.group(2))
        elif line and not line.startswith("#"):
            rows.append((int(line.split(",")[2]) * num / den, "F=" not in line))
    rows.sort()
    if len(rows) < 3:   # 開けない(先頭の目次が壊れている など)。以前は「壊れた箇所なし」と出ていた
        why = next((l.strip() for l in p.stderr.splitlines() if l.strip()), "")
        return {"spots": [], "suspects": 0, "keys": 0, "duration": 0.0, "rates": [],
                "error": "この動画は開けません(動画の目次が壊れているか、動画のファイルではありません)" + (f": {why[-120:]}" if why else ""),
                "elapsed": round(time.time() - t0, 2), "ver": DAMAGE_VERSION}
    # 4. 約 10 秒ごとにキーフレームを 1 枚ずつ解読する(30 分で 1〜3 秒)。目次(パケットの時刻)は無事なのに
    #    中身が 0 やでたらめになっている所は、時刻が飛ばないので 1・2 では見つからない。並行して動かす
    keys = [t for t, k in rows if k] or [rows[0][0]]
    step = statistics.median(b - a for a, b in zip(keys, keys[1:])) if len(keys) > 1 else 0.0
    period = max(10.0, step)
    kf: dict = {}
    th = threading.Thread(target=lambda: kf.update(_keyframe_decode(ffmpeg, src, period, step)), daemon=True)
    th.start()
    end = rows[-1][0] + (rows[-1][0] - rows[-2][0])
    nominal = statistics.median(b[0] - a[0] for a, b in zip(rows, rows[1:]))
    gaps = [a[0] for a, b in zip(rows, rows[1:]) if b[0] - a[0] > 1.5 * nominal]
    cand = sorted({max(0, bisect.bisect_right(keys, g + 1e-6) - 1) for g in gaps})
    span = lambda i: (keys[i], keys[i + 1] if i + 1 < len(keys) else end)
    done = [0]
    lock = threading.Lock()

    def check(i: int) -> bool:
        a, b = span(i)
        # 少しだけ後ろから(丸めで 1 つ前のキーフレームから読み始めて、前の区間のエラーを拾わないように)
        r = subprocess.run([ffmpeg, "-hide_banner", "-v", "error", "-ss", f"{a + 0.001:.3f}", "-i", str(src),
                            "-t", f"{b - a - 0.002:.3f}", "-map", "0:v:0", "-f", "null", "-"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        # 解読器(hevc / h264)の行だけを数える。null 出力の「dts が単調でない」警告は、時刻が詰まった所
        # で出るだけで壊れていない(数えると誤判定になった)
        bad = any(("[hevc" in l or "[h264" in l) for l in r.stderr.splitlines())
        with lock:
            done[0] += 1
            if progress:
                progress(0.25 * done[0] / max(1, len(cand)))   # 壊れた所が多い録画では、この後の絞り込みが約 3/4
        return bad

    with ThreadPoolExecutor(max(1, workers)) as ex:
        flags = list(ex.map(check, cand))
    found = [span(i) for i, bad in zip(cand, flags) if bad]
    holes = [(a, min(b, end)) for a, b in damage_holes(ffmpeg, src, [[0.0, float("inf")]], keys, found,
             (lambda p: progress(0.25 + 0.75 * p)) if progress else None, workers)] if found else []
    th.join()
    # 中身の壊れ: 解読できたキーフレームの間が、調べた間隔より大きく空いている所(その間のキーフレームが読めない)。
    # 解読エラーの行は使わない(H.265 はキーフレームだけを解読すると、壊れていなくても参照のエラーが出る)
    ok_keys = kf.get("times") or []
    lost: list[list[float]] = []
    if step > 0 and ok_keys:
        limit = max(3 * period, period + 10.0)
        pts = [rows[0][0]] + ok_keys + [end]
        for a, b in zip(pts, pts[1:]):
            if b - a > limit:
                lost.append([a + (step if a in ok_keys else 0.0), b])
    elif not ok_keys and kf.get("ran"):
        lost.append([rows[0][0], end])                 # キーフレームが 1 枚も解読できない
    # 途中で切れている: 目次の長さ(Duration)より、実際のデータが短い
    full = media_length(ffmpeg, src)
    missing = [round(end, 3), round(full, 3)] if full and full - end > 2.0 else None
    spots: list[list[float]] = []
    for a, b in sorted([tuple(x) for x in holes + lost + ([missing] if missing else [])]):
        if spots and a <= spots[-1][1] + 1e-3:
            spots[-1][1] = max(spots[-1][1], b)
        else:
            spots.append([a, b])
    if progress:
        progress(1.0)
    return {"spots": [[round(a, 3), round(b, 3)] for a, b in spots],
            "holes": [[round(a, 4), round(b, 4)] for a, b in holes], "suspects": len(cand), "keys": len(keys),
            "rates": frame_rate_spans([t for t, _ in rows]),
            "unreadable": [[round(a, 3), round(b, 3)] for a, b in lost], "missing": missing,
            "duration": round(max(end, full or 0.0), 3), "elapsed": round(time.time() - t0, 2), "ver": DAMAGE_VERSION}


def _keyframe_decode(ffmpeg: str, src: Path, period: float, step: float) -> dict:
    """period 秒ごとに 1 枚、キーフレームを解読する(解読する前のパケットを noise ビットストリームフィルターで捨てる。
    全部のキーフレームを解読すると 2880×1620 の H.265 30 分で 75 秒、間引くと 1.5 秒)。
    戻り値 {"ran": True, "times": 解読できたキーフレームの時刻}"""
    win = max(step * 1.05, 0.5)
    p = _popen([ffmpeg, "-hide_banner", "-v", "info",
                "-bsf:v", f"noise=drop='not(key)+gte(mod(pts*tb\\,{period:.3f})\\,{win:.3f})'",
                "-i", str(src), "-map", "0:v:0", "-vf", "showinfo=checksum=0", "-f", "null", "-"],
               stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    times: list[float] = []
    for line in p.stderr:
        m = re.search(r"pts_time:([\d.]+)", line)
        if m:
            times.append(float(m.group(1)))
    p.wait()
    return {"ran": True, "times": sorted(set(times))}


def media_length(ffmpeg: str, src: Path) -> float:
    """動画の目次に書かれた長さ(秒。ffmpeg の Duration)。分からなければ 0。"""
    p = subprocess.run([ffmpeg, "-hide_banner", "-i", str(src)], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", p.stderr)
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)) if m else 0.0


def subtract(segs, holes):
    """区間 segs から holes を取り除く。"""
    out = []
    for s, e in segs:
        cur = [(s, e)]
        for a, b in holes:
            nxt = []
            for x, y in cur:
                if b <= x or a >= y:
                    nxt.append((x, y))
                    continue
                if x < a:
                    nxt.append((x, a))
                if b < y:
                    nxt.append((b, y))
            cur = nxt
        out += [(x, y) for x, y in cur if y - x > 0.01]
    return out


def _export_copy(ffmpeg, src, dst, segs, progress, abr: int = 64, tl: "dict | None" = None,
                 damage: "dict | None" = None):
    """再エンコードなし(高速・無劣化)。
    - 区間はキーフレーム単位に揃える(始まりが直前のキーフレームまで伸びる)
    - 区間内の壊れた所(壊れたコマから次のキーフレームまで、通常 1 秒以内)は取り除く(damage_holes)
    - tl(早送りで残す設定)があれば、人がいない部分はキーフレームだけを tl["key"] 枚に 1 枚、
      圧縮し直さずに 1 コマずつ並べて残す(倍率 ≒ キーフレームの間隔 × コマの速さ × key。文字は描けない)。
      壊れた箇所のキーフレームは使わない。早送りの部分は無音
    - damage(破損チェックの結果)があれば、壊れた所はそれで決める(known_holes)。無ければ全部のコマを調べる"""
    keys = keyframe_times(ffmpeg, src)
    if tl and not keys:
        raise RuntimeError("キーフレームが見つからないため、高速モードの早送りを作れません(標準モードで書き出してください)")
    duration = keys[-1] + 10 if keys else max(e for _, e in segs)
    snapped = snap_to_keyframes(segs, keys, duration) if keys else [list(x) for x in segs]
    look = lambda a, b: (lambda p: progress(a + p * (b - a))) if progress else None
    if not keys:
        holes = []
    elif damage is not None:
        holes = known_holes(ffmpeg, src, snapped, keys, damage, look(0.0, 0.6))
    else:   # 全部のコマを調べて壊れていそうな区間を探し、そこを 1 区間ずつ確かめる
        near = damaged_gops(ffmpeg, src, snapped, keys, look(0.0, 0.5))
        holes = damage_holes(ffmpeg, src, snapped, keys, near, look(0.5, 0.6))
    clean = subtract(snapped, holes)
    removed_sec = sum(e - s for s, e in snapped) - sum(e - s for s, e in clean)
    info = {"removed": len(holes), "removed_sec": round(removed_sec, 2)}
    plan = [("keep", s, e) for s, e in clean]
    if tl:   # 人がいない部分: 使うキーフレームを選ぶ(壊れた箇所のものは除く)
        bad = [(a - 0.01, b) for a, b in (damage or find_damage(ffmpeg, src))["spots"]] + [(a - 0.01, b) for a, b in holes]
        for a, b in gaps_between(clean):
            # この部分のキーフレームの何枚目を使うか(時刻ではなく順番で選ぶ。キーフレームの一覧の時刻と、
            # 切り出したときの時刻は少しずつずれる(1 秒あたり約 0.001 秒)ので、時刻で選ぶと 30 分の録画では
            # ほとんど選ばれず、早送りが止まって見えた)。tl["key"] 枚に 1 枚、壊れた箇所のものは除く
            ks = [k for k in keys if a - 1e-3 <= k < b - 1e-3]
            use = [i for i, k in enumerate(ks) if i % tl["key"] == 0 and not any(x <= k < y for x, y in bad)]
            if use:
                plan.append(("fast", ks[0], (ks[-1], len(ks), use)))
        plan.sort(key=lambda x: x[1])
    if not plan:
        raise RuntimeError("書き出せる区間がありません(すべて壊れたフレームでした)")
    # 音声: MP4 に入れられる形式ならコピー、入れられない形式(監視カメラに多い G.711 = pcm_mulaw/alaw など)
    # は AAC に変換する(映像はコピーのまま。音声は軽いので変換はすぐ終わる)
    # abr = 0 なら音声なし。MP4 に入る形式はそのままコピー(ビットレートは元のまま)
    ac = audio_codec(ffmpeg, src) if abr > 0 else None
    # 早送りでは、つなぐ部品の音声の形式をそろえるため、いつも AAC にする(早送りの部品は無音の AAC)
    acodec = ["-an"] if ac is None else (["-c:a", "copy"] if ac in MP4_AUDIO and not tl else ["-c:a", "aac", "-b:a", f"{abr}k"])
    if tl:
        from fractions import Fraction
        cap = cv2.VideoCapture(str(src))
        fr = Fraction(cap.get(cv2.CAP_PROP_FPS) or 30.0).limit_denominator(100000)
        cap.release()
        ainfo = audio_format(ffmpeg, src) if ac else None
    with tempfile.TemporaryDirectory(prefix=TEMP_PREFIX) as td:
        parts = []
        for i, (kind, s, e) in enumerate(plan):
            # 早送りでは部品を MPEG-TS で作ってからつなぐ(MP4 のままつなぐと、キーフレームだけの部品と
            # 普通の部品で映像の付帯情報が食い違い、解読エラー「Invalid NAL unit size」が出た)
            part = Path(td) / (f"part{i:05d}.ts" if tl else f"part{i:05d}.mp4")
            if kind == "fast":   # e = (最後のキーフレームの時刻, キーフレームの数, 使う順番の一覧)
                last, nkeys, use = e
                # 1 回目: この部分のキーフレームだけを全部取り出す(圧縮し直さない)
                keyonly = Path(td) / f"keys{i:05d}.ts"
                _run([ffmpeg, "-y", "-hide_banner", "-copyts", "-ss", f"{s + 0.001:.3f}", "-t", f"{last - s + 0.05:.3f}",
                      "-i", str(src), "-map", "0:v:0", "-c:v", "copy", "-bsf:v", "noise=drop='not(key)'", "-f", "mpegts", str(keyonly)])
                # 2 回目: その中から使う順番のものだけを残し、1 コマずつの時刻に並べる
                drop = drop_expr(nkeys, tl["key"], use)
                bsf = f"noise=drop='{drop}',setts=pts=N*{fr.denominator}/{fr.numerator}/TB:dts=N*{fr.denominator}/{fr.numerator}/TB"
                times = use
                cmd = [ffmpeg, "-y", "-hide_banner", "-i", str(keyonly)]
                if ainfo:   # 無音の長さは音声の入力に付ける(出力に -t を付けると、時刻を付け直す前の元の時刻で
                    # 映像まで打ち切られ、キーフレームが十数枚しか残らなかった)
                    cmd += ["-f", "lavfi", "-t", f"{len(times) * fr.denominator / fr.numerator:.3f}",
                            "-i", f"anullsrc=r={ainfo[0]}:cl={ainfo[1]}"]
                cmd += ["-map", "0:v:0", "-c:v", "copy", "-bsf:v", bsf]
                if ainfo:
                    cmd += ["-map", "1:a", "-c:a", "aac", "-b:a", f"{abr}k"]
                _run(cmd + [str(part)])
            else:
                # s はキーフレームちょうど。少しだけ後ろを指定すると、そのキーフレームから始まる
                cmd = [ffmpeg, "-y", "-hide_banner", "-ss", f"{s + 0.001:.3f}", "-i", str(src)]
                if e != float("inf"):
                    cmd += ["-t", f"{max(0.01, e - s - 0.002):.3f}"]
                _run(cmd + ["-map", "0:v:0"] + (["-map", "0:a:0?"] if ac else []) + ["-c:v", "copy", *acodec,
                            "-avoid_negative_ts", "make_zero", str(part)])
            parts.append(part)
            if progress:
                progress(0.6 + 0.4 * (i + 1) / (len(plan) + 1))
        listfile = Path(td) / "list.txt"
        listfile.write_text("".join(f"file '{p}'\n" for p in parts), encoding="utf-8")
        # H.265 は形式の印を hvc1 にする(0.9.51)。監視カメラの録画は hev1 で、そのまま写すと Mac の QuickTime
        # Player・Safari(AVFoundation)では再生位置は進むのに絵が 1 枚も出なかった(標準モードは以前から hvc1)
        tag = ["-tag:v", "hvc1"] if video_codec(ffmpeg, src) == "hevc" else []
        _run([ffmpeg, "-y", "-hide_banner", "-f", "concat", "-safe", "0",
              "-i", str(listfile), "-c", "copy", *tag, "-movflags", "+faststart", str(dst)])
    return info


# ---------------------------------------------------------------- CLI ----

def fmt(t: float) -> str:
    h, rem = divmod(int(t), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def process(video: Path, model, args):
    print(f"\n▶ {video}")
    t0 = time.time()

    def prog(p):
        print(f"\r  解析中 {p * 100:5.1f}%", end="", flush=True)

    kw = dict(interval=args.interval, imgsz=args.imgsz, device=args.device, batch=args.batch,
              conf_floor=min(args.conf, args.conf_a or 1, args.conf_v or 1, 0.2), progress=prog, hwdec=args.hwdec)
    det = (detect_keyframes(video, model, **kw) if args.keyframe else None) or detect(video, model, **kw)
    duration = det["duration"]
    print(f"\r  解析完了 {duration:.1f}s 分を {time.time() - t0:.1f}s で処理" + " " * 10)

    segs = build_segments(det, conf=args.conf, min_box=args.min_box,
                          pad_before=args.pad_before, pad_after=args.pad_after,
                          merge_gap=args.merge_gap, min_segment=args.min_segment,
                          targets=args.targets, motion=args.motion, motion_thr=args.motion_thr,
                          conf_by={k: v for k, v in (("a", args.conf_a), ("v", args.conf_v)) if v is not None},
                          still_v=args.still_v)
    kept = sum(e - s for s, e in segs)
    for s, e in segs:
        print(f"  [残す] {fmt(s)} - {fmt(e)}  ({e - s:.1f}s)")
    print(f"  合計: {fmt(duration)} → {fmt(kept)}"
          f"({(1 - kept / duration) * 100 if duration else 0:.0f}% 削減)")

    if args.dry_run:
        return
    if not segs and args.gap != "fast":
        print("  人物が検出されなかったため出力しません。")
        return
    out_dir = Path(args.output) if args.output else video.parent
    dst = out_dir / f"{video.stem}{args.suffix}.mp4"
    print(f"  書き出し中 → {dst}")
    export(video, dst, segs, copy=args.copy,
           enc={"codec": args.codec, "mode": args.rate_mode, "crf": args.crf,
                "bitrate": args.bitrate, "speed": args.preset, "hw": args.enc_hw,
                "audio": args.audio_bitrate, "height": args.height,
                "gap": args.gap, "tl": args.tl_speed, "tl_key": args.tl_key})
    print("  完了")


def main():
    ap = argparse.ArgumentParser(description="監視カメラ映像から人が写っていないシーンを削除")
    ap.add_argument("inputs", nargs="+", help="mp4 ファイルまたはフォルダ")
    ap.add_argument("-o", "--output", help="出力フォルダ(既定: 入力と同じ場所)")
    ap.add_argument("--suffix", default="_people", help="出力ファイル名の接尾辞")
    ap.add_argument("--model", default="yolo26s.pt",
                    help="YOLO モデル(yolo26n/s/m.pt。大きいほど高精度・低速)")
    ap.add_argument("--conf", type=float, default=0.4, help="検出の信頼度しきい値 (0-1)。人(と --conf-a / --conf-v を省いた種類)")
    ap.add_argument("--conf-a", type=float, default=None, help="動物のしきい値(省くと --conf と同じ)")
    ap.add_argument("--conf-v", type=float, default=None, help="乗り物のしきい値(省くと --conf と同じ)")
    ap.add_argument("--still-v", action="store_true",
                    help="止まっている乗り物を無視(30 秒以内に同じ位置・同じ大きさで出た乗り物は数えない)")
    ap.add_argument("--interval", type=float, default=0.5, help="解析するフレームの間隔(秒)")
    ap.add_argument("--pad-before", type=float, default=2.0, help="検出前に残す秒数")
    ap.add_argument("--pad-after", type=float, default=2.0, help="検出後に残す秒数")
    ap.add_argument("--merge-gap", type=float, default=3.0,
                    help="この秒数以内の空白は削除せずつなげる")
    ap.add_argument("--min-segment", type=float, default=0.0,
                    help="これより短い区間は捨てる(誤検出対策)")
    ap.add_argument("--min-box", type=float, default=0.0,
                    help="画面に対する人物枠の最小面積比 (例 0.002)。遠くの小さな誤検出対策")
    ap.add_argument("--targets", default="p",
                    help="検出対象: p=人 a=動物 v=乗り物 の組み合わせ (例 pa)")
    ap.add_argument("--motion", default="off", choices=["off", "or", "only"],
                    help="動き検出: off=検出対象のみ / or=検出対象または動き / only=動きのみ")
    ap.add_argument("--motion-thr", type=float, default=0.02,
                    help="画面のこの割合以上が変化したら動きありとみなす (例 0.02 = 2%%)")
    ap.add_argument("--imgsz", type=int, default=640, help="推論解像度")
    ap.add_argument("--batch", type=int, default=8, help="推論バッチサイズ")
    ap.add_argument("--accel", default="auto", choices=["auto", "cpu", "gpu"],
                    help="人物検出に使う装置: auto(GPU があれば GPU)/ cpu / gpu"
                         "(Mac: Apple シリコンの GPU、Windows: DirectML で AMD・Intel・NVIDIA の GPU)")
    ap.add_argument("--keyframe", action="store_true",
                    help="キーフレームだけ読んで解析する(速い。キー間隔が長い所は全フレームで補う)")
    ap.add_argument("--hwdec", action="store_true",
                    help="動画の解読も GPU の動画回路で行う(CPU の負担が減る。1 本ずつの処理では速くならないことが多い)")
    ap.add_argument("--device", default="auto", help="(上級者向け)PyTorch のデバイスを直接指定: cpu / mps / cuda:0")
    ap.add_argument("--copy", action="store_true",
                    help="再エンコードせず高速出力(切れ目がキーフレーム単位でずれる)")
    ap.add_argument("--codec", default="h264", choices=["h264", "h265", "av1"],
                    help="再エンコードの形式: h264(互換性重視)/ h265(同じ画質でファイルが小さい)/ av1(GPU が対応している場合)")
    ap.add_argument("--enc-hw", default="cpu", choices=["cpu", "gpu"],
                    help="圧縮に使う装置: cpu / gpu(AMD・NVIDIA・Intel・Apple の GPU。使えなければ CPU)")
    ap.add_argument("--height", type=int, default=0, choices=list(ENC_HEIGHTS),
                    help="再エンコードの解像度(高さ)。0 = 元のまま / 1080 / 720(元より小さいときだけ縮小。--copy では使えない)")
    ap.add_argument("--audio-bitrate", type=int, default=64, choices=list(AUDIO_RATES),
                    help="音声のビットレート (kbps)。0 で音声なし")
    ap.add_argument("--gap", default="cut", choices=list(GAP_MODES),
                    help="人がいない部分: cut(カット)/ fast(早送りで残す。早送りの部分は無音)")
    ap.add_argument("--tl-speed", type=int, default=20,
                    help=f"早送りの倍率(標準モード、{TL_SPEED_RANGE[0]}〜{TL_SPEED_RANGE[1]})")
    ap.add_argument("--tl-key", type=int, default=1,
                    help=f"高速モードの早送り: キーフレームを何枚に 1 枚残すか({TL_KEY_RANGE[0]}〜{TL_KEY_RANGE[1]})")
    ap.add_argument("--rate-mode", default="crf", choices=["crf", "vbr", "cbr"],
                    help="画質の決め方: crf(画質優先・可変)/ vbr(平均ビットレート)/ cbr(固定ビットレート)")
    ap.add_argument("--crf", type=int, default=23, help="再エンコード画質(小さいほど高画質。H.265 は 28 前後が標準)")
    ap.add_argument("--bitrate", type=int, default=3000, help="vbr / cbr のビットレート (kbps)")
    ap.add_argument("--preset", default="veryfast", help="圧縮の速さ(x264 / x265 のプリセット。veryfast / medium / slow など)")
    ap.add_argument("--dry-run", action="store_true", help="検出結果の表示のみ")
    args = ap.parse_args()

    videos: list[Path] = []
    for p in map(Path, args.inputs):
        if p.is_dir():
            videos += sorted(x for x in p.iterdir()
                             if x.suffix.lower() in VIDEO_EXTS
                             and not x.stem.endswith(args.suffix))
        elif p.is_file():
            videos.append(p)
        else:
            print(f"見つかりません: {p}", file=sys.stderr)
    if not videos:
        sys.exit("処理対象の動画がありません")

    if args.accel == "gpu" and not gpu_info()["available"]:
        print("GPU は使えないので CPU で検出します: " + gpu_info()["reason"], file=sys.stderr)
    args.accel = resolve_accel(args.accel)
    manual = args.device != "auto"       # PyTorch のデバイスを直接指定した場合(以前の方式)
    if not manual:
        args.device = predict_device(args.accel)
    g = gpu_info()
    print(f"モデル: {args.model} / 人物検出: "
          + (f"PyTorch {args.device}" if manual else f"GPU({g['name']})" if args.accel == "gpu" else "CPU")
          + (" / 解読: GPU" if args.hwdec else ""))
    model = load_model(args.model, "cpu" if manual else args.accel)   # "cpu" = PyTorch のモデル
    if args.keyframe:
        print("読み込み: キーフレーム方式(キー間隔が長い録画は全フレームで補う・向かなければ全フレーム)")
    for v in videos:
        try:
            process(v, model, args)
        except Exception as e:
            print(f"  エラー: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
