# 監視カメラデータ削減  Copyright (C) 2026 karry(tkcob)
# SPDX-License-Identifier: AGPL-3.0-or-later  (全文は LICENSE。このプログラムは無保証です)
"""テスト用の共通部品: 試験用の動画を作る・JavaScript を動かす。"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import trim_people as tp  # noqa: E402


def ffmpeg() -> str:
    return tp.find_ffmpeg()


def make_clip(path: Path, seconds: float = 6, fps: int = 20, gop: int = 20, size: str = "320x240",
              codec: str = "libx264", drop: tuple = (), audio: bool = False) -> Path:
    """試験用の動画(testsrc)。gop = キーフレームの間隔(コマ数)。
    drop: 捨てるパケットの番号(キーフレーム以外)。(監視カメラの「コマの抜け」と、
    参照先が無くなることによる解読エラーを再現する)。H.264 はコマが抜けても解読エラーの行を出さないので、
    壊れた録画の試験には libx265(監視カメラと同じ H.265)を使う。"""
    cmd = [ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=size={size}:rate={fps}"]
    if audio:
        cmd += ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000"]
    cmd += ["-t", str(seconds), "-c:v", codec, "-g", str(gop), "-keyint_min", str(gop), "-sc_threshold", "0",
            "-bf", "0", "-pix_fmt", "yuv420p"]
    if codec == "libx264":
        cmd += ["-x264-params", "scenecut=0"]
    if codec == "libx265":
        cmd += ["-x265-params", f"keyint={gop}:min-keyint={gop}:scenecut=0:bframes=0:log-level=error",
                "-tag:v", "hvc1"]
    if audio:
        cmd += ["-c:a", "aac", "-shortest"]
    if drop:
        # noise ビットストリームフィルター: drop の式が真のパケットを捨てる(キーフレームは残す)
        expr = "+".join(f"eq(n\\,{n})" for n in drop)
        cmd += ["-bsf:v", f"noise=drop='not(key)*({expr})'"]
    cmd.append(str(path))
    subprocess.run(cmd, check=True, capture_output=True)
    return path


def js_engine():
    """JavaScript を動かすコマンド(node、無ければ Mac の osascript)。どちらも無ければ None。"""
    if shutil.which("node"):
        return ["node"]
    if sys.platform == "darwin" and shutil.which("osascript"):
        return ["osascript", "-l", "JavaScript"]
    return None


def run_js(files: list, expr: str):
    """JavaScript のファイルを読み込んでから expr(JSON.stringify(...) の形)を評価し、結果を JSON で返す。"""
    eng = js_engine()
    src = "\n".join(Path(f).read_text(encoding="utf-8") for f in files)
    if eng[0] == "node":
        src = "var window = globalThis;\n" + src + f"\nprocess.stdout.write({expr});"
    else:
        src = src + "\n" + expr
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as f:
        f.write(src)
        name = f.name
    try:
        out = subprocess.run(eng + [name], check=True, capture_output=True, text=True, encoding="utf-8").stdout
    finally:
        Path(name).unlink(missing_ok=True)
    return json.loads(out)


def make_vfr_clip(path: Path, parts=((20, 10), (10, 10))) -> Path:
    """途中でコマの速さが変わる動画(監視カメラが夜に 20 → 10 コマ/秒に落とすのと同じ)。
    parts = ((コマ/秒, 秒), ...) をつなぐ。時刻は途切れずに続く。"""
    tmp = Path(tempfile.mkdtemp(dir=path.parent))
    names = []
    for i, (fps, sec) in enumerate(parts):
        n = tmp / f"p{i}.mp4"
        subprocess.run([ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=size=320x240:rate={fps}",
                        "-t", str(sec), "-c:v", "libx264", "-g", str(fps), "-pix_fmt", "yuv420p",
                        "-video_track_timescale", "1000", str(n)], check=True, capture_output=True)
        names.append(n)
    lst = tmp / "list.txt"
    lst.write_text("".join(f"file '{n.as_posix()}'\n" for n in names), encoding="utf-8")
    subprocess.run([ffmpeg(), "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                    str(path)], check=True, capture_output=True)
    shutil.rmtree(tmp, ignore_errors=True)
    return path


class NoBoxModel:
    """検出を何も返さない代わりのモデル(時刻・サンプルの取り方だけを試すため。YOLO を読み込まない)。"""
    class _R:
        boxes = None

    def predict(self, frames, **kw):
        return [self._R() for _ in frames]
