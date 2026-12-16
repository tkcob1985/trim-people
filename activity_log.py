# 監視カメラデータ削減  Copyright (C) 2026 karry(tkcob)
# SPDX-License-Identifier: AGPL-3.0-or-later  (全文は LICENSE。このプログラムは無保証です)
"""動作の記録(ログ)。0.9.140、ユーザー指定 2026-12-08。

ほかの人が使っていてエラーが出たとき、画面の「ログ」からコピーして作者に送ってもらうための記録。
- 記録はこの PC のツールのフォルダの logs/ に 1 日 1 ファイル(activity-YYYY-MM-DD.log)で残すだけで、どこにも送らない
- 細かさ(level): basic = 起動・終了・エラーだけ / std = 解析・書き出しの開始と結果・設定の変更も(既定) /
  detail = 画面からの操作(POST)もすべて
- 残す期間(days)を過ぎたファイルは消す。1 日のファイルが DAY_MAX を超えたら、その日はそれ以上書かない
- パスに出るホームフォルダ(ユーザー名を含む)は ~ に置き換える
記録できなくても処理は止めない(すべての失敗を飲み込む)。
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

LEVELS = {"basic": 1, "std": 2, "detail": 3}
LEVEL_NAMES = {"basic": "簡易", "std": "標準", "detail": "くわしい"}
DAYS_CHOICES = (1, 3, 7, 14, 30)
DAY_MAX = 5_000_000            # 1 日のファイルの上限(バイト)
REPORT_MAX = 40_000            # コピー用の文章の上限(文字)。メールやチャットに貼れる大きさ

# TP_LOG_DIR: 別の場所に書く(自動テストが本物の記録に書かないため。tests/__init__.py で一時フォルダに)
DIR: Path = Path(os.environ["TP_LOG_DIR"]) if os.environ.get("TP_LOG_DIR") else Path(__file__).resolve().parent / "logs"
STATE = {"on": True, "level": "std", "days": 7}
_LOCK = threading.Lock()
_FULL: set = set()             # 上限に達した日(その日はもう書かない)
_PRUNED = {"day": None}


def _home_variants() -> list:
    h = str(Path.home())
    out = {h, h.replace("\\", "/")}
    return sorted((v for v in out if len(v) > 3), key=len, reverse=True)


_HOMES = _home_variants()


def mask(text: str) -> str:
    """ホームフォルダ(ユーザー名を含む)を ~ に置き換える。"""
    s = str(text)
    for h in _HOMES:
        s = s.replace(h, "~")
    return s


def configure(on=None, level=None, days=None) -> dict:
    """設定を変える。おかしな値は無視して今の値のまま。今の設定を返す。"""
    if on is not None:
        STATE["on"] = bool(on)
    if level in LEVELS:
        STATE["level"] = level
    try:
        if days is not None and int(days) in DAYS_CHOICES:
            STATE["days"] = int(days)
    except (TypeError, ValueError):
        pass
    _PRUNED["day"] = None
    return dict(STATE)


def enabled(level: str = "std") -> bool:
    return STATE["on"] and LEVELS.get(level, 2) <= LEVELS[STATE["level"]]


def _file(day: str) -> Path:
    return DIR / f"activity-{day}.log"


def files() -> list:
    """残っている記録のファイル(古い順)。"""
    try:
        return sorted(DIR.glob("activity-????-??-??.log"))
    except OSError:
        return []


def prune(now: "float | None" = None):
    """残す期間を過ぎたファイルを消す。"""
    limit = time.strftime("%Y-%m-%d", time.localtime((now or time.time()) - (STATE["days"] - 1) * 86400))
    for p in files():
        if p.stem[len("activity-"):] < limit:
            try:
                p.unlink()
            except OSError:
                pass


def write(msg: str, level: str = "std", kind: str = "操作"):
    """1 件書く。msg は複数行でもよい(2 行目からは字下げ)。"""
    if not enabled(level):
        return
    try:
        now = time.time()
        day = time.strftime("%Y-%m-%d", time.localtime(now))
        with _LOCK:
            if _PRUNED["day"] != day:
                _PRUNED["day"] = day
                prune(now)
            if day in _FULL:
                return
            DIR.mkdir(exist_ok=True)
            p = _file(day)
            lines = mask(msg).rstrip().splitlines() or [""]
            text = f"{time.strftime('%H:%M:%S', time.localtime(now))} [{kind}] {lines[0]}\n" + "".join(f"    {ln}\n" for ln in lines[1:])
            if p.exists() and p.stat().st_size + len(text.encode("utf-8")) > DAY_MAX:
                _FULL.add(day)
                text = f"{time.strftime('%H:%M:%S', time.localtime(now))} [記録] この日の記録が上限に達したので、ここから先は書きません\n"
            with open(p, "a", encoding="utf-8") as f:
                f.write(text)
    except Exception:  # noqa: BLE001
        pass


def clear() -> int:
    """記録をすべて消す。消したファイルの数を返す。"""
    n = 0
    with _LOCK:
        for p in files():
            try:
                p.unlink()
                n += 1
            except OSError:
                pass
        _FULL.clear()
    return n


def entries(body: str) -> list:
    """1 日のファイルの中身を 1 件ずつに分ける(字下げした行は前の件の続き)。"""
    out = []
    for line in body.splitlines(keepends=True):
        if line.startswith("    ") and out:
            out[-1] += line
        elif line.strip():
            out.append(line if line.endswith("\n") else line + "\n")
    return out


def read_tail(max_chars: int = REPORT_MAX) -> str:
    """残っている記録の新しい方から max_chars 文字ぶん。新しいものほど上(日付の見出しも新しい日から。0.9.142)。"""
    parts, total = [], 0
    for p in reversed(files()):
        try:
            body = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        day = p.stem[len("activity-"):]
        items, cut = [], False
        for ent in reversed(entries(body)):
            if total + len(ent) > max_chars:
                cut = True
                break
            items.append(ent)
            total += len(ent)
        if items:
            parts.append(f"=== {day} ===\n" + "".join(items))
        if cut:
            parts.append("(これより古い記録は、長いので省略しました)\n")
            break
    return "".join(parts)


def size() -> int:
    t = 0
    for p in files():
        try:
            t += p.stat().st_size
        except OSError:
            pass
    return t


# ---- 設定の変更を書く(config.json を書くたびに前との違いを見る) ----
SKIP_KEYS = {"recent", "rates", "kept_ratio", "terms", "tour_seen"}   # 頻繁に変わる・調べるのに要らない


def shorten(s: str, n: int) -> str:
    return s if len(s) <= n else s[:n] + "…"


def _short(v) -> str:
    s = json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v
    return s if len(s) <= 200 else s[:200] + "…"


def config_diff(old: dict, new: dict) -> list:
    """設定ファイルの前後の違いを「項目: 前 → 後」の文の並びで返す(辞書は 1 段だけ中を見る)。"""
    out = []
    for k in sorted(set(old) | set(new)):
        if k in SKIP_KEYS or old.get(k) == new.get(k):
            continue
        a, b = old.get(k), new.get(k)
        if isinstance(a, dict) and isinstance(b, dict):
            for sk in sorted(set(a) | set(b)):
                if a.get(sk) != b.get(sk):
                    out.append(f"{k}.{sk}: {_short(a.get(sk)) if sk in a else '(なし)'} → {_short(b.get(sk)) if sk in b else '(なし)'}")
        else:
            out.append(f"{k}: {_short(a) if k in old else '(なし)'} → {_short(b) if k in new else '(なし)'}")
    return out

