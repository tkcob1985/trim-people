#!/usr/bin/env python3
# 監視カメラデータ削減  Copyright (C) 2026 karry(tkcob)
# SPDX-License-Identifier: AGPL-3.0-or-later  (全文は LICENSE。このプログラムは無保証です)
"""監視カメラデータ削減のサーバーを止める(stop.bat から呼ばれる)。

- このフォルダで起動した app.py をすべて止める(閉じ忘れて二重に残ったものも含む)
- 処理キューに実行中・待機中のジョブがあれば、止めてよいか確認する(止めると取り消される)
- --port N を付けると、そのポートで待ち受けているサーバーだけを止める
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

import psutil

HERE = Path(__file__).resolve().parent


def active_jobs(port: int) -> "int | None":
    """実行中・待機中のジョブ数。サーバーに繋がらなければ None。"""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/queue", timeout=3) as r:
            q = json.load(r)
    except Exception:
        return None
    return sum(j.get("state") in ("queued", "loading", "running") for j in q.get("jobs", []))


def same_dir(p: psutil.Process) -> bool:
    try:
        return Path(p.cwd()).resolve() == HERE
    except (psutil.Error, OSError):
        return False


def server_procs(port: "int | None") -> list[psutil.Process]:
    """止める対象(app.py の本体と、それを起動した .venv の python)。"""
    found: dict[int, psutil.Process] = {}
    if port is not None:
        def listens(conns) -> bool:
            return any(c.status == psutil.CONN_LISTEN and c.laddr and c.laddr.port == port for c in conns)
        try:
            pids = {c.pid for c in psutil.net_connections("tcp") if c.pid and listens([c])}
        except psutil.AccessDenied:
            # 0.9.225: Mac では PC 全体の接続の一覧に管理者の権限が要り、他のユーザーのプロセスがあると断られる
            # (--port で止められなかった)。自分の python のプロセスだけを 1 つずつ調べる
            pids = set()
            for p in psutil.process_iter(["name"]):
                try:
                    if "python" in (p.info["name"] or "").lower() and listens(p.net_connections("tcp")):
                        pids.add(p.pid)
                except psutil.Error:
                    pass
        cands = [psutil.Process(pid) for pid in pids]
    else:
        cands = []
        for p in psutil.process_iter(["name", "cmdline"]):
            try:
                cmd = p.info["cmdline"] or []
                if "python" in (p.info["name"] or "").lower() and "app.py" in cmd and same_dir(p):
                    cands.append(p)
            except psutil.Error:
                pass
    for p in cands:
        found[p.pid] = p
        try:   # .venv\Scripts\python.exe は本体の python を子プロセスとして起動する
            par = p.parent()
            if par and "python" in par.name().lower() and same_dir(par):
                found[par.pid] = par
        except psutil.Error:
            pass
    # サーバーから起動された ffmpeg なども止める(残ると書きかけのファイルを掴んだままになる)
    for p in list(found.values()):
        try:
            for c in p.children(recursive=True):
                found[c.pid] = c
        except psutil.Error:
            pass
    me = psutil.Process()
    return [p for p in found.values() if p.pid not in (me.pid, me.ppid())]


def main():
    ap = argparse.ArgumentParser(description="監視カメラデータ削減のサーバーを止める")
    ap.add_argument("--port", type=int, help="このポートのサーバーだけを止める(既定: このフォルダの全サーバー)")
    ap.add_argument("-y", "--yes", action="store_true", help="処理中でも確認せずに止める")
    args = ap.parse_args()

    procs = server_procs(args.port)
    if not procs:
        print("動いているサーバーはありません。")
        return

    n = active_jobs(args.port or 8765)
    if n and not args.yes:
        print(f"処理キューに実行中・待機中のジョブが {n} 件あります。止めると取り消されます。")
        if input("それでも止めますか？ [y/N]: ").strip().lower() not in ("y", "yes"):
            print("止めませんでした。")
            return

    for p in procs:
        try:
            p.terminate()
        except psutil.Error:
            pass
    gone, alive = psutil.wait_procs(procs, timeout=5)
    for p in alive:
        try:
            p.kill()
        except psutil.Error:
            pass
    print(f"サーバーを止めました(プロセス {len(procs)} 個)。")
    print("start.bat の黒いウィンドウ(Mac は start.command のターミナルの窓)が残っている場合は閉じてください。")


if __name__ == "__main__":
    sys.exit(main())
