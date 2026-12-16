# 監視カメラデータ削減  Copyright (C) 2026 karry(tkcob)
# SPDX-License-Identifier: AGPL-3.0-or-later  (全文は LICENSE。このプログラムは無保証です)
"""自動テストを実行して、結果を JSON で出す(画面の「環境チェック」→「自動テストを実行」が使う)。

    python tests/run.py          # JSON を出力
戻り値: {"ok": bool, "total", "passed", "failed", "skipped", "elapsed",
         "tests": [{"id", "name", "doc", "status": "ok"|"fail"|"error"|"skip", "message"}]}
"""
import io
import json
import sys
import time
import unittest
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class Collect(unittest.TestResult):
    def __init__(self):
        super().__init__()
        self.rows = []

    def _row(self, test, status, message=""):
        doc = (test.shortDescription() or "").strip()
        self.rows.append({"id": test.id(), "name": test.id().split(".")[-1], "doc": doc,
                          "status": status, "message": message})

    def addSuccess(self, test):
        super().addSuccess(test)
        self._row(test, "ok")

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self._row(test, "fail", self._exc_info_to_string(err, test)[-1500:])

    def addError(self, test, err):
        super().addError(test, err)
        self._row(test, "error", self._exc_info_to_string(err, test)[-1500:])

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self._row(test, "skip", reason)


def main():
    warnings.simplefilter("ignore")
    sys.path.insert(0, str(ROOT))
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), top_level_dir=str(ROOT))
    res = Collect()
    t0 = time.time()
    real_out, real_err = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = io.StringIO()       # テスト中の表示(サーバーのログ等)は結果に混ぜない
    try:
        suite.run(res)
    finally:
        sys.stdout, sys.stderr = real_out, real_err
    rows = res.rows
    out = {"ok": res.wasSuccessful(), "total": len(rows), "passed": sum(r["status"] == "ok" for r in rows),
           "failed": sum(r["status"] in ("fail", "error") for r in rows),
           "skipped": sum(r["status"] == "skip" for r in rows), "elapsed": round(time.time() - t0, 2), "tests": rows}
    sys.stdout.write(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
