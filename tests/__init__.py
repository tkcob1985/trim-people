# 自動テストが、ツールのフォルダの本物のログ(logs/)に書かないようにする(0.9.140)
import os
import tempfile

os.environ.setdefault("TP_LOG_DIR", tempfile.mkdtemp(prefix="trim_people_test_logs_"))
