#!/bin/bash
# ===== 自動テスト(Mac) =====
# 0.9.175: this file is in the Mac folder; work in the tool folder one level up
cd "$(dirname "$0")/.." || exit 1
.venv/bin/python -W ignore -m unittest discover -s tests -t . -v
echo; read -n 1 -s -r -p "Press any key to close"
