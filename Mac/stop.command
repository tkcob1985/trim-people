#!/bin/bash
# ===== Person scene extractor: stop (Mac) =====
# 0.9.175: this file is in the Mac folder; work in the tool folder one level up
cd "$(dirname "$0")/.." || exit 1
.venv/bin/python stop.py "$@"
read -n 1 -s -r -p "Press any key to close"
