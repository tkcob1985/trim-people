#!/bin/bash
# ===== Surveillance video reducer: first-time setup (Mac) =====
# Double-click this file once. It creates .venv, installs the packages and checks that they load.
# 0.9.175: this file is in the Mac folder; work in the tool folder one level up
cd "$(dirname "$0")/.." || exit 1

pause_exit() { echo; read -n 1 -s -r -p "Press any key to close"; echo; exit "$1"; }

# Apple silicon (M1 or later) is recommended. hw.optional.arm64 is 1 on Apple silicon even under Rosetta.
# Intel Macs are not recommended but work on macOS 13 or later (tested on MacBook Pro 2017 / macOS 13, 0.9.139).
if [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" != "1" ]; then
  MACOS_MAJOR="$(sw_vers -productVersion | cut -d. -f1)"
  if [ "${MACOS_MAJOR:-0}" -lt 13 ]; then
    echo "On a Mac with an Intel processor, macOS 13 (Ventura) or later is needed."
    echo "(Intel のプロセッサの Mac では、macOS 13(Ventura)以上が必要です)"
    pause_exit 1
  fi
  echo "Note: this Mac has an Intel processor (not recommended). It works, but analysis uses only the CPU and is slow."
  echo "(注意: Intel のプロセッサの Mac です(非推奨)。動きますが、解析は CPU だけになり時間がかかります)"
  echo
fi

# Python 3.12, 3.13 or 3.14 (tested; 0.9.144). Prefer 3.14, then 3.13, then 3.12 (0.9.150: 3.14 is recommended). Prefer the python.org build;
# /usr/bin/python3 (Apple's) is too old. Intel Macs: 3.12 only (PyTorch for Intel Macs stops at 2.2.2, which needs 3.12 or older).
MAXMINOR=14
[ "$(sysctl -n hw.optional.arm64 2>/dev/null)" != "1" ] && MAXMINOR=12
PY=""
for c in /Library/Frameworks/Python.framework/Versions/3.14/bin/python3.14 /Library/Frameworks/Python.framework/Versions/3.13/bin/python3.13 \
         /Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12 python3.14 python3.13 python3.12 python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c "import sys; sys.exit(0 if (3, 12) <= sys.version_info[:2] <= (3, $MAXMINOR) else 1)" 2>/dev/null; then
    PY="$c"; break
  fi
done
if [ -z "$PY" ]; then
  if [ "$MAXMINOR" = 12 ]; then
    echo "Python 3.12 was not found. On a Mac with an Intel processor, only Python 3.12 can be used."
    echo "Install Python 3.12 from https://www.python.org/downloads/ and run this file again."
    echo "(Python 3.12 が見つかりません。Intel の Mac では Python 3.12 だけが使えます。python.org から Python 3.12 を入れてから、もう一度このファイルを開いてください)"
  else
    echo "Python 3.12, 3.13 or 3.14 was not found."
    echo "Install Python (3.12 to 3.14) from https://www.python.org/downloads/ and run this file again."
    echo "(Python 3.12〜3.14 が見つかりません。python.org から Python(3.12・3.13・3.14 のどれか)を入れてから、もう一度このファイルを開いてください)"
  fi
  pause_exit 1
fi
PYVER="$("$PY" -c "import sys; print('%d.%d' % sys.version_info[:2])")"
echo "Using: $PY ($("$PY" --version 2>&1))"
# 0.9.151: say so when the recommended Python 3.14 is not the one used (Apple silicon only; shown again at the end)
pynote() {
  echo "    Note: Python 3.14 (recommended) was not found, so Python $PYVER is used. It works as it is."
  echo "    To use 3.14: install Python 3.14 from https://www.python.org/downloads/, delete the .venv folder in the tool folder (one level above this Mac folder), then run this file again."
  echo "    (おすすめの Python 3.14 が見つからないので $PYVER を使います。このままでも動きます。3.14 を使うには、python.org から 3.14 を入れ、ツールのフォルダ(この Mac フォルダの 1 つ上)の .venv を削除してから、もう一度このファイルを開いてください)"
}
OLDPY=""
[ "$MAXMINOR" = 14 ] && [ "${PYVER#3.}" -lt 14 ] 2>/dev/null && OLDPY=1
[ -n "$OLDPY" ] && pynote

# python.org's Python needs "Install Certificates.command" once, or HTTPS downloads (the AI model) fail.
if ! "$PY" -c "import ssl, os, sys; p = ssl.get_default_verify_paths(); sys.exit(0 if (p.cafile and os.path.exists(p.cafile)) or (p.capath and os.listdir(p.capath)) else 1)" 2>/dev/null; then
  CERT="/Applications/Python $PYVER/Install Certificates.command"
  echo
  echo "The SSL certificates of Python are not installed yet."
  echo "Double-click \"Install Certificates.command\" in the \"Python $PYVER\" folder of Applications, then run this file again."
  echo "(Python の証明書が入っていません。アプリケーションの「Python $PYVER」フォルダの"
  echo " 「Install Certificates.command」をダブルクリックしてから、もう一度このファイルを開いてください)"
  [ -e "$CERT" ] && open -R "$CERT"
  pause_exit 1
fi

# 0.9.146: stop here if this folder's server is running (same as setup.bat 0.9.145). macOS can replace files in use,
# but updating packages under a running server mixes old and new parts (a running job may fail).
# The server is "python app.py" whose working folder is this folder (the venv's python shows up as Python.app,
# so the command line does not contain .venv; check the working folder with lsof instead).
HERE="$(pwd -P)"
RUNNING=""
for pid in $(pgrep -f "app\.py" 2>/dev/null); do
  [ "$(lsof -a -d cwd -p "$pid" -Fn 2>/dev/null | sed -n 's/^n//p' | head -1)" = "$HERE" ] && RUNNING=1
done
if [ -n "$RUNNING" ]; then
  echo
  echo "The tool is running, so setup cannot update it."
  echo "Stop it first: double-click stop.command (or close the Terminal window of start.command), then run this file again."
  echo "(ツールが動いているので更新できません。stop.command で止めてから(または start.command のターミナルの窓を閉じてから)、もう一度このファイルを開いてください)"
  pause_exit 1
fi

echo "[1/4] Creating virtual environment (.venv) ..."
if [ -x .venv/bin/python ] && ! .venv/bin/python -c "import sys; sys.exit(0 if (3, 12) <= sys.version_info[:2] <= (3, $MAXMINOR) else 1)" 2>/dev/null; then
  echo "The existing .venv was made with $(.venv/bin/python --version 2>&1), which is not supported (3.12 to 3.14)."
  echo "Delete the .venv folder in the tool folder (one level above this Mac folder) and run this file again."
  echo "(今ある .venv は対応していない版の Python で作られています。ツールのフォルダ(この Mac フォルダの 1 つ上)の .venv を削除してから、もう一度このファイルを開いてください)"
  pause_exit 1
fi
if [ ! -x .venv/bin/python ]; then
  "$PY" -m venv .venv || { echo "Setup FAILED (venv)."; pause_exit 1; }
else
  # 0.9.150: an existing .venv is kept. If a newer Python is installed, say how to switch to it.
  VENVVER="$(.venv/bin/python -c "import sys; print('%d.%d' % sys.version_info[:2])")"
  if [ "${VENVVER#3.}" -lt "${PYVER#3.}" ] 2>/dev/null; then
    echo "    Note: .venv uses Python $VENVVER, but Python $PYVER is installed."
    echo "    To use $PYVER: delete the .venv folder in the tool folder (one level above this Mac folder), then run this file again."
    echo "    (.venv は Python $VENVVER で作られています。$PYVER を使うには、ツールのフォルダ(この Mac フォルダの 1 つ上)の .venv を削除してから、もう一度このファイルを開いてください)"
  fi
fi
echo "[2/4] Installing packages (about 1 GB, this can take several minutes) ..."
.venv/bin/python -m pip install -r requirements.txt --timeout 60 --retries 10 || { echo; echo "Setup FAILED (pip). Check the network and run this file again."; pause_exit 1; }
echo "[3/4] Creating config.json ..."
[ -e config.json ] || cp config.example.json config.json
# Allow the other .command files to be double-clicked without the "cannot be opened" warning
chmod +x Mac/*.command 2>/dev/null
xattr -dr com.apple.quarantine . 2>/dev/null
echo "[4/4] Checking that the packages can be loaded ..."
FAIL=""
for m in torch cv2 ultralytics flask imageio_ffmpeg; do
  .venv/bin/python -c "import $m" || FAIL=1
done
if [ -n "$FAIL" ]; then
  echo; echo "Some packages were installed but could NOT be loaded (see the errors above)."
  pause_exit 1
fi
echo
[ -n "$OLDPY" ] && pynote
echo "Setup finished. Double-click start.command to launch."
echo "(準備ができました。start.command をダブルクリックすると画面が開きます)"
echo "Tip: turn off Low Power Mode on macOS, or analysis becomes much slower."
pause_exit 0
