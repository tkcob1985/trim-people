#!/bin/bash
# ===== Person scene extractor: start (Mac) =====
# 0.9.175: this file is in the Mac folder; work in the tool folder one level up
cd "$(dirname "$0")/.." || exit 1
export TP_LAUNCHER=1   # tells app.py it can be restarted from the browser (exit code 3 = restart)
if [ ! -d .venv ]; then
  echo "Run setup first: double-click setup.command."
  echo "(先に setup.command をダブルクリックして準備してください)"
  read -n 1 -s -r -p "Press any key to close"; exit 1
fi
# 0.9.153: .venv/bin/python is a link to the Python that .venv was made with. If that Python was uninstalled
# or replaced, the link is broken. Check it first and say how to fix it.
if ! .venv/bin/python -c "1" >/dev/null 2>&1; then
  echo "The Python that .venv was made with cannot be found (it was probably uninstalled or replaced)."
  echo "Delete the .venv folder in the tool folder (one level above this Mac folder), run setup.command, then run this file again."
  echo "(.venv を作ったときの Python が見つかりません。Python を消したか入れ替えた可能性があります。ツールのフォルダ(この Mac フォルダの 1 つ上)の .venv を削除して setup.command を実行してから、もう一度このファイルを開いてください)"
  read -n 1 -s -r -p "Press any key to close"; exit 1
fi
# 0.9.224: open the page of the port given with --port (it always opened 8765 before)
PORT=8765; PREV=""
for a in "$@"; do
  if [ "$PREV" = "--port" ]; then PORT="$a"; fi
  case "$a" in --port=*) PORT="${a#--port=}";; esac
  PREV="$a"
done
(sleep 5; open "http://127.0.0.1:$PORT") &
while true; do
  .venv/bin/python app.py "$@"
  [ $? -eq 3 ] || break
  echo; echo "===== Restarting ====="
done
