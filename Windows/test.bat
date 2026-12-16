@echo off
rem ===== Automated tests (Windows) =====
rem 0.9.175: this file is in the Windows folder; work in the tool folder one level up
cd /d "%~dp0.."
.venv\Scripts\python.exe -W ignore -m unittest discover -s tests -t . -v
pause
