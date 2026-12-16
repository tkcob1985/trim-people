@echo off
rem ===== Person scene extractor: stop (Windows) =====
rem 0.9.175: this file is in the Windows folder; work in the tool folder one level up
cd /d "%~dp0.."
set PYTHONUTF8=1
if not exist .venv\Scripts\python.exe (
  echo Run setup.bat first.
  pause
  exit /b 1
)
rem 0.9.153: .venv\Scripts\python.exe only calls the Python that .venv was made with. If that Python was
rem uninstalled or replaced, it fails with "did not find executable at ..." (older: "No Python at ..."). Check it first.
.venv\Scripts\python -c "1" >nul 2>nul || goto :nopython
.venv\Scripts\python stop.py %*
pause
exit /b 0
:nopython
echo.
echo The Python that .venv was made with cannot be found (it was probably uninstalled or replaced).
echo Delete the .venv folder in the tool folder (one level above this Windows folder), run setup.bat, then run this file again.
echo Python versions on this PC (py -0p):
py -0p 2>nul || echo   (none found - install Python 3.14 from https://www.python.org/downloads/)
pause
exit /b 1
