@echo off
rem ===== Person scene extractor: start (Windows) =====
rem 0.9.175: this file is in the Windows folder; work in the tool folder one level up
cd /d "%~dp0.."
set PYTHONUTF8=1
rem tells app.py it can be restarted from the browser (exit code 3 = restart)
set TP_LAUNCHER=1
if not exist .venv\Scripts\python.exe (
  echo Run setup.bat first.
  pause
  exit /b 1
)
rem 0.9.153: .venv\Scripts\python.exe only calls the Python that .venv was made with. If that Python was
rem uninstalled or replaced, it fails with "did not find executable at ..." (older: "No Python at ..."). Check it first.
.venv\Scripts\python -c "1" >nul 2>nul || goto :nopython
rem open the browser 5 s later (first start only) ----------
call :port %*
start "" /b cmd /c "timeout /t 5 /nobreak >nul & start http://127.0.0.1:%PORT%"
:run
.venv\Scripts\python app.py %*
if errorlevel 3 if not errorlevel 4 (
  echo.
  echo ===== Restarting =====
  goto run
)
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
rem 0.9.224: PORT = the number given with --port (default 8765), used to open the right page in the browser.
rem This part is at the end, and the lines above keep their length, on purpose: cmd remembers its place in a running
rem .bat as a byte position. If the lines up to "app.py" got longer, the restart button would continue at a wrong place.
:port
set "PORT=8765"
:portnext
if "%~1"=="" exit /b 0
if /i "%~1"=="--port" if not "%~2"=="" set "PORT=%~2"
shift
goto portnext
