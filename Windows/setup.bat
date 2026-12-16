@echo off
rem ===== Surveillance video reducer: first-time setup (Windows) =====
rem 0.9.175: this file is in the Windows folder; work in the tool folder one level up
cd /d "%~dp0.."
rem Python 3.12, 3.13 or 3.14 (0.9.144). If several versions are installed, prefer 3.14, then 3.13, then 3.12
rem (0.9.150: 3.14 is recommended; it gave the same results as 3.12 on all test PCs).
set "PY="
set "HASPY="
where py >nul 2>nul && set "HASPY=1"
if defined HASPY for %%v in (3.14 3.13 3.12) do if not defined PY py -%%v -c "1" >nul 2>nul && set "PY=py -%%v"
if not defined PY set "PY=python"
%PY% -c "import sys; sys.exit(0 if (3, 12) <= sys.version_info[:2] <= (3, 14) else 1)" >nul 2>nul || goto :badver
echo Using: %PY%
%PY% --version
rem 0.9.151: say so when the recommended Python 3.14 is not the one used (shown again at the end)
set "PYMINOR="
for /f %%m in ('%PY% -c "import sys; print(sys.version_info[1])"') do set "PYMINOR=%%m"
set "OLDPY="
if defined PYMINOR if %PYMINOR% LSS 14 set "OLDPY=1"
if defined OLDPY call :pynote
rem 0.9.145: stop here if this folder's server is running. Its .venv\Scripts\python.exe is in use and cannot be
rem replaced ("Permission denied"), and pip cannot update packages that are in use.
rem Looks for python.exe processes started from this folder's .venv (PowerShell is always on Windows).
set "RUNNING="
if exist .venv\Scripts\python.exe (
  powershell -NoProfile -Command "$d = Join-Path (Get-Location) '.venv\'; $p = Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.ExecutablePath -and $_.ExecutablePath.StartsWith($d, [StringComparison]::OrdinalIgnoreCase) }; if ($p) { exit 3 } else { exit 0 }" >nul 2>nul
  if errorlevel 3 if not errorlevel 4 set "RUNNING=1"
)
if defined RUNNING goto :running
rem 0.9.145: keep an existing .venv of a supported version (only the packages are updated below)
if exist .venv\Scripts\python.exe goto :havevenv
echo [1/4] Creating virtual environment (.venv) ...
%PY% -m venv .venv || goto :err
goto :pip
:havevenv
.venv\Scripts\python -c "import sys; sys.exit(0 if (3, 12) <= sys.version_info[:2] <= (3, 14) else 1)" >nul 2>nul || goto :badvenv
echo [1/4] Using the existing virtual environment (.venv) ...
rem 0.9.150: an existing .venv is kept. If a newer Python is installed, say how to switch to it.
set "VENVMINOR="
for /f %%m in ('.venv\Scripts\python -c "import sys; print(sys.version_info[1])"') do set "VENVMINOR=%%m"
set "OLDVENV="
if defined PYMINOR if defined VENVMINOR if %VENVMINOR% LSS %PYMINOR% set "OLDVENV=1"
if defined OLDVENV call :venvnote
:pip
echo [2/4] Installing packages (this can take several minutes) ...
.venv\Scripts\python -m pip install --upgrade pip || goto :err
.venv\Scripts\python -m pip install -r requirements.txt --timeout 60 --retries 10 || goto :err
echo [3/4] Creating config.json ...
if not exist config.json copy config.example.json config.json >nul
echo [4/4] Checking that the packages can be loaded ...
set "LOADFAIL="
.venv\Scripts\python -c "import torch" || set "LOADFAIL=1"
.venv\Scripts\python -c "import onnxruntime" || set "LOADFAIL=1"
.venv\Scripts\python -c "import cv2" || set "LOADFAIL=1"
if defined LOADFAIL goto :loadfail
echo.
if defined OLDPY call :pynote
if defined OLDVENV call :venvnote
echo Setup finished. Double-click start.bat to launch.
echo (NVIDIA GPU only: install the CUDA build of PyTorch - see SPEC.md 9.2)
pause
exit /b 0
:loadfail
echo.
echo Some packages were installed but could NOT be loaded (see the errors above).
echo Usually this means "Microsoft Visual C++ Redistributable" is missing.
echo Install it from: https://aka.ms/vs/17/release/vc_redist.x64.exe
echo then run start.bat (no need to run setup.bat again).
pause
exit /b 1
:err
echo.
echo Setup FAILED. Check that Python 3.12, 3.13 or 3.14 is installed and on PATH.
pause
exit /b 1
:badver
echo.
echo Python 3.12, 3.13 or 3.14 was not found. The Python found here is:
%PY% --version
echo Install Python 3.12 - 3.14 from https://www.python.org/downloads/ ("Add python.exe to PATH") and run this file again.
pause
exit /b 1
:badvenv
echo.
echo The existing .venv cannot be used: it was made with a Python version that is not supported (3.12 - 3.14 only),
echo or the Python it was made with has been removed.
echo Delete the .venv folder in the tool folder (one level above this Windows folder) and run this file again.
pause
exit /b 1
:running
echo.
echo The tool is running, so setup cannot update it (its files in .venv are in use).
echo Stop it first: double-click stop.bat (or close the black window of start.bat), then run this file again.
pause
exit /b 1
:pynote
echo     Note: Python 3.14 [recommended] was not found, so Python 3.%PYMINOR% is used. It works as it is.
echo     To use 3.14: install Python 3.14 from https://www.python.org/downloads/ [check "Add python.exe to PATH"],
echo     check that "py -0p" lists 3.14, delete the .venv folder in the tool folder (one level above this Windows folder), then run setup.bat again.
exit /b 0
:venvnote
echo     Note: .venv uses Python 3.%VENVMINOR%, but Python 3.%PYMINOR% is installed.
echo     To use 3.%PYMINOR%: delete the .venv folder in the tool folder (one level above this Windows folder), then run setup.bat again.
exit /b 0
