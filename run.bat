@echo off
setlocal
title face newTraker
cd /d "%~dp0"
set "PYTHON=.venv\Scripts\python.exe"
set "STAMP=.venv\requirements-installed.txt"
set "LOG=run.log"

if not exist "%PYTHON%" (
    echo Creating Python environment...
    py -3.13 -m venv .venv >"%LOG%" 2>&1
    if errorlevel 1 python -m venv .venv >>"%LOG%" 2>&1
    if errorlevel 1 goto failed
)

if /i "%~1"=="--repair" goto install
fc /b requirements.txt "%STAMP%" >nul 2>&1
if not errorlevel 1 goto launch

:install
echo Installing project dependencies...
"%PYTHON%" -m pip --disable-pip-version-check install -r requirements.txt >"%LOG%" 2>&1
if errorlevel 1 goto failed
copy /y requirements.txt "%STAMP%" >nul
if errorlevel 1 goto failed

:launch
"%PYTHON%" main.py >"%LOG%" 2>&1
if errorlevel 1 goto failed
exit /b 0

:failed
echo face newTraker could not start. See "%CD%\%LOG%".
pause
exit /b 1
