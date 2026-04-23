@echo off
REM Lanceur Windows pour le pipeline ASR medical
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1

set PYTHON=C:\Users\msi\.conda\envs\tf_env\python.exe
set SCRIPT_DIR=%~dp0

echo ============================================================
echo   Pipeline ASR Medical Tunisien
echo   Python : %PYTHON%
echo ============================================================

REM Lancer l'etape demandee (ou tout le pipeline)
if "%1"=="" (
    %PYTHON% "%SCRIPT_DIR%run_all.py"
) else (
    %PYTHON% "%SCRIPT_DIR%%1"
)

pause
