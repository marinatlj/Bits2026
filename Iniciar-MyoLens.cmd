@echo off
cd /d "%~dp0"
setlocal
if not defined MD_CASES if exist "%CD%\Muscle Decode\casos" set "MD_CASES=%CD%\Muscle Decode\casos"
if not defined MD_CASES set "MD_CASES=%CD%\Muscle_Decode\casos"
set "MD_HOST=127.0.0.1"
set "MD_PORT=7870"
set "TOTALSEG_HOME_DIR=%CD%\models\totalseg"
set "TOTALSEG_WEIGHTS_PATH=%TOTALSEG_HOME_DIR%\nnunet\results"
set "GRADIO_ANALYTICS_ENABLED=False"
set "GRADIO_SHARE=False"
set "HF_HUB_OFFLINE=1"
set "HF_HUB_DISABLE_TELEMETRY=1"
set "NO_PROXY=127.0.0.1,localhost"
set "PYTHONPATH=%CD%\tools\offline"
if not exist "%PYTHONPATH%\sitecustomize.py" (
    echo Falta la configuracion local sin conexion. No se ha iniciado el visor.
    pause
    exit /b 1
)
set "PYTHONUTF8=1"
set "MD_BATCH=1"
set "MD_PYTHON=third_party\myolens-env\Scripts\python.exe"
if not exist "%MD_PYTHON%" set "MD_PYTHON=.venv\Scripts\python.exe"
if not exist "%MD_PYTHON%" (
    echo Crea el entorno con Python 3.11 siguiendo el README antes de abrir el visor.
    pause
    exit /b 1
)
"%MD_PYTHON%" -B -u app.py
if errorlevel 1 pause
