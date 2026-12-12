@echo off
cd /d "%~dp0"
setlocal
set "MD_CASES=%CD%\Muscle_Decode\casos"
set "MD_HOST=127.0.0.1"
set "MD_PORT=7865"
set "TOTALSEG_HOME_DIR=%CD%\models\totalseg"
set "TOTALSEG_WEIGHTS_PATH=%TOTALSEG_HOME_DIR%\nnunet\results"
set "GRADIO_ANALYTICS_ENABLED=False"
set "GRADIO_SHARE=False"
set "HF_HUB_OFFLINE=1"
set "HF_HUB_DISABLE_TELEMETRY=1"
set "NO_PROXY=127.0.0.1,localhost"
set "PYTHONPATH=%CD%\third_party\offline"
if not exist "%PYTHONPATH%\sitecustomize.py" (
    echo Falta la configuracion local sin conexion. No se ha iniciado el visor.
    pause
    exit /b 1
)
set "PYTHONUTF8=1"
set "MD_BATCH=1"
third_party\joel\Scripts\python.exe -B -u app.py
if errorlevel 1 pause
