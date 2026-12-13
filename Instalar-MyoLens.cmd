@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONPATH="
set "PYTHONHOME="
if exist "third_party\myolens-env\Scripts\python.exe" (
    "third_party\myolens-env\Scripts\python.exe" -B tools\install_local.py %*
    goto done
)
py -3.11 -c "import sys" >nul 2>nul
if not errorlevel 1 (
    py -3.11 -B tools\install_local.py %*
    goto done
)
python -c "import sys; sys.exit(sys.version_info[:2] != (3,11))" >nul 2>nul
if not errorlevel 1 (
    python -B tools\install_local.py %*
    goto done
)
echo Necesitas Python 3.11 de 64 bits. Consulta el README y vuelve a ejecutar este archivo.
pause
exit /b 1
:done
if errorlevel 1 (
    echo Instalacion incompleta. Revisa el error anterior y vuelve a intentarlo.
    pause
    exit /b 1
)
echo Listo. Abre Iniciar-MyoLens.cmd para analizar las series en local.
exit /b 0
