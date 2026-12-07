@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [setup] Tworzenie srodowiska .venv...
    python -m venv .venv || (echo Nie znaleziono Pythona w PATH. & pause & exit /b 1)
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt || (pause & exit /b 1)
)

set "PY=.venv\Scripts\python.exe"

if not exist "all_models.joblib" (
    echo [setup] Brak modelu - uruchamiam train_model.py...
    "%PY%" train_model.py || (pause & exit /b 1)
)

start "" http://127.0.0.1:5000
"%PY%" app.py
pause
