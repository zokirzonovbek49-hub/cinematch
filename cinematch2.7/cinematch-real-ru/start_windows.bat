@echo off
setlocal
cd /d %~dp0

set PY_CMD=
py -3.12 -c "import sys" >nul 2>nul
if %errorlevel%==0 set PY_CMD=py -3.12
if not defined PY_CMD (
    py -3.11 -c "import sys" >nul 2>nul
    if %errorlevel%==0 set PY_CMD=py -3.11
)
if not defined PY_CMD (
    py -3.13 -c "import sys" >nul 2>nul
    if %errorlevel%==0 set PY_CMD=py -3.13
)
if not defined PY_CMD set PY_CMD=py

if not exist .venv (
    echo [1/4] Создаю виртуальное окружение...
    %PY_CMD% -m venv .venv || goto :fail
)

call .venv\Scripts\activate.bat || goto :fail

python -c "import sys; ok=sys.version_info[:2] in [(3,11),(3,12),(3,13)]; raise SystemExit(0 if ok else 1)"
if errorlevel 1 (
    echo Для полной версии нужен Python 3.11, 3.12 или 3.13.
    echo Сейчас выбран несовместимый интерпретатор. Установите, например, Python 3.12 x64.
    pause
    exit /b 1
)

echo [2/4] Обновляю pip...
python -m pip install --upgrade pip || goto :fail

echo [3/4] Устанавливаю зависимости...
python -m pip install -r requirements.txt || goto :fail

echo [4/4] Запускаю приложение...
start http://127.0.0.1:8000
python run.py
exit /b 0

:fail
echo.
echo Что-то пошло не так. Сообщение об ошибке выше.
pause
exit /b 1
