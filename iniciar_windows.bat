@echo off
cd /d "%~dp0"
if not exist .venv (
    py -3 -m venv .venv || goto erro
)
.venv\Scripts\python -m pip install -q -r requirements.txt || goto erro
.venv\Scripts\python main.py || goto erro
exit /b 0
:erro
echo.
echo Algo deu errado. Confira se o Python esta instalado (python.org) e se ha internet na primeira vez.
pause
