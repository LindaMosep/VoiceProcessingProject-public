@echo off
setlocal

rem Run API (FastAPI/uvicorn) + Website (static http.server)
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"

set "WEB=%ROOT%\web"
set "VENV_PY=%ROOT%\.venv\Scripts\python.exe"

if not exist "%VENV_PY%" (
  echo [ERROR] Virtualenv not found: "%VENV_PY%"
  echo Create it and install deps first:
  echo   python -m venv .venv
  echo   .\.venv\Scripts\activate
  echo   pip install -r requirements.txt
  exit /b 1
)

echo Starting API: http://127.0.0.1:4004
start "myAPI - API" /D "%ROOT%" "%ComSpec%" /k "%VENV_PY% -m uvicorn app.main:app --host 127.0.0.1 --port 4004"

echo Starting Website: http://127.0.0.1:5500
start "myAPI - Web" /D "%WEB%" "%ComSpec%" /k "%VENV_PY% -m http.server 5500 --bind 127.0.0.1"

echo.
echo Open:
echo   Website: http://127.0.0.1:5500
echo   API:     http://127.0.0.1:4004/docs
echo.

start "" "http://127.0.0.1:5500"
endlocal
