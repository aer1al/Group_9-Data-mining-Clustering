@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%CD%"
if not exist ".venv\Scripts\python.exe" (
  echo Khong tim thay Python cua Group_9: .venv\Scripts\python.exe
  echo Mo Terminal tai Group_9, chay: py -3.13 -m venv .venv
  echo Sau do: .\.venv\Scripts\python.exe -m pip install -r requirements.txt
  pause
  exit /b 1
)
echo ==========================================================
echo GROUP_9 - MO CA 14 NOTEBOOK MARIMO - CHE DO TRINH BAY
echo ==========================================================
echo Truy cap http://127.0.0.1:2718 neu trinh duyet khong tu mo.
echo Khong dong cua so Terminal nay khi dang xem notebook.
echo Nhan Ctrl+C khi da xem xong.
echo.
".venv\Scripts\python.exe" -m marimo run notebooks --no-token --host 127.0.0.1 --port 2718
if errorlevel 1 (
  echo.
  echo Neu cong 2718 dang bi chiem, hay dung phien marimo cu.
  echo Hoac chay: .\.venv\Scripts\python.exe -m marimo run notebooks --no-token --host 127.0.0.1 --port 2720
  pause
)
endlocal
