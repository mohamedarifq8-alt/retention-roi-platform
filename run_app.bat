@echo off
cd /d "%~dp0"
echo Starting Retention ROI & Churn Intelligence Platform at http://127.0.0.1:8000
"%~dp0.venv\Scripts\python.exe" -m uvicorn app:app --host 127.0.0.1 --port 8000
pause
