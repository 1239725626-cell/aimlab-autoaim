@echo off
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
echo ============================================
echo   Aim Lab Auto-Aim - starting...
echo --------------------------------------------
echo   F2     = toggle auto-aim
echo   F5     = show/hide debug window
echo   Ctrl+C = exit
echo ============================================
"C:\Users\16411\cat-health-ai\venv\Scripts\python.exe" "C:\Users\16411\ball_aim\autoaim_ball.py"
echo.
echo Program exited. Press any key to close...
pause >nul
