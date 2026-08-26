@echo off
echo ========================================================
echo   🩺 STARTING CARDIOGUARD AI WEB APPLICATION...
echo ========================================================
cd /d "%~dp0"
streamlit run app\streamlit_app.py
pause
