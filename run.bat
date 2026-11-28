@echo off
cd /d "%~dp0"
echo Starting SignFlow AI (Streamlit)...
python -m streamlit run streamlit_app.py
pause
