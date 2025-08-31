@echo off
cd /d "%~dp0"
set PYTHONPATH=%PYTHONPATH%;%~dp0
.venv\Scripts\streamlit run balarama_app\ui.py
