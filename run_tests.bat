@echo off
set PYTHONPATH=%~dp0
pytest tests -v --disable-warnings
