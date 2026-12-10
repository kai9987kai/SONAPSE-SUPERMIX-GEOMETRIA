@echo off
rem Opens the GEOMETRIA GUI (offline dashboard) in your default browser.
cd /d "%~dp0"
python -m geometria.cli gui %*
