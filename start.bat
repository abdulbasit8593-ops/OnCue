@echo off
rem Opens the OnCue app in your browser (http://127.0.0.1:8003). It quits by itself a few minutes after you close the tab.
setlocal
set "HERE=%~dp0"
if not exist "%HERE%scenescope_path.txt" call "%HERE%setup.bat"
set /p SS=<"%HERE%scenescope_path.txt"
set "PYTHONPATH=%HERE%;%SS%"
start "" "%SS%\.venv\Scripts\pythonw.exe" -X utf8 -m oncue serve --auto-exit
