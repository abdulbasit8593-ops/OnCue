@echo off
rem OnCue command line (what Claude Code runs):  oncue.bat run "C:\videos\clip.mp4" --json
rem It runs inside SceneScope's Python, so it uses SceneScope's speech models. See README.md.
setlocal
set "HERE=%~dp0"
if not exist "%HERE%scenescope_path.txt" (
  echo OnCue is not set up yet: run setup.bat first. 1>&2
  exit /b 1
)
set /p SS=<"%HERE%scenescope_path.txt"
set "PYTHONPATH=%HERE%;%SS%"
"%SS%\.venv\Scripts\python.exe" -X utf8 -m oncue %*
exit /b %errorlevel%
