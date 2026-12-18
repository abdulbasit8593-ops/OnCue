@echo off
rem OnCue setup: finds SceneScope (OnCue uses its Python and speech models), installs the one small extra package,
rem downloads the voice model for songs, installs the Claude Code skill and checks everything.
setlocal EnableDelayedExpansion
set "HERE=%~dp0"
cd /d "%HERE%"
echo.
echo === OnCue setup ===
set "SS="
if not "%~1"=="" if exist "%~1\.venv\Scripts\python.exe" for %%I in ("%~1") do set "SS=%%~fI"
if not defined SS if exist "%HERE%scenescope_path.txt" set /p SS=<"%HERE%scenescope_path.txt"
if defined SS if not exist "!SS!\.venv\Scripts\python.exe" set "SS="
if not defined SS if exist "%HERE%..\SceneScope\.venv\Scripts\python.exe" for %%I in ("%HERE%..\SceneScope") do set "SS=%%~fI"
if not defined SS (
  echo SceneScope was not found next to OnCue.
  set /p SS=Paste the SceneScope folder path ^(the folder with scenescope.bat^) and press Enter: 
  set "SS=!SS:"=!"
)
if not exist "!SS!\.venv\Scripts\python.exe" (
  echo.
  echo SceneScope's Python was not found in "!SS!". Install SceneScope first ^(run its setup.bat^), then run this again.
  exit /b 1
)
> "%HERE%scenescope_path.txt" echo !SS!
set "PY=!SS!\.venv\Scripts\python.exe"
set "PYTHONPATH=%HERE%;!SS!"
echo Using SceneScope at !SS!
echo.
echo Installing uharfbuzz (exact letter spacing)...
"!PY!" -m pip install --disable-pip-version-check -q uharfbuzz
if errorlevel 1 echo   (could not install it: captions still work, letter spacing comes from Pillow)
echo Downloading the voice separation model for songs (67 MB, once)...
"!PY!" -X utf8 -c "from oncue import vocals; vocals.ensure_model(); print('  ok')"
echo Installing the Claude Code skill...
"!PY!" -X utf8 -m oncue skill
echo.
"!PY!" -X utf8 -m oncue doctor
echo.
echo Done. Open the app with start.bat, or let Claude Code run oncue.bat.
exit /b 0
