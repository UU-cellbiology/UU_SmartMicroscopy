@echo off
rem Start the launcher with the virtual environment inside the repository (.venv) or next to it.
rem Without one, the python on PATH is used.
if exist "%~dp0..\.venv\Scripts\activate.bat" (
    call "%~dp0..\.venv\Scripts\activate.bat"
) else if exist "%~dp0..\..\.venv\Scripts\activate.bat" (
    call "%~dp0..\..\.venv\Scripts\activate.bat"
)
cd /d "%~dp0.."
python "%~dp0launcher_gui.py"
pause
