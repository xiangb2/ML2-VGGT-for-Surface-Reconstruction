@echo off
set PYTHON=C:\Users\xiangb2\.conda\envs\sam2_env\python.exe
set SCRIPT=%~dp0segment_object.py

echo Running SAM 2 segmentation...
echo.
"%PYTHON%" "%SCRIPT%" %*

echo.
pause
