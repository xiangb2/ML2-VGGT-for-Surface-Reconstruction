@echo off
setlocal enabledelayedexpansion

set ADB="C:\Users\xiangb2\AppData\Local\Android\Sdk\platform-tools\adb.exe"
set DEVICE_PATH=/storage/emulated/0/Android/data/com.magicleap.unity.examples/files/MLScans
set LOCAL_PATH=C:\Users\xiangb2\MagicLeap\downloads\ColorPoints

echo ================================================
echo  Magic Leap Colored Point Cloud Puller
echo ================================================
echo.

:: Check device is connected
echo Checking device...
%ADB% shell echo ok >nul 2>&1
if errorlevel 1 (
    echo ERROR: No device found. Make sure ML2 is connected via USB and awake.
    echo.
    pause
    exit /b 1
)
echo Device connected OK.
echo.

:: List PLY files on device and pull only ones not already local
set NEW_COUNT=0
echo Scanning device for .ply files...
echo.

%ADB% shell ls "%DEVICE_PATH%" > "%TEMP%\ml_color_files.txt" 2>&1

for /f "usebackq delims=" %%f in ("%TEMP%\ml_color_files.txt") do (
    set LINE=%%f
    for /f "delims=" %%c in ("!LINE!") do set CLEAN=%%c
    :: Only process .ply files
    echo !CLEAN! | findstr /i ".ply .png .csv" >nul
    if not errorlevel 1 (
        if not exist "%LOCAL_PATH%\!CLEAN!" (
            echo Pulling: !CLEAN!
            %ADB% pull "%DEVICE_PATH%/!CLEAN!" "%LOCAL_PATH%\!CLEAN!"
            set /a NEW_COUNT+=1
        ) else (
            echo Skip ^(exists^): !CLEAN!
        )
    )
)

del "%TEMP%\ml_color_files.txt" >nul 2>&1

echo.
if !NEW_COUNT!==0 (
    echo No new files found.
    echo Make sure you have done at least one "Scan Color" on the device.
) else (
    echo Done! Pulled !NEW_COUNT! new file(s) to:
    echo %LOCAL_PATH%
)
echo.
pause
