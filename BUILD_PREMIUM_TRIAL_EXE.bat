@echo off
setlocal
title Dream Studio AI Premium Trial EXE Builder
cd /d "%~dp0"

echo ============================================================
echo   DREAM STUDIO AI V3.0.3 Professional Polish - PORTRAIT DETECT HOTFIX
echo ============================================================
echo.

echo [1/4] Installing build requirements...
py -3.11 -m pip install --upgrade pyinstaller Pillow numpy opencv-python==4.10.0.84
if errorlevel 1 goto :error

if not exist face_detection_yunet_2023mar.onnx (
    echo.
    echo [2/4] Downloading YuNet face model...
    py -3.11 download_yunet.py
    if errorlevel 1 goto :error
) else (
    echo.
    echo [2/4] YuNet model already available.
)

echo.
echo [3/4] Building branded Windows EXE...
py -3.11 -m PyInstaller --noconfirm --clean --onefile --windowed ^
 --icon "dream_studio.ico" ^
 --add-data "face_detection_yunet_2023mar.onnx;." ^
 --add-data "dream_studio_logo.png;." ^
 --add-data "engine;engine" ^
 --name "Dream Studio AI V3.0.3 Professional Polish Hotfix" app.py
if errorlevel 1 goto :error

echo.
echo [4/4] Preparing friend-ready folder...
if exist "V231_EXE_READY" rmdir /s /q "V231_EXE_READY"
mkdir "V231_EXE_READY"
copy /Y "dist\Dream Studio AI V3.0.3 Professional Polish Hotfix.exe" "V231_EXE_READY\" >nul

(
echo DREAM STUDIO AI FACE RETOUCH TRIAL
echo.
echo Double-click:
echo Dream Studio AI V3.0.3 Professional Polish Hotfix.exe
echo.
echo Features:
echo - Multi-face detection
echo - Selected face correction
echo - Dark Face Fix
echo - Skin Smooth
echo - Face Glow
echo - Detail Enhance
echo - Auto Dark Faces
echo - Full-resolution maximum-quality export
echo.
echo Dream Studio
echo Contact: 8249142660
echo WhatsApp: 7609888825
) > "V231_EXE_READY\README.txt"

echo.
echo ============================================================
echo SUCCESS!
echo Friend-ready EXE:
echo %CD%\V231_EXE_READY\Dream Studio AI V3.0.3 Professional Polish Hotfix.exe
echo ============================================================
explorer "%CD%\V231_EXE_READY"
pause
exit /b 0

:error
echo.
echo BUILD FAILED.
echo Error ka screenshot bhejiye.
pause
exit /b 1
