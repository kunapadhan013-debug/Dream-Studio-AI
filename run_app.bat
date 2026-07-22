@echo off
title Dream Studio AI V2.2.1
cd /d "%~dp0"

if not exist face_detection_yunet_2023mar.onnx (
  echo YuNet model missing. Run setup_engine.bat first.
  pause
  exit /b 1
)

py -3.11 app.py
pause
