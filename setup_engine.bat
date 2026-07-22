@echo off
title Dream Studio AI V2.2.1 Setup
cd /d "%~dp0"

py -3.11 -m pip install Pillow numpy opencv-python==4.10.0.84

if not exist face_detection_yunet_2023mar.onnx (
  py -3.11 download_yunet.py
)

echo Setup complete.
pause
