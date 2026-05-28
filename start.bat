@echo off
cd /d "%~dp0"
pip install -r requirements.txt
python image_segmenter.py
pause
