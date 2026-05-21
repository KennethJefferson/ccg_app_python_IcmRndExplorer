@echo off
REM run_all.bat — Train all three variants (vanilla / ICM / RND) and compare
cd /d "%~dp0"
python -m src.explorer.cli --mode all --episodes 500 --output output
pause
