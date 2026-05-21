@echo off
REM run_vanilla.bat — Train vanilla DQN only (extrinsic reward only)
cd /d "%~dp0"
python -m src.explorer.cli --mode vanilla --episodes 500 --output output
pause
