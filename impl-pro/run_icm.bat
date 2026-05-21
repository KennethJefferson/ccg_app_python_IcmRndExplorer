@echo off
REM run_icm.bat — Train DQN + ICM intrinsic curiosity bonus
cd /d "%~dp0"
python -m src.explorer.cli --mode icm --episodes 500 --output output
pause
