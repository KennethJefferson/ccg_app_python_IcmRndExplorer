@echo off
REM run_rnd.bat — Train DQN + RND exploration bonus
cd /d "%~dp0"
python -m src.explorer.cli --mode rnd --episodes 500 --output output
pause
