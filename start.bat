@echo off
setlocal
cd /d "%~dp0"
echo Starting Legion 5 Pro Qwen4-35B-A3B Inference Engine v0.1.0 (balanced profile)...
python qwen4_engine.py serve --profile balanced %*
pause
