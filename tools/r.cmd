@echo off
rem SPDX-License-Identifier: Apache-2.0
rem SPDX-FileCopyrightText: Copyright contributors to the vLLM project
setlocal
py -3 -u "%~dp0repair_experiment_upload.py" --receipts
if errorlevel 1 exit /b 1
call "%~dp0s.cmd" "%LOCALAPPDATA%\vllm-experiment-worker\worker-receipts"
exit /b %ERRORLEVEL%
