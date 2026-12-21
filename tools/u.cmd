@echo off
rem SPDX-License-Identifier: Apache-2.0
rem SPDX-FileCopyrightText: Copyright contributors to the vLLM project
setlocal
set "PYTHONIOENCODING=utf-8"
py -3 -u "%~dp0experiment_api.py" --state-dir "%LOCALAPPDATA%\vllm-experiment-worker" --upload-only
exit /b %ERRORLEVEL%
