@echo off
rem SPDX-License-Identifier: Apache-2.0
rem SPDX-FileCopyrightText: Copyright contributors to the vLLM project
setlocal
py -3 -u "%~dp0experiment_api.py" --state-dir "%LOCALAPPDATA%\vllm-experiment-worker" --models-once
exit /b %ERRORLEVEL%
