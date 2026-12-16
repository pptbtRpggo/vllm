@echo off
rem SPDX-License-Identifier: Apache-2.0
rem SPDX-FileCopyrightText: Copyright contributors to the vLLM project
setlocal
py -3 -u "%~dp0repair_experiment_upload.py"
exit /b %ERRORLEVEL%
