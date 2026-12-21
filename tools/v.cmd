@echo off
rem SPDX-License-Identifier: Apache-2.0
rem SPDX-FileCopyrightText: Copyright contributors to the vLLM project
setlocal
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File "%~dp0experiment_worker_handler.ps1" -EdgeShard
exit /b %ERRORLEVEL%
