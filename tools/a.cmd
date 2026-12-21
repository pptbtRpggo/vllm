@echo off
rem SPDX-License-Identifier: Apache-2.0
rem SPDX-FileCopyrightText: Copyright contributors to the vLLM project
setlocal
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File "%~dp0install_experiment_worker.ps1" -Api %*
exit /b %ERRORLEVEL%
