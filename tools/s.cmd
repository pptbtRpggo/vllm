@echo off
rem SPDX-License-Identifier: Apache-2.0
rem SPDX-FileCopyrightText: Copyright contributors to the vLLM project
setlocal
set "WORKER_REPORT_REPO=%~dp0..\..\vllm-experiment-results"
if not exist "%WORKER_REPORT_REPO%\.git" set "WORKER_REPORT_REPO=%~dp0..\..\r"
if not "%~1"=="" set "WORKER_REPORT_REPO=%~f1"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0install_experiment_worker.ps1" -ReportGitRepo "%WORKER_REPORT_REPO%"
exit /b %ERRORLEVEL%
