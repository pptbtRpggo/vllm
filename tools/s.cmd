@echo off
rem SPDX-License-Identifier: Apache-2.0
rem SPDX-FileCopyrightText: Copyright contributors to the vLLM project
setlocal
call "%~dp0worker_results.cmd"
if errorlevel 1 exit /b 1
if not "%~1"=="" set "WORKER_REPORT_REPO=%~f1"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0install_experiment_worker.ps1" -ReportGitRepo "%WORKER_REPORT_REPO%"
exit /b %ERRORLEVEL%
