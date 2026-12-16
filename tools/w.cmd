@echo off
rem SPDX-License-Identifier: Apache-2.0
rem SPDX-FileCopyrightText: Copyright contributors to the vLLM project
setlocal
call "%~dp0worker_results.cmd"
if errorlevel 1 exit /b 1
if not "%~1"=="" set "WORKER_REPORT_REPO=%~f1"
title vLLM Experiment Worker
py -3 -u "%~dp0run_experiment_queue.py" --watch --repo "%~dp0.." --state-dir "%WORKER_STATE%" --handler "%~dp0experiment_worker_handler.ps1" --report-git-repo "%WORKER_REPORT_REPO%"
exit /b %ERRORLEVEL%
