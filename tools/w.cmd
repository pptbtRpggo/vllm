@echo off
rem SPDX-License-Identifier: Apache-2.0
rem SPDX-FileCopyrightText: Copyright contributors to the vLLM project
setlocal
set "WORKER_STATE=%LOCALAPPDATA%\vllm-experiment-worker"
set "WORKER_REPORT_REPO=%~dp0..\..\vllm-experiment-results"
if not exist "%WORKER_REPORT_REPO%\.git" set "WORKER_REPORT_REPO=%~dp0..\..\r"
if not "%~1"=="" set "WORKER_REPORT_REPO=%~f1"
if not exist "%WORKER_STATE%\" mkdir "%WORKER_STATE%"
(
    if exist "%WORKER_STATE%\.worker-running\" echo Found worker lock at "%WORKER_STATE%\.worker-running".
    py -3 "%WORKER_STATE%\run_experiment_queue.py" --repo "%~dp0.." --state-dir "%WORKER_STATE%" --handler "%~dp0experiment_worker_handler.ps1" --report-git-repo "%WORKER_REPORT_REPO%"
) > "%WORKER_STATE%\worker.log" 2>&1
set "WORKER_EXIT=%ERRORLEVEL%"
type "%WORKER_STATE%\worker.log"
echo Worker exit: %WORKER_EXIT%
echo Log: %WORKER_STATE%\worker.log
exit /b %WORKER_EXIT%
