@echo off
rem SPDX-License-Identifier: Apache-2.0
rem SPDX-FileCopyrightText: Copyright contributors to the vLLM project
rem Called inside s.cmd and w.cmd's setlocal. Keep the verified worktree on restart.
set "WORKER_STATE=%LOCALAPPDATA%\vllm-experiment-worker"
set "WORKER_REPORT_REPO=%~dp0..\..\vllm-experiment-results"
if not exist "%WORKER_REPORT_REPO%\.git" set "WORKER_REPORT_REPO=%~dp0..\..\r"
if not exist "%WORKER_STATE%\receipt-folder.txt" exit /b 0
findstr /r /x /c:"worker-receipts" /c:"worker-receipts-[0-9][0-9]*" "%WORKER_STATE%\receipt-folder.txt" >nul
if errorlevel 1 exit /b 1
set "WORKER_FOLDER="
set /p "WORKER_FOLDER=" < "%WORKER_STATE%\receipt-folder.txt"
set "WORKER_REPORT_REPO=%WORKER_STATE%\%WORKER_FOLDER%"
if not exist "%WORKER_REPORT_REPO%\.git" exit /b 1
exit /b 0
