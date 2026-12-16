# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
param(
    [string]$Repo = (Split-Path -Parent $PSScriptRoot),
    [string]$StateDir = (Join-Path $env:LOCALAPPDATA "vllm-experiment-worker"),
    [string]$Handler,
    [string]$ReportDir,
    [string]$ReportGitRepo,
    [string]$CodeRef = "refs/heads/ysy/hetero-pp-v023",
    [string]$QueueBranch = "ysy/experiment-queue",
    [string]$TaskName = "vLLM Experiment Worker"
)

$ErrorActionPreference = "Stop"
if ($ReportDir -and $ReportGitRepo) { throw "Choose ReportDir or ReportGitRepo." }
$Existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
if ($Existing -and $Existing.State -eq "Running") {
    throw "The existing worker is running. Update it after the current poll or job finishes."
}
$Repo = (Resolve-Path -LiteralPath $Repo).Path
$StateDir = [IO.Path]::GetFullPath($StateDir)
if (!$Handler) {
    $Handler = Join-Path $PSScriptRoot "experiment_worker_handler.ps1"
}
$Handler = (Resolve-Path -LiteralPath $Handler).Path
$Python = (Get-Command py.exe -ErrorAction Stop).Source
& $Python -3 -c "import sys; assert sys.version_info >= (3, 9)"
if ($LASTEXITCODE -ne 0) { throw "Python 3.9+ is required." }
Get-Command git.exe -ErrorAction Stop | Out-Null
New-Item -ItemType Directory -Path $StateDir -Force | Out-Null

$Worker = Join-Path $StateDir "run_experiment_queue.py"
Copy-Item -LiteralPath (Join-Path $PSScriptRoot "run_experiment_queue.py") -Destination $Worker
$Arguments = @("-3", $Worker, "--repo", $Repo, "--state-dir", $StateDir,
    "--handler", $Handler, "--queue-branch", $QueueBranch, "--code-ref", $CodeRef)
if ($ReportDir) {
    $ReportDir = (Resolve-Path -LiteralPath $ReportDir).Path
    if (!(Test-Path -LiteralPath $ReportDir -PathType Container)) {
        throw "ReportDir must be an existing shared directory."
    }
    $Arguments += @("--report-dir", $ReportDir)
}
if ($ReportGitRepo) {
    $Arguments += @("--report-git-repo", (Resolve-Path -LiteralPath $ReportGitRepo).Path)
}
$ArgumentLine = ($Arguments | ForEach-Object { '"' + $_ + '"' }) -join " "
$Action = New-ScheduledTaskAction -Execute $Python -Argument $ArgumentLine -WorkingDirectory $Repo
$Trigger = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes 1)
$Settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -StartWhenAvailable -ExecutionTimeLimit ([TimeSpan]::Zero)
$Identity = [Security.Principal.WindowsIdentity]::GetCurrent().Name
$Principal = New-ScheduledTaskPrincipal -UserId $Identity -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger $Trigger -Settings $Settings -Principal $Principal -Force | Out-Null
Start-ScheduledTask -TaskName $TaskName
Write-Output "Started '$TaskName' as $Identity. Local results: $StateDir"
