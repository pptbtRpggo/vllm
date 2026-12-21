# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
param(
    [string]$Repo = (Split-Path -Parent $PSScriptRoot),
    [string]$StateDir = (Join-Path $env:LOCALAPPDATA "vllm-experiment-worker"),
    [string]$Handler,
    [string]$ReportDir,
    [string]$ReportGitRepo,
    [switch]$Api,
    [switch]$AutoUpdate,
    [string]$ApiProxy,
    [switch]$Renew,
    [switch]$SavePat,
    [string]$CodeRef = "refs/heads/ysy/hetero-pp-v023",
    [string]$QueueBranch = "ysy/experiment-queue",
    [string]$TaskName = "vLLM Experiment Worker"
)

$ErrorActionPreference = "Stop"
if ($AutoUpdate -and !$Api) { throw "AutoUpdate requires the API worker." }
if ($ReportDir -and $ReportGitRepo) { throw "Choose ReportDir or ReportGitRepo." }
if ($SavePat -and !$ReportGitRepo) { throw "SavePat requires ReportGitRepo." }
$Existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
# Allow the old one-minute task to finish a poll. Never interrupt a running job.
for ($Wait = 0; $Wait -lt 10 -and $Existing.State -eq "Running"; $Wait++) {
    Start-Sleep -Seconds 1
    $Existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction Stop
}
if ($Existing -and $Existing.State -eq "Running") {
    throw "Worker still running. Stop its window with Ctrl+C when idle, then retry."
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
if ($Api) {
    if ($SavePat -or $ReportDir -or $ReportGitRepo) { throw "Use API or legacy options only." }
    $Setup = @("-3", "-u", (Join-Path $PSScriptRoot "experiment_api.py"), "--setup", "--state-dir", $StateDir)
    if ($ApiProxy) { $Setup += @("--proxy", $ApiProxy) }
    if ($Renew) { $Setup += "--renew" }
    & $Python @Setup
    if ($LASTEXITCODE -ne 0) { throw "API check failed. Existing task was not replaced." }
} else {
    Get-Command git.exe -ErrorAction Stop | Out-Null
}
if ($SavePat) {
    $ReportGitRepo = (Resolve-Path -LiteralPath $ReportGitRepo).Path
    $Origin = & git -C $ReportGitRepo remote get-url origin
    if ($LASTEXITCODE -ne 0) { throw "Could not read the results repository origin." }
    $Url = [uri]$Origin
    if ($Url.Scheme -ne "https" -or $Url.Host -ne "github.com" -or $Url.UserInfo.Contains(":")) {
        throw "Use a GitHub HTTPS origin with no token in the URL."
    }
    $Account = $Url.UserInfo
    if (!$Account) { $Account = $Url.AbsolutePath.TrimStart("/").Split("/")[0] }
    & git credential-manager --version
    if ($LASTEXITCODE -ne 0) { throw "Git Credential Manager is required to save a PAT." }
    $CredentialSettings = @{
        "credential.helper" = "manager"
        "credential.provider" = "generic"
        "credential.useHttpPath" = "true"
        "credential.credentialStore" = "wincredman"
        "credential.interactive" = "false"
        "credential.allowWindowsAuth" = "false"
    }
    foreach ($Pair in $CredentialSettings.GetEnumerator()) {
        & git -C $ReportGitRepo config --local --replace-all $Pair.Key $Pair.Value
        if ($LASTEXITCODE -ne 0) { throw "Could not set $($Pair.Key)." }
    }
    $Secret = Read-Host "GitHub PAT for $Account" -AsSecureString
    if ($Secret.Length -eq 0) { throw "A PAT is required." }
    $Path = $Url.AbsolutePath.TrimStart("/")
    try {
        $Password = [pscredential]::new($Account, $Secret).GetNetworkCredential().Password
        @("protocol=https", "host=github.com", "path=$Path", "username=$Account",
            "password=$Password", "") -join [char]10 |
            & git -C $ReportGitRepo -c credential.helper= -c credential.helper=manager credential approve
        if ($LASTEXITCODE -ne 0) { throw "Could not save the PAT." }
    }
    finally {
        Remove-Variable Password -ErrorAction SilentlyContinue
        $Secret.Dispose()
    }
    $PreviousPrompt = $env:GIT_TERMINAL_PROMPT
    try {
        $env:GIT_TERMINAL_PROMPT = "0"
        & git -C $ReportGitRepo push --dry-run
        if ($LASTEXITCODE -ne 0) { throw "Could not verify push access with the saved PAT." }
    }
    finally {
        $env:GIT_TERMINAL_PROMPT = $PreviousPrompt
    }
    $null = & git -C $ReportGitRepo config --get user.name
    if ($LASTEXITCODE -ne 0) {
        & git -C $ReportGitRepo config --local user.name "vLLM Experiment Worker"
        if ($LASTEXITCODE -ne 0) { throw "Could not set the report author name." }
    }
    $null = & git -C $ReportGitRepo config --get user.email
    if ($LASTEXITCODE -ne 0) {
        & git -C $ReportGitRepo config --local user.email "experiment-worker@localhost"
        if ($LASTEXITCODE -ne 0) { throw "Could not set the report author email." }
    }
}
New-Item -ItemType Directory -Path $StateDir -Force | Out-Null

$WorkerDir = $StateDir
if ($AutoUpdate) {
    # Prepare a new installation first. The local supervisor is not replaced
    # by a release, and the scheduled task keeps its existing login identity.
    $Folder = & $Python -3 -u (Join-Path $PSScriptRoot "experiment_release.py") --install --state-dir $StateDir
    if ($LASTEXITCODE -ne 0 -or $Folder -cnotmatch '^api-managed-[a-z0-9_-]+$') {
        throw "Auto-update setup failed. Existing task was not replaced."
    }
    $WorkerDir = Join-Path $StateDir $Folder
} elseif ($Api) {
    $WorkerDir = Join-Path $StateDir "api-worker"
    New-Item -ItemType Directory -Path $WorkerDir -Force | Out-Null
    foreach ($File in @("experiment_api.py", "experiment_github.py", "vlm_edgeshard.py", "vlm_edge_node.sh", "experiment_worker_handler.ps1", "recent_experiments.sh", "experiment_status.sh")) {
        Copy-Item -LiteralPath (Join-Path $PSScriptRoot $File) -Destination $WorkerDir
    }
}
$Worker = Join-Path $WorkerDir "run_experiment_queue.py"
if (!$AutoUpdate) {
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot "run_experiment_queue.py") -Destination $Worker
}
$TaskLauncher = Join-Path $StateDir "run_experiment_task.ps1"
Copy-Item -LiteralPath (Join-Path $PSScriptRoot "run_experiment_task.ps1") -Destination $TaskLauncher
$Arguments = @("-3", "-u", $Worker, "--watch", "--repo", $Repo, "--state-dir", $StateDir,
    "--handler", $Handler, "--queue-branch", $QueueBranch, "--code-ref", $CodeRef)
if ($Api) {
    $Entry = if ($AutoUpdate) { "experiment_release.py" } else { "experiment_api.py" }
    $Arguments = @("-3", "-u", (Join-Path $WorkerDir $Entry), "--state-dir", $StateDir)
    $Repo = $WorkerDir
}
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
$LaunchConfig = @{ python = $Python; arguments = $Arguments; repo = $Repo }
$LaunchConfig | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $StateDir "task-launch.json") -Encoding UTF8
$ArgumentLine = '-NoProfile -NonInteractive -ExecutionPolicy RemoteSigned -File "' + $TaskLauncher + '"'
$WindowsPowerShell = Join-Path $env:SystemRoot "System32\WindowsPowerShell\v1.0\powershell.exe"
$Action = New-ScheduledTaskAction -Execute $WindowsPowerShell -Argument $ArgumentLine -WorkingDirectory $Repo
$Identity = [Security.Principal.WindowsIdentity]::GetCurrent().Name
$Trigger = New-ScheduledTaskTrigger -AtLogOn -User $Identity
$Settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -StartWhenAvailable `
    -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
$Principal = New-ScheduledTaskPrincipal -UserId $Identity -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger $Trigger -Settings $Settings -Principal $Principal -Force | Out-Null
Start-ScheduledTask -TaskName $TaskName
Write-Output "Started '$TaskName' as $Identity. One window per login. Local results: $StateDir"
