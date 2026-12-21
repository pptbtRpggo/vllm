# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# One local api-7 repair. The worker opens a new handler for each query.
$ErrorActionPreference = "Stop"
$State = Join-Path $env:LOCALAPPDATA "vllm-experiment-worker"
$Launch = Join-Path $State "task-launch.json"
$Config = Get-Content -LiteralPath $Launch -Raw -Encoding UTF8 | ConvertFrom-Json
$Repo = [IO.Path]::GetFullPath($Config.repo)
$Worker = Join-Path $Repo "experiment_api.py"
if ((Split-Path $Repo -Parent) -ne $State -or
    (Split-Path $Repo -Leaf) -notmatch '^api-(worker|7-[a-z0-9_-]+)$' -or
    ((Get-Item -LiteralPath $Repo).Attributes -band [IO.FileAttributes]::ReparsePoint) -or
    $Config.arguments.Count -ne 5 -or $Config.arguments[2] -ne $Worker -or
    $Config.arguments[3] -ne "--state-dir" -or $Config.arguments[4] -ne $State -or
    !(Select-String -LiteralPath $Worker -Pattern '^VERSION = "api-7"$' -Quiet)) {
    throw "Unexpected installation. No changes made."
}

function Get-HandlerDigest([string]$Path) {
    # Accept both Git checkout line endings.
    $Text = [IO.File]::ReadAllText($Path).Replace("`r`n", "`n")
    $Sha = [Security.Cryptography.SHA256]::Create()
    try {
        $Hash = $Sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($Text))
        return [BitConverter]::ToString($Hash).Replace("-", "").ToLowerInvariant()
    } finally { $Sha.Dispose() }
}

$Old = "0673d779bc9eaa3bc33476a323dffee19c6b43f0873907061e83c96af493e309"
$New = "28e13e1cb65c7cd611d2a4ab0fb1504ba444dfa00be7953c2f39aa3437b7579b"
$Name = "experiment_worker_handler.ps1"
$Target = Join-Path $Repo $Name
$Current = Get-HandlerDigest $Target
if ($Current -notin @($Old, $New)) { throw "Unknown handler. No changes made." }
$Temp = Join-Path $Repo ([IO.Path]::GetRandomFileName())
$null = New-Item -ItemType Directory -Path $Temp
try {
    $Candidate = Join-Path $Temp $Name
    [IO.File]::Copy((Join-Path $PSScriptRoot $Name), $Candidate)
    if ((Get-HandlerDigest $Candidate) -ne $New) { throw "Wrong repair version." }
    # Check the exact three positional arguments. An invalid host stops before SSH.
    $Request = Join-Path $Temp "request.json"
    [IO.File]::WriteAllText($Request, '{"parameters":{"action":"live_status","host":"invalid"}}')
    [IO.File]::WriteAllText((Join-Path $Temp "live.json"), '{"run":"vlm-abcdef012345"}')
    try {
        & $Candidate $Temp $Request $Temp
        throw "Unexpected status probe success."
    } catch {
        if ($_.Exception.Message -ne "Unknown status host") { throw }
    }
    if ($Current -eq $Old) {
        if ((Get-HandlerDigest $Target) -ne $Old) { throw "Handler changed. Cancelled." }
        [IO.File]::Replace($Candidate, $Target, "$Target.before-query-fix")
    }
    if ((Get-HandlerDigest $Target) -ne $New) { throw "Handler verification failed." }
    Write-Output "QUERY FIX OK - the next query will use the repaired handler. Worker not restarted."
} finally {
    Remove-Item -LiteralPath $Temp -Recurse -Force
}
