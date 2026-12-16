# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
$Log = Join-Path $PSScriptRoot "scheduler.log"
$LastErrorLog = Join-Path $PSScriptRoot "scheduler-error.log"
$ErrorActionPreference = "Stop"
$ExitCode = 1
try {
    "Started $(Get-Date -Format o)" | Set-Content -LiteralPath $Log -Encoding UTF8
    $Config = Get-Content -LiteralPath (Join-Path $PSScriptRoot "task-launch.json") -Raw -Encoding UTF8 | ConvertFrom-Json
    Set-Location -LiteralPath $Config.repo
    $Arguments = @($Config.arguments)
    # Git emits normal fetch progress on stderr.
    $ErrorActionPreference = "Continue"
    & $Config.python @Arguments 2>&1 | Out-File -LiteralPath $Log -Append -Encoding UTF8
    $ExitCode = $LASTEXITCODE
}
catch {
    $_ | Out-String | Out-File -LiteralPath $Log -Append -Encoding UTF8
}
finally {
    "Worker exit: $ExitCode" | Out-File -LiteralPath $Log -Append -Encoding UTF8
    if ($ExitCode -ne 0) {
        Copy-Item -LiteralPath $Log -Destination $LastErrorLog -Force
    }
}
exit $ExitCode
