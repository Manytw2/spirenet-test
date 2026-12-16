$ErrorActionPreference = "Stop"
Set-Location D:\dev\spirenet
$env:PYTHONPATH = "py"
$log = "refactor\runs\exp14_win.log"
$configs = @(
    "refactor/exp14_A_baseline_500u.json",
    "refactor/exp14_B_combat_hp_loss_500u.json"
)
foreach ($config in $configs) {
    $run = Get-Content $config -Raw | ConvertFrom-Json
    $runDir = Join-Path $run.run_root $run.run_name
    if (Test-Path $runDir) { throw "Existing run directory: $runDir" }
    "=== Starting $config at $(Get-Date) ===" | Out-File $log -Append -Encoding utf8
    & py\.venv\Scripts\python.exe -B -m spire.train --config $config *>> $log
    if ($LASTEXITCODE -ne 0) { throw "$config exited with code $LASTEXITCODE" }
    $train = Get-Content (Join-Path $runDir "metrics.jsonl") -Tail 100 |
        ForEach-Object { $_ | ConvertFrom-Json } |
        Where-Object { $_.kind -eq "learner" } |
        Select-Object -Last 1
    if ($null -eq $train -or $train.fast_path -ne $true -or $train.samples_per_s -le 1500 -or $train.updates -lt 490) {
        throw "$config failed the fast-path throughput check"
    }
    "=== Completed $config at $(Get-Date) ===" | Out-File $log -Append -Encoding utf8
}
