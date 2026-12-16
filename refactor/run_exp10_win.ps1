$ErrorActionPreference = "Stop"
Set-Location D:\dev\spirenet
$env:PYTHONPATH = "py"
$log = "D:\dev\spirenet\refactor\runs\exp10_win.log"
"=== EXP-10 2x2 500u started at $(Get-Date) ===" | Out-File -FilePath $log -Encoding utf8

foreach ($cfg in @(
    "refactor/exp10_A_baseline_500u.json",
    "refactor/exp10_B_dual_faction_500u.json",
    "refactor/exp10_C_top1_mask_500u.json",
    "refactor/exp10_D_dual_top1_500u.json"
)) {
    "--- Running $cfg at $(Get-Date) ---" | Out-File -FilePath $log -Append -Encoding utf8
    & py\.venv\Scripts\python.exe -B -m spire.train --config $cfg *>> $log
    "--- Finished $cfg at $(Get-Date) ---" | Out-File -FilePath $log -Append -Encoding utf8
}
"=== EXP-10 ALL DONE at $(Get-Date) ===" | Out-File -FilePath $log -Append -Encoding utf8
