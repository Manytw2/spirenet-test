$ErrorActionPreference = "Continue"
Set-Location D:\dev\spirenet
$env:PYTHONPATH = "py"
$log = "D:\dev\spirenet\refactor\runs\exp03_overnight.log"
New-Item -ItemType Directory -Force -Path "D:\dev\spirenet\refactor\runs" | Out-Null

function Run-Exp($name, $cfg) {
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Add-Content -Path $log -Value "=== [$ts] START $name ($cfg) ==="
    & py\.venv\Scripts\python.exe -m spire.train --config $cfg *>> $log
    $code = $LASTEXITCODE
    $ts2 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Add-Content -Path $log -Value "=== [$ts2] END $name (exit=$code) ==="
}

Run-Exp "EXP-03-A-baseline-3000u" "refactor/exp03_win_A_baseline_3000u.json"
Run-Exp "EXP-03-B-opt-3000u" "refactor/exp03_win_B_opt_3000u.json"
Run-Exp "EXP-03-C-opt-stitch-3000u" "refactor/exp03_win_C_opt_stitch_3000u.json"

$ts3 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Add-Content -Path $log -Value "=== [$ts3] SUMMARY ==="
& py\.venv\Scripts\python.exe refactor/eval_run.py `
    refactor/runs/EXP-03-A-baseline-3000u `
    refactor/runs/EXP-03-B-opt-3000u `
    refactor/runs/EXP-03-C-opt-stitch-3000u *>> $log
