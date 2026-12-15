$ErrorActionPreference = "Continue"
Set-Location D:\dev\spirenet
$env:PYTHONPATH = "py"
$log = "D:\dev\spirenet\refactor\runs\exp08v2_win.log"
New-Item -ItemType Directory -Force -Path "D:\dev\spirenet\refactor\runs" | Out-Null

$ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Add-Content -Path $log -Value "=== [$ts] START EXP-08v2-win-multichar-a0-to-a10-10000u ==="
& py\.venv\Scripts\python.exe -m spire.train --config refactor/exp08v2_win_multichar_a0_to_a10_10000u.json *>> $log
$code = $LASTEXITCODE
$ts2 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Add-Content -Path $log -Value "=== [$ts2] END EXP-08v2-win-multichar-a0-to-a10-10000u (exit=$code) ==="
