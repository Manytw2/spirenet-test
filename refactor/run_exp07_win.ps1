$ErrorActionPreference = "Continue"
Set-Location D:\dev\spirenet
$env:PYTHONPATH = "py"
$log = "D:\dev\spirenet\refactor\runs\exp07_win.log"
New-Item -ItemType Directory -Force -Path "D:\dev\spirenet\refactor\runs" | Out-Null

$ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Add-Content -Path $log -Value "=== [$ts] START EXP-07-win-multichar-a10-1500u ==="
& py\.venv\Scripts\python.exe -m spire.train --config refactor/exp07_win_multichar_a10_1500u.json *>> $log
$code = $LASTEXITCODE
$ts2 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Add-Content -Path $log -Value "=== [$ts2] END EXP-07-win-multichar-a10-1500u (exit=$code) ==="
