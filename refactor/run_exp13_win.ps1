$ErrorActionPreference = "Stop"
Set-Location D:\dev\spirenet
$env:PYTHONPATH = "py"
$log = "D:\dev\spirenet\refactor\runs\exp13_win.log"
"=== EXP-13 PopArt Vector Critic + Dual-Stream GAE 4000u started at $(Get-Date) ===" | Out-File -FilePath $log -Encoding utf8
& py\.venv\Scripts\python.exe -B -m spire.train --config refactor/exp13_popart_morl_4000u.json *>> $log
"=== EXP-13 DONE at $(Get-Date) ===" | Out-File -FilePath $log -Append -Encoding utf8
