$ErrorActionPreference = "Stop"
Set-Location D:\dev\spirenet
$env:PYTHONPATH = "py"
$log = "D:\dev\spirenet\refactor\runs\exp12_win.log"
"=== EXP-12 PopArt Vector Critic + Dual-Stream GAE 500u started at $(Get-Date) ===" | Out-File -FilePath $log -Encoding utf8
& py\.venv\Scripts\python.exe -B -m spire.train --config refactor/exp12_popart_vector_critic_500u.json *>> $log
"=== EXP-12 DONE at $(Get-Date) ===" | Out-File -FilePath $log -Append -Encoding utf8
