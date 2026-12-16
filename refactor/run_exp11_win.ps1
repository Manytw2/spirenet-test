$ErrorActionPreference = "Stop"
Set-Location D:\dev\spirenet
$env:PYTHONPATH = "py"
$log = "D:\dev\spirenet\refactor\runs\exp11_win.log"
"=== EXP-11 5-Resource MORL + Top1 Mask 500u started at $(Get-Date) ===" | Out-File -FilePath $log -Encoding utf8
& py\.venv\Scripts\python.exe -B -m spire.train --config refactor/exp11_resource_morl_top1_500u.json *>> $log
"=== EXP-11 DONE at $(Get-Date) ===" | Out-File -FilePath $log -Append -Encoding utf8
