Set-Location D:\dev\spirenet
$env:PYTHONPATH = "py"
& py\.venv\Scripts\python.exe -B -m spire.train --config refactor/exp18_agent57_fix_1000u.json *> refactor\exp18_launch.log
