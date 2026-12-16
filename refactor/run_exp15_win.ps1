Set-Location D:\dev\spirenet
$env:PYTHONPATH = "py"
& py\.venv\Scripts\python.exe -B -m spire.train --config refactor/exp15_agent57_500u.json *> refactor\exp15_launch.log
