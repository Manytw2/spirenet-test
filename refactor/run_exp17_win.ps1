Set-Location D:\dev\spirenet
$env:PYTHONPATH = "py"
& py\.venv\Scripts\python.exe -B -m spire.train --config refactor/exp17_agent57_4000u.json *> refactor\exp17_launch.log
