Set-Location D:\dev\spirenet
$env:PYTHONPATH = "py"
& py\.venv\Scripts\python.exe -B -m spire.train --config refactor/exp19_macro_vtrace_500u.json *> refactor\exp19_launch.log
