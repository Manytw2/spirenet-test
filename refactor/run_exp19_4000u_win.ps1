Set-Location D:\dev\spirenet
$env:PYTHONPATH = "py"
& py\.venv\Scripts\python.exe -B -m spire.train --config refactor/exp19_macro_vtrace_4000u.json *> refactor\exp19_4000u_launch.log
