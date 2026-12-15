$ErrorActionPreference = "Continue"
Set-Location D:\dev\spirenet
$env:PYTHONPATH = "py"
$log = "D:\dev\spirenet\refactor\runs\exp05_win.log"
New-Item -ItemType Directory -Force -Path "D:\dev\spirenet\refactor\runs" | Out-Null

function Run-Exp($name, $cfg) {
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Add-Content -Path $log -Value "=== [$ts] START $name ($cfg) ==="
    & py\.venv\Scripts\python.exe -m spire.train --config $cfg *>> $log
    $code = $LASTEXITCODE
    $ts2 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Add-Content -Path $log -Value "=== [$ts2] END $name (exit=$code) ==="
}

# 1. B 组：6 角色混训 1,500u (3.07M steps) — 若已跑完则跳过
if (-not (Test-Path "refactor/runs/EXP-05-win-multichar-1500u/weights/final.pt")) {
    Run-Exp "EXP-05-win-multichar-1500u" "refactor/exp05_win_multichar_1500u.json"
}

# 2. A 组：6 角色单训各 250u (6 x 0.51M = 3.07M steps，严格等算力)
$chars = @("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL")
$baseJson = Get-Content "refactor/exp05_win_multichar_1500u.json" -Raw | ConvertFrom-Json
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)

foreach ($c in $chars) {
    $cfg = $baseJson | ConvertTo-Json -Depth 10 | ConvertFrom-Json
    $name = "EXP-05-win-solo-$($c.ToLower())-250u"
    $cfg.run_name = $name
    $cfg.max_updates = 250
    $cfg.ppo.adv_norm_by_lineup = $false
    $cfg.ppo.balance_lineup_loss = $false
    $cfg.episodes.partition_envs = $false
    $cfg.episodes.lineups = @(,@($c, 1.0))

    $tmpPath = "D:\dev\spirenet\refactor\runs\tmp_$name.json"
    [System.IO.File]::WriteAllText($tmpPath, ($cfg | ConvertTo-Json -Depth 10), $utf8NoBom)
    Run-Exp $name $tmpPath
    Remove-Item $tmpPath -ErrorAction SilentlyContinue
}

$ts3 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Add-Content -Path $log -Value "=== [$ts3] SUMMARY ==="
& py\.venv\Scripts\python.exe -c @"
import json
def load_eps(path):
    by_c = {}
    for line in open(path):
        e = json.loads(line)
        c = e.get('lineup', '?')
        by_c.setdefault(c, []).append(e.get('floor', 0))
    return by_c
multi = load_eps('refactor/runs/EXP-05-win-multichar-1500u/episodes.jsonl')
chars = ['DEFECT', 'FOOL', 'IRONCLAD', 'NECROBINDER', 'REGENT', 'SILENT']
print('Char         | Solo(250u) AvgFl  Max | Multi(1500u) AvgFl  Max |   Delta')
print('-' * 72)
s_all, m_all = [], []
for c in chars:
    sf = load_eps(f'refactor/runs/EXP-05-win-solo-{c.lower()}-250u/episodes.jsonl').get(c, [0])
    mf = multi.get(c, [0])
    sa, ma = sum(sf)/len(sf), sum(mf)/len(mf)
    s_all.append(sa); m_all.append(ma)
    print(f'{c:12s} | {sa:16.2f} {max(sf):4d} | {ma:18.2f} {max(mf):4d} | {ma-sa:+7.2f}')
print('-' * 72)
print(f'MEAN         | {sum(s_all)/6:16.2f}      | {sum(m_all)/6:18.2f}      | {(sum(m_all)-sum(s_all))/6:+7.2f}')
"@ *>> $log
