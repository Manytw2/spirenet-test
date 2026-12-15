#!/usr/bin/env python3
"""Compare SpireNet refactor experiment runs side-by-side."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def summarize_run(run_dir: Path) -> dict:
    eps = [
        json.loads(l)
        for l in (run_dir / "episodes.jsonl").read_text().splitlines()
        if l.strip()
    ]
    mets = [
        json.loads(l)
        for l in (run_dir / "metrics.jsonl").read_text().splitlines()
        if l.strip()
    ]
    learners = [m for m in mets if m.get("kind") == "learner"]
    trains = [m for m in mets if m.get("kind") == "train"]
    last_l = learners[-1] if learners else {}
    last_t = trains[-1] if trains else {}

    floors = [e.get("floor", 0) for e in eps]
    tail_floors = floors[-max(1, len(floors) // 3) :] if floors else [0]
    wins = sum(1 for e in eps if e.get("result") == "WIN")
    ent_by_kind = last_l.get("entropy_by_kind", {})
    ev_by_kind = last_l.get("explained_variance_by_kind", {})

    rem_map = last_t.get("removal", {})
    rem_eps = sum(v.get("episodes", 0) for v in rem_map.values())
    rem_steps = sum(v.get("rule_steps", 0) for v in rem_map.values())
    rem_cancel = sum(v.get("cancel", 0) for v in rem_map.values())
    rem_curse = sum(v.get("removed", {}).get("curse", 0) for v in rem_map.values())
    rem_strike = sum(v.get("removed", {}).get("strike", 0) for v in rem_map.values())
    rem_defend = sum(v.get("removed", {}).get("defend", 0) for v in rem_map.values())
    rem_other = sum(v.get("removed", {}).get("other", 0) for v in rem_map.values())
    rem_total = rem_curse + rem_strike + rem_defend + rem_other

    return {
        "name": run_dir.name,
        "updates": last_l.get("updates", 0),
        "episodes": len(eps),
        "wins": wins,
        "avg_floor": sum(floors) / max(1, len(floors)),
        "tail_floor": sum(tail_floors) / max(1, len(tail_floors)),
        "max_floor": max(floors) if floors else 0,
        "dps": last_t.get("decisions_per_s", 0.0),
        "cycle_ban_share": last_t.get("cycle_ban_share", 0.0),
        "cycle_ban_decisions": last_t.get("cycle_ban_decisions", 0),
        "entropy": last_l.get("entropy", 0.0),
        "rest_ent": ent_by_kind.get("REST", {}).get("entropy_norm", 0.0),
        "csel_ent": ent_by_kind.get("CARD_SELECT", {}).get("entropy_norm", 0.0),
        "ev": last_l.get("explained_variance", 0.0),
        "rest_ev": ev_by_kind.get("REST", 0.0),
        "return_mean": last_l.get("return_mean", 0.0),
        "nonfinite": sum(m.get("nonfinite_skipped", 0) for m in learners),
        "rem_per_ep": rem_total / rem_eps if rem_eps > 0 else 0.0,
        "rem_cancel_rate": rem_cancel / rem_steps if rem_steps > 0 else 0.0,
        "rem_junk_share": (rem_curse + rem_strike + rem_defend) / rem_total if rem_total > 0 else 0.0,
    }


def main() -> None:
    args = sys.argv[1:]
    show_health = "--health" in args
    args = [a for a in args if a != "--health"]
    paths = [Path(p) for p in args]
    if not paths:
        paths = sorted(Path("refactor/runs").iterdir())
    valid_paths = [p for p in paths if (p / "metrics.jsonl").exists()]
    rows = [summarize_run(p) for p in valid_paths]
    header = (
        f"{'Run':<28} {'Upd':>4} {'Eps':>5} {'AvgFl':>6} {'TailFl':>6} {'MaxFl':>5} "
        f"{'DPS':>6} {'CycBan%':>8} {'Ent':>5} {'RestH':>6} {'CSelH':>6} {'EV':>6} "
        f"{'Rem/Ep':>6} {'RemCan%':>8} {'Junk%':>6}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['name']:<28} {r['updates']:>4} {r['episodes']:>5} "
            f"{r['avg_floor']:>6.2f} {r['tail_floor']:>6.2f} {r['max_floor']:>5} "
            f"{r['dps']:>6.1f} {r['cycle_ban_share']*100:>7.2f}% "
            f"{r['entropy']:>5.2f} {r['rest_ent']:>6.3f} {r['csel_ent']:>6.3f} {r['ev']:>6.3f} "
            f"{r['rem_per_ep']:>6.3f} {r['rem_cancel_rate']*100:>7.2f}% {r['rem_junk_share']*100:>5.1f}%"
        )
    if show_health:
        repo_py = str(Path(__file__).resolve().parent.parent / "py")
        if repo_py not in sys.path:
            sys.path.insert(0, repo_py)
        from spire.health import analyze_run_health, format_health_report
        for p in valid_paths:
            print()
            print(format_health_report(analyze_run_health(p)))


if __name__ == "__main__":
    main()
