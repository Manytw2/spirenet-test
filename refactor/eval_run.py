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
    }


def main() -> None:
    paths = [Path(p) for p in sys.argv[1:]]
    if not paths:
        paths = sorted(Path("refactor/runs").iterdir())
    rows = [summarize_run(p) for p in paths if (p / "metrics.jsonl").exists()]
    header = (
        f"{'Run':<24} {'Upd':>4} {'Eps':>5} {'AvgFl':>6} {'TailFl':>6} {'MaxFl':>5} "
        f"{'DPS':>6} {'CycBan%':>8} {'Ent':>5} {'RestH':>6} {'CSelH':>6} {'EV':>6}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['name']:<24} {r['updates']:>4} {r['episodes']:>5} "
            f"{r['avg_floor']:>6.2f} {r['tail_floor']:>6.2f} {r['max_floor']:>5} "
            f"{r['dps']:>6.1f} {r['cycle_ban_share']*100:>7.2f}% "
            f"{r['entropy']:>5.2f} {r['rest_ent']:>6.3f} {r['csel_ent']:>6.3f} {r['ev']:>6.3f}"
        )


if __name__ == "__main__":
    main()
