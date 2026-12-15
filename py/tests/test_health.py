"""Unit tests for spire.health anti-collapse & training health observability."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from spire.health import HealthStats, analyze_run_health, format_health_report, merge_health_stats
from spire.schema import (
    ActionCol,
    G,
    ItemZone,
    Kind,
    MapNodeCol,
    OptionCol,
    PotionCol,
    SeatCol,
    Table,
    Verb,
)
from spire.vocab import Vocab


class _FakeFrame:
    def __init__(self, tables: dict[int, np.ndarray], glob: np.ndarray | None = None) -> None:
        self._tables = tables
        self.glob = glob if glob is not None else np.zeros(64, dtype=np.int32)

    def table(self, t: int) -> np.ndarray:
        arr = self._tables.get(t)
        if arr is None:
            return np.zeros((0, 16), dtype=np.int32)
        return arr


def _load_vocab() -> Vocab:
    return Vocab.load(Path(__file__).resolve().parents[2] / "host" / "vocab" / "vocab.json")


def test_classify_and_merge_health_stats() -> None:
    vocab = _load_vocab()
    hs = HealthStats(vocab)

    # 1. REST: canonical SMITH (SELECT_CARD) + HEAL (CHOOSE_OPTION)
    heal_id = vocab["rest_option"].index["HEAL"]
    opts = np.zeros((1, 14), dtype=np.int32)
    opts[0, OptionCol.KEY_ID] = heal_id
    acts = np.zeros((2, 7), dtype=np.int32)
    acts[0, ActionCol.VERB] = Verb.CHOOSE_OPTION
    acts[0, ActionCol.SRC_TABLE] = Table.OPTIONS
    acts[0, ActionCol.SRC_ROW] = 0
    acts[1, ActionCol.VERB] = Verb.SELECT_CARD
    f_rest = _FakeFrame({Table.OPTIONS: opts, Table.ACTIONS: acts})
    hs.record_step("IRONCLAD", f_rest, 0, Kind.REST, Verb.CHOOSE_OPTION, entropy=0.35)
    hs.record_step("IRONCLAD", f_rest, 1, Kind.REST, Verb.SELECT_CARD, entropy=0.35)

    # 2. COMBAT: end_turn_with_e vs end_turn_zero_e
    seats = np.zeros((1, 32), dtype=np.int32)
    seats[0, SeatCol.ENERGY] = 2
    seats[0, SeatCol.GOLD] = 120
    pots = np.zeros((2, 7), dtype=np.int32)
    pots[0, PotionCol.ZONE] = ItemZone.OWNED
    pots[1, PotionCol.ZONE] = ItemZone.OFFER
    c_acts = np.zeros((2, 7), dtype=np.int32)
    c_acts[0, ActionCol.VERB] = Verb.END_TURN
    c_acts[1, ActionCol.VERB] = Verb.PLAY_CARD
    f_combat = _FakeFrame({Table.SEATS: seats, Table.POTIONS: pots, Table.ACTIONS: c_acts})
    hs.record_step("IRONCLAD", f_combat, 0, Kind.COMBAT, Verb.END_TURN, entropy=0.5)
    seats_zero = seats.copy()
    seats_zero[0, SeatCol.ENERGY] = 0
    f_combat0 = _FakeFrame({Table.SEATS: seats_zero, Table.ACTIONS: c_acts})
    hs.record_step("IRONCLAD", f_combat0, 0, Kind.COMBAT, Verb.END_TURN, entropy=0.1)

    # 3. MAP: Elite vs Monster
    elite_id = vocab["enum:MapPointType"].index["Elite"]
    nodes = np.zeros((1, 6), dtype=np.int32)
    nodes[0, MapNodeCol.POINT_TYPE] = elite_id
    m_acts = np.zeros((2, 7), dtype=np.int32)
    m_acts[0, ActionCol.VERB] = Verb.TRAVEL
    m_acts[0, ActionCol.SRC_TABLE] = Table.MAP_NODES
    m_acts[0, ActionCol.SRC_ROW] = 0
    f_map = _FakeFrame({Table.MAP_NODES: nodes, Table.ACTIONS: m_acts})
    hs.record_step("SILENT", f_map, 0, Kind.MAP, Verb.TRAVEL, entropy=math.log(2))

    # 4. Death resource retention
    hs.record_death("IRONCLAD", f_combat)

    merged = merge_health_stats([hs.take()])
    assert merged["overall"]["REST"]["buckets"] == {"heal": 0.5, "smith": 0.5}
    assert merged["overall"]["COMBAT"]["buckets"] == {"end_turn_with_e": 0.5, "end_turn_zero_e": 0.5}
    assert merged["overall"]["MAP"]["buckets"] == {"elite": 1.0}
    assert merged["death_n"] == 1
    assert merged["death_gold_mean"] == 120.0
    assert merged["death_potions_mean"] == 1.0
    assert "IRONCLAD" in merged["by_lineup"]
    assert "SILENT" in merged["by_lineup"]


def test_analyze_run_health_alerts(tmp_path: Path) -> None:
    # Simulate a multi-char run where:
    # - FOOL collapsed in REST (100% heal, NormH=0.05)
    # - IRONCLAD is healthy in REST (50/50 heal/smith, NormH=0.08 -> decisive, NOT collapsed)
    # - TREASURE is 100% take_relic (healthy single-mode convergence, NO alert)
    # - Critic is flattened (value_std=0.0001)
    train_rec = {
        "kind": "train",
        "health": {
            "overall": {
                "REST": {"_n": 100, "buckets": {"heal": 0.75, "smith": 0.25}, "top1": 0.75, "norm_ent": 0.06},
                "TREASURE": {"_n": 50, "buckets": {"take_relic": 1.0}, "top1": 1.0, "norm_ent": 0.02},
            },
            "by_lineup": {
                "FOOL": {
                    "kinds": {
                        "REST": {"_n": 50, "buckets": {"heal": 1.0}, "top1": 1.0, "norm_ent": 0.05},
                    }
                },
                "IRONCLAD": {
                    "kinds": {
                        "REST": {"_n": 50, "buckets": {"heal": 0.5, "smith": 0.5}, "top1": 0.5, "norm_ent": 0.08},
                    }
                },
            },
        },
    }
    learner_rec = {
        "kind": "learner",
        "updates": 100,
        "explained_variance": 0.4,
        "explained_variance_by_kind": {"REST": 0.3},
        "value_mean": 0.1,
        "value_std": 0.0001,
        "clipfrac": 0.02,
        "approx_kl": 0.002,
        "grad_norm": 0.5,
    }
    (tmp_path / "metrics.jsonl").write_text(
        json.dumps(train_rec) + "\n" + json.dumps(learner_rec) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "episodes.jsonl").write_text(
        json.dumps({"floor": 12, "result": "loss", "enemies": ["GREMLIN_NOB"]}) + "\n",
        encoding="utf-8",
    )

    rep = analyze_run_health(tmp_path)
    codes = [(a["scope"], a["code"]) for a in rep["alerts"]]
    assert ("FOOL", "MODE_COLLAPSE") in codes
    assert ("IRONCLAD", "MODE_COLLAPSE") not in codes
    assert ("OVERALL", "TREASURE_SKIP") not in codes
    assert ("LEARNER", "CRITIC_FLAT") in codes

    text = format_health_report(rep)
    assert "FOOL/REST: collapsed to 'heal'" in text
    assert "TREASURE" in text
