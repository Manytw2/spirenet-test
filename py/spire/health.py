"""Anti-collapse & training health observability for SpireNet.

Philosophy:
- Never encode human priors of "good play" (e.g. target deck size or pick rate).
- Focus purely on detecting **policy collapse** (low conditional entropy + skewed marginal
  distribution), **silent per-character collapse** in multi-character runs, **critic
  flattening**, and **resource retention at death**.
- Explicitly distinguish **healthy convergence** (e.g. TREASURE converging to ~100% take)
  from **pathological collapse** (e.g. REST locked to 99% heal, EVENT locked to opt_0).
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from .proto import Frame
from .schema import (
    ActionCol,
    G,
    ItemZone,
    Kind,
    MapNodeCol,
    OptionCol,
    OptionKind,
    PotionCol,
    SeatCol,
    Table,
    Verb,
)
from .vocab import Vocab

# Decision kinds monitored for pathological single-mode collapse.
# TREASURE is handled separately (healthy to converge to taking relics; alert on skipping).
COLLAPSE_MONITORED_KINDS = ("REST", "CARD_REWARD", "SHOP", "MAP", "COMBAT", "EVENT")

# Default alert thresholds (conservative to avoid false positives in early training).
DEFAULT_MIN_SAMPLES = 30
DEFAULT_COLLAPSE_NORM_ENT = 0.15
DEFAULT_COLLAPSE_TOP1 = 0.95
DEFAULT_TREASURE_SKIP_ALERT = 0.10
DEFAULT_CRITIC_STD_MIN = 1e-3
DEFAULT_CLIPFRAC_MAX = 0.25
DEFAULT_KL_MAX = 0.05


def _vocab_id(vocab: Vocab | None, category: str, name: str) -> int:
    if vocab is None:
        return -1
    cat = vocab.categories.get(category)
    if cat is None:
        return -1
    return cat.index.get(name, -1)


def _vocab_name(vocab: Vocab | None, category: str, idx: int) -> str:
    if vocab is None or idx < 0:
        return ""
    cat = vocab.categories.get(category)
    if cat is None or idx >= len(cat.entries):
        return ""
    return cat.entries[idx]


class HealthStats:
    """Actor-side lightweight semantic action & anti-collapse telemetry.

    Accumulates per-(lineup, kind):
      - semantic action bucket counts (marginal distribution)
      - normalized conditional entropy sum & count (for states with >= 2 valid actions)
    And per-lineup death resource retention (gold & owned potions at death).
    """

    def __init__(self, vocab: Vocab | None = None) -> None:
        self._vocab = vocab
        self._heal_id = _vocab_id(vocab, "rest_option", "HEAL")
        self._smith_id = _vocab_id(vocab, "rest_option", "SMITH")
        self._shop_card_ids = frozenset(
            i for i in (
                _vocab_id(vocab, "shop_section", "CHARACTER_CARD"),
                _vocab_id(vocab, "shop_section", "COLORLESS_CARD"),
            ) if i >= 0
        )
        self._shop_relic_id = _vocab_id(vocab, "shop_section", "RELIC")
        self._shop_potion_id = _vocab_id(vocab, "shop_section", "POTION")
        self._shop_removal_id = _vocab_id(vocab, "shop_section", "CARD_REMOVAL")
        self._reset()

    def _reset(self) -> None:
        # lineup -> kind_name -> bucket -> count
        self.buckets: dict[str, dict[str, dict[str, int]]] = {}
        # lineup -> kind_name -> [norm_ent_sum, count]
        self.norm_ent: dict[str, dict[str, list[float]]] = {}
        # lineup -> [deaths, gold_sum, potions_sum]
        self.death_res: dict[str, list[int]] = {}

    def classify_action(self, frame: Frame, action_row: int, kind: int, verb: int) -> str:
        """Map (frame, chosen action row) to a low-cardinality semantic bucket name."""
        actions = frame.table(Table.ACTIONS)
        if action_row < 0 or action_row >= actions.shape[0]:
            return "other"
        src_table = int(actions[action_row, ActionCol.SRC_TABLE])
        src_row = int(actions[action_row, ActionCol.SRC_ROW])

        if kind == Kind.REST:
            if verb == Verb.SELECT_CARD:
                # CanonicalRestHost exposes SMITH as atomic SELECT_CARD on REST frame.
                return "smith"
            if verb == Verb.PROCEED:
                return "proceed"
            if verb == Verb.CHOOSE_OPTION and src_table == Table.OPTIONS:
                opts = frame.table(Table.OPTIONS)
                if 0 <= src_row < opts.shape[0]:
                    key_id = int(opts[src_row, OptionCol.KEY_ID])
                    if key_id == self._heal_id:
                        return "heal"
                    if key_id == self._smith_id:
                        return "smith"
                    return "other_opt"
            return "other"

        if kind == Kind.CARD_REWARD:
            if verb == Verb.PICK_OFFER_CARD:
                return "pick"
            if verb == Verb.SKIP:
                return "skip"
            if verb == Verb.CHOOSE_OPTION:
                return "alt"
            if verb == Verb.PROCEED:
                return "proceed"
            return "other"

        if kind == Kind.SHOP:
            if verb == Verb.PROCEED:
                return "proceed"
            if verb == Verb.CHOOSE_OPTION and src_table == Table.OPTIONS:
                opts = frame.table(Table.OPTIONS)
                if 0 <= src_row < opts.shape[0]:
                    group_id = int(opts[src_row, OptionCol.GROUP])
                    if group_id in self._shop_card_ids:
                        return "buy_card"
                    if group_id == self._shop_relic_id:
                        return "buy_relic"
                    if group_id == self._shop_potion_id:
                        return "buy_potion"
                    if group_id == self._shop_removal_id:
                        return "buy_removal"
                    # Fallback via REF_TABLE when GROUP is unset
                    ref_t = int(opts[src_row, OptionCol.REF_TABLE])
                    if ref_t == Table.CARDS:
                        return "buy_card"
                    if ref_t == Table.RELICS:
                        return "buy_relic"
                    if ref_t == Table.POTIONS:
                        return "buy_potion"
            return "other"

        if kind == Kind.MAP:
            if verb == Verb.TRAVEL and src_table == Table.MAP_NODES:
                nodes = frame.table(Table.MAP_NODES)
                if 0 <= src_row < nodes.shape[0]:
                    pt = int(nodes[src_row, MapNodeCol.POINT_TYPE])
                    name = _vocab_name(self._vocab, "enum:MapPointType", pt).lower()
                    if name in ("monster", "elite", "unknown", "restsite", "shop", "treasure", "boss", "ancient"):
                        return "rest" if name == "restsite" else name
            return "other"

        if kind == Kind.COMBAT:
            if verb == Verb.PLAY_CARD:
                return "play_card"
            if verb == Verb.USE_POTION:
                return "use_potion"
            if verb == Verb.DISCARD_POTION:
                return "discard_potion"
            if verb == Verb.END_TURN:
                energy = self._acting_energy(frame)
                return "end_turn_with_e" if energy > 0 else "end_turn_zero_e"
            return "other"

        if kind == Kind.EVENT:
            if verb == Verb.PROCEED:
                return "proceed"
            if verb == Verb.CHOOSE_OPTION and src_table == Table.OPTIONS:
                opts = frame.table(Table.OPTIONS)
                if 0 <= src_row < opts.shape[0]:
                    pos = int(opts[src_row, OptionCol.POS])
                    if pos <= 0:
                        return "opt_0"
                    if pos == 1:
                        return "opt_1"
                    if pos == 2:
                        return "opt_2"
                    return "opt_3p"
            return "other"

        if kind == Kind.TREASURE:
            if verb == Verb.OPEN_CHEST:
                return "open_chest"
            if verb == Verb.CHOOSE_OPTION:
                return "take_relic"
            if verb == Verb.SKIP:
                return "skip"
            if verb == Verb.PROCEED:
                return "proceed"
            return "other"

        if kind == Kind.CARD_SELECT:
            if verb == Verb.SELECT_CARD:
                return "select"
            if verb == Verb.CONFIRM_SELECTION:
                return "confirm"
            if verb == Verb.CANCEL:
                return "cancel"
            if verb == Verb.SKIP:
                return "skip"
            return "other"

        return Verb(verb).name.lower() if 0 <= verb < len(Verb) else "other"

    @staticmethod
    def _acting_energy(frame: Frame) -> int:
        seats = frame.table(Table.SEATS)
        if seats.shape[0] == 0:
            return 0
        acting = int(frame.glob[G.ACTING_SEAT])
        if 0 <= acting < seats.shape[0]:
            return int(seats[acting, SeatCol.ENERGY])
        return int(seats[0, SeatCol.ENERGY])

    def record_step(
        self,
        lineup: str,
        frame: Frame,
        action_row: int,
        kind: int,
        verb: int,
        entropy: float | None = None,
    ) -> None:
        """Record one policy decision (skipping forced 1-action frames like post-heal proceed)."""
        n_act = int(frame.table(Table.ACTIONS).shape[0])
        if n_act < 2:
            return
        kind_name = Kind(kind).name if 0 <= kind < len(Kind) else "OTHER"
        bucket = self.classify_action(frame, action_row, kind, verb)

        lk = self.buckets.setdefault(lineup, {}).setdefault(kind_name, {})
        lk[bucket] = lk.get(bucket, 0) + 1

        if entropy is not None and math.isfinite(entropy):
            norm_h = float(entropy) / math.log(n_act)
            ne = self.norm_ent.setdefault(lineup, {}).setdefault(kind_name, [0.0, 0.0])
            ne[0] += max(0.0, min(1.0, norm_h))
            ne[1] += 1.0

    def record_death(self, lineup: str, frame: Frame | None) -> None:
        """Record remaining gold and owned potions on a death episode."""
        if frame is None:
            return
        seats = frame.table(Table.SEATS)
        gold = int(seats[:, SeatCol.GOLD].sum()) if seats.shape[0] > 0 else 0
        potions = frame.table(Table.POTIONS)
        n_pot = 0
        if potions.shape[0] > 0:
            n_pot = int(np.sum(potions[:, PotionCol.ZONE] == ItemZone.OWNED))
        dr = self.death_res.setdefault(lineup, [0, 0, 0])
        dr[0] += 1
        dr[1] += gold
        dr[2] += n_pot

    def take(self) -> dict[str, Any]:
        out = {
            "buckets": self.buckets,
            "norm_ent": self.norm_ent,
            "death_res": self.death_res,
        }
        self._reset()
        return out


def merge_health_stats(reports: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Merge actor ``HealthStats.take()`` dicts into a compact ``metrics.jsonl`` payload."""
    # lineup -> kind -> bucket -> count
    by_lineup_b: dict[str, dict[str, dict[str, int]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    overall_b: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    # lineup -> kind -> [sum, n]
    by_lineup_e: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0]))
    overall_e: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    # lineup -> [deaths, gold, potions]
    death_res: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])

    for rep in reports:
        for lineup, kinds in rep.get("buckets", {}).items():
            for kind, bmap in kinds.items():
                for bucket, cnt in bmap.items():
                    c = int(cnt)
                    by_lineup_b[lineup][kind][bucket] += c
                    overall_b[kind][bucket] += c
        for lineup, kinds in rep.get("norm_ent", {}).items():
            for kind, pair in kinds.items():
                s, n = float(pair[0]), float(pair[1])
                by_lineup_e[lineup][kind][0] += s
                by_lineup_e[lineup][kind][1] += n
                overall_e[kind][0] += s
                overall_e[kind][1] += n
        for lineup, triple in rep.get("death_res", {}).items():
            dr = death_res[lineup]
            dr[0] += int(triple[0])
            dr[1] += int(triple[1])
            dr[2] += int(triple[2])

    def _summarize_kinds(
        b_map: Mapping[str, Mapping[str, int]],
        e_map: Mapping[str, list[float]],
    ) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for kind in sorted(set(b_map) | set(e_map)):
            counts = b_map.get(kind, {})
            tot = sum(counts.values())
            entry: dict[str, Any] = {"_n": tot}
            if tot > 0:
                entry["buckets"] = {
                    b: round(c / tot, 4)
                    for b, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
                }
                entry["top1"] = round(max(counts.values()) / tot, 4)
            es, en = e_map.get(kind, [0.0, 0.0])
            if en > 0:
                entry["norm_ent"] = round(es / en, 4)
                entry["norm_ent_n"] = int(en)
            out[kind] = entry
        return out

    by_lineup: dict[str, dict[str, Any]] = {}
    for lineup in sorted(set(by_lineup_b) | set(by_lineup_e) | set(death_res)):
        info: dict[str, Any] = {"kinds": _summarize_kinds(by_lineup_b[lineup], by_lineup_e[lineup])}
        d_n, d_gold, d_pot = death_res[lineup]
        if d_n > 0:
            info["death_n"] = d_n
            info["death_gold_mean"] = round(d_gold / d_n, 1)
            info["death_potions_mean"] = round(d_pot / d_n, 2)
        by_lineup[lineup] = info

    tot_deaths = sum(v[0] for v in death_res.values())
    tot_gold = sum(v[1] for v in death_res.values())
    tot_pot = sum(v[2] for v in death_res.values())

    res: dict[str, Any] = {
        "overall": _summarize_kinds(overall_b, overall_e),
        "by_lineup": by_lineup,
    }
    if tot_deaths > 0:
        res["death_n"] = tot_deaths
        res["death_gold_mean"] = round(tot_gold / tot_deaths, 1)
        res["death_potions_mean"] = round(tot_pot / tot_deaths, 2)
    return res


def analyze_run_health(
    run_dir: str | Path,
    *,
    min_samples: int = DEFAULT_MIN_SAMPLES,
    collapse_norm_ent: float = DEFAULT_COLLAPSE_NORM_ENT,
    collapse_top1: float = DEFAULT_COLLAPSE_TOP1,
) -> dict[str, Any]:
    """Offline anti-collapse & health analyzer for a completed or live run directory."""
    run_path = Path(run_dir)
    mets = [
        json.loads(line)
        for line in (run_path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    eps_file = run_path / "episodes.jsonl"
    eps = (
        [json.loads(line) for line in eps_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        if eps_file.exists()
        else []
    )

    learners = [m for m in mets if m.get("kind") == "learner"]
    trains = [m for m in mets if m.get("kind") == "train"]
    last_l = learners[-1] if learners else {}
    last_t = trains[-1] if trains else {}

    # Prefer the latest train record that contains "health"
    health_rec: dict[str, Any] = {}
    for t in reversed(trains):
        if "health" in t:
            health_rec = t["health"]
            break

    alerts: list[dict[str, Any]] = []

    # 1. Check overall & per-lineup decision-kind collapse
    def _check_kinds(scope: str, kinds_map: Mapping[str, Mapping[str, Any]]) -> None:
        for kind, info in kinds_map.items():
            n = int(info.get("_n", 0))
            if n < min_samples:
                continue
            buckets = info.get("buckets", {})
            top1 = float(info.get("top1", 0.0))
            norm_ent = info.get("norm_ent")

            if kind == "TREASURE":
                skip_rate = float(buckets.get("skip", 0.0))
                if skip_rate > DEFAULT_TREASURE_SKIP_ALERT:
                    alerts.append({
                        "severity": "WARN",
                        "scope": scope,
                        "kind": kind,
                        "code": "TREASURE_SKIP",
                        "message": f"{scope}/{kind}: skipping treasure relics ({skip_rate*100:.1f}%, n={n})",
                    })
                continue

            if kind in COLLAPSE_MONITORED_KINDS:
                if norm_ent is not None and norm_ent < collapse_norm_ent and top1 >= collapse_top1:
                    top_bucket = next(iter(buckets), "?")
                    alerts.append({
                        "severity": "ALERT",
                        "scope": scope,
                        "kind": kind,
                        "code": "MODE_COLLAPSE",
                        "message": (
                            f"{scope}/{kind}: collapsed to '{top_bucket}' "
                            f"({top1*100:.1f}%, NormH={norm_ent:.3f}, n={n})"
                        ),
                    })

    if health_rec:
        _check_kinds("OVERALL", health_rec.get("overall", {}))
        for lineup, linfo in health_rec.get("by_lineup", {}).items():
            _check_kinds(lineup, linfo.get("kinds", {}))

    # 2. Upstream PPO & Critic health checks
    val_std = last_l.get("value_std")
    if val_std is not None and val_std < DEFAULT_CRITIC_STD_MIN:
        alerts.append({
            "severity": "ALERT",
            "scope": "LEARNER",
            "kind": "CRITIC",
            "code": "CRITIC_FLAT",
            "message": f"Critic output flattened: value_std={val_std:.5f}",
        })
    clipfrac = last_l.get("clipfrac")
    if clipfrac is not None and clipfrac > DEFAULT_CLIPFRAC_MAX:
        alerts.append({
            "severity": "WARN",
            "scope": "LEARNER",
            "kind": "PPO",
            "code": "HIGH_CLIPFRAC",
            "message": f"High PPO clipfrac={clipfrac:.3f} (risk of abrupt collapse)",
        })
    approx_kl = last_l.get("approx_kl")
    if approx_kl is not None and approx_kl > DEFAULT_KL_MAX:
        alerts.append({
            "severity": "WARN",
            "scope": "LEARNER",
            "kind": "PPO",
            "code": "HIGH_KL",
            "message": f"High approx_kl={approx_kl:.4f}",
        })

    # 3. Episode survival distribution & death attribution
    floors = [int(e.get("floor", 0)) for e in eps]
    survival: dict[str, Any] = {}
    if floors:
        p10, p50, p90 = [float(x) for x in np.percentile(floors, [10, 50, 90])]
        n_ep = len(floors)
        survival = {
            "episodes": n_ep,
            "wins": sum(1 for e in eps if str(e.get("result", "")).lower() == "win"),
            "p10_floor": round(p10, 1),
            "p50_floor": round(p50, 1),
            "p90_floor": round(p90, 1),
            "act2_rate": round(sum(1 for f in floors if f >= 18) / n_ep, 4),
            "act3_rate": round(sum(1 for f in floors if f >= 35) / n_ep, 4),
        }
        deaths = [e for e in eps if str(e.get("result", "")).lower() == "loss"]
        killers = Counter("+".join(e.get("enemies", ())) for e in deaths if e.get("enemies"))
        survival["top_killers"] = killers.most_common(5)

    return {
        "run": run_path.name,
        "updates": last_l.get("updates", 0),
        "health": health_rec,
        "learner": {
            "ev": last_l.get("explained_variance"),
            "ev_by_kind": last_l.get("explained_variance_by_kind", {}),
            "entropy_by_kind": last_l.get("entropy_by_kind", {}),
            "value_mean": last_l.get("value_mean"),
            "value_std": val_std,
            "clipfrac": clipfrac,
            "approx_kl": approx_kl,
            "grad_norm": last_l.get("grad_norm"),
        },
        "survival": survival,
        "alerts": alerts,
    }


_KIND_ZH: dict[str, str] = {
    "REST": "营火",
    "CARD_REWARD": "选牌",
    "SHOP": "商店",
    "MAP": "地图",
    "COMBAT": "战斗",
    "EVENT": "事件",
    "TREASURE": "宝箱",
    "CARD_SELECT": "牌库选牌",
}

_BUCKET_ZH: dict[str, str] = {
    "play_card": "出牌",
    "end_turn_zero_e": "空费结束",
    "end_turn_with_e": "剩费结束",
    "use_potion": "用药",
    "discard_potion": "弃药",
    "heal": "回血",
    "smith": "锻造",
    "proceed": "继续",
    "pick": "拿牌",
    "alt": "跳过/其他",
    "buy_card": "买牌",
    "buy_relic": "买遗物",
    "buy_potion": "买药",
    "remove_card": "删牌",
    "monster": "小怪",
    "elite": "精英",
    "unknown": "问号",
    "rest": "营火",
    "shop": "商店",
    "treasure": "宝箱",
    "select": "选择",
    "confirm": "确认",
    "cancel": "取消",
    "skip": "跳过",
    "take_relic": "拿遗物",
    "open_chest": "开箱",
    "opt_0": "选项0",
    "opt_1": "选项1",
    "opt_2": "选项2",
    "other": "其他",
}


def format_health_report(report: Mapping[str, Any], *, bilingual: bool = True) -> str:
    """Render a concise, terminal-friendly anti-collapse & health report."""
    lines: list[str] = []
    if bilingual:
        lines.append(f"=== Health Report / 健康体检报告: {report['run']} (updates={report['updates']}) ===")
    else:
        lines.append(f"=== Health Report: {report['run']} (updates={report['updates']}) ===")

    # Alerts first
    alerts = report.get("alerts", [])
    if alerts:
        hdr = f"[!] Alerts / 异常告警 ({len(alerts)}):" if bilingual else f"[!] Alerts ({len(alerts)}):"
        lines.append(hdr)
        for a in alerts:
            lines.append(f"  - [{a['severity']}] {a['message']}")
    else:
        lines.append(
            "[OK] No collapse or optimization alerts triggered. / 未触发坍缩或优化异常告警。"
            if bilingual else "[OK] No collapse or optimization alerts triggered."
        )

    # Upstream learner summary
    lr = report.get("learner", {})
    ev = lr.get("ev")
    vstd = lr.get("value_std")
    cf = lr.get("clipfrac")
    kl = lr.get("approx_kl")
    gn = lr.get("grad_norm")
    prefix = "Learner(训练器): " if bilingual else "Learner: "
    lines.append(f"{prefix}EV={ev:.3f}" if ev is not None else f"{prefix}EV=N/A")
    parts = []
    if vstd is not None:
        parts.append(f"V_std={vstd:.4f}")
    if cf is not None:
        parts.append(f"Clip={cf:.4f}")
    if kl is not None:
        parts.append(f"KL={kl:.5f}")
    if gn is not None:
        parts.append(f"GradN={gn:.3f}")
    if parts:
        lines[-1] += " | " + " | ".join(parts)

    # Survival & resource retention
    surv = report.get("survival", {})
    h = report.get("health", {})
    if surv:
        if bilingual:
            s_line = (
                f"Survival/生存 ({surv['episodes']} eps/局, {surv['wins']} wins/通关): "
                f"P10={surv['p10_floor']} P50={surv['p50_floor']} P90={surv['p90_floor']}层 | "
                f"Act2/二幕={surv['act2_rate']*100:.1f}% Act3/三幕={surv['act3_rate']*100:.1f}%"
            )
            if "death_gold_mean" in h:
                s_line += f" | DeathGold/死时金币={h['death_gold_mean']:.0f} DeathPot/死时药水={h['death_potions_mean']:.2f}"
        else:
            s_line = (
                f"Survival ({surv['episodes']} eps, {surv['wins']} wins): "
                f"P10={surv['p10_floor']} P50={surv['p50_floor']} P90={surv['p90_floor']} | "
                f"Act2={surv['act2_rate']*100:.1f}% Act3={surv['act3_rate']*100:.1f}%"
            )
            if "death_gold_mean" in h:
                s_line += f" | DeathGold={h['death_gold_mean']:.0f} DeathPot={h['death_potions_mean']:.2f}"
        lines.append(s_line)
        if surv.get("top_killers"):
            top_k = ", ".join(f"{k}({c})" for k, c in surv["top_killers"][:4])
            lines.append(f"Top Killers/主要死因: {top_k}" if bilingual else f"Top Killers: {top_k}")

    # Decision-kind anti-collapse radar
    overall = h.get("overall", {})
    ev_by_kind = lr.get("ev_by_kind", {})
    if overall:
        lines.append("")
        if bilingual:
            lines.append(f"{'Kind(决策场景)':<18} {'N(样本)':>7} {'NormH(熵)':>9} {'Top1%':>6} {'EV':>6}  Marginal Distribution (动作分布)")
            lines.append("-" * 92)
        else:
            lines.append(f"{'Kind':<12} {'N':>6} {'NormH':>6} {'Top1%':>6} {'EV':>6}  Marginal Distribution")
            lines.append("-" * 78)
        for kind in ("REST", "CARD_REWARD", "SHOP", "MAP", "COMBAT", "EVENT", "TREASURE", "CARD_SELECT"):
            info = overall.get(kind)
            if not info:
                continue
            n = info.get("_n", 0)
            nh = info.get("norm_ent")
            t1 = info.get("top1", 0.0)
            kev = ev_by_kind.get(kind)
            nh_s = f"{nh:.3f}" if nh is not None else "  -  "
            ev_s = f"{kev:.3f}" if kev is not None else "  -  "
            if bilingual:
                kind_lbl = f"{kind}({_KIND_ZH.get(kind, '')})" if kind in _KIND_ZH else kind
                b_str = " ".join(
                    f"{b}({_BUCKET_ZH[b]}):{p*100:.0f}%" if b in _BUCKET_ZH else f"{b}:{p*100:.0f}%"
                    for b, p in list(info.get("buckets", {}).items())[:5]
                )
                lines.append(f"{kind_lbl:<18} {n:>7} {nh_s:>9} {t1*100:>5.1f}% {ev_s:>6}  {b_str}")
            else:
                b_str = " ".join(
                    f"{b}:{p*100:.0f}%"
                    for b, p in list(info.get("buckets", {}).items())[:5]
                )
                lines.append(f"{kind:<12} {n:>6} {nh_s:>6} {t1*100:>5.1f}% {ev_s:>6}  {b_str}")
    else:
        lines.append(
            "(No semantic health telemetry in metrics.jsonl / metrics.jsonl 中无语义健康遥测数据)"
            if bilingual else "(No semantic health telemetry in metrics.jsonl — run was recorded before HealthStats)"
        )

    return "\n".join(lines)
