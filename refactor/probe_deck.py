#!/usr/bin/env python3
"""Offline read-only deckbuilding probe runner for SpireNet checkpoints.

Usage:
    py/.venv/bin/python refactor/probe_deck.py --checkpoint <run_dir_or_ckpt.pt> \\
        --episodes-per-char 10 --device cpu --out probe_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PY_DIR = _REPO_ROOT / "py"
if str(_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_PY_DIR))

from spire.agent57 import Agent57Config, Agent57Schedule
from spire.canonical_rest import CanonicalRestHost
from spire.cycle import CycleBan
from spire.deck_probe import (
    CapturedFrame,
    EpisodeDeck,
    apply_agent57_cond,
    compute_deck_diversity_and_pmi,
    extract_deck_card_ids,
    format_deck_probe_report,
    probe_autocast,
    run_deck_swap_probe,
    run_feature_ablation_probe,
    run_representation_attention_probe,
)
from spire.evalpanel import load_policy_net
from spire.history import PublicHistory
from spire.host import ActionRejected, HostConfig, HostCrashed, HostProcess, HostTimeout, real_host_spec
from spire.proto import ResetCmd
from spire.removal import load_rule
from spire.schema import (
    G,
    Kind,
    RESET_FLAGS_DEFAULT,
    TRUNCATION_REASONS,
    VOCAB_UNK,
    ResetFlag,
    Result,
    TerminalReason,
    reset_flags_for,
)
from spire.synth import FakeHost

DEFAULT_LINEUPS = ("IRONCLAD", "SILENT", "DEFECT", "NECROBINDER", "REGENT", "FOOL")
_CAPTURE_KINDS = {Kind.CARD_REWARD: "CARD_REWARD", Kind.SHOP: "SHOP", Kind.REST: "REST"}


def _resolve_checkpoint(path_str: str) -> Path:
    p = Path(path_str)
    if p.is_file():
        return p
    if p.is_dir():
        ckpt_dir = p / "ckpt" if (p / "ckpt").is_dir() else p
        pts = sorted(ckpt_dir.glob("*.pt"), key=lambda x: x.stat().st_mtime)
        if pts:
            return pts[-1]
    raise FileNotFoundError(f"No checkpoint .pt file found at: {path_str}")


def _card_name_map(tokenizer: Any) -> dict[int, str]:
    vocab = getattr(tokenizer, "vocab", None)
    if vocab is None:
        return {}
    try:
        entries = vocab["card"].entries
        return {i: str(name) for i, name in enumerate(entries)}
    except Exception:
        return {}


def _derive_reset_flags(tokenizer: Any, extra: dict[str, Any]) -> int:
    """Derive inference-safe ResetCmd flags from checkpoint metadata / tokenizer config (never sets HIDDEN)."""
    saved = extra.get("actor_reset_flags")
    flags = int(RESET_FLAGS_DEFAULT if saved is None else saved) & ~int(ResetFlag.HIDDEN)
    tc = tokenizer.config
    if tc.calc:
        flags |= int(ResetFlag.TARGET_PREVIEWS)
    return reset_flags_for(
        tc.forecast,
        base=flags,
        calc=tc.calc,
        map_in_combat=tc.route_summary or bool(flags & ResetFlag.MAP_IN_COMBAT),
        known_draw_positions=tc.known_draw_positions or bool(flags & ResetFlag.KNOWN_DRAW_POSITIONS),
        structured_obs=tc.structured_obs,
        public_inputs_v2=tc.public_inputs_v2,
    )


def _derive_agent57_cond(extra: dict[str, Any], policy_index: int) -> tuple[float, float] | None:
    """Return ``(gamma, beta)`` for ``policy_index`` when checkpoint has Agent57 enabled, else ``None``."""
    a57 = extra.get("agent57")
    if not a57 or not a57.get("enabled"):
        if policy_index != 0:
            raise ValueError("--policy-index requires an Agent57 checkpoint")
        return None
    cfg = Agent57Config(**a57)
    if not 0 <= policy_index < cfg.n_policies:
        raise ValueError(f"--policy-index {policy_index} out of range [0, {cfg.n_policies - 1}] for checkpoint Agent57 config")
    sched = Agent57Schedule(cfg)
    return sched.gamma(policy_index), sched.beta(policy_index)


def _resolve_char_ids(tokenizer: Any, lineups: tuple[str, ...]) -> list[tuple[str, int]]:
    vocab = tokenizer.vocab
    valid_entries = vocab["character"].entries[VOCAB_UNK + 1:]
    out: list[tuple[str, int]] = []
    for lu in lineups:
        if lu not in valid_entries:
            raise ValueError(f"Unknown character lineup {lu!r}; valid entries: {sorted(valid_entries)}")
        out.append((lu, int(vocab.id("character", lu))))
    return out


def _run_rollout_and_capture(
    model: Any,
    tokenizer: Any,
    *,
    lineups: tuple[str, ...],
    episodes_per_char: int,
    ascension: int,
    device: torch.device,
    agent57_cond: tuple[float, float] | None,
    reset_flags: int,
    expected_hashes: tuple[int, int] | None,
    fake_host: bool,
    seed: int,
    canonical_rest: bool = False,
    max_steps_per_ep: int = 2500,
) -> tuple[dict[str, list[CapturedFrame]], list[EpisodeDeck]]:
    frames_by_kind: dict[str, list[CapturedFrame]] = defaultdict(list)
    episode_decks: list[EpisodeDeck] = []

    char_pairs = _resolve_char_ids(tokenizer, lineups)

    gen = torch.Generator(device=device).manual_seed(seed)
    tc = tokenizer.config
    removal = load_rule(tokenizer.vocab, tc.removal_ratings) if tc.removal_rule else None
    if fake_host:
        host: Any = FakeHost(
            vocab=tokenizer.vocab, seed=seed,
            catalog_hash=expected_hashes[1] if expected_hashes else 0,
            expected_hashes=expected_hashes,
        )
    else:
        spec = real_host_spec()
        host = HostProcess(
            HostConfig(
                command=spec.command_with(),
                env=spec.process_env(),
                expected_hashes=expected_hashes,
            )
        )
    if canonical_rest:
        host = CanonicalRestHost(host, smith_option_id=tokenizer.vocab.id("rest_option", "SMITH"))
    ep_idx = 0
    try:
        model.eval()
        with torch.inference_mode():
            for lineup, char_id in char_pairs:
                for _k in range(episodes_per_char):
                    ep_seed = (seed * 100000 + ep_idx) % (1 << 64)
                    cmd = ResetCmd(
                        characters=(char_id,),
                        ascension=ascension,
                        seed=ep_seed,
                        flags=reset_flags,
                    )
                    frame = host.reset_with(cmd)
                    if frame.elided:
                        raise ValueError("RESET returned elided tables without a preceding frame")
                    last_deck = extract_deck_card_ids(frame)
                    episode_frames: list[CapturedFrame] = []
                    overflow = frame.overflow
                    interrupted = False
                    history = PublicHistory(tokenizer.width) if tc.public_history else None
                    cycle = CycleBan(
                        tokenizer.vocab,
                        commit_select=tc.commit_select,
                        commit_removal=tc.commit_removal,
                        removal=removal,
                        mode=tc.rules_mode,
                        mask_dominated_potion_discard=tc.mask_dominated_potion_discard,
                        mask_reward_relic_before_card=tc.mask_reward_relic_before_card,
                    ) if tc.cycle_ban else None
                    steps = 0

                    while frame.is_obs and not overflow and steps < max_steps_per_ep:
                        kind = Kind(frame.kind)
                        deck_ids = extract_deck_card_ids(frame)
                        if deck_ids:
                            last_deck = deck_ids

                        sample = tokenizer.encode(frame)
                        apply_agent57_cond(sample, tokenizer, agent57_cond)
                        if history is not None:
                            sample.history[:] = history.observe(frame)
                        if cycle is not None:
                            cycle.observe(frame, sample)

                        if kind in _CAPTURE_KINDS and frame.n_actions >= 2:
                            episode_frames.append(
                                CapturedFrame(
                                    episode_idx=ep_idx,
                                    lineup=lineup,
                                    act=int(frame.gvals[G.ACT_INDEX]),
                                    floor=int(frame.gvals[G.TOTAL_FLOOR]),
                                    kind=kind,
                                    frame=frame,
                                    deck_size=len(deck_ids),
                                    deck_card_ids=deck_ids,
                                    history=sample.history.copy() if history is not None or cycle is not None else None,
                                )
                            )

                        batch = tokenizer.collate([sample])
                        batch = {key: value.to(device) for key, value in batch.items()}
                        with probe_autocast(device):
                            out = model(batch)
                        logits = out["logits"][0, :sample.n_actions].float()
                        probs = torch.softmax(logits, dim=-1)
                        action = int(torch.multinomial(probs, 1, generator=gen).item())
                        if history is not None:
                            history.record(frame, sample, action)
                        if cycle is not None:
                            cycle.record(frame, action)
                        try:
                            next_frame = host.step(action, step_id=frame.step_id)
                        except (ActionRejected, HostTimeout, HostCrashed):
                            interrupted = True
                            break
                        if next_frame.elided:
                            next_frame.resolve_elided(frame)
                        frame = next_frame
                        raw_episode = host.last_episode if frame.is_terminal else host.episode
                        overflow = frame.overflow or bool(raw_episode and raw_episode.overflow)
                        steps += 1

                    term_reason = int(frame.gvals[G.TERMINAL_REASON]) if frame.is_terminal else int(TerminalReason.NONE)
                    aborted = interrupted or frame.is_error or frame.result == Result.ABORTED
                    truncated = term_reason in TRUNCATION_REASONS or (frame.is_obs and not aborted and not overflow)
                    if not overflow and not aborted:
                        for captured in episode_frames:
                            frames_by_kind[_CAPTURE_KINDS[captured.kind]].append(captured)
                    result = "overflow" if overflow else "aborted" if aborted else "truncated" if truncated else (
                        "win" if frame.result == Result.WIN else "loss"
                    )
                    episode_decks.append(
                        EpisodeDeck(
                            lineup=lineup,
                            act=int(frame.gvals[G.ACT_INDEX]),
                            floor=int(frame.gvals[G.TOTAL_FLOOR]),
                            result=result,
                            card_ids=(extract_deck_card_ids(frame) or last_deck) if not frame.is_error else last_deck,
                            terminal_reason=term_reason,
                            truncated=truncated,
                            aborted=aborted,
                            overflow=overflow,
                        )
                    )
                    ep_idx += 1
    finally:
        host.close()

    return frames_by_kind, episode_decks


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Run 4-dimension deckbuilding probes on a SpireNet checkpoint.")
    ap.add_argument("--checkpoint", required=True, help="Path to checkpoint .pt file or run directory.")
    ap.add_argument("--weights", choices=("ema", "online"), default="ema")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--lineups", nargs="+", default=list(DEFAULT_LINEUPS))
    ap.add_argument("--episodes-per-char", type=int, default=8)
    ap.add_argument("--ascension", type=int, default=0)
    ap.add_argument("--policy-index", type=int, default=0, help="Agent57 policy index (0 = greedy long-horizon).")
    ap.add_argument("--fake-host", action="store_true", help="Use FakeHost for quick smoke testing.")
    ap.add_argument("--canonical-rest", action=argparse.BooleanOptionalAction, default=None,
                    help="Fold SMITH into REST actions (default: native REST unless specified by checkpoint metadata).")
    ap.add_argument("--min-floor-pmi", type=int, default=5, help="Min floor for Probe 3 diversity/PMI.")
    ap.add_argument("--max-pairs", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--out", type=str, default="", help="Optional JSON output path.")
    args = ap.parse_args(argv)

    t0 = time.time()
    ckpt_path = _resolve_checkpoint(args.checkpoint)
    device = torch.device(args.device)
    model, tokenizer, version, extra = load_policy_net(ckpt_path, device=args.device, weights=args.weights)

    agent57_cond = _derive_agent57_cond(extra, args.policy_index)
    reset_flags = _derive_reset_flags(tokenizer, extra)
    expected_hashes = (int(extra["vocab_hash"]), int(extra["catalog_hash"])) if ("vocab_hash" in extra and "catalog_hash" in extra) else None
    canonical_rest = args.canonical_rest
    if canonical_rest is None:
        canonical_rest = bool(extra.get("canonical_rest", False))

    frames_by_kind, episode_decks = _run_rollout_and_capture(
        model,
        tokenizer,
        lineups=tuple(args.lineups),
        episodes_per_char=args.episodes_per_char,
        ascension=args.ascension,
        device=device,
        agent57_cond=agent57_cond,
        reset_flags=reset_flags,
        expected_hashes=expected_hashes,
        fake_host=args.fake_host,
        seed=args.seed,
        canonical_rest=canonical_rest,
    )

    p1 = run_deck_swap_probe(
        model,
        tokenizer,
        frames_by_kind.get("CARD_REWARD", []),
        device=device,
        max_pairs=args.max_pairs,
        include_relics=False,
        agent57_cond=agent57_cond,
        seed=args.seed,
    )
    p1_with_relics = run_deck_swap_probe(
        model,
        tokenizer,
        frames_by_kind.get("CARD_REWARD", []),
        device=device,
        max_pairs=args.max_pairs,
        include_relics=True,
        require_deck_change=True,
        agent57_cond=agent57_cond,
        seed=args.seed,
    )
    p2 = run_feature_ablation_probe(
        model,
        tokenizer,
        frames_by_kind,
        device=device,
        agent57_cond=agent57_cond,
        seed=args.seed,
    )
    p3 = compute_deck_diversity_and_pmi(
        episode_decks,
        min_floor=args.min_floor_pmi,
        card_names=_card_name_map(tokenizer),
    )
    p4 = run_representation_attention_probe(
        model,
        tokenizer,
        frames_by_kind,
        device=device,
        agent57_cond=agent57_cond,
        seed=args.seed,
    )

    report = {
        "meta": {
            "checkpoint": str(ckpt_path),
            "version": version,
            "weights": args.weights,
            "policy_index": args.policy_index,
            "agent57_cond": agent57_cond,
            "reset_flags": reset_flags,
            "seed": args.seed,
            "fake_host": args.fake_host,
            "canonical_rest": canonical_rest,
            "episodes_per_char": args.episodes_per_char,
            "n_episodes": len(episode_decks),
            "captured_frames": {k: len(v) for k, v in frames_by_kind.items()},
            "seconds": round(time.time() - t0, 2),
        },
        "probe1_deck_swap": p1,
        "probe1_deck_and_relic_swap": p1_with_relics,
        "probe2_feature_ablation": p2,
        "probe3_deck_diversity_pmi": p3,
        "probe4_repr_attention": p4,
    }

    print(format_deck_probe_report(report))
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved JSON report to {out_p}")


if __name__ == "__main__":
    main()
