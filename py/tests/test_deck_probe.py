"""Unit, regression, and CLI smoke tests for ``spire.deck_probe`` and ``refactor/probe_deck.py``."""

from __future__ import annotations

import json
import math
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from spire.canonical_rest import CanonicalRestHost
from spire.cycle import CycleBan
from spire.deck_probe import (
    CapturedFrame,
    EpisodeDeck,
    _eval_batch,
    apply_agent57_cond,
    classify_batch_tokens,
    compute_deck_diversity_and_pmi,
    effective_rank,
    extract_deck_card_ids,
    format_deck_probe_report,
    js_divergence,
    mask_frame_features,
    mean_pairwise_cosine,
    normalized_entropy,
    rebuild_frame_payload,
    run_deck_swap_probe,
    run_feature_ablation_probe,
    run_representation_attention_probe,
    swap_frame_deck,
)
from spire.model import ModelConfig, SpireNet
from spire.proto import Frame, ResetCmd, frame_problems, parse_frame
from spire.schema import (
    CALC_N_COLS,
    DATA_OFFSET,
    DIR_OFFSET,
    DIR_STRIDE,
    FORECAST_N_COLS,
    N_COLS,
    N_TABLES,
    PUB_V2_N_COLS,
    WORD,
    ActionCol,
    CardCol,
    CardSelectSub,
    FrameFlag,
    G,
    H,
    ItemZone,
    Kind,
    OptionKind,
    PotionCol,
    RelicCol,
    ResetFlag,
    SeatCol,
    StructRefRole,
    Table,
    TerminalReason,
    VarCol,
    Verb,
    Zone,
)
from spire.synth import FakeHost, FakeHostConfig, FrameBuilder, make_synthetic_vocab
from spire.tokenize import Ent, Tokenizer, TokenizerConfig
from spire.vocab import Vocab


def test_math_helpers() -> None:
    p = np.array([0.8, 0.2])
    q = np.array([0.2, 0.8])
    assert js_divergence(p, p) == 0.0
    js = js_divergence(p, q)
    assert 0.0 < js <= math.log(2.0) + 1e-9

    assert normalized_entropy(np.array([1.0, 0.0]), 2) == 0.0
    assert abs(normalized_entropy(np.array([0.5, 0.5]), 2) - 1.0) < 1e-6

    # Single non-zero vector -> effective rank == 1.0, mean_cosine == None
    one_vec = np.array([[1.0, 2.0, 3.0]], dtype=np.float64)
    assert abs(effective_rank(one_vec) - 1.0) < 1e-6
    assert mean_pairwise_cosine(one_vec) is None

    # Rank-1 matrix -> effective rank == 1.0
    rank1 = np.ones((6, 4), dtype=np.float64)
    assert abs(effective_rank(rank1) - 1.0) < 1e-6

    # Identity matrix -> effective rank == N
    eye = np.eye(4, dtype=np.float64)
    assert abs(effective_rank(eye) - 4.0) < 1e-6
    assert abs(float(mean_pairwise_cosine(eye) or 0.0)) < 1e-6
    assert abs(float(mean_pairwise_cosine(rank1) or 0.0) - 1.0) < 1e-6


def test_deck_diversity_and_pmi_synergy_and_sparse_zero_co() -> None:
    # 20 episodes with clear synergy (10,11) & (20,21), plus 80 background episodes
    # and two sparse cards (90, 91) that appear 3 times each with ZERO co-occurrence
    episodes: list[EpisodeDeck] = []
    for i in range(10):
        episodes.append(EpisodeDeck("IRONCLAD", 1, 20, "win", (1, 10, 11, 100 + i)))
    for i in range(10):
        episodes.append(EpisodeDeck("IRONCLAD", 1, 20, "win", (1, 20, 21, 200 + i)))
    for i in range(80):
        extra = (90,) if i < 3 else ((91,) if i < 6 else ())
        episodes.append(EpisodeDeck("IRONCLAD", 1, 15, "loss", (1, 300 + i) + extra))

    res = compute_deck_diversity_and_pmi(
        episodes,
        min_floor=10,
        min_card_count=3,
        top_k=10,
        card_names={10: "STR_A", 11: "STR_B", 20: "BLK_A", 21: "BLK_B", 90: "SPARSE_A", 91: "SPARSE_B"},
    )
    ic = res["by_lineup"]["IRONCLAD"]
    assert ic["n_episodes"] == 100
    assert ic["mean_jaccard_dist"] > 0.5
    assert ic["deck_effective_rank"] > 2.0

    pos_pairs = {(x["a"], x["b"]) for x in ic["top_positive_assoc"]}
    assert ("STR_A", "STR_B") in pos_pairs
    assert ("BLK_A", "BLK_B") in pos_pairs
    # Zero co-occurrence sparse pair MUST NOT appear in positive associations
    assert ("SPARSE_A", "SPARSE_B") not in pos_pairs
    assert ("SPARSE_B", "SPARSE_A") not in pos_pairs


def _collect_fake_frames(n_episodes: int = 8) -> tuple[Vocab, Tokenizer, dict[str, list[CapturedFrame]]]:
    vocab = Vocab(make_synthetic_vocab())
    tok = Tokenizer(vocab)
    host = FakeHost(seed=42, config=FakeHostConfig())
    frames_by_kind: dict[str, list[CapturedFrame]] = {"CARD_REWARD": [], "SHOP": [], "REST": []}
    try:
        for ep in range(n_episodes):
            f = host.reset_with(ResetCmd(characters=(vocab.id("character", "IRONCLAD"),), ascension=0, seed=100 + ep))
            for _ in range(80):
                if f.is_terminal or f.is_error:
                    break
                k = Kind(f.kind)
                if k in (Kind.CARD_REWARD, Kind.SHOP, Kind.REST) and f.n_actions >= 2:
                    d = extract_deck_card_ids(f)
                    frames_by_kind[k.name].append(
                        CapturedFrame(ep, "IRONCLAD", 0, 5, k, f, len(d), d)
                    )
                f = host.step(0, step_id=f.step_id)
    finally:
        host.close()
    return vocab, tok, frames_by_kind


def _action_card_targets(frame) -> list[tuple[int, int] | None]:
    actions = frame.table(Table.ACTIONS)
    cards = frame.table(Table.CARDS)
    out: list[tuple[int, int] | None] = []
    for row in actions:
        if int(row[ActionCol.SRC_TABLE]) == int(Table.CARDS):
            r = int(row[ActionCol.SRC_ROW])
            assert 0 <= r < cards.shape[0], f"out-of-bounds SRC_ROW {r} for {cards.shape[0]} cards"
            out.append((int(cards[r, CardCol.ZONE]), int(cards[r, CardCol.CARD_ID])))
        else:
            out.append(None)
    return out


def test_self_swap_preserves_action_semantics_and_model_outputs() -> None:
    _, tok, frames_by_kind = _collect_fake_frames(n_episodes=6)
    cr = frames_by_kind["CARD_REWARD"]
    assert len(cr) >= 2

    orig = cr[0].frame
    self_swapped = swap_frame_deck(orig, orig, include_relics=True)
    for transformed in (self_swapped, mask_frame_features(orig, mask_deck=True),
                        mask_frame_features(orig, mask_relics=True)):
        assert not frame_problems(parse_frame(transformed.payload, verify_hashes=True))

    # Every action pointing to CARDS must resolve to the exact same (ZONE, CARD_ID)
    assert _action_card_targets(orig) == _action_card_targets(self_swapped)

    cfg = ModelConfig(d_model=32, n_heads=2, n_layers=2, d_ff=64, d_cond=32)
    model = SpireNet(tok.layout, cfg, catalog=None).eval()
    with torch.inference_mode():
        b0 = tok.collate([tok.encode(orig)])
        b1 = tok.collate([tok.encode(self_swapped)])
        out0 = model(b0)
        out1 = model(b1)
        assert torch.allclose(out0["logits"], out1["logits"], atol=1e-4)
        assert torch.allclose(out0["value"], out1["value"], atol=1e-4)


def test_mask_and_all_probes_preserve_train_mode_and_exact_token_labels() -> None:
    _, tok, frames_by_kind = _collect_fake_frames(n_episodes=8)
    cr = frames_by_kind["CARD_REWARD"]
    assert len(cr) >= 2

    # Mask deck & verify action card targets remain in-bounds
    masked_d = mask_frame_features(cr[0].frame, mask_deck=True)
    assert extract_deck_card_ids(masked_d) == ()
    assert int(masked_d.table(Table.SEATS)[0, SeatCol.DECK_COUNT]) == 0
    assert _action_card_targets(cr[0].frame) == _action_card_targets(masked_d)

    masked_r = mask_frame_features(cr[0].frame, mask_relics=True)
    relics = masked_r.table(Table.RELICS)
    assert not any(int(r[RelicCol.ZONE]) == int(ItemZone.OWNED) for r in relics)

    # Exact token classification check: token 0 = GLOBAL_SEAT, token 1 = OTHER (DECISION), token 2 = GLOBAL_SEAT (SEAT)
    batch = tok.collate([tok.encode(cr[0].frame)])
    labels = classify_batch_tokens(batch, tok)[0]
    assert labels[0] == "GLOBAL_SEAT"
    assert labels[1] == "OTHER"
    assert labels[2] == "GLOBAL_SEAT"
    n_deck_rows = int((cr[0].frame.table(Table.CARDS)[:, CardCol.ZONE] == int(Zone.DECK)).sum())
    assert labels.count("DECK") == n_deck_rows

    # Verify probes preserve model.training == True
    cfg = ModelConfig(d_model=32, n_heads=2, n_layers=2, d_ff=64, d_cond=32)
    model = SpireNet(tok.layout, cfg, catalog=None).train()
    assert model.training is True
    device = torch.device("cpu")

    p1 = run_deck_swap_probe(model, tok, cr, device=device, max_pairs=16, seed=1)
    assert model.training is True
    assert p1["n_pairs"] >= 1
    assert 0.0 <= p1["overall"]["flip_rate"] <= 1.0

    p2 = run_feature_ablation_probe(model, tok, frames_by_kind, device=device, max_per_kind=16, seed=1)
    assert model.training is True
    assert p2["CARD_REWARD"]["n"] >= 1

    p4 = run_representation_attention_probe(model, tok, frames_by_kind, device=device, max_per_kind=16, seed=1)
    assert model.training is True
    assert p4["by_kind"]["CARD_REWARD"]["n"] >= 1
    assert abs(sum(p4["by_kind"]["CARD_REWARD"]["attn_share"].values()) - 1.0) < 1e-2
    assert abs(sum(p4["by_kind"]["CARD_REWARD"]["token_share"].values()) - 1.0) < 1e-2

    report = {
        "meta": {"checkpoint": "synthetic", "version": 0, "policy_index": 0},
        "probe1_deck_swap": p1,
        "probe1_deck_and_relic_swap": p1,
        "probe2_feature_ablation": p2,
        "probe3_deck_diversity_pmi": {"min_floor": 1, "n_episodes": 0, "n_truncated": 0, "n_aborted": 0, "by_lineup": {}},
        "probe4_repr_attention": p4,
    }
    text = format_deck_probe_report(report)
    assert "[Probe 1a]" in text and "[Probe 1b]" in text and "[Probe 4]" in text


def test_cli_smoke_with_temp_checkpoint(tmp_path: Path) -> None:
    vocab = Vocab(make_synthetic_vocab())
    tok_cfg = TokenizerConfig()
    tok = Tokenizer(vocab, tok_cfg)
    model_cfg = ModelConfig(d_model=32, n_heads=2, n_layers=2, d_ff=64, d_cond=32)
    model = SpireNet(tok.layout, model_cfg, catalog=None).eval()

    ckpt_path = tmp_path / "test_ckpt.pt"
    out_path = tmp_path / "probe_out.json"
    torch.save(
        {
            "model": model.state_dict(),
            "ema": model.state_dict(),
            "counters": {"version": 1},
            "extra": {
                "vocab": "synthetic",
                "vocab_hash": vocab.hash,
                "catalog": "none",
                "catalog_hash": 0,
                "tokenizer": asdict(tok_cfg),
                "model_config": asdict(model_cfg),
            },
        },
        ckpt_path,
    )

    refactor_dir = str(Path(__file__).resolve().parents[2] / "refactor")
    if refactor_dir not in sys.path:
        sys.path.insert(0, refactor_dir)
    import probe_deck  # type: ignore[import-not-found]

    probe_deck.main([
        "--checkpoint", str(ckpt_path),
        "--device", "cpu",
        "--fake-host",
        "--lineups", "IRONCLAD",
        "--episodes-per-char", "3",
        "--min-floor-pmi", "1",
        "--out", str(out_path),
    ])
    assert out_path.is_file()
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["meta"]["n_episodes"] == 3
    assert "probe1_deck_swap" in data and "probe4_repr_attention" in data


def _elide_table(frame: Frame, table: Table) -> Frame:
    words = frame.words.copy()
    start = frame.offsets[table]
    n_words = frame.rows[table] * N_COLS[table]
    directory = words[DIR_OFFSET // WORD:DATA_OFFSET // WORD].reshape(N_TABLES, DIR_STRIDE)
    directory[table, [1, 3]] = [-1, 0]
    directory[table + 1:, 3] -= n_words * WORD
    for off in (frame.fc_off, *(frame.cc_off or ()), frame.sr_off, *(frame.pub_off or ()), frame.hd_off):
        if off >= 0:
            words[off - 2] -= n_words * WORD
    words[H.FLAGS] |= int(FrameFlag.ELIDED)
    words[H.FRAME_BYTES] -= n_words * WORD
    return parse_frame(np.concatenate((words[:start], words[start + n_words:])).tobytes(), verify_hashes=True)


@pytest.mark.parametrize("pub_tables", (4, 6))
def test_materialized_elided_frame_rebases_interleaved_trailers(pub_tables: int) -> None:
    b = FrameBuilder()
    b.glob[G.N_SEATS] = 1
    b.glob[G.KIND] = Kind.CARD_REWARD
    b.add(Table.SEATS, seat=0, deck_count=1)
    b.add(Table.CARDS, zone=Zone.DECK, seat=0, card_id=2, count=1)
    b.add(Table.CARDS, zone=Zone.OFFER, seat=0, card_id=3, count=1, pos=0)
    b.add(Table.RELICS, zone=ItemZone.OWNED, seat=0, relic_id=2, pos=0)
    b.add(Table.MAP_NODES, row=0, col=0)
    b.add(Table.ACTIONS, verb=Verb.PICK_OFFER_CARD, seat=0, src_table=Table.CARDS, src_row=1)
    b.forecast = np.empty((0, FORECAST_N_COLS), np.int32)
    b.calc = tuple(np.empty((0, width), np.int32) for width in CALC_N_COLS)
    b.struct_refs = np.array([[Table.RELICS, 0, StructRefRole.RELIC_STORED_CARD, 3, 0, 0, 1]], np.int32)
    b.pub_v2 = tuple(np.empty((0, width), np.int32) for width in PUB_V2_N_COLS[:pub_tables])
    b.hdraw = np.empty((0, 3), np.int32)
    original = parse_frame(b.build(), verify_hashes=True)
    elided = _elide_table(original, Table.MAP_NODES)
    with pytest.raises(ValueError, match="elided"):
        rebuild_frame_payload(elided, {})
    elided.resolve_elided(original)
    materialized = rebuild_frame_payload(elided, {})
    assert materialized.payload == original.payload
    assert not materialized.flags & FrameFlag.ELIDED

    masked = mask_frame_features(elided, mask_deck=True, mask_relics=True)
    assert not frame_problems(parse_frame(masked.payload, verify_hashes=True))
    assert masked.pub_rows == original.pub_rows and masked.cc_rows == original.cc_rows
    assert masked.sr_rows == 0 and masked.hd_rows == 0
    assert _action_card_targets(masked) == _action_card_targets(original)


def test_canonical_rest_serializes_previews_and_executes_the_scored_action() -> None:
    def build(step: int, kind: Kind) -> Frame:
        b = FrameBuilder()
        b.step_id = step
        b.glob[G.N_SEATS] = 1
        b.glob[G.KIND] = kind
        b.add(Table.SEATS, seat=0, deck_count=1)
        b.add(Table.CARDS, zone=Zone.DECK, seat=0, card_id=2, count=1, pos=-1)
        if kind == Kind.REST:
            for i, key in enumerate((7, 12)):
                b.add(Table.OPTIONS, kind=OptionKind.REST_OPTION, seat=0, pos=i, key_id=key)
                b.add(Table.ACTIONS, verb=Verb.CHOOSE_OPTION, seat=0, src_table=Table.OPTIONS, src_row=i)
            b.attach_vars(Table.OPTIONS, 0, [[Table.OPTIONS, 0, -1, 1, 8, 8, 0, 0]])
        elif kind == Kind.CARD_SELECT:
            b.flags = int(FrameFlag.UPGRADE_PREVIEW)
            b.glob[G.KIND_SUB] = CardSelectSub.DECK_UPGRADE
            b.add(Table.CARDS, zone=Zone.CHOICE, seat=0, card_id=2, count=1, pos=0, link_row=0)
            b.add(Table.CARDS, zone=Zone.PREVIEW, seat=0, card_id=2, count=1, pos=0, link_row=1, upgrade_level=1)
            b.attach_vars(Table.CARDS, 2, [[Table.CARDS, 2, -1, 1, 9, 9, 0, 0]])
            b.add(Table.ACTIONS, verb=Verb.SELECT_CARD, seat=0, src_table=Table.CARDS, src_row=1)
            b.add(Table.ACTIONS, verb=Verb.CANCEL, seat=0)
        else:
            b.add(Table.ACTIONS, verb=Verb.PROCEED, seat=0)
        b.add(Table.MAP_NODES, row=0, col=0)
        return parse_frame(b.build(), verify_hashes=True)

    script = [(1, 0, Kind.CARD_SELECT), (1, 1, Kind.REST), (1, 2, Kind.CARD_SELECT), (0, 3, Kind.MAP)]

    class ScriptedHost:
        def reset_with(self, cmd: ResetCmd) -> Frame:
            return build(0, Kind.REST)

        def step(self, action: int, *, step_id: int | None = None) -> Frame:
            expected_action, previous_step, kind = script.pop(0)
            assert action == expected_action and step_id in (None, previous_step)
            return _elide_table(build(previous_step + 1, kind), Table.MAP_NODES)

    host = CanonicalRestHost(ScriptedHost())
    frame = host.reset_with(ResetCmd((2,)))
    assert frame.kind == Kind.REST and frame.step_id == 2 and frame.n_actions == 2
    assert not frame_problems(parse_frame(frame.payload, verify_hashes=True))
    assert frame.table(Table.CARDS)[2, CardCol.VAR_OFF] == 0
    assert frame.table(Table.VARS)[0, VarCol.OWNER_ROW] == 2
    tokenized = Tokenizer(Vocab(make_synthetic_vocab())).encode(frame)
    assert tokenized.n_actions == frame.n_actions
    action = int(np.flatnonzero(frame.actions[:, ActionCol.VERB] == Verb.SELECT_CARD).item())
    assert host.step(action, step_id=frame.step_id).kind == Kind.MAP
    assert not script


@pytest.mark.parametrize("pool_children", (False, True))
def test_attention_bfloat16_and_offered_potion_labels(pool_children: bool) -> None:
    b = FrameBuilder()
    b.glob[G.N_SEATS] = 1
    b.glob[G.KIND] = Kind.SHOP
    b.add(Table.SEATS, seat=0, deck_count=1)
    b.add(Table.CARDS, seat=0, zone=Zone.DECK, card_id=2, count=1, pos=-1)
    b.add(Table.POTIONS, seat=0, zone=ItemZone.OFFER, potion_id=2, slot=0)
    b.add(Table.ACTIONS, seat=0, verb=Verb.PROCEED)
    shop = parse_frame(b.build())
    b.add(Table.CARDS, seat=0, zone=Zone.OFFER, card_id=3, count=1, pos=0)
    longer_shop = parse_frame(b.build())

    tok = Tokenizer(Vocab(make_synthetic_vocab()), TokenizerConfig(pool_children=pool_children))
    batch = tok.collate([tok.encode(shop), tok.encode(longer_shop)])
    labels = classify_batch_tokens(batch, tok)
    width = batch["tok_mask"].shape[1]
    zone_slot = tok.layout.slot(Ent.POTION, PotionCol.ZONE)
    potion_dest = batch["dest"][(batch["types"] == Ent.POTION) & (batch["raw"][:, zone_slot] == ItemZone.OFFER)]
    assert len(potion_dest) == 2
    assert all(labels[int(d) // width][int(d) % width] == "CANDIDATE" for d in potion_dest)

    model = SpireNet(tok.layout, ModelConfig(d_model=32, n_heads=2, n_layers=1, d_ff=64, d_cond=32))
    frames = [CapturedFrame(i, "IRONCLAD", 0, 5, Kind.SHOP, frame, 1, (2,))
              for i, frame in enumerate((shop, longer_shop))]
    audit = run_representation_attention_probe(model, tok, {"SHOP": frames},
                                               device=torch.device("cpu"), autocast_enabled=True)
    assert audit["forward_dtype"] == "torch.bfloat16"
    assert audit["by_kind"]["SHOP"]["n"] == 2
    assert sum(audit["by_kind"]["SHOP"]["attn_share"].values()) == pytest.approx(1, abs=5e-4)


def test_capture_conditions_reach_probe_inference(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "refactor"))
    import probe_deck

    vocab = Vocab(make_synthetic_vocab())
    tok = Tokenizer(vocab, TokenizerConfig(cycle_ban=True, commit_removal=True))
    cond = probe_deck._derive_agent57_cond({"agent57": {"enabled": True}}, 7)
    b = FrameBuilder()
    b.glob[G.N_SEATS] = 1
    b.glob[G.KIND] = Kind.CARD_SELECT
    b.glob[G.KIND_SUB] = CardSelectSub.DECK_REMOVAL
    b.add(Table.SEATS, seat=0)
    b.add(Table.ACTIONS, seat=0, verb=Verb.CONFIRM_SELECTION)
    b.add(Table.ACTIONS, seat=0, verb=Verb.CANCEL)
    f = parse_frame(b.build())

    sample = tok.encode(f)
    apply_agent57_cond(sample, tok, cond)
    assert sample.raw[0, [tok.a57_gamma_slot, tok.a57_beta_slot]].tolist() == [30, 30]
    CycleBan(vocab, commit_removal=True).observe(f, sample)
    assert sample.history[-6:].tolist() == [2, 0, 0, 0, 0, 0]
    model = SpireNet(tok.layout, ModelConfig(d_model=32, n_heads=2, n_layers=1, d_ff=64, d_cond=32))
    probs, _, _, _ = _eval_batch(model, tok, [f], device=torch.device("cpu"),
                                 agent57_cond=cond, histories=[sample.history])
    assert probs[0].tolist() == [1.0, 0.0]


def test_pairing_uses_changed_features_and_exact_deck_sizes() -> None:
    _, tok, grouped = _collect_fake_frames(n_episodes=2)
    original = grouped["CARD_REWARD"][0]
    same_payload = replace(original, episode_idx=original.episode_idx + 1)
    cards = original.frame.table(Table.CARDS).copy()
    row = np.flatnonzero(cards[:, CardCol.ZONE] == Zone.DECK)[0]
    cards[row, CardCol.UPGRADE_LEVEL] += 1
    upgraded = replace(same_payload, frame=rebuild_frame_payload(original.frame, {Table.CARDS: cards}))
    model = SpireNet(tok.layout, ModelConfig(d_model=32, n_heads=2, n_layers=1, d_ff=64, d_cond=32))
    device = torch.device("cpu")
    assert run_deck_swap_probe(model, tok, [original, same_payload], device=device, include_relics=True)["n_pairs"] == 0
    assert run_deck_swap_probe(model, tok, [original, replace(upgraded, episode_idx=original.episode_idx)],
                               device=device)["n_pairs"] == 0
    report = run_deck_swap_probe(model, tok, [original, upgraded], device=device)
    assert report["n_pairs"] == report["overall"]["same_size_n"] == 2


def test_cli_flags_and_probe_terminal_accounting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "refactor"))
    import probe_deck

    vocab = Vocab(make_synthetic_vocab())
    extended = Tokenizer(vocab, TokenizerConfig(forecast=True, calc=True, structured_obs=True, public_inputs_v2=True))
    wanted = ResetFlag.FORECAST | ResetFlag.CALC | ResetFlag.STRUCTURED_REFS | ResetFlag.PUBLIC_INPUTS_V2
    assert probe_deck._derive_reset_flags(extended, {}) & wanted == wanted
    flags = probe_deck._derive_reset_flags(extended, {"actor_reset_flags": int(ResetFlag.HIDDEN | ResetFlag.ELIDE_UNCHANGED)})
    assert flags & wanted == wanted and flags & ResetFlag.ELIDE_UNCHANGED and not flags & ResetFlag.HIDDEN
    with pytest.raises(ValueError, match="Unknown character"):
        probe_deck._resolve_char_ids(extended, ("<UNK>",))

    monkeypatch.setattr(probe_deck, "FakeHost", lambda **kwargs: FakeHost(
        config=FakeHostConfig(mean_decisions=15, turn_cap_prob=1, abort_prob=0), **kwargs))
    tokenizer = Tokenizer(vocab)
    model = SpireNet(tokenizer.layout, ModelConfig(d_model=32, n_heads=2, n_layers=1, d_ff=64, d_cond=32))
    _, episodes = probe_deck._run_rollout_and_capture(
        model, tokenizer, lineups=("IRONCLAD",), episodes_per_char=1, ascension=0, device=torch.device("cpu"),
        agent57_cond=None, reset_flags=0, expected_hashes=(vocab.hash, 0), fake_host=True, seed=1,
    )
    assert episodes[0].terminal_reason == TerminalReason.COMBAT_TURN_CAP
    assert episodes[0].truncated and episodes[0].result == "truncated"
    exclusions = [*episodes, replace(episodes[0], truncated=False, terminal_reason=TerminalReason.OTHER_TRUNCATION),
                  EpisodeDeck("IRONCLAD", 0, 7, "win", (2,), overflow=True)]
    stats = compute_deck_diversity_and_pmi(exclusions, min_floor=0)
    assert (stats["n_episodes"], stats["n_truncated"], stats["n_overflow"]) == (0, 2, 1)
