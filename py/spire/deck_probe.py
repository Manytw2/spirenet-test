"""Deckbuilding & representation probe suite for SpireNet.

Prior-free, read-only diagnostic probes that inspect whether a trained policy/value
network genuinely performs context-dependent deckbuilding rather than memorizing a
static card tier list or simple floor/HP heuristics.

Four probe dimensions (all executed under ``torch.inference_mode()`` with caller's
``model.training`` state preserved via ``try/finally``):
1. **Counterfactual Deck Swap** (``run_deck_swap_probe``):
   Keep ``CARD_REWARD`` candidates + global/HP/floor/gold fixed, swap the owned
   ``Zone.DECK`` cards (and optionally ``ItemZone.OWNED`` relics) with another
   same-lineup, same-act episode (strictly cross-episode). Measures Top-1 Flip Rate,
   JS divergence, Critic ``V_ext`` shift, high-confidence Flip Rate, and exact
   same-deck-size Flip Rate.
2. **Feature Ablation** (``run_feature_ablation_probe``):
   Mask out ``Zone.DECK`` cards or ``ItemZone.OWNED`` relics across ``CARD_REWARD``,
   ``SHOP``, and ``REST`` screens while remapping all table row references cleanly.
3. **Prior-Free Deck Synergy & Diversity** (``compute_deck_diversity_and_pmi``):
   From completed natural-terminal episodes, computes pairwise Jaccard distance,
   SVD Effective Rank of the deck-count matrix, and 2x2 Laplace-smoothed pairwise
   PMI (top positive & negative co-occurrence associations).
4. **Representation & Attention Audit** (``run_representation_attention_probe``):
   Classifies every token directly from ``batch["dest"]`` / ``batch["types"]`` /
   ``batch["raw"]``, hooks ``model.blocks[-1].qkv`` + mask to recompute FP32
   reference attention weights (BF16-safe), and reports per-bucket attention share,
   token share, plus Effective Rank and mean cosine similarity of pooled ``DECK``
   token representations.
"""

from __future__ import annotations

import contextlib
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from .model import SpireNet
from .proto import Frame, card_content_key, fnv1a32, parse_frame
from .schema import (
    ActionCol,
    CALC_TABLES,
    CardCol,
    CreatureCol,
    DATA_OFFSET,
    DIR_OFFSET,
    DIR_STRIDE,
    DYNAMIC_POINTERS,
    FORECAST_TABLE,
    FrameFlag,
    H,
    HDRAW_TABLE,
    HDrawCol,
    ItemZone,
    Kind,
    N_COLS,
    N_TABLES,
    PotionCol,
    PUB_CARD_META_TABLE,
    PUB_CARD_ROW_EXTRA_TABLE,
    PUB_V2_TABLES,
    PubCardMetaCol,
    PubCardRowExtraCol,
    RelicCol,
    SLICES,
    STRUCT_REF_TABLE,
    SeatCol,
    StructRefCol,
    Table,
    TerminalReason,
    TRUNCATION_REASONS,
    VarCol,
    WORD,
    Zone,
)
from .tokenize import Ent, Sample, Tokenizer

I32 = NDArray[np.int32]

_DIR_WORD0 = DIR_OFFSET // WORD
_DIR_WORD1 = _DIR_WORD0 + N_TABLES * DIR_STRIDE
_DATA_WORD0 = DATA_OFFSET // WORD


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class CapturedFrame:
    """A single decision frame captured during rollout for offline probing."""

    episode_idx: int
    lineup: str
    act: int
    floor: int
    kind: Kind
    frame: Frame
    deck_size: int
    deck_card_ids: tuple[int, ...]
    history: NDArray[np.int16] | None = None


@dataclass
class EpisodeDeck:
    """Final deck summary of a completed episode."""

    lineup: str
    act: int
    floor: int
    result: str
    card_ids: tuple[int, ...]
    terminal_reason: int = 0
    truncated: bool = False
    aborted: bool = False
    overflow: bool = False


# ---------------------------------------------------------------------------
# Helpers: preserve caller's model.training state
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def _preserve_eval_mode(model: torch.nn.Module) -> Iterator[None]:
    """Switch ``model`` to eval mode for the block and restore every submodule's mode on exit."""
    states = [(m, m.training) for m in model.modules()]
    model.eval()
    try:
        yield
    finally:
        for m, was_training in states:
            m.train(was_training)


# ---------------------------------------------------------------------------
# Pure math / statistics helpers
# ---------------------------------------------------------------------------

def js_divergence(p: NDArray[np.floating] | Tensor, q: NDArray[np.floating] | Tensor) -> float:
    """Jensen-Shannon divergence (nats, bounded in ``[0, ln(2)]``)."""
    pa = np.asarray(p.detach().float().cpu().numpy() if isinstance(p, Tensor) else p, dtype=np.float64)
    qa = np.asarray(q.detach().float().cpu().numpy() if isinstance(q, Tensor) else q, dtype=np.float64)
    pa = np.clip(pa, 0.0, 1.0)
    qa = np.clip(qa, 0.0, 1.0)
    ps, qs = float(pa.sum()), float(qa.sum())
    if ps <= 0.0 or qs <= 0.0:
        return 0.0
    pa /= ps
    qa /= qs
    m = 0.5 * (pa + qa)
    kl_pm = float(np.sum(np.where(pa > 0.0, pa * np.log(np.maximum(pa, 1e-30) / np.maximum(m, 1e-30)), 0.0)))
    kl_qm = float(np.sum(np.where(qa > 0.0, qa * np.log(np.maximum(qa, 1e-30) / np.maximum(m, 1e-30)), 0.0)))
    return max(0.0, 0.5 * (kl_pm + kl_qm))


def normalized_entropy(probs: NDArray[np.floating], n_legal: int) -> float:
    """Normalized Shannon entropy ``H(p) / ln(n_legal)`` in ``[0, 1]``."""
    if n_legal <= 1:
        return 0.0
    pa = np.asarray(probs, dtype=np.float64)
    pa = pa[pa > 0.0]
    if pa.size == 0:
        return 0.0
    h = float(-np.sum(pa * np.log(pa)))
    return max(0.0, min(1.0, h / math.log(float(n_legal))))


def effective_rank(matrix: NDArray[np.floating]) -> float:
    """Roy & Vetterli (2007) effective rank ``exp(H(s / sum(s)))`` of singular values."""
    mat = np.asarray(matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] == 0:
        return 0.0
    s = np.linalg.svd(mat, compute_uv=False)
    s = s[s > 1e-12]
    if s.size == 0:
        return 0.0
    if s.size == 1:
        return 1.0
    p = s / float(np.sum(s))
    h = float(-np.sum(p * np.log(p)))
    return float(math.exp(h))


def mean_pairwise_cosine(matrix: NDArray[np.floating]) -> float | None:
    """Mean off-diagonal cosine similarity of row vectors in ``matrix``, or ``None`` if < 2 valid rows."""
    mat = np.asarray(matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] < 2:
        return None
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-12
    if int(valid.sum()) < 2:
        return None
    u = mat[valid] / norms[valid]
    sim = u @ u.T
    n = sim.shape[0]
    off_sum = float(sim.sum() - np.trace(sim))
    return off_sum / float(n * (n - 1))


# ---------------------------------------------------------------------------
# Frame-level counterfactual manipulation (exact trailer & pointer remapping)
# ---------------------------------------------------------------------------

def extract_deck_card_ids(frame: Frame, seat: int = 0) -> tuple[int, ...]:
    """Extract sorted tuple of owned ``Zone.DECK`` card IDs (expanded by ``COUNT``)."""
    cards = frame.table(Table.CARDS)
    if cards.shape[0] == 0:
        return ()
    out: list[int] = []
    for row in cards:
        if int(row[CardCol.ZONE]) == int(Zone.DECK) and int(row[CardCol.SEAT]) == seat:
            cid = int(row[CardCol.CARD_ID])
            cnt = max(1, int(row[CardCol.COUNT]))
            out.extend([cid] * cnt)
    out.sort()
    return tuple(out)


def _trailer_tables(frame: Frame) -> Iterator[tuple[int, I32]]:
    """Yield the parsed trailers in the protocol's interleaved directory/data order."""
    if frame.forecast is not None:
        yield FORECAST_TABLE, frame.forecast
    if frame.cc_rows is not None:
        for k, table in enumerate(CALC_TABLES):
            yield table, frame.calc_table(k)
    if frame.struct_refs is not None:
        yield STRUCT_REF_TABLE, frame.struct_refs
    if frame.pub_rows is not None:
        for k, table in enumerate(PUB_V2_TABLES[:len(frame.pub_rows)]):
            yield table, frame.pub_v2_table(k)
    if frame.hdraw is not None:
        yield HDRAW_TABLE, frame.hdraw


def _table_hash(data: I32) -> np.int32:
    return np.uint32(fnv1a32(data.view(np.uint8))).view(np.int32)


def rebuild_frame_payload(
    frame: Frame,
    overrides: Mapping[int, I32],
    *,
    trailer_overrides: Mapping[tuple[int, int], I32] | None = None,
    flags: int | None = None,
) -> Frame:
    """Serialize logical tables in a self-contained frame after resolving any elision.

    Trailer overrides use (table id, column count) because STRUCT_REF and HDRAW
    share a table id. Only trailers present on the input frame can be replaced.
    """
    prefix = frame.words[:_DATA_WORD0].copy()
    directory = prefix[_DIR_WORD0:_DIR_WORD1].reshape(N_TABLES, DIR_STRIDE)
    chunks: list[I32] = [prefix]
    offset = DATA_OFFSET

    for table, cols in enumerate(N_COLS):
        rows = overrides[table] if table in overrides else frame.table(table)
        data = np.ascontiguousarray(rows, dtype="<i4").ravel()
        directory[table] = (table, len(rows), cols, offset, _table_hash(data))
        chunks.append(data)
        offset += data.nbytes

    for table, rows in _trailer_tables(frame):
        cols = rows.shape[1]
        if trailer_overrides is not None:
            rows = trailer_overrides.get((table, cols), rows)
        data = np.ascontiguousarray(rows, dtype="<i4").ravel()
        offset += DIR_STRIDE * WORD
        chunks.append(np.array((table, len(rows), cols, offset, _table_hash(data)), dtype="<i4"))
        chunks.append(data)
        offset += data.nbytes

    prefix[H.FRAME_BYTES] = offset
    prefix[H.N_ACTIONS] = directory[Table.ACTIONS, 1]
    prefix[H.FLAGS] = (frame.flags if flags is None else flags) & ~int(FrameFlag.ELIDED)
    return parse_frame(np.concatenate(chunks).tobytes())


def _feature_indices(rows: I32, zone_col: int, zone: int, seat_col: int, seat: int) -> list[int]:
    return np.flatnonzero((rows[:, zone_col] == zone) & (rows[:, seat_col] == seat)).tolist()


def _replace_entity_rows(
    frame: Frame, donor: Frame | None, table: Table, zone_col: int, zone: int, seat_col: int, seat: int,
) -> tuple[I32, list[tuple[Frame, int]]]:
    rows = frame.table(table)
    selected = _feature_indices(rows, zone_col, zone, seat_col, seat)
    selected_set = set(selected)
    kept = [(frame, i) for i in range(len(rows)) if i not in selected_set]
    incoming = [] if donor is None else [
        (donor, i) for i in _feature_indices(donor.table(table), zone_col, zone, seat_col, seat)
    ]
    # Retain the relative order of all recipient rows, including every offered card.
    if selected:
        insertion = selected[0]
    elif table == Table.CARDS:
        following = np.flatnonzero(rows[:, zone_col] > int(Zone.DECK))
        insertion = int(following[0]) if following.size else len(rows)
    else:
        following = np.flatnonzero(rows[:, zone_col] == int(ItemZone.OFFER))
        insertion = int(following[0]) if following.size else len(rows)
    provenance = kept[:insertion] + incoming + kept[insertion:]
    out = np.stack([source.table(table)[i] for source, i in provenance]) if provenance else rows[:0].copy()
    return out, provenance


def _matching_creatures(frame: Frame, donor: Frame) -> dict[int, int]:
    """Match targets only when the creature identity is unique in both frames."""
    columns = [CreatureCol.KIND, CreatureCol.SEAT, CreatureCol.MODEL_ID, CreatureCol.POS, CreatureCol.SLOT_ID]
    target_keys = [tuple(row) for row in frame.table(Table.CREATURES)[:, columns]]
    donor_keys = [tuple(row) for row in donor.table(Table.CREATURES)[:, columns]]
    counts, donor_counts = Counter(target_keys), Counter(donor_keys)
    target_rows = {key: i for i, key in enumerate(target_keys) if counts[key] == 1}
    return {i: target_rows[key] for i, key in enumerate(donor_keys) if donor_counts[key] == 1 and key in target_rows}


def _transplant_var_targets(children: I32, target_map: Mapping[int, int]) -> I32:
    # A targeted value describes the donor's fight. Keep it only for a corresponding creature.
    targets = children[:, VarCol.TARGET_ROW]
    keep = np.array([int(t) < 0 or int(t) in target_map for t in targets], dtype=bool)
    moved = children[keep]
    for row in moved:
        target = int(row[VarCol.TARGET_ROW])
        if target >= 0:
            row[VarCol.TARGET_ROW] = target_map[target]
    return moved[np.lexsort((moved[:, VarCol.VAR_ID], moved[:, VarCol.TARGET_ROW]))]


def _rebuild_vars(
    frame: Frame,
    donor: Frame | None,
    overrides: dict[int, I32],
    provenance: Mapping[int, list[tuple[Frame, int]]],
    target_map: Mapping[int, int],
) -> None:
    vars_a = frame.table(Table.VARS)
    donor_vars = donor.table(Table.VARS) if donor is not None else vars_a
    offset = 0
    chunks: list[I32] = []
    # SLICES already lists VAR owners in increasing table order. Visit their final row order as well.
    for spec in SLICES:
        if spec.child != Table.VARS:
            continue
        if spec.owner not in overrides:
            overrides[spec.owner] = frame.table(spec.owner).copy()
        for owner_row, owner in enumerate(overrides[spec.owner]):
            off, count = int(owner[spec.off_col]), int(owner[spec.cnt_col])
            is_donor = spec.owner in provenance and provenance[spec.owner][owner_row][0] is not frame
            source = donor_vars if is_donor else vars_a
            children = source[off:off + count].copy() if count > 0 else source[:0].copy()
            if is_donor:
                children = _transplant_var_targets(children, target_map)
            children[:, VarCol.OWNER_ROW] = owner_row
            owner[spec.off_col] = offset if len(children) else -1
            owner[spec.cnt_col] = len(children)
            if len(children):
                chunks.append(children)
                offset += len(children)
    overrides[Table.VARS] = np.concatenate(chunks) if chunks else vars_a[:0].copy()


def _remap_trailer_owners(
    rows: I32,
    donor_rows: I32 | None,
    row_maps: Mapping[Table, dict[Frame, dict[int, int]]],
    frame: Frame,
    donor: Frame | None,
    *,
    row_col: int,
    owner_table: Table | None = None,
    table_col: int = 0,
    sort_cols: Sequence[int],
) -> I32:
    out: list[I32] = []
    for source, entries in ((frame, rows), (donor, donor_rows)):
        if entries is None:
            continue
        for entry in entries:
            table = int(entry[table_col]) if owner_table is None else owner_table
            if table in row_maps:
                new_row = row_maps[table].get(source, {}).get(int(entry[row_col]))
                if new_row is not None:
                    moved = entry.copy()
                    moved[row_col] = new_row
                    out.append(moved)
            elif source is frame:
                out.append(entry)
    out.sort(key=lambda row: tuple(int(row[c]) for c in sort_cols))
    return np.stack(out) if out else rows[:0].copy()


def _replace_frame_features(
    frame: Frame, donor: Frame | None, *, deck: bool, relics: bool, seat: int,
) -> Frame:
    overrides: dict[int, I32] = {}
    provenance: dict[Table, list[tuple[Frame, int]]] = {}
    target_map = _matching_creatures(frame, donor) if donor is not None and donor is not frame else {}
    if deck:
        overrides[Table.CARDS], provenance[Table.CARDS] = _replace_entity_rows(
            frame, donor, Table.CARDS, CardCol.ZONE, Zone.DECK, CardCol.SEAT, seat,
        )
        cards = overrides[Table.CARDS]
        if donor is not None and donor is not frame:
            # Changing a VAR target can change the canonical multiset ordering.
            vars_b = donor.table(Table.VARS)
            sources = provenance[Table.CARDS]
            moved = [i for i, (source, _) in enumerate(sources) if source is donor]
            keys: dict[int, tuple[int, ...]] = {}
            for i in moved:
                off, count = int(cards[i, CardCol.VAR_OFF]), int(cards[i, CardCol.VAR_CNT])
                children = _transplant_var_targets(vars_b[off:off + count], target_map) if count else None
                keys[i] = card_content_key(cards[i], children)
            if len(set(keys.values())) != len(moved):
                raise ValueError("donor deck rows collapse after remapping VARS targets")
            order = sorted(moved, key=keys.__getitem__)
            cards[moved] = cards[order]
            sorted_sources = [sources[i] for i in order]
            for i, source in zip(moved, sorted_sources):
                sources[i] = source
        seats = frame.table(Table.SEATS).copy()
        if 0 <= seat < len(seats):
            indices = _feature_indices(cards, CardCol.ZONE, Zone.DECK, CardCol.SEAT, seat)
            seats[seat, SeatCol.DECK_COUNT] = np.maximum(cards[indices, CardCol.COUNT], 1).sum()
        overrides[Table.SEATS] = seats
    if relics:
        overrides[Table.RELICS], provenance[Table.RELICS] = _replace_entity_rows(
            frame, donor, Table.RELICS, RelicCol.ZONE, ItemZone.OWNED, RelicCol.SEAT, seat,
        )

    row_maps: dict[Table, dict[Frame, dict[int, int]]] = {}
    for table, sources in provenance.items():
        row_maps[table] = {}
        for new, (source, old) in enumerate(sources):
            row_maps[table].setdefault(source, {})[old] = new

    _rebuild_vars(frame, donor, overrides, provenance, target_map)
    if deck:
        for new, (source, _) in enumerate(provenance[Table.CARDS]):
            card = overrides[Table.CARDS][new]
            card[CardCol.LINK_ROW] = row_maps[Table.CARDS][source].get(int(card[CardCol.LINK_ROW]), -1)

    for table, target_table_col, target_row_col in DYNAMIC_POINTERS:
        # VARS owner pointers have already been set by the final owner slices.
        if table == Table.VARS:
            continue
        if table not in overrides:
            overrides[table] = frame.table(table).copy()
        for row in overrides[table]:
            target_table = int(row[target_table_col])
            if target_table not in row_maps:
                continue
            new_row = row_maps[target_table].get(frame, {}).get(int(row[target_row_col]))
            if new_row is None:
                if table == Table.ACTIONS:
                    raise ValueError("counterfactual would remove an action's source row")
                row[target_table_col] = row[target_row_col] = -1
            else:
                row[target_row_col] = new_row

    # Transplant child metadata of donor features and drop rows owned by removed features.
    # HDRAW indexes recipient DRAW rows, so its order and multiplicities stay fixed.
    other_frame = donor if donor is not frame else None
    trailer_overrides: dict[tuple[int, int], I32] = {}
    for table, rows, donor_rows, owner_table, row_col, sort_cols in (
        (STRUCT_REF_TABLE, frame.struct_refs, other_frame.struct_refs if other_frame is not None else None,
         None, StructRefCol.OWNER_ROW, tuple(range(6))),
        (PUB_CARD_META_TABLE, frame.pub_card_meta, other_frame.pub_card_meta if other_frame is not None else None,
         None, PubCardMetaCol.OWNER_ROW, tuple(range(int(PubCardMetaCol.COUNT)))),
        (PUB_CARD_ROW_EXTRA_TABLE, frame.pub_card_row_extra,
         other_frame.pub_card_row_extra if other_frame is not None else None,
         Table.CARDS, PubCardRowExtraCol.OWNER_CARD_ROW,
         (PubCardRowExtraCol.OWNER_CARD_ROW, PubCardRowExtraCol.MAD_SCIENCE_CARD_TYPE,
          PubCardRowExtraCol.MAD_SCIENCE_RIDER)),
        (HDRAW_TABLE, frame.hdraw, None, Table.CARDS, HDrawCol.OWNER_ROW, (HDrawCol.SEAT, HDrawCol.POS)),
    ):
        if rows is not None:
            trailer_overrides[table, rows.shape[1]] = _remap_trailer_owners(
                rows, donor_rows, row_maps, frame, other_frame, owner_table=owner_table, row_col=row_col,
                sort_cols=sort_cols,
            )

    return rebuild_frame_payload(frame, overrides, trailer_overrides=trailer_overrides)


def swap_frame_deck(
    frame_a: Frame,
    frame_b: Frame,
    *,
    include_relics: bool = False,
    seat: int = 0,
) -> Frame:
    """Transplant a deck and optional owned relics, preserving action order and other inputs."""
    return _replace_frame_features(frame_a, frame_b, deck=True, relics=include_relics, seat=seat)


def mask_frame_features(
    frame: Frame,
    *,
    mask_deck: bool = False,
    mask_relics: bool = False,
    seat: int = 0,
) -> Frame:
    """Remove selected features, their children and links to them from the probe frame."""
    if not mask_deck and not mask_relics:
        return frame
    return _replace_frame_features(frame, None, deck=mask_deck, relics=mask_relics, seat=seat)


# ---------------------------------------------------------------------------
# Agent57 conditioning helper (matches actor.py)
# ---------------------------------------------------------------------------

def apply_agent57_cond(sample: Sample, tokenizer: Tokenizer, agent57_cond: tuple[float, float] | None) -> None:
    """Write ``(gamma, beta)`` into ``sample.raw[0]`` GLOBAL slots when Agent57 is enabled."""
    if agent57_cond is None:
        return
    gamma, beta = agent57_cond
    if gamma > 0.0:
        raw0 = sample.raw[0]
        raw0[tokenizer.a57_gamma_slot] = int(round((1.0 - gamma) * 1000.0))
        raw0[tokenizer.a57_beta_slot] = int(round(beta * 100.0))


# ---------------------------------------------------------------------------
# Batched read-only model evaluation
# ---------------------------------------------------------------------------

def _move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {k: (v.to(device) if isinstance(v, Tensor) else v) for k, v in batch.items()}


def probe_autocast(device: torch.device, enabled: bool | None = None) -> contextlib.AbstractContextManager:
    """Match the actor's CUDA BF16 forward and preserve a caller's CPU autocast by default."""
    if enabled is None and device.type != "cuda":
        return contextlib.nullcontext()
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=enabled is not False)


def _encode_sample(
    tokenizer: Tokenizer,
    frame: Frame,
    agent57_cond: tuple[float, float] | None,
    history: NDArray[np.int16] | None,
) -> Sample:
    sample = tokenizer.encode(frame)
    apply_agent57_cond(sample, tokenizer, agent57_cond)
    if history is not None:
        sample.history[:] = history
    return sample


def _eval_batch(
    model: SpireNet,
    tokenizer: Tokenizer,
    frames: Sequence[Frame],
    *,
    device: torch.device,
    agent57_cond: tuple[float, float] | None = None,
    histories: Sequence[NDArray[np.int16] | None] | None = None,
    autocast_enabled: bool | None = None,
    batch_size: int = 64,
) -> tuple[list[NDArray[np.float64]], list[int], list[float], list[float]]:
    """Run read-only forward on ``frames`` under ``torch.inference_mode()``, preserving ``model.training``."""
    probs_all: list[NDArray[np.float64]] = []
    top1_all: list[int] = []
    ent_all: list[float] = []
    v_all: list[float] = []

    if histories is not None and len(histories) != len(frames):
        raise ValueError("each probe frame must have a matching history entry")

    with _preserve_eval_mode(model), torch.inference_mode():
        for lo in range(0, len(frames), batch_size):
            chunk = frames[lo : lo + batch_size]
            samples = [
                _encode_sample(tokenizer, frame, agent57_cond, histories[lo + i] if histories is not None else None)
                for i, frame in enumerate(chunk)
            ]
            batch = _move_batch(tokenizer.collate(samples), device)

            with probe_autocast(device, enabled=autocast_enabled):
                out = model(batch)
            logits = out["logits"].float()  # (B, A)
            vals = out["value"].float()     # (B,)
            act_mask = batch["act_mask"]    # (B, A)

            for i in range(len(chunk)):
                valid_logits = logits[i, act_mask[i]]
                n_legal = int(torch.isfinite(valid_logits).sum().item())
                if n_legal == 0:
                    raise ValueError("probe frame has no finite policy logits")
                p = torch.softmax(valid_logits, dim=-1).cpu().numpy().astype(np.float64)
                probs_all.append(p)
                top1_all.append(int(np.argmax(p)))
                ent_all.append(normalized_entropy(p, n_legal))
                v_all.append(float(vals[i].item()))

    return probs_all, top1_all, ent_all, v_all


# ---------------------------------------------------------------------------
# Probe 1: Counterfactual Deck Swap (strict cross-episode & exact same-size)
# ---------------------------------------------------------------------------

def _owned_entity_signature(frame: Frame, table: Table) -> tuple[tuple[Any, ...], ...]:
    """Model-visible features and children, keyed independently of the frame's row offsets."""
    cards = table == Table.CARDS
    if cards:
        zone_col, seat_col, zone = CardCol.ZONE, CardCol.SEAT, Zone.DECK
        excluded = {CardCol.VAR_OFF, CardCol.VAR_CNT, CardCol.LINK_ROW, CardCol.AUX}
    else:
        zone_col, seat_col, zone = RelicCol.ZONE, RelicCol.SEAT, ItemZone.OWNED
        excluded = {RelicCol.VAR_OFF, RelicCol.VAR_CNT}

    # The child rows in these tables start with (owner table, owner row). Extra
    # card rows instead have an implicit CARDS owner and start with its row index.
    children: dict[int, list[tuple[int, ...]]] = defaultdict(list)
    creatures = frame.table(Table.CREATURES)
    creature_key = (CreatureCol.KIND, CreatureCol.SEAT, CreatureCol.POS, CreatureCol.MODEL_ID, CreatureCol.SLOT_ID)
    for child in frame.table(Table.VARS):
        if child[VarCol.OWNER_TABLE] != table:
            continue
        target = int(child[VarCol.TARGET_ROW])
        target_key = tuple(int(creatures[target, c]) for c in creature_key) if 0 <= target < len(creatures) else (-1,)
        children[int(child[VarCol.OWNER_ROW])].append((0, *target_key, *map(int, child[VarCol.VAR_ID:])))
    for child_kind, rows in ((1, frame.struct_refs), (2, frame.pub_card_meta)):
        if rows is not None:
            for child in rows:
                if child[0] == table:
                    children[int(child[1])].append((child_kind, *map(int, child[2:])))
    if cards and (extras := frame.pub_card_row_extra) is not None:
        for child in extras:
            children[int(child[0])].append((3, *map(int, child[1:])))

    signatures = [
        (tuple(int(value) for col, value in enumerate(row) if col not in excluded), tuple(sorted(children[i])))
        for i, row in enumerate(frame.table(table))
        if row[zone_col] == zone and row[seat_col] == 0
    ]
    return tuple(sorted(signatures))


def run_deck_swap_probe(
    model: SpireNet,
    tokenizer: Tokenizer,
    card_reward_frames: Sequence[CapturedFrame],
    *,
    device: torch.device,
    max_pairs: int = 200,
    include_relics: bool = False,
    require_deck_change: bool = False,
    agent57_cond: tuple[float, float] | None = None,
    autocast_enabled: bool | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Swap nonidentical features between episodes within the same lineup and act.

    With ``require_deck_change``, the joint intervention uses the same eligible
    pairs as the deck-only intervention for a matched comparison.
    """
    if max_pairs < 0:
        raise ValueError("max_pairs must be nonnegative")
    rng = random.Random(seed)
    buckets: dict[tuple[str, int], list[int]] = defaultdict(list)
    eligible: list[CapturedFrame] = []
    for cf in card_reward_frames:
        if cf.kind == Kind.CARD_REWARD and cf.frame.n_actions >= 2 and not cf.frame.overflow:
            buckets[(cf.lineup, cf.act)].append(len(eligible))
            eligible.append(cf)

    decks = [_owned_entity_signature(cf.frame, Table.CARDS) for cf in eligible]
    relics = ([_owned_entity_signature(cf.frame, Table.RELICS) for cf in eligible]
              if include_relics and not require_deck_change else None)
    pair_indices: list[tuple[int, int]] = []
    for key in sorted(buckets):
        for i in buckets[key]:
            cands = [
                j for j in buckets[key]
                if eligible[i].episode_idx != eligible[j].episode_idx
                and (decks[i] != decks[j] or (relics is not None and relics[i] != relics[j]))
            ]
            if cands:
                pair_indices.append((i, rng.choice(cands)))

    rng.shuffle(pair_indices)
    pairs = [(eligible[i], eligible[j]) for i, j in pair_indices[:max_pairs]]
    if not pairs:
        return {"n_pairs": 0, "include_relics": include_relics, "overall": {}, "by_lineup": {}}

    orig_frames = [a.frame for a, _ in pairs]
    swap_frames = [swap_frame_deck(a.frame, b.frame, include_relics=include_relics) for a, b in pairs]
    histories = [a.history for a, _ in pairs]
    p_orig, top_orig, ent_orig, v_orig = _eval_batch(
        model, tokenizer, orig_frames, device=device, agent57_cond=agent57_cond,
        histories=histories, autocast_enabled=autocast_enabled,
    )
    p_swap, top_swap, _, v_swap = _eval_batch(
        model, tokenizer, swap_frames, device=device, agent57_cond=agent57_cond,
        histories=histories, autocast_enabled=autocast_enabled,
    )

    def _agg(indices: Sequence[int]) -> dict[str, Any]:
        if not indices:
            return {"n": 0}
        flips = [1.0 if top_orig[i] != top_swap[i] else 0.0 for i in indices]
        jss = [js_divergence(p_orig[i], p_swap[i]) for i in indices]
        vshifts = [abs(v_orig[i] - v_swap[i]) for i in indices]
        ents = [ent_orig[i] for i in indices]

        hc_idx = [i for i in indices if ent_orig[i] < 0.5]
        hc_flip = float(np.mean([1.0 if top_orig[i] != top_swap[i] else 0.0 for i in hc_idx])) if hc_idx else None

        ss_idx = [i for i in indices if pairs[i][0].deck_size == pairs[i][1].deck_size]
        ss_flip = float(np.mean([1.0 if top_orig[i] != top_swap[i] else 0.0 for i in ss_idx])) if ss_idx else None
        ss_js = float(np.mean([js_divergence(p_orig[i], p_swap[i]) for i in ss_idx])) if ss_idx else None

        return {
            "n": len(indices),
            "flip_rate": float(np.mean(flips)),
            "mean_js": float(np.mean(jss)),
            "mean_v_shift": float(np.mean(vshifts)),
            "orig_norm_ent": float(np.mean(ents)),
            "high_conf_n": len(hc_idx),
            "high_conf_flip_rate": hc_flip,
            "same_size_n": len(ss_idx),
            "same_size_flip_rate": ss_flip,
            "same_size_js": ss_js,
        }

    by_lineup_idx: dict[str, list[int]] = defaultdict(list)
    for i, (a, _) in enumerate(pairs):
        by_lineup_idx[a.lineup].append(i)

    return {
        "n_pairs": len(pairs),
        "include_relics": include_relics,
        "overall": _agg(list(range(len(pairs)))),
        "by_lineup": {lu: _agg(idxs) for lu, idxs in sorted(by_lineup_idx.items())},
    }


# ---------------------------------------------------------------------------
# Probe 2: Feature Ablation (Mask Deck / Mask Relics)
# ---------------------------------------------------------------------------

def run_feature_ablation_probe(
    model: SpireNet,
    tokenizer: Tokenizer,
    frames_by_kind: Mapping[str, Sequence[CapturedFrame]],
    *,
    device: torch.device,
    max_per_kind: int = 150,
    agent57_cond: tuple[float, float] | None = None,
    autocast_enabled: bool | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Probe 2: Mask ``Zone.DECK`` and ``ItemZone.OWNED`` across macro screens."""
    rng = random.Random(seed)
    results: dict[str, Any] = {}

    for kind_name, cfs in sorted(frames_by_kind.items()):
        valid = [cf for cf in cfs if cf.frame.n_actions >= 2]
        if len(valid) > max_per_kind:
            valid = rng.sample(valid, max_per_kind)
        if not valid:
            results[kind_name] = {"n": 0}
            continue

        orig_f = [cf.frame for cf in valid]
        no_deck_f = [mask_frame_features(cf.frame, mask_deck=True) for cf in valid]
        no_relic_f = [mask_frame_features(cf.frame, mask_relics=True) for cf in valid]

        histories = [cf.history for cf in valid]
        p0, t0, e0, v0 = _eval_batch(model, tokenizer, orig_f, device=device, agent57_cond=agent57_cond,
                                      histories=histories, autocast_enabled=autocast_enabled)
        pd, td, _, vd = _eval_batch(model, tokenizer, no_deck_f, device=device, agent57_cond=agent57_cond,
                                    histories=histories, autocast_enabled=autocast_enabled)
        pr, tr, _, vr = _eval_batch(model, tokenizer, no_relic_f, device=device, agent57_cond=agent57_cond,
                                    histories=histories, autocast_enabled=autocast_enabled)

        def _cmp(pm: list[NDArray[np.float64]], tm: list[int], vm: list[float]) -> dict[str, float]:
            n = len(p0)
            return {
                "flip_rate": float(np.mean([1.0 if t0[i] != tm[i] else 0.0 for i in range(n)])),
                "mean_js": float(np.mean([js_divergence(p0[i], pm[i]) for i in range(n)])),
                "mean_v_shift": float(np.mean([abs(v0[i] - vm[i]) for i in range(n)])),
            }

        results[kind_name] = {
            "n": len(valid),
            "orig_norm_ent": float(np.mean(e0)),
            "mask_deck": _cmp(pd, td, vd),
            "mask_relics": _cmp(pr, tr, vr),
        }
    return results


# ---------------------------------------------------------------------------
# Probe 3: Prior-Free Deck Co-occurrence Association (2x2 Laplace PMI) & Diversity
# ---------------------------------------------------------------------------

def compute_deck_diversity_and_pmi(
    episodes: Sequence[EpisodeDeck],
    *,
    min_floor: int = 1,
    min_card_count: int = 3,
    min_pos_co: int = 2,
    top_k: int = 8,
    card_names: Mapping[int, str] | None = None,
) -> dict[str, Any]:
    """Probe 3: Pairwise Jaccard distance, deck-matrix Effective Rank, and 2x2 Laplace-smoothed PMI."""
    by_lineup: dict[str, list[EpisodeDeck]] = defaultdict(list)
    n_truncated = n_aborted = n_overflow = n_filtered = 0
    for ep in episodes:
        truncated = ep.truncated or ep.terminal_reason in TRUNCATION_REASONS
        aborted = ep.aborted or ep.terminal_reason == TerminalReason.ABORTED
        n_truncated += int(truncated)
        n_aborted += int(aborted)
        n_overflow += int(ep.overflow)
        if not (truncated or aborted or ep.overflow) and ep.result in {"win", "loss"} and ep.floor >= min_floor and ep.card_ids:
            by_lineup[ep.lineup].append(ep)
            n_filtered += 1

    def _name(cid: int) -> str:
        if card_names and cid in card_names:
            return card_names[cid]
        return f"card#{cid}"

    def _analyze_group(eps: Sequence[EpisodeDeck]) -> dict[str, Any]:
        n = len(eps)
        if n == 0:
            return {"n_episodes": 0}
        sets = [set(ep.card_ids) for ep in eps]
        all_cids = sorted({c for s in sets for c in s})
        cid_to_col = {c: j for j, c in enumerate(all_cids)}

        mat = np.zeros((n, len(all_cids)), dtype=np.float64)
        for i, ep in enumerate(eps):
            for c in ep.card_ids:
                mat[i, cid_to_col[c]] += 1.0

        eff_rank = effective_rank(mat)

        if n >= 2:
            dists: list[float] = []
            for i in range(n):
                si = sets[i]
                for j in range(i + 1, n):
                    sj = sets[j]
                    union = len(si | sj)
                    dists.append(0.0 if union == 0 else 1.0 - (len(si & sj) / float(union)))
            mean_jaccard = float(np.mean(dists))
        else:
            mean_jaccard = 0.0

        card_doc_freq: Counter[int] = Counter()
        pair_doc_freq: Counter[tuple[int, int]] = Counter()
        for s in sets:
            sorted_s = sorted(s)
            for c in sorted_s:
                card_doc_freq[c] += 1
            for i in range(len(sorted_s)):
                ci = sorted_s[i]
                for j in range(i + 1, len(sorted_s)):
                    pair_doc_freq[(ci, sorted_s[j])] += 1

        eligible = sorted(c for c, cnt in card_doc_freq.items() if min_card_count <= cnt < n)
        pmi_pairs: list[tuple[float, int, int, int, float, int, int]] = []
        # Add one to each 2x2 cell. Each marginal gains two and total gains four.
        for i in range(len(eligible)):
            a = eligible[i]
            ca = card_doc_freq[a]
            for j in range(i + 1, len(eligible)):
                b = eligible[j]
                cb = card_doc_freq[b]
                co = pair_doc_freq.get((a, b), 0)
                pmi = math.log((co + 1) * (n + 4) / ((ca + 2) * (cb + 2)))
                exp_co = (ca * cb) / float(n)
                pmi_pairs.append((pmi, a, b, co, exp_co, ca, cb))

        pmi_pairs.sort(key=lambda x: x[0], reverse=True)
        mean_abs_pmi = float(np.mean([abs(x[0]) for x in pmi_pairs])) if pmi_pairs else 0.0
        top_pos = [
            {
                "a": _name(a),
                "b": _name(b),
                "pmi": round(pmi, 3),
                "co": co,
                "exp_co": round(exp_co, 2),
                "a_cnt": ca,
                "b_cnt": cb,
            }
            for pmi, a, b, co, exp_co, ca, cb in pmi_pairs
            if pmi > 0.0 and co >= min_pos_co and co > exp_co
        ][:top_k]
        top_neg = [
            {
                "a": _name(a),
                "b": _name(b),
                "pmi": round(pmi, 3),
                "co": co,
                "exp_co": round(exp_co, 2),
                "a_cnt": ca,
                "b_cnt": cb,
            }
            for pmi, a, b, co, exp_co, ca, cb in reversed(pmi_pairs)
            if pmi < 0.0 and co < exp_co
        ][:top_k]

        return {
            "n_episodes": n,
            "mean_floor": float(np.mean([ep.floor for ep in eps])),
            "mean_deck_size": float(np.mean([len(ep.card_ids) for ep in eps])),
            "mean_jaccard_dist": mean_jaccard,
            "deck_effective_rank": eff_rank,
            "n_unique_cards": len(all_cids),
            "mean_abs_pmi": mean_abs_pmi,
            "top_positive_assoc": top_pos,
            "top_negative_assoc": top_neg,
        }

    return {
        "min_floor": min_floor,
        "n_episodes": n_filtered,
        "n_truncated": n_truncated,
        "n_aborted": n_aborted,
        "n_overflow": n_overflow,
        "by_lineup": {lu: _analyze_group(eps) for lu, eps in sorted(by_lineup.items())},
    }


# ---------------------------------------------------------------------------
# Probe 4: Representation & Attention Audit (exact batch-based token classification)
# ---------------------------------------------------------------------------

def classify_batch_tokens(batch: Mapping[str, Tensor], tokenizer: Tokenizer) -> list[list[str]]:
    """Classify every valid token ``(b, t)`` directly from ``batch["dest"]``, ``batch["types"]``, ``batch["raw"]``.

    Buckets: ``GLOBAL_SEAT``, ``DECK``, ``RELIC``, ``CANDIDATE``, ``OTHER``.
    """
    tok_mask = batch["tok_mask"].cpu().numpy()  # (B, T)
    B, T = tok_mask.shape
    labels: list[list[str]] = [["OTHER"] * T for _ in range(B)]

    dest = batch["dest"].cpu().numpy()   # (N_rows,)
    types = batch["types"].cpu().numpy()  # (N_rows,)
    raw = batch["raw"].cpu().numpy()     # (N_rows, W)

    card_zone_slot = tokenizer.layout.slot(Ent.CARD, CardCol.ZONE)
    relic_zone_slot = tokenizer.layout.slot(Ent.RELIC, RelicCol.ZONE)
    potion_zone_slot = tokenizer.layout.slot(Ent.POTION, PotionCol.ZONE)

    flat_mask = tok_mask.reshape(-1)
    bt = B * T
    for r in range(dest.shape[0]):
        d = int(dest[r])
        if d < 0 or d >= bt or not flat_mask[d]:
            continue
        b, t = divmod(d, T)
        et = int(types[r])
        if et in (int(Ent.GLOBAL), int(Ent.SEAT)):
            labels[b][t] = "GLOBAL_SEAT"
        elif et == int(Ent.CARD):
            z = int(raw[r, card_zone_slot])
            if z == int(Zone.DECK):
                labels[b][t] = "DECK"
            elif z in (int(Zone.CHOICE), int(Zone.OFFER), int(Zone.PREVIEW)):
                labels[b][t] = "CANDIDATE"
            else:
                labels[b][t] = "OTHER"
        elif et == int(Ent.RELIC):
            z = int(raw[r, relic_zone_slot])
            if z == int(ItemZone.OWNED):
                labels[b][t] = "RELIC"
            elif z == int(ItemZone.OFFER):
                labels[b][t] = "CANDIDATE"
        elif et == int(Ent.POTION) and int(raw[r, potion_zone_slot]) == int(ItemZone.OFFER):
            labels[b][t] = "CANDIDATE"
        elif et == int(Ent.OPTION):
            labels[b][t] = "CANDIDATE"
        else:
            labels[b][t] = "OTHER"

    return labels


def run_representation_attention_probe(
    model: SpireNet,
    tokenizer: Tokenizer,
    frames_by_kind: Mapping[str, Sequence[CapturedFrame]],
    *,
    device: torch.device,
    max_per_kind: int = 128,
    agent57_cond: tuple[float, float] | None = None,
    autocast_enabled: bool | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Probe 4: Last-block Attention share & token share by bucket + Deck representation Effective Rank."""
    rng = random.Random(seed)
    results: dict[str, Any] = {}
    all_deck_vecs: list[NDArray[np.float64]] = []
    forward_dtype_str = "unknown"

    last_block = model.blocks[-1]

    with _preserve_eval_mode(model):
        for kind_name, cfs in sorted(frames_by_kind.items()):
            if not cfs:
                results[kind_name] = {"n": 0}
                continue
            selected = rng.sample(list(cfs), max_per_kind) if len(cfs) > max_per_kind else list(cfs)

            attn_totals: dict[str, float] = defaultdict(float)
            tok_totals: dict[str, float] = defaultdict(float)
            n_counted = 0

            captured: dict[str, Any] = {}

            def _block_pre_hook(_mod: Any, args: tuple[Any, ...]) -> None:
                captured["mask"] = args[1].detach() if args[1] is not None else None

            def _qkv_hook(_mod: Any, _inp: tuple[Any, ...], out: Tensor) -> None:
                captured["qkv"] = out.detach()

            h1 = last_block.register_forward_pre_hook(_block_pre_hook)
            h2 = last_block.qkv.register_forward_hook(_qkv_hook)
            try:
                with torch.inference_mode():
                    for lo in range(0, len(selected), 32):
                        chunk = selected[lo : lo + 32]
                        samples = [_encode_sample(tokenizer, cf.frame, agent57_cond, cf.history) for cf in chunk]
                        batch = _move_batch(tokenizer.collate(samples), device)

                        with probe_autocast(device, enabled=autocast_enabled):
                            _, h_final, _ = model._forward(batch)  # h_final: (B, T, d)

                        qkv = captured["qkv"]
                        forward_dtype_str = str(qkv.dtype)
                        mask_in = captured["mask"]
                        Bx, T, three_d = qkv.shape
                        d = three_d // 3

                        # Disable autocast and compute reference attention weights in FP32 (BF16-safe)
                        with torch.amp.autocast(device_type=device.type, enabled=False):
                            qkv_f = qkv.float()
                            q, k, _ = qkv_f.view(Bx, T, 3, last_block.h, d // last_block.h).permute(2, 0, 3, 1, 4)
                            scale = 1.0 / math.sqrt(float(d // last_block.h))
                            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
                            if mask_in is not None:
                                if mask_in.dtype == torch.bool:
                                    scores = scores.masked_fill(~mask_in, float("-inf"))
                                else:
                                    scores = scores + mask_in.float()
                            attn = torch.softmax(scores, dim=-1)  # (B, H, T, T) float32

                        batch_labels = classify_batch_tokens(batch, tokenizer)
                        tok_mask = batch["tok_mask"]  # (B, T)

                        for i in range(Bx):
                            token_indices = tok_mask[i].nonzero(as_tuple=True)[0]
                            n_tok = token_indices.numel()
                            if n_tok <= 1:
                                continue
                            key_attn = (attn[i].index_select(1, token_indices).index_select(2, token_indices)
                                        .mean(dim=(0, 1)).cpu().numpy())
                            valid_indices = token_indices.tolist()
                            labels_i = [batch_labels[i][j] for j in valid_indices]
                            for j, lbl in enumerate(labels_i):
                                attn_totals[lbl] += float(key_attn[j])
                                tok_totals[lbl] += 1.0 / float(n_tok)
                            n_counted += 1

                            deck_indices = [j for j, lbl in zip(valid_indices, labels_i) if lbl == "DECK"]
                            if deck_indices:
                                dvec = h_final[i, deck_indices].float().mean(dim=0).cpu().numpy().astype(np.float64)
                                all_deck_vecs.append(dvec)
            finally:
                h1.remove()
                h2.remove()

            if n_counted > 0:
                attn_share = {k: round(v / float(n_counted), 4) for k, v in sorted(attn_totals.items())}
                token_share = {k: round(v / float(n_counted), 4) for k, v in sorted(tok_totals.items())}
            else:
                attn_share, token_share = {}, {}
            results[kind_name] = {"n": n_counted, "attn_share": attn_share, "token_share": token_share}

    deck_repr_summary: dict[str, Any] = {"n_vectors": len(all_deck_vecs)}
    if len(all_deck_vecs) >= 1:
        mat = np.stack(all_deck_vecs, axis=0)
        deck_repr_summary["effective_rank"] = effective_rank(mat)
        deck_repr_summary["mean_cosine"] = mean_pairwise_cosine(mat)
    else:
        deck_repr_summary["effective_rank"] = 0.0
        deck_repr_summary["mean_cosine"] = None

    return {
        "forward_dtype": forward_dtype_str,
        "by_kind": results,
        "deck_representation": deck_repr_summary,
    }


# ---------------------------------------------------------------------------
# Human-readable terminal report
# ---------------------------------------------------------------------------

def format_deck_probe_report(report: Mapping[str, Any]) -> str:
    """Format the 4-probe dictionary into a concise, readable terminal report."""
    lines: list[str] = []
    meta = report.get("meta", {})
    lines.append("=" * 78)
    lines.append(
        f"SpireNet Deckbuilding Probe Report | ckpt={meta.get('checkpoint', '?')} "
        f"| ver={meta.get('version', '?')} | policy={meta.get('policy_index', 0)}"
    )
    lines.append("=" * 78)

    def _fmt_p1(title: str, p1: Mapping[str, Any]) -> None:
        ov = p1.get("overall", {})
        lines.append(f"\n{title}")
        if not ov or ov.get("n", 0) == 0:
            lines.append("  (no eligible cross-episode CARD_REWARD pairs)")
            return
        hc = f"{ov['high_conf_flip_rate']*100:.1f}% (n={ov['high_conf_n']})" if ov.get("high_conf_flip_rate") is not None else "n/a"
        ss = f"{ov['same_size_flip_rate']*100:.1f}% / JS={ov['same_size_js']:.4f} (n={ov['same_size_n']})" if ov.get("same_size_flip_rate") is not None else "n/a"
        lines.append(
            f"  Overall (n={ov['n']}): Flip={ov['flip_rate']*100:.1f}% | JS={ov['mean_js']:.4f} "
            f"| |dV|={ov['mean_v_shift']:.4f} | OrigNormH={ov['orig_norm_ent']:.3f}"
        )
        lines.append(f"  High-Conf Flip (NormH<0.5): {hc} | Exact Same-Size Deck Flip: {ss}")
        for lu, stats in p1.get("by_lineup", {}).items():
            if stats.get("n", 0) > 0:
                lines.append(
                    f"    - {lu:12s} (n={stats['n']:3d}): Flip={stats['flip_rate']*100:5.1f}% "
                    f"| JS={stats['mean_js']:.4f} | |dV|={stats['mean_v_shift']:.4f} | NormH={stats['orig_norm_ent']:.3f}"
                )

    _fmt_p1("[Probe 1a] Counterfactual Deck Swap (Deck Only, CARD_REWARD)", report.get("probe1_deck_swap", {}))
    if "probe1_deck_and_relic_swap" in report:
        _fmt_p1("[Probe 1b] Counterfactual Deck + Relic Swap (CARD_REWARD)", report.get("probe1_deck_and_relic_swap", {}))

    p2 = report.get("probe2_feature_ablation", {})
    lines.append("\n[Probe 2] Feature Ablation (Mask Deck vs. Mask Relics)")
    for kind_name, stats in p2.items():
        if stats.get("n", 0) == 0:
            lines.append(f"  {kind_name:12s}: (no frames)")
            continue
        md = stats["mask_deck"]
        mr = stats["mask_relics"]
        lines.append(
            f"  {kind_name:12s} (n={stats['n']:3d}, NormH={stats['orig_norm_ent']:.3f}): "
            f"MaskDeck Flip={md['flip_rate']*100:5.1f}% JS={md['mean_js']:.4f} |dV|={md['mean_v_shift']:.4f}  ||  "
            f"MaskRelic Flip={mr['flip_rate']*100:5.1f}% JS={mr['mean_js']:.4f} |dV|={mr['mean_v_shift']:.4f}"
        )

    p3 = report.get("probe3_deck_diversity_pmi", {})
    lines.append(
        f"\n[Probe 3] Prior-Free Deck Co-occurrence & Diversity "
        f"(min_floor={p3.get('min_floor', 1)}, n={p3.get('n_episodes', 0)}, "
        f"trunc={p3.get('n_truncated', 0)}, abort={p3.get('n_aborted', 0)}, overflow={p3.get('n_overflow', 0)})"
    )
    for lu, stats in p3.get("by_lineup", {}).items():
        if stats.get("n_episodes", 0) == 0:
            continue
        lines.append(
            f"  {lu:12s} (eps={stats['n_episodes']:3d}, AvgFl={stats['mean_floor']:4.1f}, "
            f"AvgDeck={stats['mean_deck_size']:4.1f}): Jaccard={stats['mean_jaccard_dist']:.3f} "
            f"| EffRank={stats['deck_effective_rank']:.2f} | Mean|PMI|={stats['mean_abs_pmi']:.3f}"
        )
        pos = stats.get("top_positive_assoc", [])[:3]
        neg = stats.get("top_negative_assoc", [])[:3]
        if pos:
            pos_s = ", ".join(f"{x['a']}+{x['b']}({x['pmi']:+.2f},co={x['co']})" for x in pos)
            lines.append(f"    +Assoc: {pos_s}")
        if neg:
            neg_s = ", ".join(f"{x['a']}/{x['b']}({x['pmi']:+.2f},co={x['co']})" for x in neg)
            lines.append(f"    -Assoc: {neg_s}")

    p4 = report.get("probe4_repr_attention", {})
    lines.append(f"\n[Probe 4] Representation & Last-Block Attention Audit (dtype={p4.get('forward_dtype', '?')})")
    dr = p4.get("deck_representation", {})
    mc = f"{dr['mean_cosine']:.4f}" if dr.get("mean_cosine") is not None else "n/a"
    lines.append(
        f"  Deck Repr (n={dr.get('n_vectors', 0)}): "
        f"EffRank={dr.get('effective_rank', 0.0):.2f} | MeanCosine={mc}"
    )
    for kind_name, stats in p4.get("by_kind", {}).items():
        if stats.get("n", 0) == 0:
            continue
        sh = stats.get("attn_share", {})
        tsh = stats.get("token_share", {})
        sh_s = " ".join(f"{k}={v*100:.1f}%(tok {tsh.get(k,0)*100:.1f}%)" for k, v in sh.items())
        lines.append(f"  {kind_name:12s} (n={stats['n']:3d}) Attn: {sh_s}")

    lines.append("=" * 78)
    return "\n".join(lines)
