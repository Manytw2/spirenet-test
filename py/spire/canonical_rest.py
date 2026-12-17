"""Canonical MDP wrapper for Rest Site (Campfire) SMITH actions.

Collapses the 3-step human UI flow:
    REST (CHOOSE_OPTION SMITH) -> CARD_SELECT (SELECT_CARD / CANCEL) -> CARD_SELECT (CONFIRM / CANCEL)
into a single atomic decision on the REST frame, where each upgradable card is exposed
directly as a SELECT_CARD action alongside the other REST options (HEAL, potions, etc.),
and the CARDS table carries the full upgrade-preview rows from the SMITH screen.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .host import Host, ResetCmd
from .proto import Frame
from .schema import (
    ACTION_SORT_COLS,
    PUB_CARD_META_N_COLS,
    PUB_CARD_META_TABLE,
    PUB_CARD_ROW_EXTRA_N_COLS,
    PUB_CARD_ROW_EXTRA_TABLE,
    SLICES,
    STRUCT_REF_N_COLS,
    STRUCT_REF_TABLE,
    CardCol,
    CardSelectSub,
    FrameFlag,
    G,
    Kind,
    OptionKind,
    Table,
    VarCol,
    Verb,
)


class CanonicalRestHost:
    """Wraps a Host to fold REST -> SMITH -> SELECT_CARD -> CONFIRM into 1 atomic step."""

    def __init__(self, inner: Host, smith_option_id: int = 12) -> None:
        self._inner = inner
        self._smith_option_id = smith_option_id
        # Expanded REST actions map to either an ordinary raw action or a raw SMITH selection.
        self._rest_map: tuple[int, list[tuple[bool, int]], Frame] | None = None
        self._prev_raw: Frame | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    @property
    def stats(self):
        return self._inner.stats

    @property
    def name(self) -> str:
        return self._inner.name

    def close(self) -> None:
        self._rest_map = None
        self._prev_raw = None
        self._inner.close()

    def abandon(self) -> None:
        self._rest_map = None
        self._prev_raw = None
        self._inner.abandon()

    def reset(self, *args, **kwargs) -> Frame:
        self._rest_map = None
        self._prev_raw = None
        return self._wrap(self._resolve_raw(self._inner.reset(*args, **kwargs)))

    def reset_with(self, cmd: ResetCmd) -> Frame:
        self._rest_map = None
        self._prev_raw = None
        return self._wrap(self._resolve_raw(self._inner.reset_with(cmd)))

    def _resolve_raw(self, frame: Frame) -> Frame:
        if frame.elided:
            if self._prev_raw is None:
                raise ValueError("RESET returned elided tables without a preceding frame")
            frame.resolve_elided(self._prev_raw)
        self._prev_raw = frame
        return frame

    def _step_raw(self, action_index: int, *, step_id: int | None = None) -> Frame:
        return self._resolve_raw(self._inner.step(action_index, step_id=step_id))

    def step(self, action_index: int, *, step_id: int | None = None) -> Frame:
        if self._rest_map is None:
            return self._wrap(self._step_raw(action_index, step_id=step_id))

        smith_raw_idx, actions, peeked = self._rest_map
        if not 0 <= action_index < len(actions):
            raise IndexError(f"canonical REST action {action_index} outside [0, {len(actions)})")
        smith, raw_idx = actions[action_index]
        self._rest_map = None

        if not smith:
            return self._wrap(self._step_raw(raw_idx, step_id=step_id))

        # Atomic SMITH macro: CLICK_SMITH -> SELECT_CARD -> CONFIRM (if prompted)
        f_sel = self._step_raw(smith_raw_idx, step_id=step_id)
        if not f_sel.is_obs or f_sel.overflow or Kind(f_sel.kind) != Kind.CARD_SELECT:
            return self._wrap(f_sel)
        if not (np.array_equal(f_sel.actions, peeked.actions)
                and np.array_equal(f_sel.table(Table.CARDS), peeked.table(Table.CARDS))):
            return f_sel

        f_after = self._step_raw(raw_idx)
        if f_after.is_obs and not f_after.overflow and Kind(f_after.kind) == Kind.CARD_SELECT:
            confirm_idx = self._find_verb(f_after, Verb.CONFIRM_SELECTION)
            if confirm_idx is not None:
                f_after = self._step_raw(confirm_idx)
        return self._wrap(f_after)

    @staticmethod
    def _find_verb(frame: Frame, verb: Verb) -> int | None:
        for i in range(frame.n_actions):
            if int(frame.actions[i][0]) == int(verb):
                return i
        return None

    def _find_smith_action(self, frame: Frame) -> int | None:
        opts = frame.tables[Table.OPTIONS]
        for i in range(frame.n_actions):
            a = frame.actions[i]
            if int(a[0]) == int(Verb.CHOOSE_OPTION) and int(a[2]) == int(Table.OPTIONS):
                opt_idx = int(a[3])
                if 0 <= opt_idx < len(opts):
                    opt = opts[opt_idx]
                    if int(opt[0]) == int(OptionKind.REST_OPTION) and int(opt[3]) == self._smith_option_id:
                        return i
        return None

    def _wrap(self, frame: Frame) -> Frame:
        self._rest_map = None
        if not frame.is_obs or frame.overflow or Kind(frame.kind) != Kind.REST:
            return frame

        smith_idx = self._find_smith_action(frame)
        if smith_idx is None:
            return frame

        # Peek SMITH screen to get exact upgradable card actions & upgrade-preview CARDS table
        f_smith = self._step_raw(smith_idx)
        if not f_smith.is_obs or f_smith.overflow or Kind(f_smith.kind) != Kind.CARD_SELECT:
            return f_smith

        cancel_idx = self._find_verb(f_smith, Verb.CANCEL)
        select_indices = [
            i for i in range(f_smith.n_actions)
            if int(f_smith.actions[i][0]) == int(Verb.SELECT_CARD)
        ]
        if cancel_idx is None or not select_indices:
            return f_smith

        # Return cleanly to REST (zero game-state side effect)
        f_back = self._step_raw(cancel_idx)
        if not f_back.is_obs or f_back.overflow or Kind(f_back.kind) != Kind.REST:
            return f_back

        smith_idx_back = self._find_smith_action(f_back)
        if smith_idx_back is None:
            return f_back

        kept_indices = [i for i in range(f_back.n_actions) if i != smith_idx_back]
        action_rows = np.stack(
            [f_back.actions[i] for i in kept_indices]
            + [f_smith.actions[i] for i in select_indices],
            axis=0,
        )
        order = np.lexsort(tuple(action_rows[:, col] for col in reversed(ACTION_SORT_COLS)))
        expanded = self._materialize_rest(f_back, f_smith, action_rows[order])
        if expanded is None:
            return f_back
        action_map = [(False, i) for i in kept_indices] + [(True, i) for i in select_indices]
        self._rest_map = (smith_idx_back, [action_map[i] for i in order], f_smith)
        return expanded

    @staticmethod
    def _materialize_rest(back: Frame, smith: Frame, actions: np.ndarray) -> Frame | None:
        from .deck_probe import rebuild_frame_payload

        cards = smith.table(Table.CARDS)
        back_cards = back.table(Table.CARDS)
        # Existing REST references retain their row indices. SMITH may append CHOICE and PREVIEW rows.
        if len(cards) < len(back_cards) or not (
            np.array_equal(cards[:len(back_cards), :CardCol.VAR_OFF], back_cards[:, :CardCol.VAR_OFF])
            and np.array_equal(cards[:len(back_cards), CardCol.LINK_ROW:], back_cards[:, CardCol.LINK_ROW:])
            and np.array_equal(back.table(Table.CREATURES), smith.table(Table.CREATURES))
        ):
            return None
        smith_vars = smith.table(Table.VARS)
        back_vars = back.table(Table.VARS)
        card_vars = smith_vars[smith_vars[:, VarCol.OWNER_TABLE] == Table.CARDS]
        other_vars = back_vars[back_vars[:, VarCol.OWNER_TABLE] != Table.CARDS]
        delta = len(card_vars) + len(other_vars) - len(back_vars)
        tables = {Table.CARDS: cards, Table.VARS: np.concatenate((card_vars, other_vars)), Table.ACTIONS: actions}
        if delta:
            for spec in SLICES:
                if spec.child == Table.VARS and spec.owner != Table.CARDS:
                    owner = back.table(spec.owner).copy()
                    owner[owner[:, spec.cnt_col] > 0, spec.off_col] += delta
                    tables[spec.owner] = owner

        trailers = {}
        for key, rest_rows, smith_rows in (
            ((STRUCT_REF_TABLE, STRUCT_REF_N_COLS), back.struct_refs, smith.struct_refs),
            ((PUB_CARD_META_TABLE, PUB_CARD_META_N_COLS), back.pub_card_meta, smith.pub_card_meta),
        ):
            if rest_rows is not None and smith_rows is not None:
                # These tables are sorted by owner table; replace only the CARDS block.
                trailers[key] = np.concatenate((
                    rest_rows[rest_rows[:, 0] < Table.CARDS],
                    smith_rows[smith_rows[:, 0] == Table.CARDS],
                    rest_rows[rest_rows[:, 0] > Table.CARDS],
                ))
        if back.pub_card_row_extra is not None and smith.pub_card_row_extra is not None:
            trailers[PUB_CARD_ROW_EXTRA_TABLE, PUB_CARD_ROW_EXTRA_N_COLS] = smith.pub_card_row_extra

        flags = back.flags | (smith.flags & int(FrameFlag.UPGRADE_PREVIEW))
        return rebuild_frame_payload(back, tables, trailer_overrides=trailers, flags=flags)


class RestNoCancelHost:
    """Ablation wrapper: keeps the 2-3 step REST->SMITH->CARD_SELECT UI, only removes CANCEL."""

    def __init__(self, inner: Host, smith_option_id: int = 12) -> None:
        self._inner = inner
        self._smith_option_id = smith_option_id
        self._in_smith_select = False
        self._kept_indices: list[int] | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    @property
    def stats(self):
        return self._inner.stats

    @property
    def name(self) -> str:
        return self._inner.name

    def close(self) -> None:
        self._in_smith_select = False
        self._kept_indices = None
        self._inner.close()

    def abandon(self) -> None:
        self._in_smith_select = False
        self._kept_indices = None
        self._inner.abandon()

    def reset(self, *args, **kwargs) -> Frame:
        self._in_smith_select = False
        self._kept_indices = None
        return self._wrap(self._inner.reset(*args, **kwargs))

    def reset_with(self, cmd: ResetCmd) -> Frame:
        self._in_smith_select = False
        self._kept_indices = None
        return self._wrap(self._inner.reset_with(cmd))

    def step(self, action_index: int, *, step_id: int | None = None) -> Frame:
        raw_idx = self._kept_indices[action_index] if self._kept_indices is not None else action_index
        self._kept_indices = None
        if self._last_smith_idx is not None and raw_idx == self._last_smith_idx:
            self._in_smith_select = True
        self._last_smith_idx = None
        return self._wrap(self._inner.step(raw_idx, step_id=step_id))

    def _wrap(self, frame: Frame) -> Frame:
        self._kept_indices = None
        self._last_smith_idx: int | None = None
        if frame.is_terminal:
            self._in_smith_select = False
            return frame
        kind = Kind(frame.kind)
        if kind == Kind.REST:
            self._in_smith_select = False
            opts = frame.tables[Table.OPTIONS]
            for i in range(frame.n_actions):
                a = frame.actions[i]
                if int(a[0]) == int(Verb.CHOOSE_OPTION) and int(a[2]) == int(Table.OPTIONS):
                    opt_idx = int(a[3])
                    if 0 <= opt_idx < len(opts):
                        opt = opts[opt_idx]
                        if int(opt[0]) == int(OptionKind.REST_OPTION) and int(opt[3]) == self._smith_option_id:
                            self._last_smith_idx = i
                            break
            return frame
        if self._in_smith_select and kind == Kind.CARD_SELECT:
            kept = [i for i in range(frame.n_actions) if int(frame.actions[i][0]) != int(Verb.CANCEL)]
            if kept and len(kept) < frame.n_actions:
                frame.tables[Table.ACTIONS] = np.stack([frame.actions[i] for i in kept], axis=0)
                self._kept_indices = kept
            return frame
        self._in_smith_select = False
        return frame


class CanonicalRemovalHost:
    """Wraps a Host to remove the 0-cost CANCEL self-loop from out-of-combat DECK_REMOVAL prompts."""

    def __init__(self, inner: Host) -> None:
        self._inner = inner
        self._kept_indices: list[int] | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    @property
    def stats(self):
        return self._inner.stats

    @property
    def name(self) -> str:
        return self._inner.name

    def close(self) -> None:
        self._kept_indices = None
        self._inner.close()

    def abandon(self) -> None:
        self._kept_indices = None
        self._inner.abandon()

    def reset(self, *args, **kwargs) -> Frame:
        self._kept_indices = None
        return self._wrap(self._inner.reset(*args, **kwargs))

    def reset_with(self, cmd: ResetCmd) -> Frame:
        self._kept_indices = None
        return self._wrap(self._inner.reset_with(cmd))

    def step(self, action_index: int, *, step_id: int | None = None) -> Frame:
        raw_idx = self._kept_indices[action_index] if self._kept_indices is not None else action_index
        self._kept_indices = None
        return self._wrap(self._inner.step(raw_idx, step_id=step_id))

    def send_reset(self, *args, **kwargs):
        self._kept_indices = None
        return self._inner.send_reset(*args, **kwargs)

    def send_step(self, action_index: int, *, step_id: int | None = None):
        raw_idx = self._kept_indices[action_index] if self._kept_indices is not None else action_index
        self._kept_indices = None
        return self._inner.send_step(raw_idx, step_id=step_id)

    def recv(self, *args, **kwargs) -> Frame:
        return self._wrap(self._inner.recv(*args, **kwargs))

    def receive(self, item: Any) -> Frame:
        return self._wrap(self._inner.receive(item))

    def deliver(self, item: Any) -> Frame:
        return self._wrap(self._inner.deliver(item))

    def _wrap(self, frame: Frame) -> Frame:
        self._kept_indices = None
        if frame.is_terminal:
            return frame
        g = frame.gvals
        if (
            int(g[G.KIND]) == int(Kind.CARD_SELECT)
            and int(g[G.KIND_SUB]) == int(CardSelectSub.DECK_REMOVAL)
            and not g[G.IN_COMBAT]
        ):
            kept = [i for i in range(frame.n_actions) if int(frame.actions[i][0]) != int(Verb.CANCEL)]
            if kept and len(kept) < frame.n_actions:
                frame.tables[Table.ACTIONS] = np.stack([frame.actions[i] for i in kept], axis=0)
                frame.n_actions = len(kept)
                rows = list(frame.rows)
                rows[Table.ACTIONS] = len(kept)
                frame.rows = tuple(rows)
                self._kept_indices = kept
        return frame

