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
from .schema import CardSelectSub, G, Kind, OptionKind, Table, Verb


class CanonicalRestHost:
    """Wraps a Host to fold REST -> SMITH -> SELECT_CARD -> CONFIRM into 1 atomic step."""

    def __init__(self, inner: Host, smith_option_id: int = 12) -> None:
        self._inner = inner
        self._smith_option_id = smith_option_id
        # When on an expanded REST frame: (smith_raw_idx, kept_raw_indices, select_raw_indices)
        self._rest_map: tuple[int, list[int], list[int]] | None = None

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
        self._inner.close()

    def abandon(self) -> None:
        self._rest_map = None
        self._inner.abandon()

    def reset(self, *args, **kwargs) -> Frame:
        self._rest_map = None
        return self._wrap(self._inner.reset(*args, **kwargs))

    def reset_with(self, cmd: ResetCmd) -> Frame:
        self._rest_map = None
        return self._wrap(self._inner.reset_with(cmd))

    def step(self, action_index: int, *, step_id: int | None = None) -> Frame:
        if self._rest_map is None:
            return self._wrap(self._inner.step(action_index, step_id=step_id))

        smith_raw_idx, kept_raw_indices, select_raw_indices = self._rest_map
        self._rest_map = None

        if action_index < len(kept_raw_indices):
            raw_idx = kept_raw_indices[action_index]
            return self._wrap(self._inner.step(raw_idx, step_id=step_id))

        # Atomic SMITH macro: CLICK_SMITH -> SELECT_CARD -> CONFIRM (if prompted)
        card_raw_idx = select_raw_indices[action_index - len(kept_raw_indices)]
        f_sel = self._inner.step(smith_raw_idx)
        if f_sel.is_terminal or Kind(f_sel.kind) != Kind.CARD_SELECT:
            return self._wrap(f_sel)

        f_after = self._inner.step(card_raw_idx)
        if not f_after.is_terminal and Kind(f_after.kind) == Kind.CARD_SELECT:
            confirm_idx = self._find_verb(f_after, Verb.CONFIRM_SELECTION)
            if confirm_idx is not None:
                f_after = self._inner.step(confirm_idx)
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
        if frame.is_terminal or Kind(frame.kind) != Kind.REST:
            return frame

        smith_idx = self._find_smith_action(frame)
        if smith_idx is None:
            return frame

        # Peek SMITH screen to get exact upgradable card actions & upgrade-preview CARDS table
        f_smith = self._inner.step(smith_idx)
        if f_smith.is_terminal or Kind(f_smith.kind) != Kind.CARD_SELECT:
            return f_smith

        cancel_idx = self._find_verb(f_smith, Verb.CANCEL)
        select_indices = [
            i for i in range(f_smith.n_actions)
            if int(f_smith.actions[i][0]) == int(Verb.SELECT_CARD)
        ]
        if cancel_idx is None or not select_indices:
            return f_smith

        # Return cleanly to REST (zero game-state side effect)
        f_back = self._inner.step(cancel_idx)
        if f_back.is_terminal or Kind(f_back.kind) != Kind.REST:
            return f_back

        smith_idx_back = self._find_smith_action(f_back)
        if smith_idx_back is None:
            return f_back

        kept_indices = [i for i in range(f_back.n_actions) if i != smith_idx_back]
        new_actions = np.stack(
            [f_back.actions[i] for i in kept_indices]
            + [f_smith.actions[i] for i in select_indices],
            axis=0,
        )
        f_back.tables[Table.CARDS] = f_smith.tables[Table.CARDS]
        f_back.tables[Table.ACTIONS] = new_actions
        self._rest_map = (smith_idx_back, kept_indices, select_indices)
        return f_back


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

