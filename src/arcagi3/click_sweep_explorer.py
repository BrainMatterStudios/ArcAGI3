"""Bounded specialist for click-only ARC-AGI-3 levels.

The banked SalienceExplorer is still the fallback. This specialist activates only when the
environment exposes ACTION6 and no movement/simple action other than optional ACTION7. In that
case it sweeps unique salient object-click coordinates per level instead of rebuilding a graph
whose different post-click animation states can cause many repeated clicks on the same object.
"""
from __future__ import annotations

import numpy as np

from . import perception as P
from .salience_explorer import SalienceExplorer

SIMPLE_MOVE_IDS = {1, 2, 3, 4, 5}


class ClickSweepExplorer:
    def __init__(self, seed: int = 0, trust_threshold: int = 3, border_mask: int = 2,
                 max_click_targets: int = 192, coarse_grid_step: int = 8,
                 fallback_after: int = 6000) -> None:
        self.base = SalienceExplorer(seed=seed, trust_threshold=trust_threshold,
                                     border_mask=border_mask)
        self.rng = np.random.default_rng(seed)
        self.max_click_targets = max(1, int(max_click_targets))
        self.coarse_grid_step = max(0, int(coarse_grid_step))
        self.fallback_after = max(1, int(fallback_after))
        self.level = 0
        self.actions_level = 0
        self.clicked: set[tuple[int, int]] = set()
        self.n_sweep_picks = 0

    @property
    def gs(self):
        return self.base.gs

    def __len__(self):
        return len(self.base)

    def decide(self, grid, gstate_terminal, gstate_notplayed, levels, available):
        if gstate_terminal or gstate_notplayed:
            self._reset_level(levels)
            return self.base.decide(grid, gstate_terminal, gstate_notplayed, levels, available)
        if levels != self.level:
            self._reset_level(levels)

        avail = set(int(a) for a in (available or []))
        click_only = 6 in avail and not (avail & SIMPLE_MOVE_IDS)
        if not click_only or self.actions_level >= self.fallback_after:
            tok = self.base.decide(grid, gstate_terminal, gstate_notplayed, levels, available)
            if tok[0] != "reset":
                self.actions_level += 1
            return tok

        # Keep the fallback graph informed so later handoff does not start cold.
        self.base.decide(grid, gstate_terminal, gstate_notplayed, levels, available)
        tok = self._next_click(grid)
        self.actions_level += 1
        self.n_sweep_picks += 1
        return tok

    def _reset_level(self, levels: int) -> None:
        self.level = int(levels or 0)
        self.actions_level = 0
        self.clicked.clear()

    def _next_click(self, grid):
        grid = np.asarray(grid, dtype=np.int8)
        for x, y, _prio in P.salient_click_targets(
            grid,
            max_targets=self.max_click_targets,
            coarse_grid_step=self.coarse_grid_step,
        ):
            k = (int(x), int(y))
            if k not in self.clicked:
                self.clicked.add(k)
                return ("C", k[0], k[1])
        # If all currently visible candidates were tried, allow a second pass but prefer a
        # deterministic low-priority lattice point to avoid getting stuck on one object.
        self.clicked.clear()
        cands = P.salient_click_targets(
            grid,
            max_targets=self.max_click_targets,
            coarse_grid_step=self.coarse_grid_step,
        )
        if not cands:
            return ("C", 32, 32)
        x, y, _prio = cands[int(self.rng.integers(0, len(cands)))]
        self.clicked.add((int(x), int(y)))
        return ("C", int(x), int(y))
