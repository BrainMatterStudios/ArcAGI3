"""Guarded portfolio wrapper over the v11 salience floor.

The default policy remains SalienceExplorer. This module adds narrow specialists that
activate only on strong visual/action signatures and otherwise delegate to salience.
"""

from __future__ import annotations

from . import perception as P
from .salience_explorer import SalienceExplorer


class PortfolioPolicy:
    def __init__(self, seed: int = 0, trust_threshold: int = 2, border_mask: int = 2,
                 max_click_targets: int = 96, coarse_grid_step: int = 8,
                 sage_mode: str = "off") -> None:
        self.base = SalienceExplorer(
            seed=seed,
            trust_threshold=trust_threshold,
            border_mask=border_mask,
            max_click_targets=max_click_targets,
            coarse_grid_step=coarse_grid_step,
            sage_mode=sage_mode,
        )
        self.level = -1
        self.plan: list[tuple[str, int, int] | tuple[str, int]] = []
        self.specialist_level: int | None = None
        self.disabled_levels: set[int] = set()
        self.prev_levels = 0
        self.n_specialist_actions = 0

    @property
    def gs(self):
        return self.base.gs

    @property
    def sage_opportunities(self):
        return getattr(self.base, "sage_opportunities", 0)

    def __len__(self):
        return len(self.base)

    def decide(self, grid, gstate_terminal, gstate_notplayed, levels, available):
        levels = int(levels or 0)
        if gstate_terminal or gstate_notplayed:
            self.plan = []
            self.specialist_level = None
            self.prev_levels = levels
            return self.base.decide(grid, gstate_terminal, gstate_notplayed, levels, available)

        if levels != self.level:
            self.level = levels
            self.plan = []
            self.specialist_level = None

        if levels > self.prev_levels:
            self.plan = []
            self.specialist_level = None
        self.prev_levels = levels

        avail = set(int(a) for a in (available or []))
        if levels not in self.disabled_levels and self._click_grid_signature(grid, avail):
            if not self.plan and self.specialist_level != levels:
                self.plan = self._special_component_click_plan(grid)
                self.specialist_level = levels
                if not self.plan:
                    self.disabled_levels.add(levels)
            if self.plan:
                tok = self.plan.pop(0)
                self.n_specialist_actions += 1
                return tok
            self.disabled_levels.add(levels)

        return self.base.decide(grid, gstate_terminal, gstate_notplayed, levels, available)

    def _click_grid_signature(self, grid, avail: set[int]) -> bool:
        if avail != {6}:
            return False
        bg = P.detect_background(grid)
        objs = P.connected_components(grid, background=bg)
        small_tiles = 0
        rare_special = 0
        color_counts: dict[int, int] = {}
        for o in objs:
            color_counts[o.color] = color_counts.get(o.color, 0) + 1
        for o in objs:
            if 8 <= o.size <= 20 and color_counts.get(o.color, 0) >= 12:
                small_tiles += 1
            if o.size <= 80 and color_counts.get(o.color, 0) <= 8:
                rare_special += 1
        return small_tiles >= 20 and rare_special >= 4

    def _special_component_click_plan(self, grid):
        bg = P.detect_background(grid)
        objs = P.connected_components(grid, background=bg)
        color_counts: dict[int, int] = {}
        for o in objs:
            color_counts[o.color] = color_counts.get(o.color, 0) + 1
        clicks = []
        for o in objs:
            if o.color == bg:
                continue
            if o.size > 160:
                continue
            # Repeated equal-sized board tiles are the puzzle canvas, not the controls.
            if color_counts.get(o.color, 0) > 12 and o.size >= 8:
                continue
            r, c = o.centroid
            clicks.append((int(round(c)), int(round(r)), o.color, o.size, o.bbox))
        clicks.sort(key=lambda p: (p[1], p[0], p[2], p[3], p[4]))
        # Bound the override. If this does not level up quickly, fallback gets control.
        return [("C", x, y) for x, y, *_ in clicks[:24]]
