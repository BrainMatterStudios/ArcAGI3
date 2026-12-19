"""Multi-seed SalienceExplorer fallback wrapper.

Starts with a candidate high-scoring seed, but if a level stalls for too long, resets the
environment and restarts exploration with the next seed. This is a conservative way to test
whether seed-6 public gains can coexist with seed-0 robustness on fragile local push-like
mechanics. No game IDs, colors, or coordinates are hardcoded.
"""

from __future__ import annotations

from .salience_explorer import SalienceExplorer


class MultiSeedSalience:
    def __init__(self, seeds=(6, 0), stall_actions: int = 5000,
                 count_resets: bool = False, **kw) -> None:
        self.seeds = tuple(int(s) for s in seeds) or (0,)
        self.stall_actions = max(1, int(stall_actions))
        self.count_resets = bool(count_resets)
        self.kw = kw
        self.index = 0
        self.policy = self._make()
        self.actions_this_level = 0
        self.prev_levels = 0
        self.switches = 0

    @property
    def gs(self):
        return self.policy.gs

    def __len__(self):
        return len(self.policy)

    def _make(self):
        return SalienceExplorer(seed=self.seeds[self.index], **self.kw)

    def decide(self, grid, gstate_terminal, gstate_notplayed, levels, available):
        if gstate_terminal or gstate_notplayed:
            return self.policy.decide(grid, gstate_terminal, gstate_notplayed, levels, available)
        if levels != self.prev_levels:
            self.prev_levels = levels
            self.actions_this_level = 0
        if self.actions_this_level >= self.stall_actions and self.index + 1 < len(self.seeds):
            self.index += 1
            self.switches += 1
            self.actions_this_level = 0
            self.policy = self._make()
            self.prev_levels = levels
            return ("reset",)
        tok = self.policy.decide(grid, gstate_terminal, gstate_notplayed, levels, available)
        if tok[0] != "reset" or self.count_resets:
            self.actions_this_level += 1
        return tok
