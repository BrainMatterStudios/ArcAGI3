"""SalienceExplorer wrapper that resets graph memory after each completed level."""
from __future__ import annotations

from .salience_explorer import SalienceExplorer


class LevelResetSalience:
    def __init__(self, seed: int = 0, **kw) -> None:
        self.seed = int(seed)
        self.kw = kw
        self.level = 0
        self.policy = self._make()
        self.resets_on_level = 0

    @property
    def gs(self):
        return self.policy.gs

    def __len__(self):
        return len(self.policy)

    def _make(self):
        return SalienceExplorer(seed=self.seed + self.level, **self.kw)

    def decide(self, grid, gstate_terminal, gstate_notplayed, levels, available):
        levels = int(levels or 0)
        if levels != self.level:
            self.level = levels
            self.policy = self._make()
            self.resets_on_level += 1
        return self.policy.decide(grid, gstate_terminal, gstate_notplayed, levels, available)
