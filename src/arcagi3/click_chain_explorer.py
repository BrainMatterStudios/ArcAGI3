"""Click-chain specialist for click-only sequence puzzles.

Some click-only ARC-AGI-3 games appear to require a sequence of object clicks. A non-reward
click that changes the visual state is often a useful prefix, but the base SalienceExplorer
only exploits reward-bearing edges. This subclass is deliberately bounded: it changes action
selection only while ACTION6 is available and movement/simple actions are not.
"""
from __future__ import annotations

from .salience_explorer import SalienceExplorer

SIMPLE_MOVE_IDS = {1, 2, 3, 4, 5}


class ClickChainExplorer(SalienceExplorer):
    def __init__(self, *args, chain_limit: int = 80, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.chain_limit = max(1, int(chain_limit))
        self._click_chain_mode = False
        self._chain_steps = 0
        self.n_chain_picks = 0

    def decide(self, grid, gstate_terminal, gstate_notplayed, levels, available):
        avail = set(int(a) for a in (available or []))
        self._click_chain_mode = 6 in avail and not (avail & SIMPLE_MOVE_IDS)
        if gstate_terminal or gstate_notplayed:
            self._chain_steps = 0
        return super().decide(grid, gstate_terminal, gstate_notplayed, levels, available)

    def _choose(self, cur, just_reset: bool = False):
        if not self._click_chain_mode:
            return super()._choose(cur, just_reset=just_reset)
        node = self.nodes.get(cur)
        if node is None:
            return super()._choose(cur, just_reset=just_reset)

        ra = node.reward_action()
        if ra is not None:
            self._chain_steps = 0
            return ra

        pick = self._chain_edge(cur)
        if pick is not None:
            self._chain_steps += 1
            self.n_chain_picks += 1
            return pick

        out = super()._choose(cur, just_reset=just_reset)
        if out[0] == "reset":
            self._chain_steps = 0
        return out

    def _chain_edge(self, cur):
        if self._chain_steps >= self.chain_limit:
            return None
        node = self.nodes.get(cur)
        if node is None:
            return None
        ranked = []
        for a, (nk, reward) in node.edges.items():
            if a[0] != "C" or reward > 0 or nk == cur:
                continue
            nn = self.nodes.get(nk)
            if nn is None or nn.terminal:
                continue
            # Prefer edges into states with remaining low-tier click frontier and fewer visits.
            frontier = 0
            for p in range(10):
                if nn.has_untried_le(p):
                    frontier = 10 - p
                    break
            if frontier <= 0:
                continue
            ranked.append((-frontier, nn.visits, node.tier.get(a, 9), a))
        if not ranked:
            return None
        ranked.sort()
        return ranked[0][3]
