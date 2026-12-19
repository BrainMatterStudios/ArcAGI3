"""SalienceExplorer variant that treats ACTION7 as a simple action when available.

This is an experiment for public games whose action spaces include non-click ACTION7.
The base SalienceExplorer only explores ACTION1..ACTION5 plus ACTION6 clicks, so ACTION7
is invisible even when the environment advertises it.
"""

from __future__ import annotations

from . import perception as P
from .salience_explorer import SalienceExplorer

EXTENDED_SIMPLE_IDS = [1, 2, 3, 4, 5, 7]


class ExtendedActionSalience(SalienceExplorer):
    def _candidates(self, grid, available):
        avail = set(int(a) for a in (available or []))
        cands = []
        for aid in EXTENDED_SIMPLE_IDS:
            if aid in avail:
                cands.append((("S", aid), 0))
        if 6 in avail:
            for x, y, prio in P.salient_click_targets(
                grid,
                max_targets=self.max_click_targets,
                coarse_grid_step=self.coarse_grid_step,
            ):
                cands.append((("C", int(x), int(y)), int(prio)))
        return cands
