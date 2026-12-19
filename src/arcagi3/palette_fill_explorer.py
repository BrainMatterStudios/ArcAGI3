"""Structured palette/slot UI explorer.

Experimental specialist for screens like sb26: bottom color swatches, a central target/fill
area, and simple confirm-like actions. It is intentionally bounded and falls back to the
salience floor when the signature is absent or the scripted UI search is exhausted.
"""

from __future__ import annotations

from . import perception as P
from .salience_explorer import SalienceExplorer


class PaletteFillExplorer:
    def __init__(self, seed: int = 0, trust_threshold: int = 2, border_mask: int = 2,
                 max_click_targets: int = 96, coarse_grid_step: int = 8,
                 fallback_after: int = 6000) -> None:
        self.base = SalienceExplorer(
            seed=seed,
            trust_threshold=trust_threshold,
            border_mask=border_mask,
            max_click_targets=max_click_targets,
            coarse_grid_step=coarse_grid_step,
        )
        self.level = -1
        self.actions_level = 0
        self.plan: list[tuple] = []
        self.fallback_after = max(1, int(fallback_after))
        self.n_palette_actions = 0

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
            self.actions_level = 0
            return self.base.decide(grid, gstate_terminal, gstate_notplayed, levels, available)
        if levels != self.level:
            self.level = levels
            self.actions_level = 0
            self.plan = []

        if self.actions_level < self.fallback_after and self._palette_signature(grid, available):
            if not self.plan:
                self.plan = self._build_plan(grid)
            if self.plan:
                self.actions_level += 1
                self.n_palette_actions += 1
                return self.plan.pop(0)

        tok = self.base.decide(grid, gstate_terminal, gstate_notplayed, levels, available)
        if tok[0] != "reset":
            self.actions_level += 1
        return tok

    def _palette_signature(self, grid, available) -> bool:
        avail = set(int(a) for a in (available or []))
        if 6 not in avail or not ({5, 7} & avail):
            return False
        bg = P.detect_background(grid)
        objs = P.connected_components(grid, background=bg)
        swatches = [o for o in objs if o.bbox[0] >= 52 and 10 <= o.size <= 30]
        central = [o for o in objs if 18 <= o.bbox[0] <= 40 and 12 <= o.bbox[1] <= 50 and o.size >= 40]
        top = [o for o in objs if o.bbox[0] <= 8 and 10 <= o.size <= 100]
        return len(swatches) >= 3 and bool(central) and len(top) >= 2

    def _build_plan(self, grid):
        bg = P.detect_background(grid)
        objs = P.connected_components(grid, background=bg)
        swatches = []
        targets = []
        top_targets = []
        for o in objs:
            r, c = o.centroid
            x, y = int(round(c)), int(round(r))
            if o.bbox[0] >= 52 and 10 <= o.size <= 30:
                swatches.append((x, y, o.color, o.bbox))
            if 18 <= o.bbox[0] <= 40 and 12 <= o.bbox[1] <= 50 and o.size >= 4:
                targets.append((x, y, o.color, o.bbox))
            if o.bbox[0] <= 8 and 10 <= o.size <= 100:
                top_targets.append((x, y, o.color, o.bbox))

        swatches.sort(key=lambda p: (p[1], p[0], p[2], p[3]))
        targets.sort(key=lambda p: (p[1], p[0], p[2], p[3]))
        top_targets.sort(key=lambda p: (p[1], p[0], p[2], p[3]))

        plan: list[tuple] = []
        click_targets = [(x, y) for x, y, *_ in targets[:12]]
        # Include coarse positions across the central panel; some widgets use click position
        # inside a single large component rather than component centroids.
        if targets:
            r0 = min(t[3][0] for t in targets)
            c0 = min(t[3][1] for t in targets)
            r1 = max(t[3][2] for t in targets)
            c1 = max(t[3][3] for t in targets)
            mid_y = (r0 + r1) // 2
            for x in range(c0 + 3, c1 + 1, max(3, (c1 - c0 + 1) // 4)):
                click_targets.append((x, mid_y))
        click_targets.extend((x, y) for x, y, *_ in top_targets[:8])

        seen = set()
        dedup_targets = []
        for x, y in click_targets:
            if (x, y) not in seen:
                seen.add((x, y))
                dedup_targets.append((x, y))

        for sx, sy, *_ in swatches:
            for tx, ty in dedup_targets:
                plan.append(("C", sx, sy))
                plan.append(("C", tx, ty))
                plan.append(("S", 7))
                plan.append(("S", 5))

        # Try a few full assignment passes in visual order before handoff.
        for target_order in (dedup_targets, list(reversed(dedup_targets))):
            for sx, sy, *_ in swatches:
                for tx, ty in target_order[:4]:
                    plan.append(("C", sx, sy))
                    plan.append(("C", tx, ty))
            plan.append(("S", 7))
            plan.append(("S", 5))
        return plan[: self.fallback_after]
