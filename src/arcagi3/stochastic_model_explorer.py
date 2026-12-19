"""Stochastic online action-effect explorer.

This is an isolated experiment lane inspired by the public StochasticGoose action learner:
learn online which actions cause frame changes, then *sample* from the learned scores instead
of taking a deterministic argmax. The SalienceExplorer graph, reward exploitation, frontier
BFS, HUD mask, suspicion filter, and reset logic remain the execution backbone.
"""
from __future__ import annotations

import numpy as np

from .online_model import OnlineActionEffectModel
from .salience_explorer import SalienceExplorer, MAX_TIER


class StochasticModelExplorer(SalienceExplorer):
    def __init__(self, seed: int = 0, trust_threshold: int = 3, border_mask: int = 2,
                 temperature: float = 0.75, min_model_steps: int = 8,
                 label_mode: str = "raw", allow_cpu: bool = False, allow_mps: bool = False,
                 no_change_limit: int = 16, non_novel_limit: int = 32,
                 tier_agnostic: bool = False, **model_kw) -> None:
        super().__init__(seed=seed, trust_threshold=trust_threshold, border_mask=border_mask)
        self.model = OnlineActionEffectModel(seed=seed, allow_cpu=allow_cpu,
                                             allow_mps=allow_mps, **model_kw)
        self.temperature = max(float(temperature), 1e-3)
        self.min_model_steps = max(0, int(min_model_steps))
        self.label_mode = label_mode
        self.no_change_limit = max(1, int(no_change_limit))
        self.non_novel_limit = max(1, int(non_novel_limit))
        self.tier_agnostic = bool(tier_agnostic)
        self._cur_grid = None
        self._prev_grid = None
        self._model_level = 0
        self._last_model_pick = False
        self._model_off_level = False
        self._model_no_change = 0
        self._model_non_novel = 0
        self.n_model_picks = 0
        self.model_disable_reason = ""

    def decide(self, grid, gstate_terminal, gstate_notplayed, levels, available):
        try:
            grid = np.asarray(grid, dtype=np.int8)
        except Exception:
            pass
        self._cur_grid = grid
        if levels != self._model_level:
            self._model_level = levels
            self._model_off_level = False
            self._last_model_pick = False
            self._model_no_change = 0
            self._model_non_novel = 0
            self.model_disable_reason = ""
            try:
                self.model.reset_level()
            except Exception:
                pass
        token = super().decide(grid, gstate_terminal, gstate_notplayed, levels, available)
        if token[0] == "reset" or gstate_terminal or gstate_notplayed:
            self._prev_grid = None
        else:
            self._prev_grid = np.asarray(grid, dtype=np.int8).copy()
        return token

    def _record(self, key, action, next_key, reward, cands, terminal):
        was_known = next_key in self.nodes
        super()._record(key, action, next_key, reward, cands, terminal)
        if self._prev_grid is None:
            return
        masked_changed = key != next_key
        raw_changed = False
        try:
            raw_changed = not np.array_equal(self._prev_grid, self._cur_grid)
        except Exception:
            raw_changed = bool(masked_changed)
        changed = raw_changed if self.label_mode == "raw" else bool(masked_changed)
        if self._last_model_pick:
            self._observe_model_outcome(changed=changed, was_known=was_known)
        try:
            self.model.observe(self._prev_grid, action, bool(changed))
        except Exception:
            pass

    def _choose(self, cur, just_reset: bool = False):
        self._last_model_pick = False
        if (not self.model.usable) or self._model_off_level:
            return super()._choose(cur, just_reset=just_reset)
        node = self.nodes.get(cur)
        if node is None:
            return super()._choose(cur, just_reset=just_reset)

        ra = node.reward_action()
        if ra is not None:
            return ra
        if self.plan:
            if self._expect is not None and cur != self._expect:
                self.plan = []
            else:
                return self.plan.pop(0)

        if self.tier_agnostic:
            local = node.untried_le(MAX_TIER)
        else:
            local = node.untried_le(self.active_group)
            if local:
                mp = min(node.tier.get(a, 0) for a in local)
                local = [a for a in local if node.tier.get(a, 0) == mp]
        if local:
            pick = self.model.sample(self._cur_grid, local, self.rng,
                                     temperature=self.temperature,
                                     min_steps=self.min_model_steps)
            if pick is not None and pick in local:
                self.n_model_picks += 1
                self._last_model_pick = True
                return pick

        return super()._choose(cur, just_reset=just_reset)

    def _observe_model_outcome(self, *, changed: bool, was_known: bool) -> None:
        if changed:
            self._model_no_change = 0
        else:
            self._model_no_change += 1
        if was_known:
            self._model_non_novel += 1
        else:
            self._model_non_novel = 0
        if self._model_no_change >= self.no_change_limit:
            self._disable_model("no_change")
        elif self._model_non_novel >= self.non_novel_limit:
            self._disable_model("non_novel")

    def _disable_model(self, reason: str) -> None:
        self._model_off_level = True
        self.model_disable_reason = reason
