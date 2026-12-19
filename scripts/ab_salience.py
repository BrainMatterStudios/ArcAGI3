"""A/B real-game sweep: run a policy over live ARC-AGI-3 games and report levels.

Usage:
  PYTHONPATH=src python scripts/ab_salience.py <policy> <budget> [game_prefixes...]
    policy: salience | portfolio | palettefill | extended | reactive | wm | online | primary | stochastic | goose | clicksweep | clickchain | levelreset | multiseed
  e.g. PYTHONPATH=src python scripts/ab_salience.py salience 30000 tu93 vc33

With no prefixes it sweeps ALL public games. Prints per-game levels + a TOTAL line.
NORMAL mode plays locally after fetching env metadata from the live API (key in .env).
"""
import logging
import sys
import time

from dotenv import load_dotenv

load_dotenv()
from arc_agi import Arcade, OperationMode  # noqa: E402
from arcengine import GameAction, GameState  # noqa: E402

from arcagi3 import perception as P  # noqa: E402

logging.basicConfig(level=logging.ERROR)

POLICY = sys.argv[1] if len(sys.argv) > 1 else "salience"
BUDGET = int(sys.argv[2]) if len(sys.argv) > 2 else 30000
PREFIXES = sys.argv[3:]


import os  # noqa: E402

TRUST = int(os.getenv("TRUST", "3"))
BORDER = int(os.getenv("BORDER", "2"))
SAGE = os.getenv("ARCAGI3_SAGE", "off")
CONF = float(os.getenv("CONF", "0.55"))
TRAIN_EVERY = int(os.getenv("TRAIN_EVERY", "8"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "64"))
SEED = int(os.getenv("SEED", "0"))
MAX_CLICK_TARGETS = int(os.getenv("MAX_CLICK_TARGETS", "96"))
COARSE_STEP = int(os.getenv("COARSE_STEP", "8"))


def make_policy():
    if POLICY == "reactive":
        from arcagi3.policy import HybridPolicy
        return HybridPolicy(seed=SEED)
    if POLICY == "wm":
        from arcagi3.wm_policy import make_policy
        return make_policy(seed=SEED)
    if POLICY == "online":
        from arcagi3.online_explorer import OnlineLearningExplorer
        return OnlineLearningExplorer(seed=SEED, trust_threshold=TRUST, border_mask=BORDER,
                                      conf_threshold=CONF,
                                      allow_cpu=bool(int(os.getenv("ALLOW_CPU", "0"))),
                                      allow_mps=bool(int(os.getenv("ALLOW_MPS", "0"))),
                                      train_every=TRAIN_EVERY, batch_size=BATCH_SIZE)
    if POLICY == "primary":
        from arcagi3.primary_model_explorer import PrimaryModelExplorer
        return PrimaryModelExplorer(seed=SEED, trust_threshold=TRUST, border_mask=BORDER,
                                    conf_threshold=CONF,
                                    allow_cpu=bool(int(os.getenv("ALLOW_CPU", "0"))),
                                    allow_mps=bool(int(os.getenv("ALLOW_MPS", "0"))),
                                    train_every=TRAIN_EVERY, batch_size=BATCH_SIZE)
    if POLICY == "stochastic":
        from arcagi3.stochastic_model_explorer import StochasticModelExplorer
        return StochasticModelExplorer(seed=SEED, trust_threshold=TRUST, border_mask=BORDER,
                                       temperature=float(os.getenv("TEMP", "0.75")),
                                       min_model_steps=int(os.getenv("MIN_MODEL_STEPS", "8")),
                                       label_mode=os.getenv("LABEL_MODE", "raw"),
                                       allow_cpu=bool(int(os.getenv("ALLOW_CPU", "0"))),
                                       allow_mps=bool(int(os.getenv("ALLOW_MPS", "0"))),
                                       tier_agnostic=bool(int(os.getenv("TIER_AGNOSTIC", "0"))),
                                       train_every=TRAIN_EVERY, batch_size=BATCH_SIZE)
    if POLICY == "goose":
        from arcagi3.goose_explorer import GooseActionExplorer
        return GooseActionExplorer(seed=SEED,
                                   allow_cpu=bool(int(os.getenv("ALLOW_CPU", "0"))),
                                   allow_mps=bool(int(os.getenv("ALLOW_MPS", "0"))),
                                   train_frequency=int(os.getenv("TRAIN_EVERY", "5")),
                                   batch_size=BATCH_SIZE,
                                   reset_model_on_level=bool(int(os.getenv("RESET_MODEL", "1"))))
    if POLICY == "clicksweep":
        from arcagi3.click_sweep_explorer import ClickSweepExplorer
        return ClickSweepExplorer(seed=SEED, trust_threshold=TRUST, border_mask=BORDER,
                                  max_click_targets=MAX_CLICK_TARGETS,
                                  coarse_grid_step=COARSE_STEP,
                                  fallback_after=int(os.getenv("FALLBACK_AFTER", "6000")))
    if POLICY == "clickchain":
        from arcagi3.click_chain_explorer import ClickChainExplorer
        return ClickChainExplorer(seed=SEED, trust_threshold=TRUST, border_mask=BORDER,
                                  max_click_targets=MAX_CLICK_TARGETS,
                                  coarse_grid_step=COARSE_STEP,
                                  chain_limit=int(os.getenv("CHAIN_LIMIT", "80")))
    if POLICY == "levelreset":
        from arcagi3.level_reset_salience import LevelResetSalience
        return LevelResetSalience(seed=SEED, trust_threshold=TRUST, border_mask=BORDER,
                                  max_click_targets=MAX_CLICK_TARGETS,
                                  coarse_grid_step=COARSE_STEP,
                                  sage_mode=SAGE)
    if POLICY == "multiseed":
        from arcagi3.multiseed_salience import MultiSeedSalience
        seeds = tuple(int(s) for s in os.getenv("MULTI_SEEDS", "6,0").split(","))
        stall = int(os.getenv("MULTI_STALL", "5000"))
        return MultiSeedSalience(seeds=seeds, stall_actions=stall,
                                 count_resets=bool(int(os.getenv("MULTI_COUNT_RESETS", "0"))),
                                 trust_threshold=TRUST, border_mask=BORDER,
                                 sage_mode=SAGE, max_click_targets=MAX_CLICK_TARGETS,
                                 coarse_grid_step=COARSE_STEP)
    if POLICY == "extended":
        from arcagi3.extended_action_salience import ExtendedActionSalience
        return ExtendedActionSalience(seed=SEED, trust_threshold=TRUST, border_mask=BORDER,
                                      sage_mode=SAGE, max_click_targets=MAX_CLICK_TARGETS,
                                      coarse_grid_step=COARSE_STEP)
    if POLICY == "portfolio":
        from arcagi3.portfolio_policy import PortfolioPolicy
        return PortfolioPolicy(seed=SEED, trust_threshold=TRUST, border_mask=BORDER,
                               sage_mode=SAGE, max_click_targets=MAX_CLICK_TARGETS,
                               coarse_grid_step=COARSE_STEP)
    if POLICY == "palettefill":
        from arcagi3.palette_fill_explorer import PaletteFillExplorer
        return PaletteFillExplorer(seed=SEED, trust_threshold=TRUST, border_mask=BORDER,
                                   max_click_targets=MAX_CLICK_TARGETS,
                                   coarse_grid_step=COARSE_STEP,
                                   fallback_after=int(os.getenv("FALLBACK_AFTER", "6000")))
    from arcagi3.salience_explorer import SalienceExplorer
    return SalienceExplorer(seed=SEED, trust_threshold=TRUST, border_mask=BORDER,
                            sage_mode=SAGE, max_click_targets=MAX_CLICK_TARGETS,
                            coarse_grid_step=COARSE_STEP)


client = Arcade(operation_mode=OperationMode.NORMAL, logger=logging.getLogger("t"))
envs = client.get_environments()
if PREFIXES:
    envs = [e for e in envs if any(e.game_id.startswith(p) for p in PREFIXES)]
card = client.open_scorecard(tags=[f"ab-{POLICY}"])

print(f"policy={POLICY} seed={SEED} trust={TRUST} border={BORDER} budget={BUDGET} games={len(envs)}",
      flush=True)
rows = []
t_all = time.time()
for e in envs:
    gid = e.game_id
    env = client.make(game_id=gid, scorecard_id=card)
    pol = make_policy()
    obs = env.reset()
    win_levels = int(obs.win_levels or 0)
    best = 0
    n = 0
    t0 = time.time()
    while n < BUDGET:
        if obs.state == GameState.WIN:
            break
        g = P.to_grid(obs.frame)
        tok = pol.decide(g, obs.state == GameState.GAME_OVER,
                         obs.state == GameState.NOT_PLAYED,
                         int(obs.levels_completed or 0), list(obs.available_actions or []))
        if tok[0] == "reset":
            obs = env.reset()
        elif tok[0] == "S":
            obs = env.step(GameAction.from_id(tok[1]))
        else:
            obs = env.step(GameAction.ACTION6, data={"x": tok[1], "y": tok[2]})
        n += 1
        best = max(best, int(obs.levels_completed or 0))
    dt = time.time() - t0
    states = len(pol) if hasattr(pol, "__len__") else -1
    rows.append((gid, best, win_levels, n, dt))
    sage = ""
    if hasattr(pol, "sage_opportunities"):
        sage = f"  sage_opp={pol.sage_opportunities}"
    model = ""
    if hasattr(pol, "model"):
        model = f"  model={getattr(pol.model, 'device_kind', 'none')} picks={getattr(pol, 'n_model_picks', getattr(pol, 'n_overrides', 0))}"
        reason = getattr(pol, "model_disable_reason", "")
        if reason:
            model += f" disabled={reason}"
    if hasattr(pol, "device_kind"):
        model += f"  device={getattr(pol, 'device_kind', 'none')} model_actions={getattr(pol, 'n_model_actions', 0)} trains={getattr(pol, 'n_trains', 0)}"
    if hasattr(pol, "switches"):
        model += f" switches={pol.switches}"
    print(f"  {gid:>12}  {best}/{win_levels}  actions={n}  states={states}  "
          f"({n/max(states,1):.1f} act/state)  {dt:.0f}s{sage}{model}", flush=True)

total = sum(b for _, b, _, _, _ in rows)
won = sum(1 for _, b, w, _, _ in rows if w and b >= w)
print(f"TOTAL levels={total}  wins={won}/{len(rows)}  elapsed={time.time()-t_all:.0f}s",
      flush=True)
