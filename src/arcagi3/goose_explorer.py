"""Standalone StochasticGoose-style action learner.

This policy intentionally does not use SalienceExplorer. It follows the public reference
design more closely: a CNN predicts which simple action or click coordinate will change the
frame, samples stochastically from that 5+4096 action space, and trains online from raw
frame-change labels. It is an experiment lane, not the protected submission default.
"""
from __future__ import annotations

from collections import deque
import hashlib
import time

import numpy as np

from . import perception as P

SIMPLE_IDS = [1, 2, 3, 4, 5]
GRID = 64
NUM_COLORS = 16


def _select_device(allow_cpu: bool = False, allow_mps: bool = False):
    try:
        import torch
    except Exception:
        return None, None
    try:
        if torch.cuda.is_available():
            dev = torch.device("cuda:0")
            _x = torch.zeros((8, 8), device=dev)
            float((_x @ _x).sum().item())
            return torch, dev
    except Exception:
        pass
    if allow_mps:
        try:
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                dev = torch.device("mps")
                _x = torch.zeros((8, 8), device=dev)
                float((_x @ _x).sum().item())
                return torch, dev
        except Exception:
            pass
    if allow_cpu:
        try:
            dev = torch.device("cpu")
            _x = torch.zeros((4, 4), device=dev)
            float((_x @ _x).sum().item())
            return torch, dev
        except Exception:
            return torch, None
    return torch, None


def _build_action_model(torch, device):
    nn = torch.nn
    functional = torch.nn.functional

    class ActionModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(NUM_COLORS, 32, kernel_size=3, padding=1)
            self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
            self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
            self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)

            self.action_pool = nn.MaxPool2d(4, 4)
            self.action_fc = nn.Linear(256 * 16 * 16, 512)
            self.action_head = nn.Linear(512, len(SIMPLE_IDS))

            self.coord_conv1 = nn.Conv2d(256, 128, kernel_size=3, padding=1)
            self.coord_conv2 = nn.Conv2d(128, 64, kernel_size=3, padding=1)
            self.coord_conv3 = nn.Conv2d(64, 32, kernel_size=1)
            self.coord_conv4 = nn.Conv2d(32, 1, kernel_size=1)
            self.dropout = nn.Dropout(0.2)

        def forward(self, x):
            x = functional.relu(self.conv1(x))
            x = functional.relu(self.conv2(x))
            x = functional.relu(self.conv3(x))
            conv = functional.relu(self.conv4(x))

            a = self.action_pool(conv)
            a = a.reshape(a.size(0), -1)
            a = functional.relu(self.action_fc(a))
            a = self.dropout(a)
            action_logits = self.action_head(a)

            c = functional.relu(self.coord_conv1(conv))
            c = functional.relu(self.coord_conv2(c))
            c = functional.relu(self.coord_conv3(c))
            coord_logits = self.coord_conv4(c).reshape(c.size(0), -1)
            return torch.cat([action_logits, coord_logits], dim=1)

    return ActionModel().to(device)


class GooseActionExplorer:
    def __init__(self, seed: int = 0, allow_cpu: bool = False, allow_mps: bool = False,
                 batch_size: int = 64, train_frequency: int = 5,
                 max_buffer: int = 200_000, reset_model_on_level: bool = True,
                 max_action_seconds: float | None = None) -> None:
        self.seed = int(seed)
        self.rng = np.random.default_rng(seed)
        self.batch_size = max(1, int(batch_size))
        self.train_frequency = max(1, int(train_frequency))
        self.max_buffer = max(1, int(max_buffer))
        self.reset_model_on_level = bool(reset_model_on_level)
        self.max_action_seconds = max_action_seconds
        self._torch, self._dev = _select_device(allow_cpu=allow_cpu, allow_mps=allow_mps)
        self.device_kind = self._dev.type if self._dev is not None else "none"
        self.usable = self._torch is not None and self._dev is not None
        self.model = None
        self.optimizer = None
        self.buffer = deque(maxlen=self.max_buffer)
        self.hashes: set[str] = set()
        self.prev_frame = None
        self.prev_action_idx = None
        self.level = -1
        self.action_counter = 0
        self.n_model_actions = 0
        self.n_trains = 0
        self._start = time.time()
        if self.usable:
            try:
                self._torch.manual_seed(seed)
                self._reset_model()
            except Exception:
                self.usable = False

    @property
    def gs(self):
        return self

    @property
    def wm(self):
        return {}

    def __len__(self):
        return len(self.buffer)

    def decide(self, grid, gstate_terminal, gstate_notplayed, levels, available):
        if gstate_terminal or gstate_notplayed:
            self.prev_frame = None
            self.prev_action_idx = None
            return ("reset",)
        levels = int(levels or 0)
        if levels != self.level:
            self.level = levels
            self.buffer.clear()
            self.hashes.clear()
            self.prev_frame = None
            self.prev_action_idx = None
            if self.reset_model_on_level:
                self._reset_model()
        if (not self.usable or self.model is None or
                (self.max_action_seconds is not None
                 and time.time() - self._start > self.max_action_seconds)):
            return self._random_action(available)

        try:
            frame = self._frame_to_numpy(grid)
            current = self._onehot_tensor(frame)
            current_np = current.detach().cpu().numpy().astype(bool)
            if self.prev_frame is not None and self.prev_action_idx is not None:
                self._observe(current_np)
            token, action_idx = self._sample_action(current, available)
            self.prev_frame = current_np
            self.prev_action_idx = action_idx
            self.action_counter += 1
            if self.action_counter % self.train_frequency == 0:
                self._train_step()
            self.n_model_actions += 1
            return token
        except Exception:
            self.usable = False
            return self._random_action(available)

    def _reset_model(self):
        if not self.usable:
            return
        self.model = _build_action_model(self._torch, self._dev)
        self.optimizer = self._torch.optim.Adam(self.model.parameters(), lr=1e-4)

    def _frame_to_numpy(self, grid):
        g = np.asarray(grid, dtype=np.int64)
        if g.ndim == 3:
            g = g[-1]
        if g.shape != (GRID, GRID):
            raise ValueError(f"unexpected grid shape {g.shape}")
        return np.clip(g, 0, NUM_COLORS - 1)

    def _onehot_tensor(self, grid):
        return self._torch.as_tensor(P.encode_onehot(grid), dtype=self._torch.float32,
                                     device=self._dev)

    def _observe(self, current_np):
        h = self._experience_hash(self.prev_frame, self.prev_action_idx)
        if h in self.hashes:
            return
        changed = not np.array_equal(self.prev_frame, current_np)
        self.buffer.append({
            "state": self.prev_frame,
            "action_idx": int(self.prev_action_idx),
            "reward": 1.0 if changed else 0.0,
        })
        self.hashes.add(h)

    def _experience_hash(self, frame, action_idx):
        return hashlib.md5(frame.tobytes() + str(int(action_idx)).encode()).hexdigest()

    def _sample_action(self, current, available):
        with self._torch.no_grad():
            logits = self.model(current.unsqueeze(0)).squeeze(0)
            action_logits = logits[:len(SIMPLE_IDS)].clone()
            coord_logits = logits[len(SIMPLE_IDS):].clone()
            avail = set(int(a) for a in (available or []))
            if avail:
                mask = self._torch.full_like(action_logits, float("-inf"))
                click_available = 6 in avail
                for aid in SIMPLE_IDS:
                    if aid in avail:
                        mask[SIMPLE_IDS.index(aid)] = 0.0
                action_logits = action_logits + mask
                if not click_available:
                    coord_logits = self._torch.full_like(coord_logits, float("-inf"))
            action_probs = self._torch.sigmoid(action_logits)
            coord_probs = self._torch.sigmoid(coord_logits) / (GRID * GRID)
            probs = self._torch.cat([action_probs, coord_probs])
            total = probs.sum()
            if not self._torch.isfinite(total) or float(total.item()) <= 0:
                return self._random_action(available), 0
            probs = (probs / total).detach().cpu().numpy()
        idx = int(self.rng.choice(len(probs), p=probs))
        if idx < len(SIMPLE_IDS):
            aid = SIMPLE_IDS[idx]
            return ("S", aid), idx
        coord_idx = idx - len(SIMPLE_IDS)
        y = coord_idx // GRID
        x = coord_idx % GRID
        return ("C", int(x), int(y)), idx

    def _train_step(self):
        if not self.usable or self.model is None or len(self.buffer) < self.batch_size:
            return
        torch = self._torch
        try:
            idx = self.rng.choice(len(self.buffer), self.batch_size, replace=False)
            batch = [self.buffer[int(i)] for i in idx]
            states = torch.as_tensor(np.stack([b["state"] for b in batch]),
                                     dtype=torch.float32, device=self._dev)
            action_idx = torch.as_tensor([b["action_idx"] for b in batch],
                                         dtype=torch.long, device=self._dev)
            rewards = torch.as_tensor([b["reward"] for b in batch],
                                      dtype=torch.float32, device=self._dev)
            logits = self.model(states)
            selected = logits.gather(1, action_idx.unsqueeze(1)).squeeze(1)
            main_loss = torch.nn.functional.binary_cross_entropy_with_logits(selected, rewards)
            probs = torch.sigmoid(logits)
            action_entropy = probs[:, :len(SIMPLE_IDS)].mean()
            coord_entropy = probs[:, len(SIMPLE_IDS):].mean()
            loss = main_loss - 0.0001 * action_entropy - 0.00001 * coord_entropy
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            self.n_trains += 1
        except Exception:
            self.usable = False

    def _random_action(self, available):
        avail = [int(a) for a in (available or []) if int(a) in SIMPLE_IDS or int(a) == 6]
        if not avail:
            return ("S", 1)
        aid = int(self.rng.choice(avail))
        if aid == 6:
            return ("C", int(self.rng.integers(0, GRID)), int(self.rng.integers(0, GRID)))
        return ("S", aid)
