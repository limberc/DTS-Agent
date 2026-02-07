from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict
import random
import numpy as np
import torch


@dataclass
class Transition:
    obs: np.ndarray
    action: int
    reward: float
    next_obs: np.ndarray
    done: bool
    tid: int  # unique transition id, for oracle updates


class PERBuffer:
    """
    Prioritized Experience Replay with proportional prioritization.
    Supports updating priority by transition id (for Hindsight Experience Replay).
    """
    def __init__(self, capacity: int, alpha: float = 0.6, beta: float = 0.4, eps: float = 1e-6):
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.eps = eps
        self.buffer: List[Transition] = []
        self.priorities: List[float] = []
        self.next_idx = 0
        self.id2idx: Dict[int, int] = {}
        self._tid_counter = 0

    def push(self, obs, action, reward, next_obs, done, tid: Optional[int] = None):
        if tid is None:
            tid = self._next_tid()
        trans = Transition(obs=np.array(obs, dtype=np.float32),
                           action=int(action),
                           reward=float(reward),
                           next_obs=np.array(next_obs, dtype=np.float32),
                           done=bool(done),
                           tid=tid)
        max_prio = max(self.priorities, default=1.0)
        if len(self.buffer) < self.capacity:
            self.buffer.append(trans)
            self.priorities.append(max_prio)
            self.id2idx[tid] = len(self.buffer) - 1
        else:
            # overwrite
            old_tid = self.buffer[self.next_idx].tid
            if old_tid in self.id2idx:
                del self.id2idx[old_tid]
            self.buffer[self.next_idx] = trans
            self.priorities[self.next_idx] = max_prio
            self.id2idx[tid] = self.next_idx
            self.next_idx = (self.next_idx + 1) % self.capacity
        return tid

    def _next_tid(self) -> int:
        self._tid_counter += 1
        return self._tid_counter

    def __len__(self):
        return len(self.buffer)

    def sample(self, batch_size: int):
        if len(self.buffer) == 0:
            raise ValueError("Buffer is empty")
        prios = np.array(self.priorities, dtype=np.float32)
        probs = prios ** self.alpha
        probs /= probs.sum()
        idxs = np.random.choice(len(self.buffer), batch_size, p=probs)
        samples = [self.buffer[i] for i in idxs]
        weights = (len(self.buffer) * probs[idxs]) ** (-self.beta)
        weights /= weights.max()
        obs = torch.tensor([s.obs for s in samples], dtype=torch.float32)
        actions = torch.tensor([s.action for s in samples], dtype=torch.long)
        rewards = torch.tensor([s.reward for s in samples], dtype=torch.float32)
        next_obs = torch.tensor([s.next_obs for s in samples], dtype=torch.float32)
        dones = torch.tensor([s.done for s in samples], dtype=torch.float32)
        weights = torch.tensor(weights, dtype=torch.float32)
        return obs, actions, rewards, next_obs, dones, weights, idxs

    def update_priorities(self, idxs, priorities):
        for i, p in zip(idxs, priorities):
            self.priorities[i] = float(p + self.eps)

    def update_by_tid(self, tid: int, new_reward: Optional[float] = None, new_priority: Optional[float] = None):
        if tid not in self.id2idx:
            return False
        idx = self.id2idx[tid]
        if new_reward is not None:
            tr = self.buffer[idx]
            self.buffer[idx] = Transition(obs=tr.obs, action=tr.action, reward=float(new_reward),
                                          next_obs=tr.next_obs, done=tr.done, tid=tr.tid)
        if new_priority is not None:
            self.priorities[idx] = float(new_priority)
        return True
