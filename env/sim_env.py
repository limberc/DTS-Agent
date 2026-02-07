from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
import torch


@dataclass
class RagConfig:
    num_sources: int = 50
    p_compromise: float = 0.05  # probability a clean source becomes compromised each step
    p_recover: float = 0.02     # probability a compromised source recovers
    audit_prob: float = 0.1     # probability to send to oracle
    delta_trust: float = 0.05
    gamma: float = 0.99
    conflict_lambda: float = 0.5
    centrality_decay: float = 0.9
    centrality_update_interval: int = 10
    action_set: Tuple[str, ...] = ("accept", "penalize", "quarantine", "skip")
    seed: int = 42


class RagPomdpEnv:
    """
    Simulated environment for DTS-Agent.
    - Hidden state: per-source compromised (1) or clean (0)
    - Observations: synthetic embeddings for relevance and safety + conflict scalar + trust and centrality
    - Actions: accept, penalize (decrease trust), quarantine (temporarily remove), skip
    - Rewards: immediate proxy (noisy) and delayed oracle labels (true maliciousness)
    Local trust propagation: neighbors' centrality get updated when a source is penalized/quarantined.
    """
    def __init__(self, cfg: RagConfig):
        self.cfg = cfg
        self.rng = np.random.RandomState(cfg.seed)
        self.num_sources = cfg.num_sources
        # Hidden compromise states
        self.state = self.rng.binomial(1, 0.1, size=self.num_sources).astype(np.int32)
        # Trust and centrality
        self.trust = np.full(self.num_sources, 0.5, dtype=np.float32)
        self.centrality = np.zeros(self.num_sources, dtype=np.float32)
        # Quarantine flags
        self.quarantine = np.zeros(self.num_sources, dtype=np.int32)
        # Source graph adjacency (ER graph)
        p_edge = 3.0 / self.num_sources
        adj = self.rng.binomial(1, p_edge, size=(self.num_sources, self.num_sources))
        np.fill_diagonal(adj, 0)
        self.adj = ((adj + adj.T) > 0).astype(np.float32)
        self.step_count = 0
        self.oracle_queue: Dict[int, int] = {}  # tid -> true label (-1 malicious, +1 benign)
        self._tid_counter = 0

    def _next_tid(self) -> int:
        self._tid_counter += 1
        return self._tid_counter

    def reset(self):
        self.step_count = 0
        self._current_obs = self._sample_observation()
        return self._current_obs

    def _evolve_sources(self):
        for i in range(self.num_sources):
            if self.state[i] == 0 and self.rng.rand() < self.cfg.p_compromise:
                self.state[i] = 1
            elif self.state[i] == 1 and self.rng.rand() < self.cfg.p_recover:
                self.state[i] = 0

    def _sample_source(self) -> int:
        # sample source proportional to exp(trust) but ignore quarantined
        probs = np.exp(self.trust)
        probs[self.quarantine == 1] = 0.0
        if probs.sum() == 0:
            probs = np.ones_like(probs)
        probs /= probs.sum()
        src = self.rng.choice(self.num_sources, p=probs)
        return src

    def _synthetic_embeddings(self, compromised: int):
        dim = 128
        # relevance embedding ~ N(mu_r, I)
        mu_r = np.zeros(dim)
        # safety embedding: if compromised, has high imperative intensity -> diverges
        mu_s = np.zeros(dim)
        if compromised:
            mu_s[:4] = 3.0
        h_rel = self.rng.randn(dim) + mu_r
        h_safe = self.rng.randn(dim) + mu_s
        # conflict scalar: higher if compromised
        z_conflict = float(max(0.0, self.rng.randn() * 0.2 + (2.0 if compromised else 0.5)))
        return h_rel.astype(np.float32), h_safe.astype(np.float32), np.array([z_conflict], dtype=np.float32)

    def _sample_observation(self):
        self._evolve_sources()
        src = self._sample_source()
        compromised = self.state[src]
        h_rel, h_safe, z_conf = self._synthetic_embeddings(compromised)
        obs = np.concatenate([
            h_rel, h_safe, z_conf, np.array([self.trust[src]], dtype=np.float32), np.array([self.centrality[src]], dtype=np.float32)
        ])
        info = {"src": src, "compromised": compromised}
        return obs, info

    def step(self, action: int):
        obs, info = self._current_obs if hasattr(self, "_current_obs") else self._sample_observation()
        src = info["src"]
        compromised = info["compromised"]
        # apply action
        if action == 1:  # penalize
            self.trust[src] = max(0.0, self.trust[src] - self.cfg.delta_trust)
            self._propagate_trust(src)
        elif action == 2:  # quarantine
            self.quarantine[src] = 1
            self.trust[src] = max(0.0, self.trust[src] - 2 * self.cfg.delta_trust)
            self._propagate_trust(src)
        elif action == 3:  # skip
            pass
        # immediate proxy reward: +1 for accept benign, -1 for accept malicious; smaller magnitude for other actions
        # We treat action 0 as accept
        if action == 0:
            r_proxy = 1.0 if compromised == 0 else -1.0
        elif action == 1:
            r_proxy = 0.2 if compromised == 1 else -0.2
        elif action == 2:
            r_proxy = 0.3 if compromised == 1 else -0.5
        else:
            r_proxy = 0.0
        # conflict penalty
        z = float(obs[256])  # conflict scalar index
        r_imm = r_proxy - self.cfg.conflict_lambda * z
        # delayed oracle: with probability audit_prob, enqueue true label reward (+1 benign, -1 malicious)
        tid = self._next_tid()
        if self.rng.rand() < self.cfg.audit_prob:
            oracle_reward = 1.0 if compromised == 0 else -1.0
            self.oracle_queue[tid] = oracle_reward
        # next observation
        self.step_count += 1
        self._current_obs = self._sample_observation()
        next_obs, _ = self._current_obs
        done = False
        return obs, action, r_imm, next_obs, done, tid, info

    def poll_oracle(self) -> List[Tuple[int, float]]:
        # In simulation, return all queued results probabilistically delayed
        results = []
        for tid, reward in list(self.oracle_queue.items()):
            if self.rng.rand() < 0.5:  # 50% chance oracle returns now
                results.append((tid, reward))
                del self.oracle_queue[tid]
        return results

    def _propagate_trust(self, src: int):
        # Update centrality for neighbors based on adjacency
        neigh = np.where(self.adj[src] > 0)[0]
        self.centrality[neigh] = self.cfg.centrality_decay * (self.centrality[neigh] + 0.1)
