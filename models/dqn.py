from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DQN(nn.Module):
    """
    Simple DQN that takes fused features + scalar trust score + centrality + conflict
    and outputs Q-values over discrete actions.
    """
    def __init__(self, in_dim: int, num_actions: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def epsilon_greedy(q_values: torch.Tensor, epsilon: float) -> torch.Tensor:
    """
    Returns actions indices following epsilon-greedy.
    q_values: [B, A]
    """
    B, A = q_values.shape
    if epsilon <= 0:
        return q_values.argmax(dim=-1)
    device = q_values.device
    rnd = torch.rand(B, device=device)
    greedy_actions = q_values.argmax(dim=-1)
    random_actions = torch.randint(0, A, (B,), device=device)
    choose_random = (rnd < epsilon).long()
    return choose_random * random_actions + (1 - choose_random) * greedy_actions
