"""
DTS-Agent: Dynamic Trust Scoring Agent for RAG defense

This package implements a research-inspired architecture described in the
provided manuscript. Code is self-contained and written in PyTorch.

Main components:
- DualStreamEncoder: cross-attention relevance stream and self-attention safety stream
- Conflict features: quantify divergence between relevance and imperative intensity
- DQN policy with target network and epsilon-greedy
- Prioritized Experience Replay with Hindsight Experience Replay support
- Simulated RAG-POMDP environment with delayed oracle and local trust propagation

Origin: Designed from description in the uploaded draft. No external code imported.
"""

from .models.dual_stream import DualStreamEncoder, ConflictFeatures
from .models.dqn import DQN
from .utils.replay_buffer import PERBuffer, Transition
from .env.sim_env import RagPomdpEnv, RagConfig

__all__ = [
    "DualStreamEncoder",
    "ConflictFeatures",
    "DQN",
    "PERBuffer",
    "Transition",
    "RagPomdpEnv",
    "RagConfig",
]
