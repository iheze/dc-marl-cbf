"""
Agent implementations for DC-MARL-CBF.

Provides:
  - ``DCMARLCBFAgent`` — our full method (GNN-CBF + MAPPO + dual decomposition)
  - ``CBSAgent`` — Conflict-Based Search (centralised planner)
  - ``MADDPGAgent`` — Multi-Agent DDPG (no safety)
  - ``MAPPOLagrangianAgent`` — MAPPO + Lagrangian relaxation
  - ``MACPOAgent`` — Multi-Agent CPO (simplified)
  - ``GCBFPlusAgent`` — Graph CBF + learned dynamics
  - ``HMARLCBFAgent`` — Hierarchical MARL + CBF safety filter
"""

from .dcmarlcbf_agent import DCMARLCBFAgent
from .cbs_agent import CBSAgent
from .maddpg_agent import MADDPGAgent
from .mappo_lag_agent import MAPPOLagrangianAgent
from .macpo_agent import MACPOAgent
from .gcbf_plus_agent import GCBFPlusAgent
from .hmarl_cbf_agent import HMARLCBFAgent

AGENT_REGISTRY = {
    'dcmarlcbf': DCMARLCBFAgent,
    'cbs': CBSAgent,
    'maddpg': MADDPGAgent,
    'mappo_lagrangian': MAPPOLagrangianAgent,
    'macpo': MACPOAgent,
    'gcbf_plus': GCBFPlusAgent,
    'hmarl_cbf': HMARLCBFAgent,
}

__all__ = [
    "DCMARLCBFAgent",
    "CBSAgent",
    "MADDPGAgent",
    "MAPPOLagrangianAgent",
    "MACPOAgent",
    "GCBFPlusAgent",
    "HMARLCBFAgent",
    "AGENT_REGISTRY",
]
