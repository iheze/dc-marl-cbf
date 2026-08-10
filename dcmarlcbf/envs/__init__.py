"""
Environment package for DC-MARL-CBF.

Exports all safe multi-agent environments and supporting classes:

- ``BaseSafeEnv``            — abstract base class (Gymnasium-compatible)
- ``Box``                    — lightweight Box space
- ``Grid2DEnv``              — 2D Grid Navigation (primary benchmark)
- ``SafeMultiAgentAntEnv``   — simplified safe MuJoCo-style locomotion
- ``MultiUAV3DEnv``          — 3D multi-UAV cooperative navigation
- ``WarehouseEnv``           — grid-based warehouse logistics
- ``WarehouseLayout``        — warehouse layout generator
- ``TaskAllocator``          — task allocation strategies
- ``QuadrotorDynamics``      — 6-DOF quadrotor dynamics model
- ``CommunicationModel``     — distance-limited communication model
- ``SimulatedContactDynamics`` — spring-damper contact model
"""

from .base_env import BaseSafeEnv, Box
from .grid2d import Grid2DEnv
from .mujoco_safe import SafeMultiAgentAntEnv, SimulatedContactDynamics, MORPHOLOGY_CONFIGS
from .uav3d import MultiUAV3DEnv, QuadrotorDynamics, CommunicationModel
from .warehouse import WarehouseEnv, WarehouseLayout, TaskAllocator

__all__ = [
    "BaseSafeEnv",
    "Box",
    "Grid2DEnv",
    "SafeMultiAgentAntEnv",
    "MultiUAV3DEnv",
    "WarehouseEnv",
    "WarehouseLayout",
    "TaskAllocator",
    "QuadrotorDynamics",
    "CommunicationModel",
    "SimulatedContactDynamics",
    "MORPHOLOGY_CONFIGS",
]

# Convenience registry mapping string names to classes
ENV_REGISTRY = {
    "grid2d": Grid2DEnv,
    "mujoco_ant": SafeMultiAgentAntEnv,
    "uav3d": MultiUAV3DEnv,
    "warehouse": WarehouseEnv,
}


def make(env_name: str, **kwargs):
    """Create an environment by name.

    Args:
        env_name: One of ``'grid2d'``, ``'mujoco_ant'``, ``'uav3d'``,
            ``'warehouse'``.
        **kwargs: Forwarded to the environment constructor.

    Returns:
        env: An instance of the requested environment.

    Raises:
        ValueError: If ``env_name`` is not in the registry.
    """
    if env_name not in ENV_REGISTRY:
        raise ValueError(
            f"Unknown environment '{env_name}'. "
            f"Available: {list(ENV_REGISTRY.keys())}"
        )
    return ENV_REGISTRY[env_name](**kwargs)
