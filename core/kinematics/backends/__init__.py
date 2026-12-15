"""Kinematics backend exports. Production backend is the persistent Julia AD worker."""

from core.kinematics.backends.julia_client import (
    JuliaEngineClient,
    find_julia_executable,
    get_shared_julia_client,
    serialize_prepared_model,
)

__all__ = [
    "JuliaEngineClient",
    "find_julia_executable",
    "get_shared_julia_client",
    "serialize_prepared_model",
]
