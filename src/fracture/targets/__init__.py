"""Target adapters for inference engines.

Each target translates between an engine's concrete internal types and
Fracture's abstract ``Snapshot`` model. The core library and all mutators/oracles
work with the abstract model, so adding a new engine is just adding a new
target module.

Target registry allows looking up targets by name::

    from fracture.targets import get_target, list_targets

    target_cls = get_target("vllm")
    print(list_targets())  # ["vllm"]
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from fracture.errors import NoTargetFoundError

if TYPE_CHECKING:
    from fracture.targets.base import BaseTarget

_REGISTRY: dict[str, type[BaseTarget]] = {}


def register(name: str, target_cls: type[BaseTarget]) -> None:
    """Register a target class under a name."""
    _REGISTRY[name] = target_cls


def get_target(name: str) -> type[BaseTarget]:
    """Look up a registered target class by name."""
    if name not in _REGISTRY:
        raise NoTargetFoundError(name, list(_REGISTRY.keys()))
    return _REGISTRY[name]


def list_targets() -> list[str]:
    """Return names of all registered targets."""
    return list(_REGISTRY.keys())
