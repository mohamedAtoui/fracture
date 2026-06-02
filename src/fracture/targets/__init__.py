"""Target adapters for inference engines.

Each target translates between an engine's concrete internal types and
Fracture's abstract ``Snapshot`` model. The core library and all mutators/oracles
work with the abstract model, so adding a new engine is just adding a new
target module.

Target registry allows looking up targets by name::

    from fracture.targets import TargetRegistry

    target_cls = TargetRegistry.get("vllm")
    print(TargetRegistry.list_names())  # ["vllm"]
"""

from __future__ import annotations

import builtins
from typing import ClassVar

from fracture.targets.base import BaseTarget
from fracture.targets.errors import NoTargetFoundError


class TargetRegistry:
    """Registry for looking up target adapters by engine name."""

    _registry: ClassVar[dict[str, type[BaseTarget]]] = {}

    @classmethod
    def register(cls, name: str, target_cls: type[BaseTarget]) -> None:
        """Register a target class under a name."""
        cls._registry[name] = target_cls

    @classmethod
    def get(cls, name: str) -> type[BaseTarget]:
        """Look up a registered target class by name."""
        if name not in cls._registry:
            raise NoTargetFoundError(name, builtins.list(cls._registry.keys()))
        return cls._registry[name]

    @classmethod
    def list_names(cls) -> builtins.list[str]:
        """Return names of all registered targets."""
        return builtins.list(cls._registry.keys())
