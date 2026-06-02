"""Target-domain error types with actionable messages.

Every exception tells the developer exactly what went wrong and how to fix it.
"""

from __future__ import annotations


class FractureError(Exception):
    """Base class for all Fracture errors."""


class TargetNotInstalledError(FractureError):
    """Raised when a target's engine dependency is not installed."""

    def __init__(
        self,
        target_name: str,
        package: str,
        extra: str,
        installed_version: str | None = None,
    ) -> None:
        self.target_name = target_name
        self.package = package
        self.extra = extra
        self.installed_version = installed_version
        lines = [
            f"{target_name} requires {package} to be installed.",
            f"  Install it with: pip install fracture[{extra}]",
        ]
        if installed_version:
            lines.append(f"  You have {package}=={installed_version}, which may be too old.")
        super().__init__("\n".join(lines))


class InvalidSnapshotError(FractureError):
    """Raised when a snapshot has structural issues."""

    def __init__(self, issues: list[str]) -> None:
        self.issues = issues
        detail = "\n  ".join(issues)
        msg = (
            f"Snapshot has {len(issues)} structural issue(s):\n"
            f"  {detail}\n\n"
            f"  This usually means the snapshot was captured mid-step.\n"
            f"  Try capturing after a complete scheduler step."
        )
        super().__init__(msg)


class TargetError(FractureError):
    """Raised when a target operation fails unexpectedly."""

    def __init__(self, operation: str, detail: str) -> None:
        self.operation = operation
        self.detail = detail
        super().__init__(f"Target.{operation}() failed: {detail}")


class NoTargetFoundError(FractureError):
    """Raised when a target name doesn't match any registered target."""

    def __init__(self, name: str, available: list[str]) -> None:
        self.target_name = name
        self.available = available
        avail_str = ", ".join(f"'{a}'" for a in available) if available else "(none)"
        super().__init__(
            f"No target registered with name '{name}'.\n"
            f"  Available targets: {avail_str}\n"
            f"  Register a custom target with fracture.targets.TargetRegistry.register()."
        )
