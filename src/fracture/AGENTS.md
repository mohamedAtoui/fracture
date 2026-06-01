# Fracture Package Rules

## Architecture

- `snapshot.py` is the one shared module. It defines pure data types with zero logic imports. Every other module reads/writes these types.
- `loop.py` orchestrates the fuzz cycle. It depends on `Mutator`, `Oracle`, and `Target` protocols.
- `__init__.py` is the public API surface. It re-exports key symbols and provides the `fuzz()` convenience function.

## Module Boundaries

- `mutators/` -- snapshot perturbation strategies. Depends only on `snapshot`.
- `oracles/` -- bug detection. Depends only on `snapshot` and its own `oracle.py` types.
- `targets/` -- engine adapters. Depends on `snapshot`, `oracles.oracle` (for `StepResult`/`Violation`), and engine libraries.
- No circular imports. If you need a type from another module at runtime, the architecture is wrong.

## Rules

- No `Any`, `hasattr`, `getattr`, or `setattr`. Use declared types and direct attribute access.
- No centralized `types.py`, `interfaces.py`, or `errors.py` at the package root.
- No `TYPE_CHECKING` guards for runtime imports.
- Each subpackage has its own `README.md` (concise, for humans) and `AGENTS.md` (rules, for agents).
