# Speculative Subpackage Rules

## Ownership

- `draft.py` -- mutators that perturb speculative decoding state: bonus tokens, position IDs, accepted counts, draft block tables, and quantization noise effects.

## Rules

- All mutators must follow the parent `mutators/AGENTS.md` conventions.
- Re-export all public types from `__init__.py`.
