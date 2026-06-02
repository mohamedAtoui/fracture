---
name: testing-fracture
description: Test the Fracture fuzzing framework and paper end-to-end. Use when verifying paper data, code quality, or experiment results.
---

# Testing Fracture

## Overview
Fracture is a Python library + LaTeX paper with no UI. All testing is shell-based — no browser recording needed.

## Prerequisites
- `uv` installed (blueprint handles this)
- `pdflatex` available (usually pre-installed on Ubuntu)
- Experiment results in `results/run7/summary.json` (or latest run)

## Test Categories

### 1. Unit Tests
```bash
cd /home/ubuntu/repos/fracture && uv run pytest tests/ -x -q
```
Expect: 112+ tests passed. Any failure is a real issue.

### 2. Linter
```bash
uv run ruff check src/ tests/
```
Expect: Zero violations.

### 3. Paper Compilation
```bash
cd paper && rm -f main.aux main.log main.out && pdflatex -interaction=nonstopmode main.tex
```
Expect: Zero lines starting with `!` in output, PDF generated.

**Known issue:** `usenix-2020-09.sty` was previously a Cloudflare HTML challenge page instead of a real LaTeX style file. If paper compilation fails with `! Misplaced alignment tab character &`, check the `.sty` file contents.

### 4. Paper Data Verification
Run Python scripts to verify every numerical claim in `paper/main.tex` against `results/<latest_run>/summary.json`. Key checks:
- Total findings count matches `\numfindings{}` macro
- Per-type breakdown (CRASH, INV, LEAK, DIV, ACC) matches Table 2
- Per-GPU table rows match actual data
- Root cause table sums to total
- Mitigation percentage independently computed

### 5. Banned Code Patterns
The AGENTS.md bans these patterns in `src/fracture/`:
- Free functions (`^def [a-z_]` at module level)
- `Any` type annotations (check `from typing import.*Any`, `: Any`, `-> Any`)
- `hasattr(`, `getattr(`, `setattr(`
- `type: ignore`

Note: The English word "Any" in docstrings is a false positive — only check actual type annotations.

## Data Structure
Experiment results in `summary.json`:
```json
{
  "results": [
    {
      "config": {"gpu": "T4", "model": "..."},
      "findings_count": N,
      "crashes": N, "invariant_violations": N,
      "output_divergences": N, "accounting_mismatches": N,
      "memory_leaks": N,
      "findings": [...]
    }
  ]
}
```

## Devin Secrets Needed
- `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` — only needed for GPU experiment runs, not for local testing

## Tips
- Paper compilation is fast (<5s). Always recompile after edits.
- Run `pdflatex` twice to resolve cross-references.
- The mitigation percentage (currently 75%) is computed from specific root cause counts. If root causes change, recompute: (INV-1 + INV-2 + LEAK-1 + CRASH-1) / total.
- All experiments should produce findings across all 5 types. If ACCOUNTING_MISMATCH = 0, check that `_restore_scheduler()` writes `num_computed_tokens` and `num_preemptions` back to live Request objects.
