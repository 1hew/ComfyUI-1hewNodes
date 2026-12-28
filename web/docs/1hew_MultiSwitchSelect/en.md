# Multi Switch Select - Multi-Output Routing Selector

**Node Purpose:** `Multi Switch Select` uses a 1-based `select` expression to choose one or more inputs from dynamic `input_1..input_N`, then emits each chosen value only on the matching `output_k`. Setting `select` to `a` or `all` selects every connected input at once. The node declares whole-list inputs/outputs: scalar inputs emit a `[value]` slot, list inputs pass through whole; multiple selected inputs align to the longest list with repeat-last broadcasting, and unselected outputs hold equal-length `None` lists. This matches the output slot layout ComfyUI previously produced by auto-mapping per item.

**Shared rules:** `select` and `Image Batch Index`'s `index` use the same parser (`utils/_index_range.py`) and accept exactly the same range syntax. The differences are that `select` is 1-based, its results are deduplicated and sorted, and it additionally accepts the `a` / `all` select-all shortcuts (`Image Batch Index` has no such keyword).

## Inputs

| Name | Port | Type | Default | Range | Description |
| ---- | ---- | ---- | ------- | ----- | ----------- |
| `select` | - | STRING | `1` | 1..50 index/range expressions, or `a` / `all` | Same syntax as `Image Batch Index`'s `index`: `1,3`, `1-3`, `[1,3]`, `[1,3)`, `:step`, negative indices; `a` / `all` means every connected input |
| `input_1` | optional | ANY (`*`) | - | - | First candidate input |
| `input_2…input_50` | optional (dynamic) | ANY (`*`) | - | - | Additional candidate inputs |

## Outputs

| Name | Type | Description |
|------|------|-------------|
| `output_1…output_50` | ANY (`*`) list | List slots: only the `output_k` matching an index in `select` carries `input_k`'s items (scalars as `[value]`; lists aligned to the longest selected input with repeat-last broadcasting); all others are equal-length `None` lists |

## Supported Syntax (same as Image Batch Index)

| Syntax | Result |
|--------|--------|
| `1`, `1,3`, `1 3`, `1.3`, `1，3` | Single value or list; `.`, `、` and whitespace are skipped as separators |
| `1-3`, `1 - 3` | Inclusive range: 1, 2, 3 |
| `1-5:2` | Step 2: 1, 3, 5 |
| `[1,3]`, `【1，3】` | Inclusive range: 1, 2, 3 |
| `[1,3)` | Left-closed, right-open: 1, 2 |
| `(1,3]` | Left-open, right-closed: 2, 3 |
| `(1,3)` | Open range: 2 |
| `[1,5]:2` | Step 2: 1, 3, 5 |
| `[1:3]` | 1 and 3 (`:` is only step syntax; it does not expand 1, 2, 3) |
| `-1` | Last connected input; e.g. with `input_1..input_4` connected, this is `input_4` |
| `[48,52]` | Out-of-range parts are dropped; only 48, 49, 50 remain |
| `a`, `all`, `ALL` | Every connected input: 1..N (N = highest connected slot); case-insensitive |

- `[1:3]` is not a range: `:` belongs to the step syntax; use `[1,3]` or `1-3` for a range.
- Only `-` separates a range; `1~3` yields 1 and 3, not a range.
- Negative indices resolve against the highest connected input slot: with 1..4 connected, `-1` = `input_4` and `-4` = `input_1`.
- Out-of-range indices are skipped; an empty or fully invalid `select` selects nothing (all `output` values are `[None]`).
- Results are deduplicated and sorted; duplicates and input order do not affect the final selection.
- `a` / `all` must be a standalone token (separated by a comma, semicolon or whitespace); `a1` and `all1` still parse as the number `1`.
- `a` / `all` takes precedence: numbers in the same expression are ignored (`all,2` is still everything).
- Select-all keeps empty slots in 1..N: a connected-but-empty slot, or an unconnected slot at or below N, still leaves its `output_k` as `None`.

## Features

- Multi-selection: `select=1,2,4` evaluates `input_1`, `input_2` and `input_4`; `input_3` is never evaluated.
- Select-all: `select=a` (or `all`) behaves like selecting 1..N, and stays lazy so only actually connected inputs are requested.
- Fixed routing: `input_k` always maps to `output_k`.
- Lazy evaluation: `check_lazy_status` requests every selected input that is connected but unresolved in one pass; unselected branches are never added to the execution graph.
- Missing-input safety: a selected but unconnected input is not requested, its output is `[None]` (or an equal-length `None` list matched to the selected batch), and no `NodeInputError` is raised.
- List batching: selected list inputs pass through whole and align output slots by their length; length-1 or shorter lists broadcast by repeating the last item, and empty lists safely return empty list slots instead of triggering the per-item mapping `IndexError`.
- Lazy-aware unpacking: `check_lazy_status` distinguishes the unresolved `(None,)` placeholder from resolved `[value]` / list slots under whole-list mode, and a scalar `select` widget wrapped in a one-item list is unwrapped.
- Shared grammar: both nodes use `utils/_index_range.py`, so their range syntax cannot drift apart.
- Backward compatible: a numeric `select` saved by older workflows (e.g. `2`) still works because ComfyUI converts integer widget values to strings.

## Typical Usage

- Release several branches at once: `select=1,2,4` runs branches 1/2/4 and skips branch 3.
- Contiguous range: `select=1-3` runs branches 1/2/3.
- Only 1 and 3: `select=1,3`, `select=[1:3]` or `select=[1,3]:2`.
- Last connected branch: `select=-1`.
- Release everything: `select=all` (or `a`) runs every connected branch.
- Dynamic routing driven by another logic node that produces the `select` string.

## Notes & Tips

- Unselected output slots hold `None` items (list-slot form such as `[None]`). Downstream nodes connected to those `output_j` ports still execute and receive `None`, which usually errors downstream; only connect the outputs covered by the current `select`.
- A selected but unconnected `input_k` does not trigger its upstream branch, and `output_k` is `[None]` or an equal-length `None` list.
- An empty or invalid `select` does not fall back to 1; it selects nothing (every output is `[None]`). Keep the default `1` if you want the first branch selected.
- The front-end exposes as many output slots as dynamic inputs (1..50); using `output_k` requires the matching `input_k` slot to exist or be connected.
- Unselected branches are not executed, but their links still have to pass prompt validation (types and required inputs).
