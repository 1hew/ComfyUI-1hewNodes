# Any Switch Select - Indexed Pass-Through (1…10)

**Node Purpose:** `Any Switch Select` chooses one of up to ten inputs by integer `select`, emits the chosen value, and also returns the effective clamped `select`. It uses lazy evaluation so only the selected input branch is computed. The node declares whole-list inputs/outputs: a scalar input emits `[value]`, a list input passes through whole, and `select` emits a repeated list with the same length as `output`.

## Inputs

| Name | Port | Type | Default | Range | Description |
| ---- | ---- | ---- | ------- | ----- | ----------- |
| `select` | - | INT | 1 | 1-10 | Input number to emit; `1` maps to `input_1`. |
| `input_1…input_10` | optional | ANY (`*`) | - | - | Candidate inputs; only the selected one is evaluated lazily. |

## Outputs

| Name | Type | Description |
|------|------|-------------|
| `output` | ANY (`*`) list | List slot of the selected input: `[value]` for a scalar, or the list passed through as-is. |
| `select` | INT list | Effective clamped `select` values repeated to match `output`'s length. |

## Features

- Select range: `select` is clamped to `[1, 10]`.
- Lazy ports: evaluation is restricted to the selected input.
- Robust behavior: emits `[None]` immediately if the selected input is not connected, without waiting for that branch.
- List batching: a selected list input (e.g. `Load Zip`) passes through whole, and `select` emits a repeated list of the same length; an empty list returns `([], [])`.
- Whole-list input: the node declares `is_input_list` / list outputs; it distinguishes the wrapped `select` widget, resolved `[value]` slots, and unresolved `(None,)` placeholders so lazy status never treats an unresolved input as ready.
- Consistent naming: node, file, and parameter names all use `select`.

## Typical Usage

- Mode multiplexer: route to one of many alternative subgraphs with a single `select`.
- Parameter bank: choose between preset values or resources by index.
- Presence-based routing: combine with `Any Empty Int` to derive `select` values.

## Notes & Tips

- Provide the specific `input_k` that matches `select`; otherwise `output` will be `[None]`. A list input is placed into the output slot with its length unchanged.
- Out-of-range values are automatically corrected before routing.
