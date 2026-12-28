# Audio Duration - Get Audio Length

**Node Purpose:** `Audio Duration` outputs audio length in seconds by reading `sample_rate` and `waveform` from upstream audio objects; it accepts a single audio clip or a list and returns one duration per item.

## Inputs

| Name | Port | Type | Default | Range | Description |
| ---- | ---- | ---- | ------- | ----- | ----------- |
| `audio` | - | AUDIO/LIST | - | - | Audio object or audio list, each with fields `sample_rate` and `waveform` (`[batch, channels, samples]`). |

## Outputs

| Name | Type | Description |
|------|------|-------------|
| `second` | FLOAT_LIST | Per-audio duration in seconds (`samples / sample_rate`). |

## Features

- Robust handling: returns `0.0` for a missing or invalid item.
- Batch-agnostic: uses the samples axis only; channel count and batch do not affect the result.
- List batching: single audio and list inputs both return an aligned duration list; an empty list returns `[]`.
- Works with mono or stereo audio; no assumptions about sample dtype.

## Typical Usage

- Combine with video-saving nodes to annotate clip length.
- Validate audio preprocessing results by checking expected duration.

## Notes & Tips

- Ensure upstream audio provides `sample_rate > 0` and a `waveform` tensor.
- For streaming or segmented audio, pass the final merged audio to get the total length.