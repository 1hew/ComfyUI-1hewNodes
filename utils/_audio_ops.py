"""Audio muxing helpers shared by nodes that write video containers."""

from __future__ import annotations

import av

# libopus refuses every other rate with EINVAL when avcodec_open2 runs.
LIBOPUS_RATES = (48000, 24000, 16000, 12000, 8000)


def libopus_sample_rate(sample_rate) -> int:
    """Return a libopus-compatible rate, preferring the nearest supported one."""
    rate = int(sample_rate or 0)
    if rate in LIBOPUS_RATES:
        return rate
    for supported in LIBOPUS_RATES:
        if supported >= rate:
            return supported
    return LIBOPUS_RATES[0]


def make_audio_resampler(target_rate: int, layout=None):
    """Build an AudioResampler targeting ``target_rate``; fltp when layout is given."""
    if layout is None:
        return av.AudioResampler(rate=int(target_rate))
    return av.AudioResampler(format="fltp", layout=layout, rate=int(target_rate))
