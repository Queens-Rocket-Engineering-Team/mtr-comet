import numpy as np

from comet.core.types import Channel
from comet.core.units import Duration, s


def odd_sample_count(ch: Channel, seconds: float) -> int:
    """How many samples span `seconds` of this channel, rounded to an odd number.

    Median and polynomial filters need an odd window so it is centred on a sample.
    """
    dt = float(np.median(np.diff(ch.times)))
    return max(3, round(seconds / dt) | 1)


def despike(ch: Channel, window: Duration = s(0.2)) -> Channel:
    """Replace each value with the median of the samples within `window` seconds of it.

    Removes isolated spikes while keeping steps and ramps, which a moving average
    blurs. `window` is rounded to an odd number of samples, at least 3.
    """
    from scipy.signal import medfilt  # lazy: slow import

    # Window as an odd sample count so the median is centred on a sample
    samples = odd_sample_count(ch, window)
    return Channel(ch.name, ch.times, medfilt(ch.values, samples), ch.unit, ch.tags)


def savitzky_golay(
    ch: Channel, window: Duration = s(0.075), polyorder: int = 2
) -> Channel:
    """Smooth by fitting a polynomial to each `window` seconds of samples.

    Keeps peaks and slopes better than a moving average of the same width.
    `window` is rounded to an odd number of samples, at least 3. `polyorder` is the
    polynomial degree and must be less than the number of samples in the window.
    """
    from scipy.signal import savgol_filter  # lazy: slow import

    # Window as an odd sample count so each fit is centred on a sample
    samples = odd_sample_count(ch, window)
    if polyorder >= samples:
        raise ValueError(f"polyorder {polyorder} must be less than {samples} samples")

    return Channel(
        ch.name,
        ch.times,
        savgol_filter(ch.values, samples, polyorder),
        ch.unit,
        ch.tags,
    )
