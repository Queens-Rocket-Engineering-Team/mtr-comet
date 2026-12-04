import warnings
from pathlib import Path

from comet.core.types import Channel, Run
from comet.core.units import (
    DURATION,
    PRESSURE,
    STANDARD_ATMOSPHERE_PA,
    Dimension,
    parse,
    to_si,
)
from comet.ingest import checks, descriptor
from comet.ingest.adapter import QRETCsvAdapter

ADAPTERS = {"qret_csv": QRETCsvAdapter}


def ingest(path: Path) -> Run:
    """Load the test described by `path`: parse the data, convert to SI, check
    faults."""
    d = descriptor.load(path)

    # Ambient is needed before any gauge channel can be made absolute
    if d.ambient is None:
        warnings.warn(
            f"{path}: no ambient pressure given, assuming 101325 Pa", stacklevel=2
        )
        ambient = STANDARD_ATMOSPHERE_PA
    else:
        ambient = parse(d.ambient, PRESSURE, None)

    # Read raw channels in the units the file was written in
    tags = {name: spec.tags for name, spec in d.channels.items()}
    raw = ADAPTERS[d.format]().ingest(str(d.data), tags)

    # Only channels named in the descriptor are used, other columns are ignored
    channels = {}
    for name in d.channels:
        if name not in raw.channels:
            raise ValueError(
                f"channel {name} is in the descriptor but not the data, "
                "or its column has no unit"
            )
        ch = raw.channels[name]

        # Convert each channel to SI
        try:
            values, si = to_si(ch.values, ch.unit, ambient)
        except ValueError as e:
            raise ValueError(f"column {ch.name}_{ch.unit}: {e}") from e
        channels[name] = Channel(ch.name, ch.times, values, si, ch.tags)

    # Check each channel against its physical range and debounce
    faults = []
    for name, spec in d.channels.items():
        if name not in channels:
            continue
        ch = channels[name]
        try:
            if spec.range:
                dim = Dimension(ch.unit, level=ch.unit == "Pa")
                lo, hi = (parse(x, dim, ambient) for x in spec.range)
                faults += checks.railed(ch, lo, hi)
            if spec.debounce:
                faults += checks.glitch(ch, parse(spec.debounce, DURATION, ambient))
        except ValueError as e:
            raise ValueError(f"channel {name}: {e}") from e

    motor = descriptor.load_motor(d.motor) if d.motor else None
    return Run(channels, tuple(faults), motor, ambient)
