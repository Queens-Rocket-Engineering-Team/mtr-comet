from collections.abc import Mapping
from numbers import Real
from typing import Annotated, get_args, get_origin, get_type_hints

from comet.core import units
from comet.core.plugins import REGISTRY, dimension, output
from comet.core.regions import mean, span
from comet.core.types import Channel, MotorConfig, Region, Run, Tag


def _tagged(fn, base: type) -> dict[str, list[str]]:
    """Parameter name -> tags, for every parameter typed Annotated[base, Tag(...)]."""
    hints = get_type_hints(fn, include_extras=True)
    return {
        param: [meta.name for meta in get_args(hint)[1:] if isinstance(meta, Tag)]
        for param, hint in hints.items()
        if get_origin(hint) is Annotated and get_args(hint)[0] is base
    }


def channel_inputs(fn) -> dict[str, str]:
    """Parameter name -> channel tag, e.g. {"p": "tank_pressure"}."""
    return {param: tags[0] for param, tags in _tagged(fn, Channel).items()}


def region_inputs(fn) -> dict[str, list[str]]:
    """Parameter name -> acceptable region kinds in priority order."""
    return _tagged(fn, Region)


def _pick(regions: Mapping[str, Region], kinds: list[str]) -> Region:
    """The first region whose kind is in `kinds`, in that order."""
    for kind in kinds:
        if kind in regions:
            return regions[kind]
    raise ValueError(f"no region of kind {' or '.join(kinds)}")


def call(run: Run, name: str, regions: Mapping[str, Region] = {}, **settings):
    """Call plugin `name` with its channels, regions and settings resolved and
    checked."""
    plugin = REGISTRY[name]
    fn = plugin.function
    hints = get_type_hints(fn, include_extras=True)

    # Each tagged channel must arrive in the dimension its type declares
    channels = {}
    for param, tag in channel_inputs(fn).items():
        ch = run.channel(tag)
        dim = dimension(hints[param])

        # Secondary check on missing dimensions
        if dim is None:
            raise TypeError(f"{name}: {param!r} needs a dimension")

        if ch.unit != dim.si:
            raise ValueError(
                f"{name}: channel tagged {tag!r} is in {ch.unit!r}, expected {dim.si!r}"
            )
        channels[param] = ch

    found = {param: _pick(regions, kinds) for param, kinds in region_inputs(fn).items()}

    # Settings go in before the motor
    settings = {
        key: _setting(name, key, value, hints.get(key), run.ambient)
        for key, value in settings.items()
    }

    if needs_motor(fn):
        if run.motor is None:
            raise ValueError(f"{name} needs a motor config, descriptor has none")
        settings |= {p: run.motor for p, h in hints.items() if h is MotorConfig}

    result = fn(**channels, **found, **settings)

    # A metric must return what its return type declares
    if plugin.kind == "metric":
        _check_output(name, fn, result)
    return result


def _setting(name: str, key: str, value, hint, ambient_pa: float):
    """A caller's setting in SI, e.g. "0.1 kN" -> 100.0. Numbers need a unit."""
    dim = dimension(hint)
    if dim is None:
        return value
    if isinstance(value, str):
        return units.parse(value, dim, ambient_pa)
    if dim.si and isinstance(value, int | float):
        raise TypeError(f"{name}: {key} needs a unit, e.g. '{value} {dim.si}'")
    return value


def _check_output(name: str, fn, result) -> None:
    """Refuse a metric result that doesn't match its declared output."""
    out = output(fn)
    if out.series:
        if not isinstance(result, Channel) or result.unit != out.dim.si:
            unit = result.unit if isinstance(result, Channel) else type(result).__name__
            raise TypeError(
                f"{name}: returned {unit!r}, expected a series in {out.dim.si!r}"
            )
    elif not isinstance(result, Real):
        raise TypeError(f"{name}: returned {type(result).__name__}, expected a number")


def applicable(run: Run, name: str, regions: Mapping[str, Region] = {}) -> bool:
    """Whether every tagged input of plugin `name` can be resolved."""
    fn = REGISTRY[name].function
    channel_tags = {t for c in run.channels.values() for t in c.tags}
    return (
        all(tag in channel_tags for tag in channel_inputs(fn).values())
        and all(
            any(k in regions for k in kinds) for kinds in region_inputs(fn).values()
        )
        and (run.motor is not None or not needs_motor(fn))
    )


def display(run: Run, name: str, value: float | Channel) -> str:
    """Format a metric's value for reading, e.g. "1.61 kg/s". A series shows as
    its mean."""
    out = output(REGISTRY[f"metric/{name}"].function)
    if isinstance(value, Channel):
        value = mean(value, span(value))
    return units.display(value, out.dim, run.ambient)


def detect(run: Run, name: str, **settings) -> Region | list[Region]:
    """Run the detector `name` on `run`."""
    return call(run, f"detector/{name}", **settings)


def compute(
    run: Run, name: str, regions: Mapping[str, Region] = {}, **settings
) -> float | Channel:
    """Evaluate the metric `name`, taking the regions it declares from `regions`."""
    return call(run, f"metric/{name}", regions, **settings)


def needs_motor(fn) -> bool:
    return MotorConfig in get_type_hints(fn).values()
