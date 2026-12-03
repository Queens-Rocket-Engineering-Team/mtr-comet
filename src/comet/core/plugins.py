from collections.abc import Callable
from dataclasses import dataclass
from types import FunctionType
from typing import (
    Annotated,
    Literal,
    NamedTuple,
    Protocol,
    get_args,
    get_origin,
    get_type_hints,
)

from pydantic.alias_generators import to_snake

from comet.core.types import Channel, Region, Series
from comet.core.units import Dimension


@dataclass(frozen=True)
class Plugin:
    kind: Literal["filter", "detector", "metric"]
    function: Callable
    region_kind: str | None = None  # detectors: from @detector(region="burn")

    @property
    def name(self) -> str:
        if isinstance(self.function, FunctionType):
            return f"{self.kind}/{to_snake(self.function.__name__)}"
        else:
            # Not all `Callable`s have __name__
            return f"{self.kind}/unknown_{id(self.function)}"


def dimension(hint) -> Dimension | None:
    """The Dimension in an Annotated type hint, or None if it has none."""
    if get_origin(hint) is not Annotated:
        return None
    return next((m for m in get_args(hint)[1:] if isinstance(m, Dimension)), None)


class MetricOutput(NamedTuple):
    """Return output type of a metric"""

    dim: Dimension
    """Dimension of the value, or of each value in a series"""

    series: bool
    """True if the metric returns a channel over time, False for a single number"""


def output(fn) -> MetricOutput:
    """What `fn` returns: its dimension, and whether it is a series."""
    r = get_type_hints(fn, include_extras=True).get("return")

    # Series[D] carries D as its only type argument
    series = get_origin(r) is Series
    dim = dimension(get_args(r)[0] if series else r)

    if dim is None:
        raise TypeError(
            f"{fn.__name__}: return type needs a dimension, "
            "e.g. -> Mass or -> Series[MassFlowRate]"
        )
    return MetricOutput(dim, series)


REGISTRY: dict[str, Plugin] = {}


def _add(p: Plugin):
    REGISTRY[p.name] = p


def _check_inputs(fn) -> None:
    """Refuse inputs the api could not resolve or check"""
    hints = get_type_hints(fn, include_extras=True)
    hints.pop("return", None)

    for param, hint in hints.items():
        # An untyped Region would never be selected by a report, so the author must say
        # which kind it applies to
        if hint is Region:
            raise TypeError(f"{fn.__name__}: {param!r} needs a typed region, e.g. Burn")

        # A channel's dimension is how its ingested unit gets checked
        is_channel = get_origin(hint) is Annotated and get_args(hint)[0] is Channel
        if is_channel and dimension(hint) is None:
            raise TypeError(
                f"{fn.__name__}: {param!r} needs a dimension, e.g. "
                "Annotated[Channel, Tag(...), FORCE]"
            )


# A detector must output a region or list of regions
class DetectorDecorator(Protocol):
    def __call__[F: Callable[..., Region | list[Region]]](self, fn: F, /) -> F: ...


def metric[F: Callable[..., float | Channel]](fn: F) -> F:
    """Register `fn` as a metric. Its return type must say its dimension."""
    _check_inputs(fn)
    output(fn)  # raises if the return type has no dimension

    p = Plugin("metric", fn)
    fn.__comet_plugin__ = p  # ty: ignore[missing-attribute]
    _add(p)
    return fn


def detector(*, kind: str) -> DetectorDecorator:
    def register(fn):
        _check_inputs(fn)

        p = Plugin("detector", fn, region_kind=kind)
        fn.__comet_plugin__ = p
        _add(p)
        return fn

    return register
