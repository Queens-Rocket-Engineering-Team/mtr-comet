import functools
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated

import numpy as np
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:
    import pint

# 1 psi = 0.45359237 kg * 9.80665 m/s^2 / (0.0254 m)^2
_PA_PER_PSI = 6894.757293168361
STANDARD_ATMOSPHERE_PA = 101_325.0


@functools.cache
def _registry() -> "pint.UnitRegistry":
    """Cached import for pint unit registry"""
    import pint  # lazy: slow import

    return pint.UnitRegistry()


@dataclass(frozen=True)
class Dimension:
    """Marks the physical dimension of a quantity as an SI unit"""

    si: str
    """SI unit for dimension"""

    level: bool = False
    """Pressure only: True for absolute pressure, False for a difference"""


# SI unit tags for each dimension used
DURATION = Dimension("s")
FORCE = Dimension("N")
MASS = Dimension("kg")
PRESSURE = Dimension("Pa", level=True)
PRESSURE_DIFFERENCE = Dimension("Pa")
PRESSURE_RATE = Dimension("Pa/s")
MASS_FLOW_RATE = Dimension("kg/s")
IMPULSE = Dimension("N*s")
DIMENSIONLESS = Dimension("")

# Each dimension as an annotated float
Duration = Annotated[float, DURATION]
Force = Annotated[float, FORCE]
Mass = Annotated[float, MASS]
Pressure = Annotated[float, PRESSURE]
PressureDifference = Annotated[float, PRESSURE_DIFFERENCE]
PressureRate = Annotated[float, PRESSURE_RATE]
MassFlowRate = Annotated[float, MASS_FLOW_RATE]
Impulse = Annotated[float, IMPULSE]
Dimensionless = Annotated[float, DIMENSIONLESS]

# A share of something, such as 0.05 for 5 %, for clarity
Fraction = Annotated[float, DIMENSIONLESS]


def s(seconds: float) -> Duration:
    """A duration in seconds."""
    return float(seconds)


def N(newtons: float) -> Force:
    """A force in newtons."""
    return float(newtons)


def kg_per_s(rate: float) -> MassFlowRate:
    """A mass flow rate in kg/s."""
    return float(rate)


def psia(psi: float) -> Pressure:
    """An absolute pressure written in psi, returned in Pa."""
    return psi * _PA_PER_PSI


def psi_delta(psi: float) -> PressureDifference:
    """A pressure difference written in psi, returned in Pa."""
    return psi * _PA_PER_PSI


def psi_per_s(rate: float) -> PressureRate:
    """A pressure rate written in psi/s, returned in Pa/s."""
    return rate * _PA_PER_PSI


# Gauge and absolute spellings mapped to plain units for pint
_GAUGE = {"psig": "psi", "barg": "bar", "kPag": "kPa"}
_ABSOLUTE = {"psia": "psi", "bara": "bar", "kPaa": "kPa"}
# Nice SI unit names for various dimensions, gives nice names vs expanded base unit
# representations pint would give
_SI_UNITS = ("Pa", "Pa/s", "N", "N*s", "kg", "kg/s", "s", "m", "K", "A", "V", "ohm", "")


def to_si(
    values: ArrayLike, unit: str, ambient_pa: float | None, dim: Dimension | None = None
) -> tuple[NDArray[np.float64], str]:
    """Convert values written in `unit` to SI. Returns the converted values and
    the SI unit.

    `values` is a single number or an array. With `dim`, the unit must have that
    dimension. Without it, any dimension goes and a pressure is taken as a level.
    """
    import pint  # already loaded by _registry, needed for its error type

    # Keep bools, SI unit is dimensionless
    if unit == "bool":
        return np.asarray(values, dtype=float), ""

    base = _GAUGE.get(unit) or _ABSOLUTE.get(unit) or unit

    # Register values as specified unit in pint
    try:
        quantity = _registry().Quantity(np.asarray(values, dtype=float), base)
    except pint.PintError as e:
        raise ValueError(f"unknown unit {unit!r}") from e

    # Match known SI unit to input unit
    si = next((u for u in _SI_UNITS if quantity.is_compatible_with(u)), None)
    if si is None:
        raise ValueError(f"unit {unit!r} has no known SI unit")

    # Check for dimension mismatch
    if dim is not None and si != dim.si:
        raise ValueError(
            f"{unit!r} is in {si or 'no unit'}, expected {dim.si or 'no unit'}"
        )

    # Handle leveled (gauge/absolute) pressures vs pressure differences.
    # SI (Pascals) are always absolute
    stated = unit in _GAUGE or unit in _ABSOLUTE
    level = dim.level if dim is not None else True
    if si == "Pa" and level and not stated and unit != "Pa":
        raise ValueError(
            f"pressure unit {unit!r} must say gauge or absolute, e.g. psig or psia"
        )
    if si == "Pa" and not level and stated:
        raise ValueError(
            f"{unit!r} is for a pressure level. A difference has no gauge or "
            "absolute, so write psi"
        )

    # Convert quantity to matched SI unit
    converted = np.asarray(quantity.to(si).magnitude, dtype=float)

    # Add specified ambient pressure to gauge pressures
    if unit in _GAUGE:
        if ambient_pa is None:
            raise ValueError(
                f"{unit!r} is gauge, but no ambient pressure is known here. "
                "Use an absolute unit"
            )
        converted = converted + ambient_pa

    return converted, si


def parse(text: str, dim: Dimension, ambient_pa: float | None) -> float:
    """Convert a value written as text (e.g. "30 psig" or "0.2 s") to an SI float.

    Unit in string must have dimension `dim`. A unitless number is accepted only for a
    setting with no unit, such as a fraction.
    """

    # Split into number and unit
    number, _, unit = text.strip().partition(" ")
    unit = unit.strip()
    if not unit and dim.si:
        raise ValueError(f"{text!r} needs a unit, e.g. '{text} {dim.si}'")

    # Convert to SI, exception on mismatched dimension
    values, _ = to_si([float(number)], unit, ambient_pa, dim)
    return float(values[0])


def display(value: float, dim: Dimension, ambient_pa: float) -> str:
    """Format an SI value for reading, e.g. "30.00 psig" or "1.50 kg/s".

    Pressures show in psi (gauge for levels), everything else in SI.
    """

    if dim == PRESSURE:
        return f"{(value - ambient_pa) / _PA_PER_PSI:.2f} psig"
    if dim == PRESSURE_DIFFERENCE:
        return f"{value / _PA_PER_PSI:.2f} psi"
    if dim == PRESSURE_RATE:
        return f"{value / _PA_PER_PSI:.2f} psi/s"
    return f"{value:.2f} {dim.si}".strip()
