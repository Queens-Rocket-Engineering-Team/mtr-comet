from dataclasses import dataclass
from typing import Annotated

# 1 psi = 0.45359237 kg * 9.80665 m/s^2 / (0.0254 m)^2
_PA_PER_PSI = 6894.757293168361
_STANDARD_ATMOSPHERE_PA = 101_325.0

# temp
PA_PER_PSI = _PA_PER_PSI


@dataclass(frozen=True)
class Dimension:
    """Marks the physical dimension of a quantity as an SI unit"""

    si: str
    """SI unit for dimension"""

    level: bool = False
    """Pressure only: True marks an absolute pressure, False marks a pressure difference"""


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
    return psi * PA_PER_PSI


def psi_delta(psi: float) -> PressureDifference:
    """A pressure difference written in psi, returned in Pa."""
    return psi * PA_PER_PSI


def psi_per_s(rate: float) -> PressureRate:
    """A pressure rate written in psi/s, returned in Pa/s."""
    return rate * PA_PER_PSI
