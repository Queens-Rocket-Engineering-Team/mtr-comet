"""Injector flow models. Plain functions over SI numbers or arrays, no channels."""

import math
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray


def spi_mass_flow(
    area_m2: float,
    density_kg_m3: ArrayLike,
    pressure_drop_pa: ArrayLike,
    cd: float = 1.0,
) -> NDArray[np.float64]:
    """Single-phase incompressible flow in kg/s: cd * area * sqrt(2 * density * drop).

    `cd` is the discharge coefficient, the fraction of ideal flow the injector
    passes, so 1.0 gives the ideal flow. Density and pressure drop may be a single
    number or arrays of the same length, for a flow at one instant or over a
    time series. The result is always an array. A negative pressure drop gives
    zero flow rather than a complex number.
    """
    drop = np.clip(np.asarray(pressure_drop_pa, dtype=float), 0, None)
    return cd * area_m2 * np.sqrt(2 * np.asarray(density_kg_m3, dtype=float) * drop)


def regression_ideal_flow(
    area_m2: float,
    inlet_pa: float,
    inlet_enthalpy_j_kg: float,
    outlet_pa: float,
    model: Literal["spi", "hem", "dyer"],
) -> float:
    """Original experimental injector equations evaluated at Cd = 1."""
    from CoolProp.CoolProp import PropsSI

    fluid = "N2O"
    drop = inlet_pa - outlet_pa
    if inlet_pa <= 0 or outlet_pa <= 0 or drop <= 0:
        raise ValueError("invalid injector pressures")
    if model in ("spi", "dyer"):
        density_in = PropsSI("D", "P", inlet_pa, "H", inlet_enthalpy_j_kg, fluid)
        spi = area_m2 * math.sqrt(2 * density_in * drop)
        if model == "spi":
            return spi

    if model not in ("hem", "dyer"):
        raise ValueError(f"unknown Cd model: {model}")
    entropy = PropsSI("S", "P", inlet_pa, "H", inlet_enthalpy_j_kg, fluid)
    h_out = PropsSI("H", "P", outlet_pa, "S", entropy, fluid)
    density_out = PropsSI("D", "P", outlet_pa, "S", entropy, fluid)
    hem = area_m2 * density_out * math.sqrt(2 * (inlet_enthalpy_j_kg - h_out))
    if model == "hem":
        return hem

    temperature_k = PropsSI("T", "P", inlet_pa, "H", inlet_enthalpy_j_kg, fluid)
    p_sat = PropsSI("P", "T", temperature_k, "Q", 0, fluid)
    if p_sat <= outlet_pa:
        raise ValueError("Dyer requires outlet pressure below saturation pressure")
    weight = math.sqrt(drop / (p_sat - outlet_pa))
    return (weight * spi + hem) / (1 + weight)
