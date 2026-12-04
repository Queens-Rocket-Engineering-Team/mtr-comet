"""Injector flow models. Plain functions over SI numbers or arrays, no channels."""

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


def hem_mass_flux(
    density_down_kg_m3: ArrayLike,
    enthalpy_drop_j_kg: ArrayLike,
) -> NDArray[np.float64]:
    """Homogeneous equilibrium mass flux at the measured outlet pressure."""
    drop = np.asarray(enthalpy_drop_j_kg, dtype=float)
    if np.any(drop <= 0):
        raise ValueError("HEM requires a positive isentropic enthalpy drop")
    return np.asarray(density_down_kg_m3, dtype=float) * np.sqrt(2 * drop)


def dyer_mass_flow(
    spi_flow: ArrayLike,
    hem_flow: ArrayLike,
    pressure_drop_pa: ArrayLike,
    saturation_drop_pa: ArrayLike,
) -> NDArray[np.float64]:
    """Blend ideal SPI and HEM flows using the Dyer pressure weighting."""
    saturation_drop = np.asarray(saturation_drop_pa, dtype=float)
    if np.any(saturation_drop <= 0):
        raise ValueError("Dyer requires outlet pressure below saturation pressure")
    weight = np.sqrt(np.asarray(pressure_drop_pa, dtype=float) / saturation_drop)
    return (weight * np.asarray(spi_flow) + np.asarray(hem_flow)) / (1 + weight)
