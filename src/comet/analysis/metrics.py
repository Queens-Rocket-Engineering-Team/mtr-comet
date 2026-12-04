from typing import Literal

import numpy as np

from comet.analysis.filters import area_constrained_mass_flow, despike
from comet.core.plugins import metric
from comet.core.regions import (
    before,
    crop,
    end_of,
    integrate,
    mean,
    value_at,
    values_at,
)
from comet.core.types import (
    Burn,
    ChamberPressure,
    Channel,
    ColdFlow,
    LiquidPhase,
    MotorConfig,
    OxidizerFlow,
    PreInjectorPressure,
    TankMass,
    TankPressure,
    Thrust,
)
from comet.core.units import PA_PER_PSI
from comet.models.injector import regression_ideal_flow, spi_mass_flow
from comet.models.nitrous import n2o_saturated_density, n2o_saturated_liquid_enthalpy


@metric(unit="kg/s")
def oxidizer_mass_flow(mass: TankMass, region: OxidizerFlow) -> Channel:
    """Rate of oxidizer leaving the tank over the region, as -d(mass)/dt.

    Positive during flow.
    """
    m = crop(mass, region)
    # Mass falls as oxidizer leaves, so the flow out is minus the slope. This is a
    # per-sample derivative: integrating it does not recover the mass change exactly,
    # so use oxidizer_mass_used for totals.
    flow_out = -np.gradient(m.values, m.times)
    return Channel("oxidizer_mass_flow", m.times, flow_out, unit=f"{m.unit}/s")


@metric(unit="kg")
def oxidizer_mass_used(
    mass: TankMass, region: OxidizerFlow, settle: float = 2.0
) -> float:
    """Tank mass lost over the region.

    Start mass is the mean over the `settle` seconds before the region, end mass
    is taken right at the end of the burn.
    """
    # The start is averaged over a quiet window because the reading is disturbed when
    # flow begins. The end is a single value because the tank may keep emptying after.
    start_mass = mean(mass, before(region, settle))
    end_mass = value_at(mass, end_of(mass, region))
    return start_mass - end_mass


@metric(unit="N*s")
def total_impulse(thrust: Thrust, region: Burn) -> float:
    """Integral of thrust over the region."""
    return integrate(thrust, region)


@metric(unit="s")
def burn_time(region: Burn) -> float:
    """Length of the region."""
    if region.end is None:
        raise ValueError("region has no end")
    return region.end - region.start


@metric(unit="psi")
def injector_pressure_drop(
    upstream: PreInjectorPressure, chamber: ChamberPressure, region: OxidizerFlow
) -> Channel:
    """Pressure drop across the injector over the region, upstream minus chamber."""
    if upstream.unit != chamber.unit:
        raise ValueError(f"units differ: {upstream.unit} != {chamber.unit}")
    up = crop(upstream, region)
    return Channel(
        "injector_pressure_drop",
        up.times,
        up.values - values_at(chamber, up.times),
        unit=up.unit,
    )


@metric(unit="")
def discharge_coefficient(
    upstream: PreInjectorPressure,
    chamber: ChamberPressure,
    tank: TankPressure,
    mass: TankMass,
    region: OxidizerFlow,
    liquid: LiquidPhase,
    motor: MotorConfig,
    ambient_psi: float = 14.696,
    settle: float = 2.0,
) -> float:
    """Injector Cd: mass drained over the region divided by the ideal (Cd = 1) mass.

    Ideal flow is single-phase incompressible, area * sqrt(2 * density * pressure drop),
    with saturated N2O density at tank pressure: liquid until the liquid-phase region
    ends, vapour after.
    """
    measured = oxidizer_mass_used(mass, region, settle)
    drop = injector_pressure_drop(upstream, chamber, region)
    p = crop(tank, region)

    # The tank transducer reads gauge, and saturation properties need absolute.
    is_liquid = p.times <= liquid.end
    density = n2o_saturated_density((p.values + ambient_psi) * PA_PER_PSI, is_liquid)
    # The model is linear in cd, so cd=1 gives the flow an ideal injector would pass.
    # The real injector passed `measured`, and Cd is the ratio of the two masses.
    ideal_flow = spi_mass_flow(
        motor.injector.area, density, values_at(drop, p.times) * PA_PER_PSI, cd=1.0
    )
    ideal_mass = float(np.trapezoid(ideal_flow, p.times))
    return measured / ideal_mass


def cold_flow_cd(
    upstream: PreInjectorPressure,
    chamber: ChamberPressure,
    tank: TankPressure,
    mass: TankMass,
    region: ColdFlow,
    area_m2: float,
    start_mass_kg: float | None = None,
    end_mass_kg: float | None = None,
    model: Literal["spi", "hem", "dyer"] = "spi",
    mass_degree: int = 2,
) -> float:
    """Apply the area-constrained flow fit and isenthalpic Cd regression."""
    if not np.isfinite(area_m2) or area_m2 <= 0:
        raise ValueError("injector area must be finite and positive")
    if mass.unit != "kg" or any(ch.unit != "psi" for ch in (upstream, chamber, tank)):
        raise ValueError("Cd requires kg and psi channels")
    if region.end is None or not np.isfinite([region.start, region.end]).all():
        raise ValueError("Cd requires a finite liquid-flow window")
    if region.end <= region.start:
        raise ValueError("liquid-flow end must be after its start")
    # Match CSV rows. Interpolating or adding window endpoints changes the fit.
    times = tank.times[(tank.times >= region.start) & (tank.times <= region.end)]
    for channel in (upstream, chamber, mass):
        times = np.intersect1d(times, channel.times)
    if times.size == 0:
        raise ValueError("no shared sensor timestamps in the liquid-flow window")
    mass_values = values_at(mass, times)
    if start_mass_kg is None:
        start_mass_kg = float(mass_values[0])
    if end_mass_kg is None:
        end_mass_kg = float(mass_values[-1])
    if not np.isfinite([start_mass_kg, end_mass_kg]).all() or not (
        start_mass_kg > end_mass_kg >= 0
    ):
        raise ValueError(
            "endpoint masses must be finite, nonnegative and decreasing. "
            "Use mass overrides if the measured endpoints are noisy."
        )
    measured = area_constrained_mass_flow(
        times - times[0],
        mass_values,
        start_mass_kg,
        end_mass_kg,
        mass_degree,
    )
    p_tank = values_at(tank, times) * PA_PER_PSI
    p_in = values_at(upstream, times) * PA_PER_PSI
    p_out = values_at(chamber, times) * PA_PER_PSI
    drop = p_in - p_out
    keep = (drop >= 180 * PA_PER_PSI) & (drop <= 240 * PA_PER_PSI)
    keep &= np.isfinite(p_tank) & (p_tank > 0)
    ideal_flow = np.full(times.shape, np.nan)
    # Preserve the reference script's recorded-psi convention for parity.
    for i in np.flatnonzero(keep):
        try:
            h_tank = n2o_saturated_liquid_enthalpy(p_tank[i])
            ideal_flow[i] = regression_ideal_flow(
                area_m2, p_in[i], h_tank, p_out[i], model
            )
        except (ValueError, OverflowError, ZeroDivisionError):
            continue

    valid = np.isfinite(ideal_flow) & np.isfinite(measured) & (ideal_flow > 0)
    # The original recovered ideal flow from the pointwise Cd, dropping zero-flow rows.
    valid &= measured != 0
    if not np.any(valid):
        raise ValueError(
            "no valid model rows after the 180–240 psi pressure-drop filter"
        )
    x = ideal_flow[valid]
    return float(np.sum(x * measured[valid]) / np.sum(x**2))


@metric(unit="")
def thrust_coefficient(
    thrust: Thrust,
    chamber: ChamberPressure,
    region: Burn,
    motor: MotorConfig,
    ambient_psi: float = 14.696,
    settle: float = 2.0,
    min_chamber_psi: float = 30.0,
) -> Channel:
    """Thrust coefficient: thrust over absolute chamber pressure times throat area.

    Chamber pressure on the throat area is the force before the nozzle does anything.
    The coefficient is how much the nozzle multiplies it. It depends only on the
    nozzle's expansion ratio and the gas, so a value well below the ideal for that
    ratio points at the thrust or pressure measurement, or at the throat size.
    """
    # Tare thrust using the zero-thrust window before the burn
    tare = mean(thrust, before(region, settle))
    dt = float(np.median(np.diff(thrust.times)))
    force = crop(despike(thrust, samples=max(3, round(0.2 / dt) | 1)), region)
    pressure = values_at(chamber, force.times)

    # Near zero pressure the ratio is meaningless. Drop those samples rather
    # than divide, so the series may start after the region does.
    kept = pressure > min_chamber_psi
    cf = (force.values[kept] - tare) / (
        (pressure[kept] + ambient_psi) * PA_PER_PSI * motor.nozzle.throat_area
    )
    return Channel("thrust_coefficient", force.times[kept], cf, unit="")
