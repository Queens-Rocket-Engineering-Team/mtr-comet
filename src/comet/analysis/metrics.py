from typing import Literal

import numpy as np

from comet.analysis.filters import despike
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
from comet.models.injector import dyer_mass_flow, hem_mass_flux, spi_mass_flow
from comet.models.nitrous import (
    PRESSURE_CEILING_PA,
    PRESSURE_FLOOR_PA,
    n2o_injector_states,
    n2o_saturated_density,
)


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
    model: Literal["spi", "hem", "dyer"] = "spi",
    ambient_psi: float = 14.696,
) -> float:
    """Regress measured flow on ideal model flow in a supplied liquid N2O window.

    Fit a straight line to the measured mass to estimate flow over the window.
    Pressure channels are gauge psi, and tank mass is in kg.
    """
    if not np.isfinite(area_m2) or area_m2 <= 0:
        raise ValueError("injector area must be finite and positive")
    if mass.unit != "kg" or any(ch.unit != "psi" for ch in (upstream, chamber, tank)):
        raise ValueError(
            "Cd requires tank mass in kg and gauge pressure channels in psi"
        )
    if region.end is None or not np.isfinite([region.start, region.end]).all():
        raise ValueError("Cd requires a finite liquid-flow window")
    if region.end <= region.start:
        raise ValueError("liquid-flow end must be after its start")

    measured = crop(mass, region)
    samples = (mass.times >= region.start) & (mass.times <= region.end)
    if np.count_nonzero(samples) < 3:
        raise ValueError(
            "liquid-flow window needs at least three measured mass samples"
        )
    slope, _ = np.polyfit(measured.times - region.start, measured.values, 1)
    if not np.isfinite(slope) or slope >= 0:
        raise ValueError("tank mass must fall over the liquid-flow window")

    p = crop(tank, region)
    p_abs = (p.values + ambient_psi) * PA_PER_PSI
    drop = values_at(upstream, p.times) - values_at(chamber, p.times)
    if not np.isfinite([p_abs, drop]).all():
        raise ValueError("non-finite pressure in the liquid-flow window")
    if np.any((p_abs < PRESSURE_FLOOR_PA) | (p_abs > PRESSURE_CEILING_PA)):
        raise ValueError("absolute tank pressure is outside the N2O saturation table")
    if np.any(drop <= 0):
        raise ValueError(
            "select a liquid-flow window with positive injector pressure drop"
        )
    drop_pa = drop * PA_PER_PSI
    if model == "spi":
        density = n2o_saturated_density(p_abs, liquid=True)
        ideal = spi_mass_flow(area_m2, density, drop_pa)
    elif model in {"hem", "dyer"}:
        outlet_pa = (values_at(chamber, p.times) + ambient_psi) * PA_PER_PSI
        if np.any(outlet_pa <= 0):
            raise ValueError("outlet absolute pressure must be positive")
        inlet_pa = outlet_pa + drop_pa
        density_in, density_out, enthalpy_drop = n2o_injector_states(
            p_abs, inlet_pa, outlet_pa
        )
        ideal = area_m2 * hem_mass_flux(density_out, enthalpy_drop)
        if model == "dyer":
            spi = spi_mass_flow(area_m2, density_in, drop_pa)
            ideal = dyer_mass_flow(spi, ideal, drop_pa, p_abs - outlet_pa)
    else:
        raise ValueError(f"unknown Cd model: {model}")
    if not np.isfinite(ideal).all() or np.any(ideal <= 0):
        raise ValueError(
            "model did not produce positive finite flow throughout the window"
        )
    return float(-slope * np.sum(ideal) / np.dot(ideal, ideal))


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
