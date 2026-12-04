"""Analyze compatible hot-fire telemetry CSVs. Run with --help for inputs."""

import argparse
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from scipy.signal import find_peaks
from scipy.signal import savgol_filter
from scipy.interpolate import PchipInterpolator
from scipy.integrate import trapezoid
from scipy.optimize import minimize




DEFAULT_COLUMNS = {
    "time": "device_timestamp",
    "thrust": "LCThrust [NEWTONS]",
    "tank_pressure": "PT202 [PSI]",
    "pre_injector_pressure": "PT203 [PSI]",
    "chamber_pressure": "PT204 [PSI]",
    "oxidizer_mass": "LCFill [KILOGRAMS]",
    "valve": "valve_AV205",
}
PSI_TO_PA = 6894.757
MODELS = ("SPI", "HEM", "Dyer")


def load_data(filename, columns=None, time_unit="s", pressure_unit="psi", separator=","):
    """Load required numeric channels and normalize time to seconds and pressure to psi."""
    mapping = DEFAULT_COLUMNS | (columns or {})
    df = pd.read_csv(filename, sep=separator)
    if not isinstance(df.index, pd.RangeIndex):
        raise ValueError("CSV rows have more fields than the header.")
    df.columns = df.columns.str.strip()
    missing = [f"{role} ({header!r})" for role, header in mapping.items() if header not in df]
    if missing:
        raise ValueError(f"Missing channels: {', '.join(missing)}. Use --column ROLE=HEADER.")
    if df.empty:
        raise ValueError("The CSV has headers but no data rows.")
    if len(set(mapping.values())) != len(mapping) or not df.columns.is_unique:
        raise ValueError("Each channel must map to a distinct, unambiguous header.")

    data = pd.DataFrame()
    for role, header in mapping.items():
        values = pd.to_numeric(df[header], errors="coerce")
        invalid = ~np.isfinite(values)
        if invalid.any():
            row = int(np.flatnonzero(invalid)[0]) + 1
            raise ValueError(f"{header!r} has a missing or invalid value in data row {row}.")
        data[role] = values

    if not data["valve"].isin([0, 1]).all():
        raise ValueError("The valve channel must use 0 for closed and 1 for open.")
    data = data.sort_values("time", kind="stable").reset_index(drop=True)
    time_scale = {"s": 1, "ms": 1e-3, "us": 1e-6}[time_unit]
    data["time"] = (data["time"] - data["time"].iloc[0]) * time_scale
    pressure_scale = {"psi": 1, "kPa": 1000 / PSI_TO_PA, "Pa": 1 / PSI_TO_PA}[pressure_unit]
    for role in ("tank_pressure", "pre_injector_pressure", "chamber_pressure"):
        data[role] *= pressure_scale
    return data


def extract_burn(df, thrust_threshold=0):
    opened = df.index[df["valve"].eq(1)]
    if opened.empty:
        raise ValueError("The valve never opens in this recording.")
    region = df.loc[opened[0]:]
    active = region.index[region["thrust"] > thrust_threshold]
    if active.empty:
        raise ValueError("Thrust never exceeds the threshold after the valve opens.")
    burn = df.loc[active[0]:active[-1]].drop_duplicates(subset="time").copy()
    burn["time"] -= burn["time"].iloc[0]
    return burn


def smooth_mass_midpoints(burn, polynomial_degree, peak_prominence, initial_mass, final_mass):

    # Extract time and mass measurements
    t = burn["time"].to_numpy()
    m = burn["oxidizer_mass"].to_numpy()

    # Find local maxima and minima
    peaks, _ = find_peaks(m, prominence=peak_prominence)
    troughs, _ = find_peaks(-m, prominence=peak_prominence)

    # Combine and sort extrema
    extrema = np.sort(np.concatenate((peaks, troughs)))

    if len(extrema) < polynomial_degree + 2:
        raise ValueError("Not enough extrema for polynomial fitting.")

    # Calculate midpoints
    midpoint_t = []
    midpoint_m = []

    for i in range(len(extrema) - 1):

        a = extrema[i]
        b = extrema[i + 1]

        midpoint_t.append((t[a] + t[b]) / 2)
        midpoint_m.append((m[a] + m[b]) / 2)

    # Fit polynomial to midpoints
    coefficients = np.polyfit(midpoint_t, midpoint_m, polynomial_degree)
    polynomial = np.poly1d(coefficients)

    # Calculate original polynomial endpoints
    original_initial = polynomial(t[0])
    original_final = polynomial(t[-1])

    # Calculate vertical compression factor
    scale = (initial_mass - final_mass) / (original_initial - original_final)

    # Scale polynomial and align final mass
    burn["smoothed_mass"] = (
        final_mass + scale * (polynomial(t) - original_final)
    )

    # Calculate corrected mass flow rate
    derivative = np.polyder(polynomial)
    burn["mass_flow"] = -scale * derivative(t)

    return burn

def smooth_mass_manual(liquid, control_points):

    # Extract time measurements
    t = liquid["time"].to_numpy()

    # Extract manually specified control points
    control_t = np.array([point[0] for point in control_points])
    control_m = np.array([point[1] for point in control_points])

    # Check control points
    if np.any(np.diff(control_t) <= 0):
        raise ValueError("Control point times must be increasing.")

    if np.any(np.diff(control_m) > 0):
        raise ValueError("Mass must not increase between control points.")

    # Fit cubic interpolation through control points
    spline = PchipInterpolator(control_t, control_m)

    # Calculate smoothed mass
    liquid["smoothed_mass"] = spline(t)

    # Differentiate spline to calculate mass flow rate
    liquid["mass_flow"] = -spline.derivative()(t)

    return liquid

def smooth_mass_area(liquid, initial_mass, final_mass, degree=3):

    # Extract time and mass measurements
    t = liquid["time"].to_numpy()
    m = liquid["oxidizer_mass"].to_numpy()

    if degree < 2:
        raise ValueError("Degree must be at least 2.")

    # Normalize time between 0 and 1
    duration = t[-1] - t[0]
    u = (t - t[0]) / duration

    # Define linear curve connecting endpoints
    baseline = initial_mass + (final_mass - initial_mass) * u

    # Define polynomial correction terms
    basis = [
        np.polynomial.Polynomial([0, 1, -1]) *
        np.polynomial.Polynomial([0, -1, 2])**k
        for k in range(degree - 1)
    ]

    # Calculate area constraint
    area_error = trapezoid(m - baseline, t)
    areas = np.array([trapezoid(p(u), t) for p in basis])

    # Define objective function
    def objective(coefficients):
        smoothed = baseline.copy()

        for c, p in zip(coefficients, basis):
            smoothed += c * p(u)

        return np.sum((m - smoothed)**2)

    # Enforce zero signed area
    area_constraint = {
        "type": "eq",
        "fun": lambda c: np.dot(areas, c) - area_error
    }

    # Enforce decreasing mass throughout the interval
    def slope_constraint(coefficients):

        grid = np.linspace(0, 1, 500)
        derivative = np.full_like(grid, final_mass-initial_mass)

        for c, p in zip(coefficients, basis):
            derivative += c * p.deriv()(grid)

        return -derivative

    # Optimize polynomial coefficients
    result = minimize(
        objective,
        np.zeros(len(basis)),
        method="SLSQP",
        constraints=[
            area_constraint,
            {"type": "ineq", "fun": slope_constraint}
        ],
        options={"maxiter": 2000, "ftol": 1e-10}
    )

    if not result.success:
        raise ValueError(f"Polynomial fitting failed: {result.message}")

    # Construct fitted polynomial
    polynomial = np.polynomial.Polynomial([initial_mass, final_mass-initial_mass])

    for c, p in zip(result.x, basis):
        polynomial += c * p

    # Calculate smoothed mass
    liquid["smoothed_mass"] = polynomial(u)

    # Differentiate polynomial to calculate mass flow rate
    liquid["mass_flow"] = -polynomial.deriv()(u) / duration

    return liquid

def smooth_mass_savgol(liquid, window_length=101, polynomial_degree=3):

    # Extract time and mass measurements
    t = liquid["time"].to_numpy()
    m = liquid["oxidizer_mass"].to_numpy()

    # Check filter parameters
    if window_length % 2 == 0:
        raise ValueError("Window length must be odd.")

    if window_length > len(m):
        raise ValueError("Window length cannot exceed number of measurements.")

    if polynomial_degree >= window_length:
        raise ValueError("Polynomial degree must be less than window length.")

    # Calculate average time between measurements
    dt = np.mean(np.diff(t))

    # Smooth mass measurements
    liquid["smoothed_mass"] = savgol_filter(
        m,
        window_length=window_length,
        polyorder=polynomial_degree
    )

    # Differentiate smoothed mass to calculate mass flow
    liquid["mass_flow"] = -savgol_filter(
        m,
        window_length=window_length,
        polyorder=polynomial_degree,
        deriv=1,
        delta=dt
    )

    return liquid

def calculate_discharge_coefficients(liquid, area, model, pressure_drop_psi=None):
    from CoolProp.CoolProp import PropsSI
    from injector_flow_models import mass_flow

    # Extract pressure measurements and convert to Pa
    p_up = liquid["pre_injector_pressure"].to_numpy() * PSI_TO_PA
    p_down = liquid["chamber_pressure"].to_numpy() * PSI_TO_PA
    p_tank = liquid["tank_pressure"].to_numpy() * PSI_TO_PA

    pressure_drop = (liquid["pre_injector_pressure"] - liquid["chamber_pressure"]).to_numpy()

    # Extract experimental mass flow rates
    experimental_flow = liquid["mass_flow"].to_numpy()

    # Calculate pointwise discharge coefficients
    coefficients = []

    for i in range(len(p_up)):

        drop_psi = pressure_drop[i]
        if p_down[i] <= 0 or p_tank[i] <= 0 or drop_psi <= 0:
            coefficients.append(np.nan)
            continue
        if pressure_drop_psi is not None and not pressure_drop_psi[0] <= drop_psi <= pressure_drop_psi[1]:
            coefficients.append(np.nan)
            continue
        try:
            t_up = PropsSI("T", "P", p_tank[i], "Q", 0, "N2O")
            ideal_flow = mass_flow(area, 1, p_up[i], t_up, p_down[i], model, "N2O")
            # Calculate discharge coefficient
            if np.isfinite(ideal_flow) and ideal_flow > 0:
                discharge_coefficient = experimental_flow[i] / ideal_flow
            else:
                discharge_coefficient = np.nan

        except (ValueError, OverflowError, ZeroDivisionError):
            discharge_coefficient = np.nan

        coefficients.append(discharge_coefficient)

    return np.array(coefficients)

def fit_discharge_coefficient(liquid, model):

    # Extract experimental mass flow
    experimental_flow = liquid["mass_flow"].to_numpy()

    # Recover theoretical mass flow from individual coefficients
    coefficients = liquid[f"{model}_coefficients"].to_numpy()

    with np.errstate(divide="ignore", invalid="ignore"):
        theoretical_flow = experimental_flow / coefficients

    # Remove invalid measurements
    valid = (
        np.isfinite(experimental_flow)
        & np.isfinite(theoretical_flow)
        & (theoretical_flow > 0)
    )

    x = theoretical_flow[valid]
    y = experimental_flow[valid]

    if len(x) == 0:
        raise ValueError("No valid measurements available.")

    # Calculate least-squares slope through origin
    c_discharge = np.sum(x * y) / np.sum(x**2)

    return c_discharge


def graph_mass_smoothing(liquid, p):

    fig, ax = plt.subplots(figsize=(10, 5.625))

    ax.plot(
        liquid["time"],
        liquid["oxidizer_mass"],
        color=p["cyan"],
        alpha=0.4,
        linewidth=1.0,
        label="Raw mass"
    )

    ax.plot(
        liquid["time"],
        liquid["smoothed_mass"],
        color=p["orange"],
        linewidth=2.0,
        label="Smoothed mass"
    )

    ax.set_xlabel("Elapsed time (s)")
    ax.set_ylabel("Oxidizer mass (kg)")
    ax.set_title("Oxidizer Mass During Hot Fire", color=p["text"], pad=15)

    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    plt.show()


def graph_discharge_coefficients(liquid, p):

    delta_p = (
        liquid["pre_injector_pressure"] -
        liquid["chamber_pressure"]
    )

    fig, ax = plt.subplots(figsize=(10, 5.625))

    models = {
        "SPI": (p["cyan"], "--"),
        "HEM": (p["lime"], "-."),
        "Dyer": (p["orange"], "-")
    }

    for model, (color, style) in models.items():

        ax.plot(
            delta_p,
            liquid[f"{model}_coefficients"],
            linestyle="None",
            marker=".",
            markersize=4,
            color=color,
            alpha=0.8,
            label=model
        )

    ax.set_xlabel("Injector pressure drop (psi)")
    ax.set_ylabel("Discharge coefficient")
    ax.set_title("Discharge Coefficient vs Pressure Drop", pad=15)

    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    plt.show()


def graph_discharge_coefficients_over_time(liquid, p):

    fig, ax = plt.subplots(figsize=(10, 5.625))

    models = {
        "SPI": p["cyan"],
        "HEM": p["lime"],
        "Dyer": p["orange"]
    }

    for model, color in models.items():

        ax.plot(
            liquid["time"],
            liquid[f"{model}_coefficients"],
            linestyle="None",
            marker=".",
            markersize=4,
            color=color,
            alpha=0.8,
            label=model
        )

    ax.set_xlabel("Elapsed time (s)")
    ax.set_ylabel("Discharge coefficient")
    ax.set_title("Discharge Coefficient During Hot Fire", pad=15)

    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    plt.show()


def graph_mass_fitting(liquid, p):

    fig, ax = plt.subplots(figsize=(10, 5.625))

    ax.plot(
        liquid["time"],
        liquid["smoothed_mass"],
        color=p["orange"],
        linewidth=2.0,
        label="Smoothed experimental mass"
    )

    ax.set_xlabel("Elapsed time (s)")
    ax.set_ylabel("Oxidizer mass (kg)")
    ax.set_title("Experimental Mass Model", pad=15)

    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    plt.show()


def graph_combined(liquid, p, title="Hotfire Analysis", output=None, show=True):

    # Create figure with three panels
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Define model colors
    colors = {
        "SPI": p["cyan"],
        "HEM": p["lime"],
        "Dyer": p["orange"]
    }

    # Calculate regression discharge coefficients
    cd_values = {}

    for model in ["SPI", "HEM", "Dyer"]:
        try:
            cd_values[model] = fit_discharge_coefficient(liquid, model)
        except ValueError:
            cd_values[model] = np.nan

    # Graph 1: Mass smoothing
    axes[0].plot(
        liquid["time"],
        liquid["oxidizer_mass"],
        color=p["cyan"],
        alpha=0.4,
        linewidth=1,
        label="Raw mass"
    )

    axes[0].plot(
        liquid["time"],
        liquid["smoothed_mass"],
        color=p["orange"],
        linewidth=2,
        label="Smoothed mass"
    )

    axes[0].set_title("Mass Smoothing")
    axes[0].set_xlabel("Elapsed time (s)")
    axes[0].set_ylabel("Oxidizer mass (kg)")

    # Calculate injector pressure drop
    delta_p = (
        liquid["pre_injector_pressure"] -
        liquid["chamber_pressure"]
    )

    # Graph 2: Cd vs pressure drop
    for model, color in colors.items():

        axes[1].plot(
            delta_p,
            liquid[f"{model}_coefficients"],
            ".",
            color=color,
            markersize=4,
            label=f"{model} (Cd = {cd_values[model]:.3f})"
        )

    axes[1].set_title("Cd vs Pressure Drop")
    axes[1].set_xlabel("Injector pressure drop (psi)")
    axes[1].set_ylabel("Discharge coefficient")

    # Graph 3: Cd vs time
    for model, color in colors.items():

        axes[2].plot(
            liquid["time"],
            liquid[f"{model}_coefficients"],
            ".",
            color=color,
            markersize=4,
            label=f"{model} (Cd = {cd_values[model]:.3f})"
        )

    axes[2].set_title("Cd vs Time")
    axes[2].set_xlabel("Elapsed time (s)")
    axes[2].set_ylabel("Discharge coefficient")

    # Format all panels
    for ax in axes:
        ax.grid(True)
        ax.legend(fontsize=9)

    fig.suptitle(
        title,
        fontsize=20,
        fontweight="bold"
    )

    fig.tight_layout(rect=[0, 0, 1, 0.93])

    if output is not None:
        fig.savefig(output, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def set_plot_theme(theme="dark"):

    if theme == "dark":
        p = {
            "canvas": "#0B111C",
            "axes": "#121C2B",
            "text": "#E8EEF7",
            "muted": "#9CAFC4",
            "grid": "#2A3B4E",
            "frame": "#34475C",
            "legend": "#101A29",
            "cyan": "#49C9F2",
            "orange": "#FF852B",
            "lime": "#A5E460",
            "purple": "#C39AF2",
        }

    elif theme == "light":
        p = {
            "canvas": "#FFFFFF",
            "axes": "#F7F9FC",
            "text": "#18263A",
            "muted": "#56697F",
            "grid": "#DCE5EF",
            "frame": "#C5D1DF",
            "legend": "#FFFFFF",
            "cyan": "#087DA7",
            "orange": "#C45C1D",
            "lime": "#59831D",
            "purple": "#7950A8",
        }

    else:
        raise ValueError("Theme must be 'dark' or 'light'.")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "figure.facecolor": p["canvas"],
        "axes.facecolor": p["axes"],
        "savefig.facecolor": p["canvas"],
        "text.color": p["text"],
        "axes.labelcolor": p["text"],
        "axes.edgecolor": p["frame"],
        "xtick.color": p["muted"],
        "ytick.color": p["muted"],
        "grid.color": p["grid"],
        "grid.linewidth": 0.7,
        "axes.axisbelow": True,
        "axes.titlesize": 14,
        "axes.titleweight": "semibold",
        "axes.labelsize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "legend.facecolor": p["legend"],
        "legend.edgecolor": p["frame"],
        "lines.linewidth": 2.0,
    })

    return p

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Input telemetry CSV (one firing per file)")
    parser.add_argument("--column", action="append", default=[], metavar="ROLE=HEADER",
                        help=f"Override a CSV header. Roles: {', '.join(DEFAULT_COLUMNS)}")
    parser.add_argument("--time-unit", choices=("s", "ms", "us"), default="s")
    parser.add_argument("--pressure-unit", choices=("psi", "kPa", "Pa"), default="psi",
                        help="Common absolute pressure unit for all three pressure channels")
    parser.add_argument("--separator", default=",", help="CSV delimiter")
    parser.add_argument("--thrust-threshold", type=float, default=0, help="Burn detection threshold in N")
    parser.add_argument("--liquid-end", type=float, required=True,
                        help="End of liquid phase in seconds after detected burn onset")
    parser.add_argument("--area", type=float, required=True, help="Total injector flow area in m²")
    parser.add_argument("--endpoint-masses", nargs=2, type=float, metavar=("START_KG", "END_KG"),
                        help="Mass at burn onset and liquid-phase end. Default: fit a line to the measured mass.")
    parser.add_argument("--pressure-drop", nargs=2, type=float, metavar=("MIN_PSI", "MAX_PSI"),
                        help="Optional inclusive pressure-drop filter in psi")
    parser.add_argument("--output", type=Path, help="Plot path. Default: INPUT_analysis.png beside the CSV.")
    parser.add_argument("--theme", choices=("light", "dark"), default="dark")
    parser.add_argument("--show", action="store_true", help="Open the plot interactively")
    args = parser.parse_args()

    try:
        columns = {}
        for entry in args.column:
            role, _, header = entry.partition("=")
            if role not in DEFAULT_COLUMNS or not header.strip() or role in columns:
                raise ValueError(f"Invalid or repeated column override: {entry!r}")
            columns[role] = header.strip()

        if not np.isfinite([args.area, args.liquid_end, args.thrust_threshold]).all():
            raise ValueError("Area, liquid-phase end, and thrust threshold must be finite.")
        if args.area <= 0 or args.liquid_end <= 0 or args.thrust_threshold < 0:
            raise ValueError("Area and liquid-phase end must be positive and thrust threshold nonnegative.")
        if args.pressure_drop is not None:
            low, high = args.pressure_drop
            if not np.isfinite([low, high]).all() or not 0 <= low <= high:
                raise ValueError("Pressure-drop bounds must be finite, nonnegative and ordered.")

        df = load_data(args.csv, columns, args.time_unit, args.pressure_unit, args.separator)
        burn = extract_burn(df, args.thrust_threshold)
        if args.liquid_end > burn["time"].iloc[-1] + 1e-9:
            raise ValueError(f"Liquid-phase end exceeds the detected burn duration ({burn['time'].iloc[-1]:g} s).")
        liquid = burn.loc[burn["time"] <= args.liquid_end + 1e-9].copy()
        if len(liquid) < 2:
            raise ValueError("The liquid window must contain at least two distinct timestamps.")

        if args.endpoint_masses is None:
            t = liquid["time"].to_numpy()
            slope, start_mass = np.polyfit(t, liquid["oxidizer_mass"], 1)
            if slope >= 0:
                raise ValueError("Measured mass has no decreasing trend in this window.")
            liquid["smoothed_mass"] = start_mass + slope * t
            liquid["mass_flow"] = -slope
        else:
            start_mass, end_mass = args.endpoint_masses
            if not np.isfinite([start_mass, end_mass]).all() or not start_mass > end_mass >= 0:
                raise ValueError("Endpoint masses must be finite, nonnegative and decreasing.")
            liquid = smooth_mass_manual(liquid, [(0, start_mass), (args.liquid_end, end_mass)])

        output = args.output or args.csv.with_name(f"{args.csv.stem}_analysis.png")
        if output.resolve() == args.csv.resolve():
            raise ValueError("Plot output must differ from the input CSV path.")
        fitted_models = 0
        for model in MODELS:
            liquid[f"{model}_coefficients"] = calculate_discharge_coefficients(
                liquid, args.area, model, args.pressure_drop
            )
            count = liquid[f"{model}_coefficients"].notna().sum()
            try:
                coefficient = fit_discharge_coefficient(liquid, model)
            except ValueError:
                print(f"{model}: no valid measurements for a fit")
            else:
                print(f"{model} regression Cd: {coefficient:.4f} ({count}/{len(liquid)} rows)")
                fitted_models += 1

        if not fitted_models:
            raise ValueError("No models could be fitted. Check pressure units, values and filter bounds.")
        if not args.show:
            plt.switch_backend("Agg")
        with plt.rc_context():
            palette = set_plot_theme(args.theme)
            graph_combined(liquid, palette, title=args.csv.stem, output=output, show=args.show)
        print(f"Saved {output}")
    except (ValueError, OSError, ImportError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
