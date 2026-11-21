
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from scipy.signal import find_peaks
from scipy.signal import savgol_filter
from scipy.interpolate import PchipInterpolator
from scipy.interpolate import UnivariateSpline
from scipy.integrate import trapezoid
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import minimize_scalar
from scipy.optimize import minimize

from CoolProp.CoolProp import PropsSI

from injector_flow_models import mass_flow
from injector_flow_models import coefficient_of_discharge


def load_data(filename):

    # Load the data
    df = pd.read_csv(filename)

    # Convert device timestamps to elapsed seconds
    df["time"] = df["device_timestamp"] - df["device_timestamp"].iloc[0]

    # Extract important measurements
    df["thrust"] = df["LCThrust [NEWTONS]"]
    df["tank_pressure"] = df["PT202 [PSI]"]
    df["pre_injector_pressure"] = df["PT203 [PSI]"]
    df["chamber_pressure"] = df["PT204 [PSI]"]
    df["oxidizer_mass"] = df["LCFill [KILOGRAMS]"]

    return df


def extract_burn(df):

    # Find where the valve first opens
    valve_start = df.index[df["valve_AV205"] == 1][0]

    # Only consider data after the valve opens
    region = df.loc[valve_start:]

    # Find first and last positive thrust values
    positive = region.index[region["thrust"] > 0]

    burn_start = positive[0]
    burn_end = positive[-1]

    # Create burn DataFrame
    burn = df.loc[burn_start:burn_end].copy()

    # Reset elapsed time to zero
    burn["time"] -= burn["time"].iloc[0]

    # Sort data and remove duplicate timestamps
    burn = burn.sort_values("time")
    burn = burn.drop_duplicates(subset="time")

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

def calculate_discharge_coefficients(liquid, area, model):

    # Extract pressure measurements and convert to Pa
    p_up = liquid["pre_injector_pressure"].to_numpy() * 6894.757
    p_down = liquid["chamber_pressure"].to_numpy() * 6894.757
    p_tank = liquid["tank_pressure"].to_numpy() * 6894.757

    # Extract experimental mass flow rates
    experimental_flow = liquid["mass_flow"].to_numpy()

    # Calculate upstream temperature from tank saturation pressure
    t_up = np.array([
        PropsSI("T", "P", p, "Q", 0, "N2O")
        for p in p_tank
    ])

    # Calculate pointwise discharge coefficients
    coefficients = []

    for i in range(len(p_up)):

        # Ignore invalid pressure measurements
        if p_up[i] <= p_down[i] or p_up[i] - p_down[i] > 240 * 6894.757 or p_up[i] - p_down[i] < 180 * 6894.757:
            coefficients.append(np.nan)
            continue

        try:
            # Calculate theoretical mass flow with Cd = 1
            ideal_flow = mass_flow(
                area, 1, p_up[i], t_up[i], p_down[i], model, "N2O"
            )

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


def graph_combined(liquid, p, title="Hotfire Analysis"):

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

    # Save combined graph
    fig.savefig(
        f"{title.replace(' ', '_')}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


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

# Main program

filename = "hot-fire-2026-07-11-163113.csv"
transition_time = 3.5

hole_diameter = 0.0015875
area_of_one_hole = np.pi * (hole_diameter / 2)**2
holes = 50
area = area_of_one_hole * holes

# Smoothing parameters
polynomial_degree = 2
peak_prominence = 0.1

# Load data and extract burn
df = load_data(filename)
burn = extract_burn(df)

# Restrict data to liquid phase
liquid = burn[burn["time"] <= transition_time].copy()

# Manually specify mass at different times
control_points = [
    (0.0, 10.7),
    (3.5, 5.5)
]

initial_mass = 10.7
final_mass = 5.5

# liquid = smooth_mass_midpoints(liquid, polynomial_degree, peak_prominence, initial_mass, final_mass)
# liquid = smooth_mass_area(liquid, initial_mass, final_mass, degree=polynomial_degree)
# liquid = smooth_mass_savgol(liquid)
liquid = smooth_mass_manual(liquid, control_points)

for model in ["SPI", "HEM", "Dyer"]:

    liquid[f"{model}_coefficients"] = calculate_discharge_coefficients(liquid, area, model)

    c_discharge = fit_discharge_coefficient(liquid, model)

    print(f"{model} regression Cd: {c_discharge:.4f}")

# Select graph theme
p = set_plot_theme("dark")

# Graph results
# graph_mass_smoothing(liquid, p)
# graph_discharge_coefficients(liquid, p)
# graph_discharge_coefficients_over_time(liquid, p)
# graph_mass_fitting(liquid, p)
graph_combined(liquid, p, title="Linear Smoothing")
