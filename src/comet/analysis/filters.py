import numpy as np

from comet.core.types import Channel


def odd_sample_count(ch: Channel, seconds: float) -> int:
    """How many samples span `seconds` of this channel, rounded to an odd number.

    Median and polynomial filters need an odd window so it is centred on a sample.
    """
    dt = float(np.median(np.diff(ch.times)))
    return max(3, round(seconds / dt) | 1)


def despike(ch: Channel, samples: int = 3) -> Channel:
    """Replace each value with the median of its `samples` nearest neighbours.

    Removes isolated spikes while keeping steps and ramps, which a moving average blurs.
    """
    from scipy.signal import medfilt  # lazy: slow import

    # kernel is in samples, not seconds, for single-sample glitches
    # revisit if spikes turn out to be time-based at high frequencies
    return Channel(ch.name, ch.times, medfilt(ch.values, samples), ch.unit, ch.tags)


def savitzky_golay(ch: Channel, window: int = 15, polyorder: int = 2) -> Channel:
    """Smooth by fitting a polynomial to each window of samples (Savitzky-Golay).

    Keeps peaks and slopes better than a moving average of the same width.
    `window` is the number of samples fitted at a time and must be odd so it is
    centered on a sample. `polyorder` is the polynomial degree and must be less
    than `window`. Both are in samples, not seconds.
    """
    from scipy.signal import savgol_filter  # lazy: slow import

    if window % 2 == 0:
        raise ValueError("window must be odd")
    if polyorder >= window:
        raise ValueError("polyorder must be less than window")

    return Channel(
        ch.name, ch.times, savgol_filter(ch.values, window, polyorder), ch.unit, ch.tags
    )


def area_constrained_mass_flow(
    t: np.ndarray,
    m: np.ndarray,
    initial_mass: float,
    final_mass: float,
    degree: int = 2,
) -> np.ndarray:
    """Differentiate the monotone endpoint- and area-constrained mass fit."""
    from scipy.integrate import trapezoid
    from scipy.optimize import minimize

    if len(t) < degree + 1:
        raise ValueError("too few shared samples for the mass polynomial")
    if degree < 2:
        raise ValueError("Degree must be at least 2.")

    # Normalize time between 0 and 1
    duration = t[-1] - t[0]
    u = (t - t[0]) / duration

    # Define linear curve connecting endpoints
    baseline = initial_mass + (final_mass - initial_mass) * u

    # Define polynomial correction terms
    basis = [
        np.polynomial.Polynomial([0, 1, -1]) * np.polynomial.Polynomial([0, -1, 2]) ** k
        for k in range(degree - 1)
    ]

    # Calculate area constraint
    area_error = trapezoid(m - baseline, t)
    areas = np.array([trapezoid(p(u), t) for p in basis])

    # Define objective function
    def objective(coefficients):
        smoothed = baseline.copy()

        for c, p in zip(coefficients, basis, strict=True):
            smoothed += c * p(u)

        return np.sum((m - smoothed) ** 2)

    # Enforce zero signed area
    area_constraint = {"type": "eq", "fun": lambda c: np.dot(areas, c) - area_error}

    # Enforce decreasing mass throughout the interval
    def slope_constraint(coefficients):

        grid = np.linspace(0, 1, 500)
        derivative = np.full_like(grid, final_mass - initial_mass)

        for c, p in zip(coefficients, basis, strict=True):
            derivative += c * p.deriv()(grid)

        return -derivative

    # Optimize polynomial coefficients
    result = minimize(
        objective,
        np.zeros(len(basis)),
        method="SLSQP",
        constraints=[area_constraint, {"type": "ineq", "fun": slope_constraint}],
        options={"maxiter": 2000, "ftol": 1e-10},
    )

    if not result.success:
        raise ValueError(f"Polynomial fitting failed: {result.message}")

    # Construct fitted polynomial
    polynomial = np.polynomial.Polynomial([initial_mass, final_mass - initial_mass])

    for c, p in zip(result.x, basis, strict=True):
        polynomial += c * p

    return -polynomial.deriv()(u) / duration
