import pytest

from comet.core.units import (
    DIMENSIONLESS,
    DURATION,
    FORCE,
    MASS_FLOW_RATE,
    PRESSURE,
    PRESSURE_DIFFERENCE,
    PRESSURE_RATE,
    N,
    display,
    kg_per_s,
    parse,
    psi_delta,
    psi_per_s,
    psia,
    s,
    to_si,
)


def test_helpers_return_si_floats():
    assert (s(0.2), N(100), kg_per_s(0.5)) == (0.2, 100.0, 0.5)
    assert psia(1) == psi_delta(1) == psi_per_s(1) == 6894.757293168361


def test_gauge_pressure_adds_ambient():
    assert parse("30 psig", PRESSURE, 100_000.0) == pytest.approx(psia(30) + 100_000.0)


def test_absolute_pressure_ignores_ambient():
    assert parse("2 bara", PRESSURE, None) == pytest.approx(200_000.0)


def test_level_needs_gauge_or_absolute():
    with pytest.raises(ValueError, match="gauge or absolute"):
        parse("30 psi", PRESSURE, 100_000.0)


def test_plain_pa_is_an_absolute_level():
    assert parse("101325 Pa", PRESSURE, None) == 101_325.0
    with pytest.raises(ValueError, match="gauge or absolute"):
        parse("101.3 kPa", PRESSURE, None)


def test_difference_refuses_gauge():
    assert parse("5 psi", PRESSURE_DIFFERENCE, None) == pytest.approx(psia(5))
    with pytest.raises(ValueError):
        parse("5 psig", PRESSURE_DIFFERENCE, 100_000.0)


def test_gauge_without_ambient_is_refused():
    with pytest.raises(ValueError, match="absolute"):
        parse("14 psig", PRESSURE, None)


def test_bare_number_needs_a_unit_unless_unitless():
    with pytest.raises(ValueError, match="unit"):
        parse("100", FORCE, None)
    assert parse("0.05", DIMENSIONLESS, None) == 0.05


def test_wrong_dimension_is_refused():
    with pytest.raises(ValueError):
        parse("100 kg", FORCE, None)
    assert parse("0.1 s", DURATION, None) == 0.1


def test_unknown_unit_is_a_value_error():
    with pytest.raises(ValueError, match="psx"):
        to_si([1.0], "psx", None)


def test_to_si_accepts_every_fixture_unit():
    for unit, si in [
        ("kN", "N"),
        ("N", "N"),
        ("kg", "kg"),
        ("bool", ""),
        ("A", "A"),
        ("K", "K"),
        ("ohm", "ohm"),
        ("psia", "Pa"),
    ]:
        assert to_si([1.0], unit, None)[1] == si
    assert to_si([2.0], "kN", None)[0].tolist() == [2000.0]


def test_display_uses_team_units():
    """Pressure levels show as gauge, differences and rates in psi, the rest in SI."""
    assert display(psia(30) + 100_000.0, PRESSURE, 100_000.0) == "30.00 psig"
    assert display(psia(5), PRESSURE_DIFFERENCE, 100_000.0) == "5.00 psi"
    assert display(psi_per_s(50), PRESSURE_RATE, 100_000.0) == "50.00 psi/s"
    assert display(1.5, MASS_FLOW_RATE, 100_000.0) == "1.50 kg/s"
    assert display(0.353, DIMENSIONLESS, 100_000.0) == "0.35"


def test_wrong_dimension_is_reported_before_pressure_rules():
    with pytest.raises(ValueError, match="expected s"):
        parse("30 psig", DURATION, 100_000.0)
