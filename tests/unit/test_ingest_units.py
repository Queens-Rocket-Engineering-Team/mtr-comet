from pathlib import Path

import pytest

from comet.core.units import STANDARD_ATMOSPHERE_PA, psia
from comet.ingest import ingest

PT1 = "channels:\n  PT1: {}\n"


def _test(tmp_path: Path, header: str, row: str, descriptor: str) -> Path:
    """Write a two-row CSV and a descriptor for it, returning the descriptor path."""
    (tmp_path / "d.csv").write_text(
        f"device_timestamp_s,{header}\n0.0,{row}\n1.0,{row}\n"
    )
    (tmp_path / "d.yaml").write_text(f"data: d.csv\n{descriptor}")
    return tmp_path / "d.yaml"


def test_ingest_gauge_becomes_absolute_pa(tmp_path):
    run = ingest(_test(tmp_path, "PT1_psig", "10", "ambient: 14.0 psia\n" + PT1))
    assert run.channels["PT1"].unit == "Pa"
    assert run.channels["PT1"].values[0] == pytest.approx(psia(24.0))
    assert run.ambient == pytest.approx(psia(14.0))


def test_ingest_warns_without_ambient(tmp_path):
    with pytest.warns(UserWarning, match="ambient"):
        run = ingest(_test(tmp_path, "PT1_psig", "0", PT1))
    assert run.channels["PT1"].values[0] == pytest.approx(STANDARD_ATMOSPHERE_PA)


def test_ingest_bare_psi_names_the_column(tmp_path):
    with pytest.raises(ValueError, match="PT1_psi"):
        ingest(_test(tmp_path, "PT1_psi", "0", "ambient: 14.7 psia\n" + PT1))


def test_ingest_unitless_range_is_refused(tmp_path):
    d = "ambient: 14.7 psia\nchannels:\n  PT1: {range: [-15, 1000]}\n"
    with pytest.raises(ValueError):
        ingest(_test(tmp_path, "PT1_psig", "0", d))


def test_ingest_range_dimension_must_match_column(tmp_path):
    d = "ambient: 14.7 psia\nchannels:\n  PT1: {range: [0 kg, 10 kg]}\n"
    with pytest.raises(ValueError, match="PT1"):
        ingest(_test(tmp_path, "PT1_psig", "0", d))


def test_ingest_mcgill_thrust_is_newtons():
    run = ingest(Path("tests/data/mcgill-hf4-2022.yaml"))
    assert run.channel("thrust").unit == "N"


def test_ingest_ignores_columns_not_in_descriptor(tmp_path):
    """Unnamed columns are never converted, so an odd unit or none at all is fine."""
    run = ingest(
        _test(tmp_path, "PT1_psig,TC1_C,Raw", "0,0,0", "ambient: 14.7 psia\n" + PT1)
    )
    assert list(run.channels) == ["PT1"]


def test_ingest_named_channel_missing_from_data(tmp_path):
    d = "ambient: 14.7 psia\nchannels:\n  PT2: {}\n"
    with pytest.raises(ValueError, match="PT2"):
        ingest(_test(tmp_path, "PT1_psig", "0", d))
