from pathlib import Path
from typing import Annotated

import numpy as np
import pytest

import comet.api
from comet.analysis.detectors import tank_pressure_drop, thrust_above
from comet.analysis.metrics import oxidizer_mass_used
from comet.core.plugins import detector, metric
from comet.core.types import Channel, Region, Run, Series, Tag
from comet.core.units import DIMENSIONLESS, Dimensionless
from comet.ingest import ingest

HOTFIRE = Path("tests/data/hot-fire-2026-07-11.yaml")


def test_inputs_reads_tag_from_annotation():
    assert comet.api.channel_inputs(tank_pressure_drop) == {"p": "tank_pressure"}
    assert comet.api.region_inputs(tank_pressure_drop) == {}


def test_region_inputs_list_kinds_in_priority_order():
    assert comet.api.region_inputs(oxidizer_mass_used) == {
        "region": ["burn", "cold_flow"]
    }


def test_metric_with_untyped_region_is_refused():
    with pytest.raises(TypeError, match="typed region"):

        @metric
        def bad(region: Region) -> Dimensionless:
            return 0.0


def test_setting_text_is_converted():
    run = ingest(HOTFIRE)
    assert comet.api.detect(run, "thrust_above", threshold="0.1 kN") == thrust_above(
        run.channel("thrust"), threshold=100.0
    )


def test_setting_without_unit_is_refused():
    with pytest.raises(TypeError, match="unit"):
        comet.api.detect(ingest(HOTFIRE), "thrust_above", threshold=100)


def test_channel_dimension_is_checked():
    t = np.arange(3.0)
    run = Run({"LC": Channel("LC", t, t, "kg", frozenset({"thrust"}))})
    with pytest.raises(ValueError, match="thrust"):
        comet.api.detect(run, "thrust_above")


def test_metric_without_dimension_is_refused():
    with pytest.raises(TypeError, match="dimension"):

        @metric
        def bad() -> float:
            return 0.0


def test_channel_input_without_dimension_is_refused():
    """Every channel type must say its dimension, so ingest units can be checked."""
    no_dimension = Annotated[Channel, Tag("thrust")]

    with pytest.raises(TypeError, match="dimension"):

        @metric
        def bad_metric(ch: no_dimension) -> Dimensionless:
            return 0.0

    with pytest.raises(TypeError, match="dimension"):

        @detector(kind="burn")
        def bad_detector(ch: no_dimension) -> Region:
            return Region("burn", 0.0, 1.0)


# No fixture has this tag, so the report never picks this metric up
TestOnly = Annotated[Channel, Tag("test_only"), DIMENSIONLESS]


@metric
def wrong_series_unit(ch: TestOnly) -> Series[Dimensionless]:
    return Channel("x", ch.times, ch.values, "kg")


def test_series_output_unit_is_checked():
    t = np.arange(3.0)
    run = Run({"X": Channel("X", t, t, "", frozenset({"test_only"}))})
    with pytest.raises(TypeError, match="wrong_series_unit"):
        comet.api.compute(run, "wrong_series_unit")


@metric
def sample_count(ch: TestOnly) -> Dimensionless:
    return len(ch.values)


def test_integer_result_is_accepted():
    t = np.arange(3.0)
    run = Run({"X": Channel("X", t, t, "", frozenset({"test_only"}))})
    assert comet.api.compute(run, "sample_count") == 3
