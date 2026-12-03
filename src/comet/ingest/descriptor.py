from pathlib import Path

import yaml
from pydantic import BaseModel

from comet.core.types import MotorConfig


class ChannelSpec(BaseModel):
    tags: list[str] = []
    range: tuple[str, str] | None = None
    """Physical sensor limits with units, e.g. ["-15 psig", "1000 psig"]"""

    debounce: str | None = None
    """Shortest real state for a state channel, e.g. "0.05 s\""""


class Descriptor(BaseModel):
    data: Path
    format: str = "qret_csv"
    motor: Path | None = None
    ambient: str | None = None
    """Ambient pressure during the test, e.g. "14.5 psia\""""

    channels: dict[str, ChannelSpec] = {}


def load(path: Path) -> Descriptor:
    """Read a test descriptor, resolving file paths relative to the descriptor."""
    d = Descriptor.model_validate(yaml.safe_load(path.read_text()))
    return d.model_copy(
        update={
            "data": path.parent / d.data,
            "motor": path.parent / d.motor if d.motor else None,
        }
    )


def load_motor(path: Path) -> MotorConfig:
    """Read a motor config file."""
    return MotorConfig.model_validate(yaml.safe_load(path.read_text()))
