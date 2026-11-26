"""Load the pose-check yaml. These numbers are the MuJoCo hold, not a model."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[4]


@dataclass(frozen=True)
class PoseBankConfig:
    hold_s: float
    width: int
    height: int
    timestep: float = 0.005
    attach_distance: float = 0.14
    penetration_m: float = 0.01

    def __post_init__(self) -> None:
        if self.hold_s <= 0.0:
            raise ValueError(f"hold_s must be > 0, got {self.hold_s}")
        if self.width < 16 or self.height < 16:
            raise ValueError(f"image size must be at least 16 px, got {self.width}x{self.height}")
        if self.timestep <= 0.0:
            raise ValueError(f"timestep must be > 0, got {self.timestep}")
        if self.attach_distance <= 0.0:
            raise ValueError(f"attach_distance must be > 0, got {self.attach_distance}")
        if self.penetration_m <= 0.0:
            raise ValueError(f"penetration_m must be > 0, got {self.penetration_m}")


def load_config(path: Path) -> PoseBankConfig:
    raw = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must be a mapping")
    allowed = set(PoseBankConfig.__dataclass_fields__)
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"unknown pose-bank config keys: {sorted(unknown)}")
    missing = {"hold_s", "width", "height"} - set(raw)
    if missing:
        raise ValueError(f"pose-bank config missing keys: {sorted(missing)}")
    return PoseBankConfig(**raw)
