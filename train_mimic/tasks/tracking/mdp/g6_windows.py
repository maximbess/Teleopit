"""Native G6 demonstration windows with fingers, velocities and grip events."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scripts.g1_o6_ascent_physics import load_stream
from teleopit.sim.g1_o6_support.ascent_launch import DEFAULT_FIXTURE, fixture
from teleopit.sim.g1_o6_support.hand_profiles import DEFAULT_COMMANDS

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_WINDOWS = ROOT / "outputs/g6_windows/native_windows.npz"
WINDOW = 50
MARGIN = 10


def _grip_events(grip: np.ndarray) -> np.ndarray:
    events = np.zeros_like(grip)
    previous = grip[0].copy()
    for index in range(1, len(grip)):
        changed = grip[index] != previous
        events[index] = np.where(changed, grip[index], 0.0)
        previous = np.where(grip[index] == 0.0, previous, grip[index])
    return events


def build_native_windows(
    commands: Path | str = DEFAULT_COMMANDS,
    *,
    window: int = WINDOW,
    margin: int = MARGIN,
) -> dict[str, np.ndarray]:
    if window < 2 or margin < 0:
        raise ValueError("Need at least two frames and a nonnegative margin")
    stream = load_stream(DEFAULT_FIXTURE, Path(commands))
    qpos = np.asarray(stream["qpos"], dtype=np.float64)
    qvel = np.asarray(stream["qvel"], dtype=np.float64)
    ctrl = np.asarray(stream["ctrl"], dtype=np.float64)
    grip = np.asarray(stream["grip"], dtype=np.float64)
    support = np.asarray(stream["support"], dtype=np.int64)
    phase = np.asarray(stream["phase"])
    time = np.asarray(stream["time"], dtype=np.float64)
    events = _grip_events(grip)
    starts = []
    ends = []
    last = len(qpos) - window
    cursor = 0
    while cursor <= last:
        starts.append(cursor)
        ends.append(cursor + window)
        cursor += window + margin
    if not starts:
        raise ValueError("Window exceeds the recording")
    starts = np.asarray(starts, dtype=np.int64)
    ends = np.asarray(ends, dtype=np.int64)
    return {
        "qpos": qpos,
        "qvel": qvel,
        "ctrl": ctrl,
        "grip": grip,
        "grip_events": events,
        "support": support,
        "phase": phase,
        "time": time,
        "window_start": starts,
        "window_end": ends,
        "window": np.asarray(window),
        "margin": np.asarray(margin),
        "scene_sha256": np.asarray(
            "c4b50161e27f5d778c53cfa639e679152095bee61b8be9a3beb256ae7799e09a"
        ),
    }


def save_native_windows(path: Path | str = DEFAULT_WINDOWS, **kwargs) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **build_native_windows(**kwargs))
    return path


def load_native_windows(path: Path | str = DEFAULT_WINDOWS) -> dict[str, np.ndarray]:
    if Path(path) == DEFAULT_WINDOWS and not DEFAULT_WINDOWS.exists():
        return build_native_windows()
    with np.load(path, allow_pickle=False) as saved:
        if str(saved["scene_sha256"]) != str(fixture()["scene_sha256"]):
            raise ValueError("G6 windows belong to a different scene")
        return {key: saved[key] for key in saved.files}
