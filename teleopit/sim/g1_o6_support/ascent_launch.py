"""Verified source slices for the G6 ascent, including native servo preparation."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from .ladder_campaign import file_hash

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FIXTURE = ROOT / "docs/g1_o6/one_rung_ascent/launch.npz"
RAW_ARCHIVE = ROOT / "outputs/g1_o6/rung7_redistribution_verified"
RAW_SCENE = ROOT / "outputs/g1_o6/g6_thumb_reference/runs/control_screen/scene.mjb"


def archive_fixture(archive):
    ledger = json.loads(
        (ROOT / "docs/g1_o6/rung7_redistribution/raw_sha256.json").read_bytes()
    )
    provenance = {}

    def checked(folder, file):
        path = Path(archive) / folder / file
        digest = file_hash(path)
        if digest != ledger[folder][file]:
            raise ValueError(f"changed measured source: {folder}/{file}")
        provenance[f"{folder}/{file}"] = digest
        return path

    left = "free_left_1/release"
    resolved = json.loads(checked(left, "resolved.json").read_bytes())
    time = json.loads(checked(left, "outcome.json").read_bytes())["events"][
        "open_request1"
    ]
    result = {
        f"initial_{k}": np.asarray(resolved["unassisted_launch"][k])
        for k in ("qpos", "qvel", "ctrl")
    }
    stance = resolved["floating_stance"]
    result.update(
        stance_ids=np.array(resolved["stance_actuators"]),
        gain_ratio=np.asarray(stance["final_kp"]) / np.asarray(stance["initial_kp"]),
        scene_sha256=resolved["source_sha256"]["scene.mjb"],
        launch_time_s=time,
    )
    for side in ("left", "right"):
        with np.load(
            checked(f"free_{side}_1/release", "commands.npz"), allow_pickle=False
        ) as saved:
            clear = np.flatnonzero(saved["phase"] == "clear1")[-1]
            result[f"{side}_open_qpos"] = saved["qpos"][clear]
            result[f"{side}_open_ctrl"] = saved["ctrl"][clear]
            if side == "left":
                (i,) = np.flatnonzero(abs(saved["time"] - time) < 1e-8)
                result["preparation_ctrl"] = saved["ctrl"][: i + 1]
                result.update(
                    {f"launch_{k}": saved[k][i] for k in ("qpos", "qvel", "ctrl")}
                )
    with np.load(
        checked("free_left_1/control", "commands.npz"), allow_pickle=False
    ) as saved:
        first = np.flatnonzero(saved["phase"] == "control")[0]
        ids = np.arange(first - 1, first + 100)
        result.update(
            baseline_qpos=saved["qpos"][ids], baseline_ctrl=saved["ctrl"][ids + 1]
        )
    result["source_paths"] = np.array(list(provenance))
    result["source_sha256"] = np.array(list(provenance.values()))
    return result


def fixture(source=DEFAULT_FIXTURE):
    path = Path(source)
    if path.is_dir():
        return archive_fixture(path)
    with np.load(path, allow_pickle=False) as saved:
        return dict(saved)


def measured_launch(source=DEFAULT_FIXTURE):
    data = fixture(source)
    return tuple(data[f"launch_{key}"] for key in ("qpos", "qvel", "ctrl"))


def open_template(source, side):
    data = fixture(source)
    return data[f"{side}_open_qpos"], data[f"{side}_open_ctrl"]


def load_launch_model(scene=None, source=DEFAULT_FIXTURE):
    path = (
        Path(scene) if scene is not None else DEFAULT_FIXTURE.with_name("scene.mjb.gz")
    )
    expected = str(fixture(source)["scene_sha256"])
    if path.suffix != ".gz":
        if file_hash(path) != expected:
            raise ValueError("compiled ascent scene SHA-256 mismatch")
        return mujoco.MjModel.from_binary_path(str(path))
    with gzip.open(path, "rb") as compressed:
        raw = compressed.read()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("bundled ascent scene SHA-256 mismatch")
    return mujoco.MjModel.from_binary_path("scene.mjb", assets={"scene.mjb": raw})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=RAW_ARCHIVE)
    parser.add_argument("--out", type=Path, default=DEFAULT_FIXTURE)
    args = parser.parse_args()
    np.savez_compressed(args.out, **archive_fixture(args.archive))


if __name__ == "__main__":
    main()
