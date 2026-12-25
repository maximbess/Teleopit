"""Pinned G6 archive and compiled ladder geometry."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from teleopit.sim.g1_o6.config import Config
from teleopit.sim.g1_o6.model import build_model
from teleopit.sim.g1_o6_support.ascent_launch import fixture, load_launch_model
from teleopit.sim.ladder_config import compiled_ladder, geometry_matrix

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "docs/g1_o6/one_rung_ascent/scene.mjb.gz"
MANIFEST = ROOT / "docs/g1_o6/one_rung_ascent/manifest.json"
SCENE_SHA = "c4b50161e27f5d778c53cfa639e679152095bee61b8be9a3beb256ae7799e09a"
LAUNCH_SHA = "c8aba967384de3501016475418f754bae7e268d8feaeeb9d9d27b88ec7da51b6"


def test_archived_g6_scene_hash_and_actuators() -> None:
    raw = gzip.open(SCENE, "rb").read()
    assert hashlib.sha256(raw).hexdigest() == SCENE_SHA
    model = load_launch_model()
    manifest = json.loads(MANIFEST.read_text())
    assert model.nu == 41
    assert model.nq == 58
    assert model.neq == 10
    assert model.opt.timestep == 0.001
    assert [model.actuator(i).name for i in range(model.nu)] == manifest["actuator_names"]
    assert str(fixture()["scene_sha256"]) == SCENE_SHA
    launch = ROOT / "docs/g1_o6/one_rung_ascent/launch.npz"
    digest = hashlib.sha256(launch.read_bytes()).hexdigest()
    assert digest == LAUNCH_SHA


def test_g6_builder_matches_archive_ladder_geometry() -> None:
    archive = load_launch_model()
    built, *_ = build_model(Config(), ladder=geometry_matrix()["G6"])
    g6 = geometry_matrix()["G6"]
    assert compiled_ladder(archive, g6)["geometry_sha256"] == compiled_ladder(built, g6)[
        "geometry_sha256"
    ]
    for model in (archive, built):
        assert model.nu == 41
        for face in ("left", "right"):
            for index in range(1, 9):
                geom = model.geom(f"{face}_ladder_rung_{index:02d}")
                np.testing.assert_allclose(geom.size, (0.04, 0.27, 0.01905))
                assert int(model.geom_contype[geom.id]) == 1
        rung1 = model.geom("left_ladder_rung_01")
        rung2 = model.geom("left_ladder_rung_02")
        np.testing.assert_allclose(rung1.pos, (-0.758878, 0.0, 0.265), atol=1e-6)
        np.testing.assert_allclose(
            rung2.pos - rung1.pos, (0.096452, 0.0, 0.265), atol=1e-6
        )


def test_training_limb_collision_meshes_reflect_across_ladder_center():
    from scipy.spatial import cKDTree
    from train_mimic.tasks.tracking.config.g6 import playback_model
    from train_mimic.tasks.tracking.mdp.g6_sample import load_training_sampler
    from train_mimic.tasks.tracking.pose_bank.g6_refit import restore

    model = playback_model()
    sampler = load_training_sampler()
    original = restore(model, sampler.static_poses[6])
    mirrored = restore(model, sampler.reflected_poses[6])

    def vertices(data, geom):
        mesh = model.geom_dataid[geom]
        start = model.mesh_vertadr[mesh]
        points = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
        return points @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]

    def parts(body):
        return [i for i in np.flatnonzero(model.geom_bodyid == body.id)
                if "_omni_" in model.geom(i).name]

    checked = set()
    for i in range(model.nbody):
        left = model.body(i)
        if not left.name.startswith("left_") or not parts(left):
            continue
        right = model.body("right_" + left.name[5:])
        for a, b in zip(parts(left), parts(right), strict=True):
            expected = vertices(original, a) * [1, -1, 1]
            actual = vertices(mirrored, b)
            assert expected.shape == actual.shape
            assert cKDTree(expected).query(actual)[0].max() < 1e-7, left.name
            checked.add(left.name)
    assert {"left_ankle_roll_link", "left_knee_link", "left_elbow_link"} <= checked
