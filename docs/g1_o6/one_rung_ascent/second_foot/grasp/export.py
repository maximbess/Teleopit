"""Export the ring-only stream with its actual command-boundary states."""

from pathlib import Path

import numpy as np

from sensitivity import (
    BOUNDARY,
    DEFAULT_FIXTURE,
    RING,
    SOURCE,
    commands,
    execute,
    prepare,
    seed,
)


def export():
    base = dict(np.load(SOURCE / "whole_body/commands.npz"))
    env, _ = prepare(None, DEFAULT_FIXTURE)
    seed(env, base)
    qpos = list(base["qpos"][: BOUNDARY + 1])
    qvel = list(base["qvel"][: BOUNDARY + 1])
    ctrl = list(base["ctrl"][:BOUNDARY])

    def boundary(ms, data, nominal, requested):
        if ms % 20 == 19:
            ctrl.append(data.ctrl.copy())
            qpos.append(data.qpos.copy())
            qvel.append(data.qvel.copy())

    execute(env.model, env.data, base, 0.02, boundary)
    ctrl = np.array(ctrl)
    original = commands(base)
    difference = ctrl - original
    other = np.delete(difference, env.model.actuator(RING).id, axis=1)
    assert not other.any() and np.max(abs(np.diff(ctrl, axis=0))) <= 0.02 + 1e-12
    assert np.max(abs(difference)) <= 0.02 + 1e-12
    out = Path(__file__).parent
    np.savez_compressed(
        out / "ring_delta.npz",
        time_s=base["time"],
        actuator_name=RING,
        additive_rad=difference[:, env.model.actuator(RING).id],
    )
    stream = {
        k: np.concatenate([base[k], base[k][-1:]])
        for k in ("support", "phase", "moving", "grip")
    }
    stream.update(
        time=np.arange(len(ctrl) + 1) * 0.02,
        ctrl=np.vstack([ctrl, ctrl[-1]]),
        qpos=qpos,
        qvel=qvel,
    )
    np.savez_compressed(out / "ring_commands.npz", **stream)


if __name__ == "__main__":
    export()
