import mujoco
import numpy as np


def test_contact_preview_saves_measured_left_thumb_during_right_foot_flight():
    from scripts.g1_o6_ascent_physics import prepare
    from teleopit.sim.g1_o6_support.ascent_grasp_feedback import GraspFeedback
    from teleopit.sim.g1_o6_support.ascent_launch import DEFAULT_FIXTURE

    path = DEFAULT_FIXTURE.parent / "recovery_standoff" / "probe.npz"
    env, _ = prepare(None, DEFAULT_FIXTURE)
    model, data = env.model, env.data
    with np.load(path) as saved:
        commands = saved["ctrl"]
    for command in commands[:-2]:
        data.ctrl[:] = command
        mujoco.mj_step(model, data, nstep=20)
        mujoco.mj_forward(model, data)
    policy = GraspFeedback(model)
    actual = data.qpos.copy()
    nominal = commands[-2]
    assert policy.minimum_loads(data, nominal, (7, 7))[0, 0] < 0.05
    corrected = policy.command(data, nominal, (7, 7))
    assert np.min(policy.minimum_loads(data, corrected, (7, 7))) >= 0.05
    assert np.max(abs(corrected - data.ctrl)) <= 0.0200001
    np.testing.assert_array_equal(data.qpos, actual)
    np.testing.assert_array_equal(corrected[:15], nominal[:15])


def test_right_thumb_seats_while_both_hands_remain_loaded():
    from scripts.g1_o6_ascent_physics import prepare
    from teleopit.sim.g1_o6_support.ascent_grasp_feedback import (
        GraspFeedback,
        SupportHandSeat,
    )
    from teleopit.sim.g1_o6_support.ascent_launch import DEFAULT_FIXTURE

    env, _ = prepare(None, DEFAULT_FIXTURE)
    model, data = env.model, env.data
    feedback = GraspFeedback(model)
    seat = SupportHandSeat(feedback, data, side=1)
    assert feedback.distal_load(data, 1, 7) < 0.05
    for index in range(150):
        command = seat.command(data, index * 0.02)
        assert np.max(abs(command - data.ctrl)) <= 0.0200001
        data.ctrl[:] = command
        mujoco.mj_step(model, data, nstep=20)
        mujoco.mj_forward(model, data)
        assert feedback.loads(data, (7, 7)).min() >= 0.05
    assert feedback.distal_load(data, 1, 7) >= 1
    assert feedback.distal_load(data, 0, 7) >= 0.5


def test_upper_servos_drive_the_measured_start_of_the_independent_reach():
    from scripts.g1_o6_ascent_physics import observe, prepare
    from teleopit.sim.g1_o6_support.ascent_launch import DEFAULT_FIXTURE
    from teleopit.sim.g1_o6_support.ascent_upper_servos import UpperHandServos

    path = DEFAULT_FIXTURE.parent / "upper_hand_diagnostic" / "commands.npz"
    env, _ = prepare(None, DEFAULT_FIXTURE)
    model = env.model
    addr = model.jnt_qposadr[model.actuator_trnid[:, 0]]
    preload = env.data.ctrl - env.data.qpos[addr]
    data = mujoco.MjData(model)
    with np.load(path) as trial:
        data.qpos[:] = trial["recorded_qpos"][0]
        data.ctrl[:] = data.qpos[addr] + preload
        mujoco.mj_forward(model, data)
        controller = UpperHandServos(model, data, preload)
        data.ctrl[:] = trial["ctrl"][0]
        env.data = data
        fz = None
        for i in range(6):
            actual = controller.command(
                data,
                trial["reference_qpos"][i],
                trial["digit_ctrl"][i],
                trial["support"][i],
                str(trial["phase"][i]),
                fz,
            )
            np.testing.assert_allclose(actual, trial["ctrl"][i], atol=1e-9)
            data.ctrl[:] = actual
            mujoco.mj_step(model, data, nstep=20)
            fz = observe(env, [7, 7, 3, 3])[0]["fz"][2:]
            mujoco.mj_forward(model, data)
