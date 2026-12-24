"""Cross-check the batched contact classifier against the reference on identical contacts."""
import numpy as np
import torch

from teleopit.sim.g1_o6_support.pose_contacts import contact_group, hand_body
from teleopit.sim.g1_o6_support.regrasp_measure import hand_state
from train_mimic.tasks.tracking.mdp.g6_batch import Batch


def test_warp_grasps_match_reference_on_warp_contacts():
    batch = Batch(6, "cpu", 42)
    obs = batch.observe()
    targets = torch.where(batch.demo[:, None], batch.rungs[batch.frames], batch.static_rungs)
    data = batch.data
    count = int(data.nacon.numpy()[0])
    assert count <= data.naconmax
    assert np.all(data.nefc.numpy() <= data.njmax)
    contacts = data.contact
    forces = data.efc.force.numpy()
    for world, target in enumerate(targets.tolist()):
        for h, side in enumerate(("left", "right")):
            details = []
            for j in np.flatnonzero(contacts.worldid.numpy()[:count] == world):
                geoms = [batch.model.geom(int(g)) for g in contacts.geom.numpy()[j]]
                bodies = [batch.model.body(int(g.bodyid[0])).name for g in geoms]
                hand = [hand_body(body, side) for body in bodies]
                if sum(hand) != 1:
                    continue
                k = hand.index(True)
                addr = contacts.efc_address.numpy()[j, 0]
                details.append(dict(
                    target=geoms[1-k].name == f"left_ladder_rung_{target[h]:02d}",
                    normal_force_N=forces[world, addr] if addr >= 0 else 0.,
                    group=contact_group(bodies[k]),
                    position_world_m=contacts.pos.numpy()[j],
                    normal_on_hand_world=contacts.frame.numpy()[j, 0] * (1 if k else -1),
                ))
            height = float(batch.rung_z[max(1, target[h])])
            expected = hand_state(details, height) == "grasp"
            assert bool(obs[world, 35+h]) == expected
