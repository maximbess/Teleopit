"""Physical G6 batched rollouts. One Warp world per environment."""
import mujoco
import mujoco_warp as mw
import warp as wp
import numpy as np
import torch

from teleopit.sim.g1_o6.diagnostics import region
from teleopit.sim.g1_o6_support.ascent_launch import load_launch_model
from teleopit.sim.g1_o6_support.pose_contacts import FINGERS, LOADED_N, contact_group
from teleopit.sim.g1_o6_support.regrasp_measure import SUPPORTS
from .g6_controller import SITE_NAMES, five_points
from .g6_sample import load_training_sampler
from ..pose_bank.g6_validate import write_named_qpos


class NativeBatch:
    """CPU reference rollouts share an immutable model and independent MjData."""
    def __init__(self, count, device, seed, random_fraction=.6, episode_length_s=5.):
        from .g6_controller import G6ClimbEnv
        self.sampler = load_training_sampler(seed=seed, random_fraction=random_fraction)
        first = G6ClimbEnv(episode_length_s=episode_length_s)
        self.envs = [first] + [G6ClimbEnv(episode_length_s=episode_length_s, template=first)
                               for _ in range(count - 1)]
        self.rows = [None] * count
        self.reset(torch.arange(count))

    def reset(self, ids):
        for i in ids.tolist():
            self.rows[i] = self.envs[i].reset(sample=self.sampler.sample())

    def observe(self):
        from scripts.g6_train import flat_obs
        return torch.from_numpy(np.stack([flat_obs(row) for row in self.rows]))

    def step(self, raw):
        from scripts.g6_train import decode_action
        results = [env.step(decode_action(env, a)) for env, a in zip(self.envs, raw.cpu().numpy())]
        rows, rewards, done, self.infos = zip(*results)
        self.rows = list(rows)
        ground = [bool(info["ground_contact"]) for info in self.infos]
        return self.observe(), torch.tensor(rewards), torch.tensor(done), torch.tensor(ground)




@wp.kernel
def _link_fingers(hand: wp.array(dtype=int), heads: wp.array(dtype=int),
                  links: wp.array(dtype=int)):
    i = wp.tid()
    if hand[i] >= 0:
        links[i] = wp.atomic_exch(heads, hand[i], i)


@wp.kernel
def _opposition(thumb: wp.array(dtype=int), heads: wp.array(dtype=int),
                links: wp.array(dtype=int), normals: wp.array(dtype=wp.vec3),
                opposed: wp.array(dtype=int)):
    i = wp.tid()
    h = thumb[i]
    if h >= 0:
        j = heads[h]
        while j >= 0:
            if wp.dot(normals[i], normals[j]) < -0.5:
                wp.atomic_max(opposed, h, 1)
                break
            j = links[j]


class Batch:
    def __init__(self, count, device, seed, random_fraction=.6):
        self.device = torch.device(device)
        self.count = count
        self.sampler = load_training_sampler(seed=seed, random_fraction=random_fraction)
        wp.init()
        wp.set_device(str(device))
        if self.device.type == "cuda":
            wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream(device)))
        m = self.model = load_launch_model()
        # Warp 3.8.1 cannot combine mesh MULTICCD with the G6 rail margins.
        m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_MULTICCD
        if m.opt.cone != mujoco.mjtCone.mjCONE_ELLIPTIC or m.opt.timestep != .001:
            raise ValueError("Expected the pinned elliptic, 1 ms G6 model")
        self.wm = mw.put_model(m)
        d = self.data = mw.make_data(m, nworld=count, nconmax=128, njmax=512)
        self.ctrl = wp.to_torch(d.ctrl)
        self.pos, self.vel = wp.to_torch(d.qpos), wp.to_torch(d.qvel)
        self.sites = [m.site(n).id for n in SITE_NAMES[:4]]
        self.torso = m.body("torso_link").id
        self.world = torch.arange(count, device=device)
        self.contact = torch.arange(d.naconmax, device=device)
        self.limbs = self.tensor([SUPPORTS.index(r) if r in SUPPORTS else -1
                                  for r in (region(m, int(b)) for b in m.geom_bodyid)])
        groups = [contact_group(m.body(int(b)).name) for b in m.geom_bodyid]
        self.digits = self.tensor([FINGERS.index(g) if g in FINGERS else -1 for g in groups])
        self.rung = self.tensor([int(g.name[-2:]) if g.name.startswith("left_ladder_rung_")
                                 else 0 for g in (m.geom(i) for i in range(m.ngeom))])
        self.floor = self.tensor(m.geom_type == mujoco.mjtGeom.mjGEOM_PLANE)
        self.rung_z = self.tensor([0.] + [m.geom(f"left_ladder_rung_{i:02d}").pos[2]
                                          for i in range(1, 9)], torch.float32)
        self.static = {}
        host = mujoco.MjData(m)
        for p in self.sampler.static_poses:
            write_named_qpos(m, host, p["joint_pos"], p["root_pos"], p["root_rot"], p["qvel"])
            self.static[p["source"]] = (host.qpos.copy(), host.qvel.copy(), five_points(m, host))
        self.host = host
        self.goals = {}
        self.targets = torch.empty((count, 5, 3), device=device)
        self.weights = torch.empty((count, 5), device=device)
        self.base = torch.empty_like(self.ctrl[:, :29])
        self.age = torch.zeros(count, dtype=torch.long, device=device)
        self.deadline = torch.zeros_like(self.age)
        self.frames = torch.zeros_like(self.age)
        self.demo = torch.zeros(count, dtype=torch.bool, device=device)
        self.static_grip = torch.zeros((count, 2), device=device)
        self.static_rungs = torch.zeros((count, 4), device=device, dtype=torch.long)
        self.rungs = self.tensor(np.concatenate((self.sampler.rungs, self.sampler.reflected_schedule[3])))
        self.intent = self.tensor(np.concatenate((self.sampler.intent, self.sampler.reflected_schedule[0])), torch.float32)
        from teleopit.sim.g1_o6_support.hand_profiles import fit_hand_profiles
        profiles = fit_hand_profiles()
        self.finger_step = profiles["actuator_rate_rad_s"] * .02
        goals = []
        for mirrored, (_, modes, progress, _) in enumerate((
            (self.sampler.intent, self.sampler.modes, self.sampler.progress, self.sampler.rungs),
            self.sampler.reflected_schedule,
        )):
            sides = ("right", "left") if mirrored else ("left", "right")
            # Hold uses the previous finger control. NaN marks those channels.
            goals_for_clip = np.full((len(modes), 12), np.nan)
            for i, side in enumerate(sides):
                for mode in ("approach", "open", "close"):
                    traj = np.asarray(profiles["hands"][side][mode + "_traj"])
                    mask = modes[:, i] == mode
                    index = np.minimum(progress[mask, i], len(traj)-1)
                    goals_for_clip[mask, i*6:i*6+6] = traj[index]
            goals.append(goals_for_clip)
        self.fingers = self.tensor(np.concatenate(goals), torch.float32)
        self.reset(self.world)
        self.graph = None
        if self.device.type == "cuda":
            # Compile kernels before recording the repeated native substeps.
            mw.step(self.wm, d)
            with wp.ScopedCapture() as capture:
                self._advance()
            self.graph = capture.graph
            self.reset(self.world)

    def tensor(self, x, dtype=None):
        return torch.as_tensor(x, device=self.device, dtype=dtype)

    def reset(self, ids):
        if not len(ids):
            return
        mask = torch.zeros_like(self.demo)
        mask[ids] = True
        mw.reset_data(self.wm, self.data, wp.from_torch(mask))
        rows = []
        for _ in range(len(ids)):
            s = self.sampler.sample()
            demo = s["stream"] == "demo"
            if demo:
                q, v = s["qpos"], s["qvel"]
                offset = len(self.sampler.intent) if s["mirrored"] else 0
                frame = s["window_start"] + offset
                end = s["window_end"] + offset
                if end not in self.goals:
                    self.host.qpos[:] = s["end_qpos"]
                    mujoco.mj_fwdPosition(self.model, self.host)
                    self.goals[end] = five_points(self.model, self.host)
                target, duration = self.goals[end], end - frame
            else:
                q, v, points = self.static[s["source"]]
                target = points.copy()
                target[s["swing"]] += s["offset"]
                frame, duration = 0, 250
            rows.append((q, v, s["ctrl"], target, s["weights"], s["grip"], s["support"],
                         demo, frame, duration))
        for dest, values in zip((self.pos, self.vel, self.ctrl, self.targets, self.weights,
                                 self.static_grip, self.static_rungs, self.demo, self.frames,
                                 self.deadline), zip(*rows)):
            dest[ids] = self.tensor(np.asarray(values), dest.dtype)
        self.age[ids] = 0
        self.base[ids] = self.ctrl[ids, :29]
        mw.forward(self.wm, self.data)

    def _advance(self):
        for _ in range(20):
            mw.step(self.wm, self.data)
        mw.forward(self.wm, self.data)

    def observe(self):
        d = self.data
        sites = wp.to_torch(d.site_xpos)[:, self.sites]
        head = (wp.to_torch(d.xpos)[:, self.torso] +
                .43 * wp.to_torch(d.xmat)[:, self.torso].reshape(-1, 3, 3)[:, :, 2])
        self.points = torch.cat((sites, head[:, None]), 1)
        desired = torch.where(self.demo[:, None], self.rungs[self.frames], self.static_rungs)
        self.request = torch.where(self.demo[:, None], self.intent[self.frames], self.static_grip)
        self.grasp, loaded, self.ground = self._contacts(desired)
        return torch.cat((self.points.flatten(1), self.targets.flatten(1), self.weights,
                          self.grasp.float(), loaded.float(), self.request), 1)

    def _contacts(self, desired):
        # Elliptic contacts store the normal force in the first constraint row.
        d, c = self.data, self.data.contact
        world = wp.to_torch(c.worldid).long().clamp(0, self.count-1)
        geom = wp.to_torch(c.geom).long().clamp(0, self.model.ngeom-1)
        addr = wp.to_torch(c.efc_address)[:, 0].long()
        active = (self.contact < wp.to_torch(d.nacon)[0]) & (addr >= 0) & (addr < d.njmax)
        force = wp.to_torch(d.efc.force)[world, addr.clamp(0, d.njmax-1)]
        left = self.limbs[geom[:, 0]] >= 0
        body = torch.where(left, geom[:, 0], geom[:, 1])
        other = torch.where(left, geom[:, 1], geom[:, 0])
        limb, finger, rung = self.limbs[body], self.digits[body], self.rung[other]
        on_target = (rung > 0) & (rung == desired[world, limb.clamp_min(0)])
        hit = active & (force >= LOADED_N) & (limb >= 0) & on_target
        z = wp.to_torch(c.pos)[:, 2] - self.rung_z[rung]
        ordered = (z * torch.where(finger == 0, -1, 1)) > 0
        def reduce_hits(indices, valid, width):
            out = torch.zeros(self.count * width, device=self.device, dtype=torch.int32)
            out.scatter_add_(0, world * width + indices.clamp(0, width-1), valid.int())
            return out.reshape(self.count, width) > 0
        loaded = reduce_hits(limb, hit, 4)
        digits = reduce_hits(limb * 5 + finger, hit & ordered & (finger >= 0) & (limb < 2), 10)
        # Ignore within-hand contacts. Cross-hand contacts invalidate both grasps.
        other_limb = self.limbs[other]
        wrong = reduce_hits(limb, active & (limb >= 0) & (limb < 2)
                            & (limb != other_limb) & ~on_target, 2)
        wrong |= reduce_hits(other_limb, active & (other_limb >= 0) & (other_limb < 2)
                             & (other_limb != limb), 2)

        # Compare every loaded thumb normal with the other loaded digits of
        # that hand. The linked lists avoid a dense all-world contact matrix.
        hand = (2 * world + limb).int()
        fingers = torch.where(hit & (limb < 2) & (finger > 0), hand, -1)
        thumb = torch.where(hit & (limb < 2) & (finger == 0), hand, -1)
        normals = wp.to_torch(c.frame)[:, 0, :] * torch.where(left[:, None], -1., 1.)
        heads = torch.full((2*self.count,), -1, device=self.device, dtype=torch.int32)
        links = torch.empty_like(hand)
        opposed = torch.zeros_like(heads)
        wp.launch(_link_fingers, dim=len(hand), inputs=[
            wp.from_torch(fingers), wp.from_torch(heads), wp.from_torch(links)])
        wp.launch(_opposition, dim=len(hand), inputs=[
            wp.from_torch(thumb), wp.from_torch(heads), wp.from_torch(links),
            wp.from_torch(normals, dtype=wp.vec3), wp.from_torch(opposed)])
        grasp = digits.view(-1, 2, 5).all(2) & ~wrong & opposed.view(-1, 2).bool()
        ground = reduce_hits(limb, active & self.floor[geom].any(1), 1)[:, 0]
        return grasp, loaded, ground | (self.pos[:, 2] < .5)

    def step(self, raw):
        self.ctrl[:, :29] = self.base + .12 * raw.tanh()
        fingers = self.ctrl[:, 29:]
        goal = self.fingers[self.frames]
        change = (goal - fingers).clamp(-self.finger_step, self.finger_step)
        fingers.add_(torch.where(self.demo[:, None] & goal.isfinite(), change, 0.))
        previous, opening = self.grasp, self.request < 0
        if self.graph is None:
            self._advance()
        else:
            wp.capture_launch(self.graph)
        self.age += 1
        self.frames += self.demo.long()
        obs = self.observe()
        dist = (self.points - self.targets).norm(dim=-1).clamp_max(1.)
        reward = 1.25 - (self.weights * dist).sum(1) - (previous & ~self.grasp & ~opening).any(1).float()
        reward = reward.masked_fill(self.ground, 0.)
        done = self.ground | (self.age >= self.deadline)
        return obs, reward, done, self.ground
