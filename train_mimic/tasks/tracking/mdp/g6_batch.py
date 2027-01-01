"""Physical G6 batched rollouts. One Warp world per environment."""
import mujoco
import mujoco_warp as mw
import warp as wp
import numpy as np
import torch

from teleopit.sim.g1_o6.diagnostics import region
from teleopit.sim.g1_o6_support.pose_contacts import FINGERS, LOADED_N, contact_group
from teleopit.sim.g1_o6_support.regrasp_measure import SUPPORTS
from .g6_controller import CONTROL_DT, EPISODE_SECONDS, EPISODE_STEPS, SITE_NAMES, five_points
from .g6_rewards import CONTACT_THRESHOLD, LadderRewards, TERMS, collision_slots
from .g6_sample import load_training_sampler
from ..pose_bank.g6_validate import write_named_qpos


def startup_parameters(model, seed, count):
    rng = np.random.default_rng(seed)
    collision = [i for i in range(model.ngeom) if model.geom(i).name.endswith("_collision")]
    friction = rng.uniform(.5, 1.2, count)
    com = rng.uniform(-1., 1., (count, 3)) * [.015, .015, .02]
    return collision, friction, com


class NativeBatch:
    """CPU reference rollouts share a model only during evaluation."""
    def __init__(self, count, device, seed, random_fraction=.6, episode_length_s=EPISODE_SECONDS, *, randomize=False):
        from .g6_controller import G6ClimbEnv
        self.sampler = load_training_sampler(seed=seed, random_fraction=random_fraction)
        first = G6ClimbEnv(episode_length_s=episode_length_s)
        self.envs = [first] + [G6ClimbEnv(episode_length_s=episode_length_s, template=first,
                                          independent_model=randomize)
                               for _ in range(count - 1)]
        self.model = first.model
        if randomize:
            collision, friction, com = startup_parameters(self.model, seed, count)
            for env, mu, delta in zip(self.envs, friction, com):
                env.model.geom_friction[collision, 0] = mu
                env.model.body("torso_link").ipos[:] += delta
                mujoco.mj_setConst(env.model, env.data)
        self.rows = [None] * count
        self.reset(torch.arange(count))

    def reset(self, ids):
        for i in ids.tolist():
            self.rows[i] = self.envs[i].reset(sample=self.sampler.sample())

    def observe(self):
        from scripts.g6_train import flat_obs
        return torch.from_numpy(np.stack([flat_obs(row) for row in self.rows]))

    def invalid_state(self):
        return torch.tensor([not (np.all(np.abs(e.data.qpos) < 100.)
                                  and np.all(np.abs(e.data.qvel) < 1e4)
                                  and np.all(np.abs(e.data.sensordata[:6]) < 1e4))
                             for e in self.envs])

    def step(self, raw):
        from scripts.g6_train import decode_action
        results = [env.step(decode_action(env, a), raw_action=a) for env, a in zip(self.envs, raw.cpu().numpy())]
        rows, rewards, done, self.infos = zip(*results)
        self.rows = list(rows)
        self.reward_terms = {name: torch.tensor([info["reward_terms"][name] for info in self.infos])
                             for name in TERMS}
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


@wp.kernel
def _self_contacts(nacon: wp.array(dtype=int), world: wp.array(dtype=int),
                   geom: wp.array(dtype=wp.vec2i), dim: wp.array(dtype=int),
                   address: wp.array2d(dtype=int), force: wp.array2d(dtype=float),
                   slots: wp.array(dtype=int), hits: wp.array2d(dtype=int)):
    i = wp.tid()
    if i >= nacon[0]:
        return
    a = slots[geom[i][0]]
    b = slots[geom[i][1]]
    if a < 0 or b < 0:
        return
    w = world[i]
    magnitude_sq = float(0.0)
    # In the pinned elliptic model these rows are normal and tangential forces.
    for k in range(3):
        if k < dim[i]:
            row = address[i, k]
            if row >= 0 and row < force.shape[1]:
                magnitude_sq += force[w, row] * force[w, row]
    if magnitude_sq > CONTACT_THRESHOLD * CONTACT_THRESHOLD:
        if a > 0:
            wp.atomic_max(hits, w, a, 1)
        if b > 0:
            wp.atomic_max(hits, w, b, 1)


class PhysicalSamples:
    """Shared G6 resets, hand schedule and contact measurements."""

    def init_samples(self):
        m, d = self.model, self.data
        device, count = self.device, self.count
        self.ctrl = wp.to_torch(d.ctrl)
        self.pos, self.vel = wp.to_torch(d.qpos), wp.to_torch(d.qvel)
        prefix = "robot/" if m.site(0).name.startswith("robot/") else ""
        from ..config.g6 import playback_model
        ref = playback_model() if prefix else m
        self.sites = [m.site(prefix + n).id for n in SITE_NAMES[:4]]
        self.torso = m.body(prefix + "torso_link").id
        self.world = torch.arange(count, device=device)
        self.contact = torch.arange(d.naconmax, device=device)
        names = [m.body(int(b)).name.removeprefix(prefix) for b in m.geom_bodyid]
        regions = {ref.body(i).name: region(ref, i) for i in range(ref.nbody)}
        labels = [regions.get(name, "") for name in names]
        self.limbs = self.tensor([SUPPORTS.index(r) if r in SUPPORTS else -1 for r in labels])
        groups = [contact_group(name) for name in names]
        self.digits = self.tensor([FINGERS.index(g) if g in FINGERS else -1 for g in groups])
        self.rung = self.tensor([int(g.name[-2:]) if g.name.startswith(prefix + "left_ladder_rung_")
                                 else 0 for g in (m.geom(i) for i in range(m.ngeom))])
        self.floor = self.tensor(m.geom_type == mujoco.mjtGeom.mjGEOM_PLANE)
        m = self.reference = ref
        self.rung_z = self.tensor([0.] + [m.geom(f"left_ladder_rung_{i:02d}").pos[2]
                                          for i in range(1, 9)], torch.float32)
        self.static = {}
        host = mujoco.MjData(m)
        for mirrored, poses in enumerate((self.sampler.static_poses, self.sampler.reflected_poses)):
            for p in poses:
                write_named_qpos(m, host, p["joint_pos"], p["root_pos"], p["root_rot"], p["qvel"])
                self.static[p["source"], bool(mirrored)] = (
                    host.qpos.copy(), host.qvel.copy(), five_points(m, host))
        self.host = host
        self.reset_sources = {p["source"]: i for i, p in enumerate(self.sampler.static_poses)}
        self.reset_families = {}
        self.bank_ids = torch.full((count,), -1, dtype=torch.long, device=device)
        self.reset_info = torch.zeros((count, 6), device=device)
        self.fault_seen = torch.zeros(count, dtype=torch.bool, device=device)
        self.fault_data = {}
        self.goals = {}
        self.targets = torch.zeros((count, 5, 3), device=device)
        self.weights = torch.zeros((count, 5), device=device)
        self.base = torch.empty_like(self.ctrl[:, :29])
        self.age = torch.zeros(count, dtype=torch.long, device=device)
        self.end_frames = torch.zeros_like(self.age)
        self.frames = torch.zeros_like(self.age)
        self.demo = torch.zeros(count, dtype=torch.bool, device=device)
        self.moving = torch.zeros((count, 4), device=device, dtype=torch.bool)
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
        self.demo_support = self.tensor(np.concatenate([
            w["support"][:, :2] > 0 for w in (self.sampler.windows, self.sampler.reflected)
        ]))

    def tensor(self, x, dtype=None):
        return torch.as_tensor(x, device=self.device, dtype=dtype)

    def draw(self, ids):
        if not len(ids):
            return
        rows = []
        for _ in range(len(ids)):
            s = self.sampler.sample()
            if self.count == 1:
                self.first_sample = s
            support = s["support"]
            demo = s["stream"] == "demo"
            if demo:
                q, v = s["qpos"], s["qvel"]
                offset = len(self.sampler.intent) if s["mirrored"] else 0
                frame = s["window_start"] + offset
                end = s["window_end"] + offset
                if end not in self.goals:
                    self.host.qpos[:] = s["end_qpos"]
                    mujoco.mj_fwdPosition(self.reference, self.host)
                    self.goals[end] = five_points(self.reference, self.host)
                target = self.goals[end] + s["target_noise"]
                moving = np.any(s["support_sequence"] <= 0, axis=0)
            else:
                q, v, points = self.static[s["source"], s["mirrored"]]
                if "targets" in s:
                    target = s["targets"]
                    support = tuple(max(a, b) for a, b in zip(support, s["goal_support"]))
                else:
                    target = points.copy()
                    target[s["swing"]] += s["offset"]
                frame = end = 0
                moving = s["moving"] if "moving" in s else np.arange(4) == s["swing"]
            family = s.get("family", s["stream"])
            code = self.reset_families.setdefault(family, len(self.reset_families))
            info = (code, self.reset_sources.get(s["source"], -1), s["mirrored"],
                    s.get("window_start", -1), s.get("window_end", -1),
                    -1 if s["swing"] is None else s["swing"])
            rows.append((q, v, s["ctrl"], target, s["weights"], s["grip"], support,
                         demo, frame, end, moving, info, s.get("bank_id", -1)))
        # One host transfer per reset batch. All discrete fields are small
        # integers (rungs and frame indices) exactly representable in float32.
        destinations = (self.pos, self.vel, self.ctrl, self.targets, self.weights,
                        self.static_grip, self.static_rungs, self.demo, self.frames,
                        self.end_frames, self.moving, self.reset_info, self.bank_ids)
        columns = [np.asarray(values, dtype=np.float32).reshape(len(ids), -1)
                   for values in zip(*rows)]
        packed = self.tensor(np.concatenate(columns, axis=1))
        for dest, values in zip(destinations, packed.split([a.shape[1] for a in columns], dim=1)):
            dest[ids] = values.reshape(len(ids), *dest.shape[1:]).to(dest.dtype)
        self.age[ids] = 0
        self.base[ids] = self.ctrl[ids, :29]

    def apply_fingers(self):
        fingers = self.ctrl[:, 29:]
        goal = self.fingers[self.frames]
        change = (goal - fingers).clamp(-self.finger_step, self.finger_step)
        fingers.add_(torch.where(self.demo[:, None] & goal.isfinite(), change, 0.))

    def observe(self):
        d = self.data
        sites = wp.to_torch(d.site_xpos)[:, self.sites]
        head = (wp.to_torch(d.xpos)[:, self.torso] +
                .43 * wp.to_torch(d.xmat)[:, self.torso].reshape(-1, 3, 3)[:, :, 2])
        self.points = torch.cat((sites, head[:, None]), 1)
        hands = self.measure_hands()
        return torch.cat((self.points.flatten(1), self.targets.flatten(1), self.weights, hands), 1)

    def measure_hands(self):
        desired = torch.where(self.demo[:, None], self.rungs[self.frames], self.static_rungs)
        self.request = torch.where(self.demo[:, None], self.intent[self.frames], self.static_grip)
        self.grasp, loaded, self.ground = self._contacts(desired)
        return torch.cat((self.grasp.float(), loaded.float(), self.request), 1)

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
        return grasp, loaded, ground


class Batch(PhysicalSamples):
    def __init__(self, count, device, seed, random_fraction=.6, *, randomize=False):
        self.device = torch.device(device)
        self.count = count
        self.sampler = load_training_sampler(seed=seed, random_fraction=random_fraction)
        wp.init()
        wp.set_device(str(device))
        if self.device.type == "cuda":
            wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream(device)))
        from ..config.g6 import make_g6_env_cfg, playback_model
        cfg = make_g6_env_cfg()
        self.substeps = cfg.decimation
        m = self.model = playback_model()
        self.wm = mw.put_model(m)
        d = self.data = mw.make_data(m, nworld=count, nconmax=cfg.sim.nconmax, njmax=cfg.sim.njmax)
        from .g6_policy import body_mapping
        self.offset, self.scale = (self.tensor(x, torch.float32) for x in body_mapping(m))
        self.legacy_actions = False
        if randomize:
            from mjlab.envs.mdp.dr import body_com_offset
            from mjlab.sim.randomization import expand_model_fields
            collision, friction, com = startup_parameters(m, seed, count)
            expand_model_fields(self.wm, count, ["geom_friction", *body_com_offset.model_fields])
            wp.to_torch(self.wm.geom_friction)[:, collision, 0] = self.tensor(friction[:, None], torch.float32)
            wp.to_torch(self.wm.body_ipos)[:, m.body("torso_link").id] += self.tensor(com, torch.float32)
            mw.set_const(self.wm, d)
        self.rewards = LadderRewards(m, count, device, CONTROL_DT)
        self.collision_slots = wp.array(collision_slots(m), dtype=wp.int32, device=str(device))
        self.collision_hits = wp.zeros((count, m.nbody), dtype=wp.int32, device=str(device))
        self.last_qacc = wp.empty_like(d.qacc)
        self.init_samples()
        self.reset_graph = None
        self.reset(self.world)
        self.graph = None
        if self.device.type == "cuda":
            # Compile kernels before recording the repeated native substeps.
            mw.step(self.wm, d)
            with wp.ScopedCapture() as capture:
                self._advance()
            self.graph = capture.graph
            # Outside a graph Warp reads the solver loop condition back to
            # the CPU each iteration. Partial resets also need a forward solve.
            with wp.ScopedCapture() as forward_capture:
                mw.forward(self.wm, self.data)
            self.reset_graph = forward_capture.graph
            self.reset(self.world)

    def reset(self, ids):
        if not len(ids):
            return
        mask = torch.zeros_like(self.demo)
        mask[ids] = True
        mw.reset_data(self.wm, self.data, wp.from_torch(mask))
        self.draw(ids)
        self.rewards.reset(ids)
        if self.reset_graph is None:
            mw.forward(self.wm, self.data)
        else:
            wp.capture_launch(self.reset_graph)

    def _advance(self):
        d = self.data
        c = d.contact
        self.collision_hits.zero_()
        for i in range(self.substeps):
            mw.step(self.wm, self.data)
            wp.launch(_self_contacts, dim=d.naconmax, inputs=[
                d.nacon, c.worldid, c.geom, c.dim, c.efc_address, d.efc.force,
                self.collision_slots, self.collision_hits])
            self._record_substep(i)
        wp.copy(self.last_qacc, d.qacc)
        mw.forward(self.wm, self.data)

    def _record_substep(self, index):
        """Optional profiler hook, inactive in training."""

    def _simulate(self):
        if self.graph is None:
            self._advance()
        else:
            wp.capture_launch(self.graph)

    def invalid_state(self):
        # Catch diverging velocities before the next command.
        return ~((self.pos.abs() < 100.).all(1) & (self.vel.abs() < 1e4).all(1)
                 & (wp.to_torch(self.data.sensordata)[:, :6].abs() < 1e4).all(1))

    def step(self, raw):
        self.ctrl[:, :29] = (self.base + .12 * raw.tanh() if self.legacy_actions
                             else self.offset + self.scale * raw)
        self.apply_fingers()
        self._simulate()
        self.age += 1
        # Stop at the sampled endpoint, including at the mirrored clip boundary.
        self.frames.add_(1).clamp_max_(self.end_frames)
        obs = self.observe()
        support = torch.where(self.demo[:, None], self.demo_support[self.frames],
                              self.static_rungs[:, :2] > 0)
        self.reward_terms = self.rewards.compute(
            self.points, self.targets, self.weights, support & (self.request > 0),
            self.grasp, self.ground, raw[:, :29], self.pos, wp.to_torch(self.last_qacc),
            wp.to_torch(self.collision_hits).sum(1))
        reward = sum(self.reward_terms.values())
        done = self.ground | (self.age >= EPISODE_STEPS)
        return obs, reward, done, self.ground
