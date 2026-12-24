"""Revo 2 free locomotion. The only reward is signed whole-hand travel along world +X."""
from pathlib import Path

import gymnasium as gym
import mujoco as mj
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def load_config():
    return yaml.safe_load((ROOT / "config.yaml").read_text())


class HandEnv(gym.Env):
    def __init__(self, config=None):
        cfg = config if config is not None else load_config()
        self.model = m = mj.MjModel.from_xml_path(str(ROOT / "assets/scene.xml"))
        self.data = mj.MjData(m)
        self.dt = m.opt.timestep * cfg["frame_skip"]
        self.horizon = round(cfg["episode_seconds"] / self.dt)
        self.initial_angles = np.deg2rad(cfg["initial_angles_deg"])
        self.action_space = gym.spaces.Box(-1, 1, (m.nu,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (42,), dtype=np.float32)

        # Use actuator order, which differs from the order of the thumb joints.
        active = m.actuator_trnid[:, 0]
        self.q = m.jnt_qposadr[active]
        self.v = m.jnt_dofadr[active]
        lower, upper = m.jnt_range[active].T
        self.center = (lower + upper) / 2
        self.radius = (upper - lower) / 2

        # A coupled pair must respect both URDF target speed limits.
        speed = m.jnt_user[:, 0].copy()
        passive, driver = m.eq_obj1id, m.eq_obj2id
        speed[driver] = np.minimum(speed[driver], speed[passive] / abs(m.eq_data[:, 1]))
        self.max_step = speed[active] * self.dt
        self.fractions = np.linspace(0, 1, cfg["frame_skip"] + 1)[1:, None]

        self.palm = m.body("right_hand_base_link").id
        self.floor = m.geom("floor").id
        self.pad = np.full(m.ngeom, -1, dtype=int)
        for i, finger in enumerate(FINGERS):
            for segment in ("touch", "distal"):
                body = m.body(f"right_{finger}_{segment}_link").id
                self.pad[m.geom_bodyid == body] = i
        self.pad[m.geom_bodyid == self.palm] = 5

    def _loads(self):
        """Floor-normal force on each fingertip assembly and palm, in newtons."""
        loads = np.zeros(6)
        force = np.empty(6)
        for i, (a, b) in enumerate(self.data.contact.geom):
            if a != self.floor and b != self.floor:
                continue
            slot = self.pad[b if a == self.floor else a]
            if slot >= 0:
                mj.mj_contactForce(self.model, self.data, i, force)
                loads[slot] += force[0]
        return loads

    def _obs(self):
        d = self.data
        angles = d.qpos[self.q]
        rot = d.xmat[self.palm].reshape(3, 3)
        # Free-joint linear velocity is in world coordinates, angular velocity is local.
        # Rows of rot give the world axes in the palm frame, even when inverted.
        return np.concatenate((
            (angles - self.center) / self.radius, d.qvel[self.v],
            d.ctrl - angles, self.last_action,
            rot.T @ d.qvel[:3], d.qvel[3:6], -rot[2], rot[0], self._loads(),
        )).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        m, d = self.model, self.data
        mj.mj_resetData(m, d)
        d.ctrl[:] = self.initial_angles
        if options and options.get("perturb"):
            d.ctrl[:] += self.np_random.uniform(-0.005, 0.005, m.nu)
        d.ctrl[:] = np.clip(d.ctrl, *m.actuator_ctrlrange.T)
        d.qpos[self.q] = d.ctrl
        d.qpos[m.jnt_qposadr[m.eq_obj1id]] = m.eq_data[:, 1] * d.qpos[m.jnt_qposadr[m.eq_obj2id]]

        # Let gravity settle the hand before measuring any displacement.
        mj.mj_step(m, d, nstep=round(2.0 / m.opt.timestep))
        mj.mj_forward(m, d)
        self.steps = 0
        self.last_action = np.zeros(m.nu)
        self.x0 = self.x_mid = self.x = d.subtree_com[self.palm, 0]
        return self._obs(), {}

    def step(self, action):
        m, d = self.model, self.data
        self.last_action = np.clip(action, -1, 1)
        target = np.clip(d.ctrl + self.last_action * self.max_step, *m.actuator_ctrlrange.T)
        t0 = d.time
        for command in d.ctrl + self.fractions * (target - d.ctrl):
            d.ctrl[:] = command
            mj.mj_step(m, d)
        mj.mj_forward(m, d)
        if d.time < t0 + self.dt / 2 or not np.isfinite(d.qacc).all():
            raise FloatingPointError("MuJoCo diverged or reset unexpectedly")

        self.steps += 1
        x = d.subtree_com[self.palm, 0]
        reward = 1000.0 * (x - self.x)  # millimetres, signed and unclipped
        self.x = x
        if self.steps == self.horizon // 2:
            self.x_mid = x
        timeout = self.steps >= self.horizon
        info = {}
        if timeout:
            info["summary"] = (100 * (x - self.x0), 100 * (x - self.x_mid))  # cm
        return self._obs(), float(reward), False, timeout, info
