"""Free-base Revo 2 walking on a level floor. World +X is forward."""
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
        self.cfg = cfg = config if config is not None else load_config()
        self.model = m = mj.MjModel.from_xml_path(str(ROOT / "assets/scene.xml"))
        self.data = d = mj.MjData(m)
        self.skip = cfg["frame_skip"]
        self.dt = m.opt.timestep * self.skip
        self.horizon = round(cfg["episode_seconds"] / self.dt)
        self.min_up = np.cos(np.deg2rad(cfg["tilt_limit_deg"]))
        self.tilt_scale = 1 - np.cos(np.deg2rad(cfg["reward"]["tilt_scale_deg"]))
        self.action_space = gym.spaces.Box(-1, 1, (6,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (40,), dtype=np.float32)

        # Use the actuator order, which differs from the order of the thumb joints.
        active = m.actuator_trnid[:, 0]
        self.q = m.jnt_qposadr[active]
        self.v = m.jnt_dofadr[active]
        speed = m.jnt_user[:, 0].copy()  # URDF velocity limits
        passive, driver = m.eq_obj1id, m.eq_obj2id
        ratios = m.eq_data[:, 1]
        speed[driver] = np.minimum(speed[driver], speed[passive] / abs(ratios))
        self.max_step = speed[active] * self.dt
        self.fractions = np.arange(1, self.skip + 1)[:, None] / self.skip
        self.palm = m.body("right_hand_base_link").id
        self.floor = m.geom("floor").id
        self.tips = [m.body(f"right_{f}_tip_link").id for f in FINGERS]
        self.pad = np.full(m.ngeom, -1, dtype=int)
        for i, finger in enumerate(FINGERS):
            for segment in ("touch", "distal"):
                body = m.body(f"right_{finger}_{segment}_link").id
                self.pad[m.geom_bodyid == body] = i
        self.pad[m.geom_bodyid == self.palm] = 5

        # Settle once in gravity. Only reset restores a pose, never a policy step.
        d.ctrl[:] = cfg["stance"]
        d.qpos[self.q] = d.ctrl
        d.qpos[m.jnt_qposadr[passive]] = ratios * d.qpos[m.jnt_qposadr[driver]]
        mj.mj_step(m, d, nstep=round(2.0 / m.opt.timestep))
        mj.mj_forward(m, d)
        self.start = d.qpos.copy()
        self.reference = d.xmat[self.palm].reshape(3, 3).copy()
        self.footprint = d.xpos[self.tips] - d.xpos[self.palm]
        loads = self._loads()
        if loads[5] > 0.05 or np.count_nonzero(loads[:5] > 0.05) < 3:
            raise RuntimeError("Initial stance lacks fingertip support")

    def _loads(self):
        """Floor-normal force on each fingertip assembly and palm, in newtons."""
        d = self.data
        loads = np.zeros(6)
        force = np.empty(6)
        for i, (a, b) in enumerate(d.contact.geom):
            if a != self.floor and b != self.floor:
                continue
            slot = self.pad[b if a == self.floor else a]
            if slot >= 0:
                mj.mj_contactForce(self.model, d, i, force)
                loads[slot] += force[0]
        return loads

    def _obs(self, rotation, loads):
        d = self.data
        angles = d.qpos[self.q]
        return np.concatenate((
            angles - self.start[self.q], d.qvel[self.v], d.ctrl - angles, self.last_action,
            rotation.T @ d.qvel[:3], self.reference @ d.qvel[3:6], -rotation[2],
            rotation[0, :2], loads[:5],
        )).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        m, d = self.model, self.data
        mj.mj_resetData(m, d)
        d.qpos[:] = self.start
        d.ctrl[:] = self.cfg["stance"]
        if options and options.get("perturb"):
            # Small test-only perturbation of motor setpoints, then re-settle.
            d.ctrl[:] += self.np_random.uniform(-0.005, 0.005, m.nu)
            mj.mj_step(m, d, nstep=round(0.2 / m.opt.timestep))
        mj.mj_forward(m, d)
        self.last_action = np.zeros(m.nu)
        self.x0 = self.x = d.subtree_com[self.palm, 0]
        self.steps = self.palm_steps = self.palm_streak = 0
        self.total = 0.0
        rot = d.xmat[self.palm].reshape(3, 3) @ self.reference.T
        return self._obs(rot, self._loads()), {}

    def step(self, action):
        m, d = self.model, self.data
        self.last_action = np.clip(action, -1, 1)
        target = np.clip(d.ctrl + self.last_action * self.max_step, *m.actuator_ctrlrange.T)
        # Interpolate the setpoint at 500 Hz, avoiding 50 Hz position jumps.
        t0 = d.time
        for command in d.ctrl + self.fractions * (target - d.ctrl):
            d.ctrl[:] = command
            mj.mj_step(m, d)
        mj.mj_forward(m, d)
        if d.time < t0 + self.dt / 2 or not np.isfinite(d.qacc).all():
            raise FloatingPointError("MuJoCo diverged or reset unexpectedly")

        self.steps += 1
        loads = self._loads()
        palm = bool(loads[5] > 0.05)
        self.palm_steps += int(palm)
        self.palm_streak = self.palm_streak + 1 if palm else 0
        rot = d.xmat[self.palm].reshape(3, 3) @ self.reference.T
        fall = bool(rot[2, 2] < self.min_up)
        terminated = fall or self.palm_streak * self.dt >= self.cfg["palm_timeout"]
        timeout = self.steps >= self.horizon

        # The stance frame moves with the hand. No target is attached to the floor.
        err = (d.xpos[self.tips] - d.xpos[self.palm]) @ rot - self.footprint
        weights = self.cfg["reward"]
        fp = weights["footprint"] * np.sum(err**2 @ [0.25, 1.0, 1.0])
        x = d.subtree_com[self.palm, 0]
        progress = (x - self.x) / (self.dt * weights["speed_scale"])
        self.x = x
        # A slow fall also advances the CoM. Discount positive progress as tilt grows.
        forward = np.clip(progress, -1.0, 1.0)
        if forward > 0:
            forward *= 0.0 if palm else np.exp((rot[2, 2] - 1) / self.tilt_scale)
        reward = float(forward - fp - weights["palm"] * palm)
        self.total += reward
        info = dict(dx=float(x - self.x0), palm=palm, fall=fall,
                    forward=float(forward), footprint=float(fp))
        if terminated or timeout:
            info["summary"] = (self.total, info["dx"], fall, self.palm_steps, self.steps)
        return self._obs(rot, loads), reward, terminated, timeout, info
