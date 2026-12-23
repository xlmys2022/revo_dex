"""Evaluate the saved policy on held-out starts, with optional playback or recording."""
import argparse
import os
import sys
import time
from contextlib import ExitStack

if __name__ == "__main__" and "--record" in sys.argv and "--render" not in sys.argv:
    os.environ.setdefault("MUJOCO_GL", "egl")
if "--render" in sys.argv and os.environ.get("DISPLAY"):
    # Prefer X11/XWayland where the native Wayland viewer can hang on exit.
    os.environ.setdefault("PYGLFW_LIBRARY_VARIANT", "x11")

import mujoco as mj
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from env import ROOT, HandEnv


def camera(cam, env):
    cam.lookat[:] = env.data.subtree_com[env.palm]
    cam.distance = 0.33
    cam.azimuth = 116
    cam.elevation = -19


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=5)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--render", action="store_true", help="real-time MuJoCo viewer")
    mode.add_argument("--record", action="store_true", help="record the first trial, including any fall")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    torch.set_num_threads(1)
    env = HandEnv()
    policy = PPO.load(ROOT / "models/ppo_hand.zip", device="cpu")
    norm = VecNormalize.load(ROOT / "models/vecnormalize.pkl", DummyVecEnv([lambda: env]))
    norm.training = norm.norm_reward = False
    m, d = env.model, env.data
    cam = mj.MjvCamera()
    with ExitStack() as stack:
        stack.callback(norm.close)
        if args.render:
            import glfw

            # Draw on the main thread and free the GL context before destroying the window.
            if not glfw.init():
                parser.error("No display available. Use --record for offscreen video.")
            stack.callback(glfw.terminate)
            window = glfw.create_window(960, 540, "Revo 2 | Hand locomotion", None, None)
            if not window:
                parser.error("Cannot create OpenGL window.")
            stack.callback(glfw.destroy_window, window)
            glfw.make_context_current(window)
            context = mj.MjrContext(m, mj.mjtFontScale.mjFONTSCALE_100)
            stack.callback(context.free)
            scene, options = mj.MjvScene(m, maxgeom=200), mj.MjvOption()
        if args.record:
            import imageio.v2 as imageio

            (ROOT / "results").mkdir(exist_ok=True)
            renderer = stack.enter_context(mj.Renderer(m, height=540, width=960))
            video = stack.enter_context(imageio.get_writer(
                ROOT / "results/locomotion.mp4", fps=1/env.dt, macro_block_size=2,
                codec="libx264", quality=8))

        passed = 0
        for trial in range(args.episodes):
            obs, _ = env.reset(seed=1000 + trial, options={"perturb": True})
            middle = 0.0
            start = time.monotonic()
            for step in range(1, env.horizon + 1):
                action, _ = policy.predict(norm.normalize_obs(obs), deterministic=True)
                obs, _, terminated, timeout, info = env.step(action)
                if step == env.horizon // 2:
                    middle = info["dx"]
                if args.record and trial == 0:
                    camera(cam, env)
                    renderer.update_scene(d, camera=cam)
                    video.append_data(renderer.render())
                if args.render:
                    glfw.poll_events()
                    if glfw.window_should_close(window) or glfw.get_key(window, glfw.KEY_ESCAPE):
                        return
                    camera(cam, env)
                    mj.mjv_updateScene(m, d, options, None, cam, mj.mjtCatBit.mjCAT_ALL, scene)
                    viewport = mj.MjrRect(0, 0, *glfw.get_framebuffer_size(window))
                    mj.mjr_render(viewport, scene, context)
                    glfw.swap_buffers(window)
                    time.sleep(max(0, start + step * env.dt - time.monotonic()))
                if terminated or timeout:
                    break
            _, dx, fall, palm, length = info["summary"]
            late = dx - middle
            ok = not terminated and dx >= 0.05 and palm/length <= 0.10 and late > 0.005
            passed += int(ok)
            status = "fall" if fall else "palm" if terminated else "pass" if ok else "short"
            last = f"{100*late:6.2f}cm" if timeout else "     n/a"
            print(f"seed={1000+trial}  duration={length*env.dt:5.2f}s  forward={dx*100:6.2f}cm  "
                  f"2nd half={last}  palm={palm/length:5.1%}  {status}")
        print(f"Passed {passed}/{args.episodes}")


if __name__ == "__main__":
    main()
