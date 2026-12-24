"""Evaluate free locomotion on slightly perturbed starts, with optional playback or recording."""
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

from env import ROOT, HandEnv, load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seconds", type=int, help="duration of each evaluation episode")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--render", action="store_true", help="real-time MuJoCo viewer")
    mode.add_argument("--record", action="store_true", help="record the first full episode")
    args = parser.parse_args()
    if args.episodes < 1 or (args.seconds is not None and args.seconds < 1):
        parser.error("--episodes and --seconds must be positive")
    torch.set_num_threads(1)
    cfg = load_config()
    if args.seconds is not None:
        cfg["episode_seconds"] = args.seconds
    env = HandEnv(cfg)
    policy = PPO.load(ROOT / "models/ppo_hand.zip", device="cpu")
    norm = VecNormalize.load(ROOT / "models/vecnormalize.pkl", DummyVecEnv([lambda: env]))
    norm.training = norm.norm_reward = False
    m, d = env.model, env.data
    cam = mj.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 0.30, 105, -38
    with ExitStack() as stack:
        stack.callback(norm.close)
        if args.render:
            import glfw

            # Draw on the main thread and free the GL context before destroying the window.
            if not glfw.init():
                parser.error("No display available. Use --record for offscreen video.")
            stack.callback(glfw.terminate)
            window = glfw.create_window(960, 540, "Revo 2 | Free locomotion", None, None)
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

        print("   Steps     Forward     Late-DX    Elapsed", flush=True)
        for trial in range(args.episodes):
            obs, _ = env.reset(seed=1000 + trial, options={"perturb": True})
            cam.lookat[:] = d.subtree_com[env.palm]
            start = time.monotonic()
            for step in range(1, env.horizon + 1):
                action, _ = policy.predict(norm.normalize_obs(obs), deterministic=True)
                obs, _, _, _, info = env.step(action)
                if args.render or (args.record and trial == 0):
                    # Keep the floor fixed for short moves, then follow longer travel.
                    center = d.subtree_com[env.palm]
                    cam.lookat[:] = np.clip(cam.lookat, center - 0.05, center + 0.05)
                if args.record and trial == 0:
                    renderer.update_scene(d, camera=cam)
                    video.append_data(renderer.render())
                if args.render:
                    glfw.poll_events()
                    if glfw.window_should_close(window) or glfw.get_key(window, glfw.KEY_ESCAPE):
                        return
                    mj.mjv_updateScene(m, d, options, None, cam, mj.mjtCatBit.mjCAT_ALL, scene)
                    viewport = mj.MjrRect(0, 0, *glfw.get_framebuffer_size(window))
                    mj.mjr_render(viewport, scene, context)
                    glfw.swap_buffers(window)
                    time.sleep(max(0, start + step * env.dt - time.monotonic()))
            forward, late = info["summary"]
            elapsed = time.monotonic() - start
            print(f"{env.horizon:8d} {forward:9.2f}cm {late:9.2f}cm {elapsed:9.2f}s", flush=True)


if __name__ == "__main__":
    main()
