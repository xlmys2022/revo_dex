"""Train or continue one SB3 PPO policy. All step counts include all workers."""
import argparse
import csv
import time
from collections import deque

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from env import ROOT, HandEnv, load_config

MODELS = ROOT / "models"
RESULTS = ROOT / "results"
CSV = RESULTS / "training.csv"
FIELDS = ("steps", "reward", "forward_cm", "fall_pct", "palm_pct", "elapsed_s")


class Progress(BaseCallback):
    def __init__(self, resume):
        super().__init__()
        self.recent = deque(maxlen=50)
        self.offset = 0
        if resume and CSV.is_file():
            with CSV.open() as f:
                for row in csv.DictReader(f):
                    self.offset = float(row["elapsed_s"])
        else:
            with CSV.open("w", newline="") as f:
                csv.writer(f).writerow(FIELDS)

    def _on_training_start(self):
        self.started = time.monotonic()
        self.last_step = self.model.num_timesteps
        print("   Steps    Reward   Forward     Fall     Palm    Elapsed", flush=True)

    def _on_step(self):
        for info in self.locals["infos"]:
            if "summary" in info:
                self.recent.append(info["summary"])
        return True

    def _on_rollout_end(self):
        if self.num_timesteps - self.last_step >= 10000:
            self.report()

    def report(self):
        if not self.recent:
            return
        self.last_step = self.num_timesteps
        rew, dx, fall, palm, steps = np.asarray(self.recent).T
        elapsed = self.offset + time.monotonic() - self.started
        row = (self.num_timesteps, rew.mean(), dx.mean() * 100, fall.mean() * 100,
               100 * palm.sum() / steps.sum(), elapsed)
        with CSV.open("a", newline="") as f:
            csv.writer(f).writerow(row)
        h, rem = divmod(int(elapsed), 3600)
        print(f"{row[0]:8d} {row[1]:9.2f} {row[2]:7.2f}cm {row[3]:7.1f}% "
              f"{row[4]:7.1f}%   {h:02}:{rem//60:02}:{rem%60:02}", flush=True)


def plot():
    from matplotlib.figure import Figure

    data = np.genfromtxt(CSV, names=True, delimiter=",", ndmin=1)
    fig = Figure(figsize=(10, 6), layout="constrained")
    titles = ("Mean episode return", "Forward displacement (cm)", "Falls (%)", "Palm contact (%)")
    for ax, key, title in zip(fig.subplots(2, 2).flat, FIELDS[1:5], titles):
        ax.plot(data["steps"] / 1000, data[key], color="#087e86", marker=".", linewidth=2)
        ax.set(title=title, xlabel="Environment steps (thousands)")
        if key.endswith("_pct"):
            ax.set_ylim(-3, 103)
            ax.set_yticks(range(0, 101, 20))
        ax.grid(alpha=0.2)
    fig.savefig(RESULTS / "training_curve.png", dpi=150)


def main():
    cfg = load_config()
    p = cfg["train"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=p["timesteps"], help="additional steps")
    parser.add_argument("--resume", action="store_true", help="continue the saved policy")
    args = parser.parse_args()
    if args.timesteps <= 0:
        parser.error("--timesteps must be positive")
    torch.set_num_threads(1)
    MODELS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    policy = MODELS / "ppo_hand.zip"
    stats = MODELS / "vecnormalize.pkl"
    vec = SubprocVecEnv([lambda: HandEnv(cfg)] * p["n_envs"], start_method="spawn")
    try:
        if args.resume:
            vec = VecNormalize.load(stats, vec)
            model = PPO.load(policy, env=vec, device="cpu")
        else:
            vec = VecNormalize(vec, norm_reward=False)
            model = PPO("MlpPolicy", vec, device="cpu", seed=p["seed"], verbose=0,
                        learning_rate=p["learning_rate"], n_steps=p["n_steps"],
                        batch_size=p["batch_size"], policy_kwargs={
                            "net_arch": [64, 64], "log_std_init": p["log_std_init"]})
        progress = Progress(args.resume)
        model.learn(total_timesteps=args.timesteps, reset_num_timesteps=not args.resume,
                    callback=progress)
        if progress.last_step != model.num_timesteps:
            progress.report()
        model.save(policy)
        vec.save(stats)
        plot()
    finally:
        vec.close()


if __name__ == "__main__":
    main()
