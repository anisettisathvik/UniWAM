"""Evaluate predictive-selection settings on validation seeds (900000+); appends to
results/cpu/tuning/selection_validation.csv.

    python scripts/tune_selection.py --round round1 --episodes 16 --seed0 900000
    python scripts/tune_selection.py --round round2 --episodes 24 --seed0 900100
    python scripts/tune_selection.py --round round3 --episodes 16 --seed0 900000
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from robobench.eval.harness import evaluate  # noqa: E402
from robobench.sim.env import EnvConfig, TabletopEnv  # noqa: E402

from uniwam.data.features import PCA, FrozenEncoder  # noqa: E402
from uniwam.policy import UniWAMPolicy  # noqa: E402

SETTINGS = {  # name: (mode, cand_std, margin, random_select)
    "round1": [("direct", 0.0, 0.0, False), ("select", 0.6, 0.0, False), ("select", 0.2, 0.0, False),
               ("select", 0.2, 0.05, False), ("select", 0.1, 0.0, False)],
    "round2": [("direct", 0.0, 0.0, False), ("select", 0.1, 0.0, False), ("select", 0.1, 0.0, True),
               ("select", 0.05, 0.0, False)],
    "round3": [("select", 0.6, 0.0, True)],
}


class Counting(UniWAMPolicy):
    """Counts how often selection replaces the policy's own chunk."""

    def act(self, obs):
        out = super().act(obs)
        if self.mode == "select":
            self.n_q = getattr(self, "n_q", 0) + 1
            self.n_switch = getattr(self, "n_switch", 0) + int(self.last_info["chosen"] != 0)
        return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/shared_sep_s0")
    ap.add_argument("--embodiment", default="franka_panda")
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--round", default="round1", choices=list(SETTINGS))
    ap.add_argument("--seed0", type=int, default=900_000)
    ap.add_argument("--out", default="results/cpu/tuning/selection_validation.csv")
    args = ap.parse_args()
    torch.set_num_threads(1)
    enc = FrozenEncoder("weights/resnet18_a1_0-d63eafa0.pth")
    pca = PCA.load("data/features_v1/pca.npz")
    env = TabletopEnv(EnvConfig(embodiment=args.embodiment))
    seeds = [args.seed0 + i for i in range(args.episodes)]
    rows = []
    for mode, std, margin, rnd in SETTINGS[args.round]:
        pol = Counting(Path(args.run), enc, pca, mode=mode, cand_std=std, margin=margin, random_select=rnd,
                       map_pca="data/features_v1/pca_l3.npz", name=f"{mode}_std{std:g}_m{margin:g}" + ("_random" * rnd))
        t0 = time.time()
        df = evaluate(pol, args.embodiment, "nominal", n_episodes=len(seeds), env=env, seeds=seeds)
        rows.append({"round": args.round, "run": Path(args.run).name, "embodiment": args.embodiment, "mode": mode,
                     "cand_std": std, "margin": margin, "random_select": rnd, "seeds": f"{seeds[0]}-{seeds[-1]}",
                     "n": len(df), "success": df.success.mean(),
                     "switch_rate": getattr(pol, "n_switch", 0) / max(getattr(pol, "n_q", 0), 1),
                     "seconds": round(time.time() - t0)})
        print(rows[-1], flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, mode="a", header=not out.exists(), index=False)
    env.close()


if __name__ == "__main__":
    main()
