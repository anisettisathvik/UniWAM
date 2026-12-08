"""Closed-loop evaluation of a fine-tuned LeRobot policy (SmolVLA variants) in the RoboBench simulator.

    MUJOCO_GL=egl python scripts/gpu/eval_vla.py --checkpoint outputs/train/expert_ft/checkpoints/last/pretrained_model \
        --dataset-root data/lerobot_tabletop --out results/gpu/eval_expert_ft.csv --episodes 50
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
MAX_JOINTS = 7


class LeRobotVLAPolicy:
    """Wraps a LeRobot checkpoint as a RoboBench policy (receding horizon: first n_exec actions)."""

    requires_images = True

    def __init__(self, checkpoint: str, dataset_root: str, repo_id: str, device: str = "cuda", n_exec: int = 10,
                 name: str = "vla"):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
        from lerobot.policies import make_policy, make_pre_post_processors

        self.torch = torch
        cfg = PreTrainedConfig.from_pretrained(checkpoint)
        cfg.pretrained_path = checkpoint
        cfg.device = device
        meta = LeRobotDatasetMetadata(repo_id, root=dataset_root)
        self.policy = make_policy(cfg=cfg, ds_meta=meta).eval()
        self.pre, self.post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=checkpoint,
                                                       preprocessor_overrides={"device_processor": {"device": device}})
        self.device, self.n_exec, self.name = device, n_exec, name

    def reset(self, embodiment: str, instruction: str) -> None:
        from robobench.registry import get_embodiment

        self.dof = get_embodiment(embodiment).arm_dof
        self.task = f"{embodiment}: {instruction}"
        self.policy.reset()
        self.pre.reset()
        self.post.reset()

    def act(self, obs: dict) -> np.ndarray:
        torch = self.torch
        state = np.zeros(MAX_JOINTS + 1, np.float32)
        state[: self.dof] = obs["q"]
        state[-1] = obs["gripper_opening"]

        def img(x):
            return torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1).float()[None] / 255.0

        batch = {"observation.state": torch.from_numpy(state)[None],
                 "observation.images.agentview": img(obs["images"]["agentview"]),
                 "observation.images.wrist": img(obs["images"]["wrist"]), "task": [self.task]}
        with torch.inference_mode():
            b = self.pre(batch)
            chunk = self.policy.predict_action_chunk(b)  # (1, H, A) normalised
            H, A = chunk.shape[1:]
            act = self.post(chunk.reshape(H, A))
            act = (act["action"] if isinstance(act, dict) else act).float().cpu().numpy().reshape(H, -1)
        out = np.concatenate([act[:, : self.dof], (act[:, MAX_JOINTS : MAX_JOINTS + 1] > 0.5).astype(float)], 1)
        return out[: self.n_exec]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--repo-id", default="local/robobench_tabletop")
    ap.add_argument("--out", required=True)
    ap.add_argument("--embodiments", default="franka_panda,ur5e")
    ap.add_argument("--suites", default="nominal,ood_positions")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--n-exec", type=int, default=10)
    ap.add_argument("--name", default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    import pandas as pd
    from robobench.eval.harness import evaluate
    from robobench.sim.env import EnvConfig, TabletopEnv

    parts = Path(args.checkpoint).parts
    name = args.name or (parts[-4] if len(parts) >= 4 else "vla")
    pol = LeRobotVLAPolicy(args.checkpoint, args.dataset_root, args.repo_id, args.device, args.n_exec, name)
    dfs = []
    for emb in args.embodiments.split(","):
        env = TabletopEnv(EnvConfig(embodiment=emb))
        for suite in args.suites.split(","):
            t0 = time.time()
            n = args.episodes if suite == "nominal" else max(10, args.episodes * 3 // 5)
            df = evaluate(pol, emb, suite, n_episodes=n, env=env)
            df["run"], df["mode"] = name, "direct"
            dfs.append(df)
            print(f"{name} {emb} {suite}: success {df.success.mean():.2f} ({time.time() - t0:.0f}s)", flush=True)
        env.close()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pd.concat(dfs).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
