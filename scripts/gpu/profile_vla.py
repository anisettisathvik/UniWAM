"""Parameter counts, inference latency and memory of trained LeRobot checkpoints.

    python scripts/gpu/profile_vla.py --checkpoints outputs/train/*/checkpoints/last/pretrained_model \
        --dataset-root data/lerobot_tabletop --out results/gpu/profile.csv
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--repo-id", default="local/robobench_tabletop")
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeats", type=int, default=30)
    args = ap.parse_args()
    import pandas as pd
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from lerobot.policies import make_policy, make_pre_post_processors

    meta = LeRobotDatasetMetadata(args.repo_id, root=args.dataset_root)
    rows = []
    for ck in args.checkpoints:
        name = Path(ck).parts[-4] if len(Path(ck).parts) >= 4 else ck
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        cfg = PreTrainedConfig.from_pretrained(ck)
        cfg.pretrained_path = ck
        cfg.device = "cuda"
        policy = make_policy(cfg=cfg, ds_meta=meta).eval()
        pre, _ = make_pre_post_processors(policy_cfg=cfg, pretrained_path=ck,
                                          preprocessor_overrides={"device_processor": {"device": "cuda"}})
        total = sum(p.numel() for p in policy.parameters())
        h, w = meta.features["observation.images.agentview"]["shape"][:2]
        batch = {"observation.state": torch.zeros(1, 8), "task": ["franka_panda: put the red cube on the green plate"],
                 "observation.images.agentview": torch.rand(1, 3, h, w), "observation.images.wrist": torch.rand(1, 3, h, w)}
        lat = []
        with torch.inference_mode():
            b = pre(batch)
            for i in range(args.repeats + 5):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                policy.predict_action_chunk(b)
                torch.cuda.synchronize()
                if i >= 5:
                    lat.append(1e3 * (time.perf_counter() - t0))
        rows.append({"variant": name, "params_total_M": total / 1e6, "use_peft": bool(getattr(cfg, "use_peft", False)),
                     "latency_ms_mean": float(np.mean(lat)), "latency_ms_p95": float(np.percentile(lat, 95)),
                     "inference_peak_mem_GB": torch.cuda.max_memory_allocated() / 1e9})
        print(rows[-1], flush=True)
        del policy
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
