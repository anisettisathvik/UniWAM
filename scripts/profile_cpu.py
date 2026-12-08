"""Parameter counts, per-query latency and training step time on one CPU thread.

    python scripts/profile_cpu.py --runs runs/shared_sep_s0 runs/frozen_only_s0 --out results/cpu/profile.csv
"""

from __future__ import annotations

import argparse
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from uniwam.data.features import PIX_SIZE, PCA, FrozenEncoder, MapPCA
from uniwam.models.uniwam import UniWAM
from uniwam.policy import UniWAMPolicy
from uniwam.train import TrainConfig, compute_losses, load_checkpoint, total_loss


def timeit(fn, n=20, warm=3) -> tuple[float, float]:
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append(1e3 * (time.perf_counter() - t0))
    return float(np.mean(ts)), float(np.percentile(ts, 95))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--weights", default="weights/resnet18_a1_0-d63eafa0.pth")
    ap.add_argument("--features", default="data/features_v1")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)
    enc = FrozenEncoder(args.weights)
    pca = PCA.load(Path(args.features) / "pca.npz")
    frames = np.random.default_rng(0).integers(0, 255, (2, 128, 128, 3), dtype=np.uint8)
    mpca = MapPCA.load(Path(args.features) / "pca_l3.npz")

    def encode():
        raw, maps = enc.encode(frames)
        return pca(raw), mpca(maps)

    enc_ms = timeit(encode)
    rows = []
    for run in args.runs:
        model, payload = load_checkpoint(Path(run) / "model.pt")
        mc = model.cfg
        n_total = sum(p.numel() for p in model.parameters())
        n_value = sum(p.numel() for p in model.value.parameters())
        n_wam = sum(p.numel() for n, p in model.named_parameters() if n.startswith(("branches", "branch_out", "act_in", "fut_queries")))
        n_pix = sum(p.numel() for n, p in model.named_parameters() if n.startswith(("pix_kp", "pix_proj")))
        obs = {"images": {"agentview": frames[0], "wrist": frames[1]}, "q": np.zeros(7), "gripper_opening": 1.0,
               "tcp_pos_base": np.array([0.45, 0.0, 0.3])}
        res = {"run": Path(run).name, "params_total": n_total, "params_world_action": n_wam, "params_progress_head": n_value,
               "params_pixel_pathway": n_pix, "params_trunk_and_action": n_total - n_wam - n_value - n_pix,
               "resnet18_frozen_params": sum(p.numel() for p in enc.net.parameters()),
               "encode_2_cameras_ms": enc_ms[0]}
        for mode in ("direct", "select"):
            if mode == "select" and not mc.wam:
                continue
            pol = UniWAMPolicy(run, enc, pca, mode=mode, n_candidates=8, map_pca=Path(args.features) / "pca_l3.npz")
            pol.reset("franka_panda", "put the red cube on the green plate")
            res[f"query_{mode}_ms_mean"], res[f"query_{mode}_ms_p95"] = timeit(lambda: pol.act(obs))
        # one optimisation step at the training batch size (synthetic batch with the right shapes)
        B = payload["train_cfg"]["batch"]
        tc = TrainConfig(**{k: v for k, v in payload["train_cfg"].items() if k in TrainConfig.__dataclass_fields__})
        m = UniWAM(mc)
        opt = torch.optim.AdamW(m.parameters(), 3e-4)
        b = {"vis": torch.randn(B, 2, 16, mc.feat_dim), "lang": torch.randint(2, mc.vocab_size, (B, 12)),
             "neg_lang": torch.randint(2, mc.vocab_size, (B, 12)), "neg_valid": torch.ones(B), "proprio": torch.randn(B, 11),
             "prop_mask": torch.ones(B, 11), "l3": torch.randn(B, 2, 8, 8, mc.l3_dim),
             "emb": torch.randint(0, 2, (B,)), "act": torch.randn(B, mc.chunk, 8), "act_mask": torch.ones(B, 8),
             "fut": torch.randn(B, mc.n_future, 16, mc.feat_dim), "fut_valid": torch.ones(B, mc.n_future), "value": torch.rand(B),
             "pix": torch.randint(0, 255, (B, 2, 3, PIX_SIZE, PIX_SIZE), dtype=torch.uint8), "aux": torch.randn(B, max(mc.aux_dim, 1))}
        b["act"][..., -1] = (b["act"][..., -1] > 0).float()

        def step():
            loss = total_loss(compute_losses(m, b, tc), tc)
            opt.zero_grad()
            loss.backward()
            opt.step()

        res["train_step_ms"], _ = timeit(step, n=10, warm=2)
        res["peak_rss_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        rows.append(res)
        print(res, flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
