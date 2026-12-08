"""Train and evaluate the experiment matrix.

    python scripts/run_experiments.py train --workers 2
    python scripts/run_experiments.py eval --workers 2

Outputs: runs/<name>/ and results/cpu/episodes/.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

DATA = "../RoboBench/data/tabletop_v1"
FEAT = "data/features_v1"
WEIGHTS = "weights/resnet18_a1_0-d63eafa0.pth"
STEPS = 4000

BOTH = {"franka_panda": 0.5, "ur5e": 0.5}
NO_VALUE = {"w_value": 0.0}  # no progress head
RUNS: dict[str, dict] = {
    # main model
    "shared_sep": {"train": {"mix": BOTH}, "model": {"head": "separate"}},
    # E2: frozen features only
    "frozen_only": {"train": {"mix": BOTH, **NO_VALUE}, "model": {"pixel_kp": 0, "keypoints": 16}},
    # E4, E7: single embodiment
    "single_panda": {"train": {"mix": {"franka_panda": 1.0}, **NO_VALUE}, "model": {"head": "separate"}},
    "single_ur5e": {"train": {"mix": {"ur5e": 1.0}, **NO_VALUE}, "model": {"head": "separate"}},
    # E5: shared masked head
    "shared_masked": {"train": {"mix": BOTH, **NO_VALUE}, "model": {"head": "shared"}},
    # E6: world-action branch
    "action_only": {"train": {"mix": BOTH, "w_visual": 0.0, **NO_VALUE}, "model": {"wam": False}},
    "wam_consistency": {"train": {"mix": BOTH, "w_consistency": 0.5, **NO_VALUE}, "model": {}},
    # E8: world-action ensemble
    "wam_ensemble3": {"train": {"mix": BOTH}, "model": {"n_visual_heads": 3}},
    # E7: dataset composition
    "mix_75_25": {"train": {"mix": {"franka_panda": 0.75, "ur5e": 0.25}, **NO_VALUE}, "model": {}},
    "mix_quality": {"train": {"mix": BOTH, "quality_power": 2.0, **NO_VALUE}, "model": {}},
    "mix_25_75": {"train": {"mix": {"franka_panda": 0.25, "ur5e": 0.75}, **NO_VALUE}, "model": {}},
    # no auxiliary loss
    "no_aux": {"train": {"mix": BOTH, "w_aux": 0.0, **NO_VALUE}, "model": {"aux_dim": 0}},
    # 3x training steps
    "shared_sep_long": {"train": {"mix": BOTH, "steps": 3 * STEPS}, "model": {"head": "separate"}},
    "single_panda_long": {"train": {"mix": {"franka_panda": 1.0}, "steps": 3 * STEPS, **NO_VALUE},
                          "model": {"head": "separate"}},
    "single_ur5e_long": {"train": {"mix": {"ur5e": 1.0}, "steps": 3 * STEPS, **NO_VALUE}, "model": {"head": "separate"}},
    "frozen_only_long": {"train": {"mix": BOTH, "steps": 3 * STEPS, **NO_VALUE}, "model": {"pixel_kp": 0, "keypoints": 16}},
}
SEEDS = {"shared_sep": [0, 1]}


def run_names() -> list[tuple[str, int]]:
    """Seed-0 runs first, then the extra seeds."""
    first = [(n, 0) for n in RUNS]
    return first + [(n, s) for n in RUNS for s in SEEDS.get(n, [0]) if s != 0]


# skipped unless UNIWAM_NO_SKIP=1
SKIP: set[str] = {"mix_25_75_s0", "shared_sep_s1", "single_ur5e_long_s0"}


def _train_one(args) -> str:
    name, seed = args
    if f"{name}_s{seed}" in SKIP and not os.environ.get("UNIWAM_NO_SKIP"):
        return f"{name}_s{seed} (skipped)"
    import torch

    torch.set_num_threads(1)
    from uniwam.models.uniwam import ModelConfig
    from uniwam.train import TrainConfig, build_data, train

    out = Path("runs") / f"{name}_s{seed}"
    if (out / "model.pt").exists():
        return f"{name}_s{seed} (cached)"
    spec = RUNS[name]
    stores, vocab, wcfg, pca, ds = build_data(DATA, FEAT)
    tc = replace(TrainConfig(name=f"{name}_s{seed}", steps=STEPS, seed=seed), **spec["train"])
    mc = replace(ModelConfig(feat_dim=pca.dim), **spec["model"])
    t0 = time.time()
    train(tc, mc, stores, vocab, wcfg, ds, out, FEAT, log=True)
    return f"{name}_s{seed} {time.time() - t0:.0f}s"


# ---------------------------------------------------------------------- evaluation jobs
NAIVE = (0.6, 0.0)  # (cand_std, margin)
SELECT: tuple[float, float] | None = (0.1, 0.0)  # (cand_std, margin), see scripts/tune_selection.py


def select_tag(job: dict) -> str:
    if job["mode"] != "select":
        return ""
    return f"_lu{job['lambda_u']:g}_std{job['cand_std']:g}_m{job['margin']:g}" + ("_random" if job.get("random_select") else "")


def eval_jobs() -> list[dict]:
    jobs = []
    for name, seed in run_names():  # nominal suite, direct execution
        mix = RUNS[name]["train"]["mix"]
        for emb in [e for e, f in mix.items() if f > 0]:
            jobs.append({"run": f"{name}_s{seed}", "embodiment": emb, "suite": "nominal", "mode": "direct", "n": 50})
    for run in ("shared_sep_s0", "shared_sep_long_s0"):  # perturbed suites
        for emb in ("franka_panda", "ur5e"):
            for suite in ("ood_positions", "displacement", "low_friction", "heavy_cube", "sensor_noise"):
                jobs.append({"run": run, "embodiment": emb, "suite": suite, "mode": "direct", "n": 30})
    # predictive selection
    for run, lam, setting in (("shared_sep_s0", 0.0, NAIVE), ("shared_sep_s0", 0.0, SELECT),
                              ("wam_ensemble3_s0", 0.0, SELECT), ("wam_ensemble3_s0", 1.0, SELECT)):
        if setting is None:
            continue
        std, margin = setting
        for emb in ("franka_panda", "ur5e"):
            for suite, n in (("nominal", 50), ("ood_positions", 30)):
                jobs.append({"run": run, "embodiment": emb, "suite": suite, "mode": "select", "n": n, "lambda_u": lam,
                             "cand_std": std, "margin": margin})
    if SELECT is not None:  # random-choice control
        for emb in ("franka_panda", "ur5e"):
            jobs.append({"run": "shared_sep_s0", "embodiment": emb, "suite": "nominal", "mode": "select", "n": 50,
                         "lambda_u": 0.0, "cand_std": SELECT[0], "margin": SELECT[1], "random_select": True})
    for emb in ("franka_panda", "ur5e"):
        jobs.append({"run": "wam_ensemble3_s0", "embodiment": emb, "suite": "ood_positions", "mode": "direct", "n": 30})
        jobs.append({"run": "scripted", "embodiment": emb, "suite": "nominal", "mode": "expert", "n": 50})
    return jobs


def _eval_one(job: dict) -> str:
    import pandas as pd
    import torch

    torch.set_num_threads(1)
    from robobench.eval.harness import evaluate
    from robobench.eval.policies import ScriptedPolicy
    from robobench.sim.env import EnvConfig, TabletopEnv

    from uniwam.data.features import PCA, FrozenEncoder
    from uniwam.policy import UniWAMPolicy

    tag = f"{job['run']}__{job['embodiment']}__{job['suite']}__{job['mode']}" + select_tag(job)
    out = Path("results/cpu/episodes") / f"{tag}.csv"
    if out.exists():
        return f"{tag} (cached)"
    out.parent.mkdir(parents=True, exist_ok=True)
    env = TabletopEnv(EnvConfig(embodiment=job["embodiment"]))
    t0 = time.time()
    if job["mode"] == "expert":
        pol = ScriptedPolicy(env)
    else:
        enc = FrozenEncoder(WEIGHTS)
        pca = PCA.load(Path(FEAT) / "pca.npz")
        pol = UniWAMPolicy(Path("runs") / job["run"], enc, pca, mode=job["mode"], lambda_u=job.get("lambda_u", 0.0),
                           cand_std=job.get("cand_std", 0.6), margin=job.get("margin", 0.0),
                           random_select=job.get("random_select", False),
                           map_pca=Path(FEAT) / "pca_l3.npz", name=f"{job['run']}_{job['mode']}" + select_tag(job))
    df = evaluate(pol, job["embodiment"], job["suite"], n_episodes=job["n"], env=env)
    df["run"], df["mode"] = job["run"], job["mode"]
    df["lambda_u"] = job.get("lambda_u", float("nan"))
    df["cand_std"], df["margin"] = job.get("cand_std", float("nan")), job.get("margin", float("nan"))
    df["random_select"] = bool(job.get("random_select", False))
    df.to_csv(out, index=False)
    env.close()
    return f"{tag}: success {df.success.mean():.2f} ({time.time() - t0:.0f}s)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["train", "eval", "list"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--only", default="", help="comma-separated run names (train) or substrings (eval)")
    args = ap.parse_args()
    if args.what == "list":
        print(json.dumps({"runs": run_names(), "eval_jobs": len(eval_jobs())}, indent=1))
        return
    ctx = mp.get_context("spawn")
    if args.what == "train":
        todo = [r for r in run_names() if not args.only or r[0] in args.only.split(",")]
        with ctx.Pool(args.workers, maxtasksperchild=1) as pool:
            for msg in pool.imap_unordered(_train_one, todo):
                print(msg, flush=True)
    else:
        jobs = [j for j in eval_jobs() if not args.only or any(s in j["run"] for s in args.only.split(","))]
        jobs = [j for j in jobs if j["run"] == "scripted" or (Path("runs") / j["run"] / "model.pt").exists()]
        with ctx.Pool(args.workers, maxtasksperchild=4) as pool:
            for msg in pool.imap_unordered(_eval_one, jobs):
                print(msg, flush=True)


if __name__ == "__main__":
    main()
