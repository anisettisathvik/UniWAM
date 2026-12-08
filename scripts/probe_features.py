"""Linear probe of the cached frozen features: ridge regression from agentview features to the world
xy of both cubes (fit on training episodes, scored on validation episodes).

    python scripts/probe_features.py --out results/cpu/probe.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from uniwam.train import build_data

DATA = "../RoboBench/data/tabletop_v1"
FEAT = "data/features_v1"


def collect(store, every: int = 4, camera_every: int = 2):
    tok, l3, y = [], [], []
    for it in store.items:
        n = len(it["tokens"]["agentview"])
        for i in range(0, n, every):
            s = i * camera_every
            if s >= len(it["q"]):
                break
            tok.append(it["tokens"]["agentview"][i].astype(np.float32).ravel())
            l3.append(it["l3"]["agentview"][i].astype(np.float32).ravel())
            y.append(it["objects"][s, :2, :2].ravel())
    return np.array(tok), np.array(l3), np.array(y)


def ridge(X: np.ndarray, Y: np.ndarray, Xv: np.ndarray, lam: float) -> np.ndarray:
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xs, Xvs = (X - mu) / sd, (Xv - mu) / sd
    W = np.linalg.solve(Xs.T @ Xs + lam * np.eye(Xs.shape[1]), Xs.T @ (Y - Y.mean(0)))
    return Xvs @ W + Y.mean(0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/cpu/probe.json")
    args = ap.parse_args()
    stores, *_ = build_data(DATA, FEAT, splits=("train", "val"))
    tr, va = collect(stores["train"]), collect(stores["val"])
    res = {"n_train_frames": len(tr[2]), "n_val_frames": len(va[2]),
           "mean_predictor_cm": float(100 * np.median(np.linalg.norm((tr[2].mean(0) - va[2]).reshape(-1, 2, 2), axis=-1)))}
    for name, X, Xv in (("tokens", tr[0], va[0]), ("layer3_maps", tr[1], va[1]),
                        ("both", np.hstack(tr[:2]), np.hstack(va[:2]))):
        best = None
        for lam in (10.0, 100.0, 1000.0):  # lambda chosen on the validation split
            err = np.linalg.norm((ridge(X, tr[2], Xv, lam) - va[2]).reshape(-1, 2, 2), axis=-1)
            row = {"lambda": lam, "median_cm": float(100 * np.median(err)), "p90_cm": float(100 * np.percentile(err, 90))}
            best = row if best is None or row["median_cm"] < best["median_cm"] else best
        res[name] = best
        print(name, best, flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
