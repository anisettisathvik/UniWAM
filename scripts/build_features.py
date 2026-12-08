"""Cache frozen ResNet-18 tokens for every frame of a RoboBench dataset, then fit the PCA.

    python scripts/build_features.py --data ../RoboBench/data/tabletop_v1 --out data/features_v1
"""

from __future__ import annotations

import argparse
import time

from robobench.data.dataset import Dataset

from uniwam.data.features import extract_dataset, fit_pca


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default="weights/resnet18_a1_0-d63eafa0.pth")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--shard", default="0/1", help="i/n: process every n-th episode starting at i")
    ap.add_argument("--pca-only", action="store_true")
    args = ap.parse_args()
    ds = Dataset.open(args.data)
    if not args.pca_only:
        i, n = map(int, args.shard.split("/"))
        ids = [e["episode_id"] for e in ds.manifest["episodes"]][i::n]
        t0 = time.time()
        done = extract_dataset(args.data, args.out, args.weights, args.threads, ids)
        print(f"shard {args.shard}: {done} episodes in {time.time() - t0:.0f}s", flush=True)
    if args.pca_only or args.shard == "0/1":
        pca = fit_pca(args.out, [e["episode_id"] for e in ds.entries(split="train")], args.dim)
        print("PCA explained variance:", [round(float(x), 3) for x in pca.explained[[7, 15, 31, args.dim - 1]]])


if __name__ == "__main__":
    main()
