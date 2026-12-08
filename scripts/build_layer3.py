"""Cache PCA-compressed ResNet-18 layer-3 maps (8 x 8 x 32 per frame) for spatial-softmax keypoints.

    python scripts/build_layer3.py --data ../RoboBench/data/tabletop_v1 --out data/features_v1 --fit-only
    python scripts/build_layer3.py --data ../RoboBench/data/tabletop_v1 --out data/features_v1 --shard 0/2  # and 1/2
"""

from __future__ import annotations

import argparse
import time

from robobench.data.dataset import Dataset

from uniwam.data.features import extract_layer3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default="weights/resnet18_a1_0-d63eafa0.pth")
    ap.add_argument("--dim", type=int, default=32)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--fit-only", action="store_true")
    args = ap.parse_args()
    ds = Dataset.open(args.data)
    fit = [e["episode_id"] for e in ds.entries(split="train")][::6]
    i, n = map(int, args.shard.split("/"))
    ids = [] if args.fit_only else [e["episode_id"] for e in ds.manifest["episodes"]][i::n]
    t0 = time.time()
    done = extract_layer3(args.data, args.out, args.weights, args.dim, 1, ids, fit)
    print(f"shard {args.shard}: {done} episodes in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
