"""Cache decoded camera frames at 96 x 96 for the trainable keypoint encoder (~2 GB for 800 episodes).

    python scripts/build_pixels.py --data ../RoboBench/data/tabletop_v1 --out data/features_v1
"""

from __future__ import annotations

import argparse
import time

from uniwam.data.features import PIX_SIZE, extract_pixels


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=PIX_SIZE)
    args = ap.parse_args()
    t0 = time.time()
    n = extract_pixels(args.data, args.out, args.size)
    print(f"{n} episodes in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
