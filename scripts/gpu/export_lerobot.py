"""Export a RoboBench dataset (two embodiments) to one LeRobot dataset for SmolVLA fine-tuning.

Run on the GPU machine, where `lerobot` is installed:
    python scripts/gpu/export_lerobot.py --data ../RoboBench/data/tabletop_v1 --out data/lerobot_tabletop

Layout of the exported features (20 Hz):
    observation.state            (8,)  joints padded to 7 + gripper opening (UR5e: slot 6 is 0)
    action                       (8,)  absolute joint targets padded to 7 + gripper command
    observation.images.agentview (H, W, 3) video, zero-order hold of the 10 Hz camera stream
    observation.images.wrist     (H, W, 3) video
    task                         "<robot>: <instruction>", e.g. "ur5e: put the red cube on the green plate"
Only the train and val splits are exported.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

MAX_JOINTS = 7


def pad_vec(q: np.ndarray, last: float) -> np.ndarray:
    out = np.zeros(MAX_JOINTS + 1, np.float32)
    out[: len(q)] = q
    out[-1] = last
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo-id", default="local/robobench_tabletop")
    ap.add_argument("--splits", default="train,val")
    ap.add_argument("--max-episodes", type=int, default=0, help="per embodiment (0 = all)")
    args = ap.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from robobench.data.dataset import Dataset
    from robobench.data.harmonize import camera_index

    src = Dataset.open(args.data)
    ep0 = src.load(src.manifest["episodes"][0])
    h, w = ep0.cameras["agentview"].frame(0).shape[:2]
    names = [f"joint_{i}" for i in range(MAX_JOINTS)]
    features = {
        "observation.state": {"dtype": "float32", "shape": (MAX_JOINTS + 1,), "names": names + ["gripper_opening"]},
        "action": {"dtype": "float32", "shape": (MAX_JOINTS + 1,), "names": names + ["gripper_command"]},
        "observation.images.agentview": {"dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channels"]},
        "observation.images.wrist": {"dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channels"]},
    }
    out = Path(args.out)
    ds = LeRobotDataset.create(repo_id=args.repo_id, fps=int(ep0.meta["sampling_rate_hz"]),
                               features=features, root=out, robot_type="franka_panda+ur5e", use_videos=True)
    exported = []
    for emb in sorted(src.manifest["embodiments"]):
        entries = [e for s in args.splits.split(",") for e in src.entries(split=s, embodiment=emb)]
        if args.max_episodes:
            entries = entries[: args.max_episodes]
        for e in entries:
            ep = src.load(e)
            frames = {c: ep.cameras[c].frames() for c in ("agentview", "wrist")}
            idx = {c: camera_index(ep, c)[0] for c in frames}
            dof = ep.data["joint_pos"].shape[1]
            task = f"{emb}: {ep.meta['instruction']}"
            for t in range(len(ep)):
                ds.add_frame({
                    "observation.state": pad_vec(ep.data["joint_pos"][t], ep.data["gripper_opening"][t]),
                    "action": pad_vec(ep.data["actions"][t, :dof], ep.data["actions"][t, dof]),
                    "observation.images.agentview": frames["agentview"][idx["agentview"][t]],
                    "observation.images.wrist": frames["wrist"][idx["wrist"][t]],
                    "task": task,
                })
            ds.save_episode()
            exported.append({"episode_id": e["episode_id"], "embodiment": emb, "split": e["split"], "frames": len(ep)})
            print(f"exported {e['episode_id']} ({len(exported)})", flush=True)
    ds.finalize()
    (out / "robobench_export.json").write_text(json.dumps({
        "source": {"name": src.manifest["name"], "version": src.version, "dataset_hash": src.dataset_hash},
        "repo_id": args.repo_id, "max_joints": MAX_JOINTS, "episodes": exported}, indent=1))
    print(f"done: {len(exported)} episodes -> {out}")


if __name__ == "__main__":
    main()
