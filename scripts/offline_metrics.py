"""Open-loop metrics on validation episodes for every trained run: grasp-point error (forward
kinematics of the predicted chunk at the demonstrated gripper-close step) and auxiliary-head errors.

    python scripts/offline_metrics.py --out results/cpu/offline.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from robobench.registry import get_embodiment
from robobench.sim.chain import DHChain

from uniwam.data.windows import EMBODIMENTS, Windows, load_meta, rel_from_aux
from uniwam.train import build_data, load_checkpoint

DATA = "../RoboBench/data/tabletop_v1"
FEAT = "data/features_v1"


@torch.no_grad()
def grasp_errors(model, win: Windows, stats) -> dict[str, np.ndarray]:
    chains = {e: DHChain(get_embodiment(e)) for e in EMBODIMENTS}
    by_episode: dict[int, list[int]] = {}
    for j, (k, _) in enumerate(win.index):
        by_episode.setdefault(k, []).append(j)
    out: dict[str, list] = {e: [] for e in EMBODIMENTS}
    for k, it in enumerate(win.store.items):
        emb = it["meta"]["embodiment"]
        dof = get_embodiment(emb).arm_dof
        close = np.where(it["actions"][:, dof] > 0.5)[0]
        if not it["meta"]["success"] or len(close) == 0:
            continue
        sc = int(close[0])
        for j in by_episode[k]:
            s = win.index[j][1] * win.cfg.camera_every
            if not (sc - 15 <= s <= sc - 6):
                continue
            b = {n: v[None] for n, v in win[j].items()}
            pix = b["pix"] if model.cfg.pixel_kp else None
            h, _ = model.encode(b["vis"], b["lang"], b["proprio"], b["prop_mask"], b["emb"], b["l3"], pix)
            pred = model.actions(h, b["emb"])[0].numpy()
            kk = sc - s
            q = it["q"][s]
            p_hat = chains[emb].fk((q + stats.denorm_dq(emb, pred[kk, :dof]))[None]).tcp[0, :3, 3]
            p = chains[emb].fk((q + stats.denorm_dq(emb, b["act"][0, kk, :dof].numpy()))[None]).tcp[0, :3, 3]
            out[emb].append([np.linalg.norm((p_hat - p)[:2]), abs(p_hat[2] - p[2])])
            break  # one window per episode
    return {e: np.array(v) for e, v in out.items() if v}


@torch.no_grad()
def aux_errors(model, win: Windows, batch: int = 64) -> dict[str, dict[str, float]]:
    """Median auxiliary-head position errors per embodiment."""
    if not model.cfg.aux_dim:
        return {}
    cube: dict[str, list] = {e: [] for e in EMBODIMENTS}
    pre: dict[str, list] = {e: [] for e in EMBODIMENTS}
    for i in range(0, len(win), batch):
        items = [win[j] for j in range(i, min(i + batch, len(win)))]
        b = {k: torch.stack([it[k] for it in items]) for k in items[0]}
        h, _ = model.encode(b["vis"], b["lang"], b["proprio"], b["prop_mask"], b["emb"], b["l3"],
                            b["pix"] if model.cfg.pixel_kp else None)
        zp, zt = win.stats.denorm_aux(model.aux(h).numpy()), win.stats.denorm_aux(b["aux"].numpy())
        c = np.linalg.norm((zp - zt)[:, :6].reshape(-1, 2, 3)[:, :, :2], axis=-1)  # (B, 2 cubes)
        rp, rt = rel_from_aux(zp[:, 9:12]), rel_from_aux(zt[:, 9:12])
        near = (np.linalg.norm(rt, axis=1) < 0.05) & (b["act"][:, 0, -1].numpy() < 0.5) & (b["neg_valid"].numpy() < 0.5)
        r = np.linalg.norm(rp - rt, axis=1)
        for k, e in enumerate(b["emb"].tolist()):
            cube[EMBODIMENTS[e]].extend(c[k])
            if near[k]:
                pre[EMBODIMENTS[e]].append(r[k])
    return {e: {"aux_cube_xy_err_cm": 100 * float(np.median(cube[e])),
                "aux_pregrasp_rel_err_cm": 100 * float(np.median(pre[e])) if pre[e] else float("nan"),
                "aux_pregrasp_frames": len(pre[e])} for e in EMBODIMENTS if cube[e]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--only", default="", help="comma-separated run names; their rows replace any existing ones")
    ap.add_argument("--out", default="results/cpu/offline.csv")
    args = ap.parse_args()
    torch.set_num_threads(1)
    stores, *_ = build_data(DATA, FEAT, splits=("val",))
    rows = []
    only = [r for r in args.only.split(",") if r]
    for run in sorted(p for p in Path(args.runs).iterdir() if (p / "model.pt").exists() and (not only or p.name in only)):
        model, _ = load_checkpoint(run / "model.pt")
        wcfg, stats, vocab = load_meta(run / "data_meta.json")
        win = Windows(stores["val"], stats, vocab, wcfg)
        last = json.loads((run / "meta.json").read_text())["history"][-1]
        aux = aux_errors(model, win)
        for emb, err in grasp_errors(model, win, stats).items():
            if f"val_action_l1_{emb}" not in last:
                continue  # robot not in this run's training mixture
            rows.append({"run": run.name, "embodiment": emb, "n_episodes": len(err),
                         "grasp_xy_err_cm": 100 * float(np.median(err[:, 0])),
                         "grasp_z_err_cm": 100 * float(np.median(err[:, 1])),
                         "val_action_l1": last[f"val_action_l1_{emb}"], **aux.get(emb, {})})
        print(run.name, flush=True)
    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if only and out.exists():  # update in place
        old = pd.read_csv(out)
        df = pd.concat([old[~old.run.isin(only)], df], ignore_index=True).sort_values(["run", "embodiment"])
    df.to_csv(out, index=False)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    main()
