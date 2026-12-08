"""Training loop: embodiment mixtures, joint action / world-action / value objectives, checkpoints."""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from robobench.data.dataset import Dataset

from .data.features import PCA
from .data.windows import (EMBODIMENTS, EpisodeStore, Vocab, WindowConfig, Windows, mixture_weights, rel_from_aux,
                           save_meta)
from .models.uniwam import ModelConfig, UniWAM, action_loss, random_shift


@dataclass
class TrainConfig:
    name: str = "uniwam"
    steps: int = 3000
    batch: int = 48
    lr: float = 5e-4
    weight_decay: float = 1e-4
    warmup: int = 200
    grad_clip: float = 1.0
    seed: int = 0
    threads: int = 1
    mix: dict = field(default_factory=lambda: {"franka_panda": 0.5, "ur5e": 0.5})
    quality_power: float = 0.0
    w_action: float = 1.0
    w_visual: float = 1.0
    w_consistency: float = 0.0
    w_value: float = 0.2
    w_aux: float = 1.0
    aug_pad: int = 4  # random-shift augmentation of the pixel pathway (0 = off)
    val_every: int = 500
    val_batches: int = 20


def _batch_to(b: dict, device: str) -> dict:
    return {k: v.to(device) for k, v in b.items()}


def pixels(b: dict, model: UniWAM, augment: int = 0) -> torch.Tensor | None:
    if not model.cfg.pixel_kp:
        return None
    pix = b["pix"]
    if augment:
        n, c = pix.shape[:2]
        pix = random_shift(pix.flatten(0, 1), augment).reshape(n, c, *pix.shape[2:])
    return pix


def compute_losses(model: UniWAM, b: dict, tc: TrainConfig, augment: bool = True) -> dict[str, torch.Tensor]:
    pmask = b["prop_mask"]
    h, pad = model.encode(b["vis"], b["lang"], b["proprio"], pmask, b["emb"], b["l3"],
                          pixels(b, model, tc.aug_pad if augment else 0))
    pred = model.actions(h, b["emb"])
    out = {"action": action_loss(pred, b["act"], b["act_mask"])}
    if model.cfg.aux_dim and tc.w_aux > 0:
        out["aux"] = F.mse_loss(model.aux(h), b["aux"])
    z_now = b["vis"][:, 0]
    if model.cfg.wam and tc.w_visual > 0:
        fut = model.predict_future(h, pad, b["act"], b["emb"], z_now)
        v = b["fut_valid"][None, :, :, None, None]
        denom = v.sum() * fut.shape[-2] * fut.shape[-1] * fut.shape[0] + 1e-6
        out["visual"] = ((fut - b["fut"][None]) ** 2 * v).sum() / denom
        if tc.w_consistency > 0:
            fut_c = model.predict_future(h, pad, UniWAM.wam_action_input(pred), b["emb"], z_now)
            out["consistency"] = ((fut_c - b["fut"][None]) ** 2 * v).sum() / denom
    if tc.w_value > 0:
        logit = model.value(z_now, b["proprio"], pmask, b["lang"], b["emb"])
        neg = model.value(z_now, b["proprio"], pmask, b["neg_lang"], b["emb"])
        lv = F.binary_cross_entropy_with_logits(logit, b["value"])
        ln = (F.binary_cross_entropy_with_logits(neg, torch.zeros_like(neg), reduction="none") * b["neg_valid"]).sum()
        out["value"] = lv + ln / b["neg_valid"].sum().clamp(min=1)
    return out


def total_loss(losses: dict, tc: TrainConfig) -> torch.Tensor:
    w = {"action": tc.w_action, "visual": tc.w_visual, "consistency": tc.w_consistency, "value": tc.w_value,
         "aux": tc.w_aux}
    return sum(w[k] * v for k, v in losses.items())


def build_data(data_root: str, feature_root: str, splits=("train", "val")) -> tuple[dict, Vocab, WindowConfig, PCA, Dataset]:
    ds = Dataset.open(data_root)
    pca = PCA.load(Path(feature_root) / "pca.npz")
    wcfg = WindowConfig()
    vocab = Vocab.from_instructions([e["instruction"] for e in ds.manifest["episodes"]])
    stores = {s: EpisodeStore(data_root, feature_root, ds.entries(split=s), pca, wcfg) for s in splits}
    return stores, vocab, wcfg, pca, ds


def train(tc: TrainConfig, mc: ModelConfig, stores: dict, vocab: Vocab, wcfg: WindowConfig, ds: Dataset,
          out_dir: str | Path, feature_root: str, log: bool = True) -> Path:
    torch.manual_seed(tc.seed)
    np.random.seed(tc.seed)
    torch.set_num_threads(tc.threads)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stats = stores["train"].compute_stats()
    train_w = Windows(stores["train"], stats, vocab, wcfg)
    val_w = Windows(stores["val"], stats, vocab, wcfg)
    weights = mixture_weights(train_w, tc.mix, tc.quality_power)
    sampler = torch.utils.data.WeightedRandomSampler(torch.as_tensor(weights), tc.steps * tc.batch, replacement=True,
                                                     generator=torch.Generator().manual_seed(tc.seed))
    loader = torch.utils.data.DataLoader(train_w, batch_size=tc.batch, sampler=sampler, num_workers=0, drop_last=True)
    mc.vocab_size = len(vocab)
    model = UniWAM(mc)
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / tc.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, tc.steps) / tc.steps)))
    val_mix = {e: 1.0 for e in EMBODIMENTS if tc.mix.get(e, 0) > 0}
    val_idx = np.where(np.isin([val_w.embodiment_of(j) for j in range(len(val_w))], list(val_mix)))[0]
    rng = np.random.default_rng(1000 + tc.seed)
    val_sel = rng.choice(val_idx, size=min(len(val_idx), tc.val_batches * tc.batch), replace=False)
    history, t0, step = [], time.time(), 0
    model.train()
    for b in loader:
        losses = compute_losses(model, b, tc)
        loss = total_loss(losses, tc)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
        opt.step()
        sched.step()
        step += 1
        if step % tc.val_every == 0 or step == tc.steps:
            row = {"run": tc.name, "step": step, "seconds": round(time.time() - t0, 1),
                   **{f"train_{k}": float(v.detach()) for k, v in losses.items()}}
            row.update(evaluate_losses(model, val_w, val_sel, tc))
            history.append(row)
            if log:
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    model.eval()
    ckpt = out / "model.pt"
    payload = {"model": model.state_dict(), "model_cfg": asdict(mc), "train_cfg": asdict(tc)}
    torch.save(payload, ckpt)
    save_meta(out / "data_meta.json", wcfg, stats, vocab)
    sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    meta = {"name": tc.name, "sha256": sha, "params": model.num_params(), "train_seconds": round(time.time() - t0, 1),
            "dataset": {"name": ds.manifest["name"], "version": ds.version, "hash": ds.dataset_hash},
            "features": {"root": str(feature_root), "pca_dim": mc.feat_dim}, "history": history}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return ckpt


@torch.no_grad()
def evaluate_losses(model: UniWAM, win: Windows, idx: np.ndarray, tc: TrainConfig) -> dict:
    model.eval()
    sums: dict[str, list] = {}
    per_emb: dict[str, list] = {}
    aux_err: list = []
    rel_err: list = []
    for i in range(0, len(idx), tc.batch):
        items = [win[int(j)] for j in idx[i : i + tc.batch]]
        b = {k: torch.stack([it[k] for it in items]) for k in items[0]}
        losses = compute_losses(model, b, tc, augment=False)
        for k, v in losses.items():
            sums.setdefault(k, []).append(float(v))
        h, _ = model.encode(b["vis"], b["lang"], b["proprio"], b["prop_mask"], b["emb"], b["l3"], pixels(b, model))
        pred = model.actions(h, b["emb"])
        if model.cfg.aux_dim:
            zp, zt = win.stats.denorm_aux(model.aux(h).numpy()), win.stats.denorm_aux(b["aux"].numpy())
            aux_err.append(np.linalg.norm((zp - zt)[:, :6].reshape(-1, 2, 3)[:, :, :2], axis=-1).ravel())  # cubes, xy
            rp, rt = rel_from_aux(zp[:, 9:12]), rel_from_aux(zt[:, 9:12])  # instructed cube in the TCP frame
            # approach phase only: gripper open, cube not yet moved, TCP within 5 cm of the cube
            near = ((np.linalg.norm(rt, axis=1) < 0.05) & (b["act"][:, 0, -1].numpy() < 0.5)
                    & (b["neg_valid"].numpy() < 0.5))
            rel_err.append(np.linalg.norm(rp - rt, axis=1)[near])
        err = (torch.abs(pred[..., :-1] - b["act"][..., :-1]) * b["act_mask"][:, None, :-1]).sum((1, 2)) / b["act_mask"][:, :-1].sum(1) / pred.shape[1]
        for e, r in zip(b["emb"].tolist(), err.tolist()):
            per_emb.setdefault(EMBODIMENTS[e], []).append(r)
    model.train()
    out = {f"val_{k}": float(np.mean(v)) for k, v in sums.items()}
    out.update({f"val_action_l1_{e}": float(np.mean(v)) for e, v in per_emb.items()})
    if aux_err:
        out["val_cube_xy_err_cm"] = float(100 * np.median(np.concatenate(aux_err)))
        r = np.concatenate(rel_err)
        out["val_pregrasp_rel_err_cm"] = float(100 * np.median(r)) if len(r) else float("nan")
    return out


def load_checkpoint(path: str | Path) -> tuple[UniWAM, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    mc = payload["model_cfg"]
    mc["native_dims"] = tuple(mc["native_dims"])
    model = UniWAM(ModelConfig(**mc))
    model.load_state_dict(payload["model"])
    model.eval()
    return model, payload
