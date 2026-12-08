"""Frozen visual features: ResNet-18 tokens, layer-3 maps, PCA compression and the pixel cache.

Each camera frame becomes a 4 x 4 grid of tokens; a token concatenates the pooled layer-3 map
(256 channels) and the layer-4 map (512 channels). A PCA fitted on training frames compresses the
768 channels to ``dim`` standardised components.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..models.resnet import ResNet18

CAMERAS = ("agentview", "wrist")
GRID = 4


class FrozenEncoder:
    def __init__(self, weights: str, threads: int | None = None):
        if threads:
            torch.set_num_threads(threads)
        self.net = ResNet18()
        self.net.load_pretrained(weights)
        self.net.eval()
        for p in self.net.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def encode(self, frames: np.ndarray, batch: int = 64) -> tuple[np.ndarray, np.ndarray]:
        """frames (N, H, W, 3) uint8 -> (tokens (N, 16, 768) float16, layer-3 maps (N, 256, H/16, W/16) float32)."""
        toks, maps = [], []
        for i in range(0, len(frames), batch):
            x = torch.from_numpy(np.ascontiguousarray(frames[i : i + batch]))
            f3 = self.net(x, upto=3)
            f4 = self.net(f3, upto=4, start=3)
            t = torch.cat([F.adaptive_avg_pool2d(f3, GRID), F.adaptive_avg_pool2d(f4, GRID)], dim=1).flatten(2).transpose(1, 2)
            toks.append(t.half().numpy())
            maps.append(f3.numpy())
        return np.concatenate(toks), np.concatenate(maps)

    @torch.no_grad()
    def layer3(self, frames: np.ndarray, batch: int = 64) -> np.ndarray:
        """frames (N, H, W, 3) uint8 -> layer-3 maps (N, 256, H/16, W/16) float32 (no layer 4)."""
        out = [self.net(torch.from_numpy(np.ascontiguousarray(frames[i : i + batch])), upto=3).numpy()
               for i in range(0, len(frames), batch)]
        return np.concatenate(out)

    @torch.no_grad()
    def tokens(self, frames: np.ndarray, batch: int = 64) -> np.ndarray:
        """frames (N, H, W, 3) uint8 -> (N, 16, 768) float16 raw tokens."""
        out = []
        for i in range(0, len(frames), batch):
            x = torch.from_numpy(np.ascontiguousarray(frames[i : i + batch]))
            f3 = self.net(x, upto=3)
            f4 = self.net(f3, upto=4, start=3)
            f3 = F.adaptive_avg_pool2d(f3, GRID)
            f4 = F.adaptive_avg_pool2d(f4, GRID)
            t = torch.cat([f3, f4], dim=1).flatten(2).transpose(1, 2)  # (B, 16, 768)
            out.append(t.half().numpy())
        return np.concatenate(out) if out else np.zeros((0, GRID * GRID, 768), np.float16)


class PCA:
    def __init__(self, mean: np.ndarray, components: np.ndarray, scale: np.ndarray, explained: np.ndarray):
        self.mean, self.components, self.scale, self.explained = mean, components, scale, explained

    @property
    def dim(self) -> int:
        return len(self.components)

    def __call__(self, raw: np.ndarray) -> np.ndarray:
        z = (raw.astype(np.float32) - self.mean) @ self.components.T
        return (z / self.scale).astype(np.float32)

    def save(self, path: str | Path) -> None:
        np.savez(path, mean=self.mean, components=self.components, scale=self.scale, explained=self.explained)

    @classmethod
    def load(cls, path: str | Path) -> "PCA":
        z = np.load(path)
        return cls(z["mean"], z["components"], z["scale"], z["explained"])

    @classmethod
    def fit(cls, tokens: np.ndarray, dim: int) -> "PCA":
        x = tokens.reshape(-1, tokens.shape[-1]).astype(np.float64)
        mean = x.mean(0)
        cov = np.cov(x - mean, rowvar=False)
        w, v = np.linalg.eigh(cov)
        order = np.argsort(w)[::-1]
        w, v = w[order], v[:, order]
        comps = v[:, :dim].T.astype(np.float32)
        scale = np.sqrt(np.maximum(w[:dim], 1e-12)).astype(np.float32)
        return cls(mean.astype(np.float32), comps, scale, (np.cumsum(w) / w.sum())[:dim].astype(np.float32))


def extract_dataset(dataset_root: str | Path, out_root: str | Path, weights: str, threads: int = 1,
                    episode_ids: list[str] | None = None, log_every: int = 50) -> int:
    """Raw tokens for every camera frame of every episode -> out_root/raw/<episode_id>.npz."""
    from robobench.data.dataset import Dataset

    ds = Dataset.open(dataset_root)
    enc = FrozenEncoder(weights, threads)
    out = Path(out_root) / "raw"
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    entries = [e for e in ds.manifest["episodes"] if episode_ids is None or e["episode_id"] in episode_ids]
    for k, e in enumerate(entries):
        path = out / f"{e['episode_id']}.npz"
        if path.exists():
            continue
        ep = ds.load(e)
        arrays = {}
        for cam in CAMERAS:
            arrays[cam] = enc.tokens(ep.cameras[cam].frames())
            arrays[f"{cam}_t"] = ep.cameras[cam].timestamps
        np.savez(path, **arrays)
        n += 1
        if log_every and (k + 1) % log_every == 0:
            print(f"features {k + 1}/{len(entries)}", flush=True)
    return n


def fit_pca(out_root: str | Path, train_ids: list[str], dim: int = 64, max_frames: int = 6000,
            seed: int = 0) -> PCA:
    rng = np.random.default_rng(seed)
    toks = []
    for eid in train_ids:
        z = np.load(Path(out_root) / "raw" / f"{eid}.npz")
        for cam in CAMERAS:
            toks.append(z[cam])
    toks = np.concatenate(toks)
    toks = toks[rng.choice(len(toks), size=min(max_frames, len(toks)), replace=False)]
    pca = PCA.fit(toks, dim)
    pca.save(Path(out_root) / "pca.npz")
    (Path(out_root) / "pca.json").write_text(json.dumps({"dim": dim, "frames": int(len(toks)),
                                                         "explained_variance": float(pca.explained[-1])}))
    return pca


# ---------------------------------------------------------------------- layer-3 maps for keypoints
class MapPCA:
    """Channel PCA for layer-3 maps: (N, 256, h, w) -> (N, h, w, dim) standardised components."""

    def __init__(self, pca: PCA):
        self.pca = pca

    def __call__(self, maps: np.ndarray) -> np.ndarray:
        n, c, h, w = maps.shape
        z = self.pca(maps.transpose(0, 2, 3, 1).reshape(-1, c))
        return z.reshape(n, h, w, -1)

    @classmethod
    def load(cls, path: str | Path) -> "MapPCA":
        return cls(PCA.load(path))


def extract_layer3(dataset_root: str | Path, out_root: str | Path, weights: str, dim: int = 32, threads: int = 1,
                   episode_ids: list[str] | None = None, fit_ids: list[str] | None = None, log_every: int = 50) -> int:
    """Layer-3 maps (stride 16) compressed to ``dim`` channels -> out_root/l3/<episode_id>.npz.

    The channel PCA is fitted on ``fit_ids`` and stored as pca_l3.npz."""
    from robobench.data.dataset import Dataset

    ds = Dataset.open(dataset_root)
    enc = FrozenEncoder(weights, threads)
    root = Path(out_root)
    pca_path = root / "pca_l3.npz"
    if not pca_path.exists():
        if not fit_ids:
            raise ValueError("pca_l3.npz missing: pass fit_ids to fit it")
        vecs = []
        for eid in fit_ids:
            ep = ds.load(eid)
            for cam in CAMERAS:
                fr = ep.cameras[cam].frames()
                _, m = enc.encode(fr[:: max(1, len(fr) // 6)])
                vecs.append(m.transpose(0, 2, 3, 1).reshape(-1, m.shape[1]))
        PCA.fit(np.concatenate(vecs), dim).save(pca_path)
    mp = MapPCA.load(pca_path)
    out = root / "l3"
    out.mkdir(parents=True, exist_ok=True)
    entries = [e for e in ds.manifest["episodes"] if episode_ids is None or e["episode_id"] in episode_ids]
    n = 0
    for k, e in enumerate(entries):
        path = out / f"{e['episode_id']}.npz"
        if path.exists():
            continue
        ep = ds.load(e)
        arrays = {cam: mp(enc.layer3(ep.cameras[cam].frames())).astype(np.float16) for cam in CAMERAS}
        np.savez(path, **arrays)
        n += 1
        if log_every and (k + 1) % log_every == 0:
            print(f"layer3 {k + 1}/{len(entries)}", flush=True)
    return n


# ---------------------------------------------------------------------------- raw pixels
PIX_SIZE = 96


def to_pixels(frames: np.ndarray, size: int = PIX_SIZE) -> np.ndarray:
    """(N, H, W, 3) uint8 -> (N, size, size, 3) uint8, antialiased bilinear resize (PIL)."""
    from PIL import Image

    if frames.shape[1] == size and frames.shape[2] == size:
        return np.ascontiguousarray(frames)
    return np.stack([np.asarray(Image.fromarray(f).resize((size, size), Image.BILINEAR)) for f in frames])


def extract_pixels(dataset_root: str | Path, out_root: str | Path, size: int = PIX_SIZE,
                   episode_ids: list[str] | None = None, log_every: int = 100) -> int:
    """Decoded, resized camera frames -> out_root/pix<size>/<episode_id>.npy, shape (frames, cams, size, size, 3)
    uint8, uncompressed so that it can be memory-mapped."""
    from robobench.data.dataset import Dataset

    ds = Dataset.open(dataset_root)
    out = Path(out_root) / f"pix{size}"
    out.mkdir(parents=True, exist_ok=True)
    entries = [e for e in ds.manifest["episodes"] if episode_ids is None or e["episode_id"] in episode_ids]
    n = 0
    for k, e in enumerate(entries):
        path = out / f"{e['episode_id']}.npy"
        if path.exists():
            continue
        ep = ds.load(e)
        np.save(path, np.stack([to_pixels(ep.cameras[cam].frames(), size) for cam in CAMERAS], 1))
        n += 1
        if log_every and (k + 1) % log_every == 0:
            print(f"pixels {k + 1}/{len(entries)}", flush=True)
    return n
