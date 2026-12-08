"""Closed-loop UniWAM policy for the RoboBench evaluation harness.

``mode="direct"``  execute the first ``n_exec`` steps of the predicted chunk.
``mode="select"``  score the predicted chunk and N-1 perturbed copies with the world-action branch
                   and the progress head, and execute the best one:
                       A* = argmax_A  G(Z_hat(A), s(A), l, e) - lambda_u U(A)
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from robobench.data.episode import encode_jpeg
from robobench.registry import get_embodiment

from robobench.sim.chain import DHChain

from .data.features import CAMERAS, PIX_SIZE, PCA, FrozenEncoder, MapPCA, to_pixels
from .data.windows import EMBODIMENTS, build_proprio, load_meta
from .models.uniwam import UniWAM
from .train import load_checkpoint


class UniWAMPolicy:
    requires_images = True

    def __init__(self, run_dir: str | Path, encoder: FrozenEncoder, pca: PCA, mode: str = "direct", n_exec: int = 8,
                 n_candidates: int = 8, cand_std: float = 0.6, lambda_u: float = 0.0, margin: float = 0.0, seed: int = 0,
                 name: str | None = None, jpeg_quality: int | None = 90, map_pca: str | Path | None = None,
                 random_select: bool = False):
        run_dir = Path(run_dir)
        self.model, payload = load_checkpoint(run_dir / "model.pt")
        self.wcfg, self.stats, self.vocab = load_meta(run_dir / "data_meta.json")
        self.encoder, self.pca = encoder, pca
        self.map_pca = MapPCA.load(map_pca) if map_pca else None
        self.mode, self.n_exec = mode, n_exec
        self.n_candidates, self.cand_std, self.lambda_u = n_candidates, cand_std, lambda_u
        self.margin = margin  # minimum score gain required to replace the predicted chunk
        self.random_select = random_select  # pick a random candidate instead of the best one
        self.rng = np.random.default_rng(seed)
        self.jpeg_quality = jpeg_quality  # compress live frames like the stored training frames
        self.name = name or f"{payload['train_cfg']['name']}_{mode}"
        self.last_info: dict = {}

    def reset(self, embodiment: str, instruction: str) -> None:
        self.emb_name = embodiment
        self.emb = get_embodiment(embodiment)
        self.chain = DHChain(self.emb)
        self.emb_idx = EMBODIMENTS.index(embodiment)
        self.lang = torch.from_numpy(self.vocab.encode(instruction))[None]

    # ------------------------------------------------------------------ helpers
    def _inputs(self, obs: dict):
        frames = np.stack([obs["images"][c] for c in CAMERAS])
        if self.jpeg_quality:
            frames = np.stack([np.asarray(Image.open(io.BytesIO(encode_jpeg(f, self.jpeg_quality))).convert("RGB"))
                               for f in frames])
        raw, maps = self.encoder.encode(frames)
        vis = torch.from_numpy(self.pca(raw))[None]  # (1, 2, 16, D)
        l3 = torch.from_numpy(self.map_pca(maps).astype(np.float32))[None] if self.map_pca else torch.zeros(1, 2, 1, 1, 1)
        pix = None
        if self.model.cfg.pixel_kp:  # same decode + resize path as the training cache
            pix = torch.from_numpy(to_pixels(frames, PIX_SIZE).transpose(0, 3, 1, 2).copy())[None]
        prop, mask = build_proprio(self.stats, self.wcfg, self.emb_name, obs["q"], obs["tcp_pos_base"],
                                   float(obs["gripper_opening"]))
        return vis, torch.from_numpy(prop)[None], torch.from_numpy(mask)[None], l3, pix

    def _to_actions(self, chunk: np.ndarray, q: np.ndarray) -> np.ndarray:
        """Normalised padded chunk (H, A) -> native absolute actions (H, dof + 1)."""
        dof = self.emb.arm_dof
        dq = self.stats.denorm_dq(self.emb_name, chunk[:, :dof])
        grip = (chunk[:, -1] > 0.5).astype(np.float64)
        return np.concatenate([q[None] + dq, grip[:, None]], axis=1)

    def _candidates(self, base: torch.Tensor) -> torch.Tensor:
        """base (H, A) normalised, gripper in [0, 1] -> (N, H, A): base + N-1 smooth perturbations."""
        H, A = base.shape
        dof = self.emb.arm_dof
        n = self.n_candidates
        ramp = torch.linspace(0, 1, H)[None, :, None]
        end = torch.from_numpy(self.rng.normal(0, self.cand_std, (n - 1, 1, A))).float()
        mid = torch.from_numpy(self.rng.normal(0, 0.5 * self.cand_std, (n - 1, 1, A))).float()
        pert = ramp * end + torch.sin(np.pi * ramp) * mid  # zero at the current state, smooth in time
        pert[..., dof:] = 0.0  # padding and gripper are not perturbed
        return torch.cat([base[None], base[None] + pert], 0)

    # ------------------------------------------------------------------ main entry
    @torch.no_grad()
    def act(self, obs: dict) -> np.ndarray:
        vis, prop, mask, l3, pix = self._inputs(obs)
        emb = torch.tensor([self.emb_idx])
        h, pad = self.model.encode(vis, self.lang, prop, mask, emb, l3, pix)
        pred = self.model.actions(h, emb)[0]
        base = UniWAM.wam_action_input(pred)  # gripper in [0, 1]
        chosen = base
        if self.mode == "select" and self.model.cfg.wam:
            cands = self._candidates(base)
            n = len(cands)
            hh, pp = h.expand(n, -1, -1), pad.expand(n, -1)
            ee = emb.expand(n)
            fut = self.model.predict_future(hh, pp, cands, ee, vis[:, 0].expand(n, -1, -1))  # (K, N, F, 16, D)
            z_end = fut[:, :, -1]  # tokens at the last horizon (+0.8 s)
            dof = self.emb.arm_dof
            q_end = obs["q"][None] + self.stats.denorm_dq(self.emb_name, cands[:, -1, :dof].numpy())
            eef_end = self.chain.fk(q_end).tcp[:, :3, 3]  # forward kinematics of each candidate's end pose
            prop_end = torch.from_numpy(np.stack([
                build_proprio(self.stats, self.wcfg, self.emb_name, qe, pe, 1.0 - float(cands[k, -1, -1]))[0]
                for k, (qe, pe) in enumerate(zip(q_end, eef_end))]))
            mm, ll = mask.expand(n, -1), self.lang.expand(n, -1)
            g = torch.stack([torch.sigmoid(self.model.value(z, prop_end, mm, ll, ee)) for z in z_end])  # (K, N)
            score = g.mean(0)
            unc = g.std(0) if g.shape[0] > 1 else torch.zeros(n)
            score = score - self.lambda_u * unc
            k = int(torch.argmax(score))
            if float(score[k] - score[0]) <= self.margin:
                k = 0
            if self.random_select:
                k = int(self.rng.integers(n))
            chosen = cands[k]
            self.last_info = {"scores": score.numpy(), "chosen": k, "uncertainty": unc.numpy()}
        actions = self._to_actions(chosen.numpy(), obs["q"])
        return actions[: self.n_exec]
