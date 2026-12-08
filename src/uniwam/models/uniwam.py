"""UniWAM model: embodiment-conditioned transformer trunk, action heads, world-action branch, progress head.

    tokens = [embodiment e_r | proprio s_t | instruction l | camera tokens | aux query | action queries]
    h      = F_theta(tokens)          shared trunk
    A_hat  = g_r(h_action)            per-embodiment head, or one shared head with masked dimensions
    Z_hat  = V_phi(h, A, e_r)         world-action branch: future agentview tokens for an action chunk
    G      = value(Z, s, l, e_r)      task progress
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    d_model: int = 96
    n_heads: int = 4
    n_layers: int = 3
    ff_mult: int = 4
    dropout: float = 0.0
    feat_dim: int = 64
    n_cams: int = 2
    n_tokens: int = 16
    vocab_size: int = 16
    lang_len: int = 12
    proprio_dim: int = 11  # joints padded to 7 + TCP xyz + gripper opening
    action_dim: int = 8  # padded (max joints + gripper)
    keypoints: int = 0  # spatial-softmax keypoints per camera on frozen layer-3 maps (0 = off)
    l3_dim: int = 32
    pixel_kp: int = 32  # trainable pixel-CNN keypoints per camera (0 = off)
    pixel_channels: tuple[int, int] = (16, 32)
    aux_dim: int = 15  # auxiliary object-position head (0 = off)
    chunk: int = 16
    n_action_tokens: int = 4
    native_dims: tuple[int, ...] = (8, 7)  # per embodiment, in registry order of training
    head: str = "separate"  # "separate" | "shared"
    wam: bool = True
    wam_layers: int = 1
    n_future: int = 1
    n_visual_heads: int = 1
    value_d: int = 64
    value_layers: int = 1

    @property
    def n_embodiments(self) -> int:
        return len(self.native_dims)

    @property
    def steps_per_token(self) -> int:
        return self.chunk // self.n_action_tokens


def _encoder(d: int, heads: int, layers: int, ff: int, dropout: float) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(d, heads, ff * d, dropout, batch_first=True, norm_first=True, activation="gelu")
    return nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)


class ValueNet(nn.Module):
    """Task progress G(Z, s, l, e) in [0, 1] from agentview tokens, proprio, instruction, embodiment."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.value_d
        self.vis = nn.Linear(cfg.feat_dim, d)
        self.pos = nn.Parameter(torch.zeros(1, cfg.n_tokens, d))
        self.lang = nn.Embedding(cfg.vocab_size, d, padding_idx=0)
        self.lang_pos = nn.Parameter(torch.zeros(1, cfg.lang_len, d))
        self.prop = nn.Linear(cfg.proprio_dim * 2, d)
        self.emb = nn.Embedding(cfg.n_embodiments, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.enc = _encoder(d, 4, cfg.value_layers, 2, cfg.dropout)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        nn.init.normal_(self.pos, std=0.02)
        nn.init.normal_(self.lang_pos, std=0.02)

    def forward(self, z: torch.Tensor, proprio: torch.Tensor, pmask: torch.Tensor, lang: torch.Tensor,
                emb: torch.Tensor) -> torch.Tensor:
        b = z.shape[0]
        x = torch.cat([self.cls.expand(b, -1, -1), self.emb(emb)[:, None], self.prop(torch.cat([proprio, pmask], -1))[:, None],
                       self.lang(lang) + self.lang_pos, self.vis(z) + self.pos], 1)
        pad = torch.cat([torch.zeros(b, 3, dtype=torch.bool, device=z.device), lang == 0,
                         torch.zeros(b, z.shape[1], dtype=torch.bool, device=z.device)], 1)
        return self.out(self.enc(x, src_key_padding_mask=pad)[:, 0]).squeeze(-1)  # logit


class SpatialSoftmax(nn.Module):
    """Learned keypoints on a feature map: 1x1 conv to K channels, softmax over positions,
    expected (x, y) in [-1, 1] plus a presence score (log-sum-exp of the logits) per keypoint."""

    def __init__(self, c_in: int, k: int):
        super().__init__()
        self.conv = nn.Conv2d(c_in, k, 1)
        self.log_temp = nn.Parameter(torch.zeros(()))

    def forward(self, m: torch.Tensor) -> torch.Tensor:  # m: (B, h, w, C)
        b, h, w, _ = m.shape
        logits = self.conv(m.permute(0, 3, 1, 2)).flatten(2) / torch.exp(self.log_temp)  # (B, K, h*w)
        att = torch.softmax(logits, -1)
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, h, device=m.device), torch.linspace(-1, 1, w, device=m.device),
                                indexing="ij")
        x = (att * xs.reshape(1, 1, -1)).sum(-1)
        y = (att * ys.reshape(1, 1, -1)).sum(-1)
        pres = torch.logsumexp(logits, -1) - math.log(h * w)
        return torch.stack([x, y, pres], -1).flatten(1)  # (B, 3K)


class PixelKeypoints(nn.Module):
    """Small CNN on raw pixels followed by a spatial softmax."""

    def __init__(self, k: int, channels: tuple[int, int] = (16, 32)):
        super().__init__()
        c1, c2 = channels
        self.net = nn.Sequential(
            nn.Conv2d(3, c1, 5, 2, 2), nn.GroupNorm(4, c1), nn.ReLU(),
            nn.Conv2d(c1, c2, 3, 2, 1), nn.GroupNorm(8, c2), nn.ReLU(),
            nn.Conv2d(c2, c2, 3, 1, 1), nn.GroupNorm(8, c2), nn.ReLU())
        self.ss = SpatialSoftmax(c2, k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, 3, H, W) uint8 or float in [0, 255]
        f = self.net(x.float() / 255.0 - 0.5)
        return self.ss(f.permute(0, 2, 3, 1))  # (B, 3K)


def random_shift(x: torch.Tensor, pad: int = 4) -> torch.Tensor:
    """Random-shift augmentation: replicate-pad by ``pad`` pixels and crop back at a random offset."""
    n, c, h, w = x.shape
    xp = F.pad(x.float(), (pad, pad, pad, pad), mode="replicate")
    ox = torch.randint(0, 2 * pad + 1, (n,)).tolist()
    oy = torch.randint(0, 2 * pad + 1, (n,)).tolist()
    return torch.stack([xp[i, :, oy[i] : oy[i] + h, ox[i] : ox[i] + w] for i in range(n)])


class UniWAM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.vis_proj = nn.Linear(cfg.feat_dim, d)
        self.cam_emb = nn.Parameter(torch.zeros(cfg.n_cams, 1, d))
        self.pos_emb = nn.Parameter(torch.zeros(1, cfg.n_tokens, d))
        self.lang_emb = nn.Embedding(cfg.vocab_size, d, padding_idx=0)
        self.lang_pos = nn.Parameter(torch.zeros(1, cfg.lang_len, d))
        self.prop_proj = nn.Linear(cfg.proprio_dim * 2, d)
        self.emb_table = nn.Embedding(cfg.n_embodiments, d)
        self.act_queries = nn.Parameter(torch.zeros(1, cfg.n_action_tokens, d))
        self.type_emb = nn.Parameter(torch.zeros(5, 1, d))
        if cfg.keypoints:
            self.kp = nn.ModuleList([SpatialSoftmax(cfg.l3_dim, cfg.keypoints) for _ in range(cfg.n_cams)])
            self.kp_proj = nn.Linear(3 * cfg.keypoints, d)
        if cfg.pixel_kp:
            self.pix_kp = nn.ModuleList([PixelKeypoints(cfg.pixel_kp, tuple(cfg.pixel_channels)) for _ in range(cfg.n_cams)])
            self.pix_proj = nn.Linear(3 * cfg.pixel_kp, d)
        if cfg.aux_dim:
            self.aux_query = nn.Parameter(torch.zeros(1, 1, d))
            self.aux_head = nn.Linear(d, cfg.aux_dim)
            nn.init.normal_(self.aux_query, std=0.02)
        self.trunk = _encoder(d, cfg.n_heads, cfg.n_layers, cfg.ff_mult, cfg.dropout)
        self.trunk_norm = nn.LayerNorm(d)
        k = cfg.steps_per_token
        if cfg.head == "separate":
            self.heads = nn.ModuleList([nn.Linear(d, k * nd) for nd in cfg.native_dims])
        elif cfg.head == "shared":
            self.head = nn.Linear(d, k * cfg.action_dim)
        else:
            raise ValueError(cfg.head)
        if cfg.wam:
            self.act_in = nn.Linear(k * cfg.action_dim, d)
            self.fut_queries = nn.Parameter(torch.zeros(1, cfg.n_future * cfg.n_tokens, d))
            self.branches = nn.ModuleList()
            self.branch_out = nn.ModuleList()
            for _ in range(cfg.n_visual_heads):
                layer = nn.TransformerDecoderLayer(d, cfg.n_heads, cfg.ff_mult * d, cfg.dropout, batch_first=True,
                                                   norm_first=True, activation="gelu")
                self.branches.append(nn.TransformerDecoder(layer, cfg.wam_layers))
                out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, cfg.feat_dim))
                nn.init.zeros_(out[1].weight)
                nn.init.zeros_(out[1].bias)
                self.branch_out.append(out)
        self.value = ValueNet(cfg)
        for p in (self.cam_emb, self.pos_emb, self.lang_pos, self.act_queries, self.type_emb):
            nn.init.normal_(p, std=0.02)
        if cfg.wam:
            nn.init.normal_(self.fut_queries, std=0.02)

    # ------------------------------------------------------------------ trunk + action branch
    def encode(self, vis: torch.Tensor, lang: torch.Tensor, proprio: torch.Tensor, pmask: torch.Tensor,
               emb: torch.Tensor, l3: torch.Tensor | None = None, pix: torch.Tensor | None = None
               ) -> tuple[torch.Tensor, torch.Tensor]:
        """pix: (B, cams, 3, H, W) camera frames for the trainable keypoint encoder (augmented by the caller)."""
        cfg = self.cfg
        b = vis.shape[0]
        cam = self.cam_emb[None, :, 0][:, :, None]
        v = self.vis_proj(vis) + cam + self.pos_emb[:, None]  # (B, C, N, d)
        if cfg.keypoints:
            kp = torch.stack([self.kp_proj(m(l3[:, c])) for c, m in enumerate(self.kp)], 1)  # (B, C, d)
            v = torch.cat([v, kp[:, :, None] + cam], 2)
        if cfg.pixel_kp:
            pk = torch.stack([self.pix_proj(m(pix[:, c])) for c, m in enumerate(self.pix_kp)], 1)  # (B, C, d)
            v = torch.cat([v, pk[:, :, None] + cam], 2)
        v = v.reshape(b, -1, cfg.d_model)
        e = self.emb_table(emb)
        tok = [e[:, None] + self.type_emb[0], self.prop_proj(torch.cat([proprio, pmask], -1))[:, None] + self.type_emb[1],
               self.lang_emb(lang) + self.lang_pos + self.type_emb[2], v + self.type_emb[3]]
        if cfg.aux_dim:
            tok.append(self.aux_query.expand(b, -1, -1))
        tok.append(self.act_queries.expand(b, -1, -1) + e[:, None] + self.type_emb[4])
        x = torch.cat(tok, 1)
        n_rest = x.shape[1] - 2 - lang.shape[1]
        pad = torch.cat([torch.zeros(b, 2, dtype=torch.bool, device=vis.device), lang == 0,
                         torch.zeros(b, n_rest, dtype=torch.bool, device=vis.device)], 1)
        h = self.trunk_norm(self.trunk(x, src_key_padding_mask=pad))
        return h, pad

    def aux(self, h: torch.Tensor) -> torch.Tensor:
        """Auxiliary object positions (normalised; see ``windows.aux_target``)."""
        return self.aux_head(h[:, -self.cfg.n_action_tokens - 1])

    def actions(self, h: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        """(B, chunk, action_dim) in the padded, normalised action space (gripper channel = logit)."""
        cfg = self.cfg
        a_tok = h[:, -cfg.n_action_tokens :]
        b = h.shape[0]
        if cfg.head == "shared":
            return self.head(a_tok).reshape(b, cfg.chunk, cfg.action_dim)
        out = h.new_zeros(b, cfg.chunk, cfg.action_dim)
        for r, (head, nd) in enumerate(zip(self.heads, cfg.native_dims)):
            sel = emb == r
            if not torch.any(sel):
                continue
            y = head(a_tok[sel]).reshape(-1, cfg.chunk, nd)
            out[sel, :, : nd - 1] = y[..., : nd - 1]  # joints
            out[sel, :, -1] = y[..., -1]  # gripper always in the last slot
        return out

    # ------------------------------------------------------------------ world-action branch
    def predict_future(self, h: torch.Tensor, pad: torch.Tensor, act: torch.Tensor, emb: torch.Tensor,
                       z_now: torch.Tensor) -> torch.Tensor:
        """Future agentview tokens for an action chunk: (K heads, B, F, N, D).

        act: (B, chunk, action_dim) normalised joints + gripper command in [0, 1]."""
        cfg = self.cfg
        b = act.shape[0]
        a_tok = self.act_in(act.reshape(b, cfg.n_action_tokens, -1)) + self.emb_table(emb)[:, None]
        tgt = torch.cat([self.fut_queries.expand(b, -1, -1), a_tok], 1)
        n = cfg.n_future * cfg.n_tokens
        outs = []
        for dec, proj in zip(self.branches, self.branch_out):
            y = proj(dec(tgt, h, memory_key_padding_mask=pad)[:, :n])
            outs.append(z_now[:, None] + y.reshape(b, cfg.n_future, cfg.n_tokens, cfg.feat_dim))
        return torch.stack(outs)

    @staticmethod
    def wam_action_input(pred: torch.Tensor) -> torch.Tensor:
        """Turn a predicted chunk (gripper logit) into the world-action input format (gripper in [0, 1])."""
        return torch.cat([pred[..., :-1], torch.sigmoid(pred[..., -1:])], -1)

    def num_params(self, part: str | None = None) -> int:
        mods = {"trunk": [self.trunk, self.vis_proj, self.lang_emb, self.prop_proj, self.emb_table],
                "value": [self.value]}
        if part is None:
            return sum(p.numel() for p in self.parameters())
        return sum(p.numel() for m in mods[part] for p in m.parameters())


def action_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Masked L1 on normalised joint offsets + BCE on the gripper command."""
    jm = mask[:, None, :-1]
    l1 = (torch.abs(pred[..., :-1] - target[..., :-1]) * jm).sum() / jm.expand_as(pred[..., :-1]).sum().clamp(min=1)
    bce = F.binary_cross_entropy_with_logits(pred[..., -1], target[..., -1])
    return l1 + 0.1 * bce
