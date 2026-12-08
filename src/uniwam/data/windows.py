"""Training windows from RoboBench episodes + cached visual tokens.

One sample = the observation at a camera frame (time t, control step s = 2 i) and its targets:
    vis        (2, 16, D)  agentview and wrist tokens at t
    lang       (L,)        instruction token ids
    proprio    (P,)        normalised joints (padded to max_joints), end-effector position, gripper opening
    prop_mask  (P,)        1 for proprio entries the embodiment has
    l3         (2, 8, 8, C) PCA-compressed ResNet layer-3 maps (optional frozen-feature keypoints)
    pix        (2, 3, 96, 96) uint8 camera frames (input of the trainable pixel keypoint encoder)
    emb        ()          embodiment index
    act        (H, A)      normalised joint offsets a_{s+k} - q_s (padded) + gripper command
    act_mask   (A,)        1 for dimensions the embodiment has
    fut        (F, 16, D)  agentview tokens at the future horizons (world-action targets)
    fut_valid  (F,)
    value      ()          discounted success gamma^(T_success - s) (0 for failed episodes)
    neg_lang   (L,)        instruction for the other cube (hindsight negative, label 0) ...
    neg_valid  ()          ... once the robot has visibly moved the instructed cube
    aux        (15,)       auxiliary targets: world xyz of the red cube, blue cube and plate, and the
                           instructed cube and the plate in the gripper (TCP) frame (asinh-compressed)
Normalisation statistics are computed per embodiment on the training split.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from robobench.data.dataset import Dataset
from robobench.data.episode import Episode
from robobench.registry import get_embodiment

from .features import CAMERAS, PCA, PIX_SIZE

EMBODIMENTS = ("franka_panda", "ur5e")


@dataclass
class WindowConfig:
    chunk: int = 16
    camera_every: int = 2  # control steps per camera frame
    future: tuple[int, ...] = (16,)  # control steps ahead (0.8 s)
    gamma: float = 0.98
    max_joints: int = 7
    commit_dist: float = 0.02  # m the target must have moved before a hindsight negative applies

    @property
    def action_dim(self) -> int:
        return self.max_joints + 1

    @property
    def proprio_dim(self) -> int:
        return self.max_joints + 4  # joints (padded) + TCP xyz + gripper opening


class Vocab:
    PAD, UNK = 0, 1

    def __init__(self, words: list[str]):
        self.words = ["<pad>", "<unk>", *sorted(set(words) - {"<pad>", "<unk>"})]
        self.index = {w: i for i, w in enumerate(self.words)}

    @classmethod
    def from_instructions(cls, instructions: list[str]) -> "Vocab":
        return cls([w for s in instructions for w in s.lower().split()])

    def encode(self, s: str, length: int = 12) -> np.ndarray:
        ids = [self.index.get(w, self.UNK) for w in s.lower().split()][:length]
        return np.array(ids + [self.PAD] * (length - len(ids)), dtype=np.int64)

    def __len__(self) -> int:
        return len(self.words)


def swap_colour(instruction: str) -> str:
    return instruction.replace("red", "@@").replace("blue", "red").replace("@@", "blue")


@dataclass
class Stats:
    """Per-embodiment normalisation (lists so they serialise to JSON)."""

    dq_mean: dict = field(default_factory=dict)
    dq_std: dict = field(default_factory=dict)
    q_mean: dict = field(default_factory=dict)
    q_std: dict = field(default_factory=dict)
    eef_mean: dict = field(default_factory=dict)
    eef_std: dict = field(default_factory=dict)
    aux_mean: list = field(default_factory=list)  # world frame, shared by all embodiments
    aux_std: list = field(default_factory=list)

    def norm_dq(self, emb: str, dq: np.ndarray) -> np.ndarray:
        return (dq - np.asarray(self.dq_mean[emb])) / np.asarray(self.dq_std[emb])

    def denorm_dq(self, emb: str, z: np.ndarray) -> np.ndarray:
        return z * np.asarray(self.dq_std[emb]) + np.asarray(self.dq_mean[emb])

    def norm_q(self, emb: str, q: np.ndarray) -> np.ndarray:
        return (q - np.asarray(self.q_mean[emb])) / np.asarray(self.q_std[emb])

    def norm_eef(self, emb: str, p: np.ndarray) -> np.ndarray:
        return (p - np.asarray(self.eef_mean[emb])) / np.asarray(self.eef_std[emb])

    def denorm_aux(self, z: np.ndarray) -> np.ndarray:
        return z * np.asarray(self.aux_std) + np.asarray(self.aux_mean)


def build_proprio(stats: "Stats", cfg: "WindowConfig", emb: str, q: np.ndarray, eef: np.ndarray,
                  opening: float) -> tuple[np.ndarray, np.ndarray]:
    """[normalised joints padded to max_joints | normalised TCP xyz | gripper opening] and its mask."""
    dof = len(q)
    prop = np.zeros(cfg.proprio_dim, np.float32)
    mask = np.zeros(cfg.proprio_dim, np.float32)
    prop[:dof] = stats.norm_q(emb, q)
    mask[:dof] = 1.0
    prop[cfg.max_joints : cfg.max_joints + 3] = stats.norm_eef(emb, eef)
    prop[-1] = opening
    mask[cfg.max_joints :] = 1.0
    return prop, mask


def _pad(x: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros(x.shape[:-1] + (n,), dtype=np.float32)
    out[..., : x.shape[-1]] = x
    return out


class EpisodeStore:
    """Low-dimensional episode data and PCA'd tokens held in memory."""

    def __init__(self, dataset_root: str | Path, feature_root: str | Path, entries: list[dict], pca: PCA,
                 cfg: WindowConfig):
        self.cfg = cfg
        ds = Dataset.open(dataset_root)
        self.items = []
        for e in entries:
            ep: Episode = ds.load(e, load_images=False)
            raw = np.load(Path(feature_root) / "raw" / f"{e['episode_id']}.npz")
            toks = {cam: pca(raw[cam]).astype(np.float16) for cam in CAMERAS}
            l3_path = Path(feature_root) / "l3" / f"{e['episode_id']}.npz"
            l3 = None
            if l3_path.exists():
                z = np.load(l3_path)
                l3 = {cam: z[cam] for cam in CAMERAS}
            pix_path = Path(feature_root) / f"pix{PIX_SIZE}" / f"{e['episode_id']}.npy"
            pix = np.load(pix_path, mmap_mode="r") if pix_path.exists() else None  # memory-mapped
            self.items.append({"entry": e, "meta": ep.meta, "q": ep.data["joint_pos"].astype(np.float32),
                               "eef": ep.data["eef_pos"].astype(np.float32), "l3": l3, "pix": pix,
                               "plate": ep.data["plate"].astype(np.float32),
                               "eef_quat": ep.data["eef_quat"].astype(np.float32),
                               "opening": ep.data["gripper_opening"].astype(np.float32),
                               "actions": ep.data["actions"].astype(np.float32),
                               "objects": ep.data["objects"].astype(np.float32), "tokens": toks})

    def compute_stats(self) -> Stats:
        st = Stats()
        for emb in EMBODIMENTS:
            dqs, qs, eefs = [], [], []
            for it in self.items:
                if it["meta"]["embodiment"] != emb:
                    continue
                dof = get_embodiment(emb).arm_dof
                q, a = it["q"], it["actions"]
                for s in range(0, len(q), self.cfg.camera_every):
                    idx = np.minimum(np.arange(s, s + self.cfg.chunk), len(a) - 1)
                    dqs.append(a[idx, :dof] - q[s])
                    qs.append(q[s])
                    eefs.append(it["eef"][s])
            if not dqs:
                continue
            dq = np.concatenate(dqs)
            q = np.stack(qs)
            st.dq_mean[emb] = dq.mean(0).tolist()
            st.dq_std[emb] = np.maximum(dq.std(0), 1e-3).tolist()
            st.q_mean[emb] = q.mean(0).tolist()
            st.q_std[emb] = np.maximum(q.std(0), 1e-3).tolist()
            ee = np.stack(eefs)
            st.eef_mean[emb] = ee.mean(0).tolist()
            st.eef_std[emb] = np.maximum(ee.std(0), 1e-3).tolist()
        aux = np.concatenate([aux_target(it) for it in self.items])
        st.aux_mean = aux.mean(0).tolist()
        st.aux_std = np.maximum(aux.std(0), 1e-3).tolist()
        return st


REL_SCALE = 0.02  # m


def aux_target(it: dict) -> np.ndarray:
    """(T, 15): world xyz of red cube, blue cube, plate | instructed cube and plate in the TCP frame
    (asinh-compressed). Assumes the robot base frame is the world frame."""
    from robobench.sim.rotations import quat_to_mat

    if "_aux" in it:
        return it["_aux"]
    T = len(it["objects"])
    obj = it["objects"][:, :2, :3].reshape(T, 6)
    plate = it["plate"].reshape(T, 3)
    tgt = 0 if it["meta"].get("target", "red_cube") == "red_cube" else 1
    R = np.stack([quat_to_mat(q.astype(np.float64)) for q in it["eef_quat"]])  # (T, 3, 3) TCP in world
    rel_cube = np.einsum("tji,tj->ti", R, it["objects"][:, tgt, :3] - it["eef"])
    rel_plate = np.einsum("tji,tj->ti", R, plate - it["eef"])
    rel = REL_SCALE * np.arcsinh(np.concatenate([rel_cube, rel_plate], 1) / REL_SCALE)
    it["_aux"] = np.concatenate([obj, plate, rel], 1).astype(np.float32)
    return it["_aux"]


def rel_from_aux(z: np.ndarray) -> np.ndarray:
    """Undo the asinh compression of the TCP-frame part of a (denormalised) aux vector."""
    return REL_SCALE * np.sinh(z / REL_SCALE)


class Windows(torch.utils.data.Dataset):
    def __init__(self, store: EpisodeStore, stats: Stats, vocab: Vocab, cfg: WindowConfig):
        self.store, self.stats, self.vocab, self.cfg = store, stats, vocab, cfg
        self.index = []  # (episode idx, frame idx)
        for k, it in enumerate(store.items):
            n_frames = len(it["tokens"]["agentview"])
            for i in range(n_frames):
                if i * cfg.camera_every < len(it["q"]):
                    self.index.append((k, i))
        self.episode_of = np.array([k for k, _ in self.index])

    def __len__(self) -> int:
        return len(self.index)

    def embodiment_of(self, j: int) -> str:
        return self.store.items[self.index[j][0]]["meta"]["embodiment"]

    def __getitem__(self, j: int) -> dict:
        cfg = self.cfg
        k, i = self.index[j]
        it = self.store.items[k]
        meta = it["meta"]
        emb = meta["embodiment"]
        dof = get_embodiment(emb).arm_dof
        s = i * cfg.camera_every
        q, a, T = it["q"], it["actions"], len(it["q"])
        vis = np.stack([it["tokens"][c][i] for c in CAMERAS]).astype(np.float32)
        idx = np.minimum(np.arange(s, s + cfg.chunk), T - 1)
        dq = self.stats.norm_dq(emb, a[idx, :dof] - q[s])
        act = np.zeros((cfg.chunk, cfg.action_dim), np.float32)
        act[:, :dof] = dq
        act[:, -1] = a[idx, dof]
        mask = np.zeros(cfg.action_dim, np.float32)
        mask[:dof] = 1.0
        mask[-1] = 1.0
        prop, pmask = build_proprio(self.stats, cfg, emb, q[s], it["eef"][s], float(it["opening"][s]))
        n_frames = len(it["tokens"]["agentview"])
        fut, valid = [], []
        for h in cfg.future:
            fi = i + h // cfg.camera_every
            valid.append(fi < n_frames)
            fut.append(it["tokens"]["agentview"][min(fi, n_frames - 1)])
        succ = meta.get("success_step")
        value = cfg.gamma ** max(succ - s, 0) if (meta["success"] and succ is not None) else 0.0
        tgt = 0 if meta.get("target", "red_cube") == "red_cube" else 1
        moved = np.linalg.norm(it["objects"][s, tgt, :3] - it["objects"][0, tgt, :3]) > cfg.commit_dist
        return {
            "vis": torch.from_numpy(vis),
            "lang": torch.from_numpy(self.vocab.encode(meta["instruction"])),
            "neg_lang": torch.from_numpy(self.vocab.encode(swap_colour(meta["instruction"]))),
            "neg_valid": torch.tensor(float(moved)),
            "proprio": torch.from_numpy(prop),
            "prop_mask": torch.from_numpy(pmask),
            "l3": torch.from_numpy(np.stack([it["l3"][c][i] for c in CAMERAS]).astype(np.float32)) if it["l3"] is not None
            else torch.zeros(len(CAMERAS), 1, 1, 1),
            "emb": torch.tensor(EMBODIMENTS.index(emb)),
            "act": torch.from_numpy(act),
            "act_mask": torch.from_numpy(mask),
            "fut": torch.from_numpy(np.stack(fut).astype(np.float32)),
            "fut_valid": torch.tensor(valid, dtype=torch.float32),
            "value": torch.tensor(float(value)),
            "pix": torch.from_numpy(np.ascontiguousarray(it["pix"][i].transpose(0, 3, 1, 2))) if it["pix"] is not None
            else torch.zeros(len(CAMERAS), 3, 1, 1, dtype=torch.uint8),
            "aux": torch.from_numpy(((aux_target(it)[s] - np.asarray(self.stats.aux_mean)) / np.asarray(self.stats.aux_std)
                                     ).astype(np.float32)) if self.stats.aux_mean else torch.zeros(15),
        }


def quality_scores(store: EpisodeStore) -> np.ndarray:
    """Demonstration quality in [0, 1]: success x min(1, L_25 / length), per embodiment."""
    out = np.zeros(len(store.items))
    for emb in EMBODIMENTS:
        ks = [k for k, it in enumerate(store.items) if it["meta"]["embodiment"] == emb]
        if not ks:
            continue
        lengths = np.array([store.items[k]["meta"]["num_steps"] for k in ks], float)
        ref = np.percentile(lengths, 25)
        for k, n in zip(ks, lengths):
            out[k] = float(store.items[k]["meta"]["success"]) * min(1.0, ref / n)
    return out


def mixture_weights(win: Windows, embodiment_mix: dict[str, float], quality_power: float = 0.0) -> np.ndarray:
    """Per-sample sampling weights realising an embodiment mixture (D1-D6) and, optionally,
    within-embodiment quality weighting (weight proportional to quality ** power)."""
    q = quality_scores(win.store)
    embs = np.array([win.embodiment_of(j) for j in range(len(win))])
    w = np.zeros(len(win))
    for emb, frac in embodiment_mix.items():
        sel = embs == emb
        if frac <= 0 or not np.any(sel):
            continue
        ww = q[win.episode_of[sel]] ** quality_power if quality_power > 0 else np.ones(sel.sum())
        ww = np.maximum(ww, 1e-6)
        w[sel] = frac * ww / ww.sum()
    return w / w.sum()


def save_meta(path: str | Path, cfg: WindowConfig, stats: Stats, vocab: Vocab) -> None:
    Path(path).write_text(json.dumps({"window": asdict(cfg), "stats": asdict(stats), "vocab": vocab.words}, indent=1))


def load_meta(path: str | Path) -> tuple[WindowConfig, Stats, Vocab]:
    d = json.loads(Path(path).read_text())
    w = d["window"]
    w["future"] = tuple(w["future"])
    vocab = Vocab([])
    vocab.words = d["vocab"]
    vocab.index = {x: i for i, x in enumerate(vocab.words)}
    return WindowConfig(**w), Stats(**d["stats"]), vocab
