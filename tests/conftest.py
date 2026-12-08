import os

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)


@pytest.fixture(scope="session")
def tiny_setup(tmp_path_factory):
    """Two episodes per robot, random-weight ResNet tokens, a fitted PCA and the window store."""
    from robobench.data.dataset import build_manifest
    from robobench.data.generate import GenConfig, generate

    from uniwam.data.features import CAMERAS, PCA, FrozenEncoder
    from uniwam.data.windows import EpisodeStore, Vocab, WindowConfig
    from uniwam.models.resnet import ResNet18

    root = tmp_path_factory.mktemp("ds")
    for emb in ("franka_panda", "ur5e"):
        generate(GenConfig(embodiment=emb, n_episodes=2, image_size=64), root, workers=1)
    man = build_manifest(root, "tiny", "0.0.1", fractions={"train": 1.0})
    feat = tmp_path_factory.mktemp("feat")
    torch.manual_seed(0)
    w = feat / "random_resnet18.pth"
    torch.save(ResNet18().state_dict(), w)
    enc = FrozenEncoder(str(w))
    (feat / "raw").mkdir()
    from robobench.data.dataset import Dataset

    ds = Dataset.open(root)
    toks = []
    for e in man["episodes"]:
        ep = ds.load(e)
        arrays = {}
        for c in CAMERAS:
            arrays[c] = enc.tokens(ep.cameras[c].frames())
            arrays[f"{c}_t"] = ep.cameras[c].timestamps
            toks.append(arrays[c])
        np.savez(feat / "raw" / f"{e['episode_id']}.npz", **arrays)
    pca = PCA.fit(np.concatenate(toks), 16)
    pca.save(feat / "pca.npz")
    from uniwam.data.features import extract_layer3

    ids = [e["episode_id"] for e in man["episodes"]]
    extract_layer3(root, feat, str(w), dim=8, episode_ids=ids, fit_ids=ids[:2], log_every=0)
    from uniwam.data.features import extract_pixels

    extract_pixels(root, feat, episode_ids=ids, log_every=0)
    cfg = WindowConfig()
    store = EpisodeStore(root, feat, ds.entries(), pca, cfg)
    vocab = Vocab.from_instructions([e["instruction"] for e in man["episodes"]])
    return {"root": root, "feat": feat, "weights": str(w), "pca": pca, "cfg": cfg, "store": store, "vocab": vocab, "ds": ds,
            "map_pca": feat / "pca_l3.npz"}
