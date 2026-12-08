import numpy as np
import pytest
import torch

from uniwam.data.windows import EMBODIMENTS, Windows, mixture_weights, quality_scores, swap_colour
from uniwam.models.resnet import ResNet18
from uniwam.models.uniwam import ModelConfig, UniWAM, action_loss, random_shift
from uniwam.train import TrainConfig, compute_losses, load_checkpoint, train


def batch_of(win, n=8):
    items = [win[i] for i in range(min(n, len(win)))]
    return {k: torch.stack([it[k] for it in items]) for k in items[0]}


def test_windows_shapes_masks_and_normalisation(tiny_setup):
    s = tiny_setup
    stats = s["store"].compute_stats()
    win = Windows(s["store"], stats, s["vocab"], s["cfg"])
    b = batch_of(win, len(win))
    assert b["vis"].shape[1:] == (2, 16, 16) and b["act"].shape[1:] == (16, 8)
    assert b["l3"].shape[1:] == (2, 4, 4, 8) and b["proprio"].shape[1:] == (11,)  # 64 px images -> 4 x 4 layer-3 maps
    ur = b["emb"] == EMBODIMENTS.index("ur5e")
    assert torch.all(b["act_mask"][ur, 6] == 0) and torch.all(b["act_mask"][~ur, 6] == 1)
    assert torch.all(b["prop_mask"][ur, 6] == 0) and torch.all(b["prop_mask"][:, 7:] == 1)
    assert torch.all(b["act"][ur, :, 6] == 0)  # padded joint stays zero
    assert set(torch.unique(b["act"][..., -1]).tolist()) <= {0.0, 1.0}
    assert torch.all((b["value"] >= 0) & (b["value"] <= 1))
    assert swap_colour("put the red cube") == "put the blue cube"
    assert b["pix"].shape[1:] == (2, 3, 96, 96) and b["pix"].dtype == torch.uint8
    # the auxiliary target denormalises to the logged world positions of the cubes and the plate
    it = win.store.items[0]
    aux = stats.denorm_aux(win[0]["aux"].numpy())
    assert np.allclose(aux[:3], it["objects"][0, 0, :3], atol=1e-5) and np.allclose(aux[6:9], it["plate"][0], atol=1e-5)
    from robobench.sim.rotations import quat_to_mat

    from uniwam.data.windows import rel_from_aux
    tgt = 0 if it["meta"]["target"] == "red_cube" else 1
    rel = quat_to_mat(it["eef_quat"][0].astype(float)).T @ (it["objects"][0, tgt, :3] - it["eef"][0])
    assert np.allclose(rel_from_aux(aux[9:12]), rel, atol=1e-4)  # instructed cube in the gripper frame


def test_random_shift_is_a_translation():
    x = torch.arange(2 * 3 * 8 * 8, dtype=torch.float32).reshape(2, 3, 8, 8)
    assert torch.equal(random_shift(x, pad=0), x)
    y = random_shift(x, pad=2)
    assert y.shape == x.shape
    xp = torch.nn.functional.pad(x, (2, 2, 2, 2), mode="replicate")
    for i in range(2):  # every output is some 8 x 8 window of the padded input
        assert any(torch.equal(y[i], xp[i, :, a : a + 8, c : c + 8]) for a in range(5) for c in range(5))


def test_mixture_weights_realise_requested_shares(tiny_setup):
    s = tiny_setup
    win = Windows(s["store"], s["store"].compute_stats(), s["vocab"], s["cfg"])
    embs = np.array([win.embodiment_of(j) for j in range(len(win))])
    for mix in ({"franka_panda": 1.0}, {"franka_panda": 0.75, "ur5e": 0.25}):
        w = mixture_weights(win, mix)
        for e, f in mix.items():
            assert abs(w[embs == e].sum() - f) < 1e-9
    q = quality_scores(win.store)
    assert np.all((q >= 0) & (q <= 1))


@pytest.mark.parametrize("head,pixels", [("separate", True), ("shared", True), ("separate", False)])
def test_model_forward_shapes_and_heads(tiny_setup, head, pixels):
    s = tiny_setup
    win = Windows(s["store"], s["store"].compute_stats(), s["vocab"], s["cfg"])
    b = batch_of(win)
    # pixels=False: layer-3 keypoints instead of the pixel encoder
    mc = ModelConfig(feat_dim=16, vocab_size=len(s["vocab"]), head=head, n_visual_heads=2, d_model=32, value_d=32, l3_dim=8,
                     pixel_kp=16 if pixels else 0, keypoints=0 if pixels else 8)
    m = UniWAM(mc)
    h, pad = m.encode(b["vis"], b["lang"], b["proprio"], b["prop_mask"], b["emb"], b["l3"], b["pix"] if pixels else None)
    assert m.aux(h).shape == (len(b["emb"]), 15)
    a = m.actions(h, b["emb"])
    assert a.shape == (len(b["emb"]), 16, 8)
    fut = m.predict_future(h, pad, b["act"], b["emb"], b["vis"][:, 0])
    assert fut.shape == (2, len(b["emb"]), mc.n_future, 16, 16)
    # zero-initialised output layer: the untrained world-action branch predicts "no change"
    assert torch.allclose(fut[0], b["vis"][:, 0][:, None].expand_as(fut[0]))
    loss = action_loss(a, b["act"], b["act_mask"])
    loss.backward()
    assert torch.isfinite(loss)


def test_training_reduces_loss_and_checkpoint_roundtrip(tiny_setup, tmp_path):
    s = tiny_setup
    stores = {"train": s["store"], "val": s["store"]}
    mc = ModelConfig(feat_dim=16, d_model=32, value_d=32, n_layers=1, wam_layers=1, l3_dim=8)
    tc = TrainConfig(name="t", steps=60, batch=16, lr=1e-3, warmup=5, val_every=60, val_batches=1)
    ckpt = train(tc, mc, stores, s["vocab"], s["cfg"], s["ds"], tmp_path / "run", str(s["feat"]), log=False)
    model, payload = load_checkpoint(ckpt)
    win = Windows(s["store"], s["store"].compute_stats(), s["vocab"], s["cfg"])
    b = batch_of(win, 32)
    with torch.no_grad():
        trained = compute_losses(model, b, tc)["action"]
        fresh = compute_losses(UniWAM(ModelConfig(**{**payload["model_cfg"], "native_dims": (8, 7)})), b, tc)["action"]
    assert trained < fresh


def test_lora_conv_starts_at_base_and_counts_params():
    net = ResNet18().eval()
    x = torch.randint(0, 255, (2, 64, 64, 3), dtype=torch.uint8)
    with torch.no_grad():
        y0 = net(x)
    n = net.add_lora(("layer4",), rank=4)
    with torch.no_grad():
        y1 = net(x)
    assert torch.allclose(y0, y1, atol=1e-6) and n > 0
    trainable = [p for p in net.parameters() if p.requires_grad]
    assert sum(p.numel() for p in trainable) >= n


def test_policy_closed_loop_direct_and_select(tiny_setup, tmp_path):
    from robobench.eval.harness import evaluate

    from uniwam.data.features import FrozenEncoder
    from uniwam.policy import UniWAMPolicy

    s = tiny_setup
    stores = {"train": s["store"], "val": s["store"]}
    mc = ModelConfig(feat_dim=16, d_model=32, value_d=32, n_layers=1, wam_layers=1, n_visual_heads=2, l3_dim=8)
    train(TrainConfig(steps=5, batch=8, val_every=5, val_batches=1), mc, stores, s["vocab"], s["cfg"], s["ds"],
          tmp_path / "run", str(s["feat"]), log=False)
    enc = FrozenEncoder(s["weights"])
    for mode in ("direct", "select"):
        pol = UniWAMPolicy(tmp_path / "run", enc, s["pca"], mode=mode, n_candidates=4, lambda_u=1.0, map_pca=s["map_pca"])
        df = evaluate(pol, "ur5e", "nominal", n_episodes=1, max_steps=24, image_size=64)
        assert df.steps.iloc[0] == 24 and df.queries.iloc[0] == 3
    assert set(pol.last_info) == {"scores", "chosen", "uncertainty"}
