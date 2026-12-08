# UniWAM

**Embodiment-conditioned vision-language-action and predictive world-action models for two robots with different action spaces.**

UniWAM trains one policy for a Franka Panda (7 joints + gripper, 8-D actions) and a UR5e with a
Robotiq 2F-85 (6 joints + gripper, 7-D actions) from camera images, proprioception and a language
instruction. A shared, embodiment-conditioned transformer feeds per-robot action heads and a
world-action branch that predicts the future visual latent state for a given action chunk; a
progress head on those predictions selects among candidate chunks. Data, simulator and the
evaluation harness come from the companion repository
[RoboBench](https://github.com/anisettisathvik/RoboBench).

Two tiers:

* **CPU tier (all results below).** Frozen ImageNet ResNet-18 tokens plus a small trainable
  pixel-keypoint pathway, a 0.56 M-parameter trainable model, trained and evaluated on 2 CPU
  cores. Every experiment of the plan except the VLM-backbone ones (E1, E3) and GPU profiling.
* **GPU tier (`scripts/gpu/`, ready to run).** The same data exported to LeRobot; SmolVLA with a
  frozen backbone + new action expert, pretrained-expert fine-tuning, LoRA, LoRA + full expert,
  full fine-tuning of a smaller backbone, an ACT baseline, closed-loop evaluation in the same
  harness, profiling, and the LIBERO reproduction of SmolVLA's published result. Needs an NVIDIA
  GPU and the Hugging Face Hub (`docs/gpu_runbook.md`); results are not in this README yet.

## Results (CPU tier)

Closed-loop success in the RoboBench harness on held-out test seeds: 50 episodes per robot on
the nominal suite and 30 on each perturbed suite (2,650 policy episodes in total), 95 % Wilson
intervals in brackets. Every policy sees the same episodes, so differences are paired (bootstrap
95 % interval of the difference, McNemar p). The scripted demonstrator, which reads the true
object poses, succeeds in every one of these episodes. Full tables:
[`results/cpu/tables.md`](results/cpu/tables.md); per-episode records: `results/cpu/episodes/`;
checkpoint and evaluation registry (RoboBench's format): `results/cpu/registry.jsonl`.

| Model | Training steps | Panda | UR5e |
|---|---|---|---|
| **UniWAM** (one model for both robots) | 12,000 | **0.90** [0.79, 0.96] | **0.86** [0.74, 0.93] |
| UniWAM | 4,000 | 0.56 [0.42, 0.69] | 0.48 [0.35, 0.61] |
| scripted demonstrator (privileged) | - | 1.00 [0.93, 1.00] | 1.00 [0.93, 1.00] |

![ablations](results/cpu/fig_ablations.png)

### Findings

* **Training budget matters most.** Tripling the optimisation steps (4,000 to 12,000 steps of
  batch 48, about 6 to 19 passes over the 30 k training windows) adds 34 points on the Panda and
  38 on the UR5e (both p < 0.001). The fixed-budget ablations (4,000 steps for every variant, as
  the plan asks) therefore compare under-trained models; E2 and E4 were repeated at 12,000 steps.
* **The auxiliary object-position loss is essential.** Without it, success falls to 0.14 on both
  robots (-0.42 and -0.34, p < 0.001), although the validation action loss barely moves (L1 0.258
  vs 0.249 on the Panda, normalised units): free-space motion dominates that loss, while success
  depends on centimetre-level grasp placement. The open-loop grasp-point error does show it
  (1.9 vs 1.3 cm, median, `results/cpu/offline.csv`).
* **E2 - frozen backbone + action branch from scratch.** Frozen ResNet-18 features alone
  (spatial-softmax keypoints on the frozen layer-3 maps instead of the trainable pixel pathway)
  match the full model on the Panda and trail it on the UR5e: at 4,000 steps 0.52 vs 0.56 (n.s.)
  and 0.22 vs 0.48 (-0.26 [-0.42, -0.10], p = 0.004); at 12,000 steps 0.86 vs 0.90 (n.s.) and
  0.74 vs 0.86 (-0.12 [-0.26, 0.00], p = 0.15). A frozen ImageNet backbone with a from-scratch
  action branch is enough for the Panda; the two 16 k-parameter pixel CNNs help the UR5e,
  clearly early in training and as a trend at 12,000 steps.
* **E4 - cross-embodiment training transfers positively.** In the same number of steps a model
  trained on Panda data alone sees twice as many Panda samples, yet reaches only 0.32 vs 0.56
  (4,000 steps; -0.24 [-0.40, -0.06], p = 0.017) and 0.62 vs 0.90 (12,000 steps; -0.28
  [-0.44, -0.10], p = 0.004). For the UR5e the 4,000-step difference is -0.06 (n.s.; the
  12,000-step UR5e-only run was dropped for time). The shared model also locates the cubes better
  on the Panda's own frames (auxiliary-head error 1.89 vs 2.20 cm at 4,000 steps, 1.45 vs 1.88 cm
  at 12,000): the other robot's episodes are extra views of the same scene for the shared visual
  pathway. No negative transfer appeared in any comparison.
* **E5 - separate heads beat one shared masked head on the Panda.** The masked 8-wide head
  loses 26 points on the Panda (0.30, p = 0.004) and 6 on the UR5e (0.42, n.s.).
* **E6 - the world-action branch does not change the policy; consistency hurts the UR5e.**
  Removing the branch (action-only) changes success by -0.06 (Panda) and +0.04 (UR5e), both
  n.s. Adding the consistency term (lambda_c = 0.5) leaves the Panda unchanged and costs 20
  points on the UR5e (0.28, p = 0.031).
* **E7 - the even mixture is best; quality weighting hurts.** At 4,000 steps, moving from 50/50 to
  75/25 lowers the Panda from 0.56 to 0.38 (-0.18, p = 0.035) and the UR5e from 0.48 to 0.16
  (-0.32, p < 0.001): more Panda data did not help the Panda. Quality weighting (D6; sampling
  weight proportional to quality^2, quality = success x min(1, L_25 / L) from the success flag and
  episode length only) gives 0.36 and 0.22 (-0.20, p = 0.021; -0.26, p = 0.015). It concentrates
  training on the shortest, cleanest demonstrations; the likely loss is the recovery behaviour in
  the noise-injected ones. D5 (25/75) was not trained. Figure: `results/cpu/fig_composition.png`.
* **E8 - predictive selection does not help (negative result).** Settings were chosen on
  validation seeds (`results/cpu/tuning/`). With the first perturbation scale tried (sigma = 0.6)
  success collapses (test: 0.02 Panda, 0.06 UR5e), and a random choice among the same candidates
  also scores 0 of 16 on validation: the perturbed chunks themselves are harmful. At the chosen
  scale (sigma = 0.1) selection is within noise of direct execution (0.48 vs 0.56; 0.48 vs 0.48)
  and no better than a random choice among the same candidates (0.44; 0.46). With the 3-head
  ensemble the uncertainty penalty (lambda_u = 1) does not change this (-0.10 and -0.08 against
  direct execution, n.s.; -0.07 and 0.00 on out-of-distribution positions). The progress head,
  trained only on successful demonstrations, ranks candidate chunks no better than chance; a
  ranking signal needs failures in its training data (on-policy rollouts or perturbed
  demonstrations).
* **E9 - unseen conditions.** Object positions outside the training range are the hardest case
  (12,000 steps: 0.23 Panda, 0.43 UR5e, against 0.90 and 0.86 nominal). Pushing the cube 4-6 cm
  during the approach costs 20 (Panda) and 26 (UR5e) points. Friction x 0.4, mass x 3 and
  0.01 rad joint noise cost the Panda at most 3 points; the UR5e loses 6 points with low friction
  and 23 with joint noise. Different suites use different episodes (30 each), so these are
  unpaired comparisons.
* **E10 - cost** (one CPU thread, idle machine, `results/cpu/profile.csv`). 0.60 M trainable
  parameters (trunk and heads 0.36 M, world-action branch 0.16 M, pixel pathway 0.04 M, progress
  head 0.04 M) on a frozen 11.2 M-parameter ResNet-18. A policy query takes 52 ms (frozen-only
  model: 44 ms), 41 ms of it the frozen encoder on two cameras; selection over 8 candidates adds
  3-7 ms. With one query per 0.4 s the policy uses about 13 % of one core in real time. A training
  step (batch 48) takes 259 ms (115 ms without the pixel pathway, 308 ms with the 3-head
  ensemble); peak memory 0.6 GB.

| Suite (episodes) | Panda, 4k steps | Panda, 12k steps | UR5e, 4k steps | UR5e, 12k steps |
|---|---|---|---|---|
| nominal (50) | 0.56 | 0.90 | 0.48 | 0.86 |
| ood_positions (30) | 0.13 | 0.23 | 0.27 | 0.43 |
| displacement (30) | 0.40 | 0.70 | 0.23 | 0.60 |
| low_friction (30) | 0.47 | 0.87 | 0.30 | 0.80 |
| heavy_cube (30) | 0.53 | 0.93 | 0.57 | 0.97 |
| sensor_noise (30) | 0.37 | 0.90 | 0.30 | 0.63 |

![robustness](results/cpu/fig_robustness.png)

### How the CPU model got here

The first version (frozen ResNet tokens with keypoints on the frozen layer-3 maps, dropout 0.1,
learning rate 3e-4, 3,000 steps, no auxiliary loss) moved towards the cubes but closed the
gripper 2.3 cm (Panda) and 2.4 cm (UR5e) from the demonstrated grasp point (median, held-out
episodes) and succeeded in 0 of 10 Panda and 1 of 10 UR5e episodes. Its training and validation
losses were equal, so it was under-fitting rather than over-fitting, and a linear probe showed
that the frozen features place the cubes only to about 3 cm (`results/cpu/probe.json`). Three
changes, made together, gave the models above: the auxiliary object-position loss (including the
instructed cube in the gripper frame), no dropout with a higher learning rate (dropout also
doubled the CPU step time), and the trainable pixel keypoints. The `no_aux` run isolates the
first and E2 the last. These early checks used 10-12 episodes and are not part of the result
tables.


## Model

```mermaid
flowchart LR
  A[agentview + wrist<br/>128 px] --> R[ResNet-18 ImageNet<br/>frozen]
  R --> T1[2 x 16 tokens<br/>layer 3+4, PCA 64]
  A --> C[small CNN, 96 px<br/>32 spatial-softmax keypoints<br/>trainable]
  L[instruction] --> TR
  S[joints padded to 7, TCP xyz,<br/>gripper + mask] --> TR
  E[embodiment e_r] --> TR
  T1 --> TR[Embodiment-conditioned<br/>transformer]
  C --> TR
  TR --> X[aux: object positions<br/>training only]
  TR --> HP[Panda head 16 x 8]
  TR --> HU[UR5e head 16 x 7]
  TR --> W[World-action branch<br/>action chunk -> future tokens +0.8 s]
  W --> G[Progress head]
  G --> SEL[Select among<br/>candidate chunks]
```

Details, losses and the selection rule: [`docs/method.md`](docs/method.md).

## Experiment map

| ID | Experiment | Where |
|---|---|---|
| E1 | Reproduce an existing VLA baseline (SmolVLA on LIBERO) | GPU kit |
| E2 | Action branch trained from scratch on a frozen backbone | CPU: `shared_sep` vs `frozen_only` (4k and 12k steps) |
| E3 | Frozen backbone vs LoRA vs full fine-tuning | GPU kit (SmolVLA variants) |
| E4 | Single-embodiment vs cross-embodiment training | CPU: `single_*` vs `shared_sep` (4k; Panda also 12k) |
| E5 | Separate vs shared (masked) action heads | CPU: `shared_sep` vs `shared_masked` |
| E6 | Action-only vs joint visual-action prediction (+ consistency) | CPU: `action_only`, `shared_sep`, `wam_consistency` |
| E7 | Dataset composition D1-D6 at a fixed step budget | CPU: `single_*`, `mix_*`, `shared_sep` (D5 not trained) |
| E8 | Direct action vs predictive selection (+ uncertainty) | CPU: `shared_sep`, `wam_ensemble3` |
| E9 | Unseen initial conditions and perturbations | CPU: RoboBench suites |
| E10 | Model size, latency, memory | CPU `scripts/profile_cpu.py`; GPU `profile_vla.py` |

## Quick start (CPU tier)

```bash
pip install -e ../RoboBench -e ".[dev]"        # RoboBench first (data, simulator, harness)
export MUJOCO_GL=egl
python scripts/download_weights.py              # ResNet-18 ImageNet weights (timm release, checksum-verified)
python ../RoboBench/scripts/generate_dataset.py --out ../RoboBench/data/tabletop_v1 --episodes 400 --workers 2
python scripts/build_features.py --data ../RoboBench/data/tabletop_v1 --out data/features_v1
python scripts/build_layer3.py  --data ../RoboBench/data/tabletop_v1 --out data/features_v1 --fit-only
python scripts/build_layer3.py  --data ../RoboBench/data/tabletop_v1 --out data/features_v1
python scripts/build_pixels.py  --data ../RoboBench/data/tabletop_v1 --out data/features_v1
python scripts/run_experiments.py train --workers 2   # 14 runs, ~4.5 CPU-core hours
python scripts/run_experiments.py eval  --workers 2   # 67 jobs in the RoboBench harness, ~2 CPU-core hours
python scripts/tune_selection.py --round round1 --episodes 16 --seed0 900000   # E8 settings, validation seeds
python scripts/offline_metrics.py                     # open-loop errors on held-out episodes
python scripts/probe_features.py                      # linear probe of the frozen features
python scripts/analyze.py                             # results/cpu/tables.md + figures
python scripts/profile_cpu.py --runs runs/shared_sep_s0 runs/frozen_only_s0 runs/wam_ensemble3_s0 runs/action_only_s0 --out results/cpu/profile.csv
pytest                                                # 9 tests
```

The trained checkpoints are in `runs/*/model.pt` (with the PCA files in `data/features_v1/`), so
the evaluation can be re-run without retraining.

## GPU tier

`docs/gpu_runbook.md`: one script (`scripts/gpu/run_gpu_suite.py`) exports the data to LeRobot,
trains six variants with `lerobot-train` (LeRobot 0.7.0), evaluates them in the RoboBench
harness on the same seeds as the CPU tier, profiles memory and latency, and runs SmolVLA's LIBERO
evaluation. Tested end to end in the sandbox on CPU with an ACT policy (SmolVLA weights need the
Hugging Face Hub); a `--smoke` mode checks the SmolVLA-specific options in 10-20 minutes.

## Repository layout

```
src/uniwam/
  data/features.py   frozen ResNet-18 tokens, layer-3 maps, PCA, pixel cache
  data/windows.py    training windows, per-embodiment normalisation, auxiliary targets,
                     mixtures, quality scores
  models/resnet.py   ResNet-18 (timm/torchvision names) + LoRA conv adapters
  models/uniwam.py   trunk, per-robot / shared heads, pixel and layer-3 keypoints,
                     world-action branch (ensemble option), progress head
  train.py           losses, augmentation, training loop, checkpoints
  policy.py          closed-loop policy for RoboBench: direct and predictive selection
scripts/             feature caching, experiment matrix, selection tuning, offline metrics, probe,
                     analysis, profiling
scripts/gpu/         LeRobot export, SmolVLA / ACT variants, evaluation, profiling, LIBERO
docs/                method.md, gpu_runbook.md
runs/                per-run checkpoint, data statistics and training curves (meta.json)
results/cpu/         per-episode CSVs, tables.md, figures
```

## Limitations

* Simulation only, one task family (two-cube pick-and-place) with scripted demonstrations and a
  two-word language space (the cube colour). Nothing here shows transfer to real robots or to
  richer instructions.
* 50 test episodes per robot: differences below about 15 points are within noise. Each ablation
  has one training seed (a second seed of the main model was dropped to fit the CPU budget), so
  seed-to-seed variation is not measured.
* The fixed-budget ablations (4,000 steps) compare under-trained models; only E2 and E4 (Panda)
  were repeated at 12,000 steps, and the E5-E8 conclusions may change with longer training.
* The auxiliary loss uses object positions from the simulator log at training time (never at test
  time). A real dataset would need labels or a detector for it.
* The CPU tier uses a frozen ResNet-18, not a vision-language backbone. E1, E3 and GPU profiling
  are in the GPU kit and have not been run yet.
* The progress head is trained on demonstrations only (626 of the 629 training episodes
  succeed), so it never sees what a failing chunk looks like - the likely reason it cannot rank
  candidates in E8.
* Latencies recorded during the evaluation runs were measured with several jobs sharing two CPU
  cores and are left out of the tables; E10 uses `scripts/profile_cpu.py` on an idle machine.

## References

Checked against OpenAlex / arXiv.

* Shukor et al. (2025). SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics. arXiv:2506.01844
* Kim et al. (2024). OpenVLA: An Open-Source Vision-Language-Action Model. CoRL. arXiv:2406.09246
* Octo Model Team: Ghosh, Walke, Pertsch et al. (2024). Octo: An Open-Source Generalist Robot Policy. RSS. doi:10.15607/RSS.2024.XX.090
* Black et al. (2025). pi0: A Vision-Language-Action Flow Model for General Robot Control. RSS. doi:10.15607/RSS.2025.XXI.010
* Zhou, Pan, LeCun, Pinto (2025). DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning. ICML. arXiv:2411.04983
* Assran et al. (2025). V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning. arXiv:2506.09985
* Ye et al. (2026). World Action Models are Zero-shot Policies (DreamZero). arXiv:2602.15922
* Hansen, Su, Wang (2024). TD-MPC2: Scalable, Robust World Models for Continuous Control. ICLR. arXiv:2310.16828
* Zhao, Kumar, Levine, Finn (2023). Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (ACT). RSS. doi:10.15607/RSS.2023.XIX.016
* Wang, Chen, Zhao, He (2024). Scaling Proprioceptive-Visual Learning with Heterogeneous Pre-trained Transformers (HPT). NeurIPS. doi:10.52202/079017-3952
* Doshi, Walke, Mees, Dasari, Levine (2024). Scaling Cross-Embodied Learning: One Policy for Manipulation, Navigation, Locomotion and Aviation (CrossFormer). CoRL. arXiv:2408.11812
* Hu et al. (2022). LoRA: Low-Rank Adaptation of Large Language Models. ICLR. arXiv:2106.09685
* He, Zhang, Ren, Sun (2016). Deep Residual Learning for Image Recognition. CVPR. doi:10.1109/CVPR.2016.90
* Wightman, Touvron, Jegou (2021). ResNet strikes back: An improved training procedure in timm. arXiv:2110.00476
* Levine, Finn, Darrell, Abbeel (2016). End-to-End Training of Deep Visuomotor Policies. JMLR. arXiv:1504.00702
* Kostrikov, Yarats, Fergus (2021). Image Augmentation Is All You Need: Regularizing Deep Reinforcement Learning from Pixels. ICLR.
* Mandlekar et al. (2021). What Matters in Learning from Offline Human Demonstrations for Robot Manipulation. CoRL. arXiv:2108.03298
* Lakshminarayanan, Pritzel, Blundell (2017). Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles. NeurIPS. arXiv:1612.01474
* Liu et al. (2023). LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning. NeurIPS Datasets and Benchmarks. doi:10.52202/075280-1939
* Cadene et al. (2024). LeRobot. https://github.com/huggingface/lerobot

## License

MIT (see `LICENSE`). Third-party weights and models: `THIRD_PARTY.md`.
