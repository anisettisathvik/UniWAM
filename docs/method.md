# UniWAM method

## Problem

One policy for two robots whose action spaces differ: Franka Panda (7 joints + gripper = 8-D)
and UR5e with a Robotiq 2F-85 (6 joints + gripper = 7-D), both commanded with absolute
joint-position targets at 20 Hz. The task is language-conditioned pick-and-place
("put the {red|blue} cube on the green plate") from two RGB cameras (agentview + wrist, 128 px)
and proprioception. Data, simulator and evaluation come from RoboBench.

## Model (CPU tier, `src/uniwam/models/uniwam.py`)

```mermaid
flowchart LR
  subgraph frozen["Frozen, pretrained"]
    R[ResNet-18 ImageNet<br/>layer3 + layer4 tokens]
    P[PCA 768 -> 64]
  end
  subgraph pix["Trainable spatial pathway"]
    C[3-layer CNN, 96 px<br/>spatial softmax, 32 keypoints]
  end
  A[agentview] --> R
  W[wrist] --> R
  A --> C
  W --> C
  R --> P --> V[2 x 16 visual tokens]
  C --> K[2 keypoint tokens]
  L[instruction tokens] --> T
  S[joints padded to 7, TCP xyz,<br/>gripper + dimension mask] --> T
  E[embodiment embedding e_r] --> T
  V --> T[Embodiment-conditioned<br/>transformer trunk]
  K --> T
  Q[aux query + 4 action queries] --> T
  T --> X[aux head: object positions<br/>training only]
  T --> H1[Panda head: 16 x 8]
  T --> H2[UR5e head: 16 x 7]
  T --> WAM[World-action branch<br/>cross-attends to trunk,<br/>conditioned on an action chunk]
  WAM --> Z[future agentview tokens, +0.8 s]
  Z --> G[progress head G]
```

* **Frozen tokens.** Each camera frame becomes 16 tokens (4 x 4 grid). A token concatenates the
  ResNet-18 layer-3 map (stride 16, pooled to 4 x 4, 256 channels) and the layer-4 map
  (512 channels); a PCA fitted on training frames compresses the 768 channels to 64 standardised
  components. These tokens are also the latent space of the world-action branch.
* **Trainable pixel keypoints.** The frozen tokens are coarse for grasping: a linear probe on
  them locates the cubes to 2.8-3.3 cm (median, agentview, held-out episodes;
  `scripts/probe_features.py`), while a 4 cm cube in an 8-8.5 cm gripper opening leaves about
  2 cm of slack. Each camera therefore also gets a small CNN on the raw frame (96 px; 5x5/2,
  3x3/2, 3x3 convolutions with GroupNorm, 16k parameters) followed by a spatial softmax with 32
  learned keypoints, each reported as (x, y, presence); one token per camera. Training augments
  these frames with random shifts of up to 4 px (as in DrQ). Experiment E2 compares this with
  frozen features alone (keypoints on the frozen layer-3 maps instead).
* **Proprioception.** Joints normalised per embodiment and padded to 7, the TCP position, the
  gripper opening, and a mask that tells the model which slots exist.
* **Trunk.** A pre-LN transformer encoder (3 layers, d = 96, 4 heads, no dropout) over
  `[e_r | proprio | instruction | 2 x (16 + 1) visual tokens | aux query | 4 action queries]`.
  The embodiment embedding is a token of its own and is also added to the action queries.
* **Auxiliary object positions** (training only). A linear head on the aux query regresses the
  world positions of both cubes and the plate, and the instructed cube and the plate in the
  gripper (TCP) frame. The gripper-frame part is compressed with `s * asinh(x / s)`, s = 2 cm,
  so centimetre errors near the grasp weigh as much as decimetre errors far away. The targets come
  from the simulator log; they are never inputs, and the policy does not use them at test time.
  The instructed-cube target also forces the trunk to read the instruction.
* **Action branch** (`g_r`). Each action query decodes 4 of the 16 future steps (0.8 s).
  *Separate heads* give each robot its own linear head with its native width (8 or 7);
  the *shared masked head* is one 8-wide head whose missing dimension is masked in the loss.
  Targets are joint offsets from the current joints, `a_{t+k} - q_t`, normalised per robot,
  plus the binary gripper command. Loss: masked L1 + 0.1 BCE.
* **World-action branch** (`V_phi`). A transformer decoder whose queries are 16 future-token
  slots plus 4 tokens embedding a 16-step action chunk; it cross-attends to the trunk and
  predicts the agentview tokens 0.8 s ahead as a residual on the current tokens (output layer
  initialised to zero, i.e. "nothing changes"). Trained with teacher forcing on the
  demonstrated chunk (MSE against the frozen encoder's future tokens, as in DINO-WM). Because it
  reads the trunk, its loss also shapes the shared representation (experiment E6).
  Optional *consistency* term: feed the predicted chunk through `V_phi` and require the
  demonstrated future, which back-propagates the visual dynamics into the action branch.
  With `n_visual_heads > 1` the branch is an ensemble whose spread is an uncertainty signal.
* **Progress head** (`G`). A separate small transformer over agentview tokens,
  proprioception, instruction and embodiment predicting the discounted success
  `gamma^(T_success - t)` (gamma = 0.98 per 50 ms step). Hindsight negatives: once the robot has
  moved the instructed cube, the same state under the other colour's instruction is labelled 0,
  which forces `G` to read the instruction. `G` shares no weights with the policy, so it is
  trained only in the runs whose predictive selection uses it.

Size: 0.56 M trainable policy parameters (+ 0.04 M for `G`; ResNet-18: 11.2 M, frozen).

## Predictive action selection (`src/uniwam/policy.py`)

At every re-plan (every 8 steps = 0.4 s): the action branch proposes a chunk `A_0`; `N - 1`
smooth perturbations are added (an endpoint offset ramped in from zero plus a mid-chunk bump, in
normalised joint space; the gripper is not perturbed). For every candidate the world-action
branch predicts the agentview tokens at +0.8 s and `G` scores them with the candidate's final
joint configuration:

    A* = argmax_A  mean_k G(Z_hat_k(A), s(A), l, e_r)  -  lambda_u * std_k G(Z_hat_k(A), ...)

This is policy-prior sampling followed by one evaluation of a learned model and value, as in
sampling-based planners such as TD-MPC2's MPPI, without iterating. N = 8 candidates; the
perturbation scale (`cand_std`, in units of the per-joint standard deviation of the normalised
offsets) and an optional margin (keep `A_0` unless a candidate beats it by more than the margin)
were chosen on validation seeds (`scripts/tune_selection.py`, seeds 900000+), never on the test
seeds every reported comparison uses (100000+). A control picks one of the same candidates at
random instead of by `G`, which separates the value of the ranking from the effect of the
perturbations.

## Training

AdamW (lr 5e-4, weight decay 1e-4), 200 warm-up steps, cosine decay, batch 48, gradient
clipping at 1.0, one CPU thread per run. The ablations run 4,000 steps (about 6 passes over the
30 k training windows); the main model and the E2 / E4 repeats run 12,000 steps. Loss weights:
action 1, world-action 1, auxiliary 1, progress 0.2 (only in the runs used for predictive
selection). Embodiment mixtures (experiment E7) are realised with per-sample weights in a
`WeightedRandomSampler`, so every run spends the same number of optimisation steps. Quality
weighting (D6) multiplies the within-robot weights by `quality^2`, where
`quality = success x min(1, L_25 / L)` uses only the success flag and the episode length
(`L_25` = 25th-percentile length for that robot), not the generator's tier label.

## GPU tier (`scripts/gpu/`)

The same data exported to one LeRobot dataset (joints and actions padded to 7 + gripper, robot
name prefixed to the instruction), then SmolVLA variants trained with `lerobot-train`
(LeRobot 0.7.0) and evaluated with the same RoboBench harness: see `docs/gpu_runbook.md`.
