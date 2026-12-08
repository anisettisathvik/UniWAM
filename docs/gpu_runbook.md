# GPU runbook (RTX 4060 laptop, 8 GB, Windows 11 + WSL2)

This runs the GPU tier: SmolVLA variants on the RoboBench data (E3 / Module A), their
closed-loop evaluation on both robots, profiling (E10), and the LIBERO reproduction of the
published SmolVLA result (E1). Everything is one script; a failed step is logged and the
script moves on. Total time on an RTX 4060 laptop: roughly 5-7 hours (mostly LIBERO and six
4,000-step trainings).

Tested in the cloud sandbox (CPU, LeRobot 0.7.0): the LeRobot export, `lerobot-train` on the
exported dataset, and the closed-loop evaluation wrapper (with an ACT policy, since SmolVLA
weights need the Hugging Face Hub). The SmolVLA-specific options are exercised by the smoke run
below - run it first.

## 1. One-time setup on the GPU PC

**[GPU PC, admin PowerShell]** install WSL2 with Ubuntu 24.04 (needs one reboot):

```powershell
wsl --install -d Ubuntu-24.04
```

After the reboot Ubuntu opens and asks for a Linux user name and password. Then check the GPU
is visible inside Linux (the normal Windows NVIDIA driver is enough):

```bash
nvidia-smi
```

## 2. Copy the code

Put `RoboBench.zip` and `UniWAM.zip` in one folder, for example `~/vla_work`, and unzip both
there (from the Windows side the folder is `\\wsl$\Ubuntu-24.04\home\<user>\vla_work`):

```bash
mkdir -p ~/vla_work && cd ~/vla_work
unzip RoboBench.zip && unzip UniWAM.zip
bash UniWAM/scripts/gpu/setup_wsl.sh       # ~10 min: Python venv, LeRobot 0.7.0, RoboBench, UniWAM
```

The last lines must print `cuda True`, the GPU name, and `render (128, 128, 3)`.

## 3. Dataset

Regenerate the RoboBench dataset on the GPU PC (seeded, about 5 minutes with 8 workers):

```bash
source ~/vla/bin/activate && cd ~/vla_work/RoboBench
MUJOCO_GL=egl python scripts/generate_dataset.py --out data/tabletop_v1 --episodes 400 --workers 8
```

(Physics on another CPU can differ in the last bits, so the dataset hash may differ from the
one recorded in the README; the episodes are statistically identical.)

## 4. Smoke run (10-20 min) - produces `gpu_results_smoke.zip`

```bash
cd ~/vla_work/UniWAM
MUJOCO_GL=egl python scripts/gpu/run_gpu_suite.py --data ../RoboBench/data/tabletop_v1 --smoke
```

It exports 3 episodes per robot, trains every variant for 20 steps, evaluates 2 episodes,
profiles, and runs one LIBERO episode. A failure prints the log path under `results/gpu/logs/`.

## 5. Full run - produces `gpu_results.zip`

Run it inside `tmux` so it survives a closed terminal or SSH session:

```bash
sudo apt-get install -y tmux && tmux new -s vla
cd ~/vla_work/UniWAM && source ~/vla/bin/activate
MUJOCO_GL=egl python scripts/gpu/run_gpu_suite.py --data ../RoboBench/data/tabletop_v1
# detach: Ctrl-b then d ; re-attach later: tmux attach -t vla
```

Progress: `cat ~/vla_work/UniWAM/results/gpu/summary.json`. Keep the laptop plugged in, on
"Best performance", and set to never sleep while plugged in.

## What the suite runs

| Variant | Backbone (SmolVLM2-500M, 16 layers) | Action expert | Trainable |
|---|---|---|---|
| `act_baseline` | ACT (LeRobot), ImageNet ResNet-18 | CVAE transformer decoder | everything (documented open-source baseline) |
| `expert_scratch` | frozen, pretrained | **new**, from scratch | expert + projections |
| `expert_ft` | frozen, pretrained | pretrained (`lerobot/smolvla_base`), fine-tuned | expert + projections |
| `lora_all` | LoRA r=16 on text-layer q, v | LoRA on q, v + projections | adapters only |
| `lora_vlm_full_expert` | LoRA r=16 on text-layer q, v | fully trained | adapters + expert |
| `full_ft_8layers` | first 8 text layers, vision encoder unfrozen | new | everything |

Each: 4,000 steps, batch 16 (8 for full fine-tuning), bf16, 10 % of episodes held out for the
validation loss; then 50 nominal + 30 out-of-distribution episodes per robot in the RoboBench
harness (same seeds as the CPU tier). Peak GPU memory during training is polled with
`nvidia-smi`; an out-of-memory failure is recorded as a result, not hidden.

LIBERO (E1): `HuggingFaceVLA/smolvla_libero` with `lerobot-eval`, four suites x 10 tasks x 10
episodes (the protocol of the published numbers: SmolVLA 0.45B reports 90 / 96 / 92 / 71 %,
average 87.3 %, on Spatial / Object / Goal / Long; Shukor et al., 2025).

## Useful options

`--variants expert_ft,lora_all` (subset) - `--steps 2000` - `--batch 8` (if out of memory) -
`--skip libero` - `--episodes 20`.
