#!/usr/bin/env bash
# One-time setup inside WSL2 Ubuntu 24.04 (or any Linux with an NVIDIA GPU).
# Usage (from the folder that contains RoboBench/ and UniWAM/):  bash UniWAM/scripts/gpu/setup_wsl.sh
set -euo pipefail
sudo apt-get update
sudo apt-get install -y python3-venv python3-dev git ffmpeg libegl1 libegl-mesa0 libgl1 libgl1-mesa-dri libglib2.0-0 libosmesa6 unzip tmux
python3 --version   # LeRobot 0.7.0 needs Python >= 3.12
python3 -m venv ~/vla
source ~/vla/bin/activate
pip install --upgrade pip
pip install "lerobot[smolvla,peft,libero,training,dataset]==0.7.0"
pip install -e RoboBench -e UniWAM --no-deps
pip install pyyaml scipy pandas matplotlib tabulate   # RoboBench / UniWAM dependencies
python -c "import mujoco" 2>/dev/null || pip install "mujoco>=3.2,<4"
nvidia-smi
python - <<'PY'
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import torch, mujoco, lerobot
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
print("lerobot", lerobot.__version__, "mujoco", mujoco.__version__)
from robobench.sim.env import TabletopEnv, EnvConfig
env = TabletopEnv(EnvConfig(embodiment="ur5e")); env.reset(0)
print("render", env.render_cameras()["agentview"].shape)
PY
echo "setup OK"
