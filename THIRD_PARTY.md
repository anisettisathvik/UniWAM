# Third-party material

| Component | Source | Licence | Use |
|---|---|---|---|
| ResNet-18 ImageNet weights (`resnet18_a1_0-d63eafa0.pth`) | timm "ResNet strikes back" release (Wightman et al., 2021) | Apache-2.0 | frozen visual backbone of the CPU tier; downloaded by `scripts/download_weights.py`, not redistributed |
| SmolVLA (`lerobot/smolvla_base`, `HuggingFaceVLA/smolvla_libero`), SmolVLM2 | Hugging Face | Apache-2.0 | GPU tier, downloaded by LeRobot at run time |
| LeRobot 0.7.0 | https://github.com/huggingface/lerobot | Apache-2.0 | GPU tier dependency |
| RoboBench | https://github.com/anisettisathvik/RoboBench | MIT | data, simulator, evaluation harness |
