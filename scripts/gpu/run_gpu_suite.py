"""GPU suite (8 GB class GPU): SmolVLA variants on the RoboBench data, closed-loop evaluation,
profiling and the LIBERO evaluation. Failed steps are logged and skipped. Outputs: results/gpu/ and
gpu_results.zip.

    MUJOCO_GL=egl python scripts/gpu/run_gpu_suite.py --data ../RoboBench/data/tabletop_v1 --smoke   # 5-10 min check
    MUJOCO_GL=egl python scripts/gpu/run_gpu_suite.py --data ../RoboBench/data/tabletop_v1           # full run

Variants:
    act_baseline           LeRobot ACT with an ImageNet ResNet-18
    expert_scratch         frozen SmolVLM2 backbone + new flow-matching action expert
    expert_ft              frozen backbone, pretrained action expert fine-tuned
    lora_all               LoRA (r=16) on the backbone's text layers (q, v) and on the expert; all else frozen
    lora_vlm_full_expert   LoRA on the backbone's text layers + full training of the action expert
    full_ft_8layers        full fine-tuning of a smaller backbone (first 8 text layers, vision encoder unfrozen)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
HERE = Path(__file__).resolve().parent
REPO_ID = "local/robobench_tabletop"
VLM_QV = r"model\.vlm_with_expert\.vlm\.model\.text_model\.layers\.\d+\.self_attn\.(q|v)_proj"
EXPERT_QV = r"model\.vlm_with_expert\.lm_expert\..*\.(q|v)_proj"
PROJ = r"model\.(state_proj|action_in_proj|action_out_proj|action_time_mlp_in|action_time_mlp_out)"
EXPERT_MODULES = '["lm_expert","state_proj","action_in_proj","action_out_proj","action_time_mlp_in","action_time_mlp_out"]'

VARIANTS: dict[str, dict] = {
    # baseline: LeRobot ACT
    "act_baseline": {"args": ["--policy.type=act", "--policy.chunk_size=20", "--policy.n_action_steps=20"]},
    "expert_scratch": {"args": ["--policy.type=smolvla", "--policy.load_vlm_weights=true"]},
    "expert_ft": {"args": ["--policy.path=lerobot/smolvla_base"]},
    "lora_all": {"args": ["--policy.path=lerobot/smolvla_base", "--peft.method_type=LORA",
                          f"--peft.target_modules=({VLM_QV}|{EXPERT_QV}|{PROJ})", "--peft.r=16", "--peft.lora_alpha=32",
                          "--peft.full_training_modules=[]"]},
    "lora_vlm_full_expert": {"args": ["--policy.path=lerobot/smolvla_base", "--peft.method_type=LORA",
                                      f"--peft.target_modules={VLM_QV}", "--peft.r=16", "--peft.lora_alpha=32",
                                      f"--peft.full_training_modules={EXPERT_MODULES}"]},
    "full_ft_8layers": {"args": ["--policy.type=smolvla", "--policy.load_vlm_weights=true", "--policy.num_vlm_layers=8",
                                 "--policy.train_expert_only=false", "--policy.freeze_vision_encoder=false"],
                        "batch": 8},
}


class GpuMemoryPoller(threading.Thread):
    """Peak GPU memory (nvidia-smi, MiB) while a subprocess runs."""

    def __init__(self, every: float = 2.0):
        super().__init__(daemon=True)
        self.every, self.peak, self._stop = every, 0, threading.Event()

    def run(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=10).stdout
                self.peak = max(self.peak, max(int(x) for x in out.split()))
            except Exception:  # noqa: BLE001
                pass
            self._stop.wait(self.every)

    def stop(self):
        self._stop.set()


def run(cmd: list[str], log: Path, poll_gpu: bool = False) -> dict:
    log.parent.mkdir(parents=True, exist_ok=True)
    poller = GpuMemoryPoller() if poll_gpu else None
    if poller:
        poller.start()
    t0 = time.time()
    with open(log, "w") as f:
        f.write("$ " + " ".join(cmd) + "\n\n")
        f.flush()
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    if poller:
        poller.stop()
    res = {"returncode": proc.returncode, "seconds": round(time.time() - t0, 1)}
    if poller:
        res["peak_gpu_mem_MiB"] = poller.peak
    return res


def parse_losses(log: Path) -> dict:
    txt = log.read_text(errors="ignore") if log.exists() else ""
    train = [float(x) for x in re.findall(r"\bloss[:=]\s*([0-9.]+(?:e-?\d+)?)", txt)]
    ev = [float(x) for x in re.findall(r"eval[_ /]loss[:=]\s*([0-9.]+(?:e-?\d+)?)", txt)]
    oom = "CUDA out of memory" in txt or "OutOfMemoryError" in txt
    trainable = re.findall(r"trainable params:\s*([\d,]+)", txt)
    return {"train_loss_last": train[-1] if train else None, "eval_loss_last": ev[-1] if ev else None, "oom": oom,
            "trainable_params_log": trainable[-1] if trainable else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="RoboBench dataset directory")
    ap.add_argument("--work", default="gpu_work")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--smoke", action="store_true", help="tiny export, 20 steps, 2 eval episodes: checks the pipeline")
    ap.add_argument("--skip", default="", help="comma list of stages to skip: export,train,eval,profile,libero")
    ap.add_argument("--libero-episodes", type=int, default=10, help="per task (published protocol: 10)")
    args = ap.parse_args()
    skip = set(filter(None, args.skip.split(",")))
    work = Path(args.work)
    res_dir = Path("results/gpu")
    res_dir.mkdir(parents=True, exist_ok=True)
    summary_path = res_dir / ("summary_smoke.json" if args.smoke else "summary.json")
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    steps = 20 if args.smoke else args.steps
    episodes = 2 if args.smoke else args.episodes
    root = work / ("lerobot_tabletop_smoke" if args.smoke else "lerobot_tabletop")

    # environment report
    env = subprocess.run([sys.executable, "-c", "import torch, lerobot; print(torch.__version__, torch.cuda.is_available(), "
                          "torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-', lerobot.__version__)"],
                         capture_output=True, text=True)
    summary["environment"] = env.stdout.strip() or env.stderr.strip()[-500:]
    print("environment:", summary["environment"], flush=True)

    if "export" not in skip and not (root / "meta" / "info.json").exists():
        if root.exists():
            shutil.rmtree(root)
        cmd = [sys.executable, str(HERE / "export_lerobot.py"), "--data", args.data, "--out", str(root), "--repo-id", REPO_ID]
        if args.smoke:
            cmd += ["--max-episodes", "3"]
        summary["export"] = run(cmd, res_dir / "logs" / "export.log")
        print("export:", summary["export"], flush=True)

    for name in args.variants.split(","):
        v = VARIANTS[name]
        out_dir = work / "train" / (name + ("_smoke" if args.smoke else ""))
        ckpt = out_dir / "checkpoints" / "last" / "pretrained_model"
        rec = summary.setdefault("variants", {}).setdefault(name, {})
        if "train" not in skip and not ckpt.exists():
            if out_dir.exists():
                shutil.rmtree(out_dir)
            batch = min(v.get("batch", args.batch), args.batch)
            cmd = ["lerobot-train", f"--dataset.repo_id={REPO_ID}", f"--dataset.root={root}", "--policy.push_to_hub=false",
                   "--policy.device=cuda", f"--output_dir={out_dir}", f"--job_name={name}", f"--steps={steps}",
                   f"--batch_size={batch}", f"--save_freq={steps}", "--env_eval_freq=0", "--log_freq=50",
                   f"--num_workers={args.workers}", "--accelerator.mixed_precision=bf16", *v["args"]]
            if not args.smoke:  # validation split for the loss
                cmd += ["--dataset.eval_split=0.1", f"--eval_steps={max(steps // 4, 10)}"]
            r = run(cmd, res_dir / "logs" / f"train_{name}.log", poll_gpu=True)
            r.update(parse_losses(res_dir / "logs" / f"train_{name}.log"))
            r.update({"steps": steps, "batch": batch, "samples_per_s": round(steps * batch / max(r["seconds"], 1), 2)})
            rec["train"] = r
            print(f"train {name}:", r, flush=True)
            summary_path.write_text(json.dumps(summary, indent=1))
        if "eval" not in skip and ckpt.exists() and "eval" not in rec:
            out_csv = res_dir / f"eval_{name}{'_smoke' if args.smoke else ''}.csv"
            r = run([sys.executable, str(HERE / "eval_vla.py"), "--checkpoint", str(ckpt), "--dataset-root", str(root),
                     "--repo-id", REPO_ID, "--out", str(out_csv), "--episodes", str(episodes), "--name", name,
                     "--suites", "nominal" if args.smoke else "nominal,ood_positions"],
                    res_dir / "logs" / f"eval_{name}.log")
            rec["eval"] = r
            print(f"eval {name}:", r, flush=True)
            summary_path.write_text(json.dumps(summary, indent=1))

    if "profile" not in skip:
        cks = [str(p) for p in sorted((work / "train").glob("*/checkpoints/last/pretrained_model"))
               if args.smoke == p.parts[-4].endswith("_smoke")]
        if cks:
            summary["profile"] = run([sys.executable, str(HERE / "profile_vla.py"), "--checkpoints", *cks,
                                      "--dataset-root", str(root), "--repo-id", REPO_ID,
                                      "--out", str(res_dir / ("profile_smoke.csv" if args.smoke else "profile.csv"))],
                                     res_dir / "logs" / "profile.log")
            print("profile:", summary["profile"], flush=True)

    if "libero" not in skip:
        tasks = "libero_spatial" if args.smoke else "libero_spatial,libero_object,libero_goal,libero_10"
        n = 1 if args.smoke else args.libero_episodes
        cmd = ["lerobot-eval", "--policy.path=HuggingFaceVLA/smolvla_libero", "--env.type=libero", f"--env.task={tasks}",
               "--eval.batch_size=1", f"--eval.n_episodes={n}", "--env.max_parallel_tasks=1", "--policy.device=cuda",
               f"--output_dir={work / ('libero_smoke' if args.smoke else 'libero_eval')}"]
        if args.smoke:
            cmd.append("--env.task_ids=[0]")
        summary["libero"] = run(cmd, res_dir / "logs" / ("libero_smoke.log" if args.smoke else "libero.log"), poll_gpu=True)
        print("libero:", summary["libero"], flush=True)
        for p in (work / ("libero_smoke" if args.smoke else "libero_eval")).rglob("*.json"):
            shutil.copy(p, res_dir / f"libero_{p.name}")

    summary_path.write_text(json.dumps(summary, indent=1))
    zpath = Path("gpu_results_smoke.zip" if args.smoke else "gpu_results.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in res_dir.rglob("*"):
            if p.is_file():
                z.write(p, p.relative_to(res_dir.parent))
    print(f"done -> {zpath.resolve()}")


if __name__ == "__main__":
    main()
