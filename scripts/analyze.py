"""Tables and figures for the CPU-tier experiments.

Reads results/cpu/episodes/*.csv (closed-loop episodes), results/cpu/offline.csv (open-loop metrics,
scripts/offline_metrics.py) and runs/*/meta.json; writes results/cpu/tables.md, *.csv and figures.

    python scripts/analyze.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from robobench.eval.checkpoints import Registry  # noqa: E402
from robobench.eval.stats import mcnemar_p, paired_bootstrap_diff, wilson  # noqa: E402

RES = Path("results/cpu")
SHORT = {"franka_panda": "Panda", "ur5e": "UR5e"}
COLORS = {"franka_panda": "#4c72b0", "ur5e": "#dd8452"}
LABELS = {
    "shared_sep": "UniWAM (shared trunk, separate heads)",
    "frozen_only": "frozen features only (no pixel pathway)",
    "single_panda": "Panda data only", "single_ur5e": "UR5e data only",
    "shared_masked": "shared masked head",
    "action_only": "action-only (no world-action branch)",
    "wam_consistency": "+ consistency loss",
    "wam_ensemble3": "3-head world-action ensemble",
    "mix_75_25": "Panda 75 / UR5e 25", "mix_25_75": "Panda 25 / UR5e 75",
    "mix_quality": "50 / 50, quality-weighted",
    "no_aux": "no auxiliary object-position loss",
    "shared_sep_long": "UniWAM, 12,000 steps",
    "frozen_only_long": "frozen features only, 12,000 steps",
    "single_panda_long": "Panda data only, 12,000 steps",
    "single_ur5e_long": "UR5e data only, 12,000 steps",
    "scripted": "scripted demonstrator (privileged)",
}


def load() -> pd.DataFrame:
    df = pd.concat([pd.read_csv(p) for p in sorted((RES / "episodes").glob("*.csv"))], ignore_index=True)
    for c in ("lambda_u", "cand_std", "margin"):
        if c not in df:
            df[c] = np.nan
    df["random_select"] = df["random_select"].fillna(False).astype(bool) if "random_select" in df else False
    df["base"] = df.run.str.replace(r"_s\d+$", "", regex=True)
    df["seed_id"] = df.run.str.extract(r"_s(\d+)$")[0].fillna("-")
    return df


def rate(g: pd.DataFrame) -> dict:
    k, n = int(g.success.sum()), len(g)
    lo, hi = wilson(k, n)
    t = g.time_to_success_s.dropna()
    return {"n": n, "success": k / n, "ci95": f"[{lo:.2f}, {hi:.2f}]", "time_s": t.mean() if len(t) else np.nan,
            "no_grasp": (g.failure == "no_grasp").mean(), "dropped": (g.failure == "dropped_or_misplaced").mean(),
            "wrong_obj": g.wrong_object.mean(), "latency_ms": g.latency_ms_mean.mean()}


def pfmt(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def fmt(df: pd.DataFrame) -> str:
    """Markdown table without the latency columns."""
    d = df.drop(columns=[c for c in df.columns if "latency" in c]).copy()
    for c in d.columns:
        if c == "mcnemar_p":
            d[c] = d[c].map(pfmt)
        elif pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.2f}")
    return d.to_markdown(index=False, disable_numparse=True)


def paired(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Paired difference b - a over shared episode seeds."""
    m = a.merge(b, on="seed", suffixes=("_a", "_b"))
    d, lo, hi = paired_bootstrap_diff(m.success_a.astype(float), m.success_b.astype(float))
    return {"pairs": len(m), "diff": d, "ci95": f"[{lo:+.2f}, {hi:+.2f}]", "mcnemar_p": mcnemar_p(m.success_a, m.success_b)}


def main() -> None:
    df = load()
    out = []
    nom = df[(df.suite == "nominal") & (df["mode"].isin(["direct", "expert"]))]
    # ------------------------------------------------------------------ nominal suite, all runs
    rows = []
    for (run, emb), g in nom.groupby(["run", "embodiment"]):
        rows.append({"run": run, "model": LABELS.get(g.base.iloc[0], run), "robot": SHORT[emb], **rate(g)})
    main_t = pd.DataFrame(rows).sort_values(["robot", "run"])
    out += ["## Nominal suite, direct execution", fmt(main_t)]
    # paired differences against the main model, seed 0
    ref = nom[nom.run == "shared_sep_s0"]
    comp = []
    for emb in ("franka_panda", "ur5e"):
        a = ref[ref.embodiment == emb]
        for run in sorted(r for r in set(nom.run) - {"shared_sep_s0", "scripted"}
                          if not r.endswith("_long_s0") or r == "shared_sep_long_s0"):
            b = nom[(nom.run == run) & (nom.embodiment == emb)]
            if not b.empty and not a.empty:
                comp.append({"robot": SHORT[emb], "run": run, "vs": "shared_sep_s0", **paired(a, b)})
    comp_t = pd.DataFrame(comp)
    out += ["## Paired differences vs shared_sep_s0",
            fmt(comp_t)]
    # comparisons at 12,000 steps
    ref_l = nom[nom.run == "shared_sep_long_s0"]
    comp_l = []
    for emb in ("franka_panda", "ur5e"):
        a = ref_l[ref_l.embodiment == emb]
        for run in sorted(r for r in set(nom.run) if r.endswith("_long_s0") and r != "shared_sep_long_s0"):
            b = nom[(nom.run == run) & (nom.embodiment == emb)]
            if not b.empty and not a.empty:
                comp_l.append({"robot": SHORT[emb], "run": run, "vs": "shared_sep_long_s0", **paired(a, b)})
    comp_lt = pd.DataFrame(comp_l)
    if not comp_lt.empty:
        out += ["## Paired differences vs shared_sep_long_s0", fmt(comp_lt)]
        comp_lt.to_csv(RES / "paired_vs_main_long.csv", index=False)
    # ------------------------------------------------------------------ ablation figure (E2, E4, E5, E6)
    both = lambda r: {"franka_panda": r, "ur5e": r}  # noqa: E731
    groups = [  # (x label, run per robot); first group: 12,000 steps, second: 4,000 steps
        ("UniWAM", both("shared_sep_long_s0")), ("frozen\nonly", both("frozen_only_long_s0")),
        ("single\nrobot", {"franka_panda": "single_panda_long_s0", "ur5e": "single_ur5e_long_s0"}),
        ("UniWAM", both("shared_sep_s0")), ("frozen\nonly", both("frozen_only_s0")), ("no aux\nloss", both("no_aux_s0")),
        ("single\nrobot", {"franka_panda": "single_panda_s0", "ur5e": "single_ur5e_s0"}),
        ("shared\nmasked head", both("shared_masked_s0")), ("action\nonly", both("action_only_s0")),
        ("+ consis-\ntency", both("wam_consistency_s0")), ("WAM\nensemble", both("wam_ensemble3_s0"))]
    fig, ax = plt.subplots(figsize=(10.5, 3.9))
    w = 0.4
    for k, emb in enumerate(("franka_panda", "ur5e")):
        xs, ys, el, eh = [], [], [], []
        for i, (_, runs) in enumerate(groups):
            g = nom[(nom.run == runs[emb]) & (nom.embodiment == emb)]
            if g.empty:
                ax.text(i + (k - 0.5) * w, 0.02, "not run", rotation=90, ha="center", va="bottom", fontsize=9,
                        color="0.4")
                continue
            kk, n = int(g.success.sum()), len(g)
            lo, hi = wilson(kk, n)
            xs.append(i + (k - 0.5) * w)
            ys.append(kk / n)
            el.append(kk / n - lo)
            eh.append(hi - kk / n)
        ax.bar(xs, ys, w, yerr=[el, eh], capsize=2, color=COLORS[emb], label=SHORT[emb])
    ax.axvline(2.5, color="0.5", lw=0.8)
    ax.text(1.0, 1.07, "12,000 steps", ha="center", fontsize=9)
    ax.text(6.5, 1.07, "4,000 steps", ha="center", fontsize=9)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups], fontsize=9)
    ax.set_ylabel("success rate (95% CI)")
    ax.set_ylim(0, 1.13)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("Nominal suite, 50 held-out episodes per robot", fontsize=9)
    fig.tight_layout()
    fig.savefig(RES / "fig_ablations.png", dpi=150)
    plt.close(fig)
    # ------------------------------------------------------------------ E7 composition curve
    comp_runs = {"single_panda_s0": 1.0, "mix_75_25_s0": 0.75, "shared_sep_s0": 0.5, "mix_25_75_s0": 0.25,
                 "single_ur5e_s0": 0.0}
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for emb in ("franka_panda", "ur5e"):
        xs, ys, el, eh = [], [], [], []
        for run, fp in comp_runs.items():
            g = nom[(nom.run == run) & (nom.embodiment == emb)]
            if g.empty:
                continue
            k, n = int(g.success.sum()), len(g)
            lo, hi = wilson(k, n)
            xs.append(fp if emb == "franka_panda" else 1 - fp)
            ys.append(k / n)
            el.append(k / n - lo)
            eh.append(hi - k / n)
        o = np.argsort(xs)
        ax.errorbar(np.array(xs)[o], np.array(ys)[o], yerr=[np.array(el)[o], np.array(eh)[o]], fmt="o-",
                    color=COLORS[emb], capsize=3, label=SHORT[emb])
        g = nom[(nom.run == "mix_quality_s0") & (nom.embodiment == emb)]
        if not g.empty:
            ax.plot(0.5, g.success.mean(), "*", ms=12, color=COLORS[emb], mec="k", label=f"{SHORT[emb]}, quality-weighted")
    ax.set_xlabel("share of training samples from the evaluated robot")
    ax.set_ylabel("success rate (95% CI)")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(fontsize=7, frameon=False)
    ax.set_title("E7: dataset composition, 4,000 steps per run", fontsize=9)
    fig.tight_layout()
    fig.savefig(RES / "fig_composition.png", dpi=150)
    plt.close(fig)
    # ------------------------------------------------------------------ E8 selection
    rows = []
    for run in ("shared_sep_s0", "wam_ensemble3_s0"):
        for emb in ("franka_panda", "ur5e"):
            for suite in ("nominal", "ood_positions"):
                d = df[(df.run == run) & (df.embodiment == emb) & (df.suite == suite)]
                direct = d[d["mode"] == "direct"]
                for (lu, std, mg, rnd), s in d[d["mode"] == "select"].groupby(["lambda_u", "cand_std", "margin",
                                                                                   "random_select"]):
                    if direct.empty:
                        continue
                    p = paired(direct, s)
                    rows.append({"model": run, "robot": SHORT[emb], "suite": suite, "lambda_u": lu, "cand_std": std,
                                 "margin": mg, "chooser": "random" if rnd else "progress head", "n": p["pairs"],
                                 "direct": direct.success.mean(), "select": s.success.mean(), "diff": p["diff"],
                                 "ci95": p["ci95"], "mcnemar_p": p["mcnemar_p"],
                                 "latency_direct_ms": direct.latency_ms_mean.mean(),
                                 "latency_select_ms": s.latency_ms_mean.mean()})
    sel_t = pd.DataFrame(rows)
    if not sel_t.empty:
        out += ["## E8: direct execution vs predictive selection", fmt(sel_t)]
    # ------------------------------------------------------------------ E9 robustness
    e9_runs = {"shared_sep_s0": "4,000 steps", "shared_sep_long_s0": "12,000 steps"}
    rob = df[df.run.isin(list(e9_runs)) & (df["mode"] == "direct")]
    rows = [{"model": e9_runs[run], "robot": SHORT[emb], "suite": suite, **rate(g)}
            for (run, emb, suite), g in rob.groupby(["run", "embodiment", "suite"])]
    rob_t = pd.DataFrame(rows)
    out += ["## E9: perturbed suites", fmt(rob_t)]
    suites = ["nominal", "ood_positions", "displacement", "low_friction", "heavy_cube", "sensor_noise"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    w = 0.38
    for ax, emb in zip(axes, ("franka_panda", "ur5e")):
        for k, (run, label) in enumerate(e9_runs.items()):
            vals, errs = [], [[], []]
            for su in suites:
                g = rob[(rob.run == run) & (rob.embodiment == emb) & (rob.suite == su)]
                kk, n = int(g.success.sum()), len(g)
                lo, hi = wilson(kk, n) if n else (0.0, 0.0)
                vals.append(kk / n if n else 0.0)
                errs[0].append(kk / n - lo if n else 0.0)
                errs[1].append(hi - kk / n if n else 0.0)
            ax.bar(np.arange(len(suites)) + (k - 0.5) * w, vals, w, yerr=errs, capsize=2, color=COLORS[emb],
                   alpha=0.55 if k == 0 else 1.0, label=label)
        ax.set_xticks(range(len(suites)), [su.replace("_", "\n") for su in suites], fontsize=8)
        ax.set_title(SHORT[emb], fontsize=9, loc="left")
        ax.set_ylim(0, 1.05)
        ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower right", bbox_to_anchor=(1.0, 1.0), borderaxespad=0.2)
    axes[0].set_ylabel("success rate (95% CI)")
    fig.suptitle("E9: perturbed suites", fontsize=9)
    fig.tight_layout()
    fig.savefig(RES / "fig_robustness.png", dpi=150)
    plt.close(fig)
    # ------------------------------------------------------------------ training logs + open-loop metrics
    rows = []
    for meta in sorted(Path("runs").glob("*/meta.json")):
        m = json.loads(meta.read_text())
        last = m["history"][-1] if m["history"] else {}
        rows.append({"run": m["name"], "params": m["params"],
                     "val_action_l1_panda": last.get("val_action_l1_franka_panda", np.nan),
                     "val_action_l1_ur5e": last.get("val_action_l1_ur5e", np.nan),
                     "val_world_mse": last.get("val_visual", np.nan),
                     "val_cube_xy_err_cm": last.get("val_cube_xy_err_cm", np.nan)})
    logs = pd.DataFrame(rows)
    out += ["## Training logs (last validation)", fmt(logs)]
    logs.to_csv(RES / "training_summary.csv", index=False)
    if (RES / "offline.csv").exists():
        off = pd.read_csv(RES / "offline.csv")
        out += ["## Open-loop metrics (validation episodes)",
                fmt(off)]
    # ------------------------------------------------------------------ checkpoint / evaluation registry
    reg_path = RES / "registry.jsonl"  # rebuilt on every run
    reg_path.unlink(missing_ok=True)
    reg = Registry(reg_path)
    sha = {}
    for ck in sorted(Path("runs").glob("*/model.pt")):
        m = json.loads((ck.parent / "meta.json").read_text())
        sha[ck.parent.name] = reg.register_checkpoint(ck.parent.name, ck, {"params": m["params"]}, m["dataset"])["sha256"]
    keys = ["run", "suite", "embodiment", "mode", "lambda_u", "cand_std", "margin", "random_select"]
    for (run, suite, emb, mode, lu, std, mg, rnd), g in df.groupby(keys, dropna=False):
        k, n = int(g.success.sum()), len(g)
        lo, hi = wilson(k, n)
        sel = mode == "select"
        tag = f"{run}__{emb}__{suite}__{mode}" + (f"_lu{lu:g}_std{std:g}_m{mg:g}" + ("_random" if rnd else "") if sel else "")
        reg.register_evaluation(sha.get(run, run), suite, emb, {
            "mode": mode, "selection": {"lambda_u": lu, "cand_std": std, "margin": mg, "random": bool(rnd)} if sel else None,
            "n": n, "success": k / n, "ci95": [lo, hi]}, f"results/cpu/episodes/{tag}.csv")
    main_t.to_csv(RES / "nominal_summary.csv", index=False)
    comp_t.to_csv(RES / "paired_vs_main.csv", index=False)
    if not sel_t.empty:
        sel_t.to_csv(RES / "selection.csv", index=False)
    rob_t.to_csv(RES / "robustness.csv", index=False)
    (RES / "tables.md").write_text("\n\n".join(out) + "\n")
    print("\n\n".join(out))


if __name__ == "__main__":
    main()
