"""
cross-family structural comparison
"""

import argparse
import json
import os
import subprocess
import sys
import time
from hashlib import md5
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FAMILIES = ("AcyP", "HPr", "HU")
GUIDED_LAMBDAS = (1.0, 2.0, 5.0)
PALETTE = {"AcyP": "#eb6834", "HPr": "#1baf7a", "HU": "#2a78d6"}
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


def set_definitions(root: Path) -> dict[str, dict]:
    sets: dict[str, dict] = {}
    for family in FAMILIES:
        pdbs = sorted((root / "results/eval/pdb").glob(f"real_{family}_*.pdb"))
        sets[f"real_{family}"] = dict(
            pdbs=pdbs, metrics=root / f"results/eval/control_real_{family}/eval.csv",
            lam=np.nan, family=family, kind="real")
    guided = root / "results/eval/lstm_s0_cg_HU"
    sets["unguided_lam0"] = dict(
        pdbs=sorted(guided.glob("pdb/cg_HU_lam0.0_seed*.pdb")), metrics=guided / "eval.csv",
        lam=0.0, family="shared", kind="guided")
    for family in FAMILIES:
        src = root / f"results/eval/lstm_s0_cg_{family}"
        for lam in GUIDED_LAMBDAS:
            sets[f"{family}_lam{lam:g}"] = dict(
                pdbs=sorted(src.glob(f"pdb/cg_{family}_lam{lam}_seed*.pdb")),
                metrics=src / "eval.csv", lam=lam, family=family, kind="guided")
    return sets


def stage_sets(sets: dict[str, dict], staging: Path) -> dict[str, Path]:
    # one directory per set, holding symlinks to the structures and the matching eval.csv rows
    staged = {}
    for name, spec in sets.items():
        if not spec["pdbs"]:
            raise SystemExit(f"set {name!r}: no PDB files found - cannot run T14 on a missing set")
        out = staging / name
        (out / "pdb").mkdir(parents=True, exist_ok=True)
        wanted = {p.name: p for p in spec["pdbs"]}
        for stale in (out / "pdb").iterdir():
            if stale.name not in wanted:
                stale.unlink()
        for filename, source in wanted.items():
            link = out / "pdb" / filename
            if not link.is_symlink() or link.readlink() != source.resolve():
                link.unlink(missing_ok=True)
                link.symlink_to(source.resolve())
        ids = {p.stem for p in spec["pdbs"]}
        frame = pd.read_csv(spec["metrics"])
        frame = frame[frame.id.isin(ids)][["id", "nearest_identity"]]
        if len(frame) != len(ids):
            raise SystemExit(f"set {name!r}: {len(frame)} eval.csv rows for {len(ids)} structures")
        frame.to_csv(out / "eval.csv", index=False)
        staged[name] = out
    return staged


def run_panel(staged: dict[str, Path], reference: str, out: Path, workers: int, args) -> dict:
    cmd = [sys.executable, str(Path(__file__).with_name("compare_structures.py")),
           "--out", str(out), "--reference", reference,
           "--panel-size", str(args.panel_size), "--diversity-sample", str(args.diversity_sample),
           "--min-length", str(args.min_length), "--seed", str(args.seed),
           "--workers", str(workers), "--sets",
           # the reference first, which is also compare_structures.py's own default convention
           *[f"{n}={staged[n]}" for n in sorted(staged, key=lambda n: n != reference)]]
    print(f"\n=== reference panel {reference} -> {out}", flush=True)
    started = time.monotonic()
    subprocess.run(cmd, check=True)
    return dict(reference=reference, out=str(out), seconds=round(time.monotonic() - started, 1),
                command=" ".join(cmd))


def merge(runs: list[dict], sets: dict[str, dict], out: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    # three per-panel runs into one row per structure and one row per set
    per_panel = {r["reference"]: pd.read_csv(Path(r["out"]) / "structures.csv") for r in runs}
    base = next(iter(per_panel.values())).drop(columns=["best_tm", "in_panel"])
    for reference, frame in per_panel.items():
        family = reference.removeprefix("real_")
        keyed = frame.set_index("path")
        base[f"best_tm_vs_{family}"] = base.path.map(keyed.best_tm)
        base[f"in_panel_{family}"] = base.path.map(keyed.in_panel)
    base.insert(1, "lam", base.set.map({n: s["lam"] for n, s in sets.items()}))
    base.insert(2, "guided_family", base.set.map({n: s["family"] for n, s in sets.items()}))

    summaries = {r["reference"]: pd.read_csv(Path(r["out"]) / "summary.csv", index_col="set")
                 for r in runs}
    shared = next(iter(summaries.values())).drop(
        columns=["median_best_tm", "frac_same_fold_tm_gt0.5"])
    rows = shared.copy()
    rows.insert(0, "lam", [sets[n]["lam"] for n in rows.index])
    rows.insert(1, "guided_family", [sets[n]["family"] for n in rows.index])
    for reference, frame in summaries.items():
        family = reference.removeprefix("real_")
        rows[f"median_best_tm_vs_{family}"] = frame["median_best_tm"]
        rows[f"frac_same_fold_vs_{family}"] = frame["frac_same_fold_tm_gt0.5"]
    # own panel minus the better of the two foreign panels
    # if positive then the set is closer to its target family's fold than to either other family's
    own, foreign = [], []
    for name in rows.index:
        family = sets[name]["family"]
        if family not in FAMILIES:
            own.append(np.nan)
            foreign.append(np.nan)
            continue
        own.append(rows.loc[name, f"median_best_tm_vs_{family}"])
        foreign.append(max(rows.loc[name, f"median_best_tm_vs_{f}"] for f in FAMILIES if f != family))
    rows["median_best_tm_own_panel"] = own
    rows["median_best_tm_best_foreign_panel"] = foreign
    rows["specificity"] = np.array(own) - np.array(foreign)
    order = [f"real_{f}" for f in FAMILIES] + ["unguided_lam0"] + \
            [f"{f}_lam{lam:g}" for f in FAMILIES for lam in GUIDED_LAMBDAS]
    rows = rows.loc[[n for n in order if n in rows.index]]
    base.to_csv(out / "structures.csv", index=False)
    rows.to_csv(out / "summary.csv", index_label="set")
    return base, rows


def plot(summary: pd.DataFrame, out: Path) -> None:
    plt.rcParams.update({
        "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED,
        "ytick.color": MUTED, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.titlesize": 11, "axes.titlecolor": INK,
        "axes.titlelocation": "left",
    })
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.2), layout="constrained")
    lams = (0.0, *GUIDED_LAMBDAS)

    # row 1: one subplot per real reference panel
    for ax, panel in zip(axes[0], FAMILIES):
        col = f"median_best_tm_vs_{panel}"
        for family in FAMILIES:
            y = [summary.loc["unguided_lam0", col]] + \
                [summary.loc[f"{family}_lam{lam:g}", col] for lam in GUIDED_LAMBDAS]
            ax.plot(lams, y, color=PALETTE[family], lw=2.4 if family == panel else 1.4,
                    marker="o" if family == panel else "s", ms=7 if family == panel else 5,
                    ls="-" if family == panel else "--", zorder=3 if family == panel else 2,
                    label=f"{family}-guided" + (" (own panel)" if family == panel else ""))
        ax.axhline(summary.loc[f"real_{panel}", col], color=INK2, lw=1.4, ls="-")
        ax.text(5.05, summary.loc[f"real_{panel}", col], f" real {panel}\n (held out)",
                color=INK2, fontsize=8, va="center")
        for other in (f for f in FAMILIES if f != panel):
            ax.axhline(summary.loc[f"real_{other}", col], color=MUTED, lw=1, ls=":")
            ax.text(5.05, summary.loc[f"real_{other}", col], f" real {other}", color=MUTED,
                    fontsize=8, va="center")
        ax.axhline(0.5, color=AXIS, lw=1, ls="--")
        ax.set(xlabel="guidance strength lambda", ylabel=f"median best TM to the real {panel} panel",
               xlim=(-0.25, 6.6), ylim=(0, 1))
        ax.set_title(f"{'ABC'[FAMILIES.index(panel)]}  vs the real {panel} panel")
        ax.legend(fontsize=8, loc="upper left")

    # row 2 B: number that separates "became this fold" from "became protein-like"
    ax = axes[1][0]
    for family in FAMILIES:
        y = [summary.loc[f"{family}_lam{lam:g}", "specificity"] for lam in GUIDED_LAMBDAS]
        ax.plot(GUIDED_LAMBDAS, y, color=PALETTE[family], lw=2, marker="o", ms=6,
                label=f"{family}-guided")
    ax.axhline(0, color=INK2, lw=1.2)
    ax.text(1.05, 0.004, "above 0: closer to its own family's fold than to either other",
            fontsize=8, color=INK2, va="bottom")
    ax.set(xlabel="guidance strength lambda",
           ylabel="median best TM: own panel - best foreign panel")
    ax.set_title("D  Family specificity (the cross-family test)")
    ax.legend(fontsize=8)

    ax = axes[1][1]
    names = list(summary.index)
    x = np.arange(len(names))
    bottom = np.zeros(len(names))
    for key, colour in (("frac_helix", "#2a78d6"), ("frac_strand", "#eda100"),
                        ("frac_coil", "#c3c2b7")):
        ax.bar(x, summary[key], bottom=bottom, color=colour, label=key.removeprefix("frac_"))
        bottom += summary[key].values
    ax.set_xticks(x, names, rotation=90, fontsize=7)
    ax.set(ylabel="fraction of residues", ylim=(0, 1))
    ax.set_title("E  Secondary structure")
    ax.legend(fontsize=8, ncol=3)

    ax = axes[1][2]
    colours = [PALETTE.get(summary.loc[n, "guided_family"], MUTED) for n in names]
    ax.bar(x, summary.mean_pairwise_tm, color=colours)
    ax.set_xticks(x, names, rotation=90, fontsize=7)
    ax.set(ylabel="mean pairwise TM (lower = more diverse)")
    ax.set_title("F  Within-set structural diversity")
    fig.savefig(out, dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--structures-root", type=Path, default=Path("."), help="checkout holding results/eval/**/pdb (read-only)")
    parser.add_argument("--out", type=Path, default=Path("results/structure_comparison"))
    parser.add_argument("--staging", type=Path, default=None,  help="where the per-set symlink directories go (default: <out>/sets)")
    parser.add_argument("--panel-size", type=int, default=25)
    parser.add_argument("--diversity-sample", type=int, default=50)
    parser.add_argument("--min-length", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    args = parser.parse_args()

    started = time.monotonic()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    sets = set_definitions(args.structures_root.resolve())
    staged = stage_sets(sets, args.staging or out / "sets")
    for name, spec in sets.items():
        print(f"{name:18s} n = {len(spec['pdbs']):4d}  lam = {spec['lam']}")

    runs = [run_panel(staged, f"real_{family}", out / f"panel_{family}", args.workers, args)
            for family in FAMILIES]
    structures, summary = merge(runs, sets, out)
    plot(summary, out / "comparison.png")

    def digest(family):
        root = args.structures_root.resolve() / f"results/eval/lstm_s0_cg_{family}/pdb"
        h = md5()
        for path in sorted(root.glob(f"cg_{family}_lam0.0_seed*.pdb")):
            h.update(path.read_bytes())
        return h.hexdigest()

    elapsed = round(time.monotonic() - started, 1)
    (out / "settings.json").write_text(json.dumps({
        **{k: str(v) for k, v in vars(args).items()},
        "wall_clock_seconds": elapsed,
        "runs": runs,
        "sets": {n: dict(n_structures=len(s["pdbs"]), lam=s["lam"], family=s["family"],
                         kind=s["kind"], metrics=str(s["metrics"])) for n, s in sets.items()},
        "lambda0_pdb_md5_by_family": {f: digest(f) for f in FAMILIES},
    }, indent=2, default=str) + "\n")

    print(f"\n{'=' * 100}\nmedian_best_tm, every set against all three real family panels\n"
          f"{'=' * 100}")
    cols = ["lam", "guided_family"] + [f"median_best_tm_vs_{f}" for f in FAMILIES] + ["specificity"]
    print(summary[cols].to_string(float_format=lambda v: f"{v:.4f}"))
    print(f"\nwall clock {elapsed:.1f}s with --workers {args.workers}; per-panel {[r['seconds'] for r in runs]}")
    print(f"structures.csv {len(structures)} rows, summary.csv {len(summary)} rows -> {out}")


if __name__ == "__main__":
    main()
