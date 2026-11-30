"""
fold the classifier-guidance lambda sweep one (family, seed) block at a time, with its gates

    uv run python eval/fold_sweep.py shard --samples results/sequences/lstm_s0_cg_HU.csv --seed 0
    uv run --group eval python eval/fold_sweep.py probe --samples-dir results/sequences \
        --backbone lstm_s0
    uv run python eval/fold_sweep.py merge --backbone lstm_s0 --family HU
    uv run python eval/fold_sweep.py check-lam0 --backbone lstm_s0
"""

import argparse
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from protgen.metrics import is_valid, read_sequences, summarize

ROOT = Path(__file__).resolve().parent.parent

FAMILIES = ("HU", "AcyP", "HPr")

SEQUENCES_DIR = "results/sequences"
EVAL_DIR = "results/eval"
SHARDS_DIR = "results/eval/_shards"
PROBE_FILE = "results/eval/_probe/fold_probe.json"

# 3 families x 5 lam x 3 seeds x 256
SWEEP_TOTAL = 11520
CELL_NUM = 256
PROBE_NUM = 16
PROBE_FAMILY = "HU"
PROBE_LAM = 5.0


LAM0_MARK = "_lam0.0_" # how generate_guided.format_lam spells lambda = 0 inside a setting
PROBE_ALSO_FAMILY = "HPr"

PROBE_PROCEED_MAX = 4.5
PROBE_REPLAN_MAX = 6.0
PROBE_CUT_MAX = 9.0

# exit codes the job script dispatches on
EXIT_CUT = 3
EXIT_ESCALATE = 4


PHASE1_LSTM = {"nearest_identity_median": 0.583, "mean_plddt": 85.27} # phase1's lstm set
PHASE1_SIGMA = 3.0 # tolerance against phase1
PHASE1_FLOOR = {"nearest_identity_median": 0.02, "mean_plddt": 3.0}
CROSS_TOL = {"nearest_identity_median": 1e-6, "mean_plddt": 0.5}


def shorten(path: str | Path) -> str:
    # the path relative to the project root
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def samples_path(backbone: str, family: str, samples_dir: str = SEQUENCES_DIR) -> Path:
    return ROOT / samples_dir / f"{backbone}_cg_{family}.csv"


def family_dir(backbone: str, family: str, eval_dir: str = EVAL_DIR) -> Path:
    return ROOT / eval_dir / f"{backbone}_cg_{family}"


def cell_dir(setting: str, shards_dir: str = SHARDS_DIR) -> Path:
    # where one (lam, seed) cell is folded
    return ROOT / shards_dir / setting


def is_complete(path: Path) -> bool:
    # whether a cell directory holds a sealed result
    return (Path(path) / ".complete").is_file()


def cell_tables(samples: pd.DataFrame, seed: int | None = None) -> list[tuple[str, pd.DataFrame]]:
    # (setting, rows) per cell of a sweep CSV, in file order, optionally for one seed only
    if "setting" not in samples.columns:
        raise ValueError("sweep CSV has no `setting` column: it is not a lambda sweep")
    rows = samples
    if seed is not None:
        if "seed" not in rows.columns:
            raise ValueError("sweep CSV has no `seed` column, so --seed cannot select a block")
        rows = rows[rows["seed"] == seed]
        if rows.empty:
            raise ValueError(f"no rows with seed == {seed} in the sweep CSV")
    return [(str(setting), group) for setting, group in rows.groupby("setting", sort=False)]


def cmd_shard(args: argparse.Namespace) -> int:
    # write one CSV per (lam, seed) cell of one family, and print the ones still to fold
    path = samples_path(args.backbone, args.family, args.samples_dir)
    if not path.is_file():
        print(f"no such sweep CSV: {path}")
        return 1
    samples = pd.read_csv(path)
    cells = cell_tables(samples, args.seed)

    pending = []
    for setting, group in cells:
        out = cell_dir(setting, args.shards_dir)
        out.mkdir(parents=True, exist_ok=True)
        group.to_csv(out / "cell.csv", index=False)
        state = "complete" if is_complete(out) else "pending"
        print(f"{setting}  {len(group)} rows  {state}")
        if state == "pending":
            pending.append(setting)

    print(f"\n{len(cells)} cells, {len(pending)} pending, "
          f"{sum(len(g) for s, g in cells if s in set(pending))} sequences to fold")
    # the job script reads this file rather than parsing the lines above.
    listing = Path(args.pending_file) if args.pending_file else None
    if listing:
        listing.parent.mkdir(parents=True, exist_ok=True)
        listing.write_text("".join(f"{setting}\n" for setting in pending))
        print(f"pending cell names -> {listing}")
    return 0


def cmd_seal(args: argparse.Namespace) -> int:
    # mark one folded cell complete after reading its table back.
    out = cell_dir(args.setting, args.shards_dir)
    table = out / "eval.csv"
    if not table.is_file():
        print(f"not sealing {args.setting}: no {table}")
        return 1
    rows = pd.read_csv(table)
    if len(rows) != args.expect:
        print(f"not sealing {args.setting}: {len(rows)} rows in eval.csv, expected {args.expect}")
        return 1
    if args.fold:
        if "mean_plddt" not in rows.columns:
            print(f"not sealing {args.setting}: eval.csv has no mean_plddt column")
            return 1
        missing = int(rows.loc[rows["valid"], "mean_plddt"].isna().sum())
        if missing:
            print(f"not sealing {args.setting}: {missing} valid sequences have no mean_plddt")
            return 1
    (out / ".complete").write_text(f"{args.expect} rows, sealed {time.strftime('%F %T')}\n")
    print(f"sealed {args.setting} ({len(rows)} rows)")
    return 0


@dataclass(slots=True)
class ProbeVerdict:
    # action for a measured folding rate
    seconds_per_sequence: float
    action: str
    implied_hours: float
    exit_code: int
    lines: list[str] = field(default_factory=list)


def probe_decision(seconds_per_sequence: float, total: int = SWEEP_TOTAL) -> ProbeVerdict:
    if not math.isfinite(seconds_per_sequence) or seconds_per_sequence <= 0:
        raise ValueError(f"not a folding rate: {seconds_per_sequence} s/sequence")
    hours = seconds_per_sequence * total / 3600.0
    rate = f"{seconds_per_sequence:.2f} s/sequence -> {hours:.1f} h for {total:,} sequences"
    if seconds_per_sequence <= PROBE_PROCEED_MAX:
        return ProbeVerdict(seconds_per_sequence, "proceed", hours, 0, [
            f"PROBE ACTION: proceed as planned. {rate}",
        ])
    if seconds_per_sequence <= PROBE_REPLAN_MAX:
        return ProbeVerdict(seconds_per_sequence, "replan", hours, 0, [
            f"PROBE ACTION: proceed, but re-plan the walltime {rate}",
        ])
    if seconds_per_sequence <= PROBE_CUT_MAX:
        return ProbeVerdict(seconds_per_sequence, "cut", hours, EXIT_CUT, [
            f"PROBE ACTION: stop and cut, do not submit and hope. {rate}",
            f"  Drop to 1 folded seed per (lam, family) -- {total // 3:,} sequences, "
            f"~{hours / 3:.1f} h -- keeping",
            "  all three families, and all three seeds for membership and D7:",
            "  submit only the three SEED=0 jobs.",
        ])
    return ProbeVerdict(seconds_per_sequence, "escalate", hours, EXIT_ESCALATE, [
        f"PROBE ACTION: escalate to more computing budget. {rate}",
    ])


def probe_once(path: Path, *, lam: float, num: int, pdb_dir: Path, fold_fn=None, **fold_kwargs) -> dict:
    # fold num sequences of one lam cell and return the measured rat 
    samples = read_sequences(path)
    cell = samples[samples["lam"] == lam] if "lam" in samples.columns else samples
    cell = cell[cell["sequence"].map(is_valid)]
    if len(cell) < num:
        raise ValueError(f"{path} has {len(cell)} valid sequences at lam={lam:g}, need {num}")
    chosen = cell.head(num)
    records = list(zip(chosen["id"].astype(str), chosen["sequence"].astype(str)))
    mean_length = float(chosen["sequence"].str.len().mean())

    if fold_fn is None:
        from protgen.metrics.fold import fold

        fold_fn = fold

    start = time.perf_counter()
    rows = fold_fn(records, pdb_dir, **fold_kwargs)
    elapsed = time.perf_counter() - start
    return {"path": str(path), "lam": float(lam), "num": len(records),
            "folded": len(rows), "seconds": elapsed,
            "seconds_per_sequence": elapsed / len(records), "mean_length": mean_length}


def cmd_probe(args: argparse.Namespace) -> int:
    # hard gate that runs before any full fold and prints the action or re-reads a recorded action
    record = ROOT / args.probe_file
    if record.is_file() and not args.force:
        saved = json.loads(record.read_text())
        verdict = probe_decision(saved["seconds_per_sequence"], args.total)
        print(f"recorded probe from {saved.get('when', 'an earlier run')} ({shorten(record)}), no GPU spent:")
        for measured in saved.get("measurements", []):
            print(f"  {measured['family']} lam={measured['lam']:g}: "
                  f"{measured['seconds_per_sequence']:.2f} s/sequence over {measured['num']} "
                  f"sequences of mean length {measured['mean_length']:.1f}")
        print("\n".join(verdict.lines))
        return verdict.exit_code

    families = [PROBE_FAMILY] + ([] if args.only_spec_set else [args.also_family])
    measurements = []
    for family in families:
        path = samples_path(args.backbone, family, args.samples_dir)
        print(f"== probe: {args.num} sequences from {family} lam={args.lam:g} ({path.name})",
              flush=True)
        measured = probe_once(path, lam=args.lam, num=args.num,
                              pdb_dir=ROOT / args.probe_pdb_dir / family,
                              log=lambda message: print(message, flush=True))
        measured["family"] = family
        measurements.append(measured)
        print(f"   {measured['seconds']:.1f} s for {measured['num']} sequences of mean length "
              f"{measured['mean_length']:.1f} = {measured['seconds_per_sequence']:.2f} "
              f"s/sequence", flush=True)

    spec = measurements[0]
    worst = max(measurements, key=lambda m: m["seconds_per_sequence"])
    print(f"\nRECORDED (the spec's set, {PROBE_FAMILY} lam={PROBE_LAM:g}): {spec['seconds_per_sequence']:.2f} s/sequence")
    if worst is not spec:
        print(f"gating on the slower set, {worst['family']} lam={worst['lam']:g}: "
              f"{worst['seconds_per_sequence']:.2f} s/sequence "
              f"(mean length {worst['mean_length']:.1f} against {spec['mean_length']:.1f})")
    verdict = probe_decision(worst["seconds_per_sequence"], args.total)
    print("\n".join(verdict.lines))

    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps({
        "when": time.strftime("%F %T"),
        "seconds_per_sequence": worst["seconds_per_sequence"],
        "recorded_spec_set": spec["seconds_per_sequence"],
        "action": verdict.action, "implied_hours": verdict.implied_hours,
        "total": args.total, "measurements": measurements,
    }, indent=2) + "\n")
    print(f"\nprobe recorded in {shorten(record)}")
    return verdict.exit_code


def cmd_merge(args: argparse.Namespace) -> int:
    # gather one family's sealed cells into results/eval/<bb>_cg_<family>/
    samples = samples_path(args.backbone, args.family, args.samples_dir)
    if not samples.is_file():
        print(f"no such sweep CSV: {samples}")
        return 1
    expected = [setting for setting, _ in cell_tables(pd.read_csv(samples))]
    out = family_dir(args.backbone, args.family, args.eval_dir)

    frames, missing, structures = [], [], 0
    for setting in expected:
        cell = cell_dir(setting, args.shards_dir)
        if not is_complete(cell):
            missing.append(setting)
            continue
        rows = pd.read_csv(cell / "eval.csv")
        rows.insert(0, "setting", setting)
        frames.append(rows)
    if not frames:
        print(f"nothing sealed yet for {args.family}: {len(missing)} of {len(expected)} cells "
              f"pending")
        return 1

    out.mkdir(parents=True, exist_ok=True)
    keep = out / "summary_sequences_only.csv"
    if (out / "summary.csv").is_file() and not keep.is_file():
        keep.write_bytes((out / "summary.csv").read_bytes())
        print(f"kept the CPU-only summary as {shorten(keep)}")

    table = pd.concat(frames, ignore_index=True)
    table.to_csv(out / "eval.csv", index=False)

    summary = summarize(table)
    if "mean_plddt" in table.columns:
        for setting, group in table.groupby("setting", sort=False):
            summary.loc[setting, "mean_plddt"] = group["mean_plddt"].mean()
    summary.to_csv(out / "summary.csv")

    pdb_out = out / "pdb"
    pdb_out.mkdir(parents=True, exist_ok=True)
    for setting in expected:
        cell = cell_dir(setting, args.shards_dir)
        if not is_complete(cell):
            continue
        for pdb in sorted((cell / "pdb").glob("*.pdb")):
            target = pdb_out / pdb.name
            if target.exists():
                continue
            try:
                target.hardlink_to(pdb)
            except OSError:
                target.write_bytes(pdb.read_bytes())
            structures += 1

    print(f"{args.family}: {len(expected) - len(missing)} of {len(expected)} cells, "
          f"{len(table)} rows, {structures} new structures -> {shorten(out)}")
    if missing:
        print(f"PARTIAL: summary.csv has {len(summary)} of {len(expected)} rows. Pending cells: "
              f"{' '.join(missing)}")
        if not args.allow_partial:
            return 1
        # the in-job call, which must not be failed by the sibling (family, seed) jobs
        print("--allow-partial: this job's own cells are sealed and merged, the pending cells"
              " above belong to the other (family, seed) jobs of this family, which are still folding.")
        return 0
    print(f"complete: summary.csv has all {len(summary)} rows")
    return 0


def lam0_rows(backbone: str, families=FAMILIES, eval_dir: str = EVAL_DIR) -> pd.DataFrame:
    # the lambda = 0 rows of every family's summary.csv, one row per (family, seed)

    rows = []
    for family in families:
        path = family_dir(backbone, family, eval_dir) / "summary.csv"
        if not path.is_file():
            continue
        summary = pd.read_csv(path)
        name = summary.columns[0]
        for _, row in summary.iterrows():
            setting = str(row[name])
            if LAM0_MARK not in setting:
                continue
            record = {"family": family, "setting": setting,
                      "seed": setting.rsplit("seed", 1)[-1]}
            for metric in PHASE1_LSTM:
                record[metric] = float(row[metric]) if metric in summary.columns else float("nan")
            rows.append(record)
    return pd.DataFrame(rows)


def check_lam0(table: pd.DataFrame, *, strict_cross: bool = True) -> tuple[bool, list[str]]:
    lines, ok = [], True
    if table.empty:
        return False, ["no lambda = 0 rows found: no family has a summary.csv yet"]

    families = list(dict.fromkeys(table["family"]))
    lines.append(f"lambda = 0 cross-check over {len(table)} rows, families {', '.join(families)}")

    for metric, reference in PHASE1_LSTM.items():
        values = table[metric].dropna()
        if values.empty:
            lines.append(f"  {metric}: not populated yet (no --fold pass), skipped")
            continue
        mean, std = float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else 0.0
        band = max(PHASE1_SIGMA * std, PHASE1_FLOOR[metric])
        gap = abs(mean - reference)
        verdict = "within" if gap <= band else "OUTSIDE"
        ok = ok and gap <= band
        lines.append(f"  {metric}: {mean:.4f} +/- {std:.4f} (n={len(values)} cells) against "
                     f"Phase 1 lstm {reference} -> gap {gap:.4f}, {verdict} +/-{band:.4f}")

    if len(families) < len(FAMILIES):
        lines.append(f"  three-way agreement: only {len(families)} of {len(FAMILIES)} families folded, deferred")
        return ok, lines

    for metric in PHASE1_LSTM:
        pivot = table.pivot_table(index="seed", columns="family", values=metric)
        if pivot.dropna(how="any").empty:
            lines.append(f"  three-way {metric}: not populated yet, skipped")
            continue
        spread = float((pivot.max(axis=1) - pivot.min(axis=1)).max())
        tolerance = CROSS_TOL[metric]
        passed = spread <= tolerance
        fatal = metric == "nearest_identity_median" or strict_cross
        if not passed and fatal:
            ok = False
        lines.append(f"  three-way {metric}: max spread across families {spread:.6f} "
                     f"(tolerance {tolerance:g}) -> {'agree' if passed else 'DISAGREE'}"
                     f"{'' if fatal else ' [advisory]'}")
        if not passed:
            lines.append("    " + pivot.to_string().replace("\n", "\n    "))
    return ok, lines


def cmd_check_lam0(args: argparse.Namespace) -> int:
    table = lam0_rows(args.backbone, args.families, args.eval_dir)
    ok, lines = check_lam0(table, strict_cross=args.strict_cross)
    print("\n".join(lines))
    if not ok:
        print("\nlambda = 0 cross-check FAILED. lambda = 0 is unguided, so it cannot depend on "
              "the target family and it cannot differ from Phase 1's lstm by more than seed "
              "noise. Investigate before any of this is reported.")
        return 1
    print("\nlambda = 0 cross-check passed.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--backbone", default="lstm_s0", help="the frozen generator run name")
        p.add_argument("--samples-dir", default=SEQUENCES_DIR)
        p.add_argument("--shards-dir", default=SHARDS_DIR)
        p.add_argument("--eval-dir", default=EVAL_DIR)
        return p

    p = common(sub.add_parser("shard", help="split one family's sweep CSV into its cells"))
    p.add_argument("--family", required=True, choices=list(FAMILIES))
    p.add_argument("--seed", type=int, help="only this sampling seed's cells (one job's block)")
    p.add_argument("--pending-file", help="write the pending cell names here, one per line")
    p.set_defaults(func=cmd_shard)

    p = common(sub.add_parser("seal", help="mark a folded cell complete after checking its table"))
    p.add_argument("--setting", required=True)
    p.add_argument("--expect", type=int, default=CELL_NUM)
    p.add_argument("--fold", action="store_true", help="also require a mean_plddt per sequence")
    p.set_defaults(func=cmd_seal)

    p = common(sub.add_parser("probe", help="the mandatory timing gate; needs a GPU"))
    p.add_argument("--lam", type=float, default=PROBE_LAM)
    p.add_argument("--num", type=int, default=PROBE_NUM)
    p.add_argument("--total", type=int, default=SWEEP_TOTAL)
    p.add_argument("--also-family", default=PROBE_ALSO_FAMILY, choices=list(FAMILIES), 
                   help="a second, longer probe set; the gate uses the slower of the two")
    p.add_argument("--only-spec-set", action="store_true", help=f"probe only {PROBE_FAMILY} lam={PROBE_LAM:g}, as the spec names it")
    p.add_argument("--probe-file", default=PROBE_FILE)
    p.add_argument("--probe-pdb-dir", default="results/eval/_probe/pdb")
    p.add_argument("--force", action="store_true", help="re-measure even if a probe is recorded")
    p.set_defaults(func=cmd_probe)

    p = common(sub.add_parser("merge", help="sealed cells -> results/eval/<bb>_cg_<family>/"))
    p.add_argument("--family", required=True, choices=list(FAMILIES))
    p.add_argument("--allow-partial", action="store_true",
                   help="report a partial family and still exit 0: the in-job call passes this, "
                        "because the cells it is waiting for belong to the sibling (family, seed) "
                        "jobs. A hand-run merge must not pass it -- that is the gate.")
    p.set_defaults(func=cmd_merge)

    p = common(sub.add_parser("check-lam0", help="T11 item 3, the lambda = 0 cross-check"))
    p.add_argument("--families", nargs="+", default=list(FAMILIES), choices=list(FAMILIES))
    p.add_argument("--no-strict-cross", dest="strict_cross", action="store_false", help="treat a three-way mean_plddt disagreement as advisory")
    p.set_defaults(func=cmd_check_lam0, strict_cross=True)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
