"""
Classifier-guided sampling into the one CSV the lambda sweep is reported from

    uv run python generate_guided.py --backbone lstm_s0 --head lstm_s0_head_linear_s0 --family HU
    uv run python generate_guided.py --backbone lstm_s0 --head lstm_s0_head_linear_s0 \
        --family HU --lam 0 0.5 1 2 5 --seeds 0 1 2 --num 256
    uv run python generate_guided.py --backbone lstm_s0 --head lstm_s0_head_linear_s0 \
        --family HU --probe --num 16
    uv run python generate_guided.py --check-lam0 results/sequences/lstm_s0_cg_*.csv
"""

import argparse
import time
from pathlib import Path

import pandas as pd
import torch

from protgen.data import FAMILIES
from protgen.guidance import guided_sample, residue_lengths, target_logprob
from protgen.metrics import write_sequences
from protgen.training import load_head, resolve_device

# CSV's columns
SWEEP_COLUMNS = ("id", "setting", "sequence", "lam", "seed", "target_family", "truncated", "p_target_guide")

# per-cell diagnostics sidecar
# lam, seed and target_family are the join key back onto the CSV's setting
STATS_COLUMNS = ("setting", "target_family", "lam", "seed", "num_samples", "num_positions",
                 "mean_guidance_shift", "mean_logp_target_final", "mean_p_target_final",
                 "mean_length", "truncated_rate")

DEFAULT_LAM = (0.0, 0.5, 1.0, 2.0, 5.0)
DEFAULT_SEEDS = (0, 1, 2)

# the full sweep corresponds to 3 families x 5 lam x 3 seeds cells
SWEEP_CELLS = len(FAMILIES) * len(DEFAULT_LAM) * len(DEFAULT_SEEDS)
SWEEP_NUM_PER_CELL = 256
PROBE_GATE_MINUTES = 90.0


def format_lam(lam: float) -> str:
    # format lam as it appears in id and setting
    text = f"{lam:g}" # the g makes it so that it doesn't round to a fixed width
    return text if "." in text or "e" in text else f"{text}.0"


def cell_setting(backbone: str, family: str, lam: float, seed: int) -> str:
    return f"{backbone}_cg_{family}_lam{format_lam(lam)}_seed{seed}"


def default_out(backbone: str, family: str) -> str:
    return f"results/sequences/{backbone}_cg_{family}.csv"


def stats_path(out: str | Path) -> Path:
    out = Path(out)
    return out.with_name(f"{out.stem}_stats.csv")


def generate_cell(backbone: torch.nn.Module, head: torch.nn.Module, *, family: str, y_star: int,
                  lam: float, seed: int, num: int, temperature: float, backbone_run: str,
                  device: torch.device) -> tuple[list[dict], dict]:
    # one (lam, seed) cell with its sweep rows and its diagostics row
    setting = cell_setting(backbone_run, family, lam, seed)
    torch.manual_seed(seed) # the seed is set here before the cell draws to make them comparable across families
    seqs, tokens, stats = guided_sample(backbone, head, num, y_star, lam=lam,
                                        temperature=temperature, device=device,
                                        return_tokens=True, return_stats=True)
    
    p_guide = target_logprob(backbone, head, tokens, y_star).exp().cpu()
    _, has_eos = residue_lengths(tokens)
    truncated = (~has_eos).cpu()

    rows = [dict(id=f"cg_{family}_lam{format_lam(lam)}_seed{seed}_{i}",
                 setting=setting,
                 sequence=seq,
                 lam=float(lam),
                 seed=int(seed),
                 target_family=family,
                 truncated=bool(truncated[i]),
                 p_target_guide=float(p_guide[i]))
            for i, seq in enumerate(seqs)]

    row_stats = dict(setting=setting, target_family=family, lam=float(lam), seed=int(seed),
                     num_samples=int(stats["num_samples"]),
                     num_positions=int(stats["num_positions"]),
                     mean_guidance_shift=stats["mean_guidance_shift"],
                     mean_logp_target_final=stats["mean_logp_target_final"],
                     mean_p_target_final=stats["mean_p_target_final"],
                     mean_length=stats["mean_length"],
                     truncated_rate=stats["truncated_rate"])
    return rows, row_stats


def lam0_sequences(path: str | Path) -> pd.DataFrame:
    # lam = 0 rows of a sweep CSV as (seed, sequence) ordered and with family columns dropped
    # we only leave the id, setting, target_family and p_target_guide
    frame = pd.read_csv(path, skip_blank_lines=False)
    frame["sequence"] = frame["sequence"].fillna("").astype(str)
    zero = frame.loc[frame["lam"] == 0.0, ["seed", "sequence"]]
    return zero.sort_values(["seed"], kind="stable").reset_index(drop=True)


def check_lam0_identity(paths: list[str]) -> tuple[bool, list[str]]:
    # checks if the lam = 0 cells of these CSVs hold the same sequences
    if len(paths) < 2:
        return False, [f"need at least two sweep CSVs to compare, got {len(paths)}"]
    reference, *others = paths
    base = lam0_sequences(reference)
    lines = [f"lambda=0 reference: {reference} ({len(base)} rows, "
             f"seeds {sorted(base['seed'].unique().tolist())})"]
    ok = True
    for other in others:
        table = lam0_sequences(other)
        same = len(table) == len(base) and table.equals(base)
        ok = ok and same
        if same:
            lines.append(f"  IDENTICAL  {other}")
        elif len(table) != len(base):
            lines.append(f"  DIFFERS    {other}  (row count {len(table)} vs {len(base)})")
        else:
            differing = int((table["sequence"] != base["sequence"]).sum())
            lines.append(f"  DIFFERS    {other}  "
                         f"({differing} of {len(base)} sequences differ)")
    return ok, lines


def run_probe(backbone: torch.nn.Module, head: torch.nn.Module, *, family: str, y_star: int,
              num: int, temperature: float, backbone_run: str, device: torch.device) -> float:
    # times one lam = 1 cell and extrapolates to all cells at 256 samples
    elapsed_start = time.perf_counter()
    generate_cell(backbone, head, family=family, y_star=y_star, lam=1.0, seed=0, num=num,
                  temperature=temperature, backbone_run=backbone_run, device=device)
    elapsed = time.perf_counter() - elapsed_start

    factor = SWEEP_CELLS * (SWEEP_NUM_PER_CELL / num)
    total_minutes = elapsed * factor / 60.0
    print(f"timing probe on {device}: {num} samples at lam=1, family {family} -> "
          f"{elapsed:.1f} s ({elapsed / num:.3f} s/sample)")
    print(f"  extrapolated full sweep ({SWEEP_CELLS} cells x {SWEEP_NUM_PER_CELL} samples, "
          f"x{factor:g}): {total_minutes:.1f} min")
    if total_minutes > PROBE_GATE_MINUTES:
        print(f"  OVER the {PROBE_GATE_MINUTES:.0f} min gate: stop and investigate before the "
              f"full submit. Most likely cause is the candidate recurrent state being rebuilt "
              f"instead of reused.")
    else:
        print(f"  under the {PROBE_GATE_MINUTES:.0f} min gate: proceed.")
    return elapsed


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backbone", default=None,
                   help="frozen generator run name, used for the `setting` prefix and the --out "
                        "default; the weights come from the head checkpoint's own pairing")
    p.add_argument("--head", default=None, help="guiding head A, a folder under --out-dir holding head.pt")
    p.add_argument("--family", default=None, choices=list(FAMILIES), help="target family y*")
    p.add_argument("--lam", type=float, nargs="+", default=list(DEFAULT_LAM),
                   help="the lambda grid; 0 must be in it (in-run control and parity check)")
    p.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS),
                   help="sampling seeds, one cell per (lam, seed)")
    p.add_argument("--num", type=int, default=256, help="samples per cell")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--out", default=None, help="default: results/sequences/<backbone>_cg_<family>.csv")
    p.add_argument("--out-dir", default="runs", help="where runs/ lives")
    p.add_argument("--device", default=None, help="default: cuda -> mps -> cpu")
    p.add_argument("--probe", action="store_true",
                   help="time one lam=1 cell and extrapolate, then exit without writing a CSV "
                        "; use with --num 16")
    p.add_argument("--check-lam0", nargs="+", metavar="CSV", default=None,
                   help="compare the lambda=0 sequences of two or more sweep CSVs and exit")
    args = p.parse_args()

    if args.check_lam0:
        ok, lines = check_lam0_identity(args.check_lam0)
        print("\n".join(lines))
        if not ok:
            raise SystemExit("lambda=0 cells are NOT identical across families: unguided "
                             "generation cannot depend on the target, so this is a bug.")
        print("lambda=0 cells are identical across every file compared.")
        return

    for name in ("backbone", "head", "family"):
        if getattr(args, name) is None:
            p.error(f"--{name} is required unless --check-lam0 is given")
    if not args.probe and not any(lam == 0.0 for lam in args.lam):
        p.error("--lam must include 0: it is the in-run unguided control and the parity check")

    device = resolve_device(args.device)
    head, backbone, checkpoint = load_head(args.head, out_dir=args.out_dir, device=device)
    if checkpoint["backbone_run"] != args.backbone:
        p.error(f"--head {args.head} was trained on {checkpoint['backbone_run']!r}, not on "
                f"{args.backbone!r}: a head paired with the wrong generator is the single most "
                f"likely way to produce a plausible wrong sweep")
    y_star = FAMILIES.index(args.family)
    print(f"guiding with {args.head} ({checkpoint['head']} head, val_loss "
          f"{checkpoint['val_loss']:.4f}) on frozen {checkpoint['backbone_run']}, "
          f"target {args.family} (y*={y_star}), device {device}")

    if args.probe:
        run_probe(backbone, head, family=args.family, y_star=y_star, num=args.num,
                  temperature=args.temperature, backbone_run=args.backbone, device=device)
        return

    rows: list[dict] = []
    stats: list[dict] = []
    for lam in args.lam:
        for seed in args.seeds:
            cell_rows, cell_stats = generate_cell(
                backbone, head, family=args.family, y_star=y_star, lam=lam, seed=seed,
                num=args.num, temperature=args.temperature, backbone_run=args.backbone,
                device=device)
            rows.extend(cell_rows)
            stats.append(cell_stats)
            print(f"  lam={format_lam(lam)} seed={seed}: "
                  f"p_target_guide {cell_stats['mean_p_target_final']:.4f}, "
                  f"shift {cell_stats['mean_guidance_shift']:.4f}, "
                  f"length {cell_stats['mean_length']:.1f}, "
                  f"truncated {cell_stats['truncated_rate']:.3f}")

    out = args.out or default_out(args.backbone, args.family)
    written = write_sequences(out, pd.DataFrame(rows, columns=list(SWEEP_COLUMNS)))
    side = stats_path(out)
    pd.DataFrame(stats, columns=list(STATS_COLUMNS)).to_csv(side, index=False)

    cells = len(args.lam) * len(args.seeds)
    print(f"\n{len(rows)} rows -> {written}  "
          f"({len(args.lam)} lam x {len(args.seeds)} seeds x {args.num} = {cells} sets)")
    print(f"per-cell diagnostics ({len(stats)} rows) -> {side}")
    print(f"Next: uv run python eval/eval.py --samples {written}   "
          f"(expect {cells} sets and a summary.csv of {cells} rows)")


if __name__ == "__main__":
    main()
