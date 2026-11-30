"""Score an evaluated CFG sweep with the Phase 2 judge."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from protgen.judge_metrics import cell_metrics, score_sequences
from protgen.training import load_head


def join_evaluation(samples, evaluated):
    required_samples = {"id", "sequence", "target_family", "guidance", "seed"}
    required_eval = {"id", "sequence", "mean_plddt", "nearest_identity", "is_unique"}
    for frame, required, name in ((samples, required_samples, "samples"),
                                  (evaluated, required_eval, "evaluation")):
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{name} is missing columns: {sorted(missing)}")
        if frame.empty or frame["id"].isna().any() or frame["id"].duplicated().any():
            raise ValueError(f"{name} must have nonempty, unique IDs")
    merged = samples.merge(
        evaluated[["id", "sequence", "mean_plddt", "nearest_identity", "is_unique"]],
        on=["id", "sequence"], how="outer", validate="one_to_one", indicator=True,
    )
    if not merged["_merge"].eq("both").all():
        raise ValueError("sample and evaluation IDs or sequences do not match")
    plddt = pd.to_numeric(merged["mean_plddt"], errors="coerce")
    if not (np.isfinite(plddt) & plddt.between(0, 100)).all():
        raise ValueError("evaluation has missing or invalid pLDDT values; finish folding first")
    if not np.isfinite(pd.to_numeric(merged["guidance"], errors="coerce")).all():
        raise ValueError("guidance must contain finite values")
    merged = merged.drop(columns="_merge")
    if "w" in merged:
        if not (merged["w"].sub(merged["guidance"] - 1.0).abs() < 1e-9).all():
            raise ValueError("w must equal guidance - 1")
    else:
        merged["w"] = merged["guidance"] - 1.0
    return merged


def summarize(scored):
    cells = cell_metrics(scored)
    keys = ["target_family", "w", "seed"]
    structure = scored.groupby(keys, as_index=False).agg(
        mean_plddt=("mean_plddt", "mean"),
        nearest_identity_median=("nearest_identity", "median"),
        frac_unique=("is_unique", "mean"),
    )
    cells = cells.merge(structure, on=keys, validate="one_to_one")
    metrics = ["mean_p_judge", "argmax_rate", "mean_plddt", "mean_length",
               "nearest_identity_median", "frac_unique"]
    if "truncated_rate" in cells:
        metrics.append("truncated_rate")
    grouped = cells.groupby(["target_family", "w"])[metrics]
    summary = grouped.mean().add_suffix("_mean").join(grouped.std(ddof=1).add_suffix("_std"))
    summary["n_seeds"] = grouped.size()
    sizes = cells.groupby(["target_family", "w"])["n"]
    summary["samples_per_seed_min"] = sizes.min()
    summary["samples_per_seed_max"] = sizes.max()
    return cells, summary.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", required=True)
    parser.add_argument("--eval", required=True, help="folded eval.csv for the same samples")
    parser.add_argument("--out", required=True, help="directory for judge results")
    parser.add_argument("--judge", default="lstm_s0_head_judge_s7")
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    samples = pd.read_csv(args.samples, skip_blank_lines=False)
    evaluated = pd.read_csv(args.eval, skip_blank_lines=False)
    joined = join_evaluation(samples, evaluated)
    out = Path(args.out)
    paths = [out / name for name in ("judge_rows.csv", "judge_cells.csv", "judge_summary.csv")]
    existing = [str(path) for path in paths if path.exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite judge results: {existing}")
    head, backbone, _ = load_head(args.judge, out_dir=args.runs, device=args.device)
    scored = score_sequences(joined, head, backbone, device=args.device)
    cells, summary = summarize(scored)
    out.mkdir(parents=True, exist_ok=True)
    for frame, path in zip((scored, cells, summary), paths):
        frame.to_csv(path, index=False)
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
